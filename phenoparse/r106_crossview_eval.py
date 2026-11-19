"""Select reconstruction programs on three views and score on three held-out views."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

from .g11_multiview import visible_from
from .maize_api import get_maize
from .model import MAX_LEAVES
from .precompute import MEAN
from .r80_fine_refine import FineObjective, PARAM_NAMES, decode_count
from .r81_amortized_refine import feature_vector
from .r86_count_proposals import wide_count_hypotheses
from .r88_stage_gated import STAGE_TO_ID, ensemble_predict
from .r91_external_eval import (load_ply_points, prepare_point_cloud,
                                to_training_points)
from .r103_integrated_eval import load_models, metric

SELECT_ANGLES = [0, 144, 252]
HOLDOUT_ANGLES = [72, 216, 324]


def visible_reference(points: np.ndarray, angles: list[int], n: int,
                      seed: int) -> np.ndarray:
    seen = np.zeros(len(points), dtype=bool)
    for angle in angles:
        seen |= visible_from(points, angle)
    selected = points[seen]
    if len(selected) > n:
        rng = np.random.default_rng(seed)
        selected = selected[rng.choice(len(selected), n, replace=False)]
    return selected


def evaluate_program(reference, maize, template, tmp, tag, height, angles,
                     param, count, theta, seed):
    leaves, spacing = decode_count(param, count, MEAN["leafTwist"])
    objective = FineObjective(reference, maize, template, tmp, tag, height,
                              angles, leaves, spacing, seed=seed, full=False)
    score, values = objective(np.asarray(theta, float))
    return metric(score, values, count)


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows), "selection": {}, "heldout": {}}
    for split in ("selection", "heldout"):
        for name in ("r88", "integrated"):
            values = [r[split][name] for r in rows]
            result[split][name] = {
                "chamfer_median_mm": float(np.median([v["chamfer_mm"] for v in values])),
                "chamfer_mean_mm": float(np.mean([v["chamfer_mm"] for v in values])),
                "completeness_median": float(np.median(
                    [v["completeness_10mm"] for v in values])),
                "accuracy_median": float(np.median(
                    [v["accuracy_10mm"] for v in values]))}
        base = result[split]["r88"]["chamfer_median_mm"]
        result[split]["relative_improvement"] = float(
            1 - result[split]["integrated"]["chamfer_median_mm"] / base)
        result[split]["wins"] = int(sum(r[split]["integrated"]["chamfer_mm"] <
                                        r[split]["r88"]["chamfer_mm"] for r in rows))
    result["integrated_candidate_selections"] = int(sum(
        r["selected_program"] != "r88" for r in rows))
    return result


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/r91_external_manifest.json")
    ap.add_argument("--ar", type=Path, default=Path("checkpoints/r99_real_adapted.pt"))
    ap.add_argument("--r88", type=Path, default=Path("checkpoints/r88_stage_gated.pt"))
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--out", default="reports/r106_crossview_eval.json")
    ap.add_argument("--tmp", default="_r106_crossview_tmp")
    ap.add_argument("--reference-points", type=int, default=150_000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    records = json.loads(Path(args.manifest).read_text())[:args.limit or None]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ar, learned, norm = load_models(args.ar, args.r88, dev)
    maize, template = get_maize()(), ET.parse(args.template)
    tmp = Path(args.tmp); tmp.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    rows = json.loads(out.read_text()).get("rows", []) if args.resume and out.exists() else []
    done = {r["path"] for r in rows}

    for i, record in enumerate(records):
        if record["path"] in done:
            continue
        full = to_training_points(load_ply_points(record["path"]))
        height = float(np.ptp(full[:, 1]))
        selection_ref = visible_reference(full, SELECT_ANGLES, args.reference_points,
                                          record["seed"] + 20_000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points,
                                        record["seed"] + 30_000)
        points = prepare_point_cloud(full, SELECT_ANGLES, record["seed"])
        xyz = torch.from_numpy(points).unsqueeze(0).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16,
                            enabled=dev.type == "cuda"):
            context = ar.encode_context(xyz)
            generated = ar.greedy_from_context(
                ar.memory(*context), context[0], context[2], point_xyz=context[4])
        base_param = context[0][0].float().cpu().numpy()
        ar_param = generated["param"][0].float().cpu().numpy()
        logits = context[2][0].float().cpu().numpy()

        base_candidates = []
        for count, probability, source in wide_count_hypotheses(
                logits, MAX_LEAVES, compact=True):
            values = evaluate_program(selection_ref, maize, template, tmp,
                                      f"base_{i}_{count}", height, SELECT_ANGLES,
                                      base_param, count, np.zeros(len(PARAM_NAMES)),
                                      record["seed"])
            base_candidates.append((values["chamfer_mm"], values, count, source))
        base_wide = min(base_candidates, key=lambda item: item[0])
        base_features, _ = feature_vector(points, base_param, logits, base_wide[2])
        base_theta, _ = ensemble_predict(
            learned["states"], base_features, STAGE_TO_ID[record["stage"]], norm, dev)
        base_corrected = evaluate_program(
            selection_ref, maize, template, tmp, f"base_corr_{i}", height,
            SELECT_ANGLES, base_param, base_wide[2], base_theta, record["seed"])
        if base_corrected["chamfer_mm"] < base_wide[0]:
            r88_selection, r88_theta = base_corrected, base_theta
            r88_source = "corrected"
        else:
            r88_selection, r88_theta = base_wide[1], np.zeros(len(PARAM_NAMES))
            r88_source = "wide"

        top = [int(n) for n in np.argsort(logits[1:])[::-1][:3] + 1]
        ar_counts = list(dict.fromkeys(top + [base_wide[2]]))
        ar_candidates = []
        for count in ar_counts:
            values = evaluate_program(selection_ref, maize, template, tmp,
                                      f"ar_{i}_{count}", height, SELECT_ANGLES,
                                      ar_param, count, np.zeros(len(PARAM_NAMES)),
                                      record["seed"])
            ar_candidates.append((values["chamfer_mm"], values, count))
        ar_best = min(ar_candidates, key=lambda item: item[0])
        ar_features, _ = feature_vector(points, ar_param, logits, ar_best[2])
        ar_theta, _ = ensemble_predict(
            learned["states"], ar_features, STAGE_TO_ID[record["stage"]], norm, dev)
        ar_corrected = evaluate_program(
            selection_ref, maize, template, tmp, f"ar_corr_{i}", height,
            SELECT_ANGLES, ar_param, ar_best[2], ar_theta, record["seed"])

        choices = [(r88_selection["chamfer_mm"], "r88", base_param,
                    r88_selection["count"], r88_theta, r88_selection),
                   (ar_best[0], "ar_reranked", ar_param, ar_best[2],
                    np.zeros(len(PARAM_NAMES)), ar_best[1]),
                   (ar_corrected["chamfer_mm"], "ar_corrected", ar_param,
                    ar_best[2], ar_theta, ar_corrected)]
        _, selected_name, selected_param, selected_count, selected_theta, integrated_selection = min(
            choices, key=lambda item: item[0])

        r88_heldout = evaluate_program(
            heldout_ref, maize, template, tmp, f"r88_hold_{i}", height,
            HOLDOUT_ANGLES, base_param, r88_selection["count"], r88_theta,
            record["seed"])
        integrated_heldout = evaluate_program(
            heldout_ref, maize, template, tmp, f"integrated_hold_{i}", height,
            HOLDOUT_ANGLES, selected_param, selected_count, selected_theta,
            record["seed"])
        row = dict(record, height_m=height, selection={"r88": r88_selection,
                   "integrated": integrated_selection}, heldout={"r88": r88_heldout,
                   "integrated": integrated_heldout}, selected_program=selected_name,
                   r88_program={"source": r88_source, "count": int(r88_selection["count"]),
                                "theta": np.asarray(r88_theta).tolist()},
                   integrated_program={"source": selected_name,
                                       "param_source": "base" if selected_name == "r88" else "ar",
                                       "count": int(selected_count),
                                       "theta": np.asarray(selected_theta).tolist()},
                   base_param=base_param.tolist(), ar_param=ar_param.tolist())
        rows.append(row)
        payload = {"cross_view": True, "selection_angles": SELECT_ANGLES,
                   "heldout_angles": HOLDOUT_ANGLES, "config": vars(args),
                   "summary": summarize(rows), "rows": rows}
        out.write_text(json.dumps(payload, indent=2, default=str))
        print(f"{i+1}/{len(records)} {record['genotype']} select "
              f"{r88_selection['chamfer_mm']:.2f}->{integrated_selection['chamfer_mm']:.2f} "
              f"hold {r88_heldout['chamfer_mm']:.2f}->{integrated_heldout['chamfer_mm']:.2f} "
              f"({selected_name})", flush=True)

    result = {"cross_view": True, "selection_angles": SELECT_ANGLES,
              "heldout_angles": HOLDOUT_ANGLES, "config": vars(args),
              "summary": summarize(rows), "rows": rows}
    out.write_text(json.dumps(result, indent=2, default=str))
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
