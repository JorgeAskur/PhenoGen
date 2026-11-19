"""Fuse autoregressive leaf proposals with the retained R88 reconstruction pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .maize_api import get_maize
from .model import blind_model_from_config
from .precompute import MEAN
from .r2_smoke import prepare
from .r74_real_comparison import REAL_ROOT
from .r80_fine_refine import (FineObjective, PARAM_NAMES, decode_count,
                              top_count_hypotheses)
from .r81_amortized_refine import feature_vector
from .r88_stage_gated import STAGE_TO_ID, ensemble_predict
from .r91_external_eval import (load_ply_points, prepare_point_cloud,
                                to_training_points)
from .r94_autoregressive import FeedbackAutoregressiveLeafDecoder
from .realdata import load_mesh, to_training_frame

AR_HASH = "870a423c5f470e134a8c338e76d22c8de18a6f26615457981364b15388fca374"
R88_HASH = "288a7b144f139d6dde3bb9511ffd8feefb82227d1099f53bd41d874d5bc1885a"


def metric(score: float, values: dict, count: int) -> dict:
    return {"count": int(count), "chamfer_mm": float(score),
            "completeness_10mm": float(values["completeness_10mm"]),
            "accuracy_10mm": float(values["accuracy_10mm"])}


def summary(rows: list[dict]) -> dict:
    result = {"n": len(rows), "by_stage": {}}
    for stage in ("all", "early", "middle", "mature"):
        selected = rows if stage == "all" else [r for r in rows if r["stage"] == stage]
        if not selected:
            continue
        block = {"n": len(selected)}
        for name in ("r88", "ar_reranked", "ar_corrected", "integrated"):
            values = [r[name] for r in selected]
            block[name] = {"chamfer_median_mm": float(np.median(
                               [v["chamfer_mm"] for v in values])),
                           "chamfer_mean_mm": float(np.mean(
                               [v["chamfer_mm"] for v in values])),
                           "completeness_median": float(np.median(
                               [v["completeness_10mm"] for v in values])),
                           "accuracy_median": float(np.median(
                               [v["accuracy_10mm"] for v in values]))}
        base = block["r88"]["chamfer_median_mm"]
        block["relative_improvement"] = float(
            1 - block["integrated"]["chamfer_median_mm"] / base)
        block["new_candidate_selections"] = int(sum(
            r["selected"] != "r88" for r in selected))
        result["by_stage"][stage] = block
    return result


def load_models(ar_path: Path, r88_path: Path, dev):
    if hashlib.sha256(ar_path.read_bytes()).hexdigest() != AR_HASH:
        raise RuntimeError("AR checkpoint hash mismatch")
    if hashlib.sha256(r88_path.read_bytes()).hexdigest() != R88_HASH:
        raise RuntimeError("R88 checkpoint hash mismatch")
    ar_saved = torch.load(ar_path, map_location=dev, weights_only=False)
    cfg = ar_saved["config"]
    base_saved = torch.load(ar_saved["base_checkpoint"], map_location=dev,
                            weights_only=False)
    base = blind_model_from_config(base_saved.get("config", {})).to(dev)
    base.load_state_dict(base_saved["state_dict"]); base.eval()
    ar = FeedbackAutoregressiveLeafDecoder(
        base, dim=cfg["dim"], layers=cfg["layers"], heads=4,
        point_tokens=cfg.get("point_tokens", 256)).to(dev)
    missing, unexpected = ar.load_state_dict(ar_saved["decoder_state_dict"], strict=False)
    assert not unexpected and all(k.startswith("context_model.") for k in missing)
    ar.eval()
    learned = torch.load(r88_path, map_location="cpu", weights_only=False)
    norm = {"mu": np.asarray(learned["mu"]), "sd": np.asarray(learned["sd"]),
            "shrinkage": float(learned.get("shrinkage", 1.0))}
    return ar, learned, norm


def input_for(record: dict, mode: str, angles: list[float], reference_points: int):
    if mode == "development":
        mesh = to_training_frame(load_mesh(Path(record["path"]) / "plant_mesh.obj"))
        reference = sample_surface(mesh, reference_points, seed=1)
        points = prepare(mesh, angles, seed=record["seed"])
        height = float(np.ptp(mesh.vertices[:, 1]))
    else:
        full = to_training_points(load_ply_points(record["path"]))
        height = float(np.ptp(full[:, 1]))
        rng = np.random.default_rng(record["seed"] + 10_000)
        idx = rng.choice(len(full), min(reference_points, len(full)), replace=False)
        reference = full[idx]
        points = prepare_point_cloud(full, angles, record["seed"])
    return points, reference, height


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("development", "external"), default="development")
    ap.add_argument("--ar", type=Path, default=Path("checkpoints/r99_real_adapted.pt"))
    ap.add_argument("--r88", type=Path, default=Path("checkpoints/r88_stage_gated.pt"))
    ap.add_argument("--baseline", default="reports/r88_stage_gated.json")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--out", default="reports/r103_integrated_development.json")
    ap.add_argument("--tmp", default="_r103_integrated_tmp")
    ap.add_argument("--reference-points", type=int, default=150_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.mode == "external" and args.baseline == "reports/r88_stage_gated.json":
        args.baseline = "reports/r91_external_evaluation.json"
    if args.mode == "external" and args.manifest is None:
        args.manifest = "data/r91_external_manifest.json"

    baseline_data = json.loads(Path(args.baseline).read_text())
    baseline = {r["path"]: r for r in baseline_data["rows"]}
    records = (json.loads(Path(args.manifest).read_text()) if args.manifest
               else [dict(path=r["path"], plant=r["plant"], genotype=r["genotype"],
                          stage=r["stage"], seed=r["seed"]) for r in baseline_data["rows"]])
    records = records[:args.limit or None]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ar, learned, norm = load_models(args.ar, args.r88, dev)
    angles = pick_angles(3)
    maize, template = get_maize()(), ET.parse(args.template)
    tmp = Path(args.tmp); tmp.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    rows = []
    if args.resume and out.exists():
        rows = json.loads(out.read_text()).get("rows", [])
    done = {r["path"] for r in rows}

    for i, record in enumerate(records):
        if record["path"] in done:
            continue
        old = baseline[record["path"]]
        points, reference, height = input_for(record, args.mode, angles,
                                              args.reference_points)
        xyz = torch.from_numpy(points).unsqueeze(0).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16,
                            enabled=dev.type == "cuda"):
            context = ar.encode_context(xyz)
            generated = ar.greedy_from_context(
                ar.memory(*context), context[0], context[2], point_xyz=context[4])
        param = generated["param"][0].float().cpu().numpy()
        logits = context[2][0].float().cpu().numpy()
        counts = [count for count, _ in top_count_hypotheses(logits, 3)]
        counts.append(int(old["wide"]["count"]))
        counts = list(dict.fromkeys(counts))
        candidates = []
        for count in counts:
            leaves, spacing = decode_count(param, count, MEAN["leafTwist"])
            objective = FineObjective(reference, maize, template, tmp,
                                      f"ar_{i}_{count}", height, angles,
                                      leaves, spacing, seed=record["seed"])
            score, values = objective(np.zeros(len(PARAM_NAMES)))
            candidates.append((score, values, count, leaves, spacing))
        best = min(candidates, key=lambda item: item[0])
        ar_reranked = metric(best[0], best[1], best[2])

        features, _ = feature_vector(points, param, logits, best[2])
        theta, uncertainty = ensemble_predict(
            learned["states"], features, STAGE_TO_ID[record["stage"]], norm, dev)
        objective = FineObjective(reference, maize, template, tmp, f"corr_{i}",
                                  height, angles, best[3], best[4], seed=record["seed"])
        corr_score, corr_values = objective(theta)
        ar_corrected = metric(corr_score, corr_values, best[2])
        r88 = old["safeguarded"]
        choices = [(float(r88["chamfer_mm"]), "r88", r88),
                   (best[0], "ar_reranked", ar_reranked),
                   (corr_score, "ar_corrected", ar_corrected)]
        _, selected, integrated = min(choices, key=lambda item: item[0])
        row = dict(record, height_m=height, counts_tested=counts, r88=r88,
                   ar_reranked=ar_reranked, ar_corrected=ar_corrected,
                   integrated=integrated, selected=selected,
                   theta={name: float(value) for name, value in zip(PARAM_NAMES, theta)},
                   uncertainty={name: float(value) for name, value in zip(PARAM_NAMES, uncertainty)})
        rows.append(row)
        payload = {"mode": args.mode, "frozen_components": True,
                   "config": vars(args), "summary": summary(rows), "rows": rows}
        out.write_text(json.dumps(payload, indent=2, default=str))
        print(f"{i+1}/{len(records)} {record['stage']:6s} {record['genotype']:6s} "
              f"r88 {r88['chamfer_mm']:6.2f} ar {best[0]:6.2f} "
              f"corr {corr_score:6.2f} -> {selected}", flush=True)

    result = {"mode": args.mode, "frozen_components": True,
              "config": vars(args), "summary": summary(rows), "rows": rows}
    out.write_text(json.dumps(result, indent=2, default=str))
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
