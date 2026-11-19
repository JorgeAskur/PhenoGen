"""Exact-render evaluation of local, one-to-one leaf placement corrections."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch

from .geom import sample_surface
from .maize_api import get_maize
from .r2_smoke import prepare
from .r14_reconstruct import compare, to_hull
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r146_state_real_train import load_state_model
from .r155_spline_override_eval import build_override
from .r163_count_match_eval import joint_program
from .r169_continuous_refine import blend_program, continuous_refine
from .r187_multihypothesis_refine_eval import predict_inputs
from .r193_local_attachment import detect_attachment_evidence, localize_program


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


def program_settings(r187_row: dict, count: int) -> tuple[int, float, float]:
    source = r187_row["chosen"] if r187_row.get("chosen") is not None else r187_row["baseline"]
    return int(count), float(source["attachment"]), float(source["phyllotaxy"])


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows),
              "accepted": int(sum(row["selected"] == "local" for row in rows))}
    for split in ("selection", "heldout"):
        result[split] = {}
        for method in ("r191", "local"):
            values = [row[split][method] for row in rows]
            result[split][method] = {
                "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in values])),
                "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in values])),
                "completeness_median": float(np.median(
                    [x["completeness_10mm"] for x in values])),
                "accuracy_median": float(np.median([x["accuracy_10mm"] for x in values]))}
        delta = np.asarray([row[split]["local"]["chamfer_mm"]
                            - row[split]["r191"]["chamfer_mm"] for row in rows])
        result[split].update(wins=int(np.sum(delta < -1e-9)),
                             losses=int(np.sum(delta > 1e-9)),
                             ties=int(np.sum(np.abs(delta) <= 1e-9)),
                             mean_delta_mm=float(delta.mean()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path,
                        default=Path("reports/r191_count_aware_eval.json"))
    parser.add_argument("--r187", type=Path,
                        default=Path("reports/r187_multihypothesis_eval.json"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=.035)
    parser.add_argument("--continuous-strengths", default="0.5,0.75,1")
    parser.add_argument("--attachment-strengths", default="0.25,0.5,0.75")
    parser.add_argument("--azimuth-strength", type=float, default=.25)
    parser.add_argument("--dustbin-cost", type=float, default=.18)
    parser.add_argument("--min-gain-mm", type=float, default=.25)
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tmp", type=Path, default=Path("_r194_local_attachment_tmp"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r194_local_attachment_eval.json"))
    args = parser.parse_args()

    current = json.loads(args.current.read_text())["rows"][:args.limit or None]
    r187 = {row["path"]: row for row in json.loads(args.r187.read_text())["rows"]}
    continuous_strengths = tuple(float(x) for x in args.continuous_strengths.split(","))
    attachment_strengths = tuple(float(x) for x in args.attachment_strengths.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_model = load_state_model(args.checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    args.tmp.mkdir(exist_ok=True)
    rows = []
    for index, old in enumerate(current):
        baseline_selection = old["selection"]["count_aware"]
        baseline_heldout = old["heldout"]["count_aware"]
        folder = Path(old["path"])
        skeleton = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        real_mesh = mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton)
        full = sample_surface(real_mesh, args.reference_points * 2, seed=old["seed"] + 1000)
        selection_ref = visible_reference(full, SELECT_ANGLES, args.reference_points,
                                          old["seed"] + 2000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points,
                                        old["seed"] + 3000)
        points = prepare(real_mesh, SELECT_ANGLES, seed=old["seed"])
        initial_parameter, state_output = predict_inputs(state_model, initial, points, device)
        count, attachment, phyllotaxy = program_settings(
            r187[old["path"]], old["counts"]["count_aware"])
        height = float(np.ptp(real_mesh.vertices[:, 1]))
        leaves, spacing, curves, present = joint_program(
            initial_parameter, state_output, count, attachment, phyllotaxy)
        with torch.enable_grad():
            refined = continuous_refine(
                leaves, spacing, curves, selection_ref, height, device,
                steps=args.steps, learning_rate=args.lr, stem_radius=stem_radius,
                seed=old["seed"] + 19400)
        evidence = detect_attachment_evidence(selection_ref, count)
        candidates = []
        for continuous_strength in continuous_strengths:
            base_leaves, base_spacing, base_curves = blend_program(
                leaves, spacing, curves, refined, continuous_strength)
            for local_strength in attachment_strengths:
                local_leaves, local_spacing, detail = localize_program(
                    base_leaves, base_spacing, evidence, height,
                    baseline_selection["yaw_deg"], local_strength,
                    args.azimuth_strength, args.dustbin_cost)
                mesh = build_override(
                    maize, template,
                    args.tmp / f"select_{index}_{continuous_strength:g}_{local_strength:g}.xml",
                    args.tmp / f"select_{index}_{continuous_strength:g}_{local_strength:g}.obj",
                    local_leaves, local_spacing, base_curves, height, stem_radius, present)
                metric = score(mesh, selection_ref, SELECT_ANGLES, old["seed"])
                candidates.append({"continuous_strength": continuous_strength,
                                   "attachment_strength": local_strength,
                                   "selection": metric, "leaves": local_leaves,
                                   "spacing": local_spacing, "curves": base_curves,
                                   "detail": detail, "mesh": mesh})
        best = min(candidates, key=lambda item: item["selection"]["chamfer_mm"])
        accept = (baseline_selection["chamfer_mm"]
                  - best["selection"]["chamfer_mm"] >= args.min_gain_mm)
        if accept:
            final_selection = best["selection"]
            final_heldout = score(best["mesh"], heldout_ref, HOLDOUT_ANGLES, old["seed"])
            chosen = {"continuous_strength": best["continuous_strength"],
                      "attachment_strength": best["attachment_strength"],
                      **best["detail"]}
        else:
            final_selection, final_heldout = baseline_selection, baseline_heldout
            chosen = None
        serial_candidates = [{key: candidate[key] for key in
                              ("continuous_strength", "attachment_strength", "selection", "detail")}
                             for candidate in candidates]
        row = {key: old[key] for key in ("path", "plant", "genotype", "stage", "seed")}
        row.update(selected="local" if accept else "r191", count=count,
                   skeleton_count=len(skeleton.leaves), evidence=evidence,
                   chosen=chosen, candidates=serial_candidates,
                   selection={"r191": baseline_selection, "local": final_selection},
                   heldout={"r191": baseline_heldout, "local": final_heldout})
        rows.append(row)
        args.out.write_text(json.dumps({"summary": summarize(rows), "rows": rows}, indent=2),
                            encoding="utf-8")
        print(f"{index+1}/{len(current)} {old['genotype']:6s} count={count} "
              f"evidence={len(evidence)} matched={best['detail']['matched']} "
              f"select {baseline_selection['chamfer_mm']:.2f}->{final_selection['chamfer_mm']:.2f} "
              f"held {baseline_heldout['chamfer_mm']:.2f}->{final_heldout['chamfer_mm']:.2f}",
              flush=True)
    result = {
        "protocol": "near-stem evidence; monotonic one-to-one assignment with dustbin; exact input-view safeguard; R191 fallback",
        "configuration": {"steps": args.steps, "lr": args.lr,
                          "continuous_strengths": continuous_strengths,
                          "attachment_strengths": attachment_strengths,
                          "azimuth_strength": args.azimuth_strength,
                          "dustbin_cost": args.dustbin_cost,
                          "min_gain_mm": args.min_gain_mm,
                          "reference_points": args.reference_points},
        "summary": summarize(rows), "rows": rows}
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    shutil.rmtree(args.tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
