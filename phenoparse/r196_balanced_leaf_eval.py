"""Exact-render evaluation of balanced per-leaf second-stage refinement."""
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
from .r194_local_attachment_eval import program_settings, summarize
from .r195_balanced_leaf_refine import balanced_continuous_refine


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


def source_strength(r191_row: dict, r187_row: dict) -> float:
    if r191_row.get("chosen") is not None:
        return float(r191_row["chosen"]["strength"])
    if r187_row.get("chosen") is not None:
        return float(r187_row["chosen"]["strength"])
    return .75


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
    parser.add_argument("--global-steps", type=int, default=80)
    parser.add_argument("--local-steps", type=int, default=80)
    parser.add_argument("--global-lr", type=float, default=.035)
    parser.add_argument("--local-lr", type=float, default=.025)
    parser.add_argument("--balanced-weight", type=float, default=1.)
    parser.add_argument("--strengths", default="0.25,0.5,0.75,1")
    parser.add_argument("--min-gain-mm", type=float, default=.25)
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tmp", type=Path, default=Path("_r196_balanced_leaf_tmp"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r196_balanced_leaf_eval.json"))
    args = parser.parse_args()

    current = json.loads(args.current.read_text())["rows"][:args.limit or None]
    r187 = {row["path"]: row for row in json.loads(args.r187.read_text())["rows"]}
    strengths = tuple(float(value) for value in args.strengths.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_model = load_state_model(args.checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    args.tmp.mkdir(exist_ok=True)
    rows = []
    for index, old in enumerate(current):
        old187 = r187[old["path"]]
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
            old187, old["counts"]["count_aware"])
        height = float(np.ptp(real_mesh.vertices[:, 1]))
        leaves, spacing, curves, present = joint_program(
            initial_parameter, state_output, count, attachment, phyllotaxy)
        with torch.enable_grad():
            global_refined = continuous_refine(
                leaves, spacing, curves, selection_ref, height, device,
                steps=args.global_steps, learning_rate=args.global_lr,
                stem_radius=stem_radius, seed=old["seed"] + 19600)
        base_leaves, base_spacing, base_curves = blend_program(
            leaves, spacing, curves, global_refined, source_strength(old, old187))
        with torch.enable_grad():
            local_refined = balanced_continuous_refine(
                base_leaves, base_spacing, base_curves, selection_ref, height, device,
                yaw_deg=baseline_selection["yaw_deg"], steps=args.local_steps,
                learning_rate=args.local_lr, stem_radius=stem_radius,
                balanced_weight=args.balanced_weight, seed=old["seed"] + 19700)
        candidates = []
        for strength in strengths:
            final_leaves, final_spacing, final_curves = blend_program(
                base_leaves, base_spacing, base_curves, local_refined, strength)
            mesh = build_override(
                maize, template, args.tmp / f"select_{index}_{strength:g}.xml",
                args.tmp / f"select_{index}_{strength:g}.obj", final_leaves,
                final_spacing, final_curves, height, stem_radius, present)
            metric = score(mesh, selection_ref, SELECT_ANGLES, old["seed"])
            candidates.append({"strength": strength, "selection": metric,
                               "mesh": mesh})
        best = min(candidates, key=lambda item: item["selection"]["chamfer_mm"])
        accept = (baseline_selection["chamfer_mm"]
                  - best["selection"]["chamfer_mm"] >= args.min_gain_mm)
        if accept:
            final_selection = best["selection"]
            final_heldout = score(best["mesh"], heldout_ref, HOLDOUT_ANGLES, old["seed"])
            chosen_strength = best["strength"]
        else:
            final_selection, final_heldout = baseline_selection, baseline_heldout
            chosen_strength = None
        row = {key: old[key] for key in ("path", "plant", "genotype", "stage", "seed")}
        row.update(selected="local" if accept else "r191", count=count,
                   skeleton_count=len(skeleton.leaves),
                   source_strength=source_strength(old, old187),
                   chosen_strength=chosen_strength,
                   corrections=local_refined.corrections,
                   candidates=[{"strength": item["strength"],
                                "selection": item["selection"]} for item in candidates],
                   selection={"r191": baseline_selection, "local": final_selection},
                   heldout={"r191": baseline_heldout, "local": final_heldout})
        rows.append(row)
        args.out.write_text(json.dumps({"summary": summarize(rows), "rows": rows}, indent=2),
                            encoding="utf-8")
        print(f"{index+1}/{len(current)} {old['genotype']:6s} count={count} "
              f"support={local_refined.corrections['supported_leaves']}/{count} "
              f"select {baseline_selection['chamfer_mm']:.2f}->{final_selection['chamfer_mm']:.2f} "
              f"held {baseline_heldout['chamfer_mm']:.2f}->{final_heldout['chamfer_mm']:.2f}",
              flush=True)
    result = {
        "protocol": "unique point-to-leaf assignment with dustbin; balanced local refinement; exact input-view safeguard; R191 fallback",
        "configuration": {"global_steps": args.global_steps,
                          "local_steps": args.local_steps,
                          "global_lr": args.global_lr, "local_lr": args.local_lr,
                          "balanced_weight": args.balanced_weight,
                          "strengths": strengths, "min_gain_mm": args.min_gain_mm,
                          "reference_points": args.reference_points},
        "summary": summarize(rows), "rows": rows}
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    shutil.rmtree(args.tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
