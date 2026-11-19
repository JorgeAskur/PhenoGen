"""Safeguarded R211 instance anchors inside the R199 continuous fitter."""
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
from scipy.optimize import linear_sum_assignment

from .geom import sample_surface
from .maize_api import get_maize
from .r2_smoke import prepare
from .r14_reconstruct import compare, to_hull, yaw
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r146_state_real_train import load_state_model
from .r155_spline_override_eval import build_override
from .r163_count_match_eval import joint_program
from .r167_leaf_query import load_query_model
from .r169_continuous_refine import (_physical_arrays, blend_program,
                                     continuous_refine)
from .r187_multihypothesis_refine_eval import predict_inputs
from .r194_local_attachment_eval import program_settings
from .r195_balanced_leaf_refine import (balanced_continuous_refine,
                                        leaf_ribbons)
from .r196_balanced_leaf_eval import source_strength


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


@torch.no_grad()
def match_instance_anchors(model, points: np.ndarray, leaves: list[dict],
                           spacing: np.ndarray, curves: np.ndarray,
                           height: float, yaw_deg: float,
                           device: torch.device, min_confidence: float = .75,
                           max_attachment_gap: float = .25,
                           max_curve_gap: float = .35
                           ) -> tuple[list, dict]:
    """Match confident R211 curves to the current procedural leaf set."""
    output = model(torch.from_numpy(points).unsqueeze(0).to(device))
    count = len(leaves)
    probability = 1.0 - output["state_probability"][0, :, 0]
    chosen = probability.topk(min(count, len(probability))).indices
    target = output["centerline"][0, chosen].float().cpu().numpy() * float(height)
    target = yaw(target.reshape(-1, 3), -float(yaw_deg)).reshape(target.shape)
    target = torch.as_tensor(target, device=device, dtype=torch.float32)
    target_attachment = target[:, 0, 1]

    base = _physical_arrays(leaves, spacing, curves, device)
    current = leaf_ribbons(
        base["length"], base["width"], base["elevation"], base["azimuth"],
        base["attachment"], base["curves"], base["taper"], height
    ).reshape(count, 24, 5, 3).mean(2)
    target_index = torch.linspace(0, 11, 12, device=device).round().long()
    current_index = torch.linspace(0, 23, 12, device=device).round().long()
    curve_gap = torch.linalg.vector_norm(
        current[:, None, current_index] - target[None, :, target_index], dim=-1).mean(-1)
    attachment_gap = (base["attachment"][:, None] - target_attachment[None]).abs()
    cost = curve_gap / max(float(height), 1e-6) + 2.0 * attachment_gap / max(
        float(height), 1e-6)
    row, col = linear_sum_assignment(cost.float().cpu().numpy())
    anchors: list = [None] * count
    accepted = []
    for leaf_index, local_query in zip(row, col):
        query_index = int(chosen[local_query])
        confidence = float(probability[query_index].cpu())
        attach_fraction = float(attachment_gap[leaf_index, local_query].cpu() / height)
        curve_fraction = float(curve_gap[leaf_index, local_query].cpu() / height)
        if (confidence >= min_confidence and attach_fraction <= max_attachment_gap
                and curve_fraction <= max_curve_gap):
            anchors[int(leaf_index)] = (
                current_index, target[local_query], confidence)
            accepted.append({"leaf_index": int(leaf_index),
                             "query_index": query_index,
                             "confidence": confidence,
                             "attachment_gap_fraction": attach_fraction,
                             "curve_gap_fraction": curve_fraction})
    diagnostics = {
        "predicted_global_count": int(output["global_count"][0].cpu()),
        "current_count": count, "candidate_queries": int(len(chosen)),
        "accepted_anchors": len(accepted), "anchors": accepted,
        "min_confidence": float(min_confidence),
        "max_attachment_gap": float(max_attachment_gap),
        "max_curve_gap": float(max_curve_gap),
    }
    return anchors, diagnostics


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows),
              "accepted": int(sum(row["selected"] == "anchor" for row in rows))}
    for split in ("selection", "heldout"):
        old = np.asarray([row[split]["r199"]["chamfer_mm"] for row in rows])
        new = np.asarray([row[split]["anchor"]["chamfer_mm"] for row in rows])
        delta = new - old
        result[split] = {
            "r199_median_mm": float(np.median(old)),
            "r199_mean_mm": float(np.mean(old)),
            "anchor_median_mm": float(np.median(new)),
            "anchor_mean_mm": float(np.mean(new)),
            "wins": int(np.sum(delta < -1e-9)),
            "losses": int(np.sum(delta > 1e-9)),
            "ties": int(np.sum(np.abs(delta) <= 1e-9)),
            "mean_delta_mm": float(np.mean(delta)),
        }
    result["mean_accepted_anchors"] = float(np.mean([
        row["anchor_diagnostics"]["accepted_anchors"] for row in rows]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path,
                        default=Path("reports/r199_whorl_refine_eval.json"))
    parser.add_argument("--r196", type=Path,
                        default=Path("reports/r196_balanced_leaf_eval.json"))
    parser.add_argument("--r191", type=Path,
                        default=Path("reports/r191_count_aware_eval.json"))
    parser.add_argument("--r187", type=Path,
                        default=Path("reports/r187_multihypothesis_eval.json"))
    parser.add_argument("--state-checkpoint", type=Path,
                        default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--instance-checkpoint", type=Path,
                        default=Path("checkpoints/r211_instance_query.pt"))
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--global-steps", type=int, default=80)
    parser.add_argument("--balanced-steps", type=int, default=80)
    parser.add_argument("--whorl-steps", type=int, default=60)
    parser.add_argument("--anchor-steps", type=int, default=60)
    parser.add_argument("--anchor-lr", type=float, default=.018)
    parser.add_argument("--anchor-weight", type=float, default=.05)
    parser.add_argument("--min-confidence", type=float, default=.75)
    parser.add_argument("--max-attachment-gap", type=float, default=.25)
    parser.add_argument("--max-curve-gap", type=float, default=.35)
    parser.add_argument("--strengths", default="0.25,0.5,0.75,1")
    parser.add_argument("--min-gain-mm", type=float, default=.25)
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--indices", default="")
    parser.add_argument("--tmp", type=Path, default=Path("_r214_anchor_tmp"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r214_instance_anchor_eval.json"))
    args = parser.parse_args()

    current = json.loads(args.current.read_text())["rows"]
    if args.indices:
        current = [current[int(value)] for value in args.indices.split(",")]
    current = current[:args.limit or None]
    r196 = {row["path"]: row for row in json.loads(args.r196.read_text())["rows"]}
    r191 = {row["path"]: row for row in json.loads(args.r191.read_text())["rows"]}
    r187 = {row["path"]: row for row in json.loads(args.r187.read_text())["rows"]}
    strengths = tuple(float(value) for value in args.strengths.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_model = load_state_model(args.state_checkpoint, device).eval()
    instance_model = load_query_model(args.instance_checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    args.tmp.mkdir(exist_ok=True)
    rows = []
    for index, old in enumerate(current):
        old196, old191, old187 = r196[old["path"]], r191[old["path"]], r187[old["path"]]
        baseline_selection = old["selection"]["whorl"]
        baseline_heldout = old["heldout"]["whorl"]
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
        count, attachment, phyllotaxy = program_settings(old187, old["count"])
        height = float(np.ptp(real_mesh.vertices[:, 1]))
        leaves, spacing, curves, present = joint_program(
            initial_parameter, state_output, count, attachment, phyllotaxy)
        with torch.enable_grad():
            global_refined = continuous_refine(
                leaves, spacing, curves, selection_ref, height, device,
                steps=args.global_steps, learning_rate=.035,
                stem_radius=stem_radius, seed=old["seed"] + 19600)
        base_leaves, base_spacing, base_curves = blend_program(
            leaves, spacing, curves, global_refined, source_strength(old191, old187))
        with torch.enable_grad():
            hard_refined = balanced_continuous_refine(
                base_leaves, base_spacing, base_curves, selection_ref, height, device,
                yaw_deg=old191["selection"]["count_aware"]["yaw_deg"],
                steps=args.balanced_steps, learning_rate=.025,
                stem_radius=stem_radius, balanced_weight=1.,
                seed=old["seed"] + 19700)
        if old196["selected"] == "local":
            active_leaves, active_spacing, active_curves = blend_program(
                base_leaves, base_spacing, base_curves, hard_refined,
                float(old196["chosen_strength"]))
        else:
            active_leaves, active_spacing, active_curves = (
                base_leaves, base_spacing, base_curves)
        with torch.enable_grad():
            whorl_refined = balanced_continuous_refine(
                active_leaves, active_spacing, active_curves, selection_ref,
                height, device, yaw_deg=old196["selection"]["local"]["yaw_deg"],
                steps=args.whorl_steps, learning_rate=.018,
                stem_radius=stem_radius, balanced_weight=1., whorl_soft=True,
                whorl_span_fraction=.12, seed=old["seed"] + 19900)
        if old["selected"] == "whorl":
            active_leaves, active_spacing, active_curves = blend_program(
                active_leaves, active_spacing, active_curves, whorl_refined,
                float(old["chosen_strength"]))

        anchors, anchor_diagnostics = match_instance_anchors(
            instance_model, points, active_leaves, active_spacing, active_curves,
            height, baseline_selection["yaw_deg"], device,
            args.min_confidence, args.max_attachment_gap, args.max_curve_gap)
        with torch.enable_grad():
            anchor_refined = balanced_continuous_refine(
                active_leaves, active_spacing, active_curves, selection_ref,
                height, device, yaw_deg=baseline_selection["yaw_deg"],
                steps=args.anchor_steps, learning_rate=args.anchor_lr,
                stem_radius=stem_radius, balanced_weight=1., whorl_soft=True,
                whorl_span_fraction=.12, anchor_targets=anchors,
                anchor_weight=args.anchor_weight, seed=old["seed"] + 21400)
        candidates = []
        for strength in strengths:
            final_leaves, final_spacing, final_curves = blend_program(
                active_leaves, active_spacing, active_curves, anchor_refined, strength)
            mesh = build_override(
                maize, template, args.tmp / f"select_{index}_{strength:g}.xml",
                args.tmp / f"select_{index}_{strength:g}.obj", final_leaves,
                final_spacing, final_curves, height, stem_radius, present)
            metric = score(mesh, selection_ref, SELECT_ANGLES, old["seed"])
            candidates.append({"strength": strength, "selection": metric, "mesh": mesh})
        best = min(candidates, key=lambda item: item["selection"]["chamfer_mm"])
        accept = (anchor_diagnostics["accepted_anchors"] > 0
                  and baseline_selection["chamfer_mm"]
                  - best["selection"]["chamfer_mm"] >= args.min_gain_mm)
        if accept:
            final_selection = best["selection"]
            final_heldout = score(best["mesh"], heldout_ref, HOLDOUT_ANGLES, old["seed"])
            chosen_strength = best["strength"]
        else:
            final_selection, final_heldout = baseline_selection, baseline_heldout
            chosen_strength = None
        row = {key: old[key] for key in ("path", "plant", "genotype", "stage", "seed")}
        row.update(selected="anchor" if accept else "r199", count=count,
                   skeleton_count=len(skeleton.leaves), chosen_strength=chosen_strength,
                   anchor_diagnostics=anchor_diagnostics,
                   corrections=anchor_refined.corrections,
                   candidates=[{"strength": item["strength"],
                                "selection": item["selection"]} for item in candidates],
                   selection={"r199": baseline_selection, "anchor": final_selection},
                   heldout={"r199": baseline_heldout, "anchor": final_heldout})
        rows.append(row)
        args.out.write_text(json.dumps({"summary": summarize(rows), "rows": rows}, indent=2),
                            encoding="utf-8")
        print(f"{index+1}/{len(current)} {old['genotype']:6s} count={count} "
              f"anchors={anchor_diagnostics['accepted_anchors']} "
              f"select {baseline_selection['chamfer_mm']:.2f}->{final_selection['chamfer_mm']:.2f} "
              f"held {baseline_heldout['chamfer_mm']:.2f}->{final_heldout['chamfer_mm']:.2f}",
              flush=True)
    result = {
        "protocol": "R211 confidence and geometry gated leaf anchors; R199 continuous refinement; exact input-view safeguard; R199 fallback",
        "configuration": {key: value for key, value in vars(args).items()
                          if key not in ("out", "tmp")},
        "summary": summarize(rows), "rows": rows}
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    shutil.rmtree(args.tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
