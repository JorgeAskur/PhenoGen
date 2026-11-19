"""Rotation and point-subsampling consensus for R253 leaf queries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .r253_joint_leaf_set_train import (ManualJointDataset, load_joint_model,
    manual_matches, output_centerline)


def rotate_y(value: torch.Tensor, angle: float) -> torch.Tensor:
    radians = np.deg2rad(angle); cosine, sine = np.cos(radians), np.sin(radians)
    result = value.clone(); x, z = value[..., 0], value[..., 2]
    result[..., 0] = cosine * x + sine * z
    result[..., 2] = -sine * x + cosine * z
    return result


def align_queries(reference: dict, candidate: dict) -> tuple[np.ndarray, float]:
    a = reference["mask_logits"][0, :, 1:].softmax(0).T
    b = candidate["mask_logits"][0, :, 1:].softmax(0).T
    mask_cost = 1. - (a @ b.T) / (
        torch.linalg.vector_norm(a, dim=1)[:, None]
        * torch.linalg.vector_norm(b, dim=1)[None] + 1e-8)
    base_cost = torch.cdist(output_centerline(reference)[0, :, 0],
                            output_centerline(candidate)[0, :, 0])
    cost = mask_cost + .5 * base_cost
    row, col = linear_sum_assignment(cost.detach().cpu().numpy())
    permutation = np.zeros(len(row), int); permutation[row] = col
    return permutation, float(cost[row, col].mean())


@torch.no_grad()
def consensus_output(model, xyz: torch.Tensor, height: torch.Tensor,
                     angles=(0., 90., 180., 270.)) -> tuple[dict, dict]:
    outputs = []
    for angle in angles:
        rotated = rotate_y(xyz, angle)
        output = model(rotated, height)
        output["local_centerline"] = rotate_y(output_centerline(output), -angle)
        outputs.append(output)
    reference = outputs[0]
    leaf_probability, curves, states, costs = [], [], [], []
    for output in outputs:
        permutation, cost = align_queries(reference, output)
        probability = output["mask_logits"].softmax(-1)
        aligned_probability = probability.clone()
        aligned_probability[..., 1:] = probability[..., 1 + permutation]
        leaf_probability.append(aligned_probability)
        curves.append(output_centerline(output)[:, permutation])
        states.append(output["state_probability"][:, permutation])
        costs.append(cost)
    probability = torch.stack(leaf_probability).mean(0)
    result = {"mask_logits": probability.clamp_min(1e-8).log(),
              "local_centerline": torch.stack(curves).mean(0),
              "state_probability": torch.stack(states).mean(0),
              "count_probability": reference["count_probability"]}
    curve_std = torch.stack(curves).std(0).norm(dim=-1).mean()
    return result, {"query_alignment_cost": float(np.mean(costs)),
                    "curve_rotation_std": float(curve_std)}


def row_metrics(output: dict, row: dict, device: torch.device) -> dict:
    label = torch.from_numpy(row["label"])[None].long().to(device)
    curve = torch.from_numpy(row["curve"])[None].to(device)
    geometry = torch.from_numpy(row["geometry"])[None].to(device)
    full = torch.from_numpy(row["full"])[None].to(device)
    query, leaf_ids = manual_matches(output, label, curve, geometry, full)[0]
    predicted_class = output["mask_logits"][0].argmax(-1)
    remapped = torch.full_like(label[0], -100); remapped[label[0] == 0] = 0
    ious = []
    for q, leaf in zip(query.tolist(), leaf_ids.tolist()):
        remapped[label[0] == leaf] = q + 1
        p, t = predicted_class == q + 1, label[0] == leaf
        ious.append(float((p & t).sum() / (p | t).sum().clamp_min(1)))
    valid = remapped >= 0
    complete = full[0, leaf_ids]
    line = output_centerline(output)[0]
    curve_error = []
    if bool(complete.any()):
        distance = torch.linalg.vector_norm(
            line[query[complete]] - curve[0, leaf_ids[complete]], dim=-1) * row["height"]
        curve_error = distance.mean(-1).cpu().tolist()
    visible = len(torch.unique(predicted_class[predicted_class > 0]))
    return {"matched_point_accuracy": float((predicted_class[valid] == remapped[valid]).float().mean()),
            "matched_leaf_iou": float(np.mean(ious)),
            "visible_count_error": abs(visible - len(leaf_ids)),
            "centerline_mean_m": float(np.mean(curve_error))}


@torch.no_grad()
def evaluate(model, dataset, device) -> dict:
    baseline, consensus, hybrid, diagnostics, rows = [], [], [], [], []
    for row in dataset.rows:
        xyz = torch.from_numpy(row["xyz"])[None].to(device)
        height = torch.tensor([row["height"]], device=device)
        original = model(xyz, height)
        combined, diagnostic = consensus_output(model, xyz, height)
        mask_only = dict(combined)
        mask_only["local_centerline"] = output_centerline(original)
        a, b = row_metrics(original, row, device), row_metrics(combined, row, device)
        c = row_metrics(mask_only, row, device)
        baseline.append(a); consensus.append(b); hybrid.append(c); diagnostics.append(diagnostic)
        rows.append({"source_index": row["source"], "baseline": a,
                     "consensus": b, "mask_consensus_original_curves": c, **diagnostic})
    keys = baseline[0]
    return {"baseline": {k: float(np.mean([x[k] for x in baseline])) for k in keys},
            "consensus": {k: float(np.mean([x[k] for x in consensus])) for k in keys},
            "mask_consensus_original_curves": {
                k: float(np.mean([x[k] for x in hybrid])) for k in keys},
            "diagnostics": {k: float(np.mean([x[k] for x in diagnostics]))
                            for k in diagnostics[0]}, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r278_equivariant_consensus.json"))
    args = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_joint_model(Path("checkpoints/r253_joint_leaf_set.pt"), device)
    validation = ManualJointDataset(Path("data/r151_curve_state_targets.npz"),
        Path("annotations/r241/manual_labels.npz"),
        Path("annotations/r251/manual_trajectories.npz"), "validation", False)
    result = {"method": "four-rotation query-aligned consensus",
              "test_evaluated": False, "validation": evaluate(model, validation, device)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
