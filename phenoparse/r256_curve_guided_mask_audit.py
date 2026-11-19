"""Validation-only audit of curve-conditioned R253 leaf assignments.

This experiment does not train or inspect the frozen test split.  It measures
whether feeding each query's predicted trajectory back into its point mask can
resolve the instance-grouping bottleneck observed in R253.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .r253_joint_leaf_set_train import (
    ManualJointDataset,
    evaluate_manual,
    load_joint_model,
    manual_matches,
    output_centerline,
)


def point_to_polyline_distance(points: torch.Tensor,
                               curves: torch.Tensor) -> torch.Tensor:
    """Return B x P x L distances to piecewise-linear query trajectories."""
    start, delta = curves[:, :, :-1], curves[:, :, 1:] - curves[:, :, :-1]
    offset = points[:, :, None, None] - start[:, None]
    denominator = delta.square().sum(-1).clamp_min(1e-8)
    fraction = (offset * delta[:, None]).sum(-1) / denominator[:, None]
    fraction = fraction.clamp(0., 1.)
    closest = start[:, None] + fraction[..., None] * delta[:, None]
    return torch.linalg.vector_norm(points[:, :, None, None] - closest, dim=-1).amin(-1)


def curve_guided_logits(output: dict[str, torch.Tensor], xyz: torch.Tensor,
                        height: torch.Tensor, weight: float,
                        radius: float, presence_weight: float = 0.) -> torch.Tensor:
    """Fuse learned mask evidence with distance to its bound query curve."""
    normalized = xyz / height[:, None, None].clamp_min(.1)
    distance = point_to_polyline_distance(normalized, output_centerline(output))
    # A point on the curve gets a positive logit adjustment; evidence becomes
    # negative beyond ``radius``.  Clipping prevents a bad curve from erasing a
    # strong appearance assignment everywhere.
    evidence = (1. - distance / radius).clamp(-2., 1.)
    present = 1. - output["state_probability"][..., 0]
    presence_logit = torch.logit(present.clamp(1e-4, 1. - 1e-4))
    leaf = (output["mask_logits"][..., 1:] + weight * evidence
            + presence_weight * presence_logit[:, None])
    return torch.cat([output["mask_logits"][..., :1], leaf], dim=-1)


@torch.no_grad()
def evaluate_guidance(model, loader: DataLoader, device: torch.device,
                      weight: float, radius: float,
                      presence_weight: float = 0.) -> dict:
    model.eval()
    correct = labeled = 0
    ious, count_error, base_error, curve_error, tip_error = [], [], [], [], []
    rows = []
    for batch in loader:
        xyz, label, curve, geometry, full, height, source = (
            value.to(device) for value in batch)
        output = model(xyz, height)
        output["mask_logits"] = curve_guided_logits(
            output, xyz, height, weight, radius, presence_weight)
        predicted_curve = output_centerline(output)
        matches = manual_matches(output, label, curve, geometry, full)
        for b, (query, leaf_ids) in enumerate(matches):
            remapped = torch.full_like(label[b], -100)
            remapped[label[b] == 0] = 0
            prediction = output["mask_logits"][b].argmax(-1)
            for q, leaf_id in zip(query.tolist(), leaf_ids.tolist()):
                remapped[label[b] == leaf_id] = q + 1
                predicted = prediction == q + 1
                truth = label[b] == leaf_id
                ious.append(float((predicted & truth).sum() /
                                  (predicted | truth).sum().clamp_min(1)))
            valid = remapped >= 0
            correct += int((prediction[valid] == remapped[valid]).sum())
            labeled += int(valid.sum())
            visible = len(torch.unique(prediction[prediction > 0]))
            count_error.append(abs(visible - len(leaf_ids)))
            has = geometry[b, leaf_ids]
            if bool(has.any()):
                distance = torch.linalg.vector_norm(
                    predicted_curve[b, query[has]] - curve[b, leaf_ids[has]], dim=-1
                ) * height[b]
                base_error.extend(distance[:, 0].cpu().tolist())
            complete = full[b, leaf_ids]
            if bool(complete.any()):
                distance = torch.linalg.vector_norm(
                    predicted_curve[b, query[complete]] - curve[b, leaf_ids[complete]],
                    dim=-1) * height[b]
                curve_error.extend(distance.mean(-1).cpu().tolist())
                tip_error.extend(distance[:, -1].cpu().tolist())
            rows.append({"source_index": int(source[b]),
                         "visible_leaves": len(leaf_ids),
                         "predicted_visible_groups": visible})
    return {"scans": len(loader.dataset),
            "matched_point_accuracy": correct / max(labeled, 1),
            "matched_leaf_iou": float(np.mean(ious)),
            "visible_count_mae": float(np.mean(count_error)),
            "base_mean_m": float(np.mean(base_error)),
            "centerline_mean_m": float(np.mean(curve_error)),
            "tip_mean_m": float(np.mean(tip_error)), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r253_joint_leaf_set.pt"))
    parser.add_argument("--cache", type=Path,
                        default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--labels", type=Path,
                        default=Path("annotations/r241/manual_labels.npz"))
    parser.add_argument("--trajectories", type=Path,
                        default=Path("annotations/r251/manual_trajectories.npz"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r256_curve_guided_mask_audit.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_joint_model(args.checkpoint, device)
    loader = DataLoader(ManualJointDataset(
        args.cache, args.labels, args.trajectories, "validation", False),
        batch_size=2, shuffle=False)
    baseline = evaluate_manual(model, loader, device)
    trials = []
    for presence_weight in (0., .25, .5, 1., 1.5, 2.):
        for radius, weight in ((.06, 0.), (.025, .25), (.06, .5),
                               (.08, .5), (.12, 1.)):
            metrics = evaluate_guidance(model, loader, device, weight, radius,
                                        presence_weight)
            score = (1. - metrics["matched_point_accuracy"]
                     + .5 * (1. - metrics["matched_leaf_iou"])
                     + .15 * metrics["visible_count_mae"])
            trials.append({"weight": weight, "radius": radius,
                           "presence_weight": presence_weight,
                           "selection_score": score, "metrics": metrics})
    trials.sort(key=lambda row: row["selection_score"])
    report = {"split": "validation only", "test_evaluated": False,
              "baseline": baseline, "best": trials[0], "trials": trials}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": baseline, "best": trials[0]}, indent=2))


if __name__ == "__main__":
    main()
