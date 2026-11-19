"""Entropic optimal-transport fitting of supported R253 leaf trajectories."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .r253_joint_leaf_set_train import ManualJointDataset, load_joint_model, output_centerline


def sinkhorn_with_dustbin(curves: torch.Tensor, points: torch.Tensor,
                          epsilon: float = .0015, dustbin_cost: float = .0064,
                          iterations: int = 35) -> torch.Tensor:
    sample = curves.reshape(-1, 3)
    cost = torch.cdist(sample, points).square()
    augmented = cost.new_full((len(sample) + 1, len(points) + 1), dustbin_cost)
    augmented[:-1, :-1] = cost
    augmented[-1, -1] = 0.
    a = cost.new_full((len(sample) + 1,), .8 / max(len(sample), 1)); a[-1] = .2
    b = cost.new_full((len(points) + 1,), .8 / max(len(points), 1)); b[-1] = .2
    log_kernel = -augmented / epsilon
    log_u = torch.zeros_like(a); log_v = torch.zeros_like(b)
    for _ in range(iterations):
        log_u = a.log() - torch.logsumexp(log_kernel + log_v[None], dim=1)
        log_v = b.log() - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    transport = torch.exp(log_u[:, None] + log_kernel + log_v[None])
    return (transport * augmented).sum()


def manual_curve_error(predicted: torch.Tensor, truth: torch.Tensor) -> float:
    if not len(predicted) or not len(truth):
        return 9.
    cost = torch.linalg.vector_norm(
        predicted[:, None] - truth[None], dim=-1).mean(-1)
    row, col = linear_sum_assignment(cost.detach().cpu().numpy())
    return float(cost[row, col].mean())


def distillation_error(curves: torch.Tensor) -> float:
    index = torch.tensor([0, 4, 7, 11], device=curves.device)
    knots = curves[:, index]
    positions = torch.arange(12, device=curves.device)
    low = torch.bucketize(positions, index[1:], right=True).clamp(max=2)
    high = (low + 1).clamp(max=3)
    blend = ((positions - index[low]) /
             (index[high] - index[low]).clamp_min(1)).view(1, 12, 1)
    reconstructed = knots[:, low] * (1. - blend) + knots[:, high] * blend
    return float(torch.linalg.vector_norm(reconstructed - curves, dim=-1).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r253_joint_leaf_set.pt"))
    parser.add_argument("--cache", type=Path, default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--labels", type=Path, default=Path("annotations/r241/manual_labels.npz"))
    parser.add_argument("--trajectories", type=Path, default=Path("annotations/r251/manual_trajectories.npz"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=.025)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r269_optimal_transport_fit.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_joint_model(args.checkpoint, device)
    dataset = ManualJointDataset(args.cache, args.labels, args.trajectories,
                                 "validation", False)
    rows = []
    for row in dataset.rows:
        xyz = torch.from_numpy(row["xyz"])[None].to(device)
        height = torch.tensor([row["height"]], device=device)
        with torch.no_grad():
            output = model(xyz, height)
            base = output_centerline(output)[0]
            assignment = output["mask_logits"][0].argmax(-1)
            present = 1. - output["state_probability"][0, :, 0]
            support = torch.stack([(assignment == query + 1).sum()
                                   for query in range(len(base))]).float()
            confidence = present * (support / 50.).clamp(max=1.)
            chosen = torch.nonzero((support >= 18) & (confidence >= .20),
                                   as_tuple=False).flatten()
            if not len(chosen):
                chosen = confidence.topk(6).indices
            foliage = assignment > 0
            points = xyz[0, foliage] / height[0]
            if len(points) > 512:
                index = torch.linspace(0, len(points) - 1, 512,
                                       device=device).round().long()
                points = points[index]
            initial = base[chosen]
        delta = torch.zeros_like(initial, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=args.lr)
        best_loss, best_curve = float("inf"), initial.detach().clone()
        history = []
        for step in range(args.steps):
            curve = initial + .14 * torch.tanh(delta)
            transport = sinkhorn_with_dustbin(curve, points)
            smooth = torch.diff(curve, n=2, dim=1).square().mean()
            drift = torch.tanh(delta).square().mean()
            loss = transport + .04 * smooth + .002 * drift
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            value = float(loss.detach())
            history.append(value)
            if value < best_loss:
                best_loss, best_curve = value, curve.detach().clone()
        leaf_ids = np.flatnonzero(row["full"] & row["geometry"])
        leaf_ids = leaf_ids[leaf_ids > 0]
        truth = torch.from_numpy(row["curve"][leaf_ids]).to(device)
        before = manual_curve_error(initial, truth)
        after = manual_curve_error(best_curve, truth)
        rows.append({"source_index": row["source"], "supported_queries": len(chosen),
                     "points": len(points), "objective_before": history[0],
                     "objective_after": best_loss,
                     "manual_curve_before_m": before,
                     "manual_curve_after_m": after,
                     "distillation_error_m": distillation_error(best_curve),
                     "history": history})
    summary = {key: float(np.mean([row[key] for row in rows])) for key in (
        "objective_before", "objective_after", "manual_curve_before_m",
        "manual_curve_after_m", "distillation_error_m")}
    result = {"split": "validation only", "test_evaluated": False,
              "method": "entropic OT with 20% dustbin mass",
              "summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary,
                      "rows": [{k: v for k, v in row.items() if k != "history"}
                               for row in rows]}, indent=2))


if __name__ == "__main__":
    main()
