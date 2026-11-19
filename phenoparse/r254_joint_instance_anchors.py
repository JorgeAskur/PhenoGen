"""Bind R253 query masks and trajectories to procedural leaf anchors."""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .r14_reconstruct import yaw
from .r169_continuous_refine import _physical_arrays
from .r195_balanced_leaf_refine import leaf_ribbons
from .r256_curve_guided_mask_audit import curve_guided_logits
from .r269_optimal_transport_fit import sinkhorn_with_dustbin
from .r278_equivariant_consensus import consensus_output


@torch.no_grad()
def match_joint_anchors(model, points: np.ndarray, leaves: list[dict],
                        spacing: np.ndarray, curves: np.ndarray,
                        height: float, yaw_deg: float, device: torch.device,
                        min_support: int = 18, min_confidence: float = .45,
                        max_attachment_gap: float = .25,
                        max_curve_gap: float = .35,
                        curve_weight: float = 0., curve_radius: float = .06,
                        presence_weight: float = 0.,
                        transport_steps: int = 0,
                        transport_lr: float = .025,
                        rotation_consensus: bool = False) -> tuple[list, dict]:
    if not leaves:
        return [], {"predicted_visible_count": 0, "candidate_traces": 0,
                    "accepted_anchors": 0, "anchors": []}
    xyz = np.asarray(points, np.float32)
    selected = np.linspace(0, len(xyz) - 1, min(1024, len(xyz))).round().astype(int)
    scan = xyz[selected]
    scan_tensor = torch.from_numpy(scan[None]).to(device)
    height_tensor = torch.tensor([height], dtype=torch.float32, device=device)
    if rotation_consensus:
        original = model(scan_tensor, height_tensor)
        output = consensus_output(model, scan_tensor, height_tensor)[0]
        # Consensus is valuable for masks/counts, while the original-frame
        # trajectory remains better calibrated on reviewed validation curves.
        output["local_centerline"] = original["local_centerline"]
    else:
        output = model(scan_tensor, height_tensor)
    if curve_weight > 0 or presence_weight > 0:
        output["mask_logits"] = curve_guided_logits(
            output, scan_tensor, height_tensor, curve_weight, curve_radius,
            presence_weight)
    probability = output["mask_logits"][0].softmax(-1)
    assignment = probability.argmax(-1)
    present = 1. - output["state_probability"][0, :, 0]
    predicted_curve = output["local_centerline"][0] * height
    candidates = []
    for query in range(predicted_curve.shape[0]):
        mask = assignment == query + 1
        support = int(mask.sum())
        if support < min_support:
            continue
        confidence = min(1., support / 50.) * float(probability[mask, query + 1].mean())
        confidence *= float(present[query].clamp(0., 1.))
        line = predicted_curve[query]
        if (not torch.isfinite(line).all() or
                float(torch.linalg.vector_norm(line[-1] - line[0])) < .06):
            continue
        candidates.append({"query": query, "support": support,
                           "confidence": confidence, "line": line})
    anchors: list = [None] * len(leaves)
    accepted = []
    if candidates:
        target = torch.stack([item["line"] for item in candidates])
        transport_before = transport_after = None
        if transport_steps > 0:
            normalized_target = target / max(float(height), .1)
            foliage = assignment > 0
            observed = scan_tensor[0, foliage] / max(float(height), .1)
            if len(observed) > 512:
                index = torch.linspace(0, len(observed) - 1, 512,
                                       device=device).round().long()
                observed = observed[index]
            with torch.enable_grad():
                delta = torch.zeros_like(normalized_target, requires_grad=True)
                optimizer = torch.optim.Adam([delta], lr=transport_lr)
                best_loss = float("inf"); best_target = normalized_target.detach()
                for _ in range(transport_steps):
                    proposal = normalized_target + .14 * torch.tanh(delta)
                    transport = sinkhorn_with_dustbin(proposal, observed)
                    smooth = torch.diff(proposal, n=2, dim=1).square().mean()
                    drift = torch.tanh(delta).square().mean()
                    loss = transport + .04 * smooth + .002 * drift
                    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                    value = float(loss.detach())
                    if transport_before is None:
                        transport_before = value
                    if value < best_loss:
                        best_loss = value; best_target = proposal.detach()
                transport_after = best_loss
                target = best_target * max(float(height), .1)
        target = yaw(target.cpu().numpy().reshape(-1, 3), -float(yaw_deg)).reshape(
            len(candidates), 12, 3)
        target = torch.as_tensor(target, device=device, dtype=torch.float32)
        base = _physical_arrays(leaves, spacing, curves, device)
        current = leaf_ribbons(base["length"], base["width"], base["elevation"],
                               base["azimuth"], base["attachment"], base["curves"],
                               base["taper"], height).reshape(len(leaves), 24, 5, 3).mean(2)
        current_index = torch.linspace(0, 23, 12, device=device).round().long()
        curve_gap = torch.linalg.vector_norm(
            current[:, None, current_index] - target[None], dim=-1).mean(-1)
        attachment_gap = (base["attachment"][:, None] - target[None, :, 0, 1]).abs()
        cost = (curve_gap + 2. * attachment_gap) / max(float(height), 1e-6)
        row, col = linear_sum_assignment(cost.cpu().numpy())
        for leaf_index, candidate_index in zip(row, col):
            item = candidates[candidate_index]
            attach_fraction = float(attachment_gap[leaf_index, candidate_index] / height)
            curve_fraction = float(curve_gap[leaf_index, candidate_index] / height)
            if (item["confidence"] >= min_confidence and
                    attach_fraction <= max_attachment_gap and
                    curve_fraction <= max_curve_gap):
                anchors[int(leaf_index)] = (
                    current_index, target[candidate_index], item["confidence"])
                accepted.append({"leaf_index": int(leaf_index),
                                 "query": int(item["query"]),
                                 "support": item["support"],
                                 "confidence": item["confidence"],
                                 "attachment_gap_fraction": attach_fraction,
                                 "curve_gap_fraction": curve_fraction})
    return anchors, {"predicted_visible_count": len(candidates),
                     "candidate_traces": len(candidates),
                     "curve_source": "R253 joint query",
                     "accepted_anchors": len(accepted), "anchors": accepted,
                     "min_support": min_support,
                     "min_confidence": min_confidence,
                     "curve_weight": curve_weight,
                     "curve_radius": curve_radius,
                     "presence_weight": presence_weight,
                     "transport_steps": transport_steps,
                     "transport_lr": transport_lr,
                     "rotation_consensus": rotation_consensus,
                     "transport_objective_before": (transport_before if candidates else None),
                     "transport_objective_after": (transport_after if candidates else None),
                     "max_attachment_gap": max_attachment_gap,
                     "max_curve_gap": max_curve_gap}
