"""Conservative observed-trajectory anchors from R246 point instances.

This avoids extrapolating a full leaf centerline from a partial view. Each
predicted instance is matched to one existing procedural leaf; only centerline
locations supported by multiple observed points become targets.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .r14_reconstruct import yaw
from .r169_continuous_refine import _physical_arrays
from .r195_balanced_leaf_refine import leaf_ribbons
from .r240_leaf_identity_reorder import reorder


def observed_curve_bins(points: np.ndarray, centerline: np.ndarray,
                        min_bin_points: int = 3, min_bins: int = 3
                        ) -> tuple[np.ndarray, np.ndarray] | None:
    """Return observed median points indexed along an existing centerline."""
    group = np.asarray(points, dtype=np.float32)
    curve = np.asarray(centerline, dtype=np.float32)
    if len(group) < min_bin_points * min_bins or curve.shape != (24, 3):
        return None
    owner = cdist(group, curve).argmin(1)
    indices, targets = [], []
    for index in range(1, 24):
        selected = group[owner == index]
        if len(selected) >= min_bin_points:
            indices.append(index)
            targets.append(np.median(selected, axis=0))
    if len(indices) < min_bins:
        return None
    return np.asarray(indices, dtype=np.int64), np.asarray(targets, dtype=np.float32)


@torch.no_grad()
def match_partial_mask_anchors(model, points: np.ndarray, leaves: list[dict],
                               spacing: np.ndarray, curves: np.ndarray,
                               height: float, yaw_deg: float,
                               device: torch.device, min_support: int = 18,
                               min_confidence: float = .45,
                               max_attachment_gap: float = .25,
                               max_curve_gap: float = .35
                               ) -> tuple[list, dict]:
    """Match visible point groups, then anchor only their supported segments."""
    anchors: list = [None] * len(leaves)
    if not leaves:
        return anchors, {"predicted_visible_count": 0, "candidate_groups": 0,
                         "accepted_anchors": 0, "anchors": []}
    input_xyz = np.asarray(points, np.float32)
    selected = np.linspace(0, len(input_xyz) - 1,
                           min(1024, len(input_xyz))).round().astype(int)
    scan = input_xyz[selected]
    logits = model(torch.from_numpy(scan[None]).to(device))["organ_logits"][0]
    probability = logits.softmax(-1).cpu().numpy()
    raw = logits.argmax(-1).cpu().numpy()
    ordered = reorder(raw, scan, 0, False, "radial", min_points=6)
    rotated = yaw(scan, -float(yaw_deg)).astype(np.float32)
    stem = scan[raw == 0]
    if len(stem) < 10:
        stem = scan[scan[:, 1] <= np.quantile(scan[:, 1], .2)]
    axis = np.median(stem[:, [0, 2]], axis=0)
    candidates = []
    for leaf_id in np.unique(ordered[ordered > 0]):
        mask = ordered == leaf_id
        if int(mask.sum()) < min_support:
            continue
        group = rotated[mask]
        radial = np.linalg.norm(scan[mask][:, [0, 2]] - axis, axis=1)
        near = np.argsort(radial)[:max(4, len(radial) // 10)]
        root_height = float(np.median(group[near, 1]))
        confidence = min(1., int(mask.sum()) / 50.) * float(
            np.mean(probability[mask].max(-1)))
        candidates.append({"leaf_id": int(leaf_id), "support": int(mask.sum()),
                           "confidence": confidence, "group": group,
                           "root_height": root_height})
    accepted = []
    if candidates:
        base = _physical_arrays(leaves, spacing, curves, device)
        centerlines = leaf_ribbons(
            base["length"], base["width"], base["elevation"],
            base["azimuth"], base["attachment"], base["curves"],
            base["taper"], height).reshape(len(leaves), 24, 5, 3).mean(2)
        current = centerlines.cpu().numpy()
        attachment = base["attachment"].cpu().numpy()
        distance = np.empty((len(leaves), len(candidates)), dtype=np.float32)
        gap = np.empty_like(distance)
        for i, curve in enumerate(current):
            for j, item in enumerate(candidates):
                nearest = cdist(item["group"], curve).min(1)
                distance[i, j] = float(np.mean(np.sort(nearest)[:max(6, int(.8 * len(nearest)))]))
                gap[i, j] = abs(float(attachment[i]) - item["root_height"])
        cost = distance / max(height, 1e-6) + 2 * gap / max(height, 1e-6)
        row, col = linear_sum_assignment(cost)
        for leaf_index, candidate_index in zip(row, col):
            item = candidates[candidate_index]
            attach_fraction = float(gap[leaf_index, candidate_index] / height)
            curve_fraction = float(distance[leaf_index, candidate_index] / height)
            observed = observed_curve_bins(item["group"], current[leaf_index])
            if (observed is None or item["confidence"] < min_confidence
                    or attach_fraction > max_attachment_gap
                    or curve_fraction > max_curve_gap):
                continue
            indices, target = observed
            anchors[int(leaf_index)] = (
                torch.as_tensor(indices, device=device),
                torch.as_tensor(target, device=device), item["confidence"])
            accepted.append({"leaf_index": int(leaf_index),
                             "predicted_leaf_id": item["leaf_id"],
                             "support": item["support"],
                             "supported_bins": len(indices),
                             "confidence": item["confidence"],
                             "attachment_gap_fraction": attach_fraction,
                             "curve_gap_fraction": curve_fraction})
    return anchors, {"predicted_visible_count": int(np.max(ordered, initial=0)),
                     "candidate_groups": len(candidates),
                     "accepted_anchors": len(accepted), "anchors": accepted,
                     "min_support": min_support,
                     "min_confidence": min_confidence,
                     "max_attachment_gap": max_attachment_gap,
                     "max_curve_gap": max_curve_gap}
