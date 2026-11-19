"""Convert R246 leaf masks into guarded procedural centerline anchors."""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .r14_reconstruct import yaw
from .r169_continuous_refine import _physical_arrays
from .r195_balanced_leaf_refine import leaf_ribbons
from .r240_leaf_identity_reorder import reorder
from .r250_leaf_local_curve_train import LeafCurveModel, predict_curve


def mask_centerline(xyz: np.ndarray, axis: np.ndarray,
                    points: int = 12) -> np.ndarray | None:
    """Median leaf trajectory at increasing distance from the stem axis."""
    cloud = np.asarray(xyz, dtype=float)
    if len(cloud) < 18:
        return None
    radial = np.linalg.norm(cloud[:, [0, 2]] - axis, axis=1)
    if float(np.quantile(radial, .9) - np.quantile(radial, .1)) < .045:
        return None
    neighborhood = max(5, len(cloud) // 10)
    centers = []
    for quantile in np.linspace(.02, .98, points):
        target_radius = float(np.quantile(radial, quantile))
        selected = np.argsort(abs(radial - target_radius))[:neighborhood]
        centers.append(np.median(cloud[selected], axis=0))
    line = np.asarray(centers, dtype=np.float32)
    if float(np.linalg.norm(line[-1] - line[0])) < .06:
        return None
    return line


@torch.no_grad()
def match_mask_anchors(model, points: np.ndarray, leaves: list[dict],
                       spacing: np.ndarray, curves: np.ndarray,
                       height: float, yaw_deg: float, device: torch.device,
                       min_support: int = 18,
                       min_confidence: float = .45,
                       max_attachment_gap: float = .25,
                       max_curve_gap: float = .35,
                       curve_model: LeafCurveModel | None = None
                       ) -> tuple[list, dict]:
    """Match inferred visible-leaf traces to current procedural leaves."""
    if not len(leaves):
        return [], {"predicted_visible_count": 0, "accepted_anchors": 0,
                    "anchors": []}
    input_xyz = np.asarray(points, np.float32)
    selected = np.linspace(0, len(input_xyz) - 1,
                           min(1024, len(input_xyz))).round().astype(int)
    scan = input_xyz[selected]
    logits = model(torch.from_numpy(scan[None]).to(device))["organ_logits"][0]
    probability = logits.softmax(-1).cpu().numpy()
    raw = logits.argmax(-1).cpu().numpy()
    ordered = reorder(raw, scan, 0, False, "radial", min_points=6)
    stem = scan[raw == 0]
    if len(stem) < 10:
        band = scan[:, 1] <= np.quantile(scan[:, 1], .2)
        stem = scan[band]
    axis = np.median(stem[:, [0, 2]], axis=0)
    candidates = []
    for leaf_id in np.unique(ordered[ordered > 0]):
        mask = ordered == leaf_id
        if int(mask.sum()) < min_support:
            continue
        line = (predict_curve(curve_model, scan[mask], height, device)
                if curve_model is not None else mask_centerline(scan[mask], axis))
        if line is None:
            continue
        if (not np.all(np.isfinite(line)) or
                float(np.linalg.norm(line[-1] - line[0])) < .06):
            continue
        confidence = min(1., int(mask.sum()) / 50.) * float(
            np.mean(probability[mask].max(-1)))
        candidates.append({"leaf_id": int(leaf_id), "support": int(mask.sum()),
                           "confidence": confidence, "line": line})
    anchors: list = [None] * len(leaves)
    accepted = []
    if candidates:
        target = np.stack([item["line"] for item in candidates])
        target = yaw(target.reshape(-1, 3), -float(yaw_deg)).reshape(target.shape)
        target = torch.as_tensor(target, device=device, dtype=torch.float32)
        base = _physical_arrays(leaves, spacing, curves, device)
        current = leaf_ribbons(
            base["length"], base["width"], base["elevation"],
            base["azimuth"], base["attachment"], base["curves"],
            base["taper"], height).reshape(len(leaves), 24, 5, 3).mean(2)
        target_index = torch.linspace(0, 11, 12, device=device).round().long()
        current_index = torch.linspace(0, 23, 12, device=device).round().long()
        curve_gap = torch.linalg.vector_norm(
            current[:, None, current_index] - target[None, :, target_index],
            dim=-1).mean(-1)
        attachment_gap = (base["attachment"][:, None] - target[None, :, 0, 1]).abs()
        cost = curve_gap / max(float(height), 1e-6) + 2 * attachment_gap / max(
            float(height), 1e-6)
        row, col = linear_sum_assignment(cost.cpu().numpy())
        for leaf_index, candidate_index in zip(row, col):
            item = candidates[candidate_index]
            attach_fraction = float(attachment_gap[leaf_index, candidate_index] / height)
            curve_fraction = float(curve_gap[leaf_index, candidate_index] / height)
            if (item["confidence"] >= min_confidence
                    and attach_fraction <= max_attachment_gap
                    and curve_fraction <= max_curve_gap):
                anchors[int(leaf_index)] = (
                    current_index, target[candidate_index], item["confidence"])
                accepted.append({"leaf_index": int(leaf_index),
                                 "predicted_leaf_id": item["leaf_id"],
                                 "support": item["support"],
                                 "confidence": item["confidence"],
                                 "attachment_gap_fraction": attach_fraction,
                                 "curve_gap_fraction": curve_fraction})
    return anchors, {"predicted_visible_count": int(np.max(ordered, initial=0)),
                     "candidate_traces": len(candidates),
                     "curve_source": "learned" if curve_model is not None else "radial",
                     "accepted_anchors": len(accepted), "anchors": accepted,
                     "min_support": min_support,
                     "min_confidence": min_confidence,
                     "max_attachment_gap": max_attachment_gap,
                     "max_curve_gap": max_curve_gap}
