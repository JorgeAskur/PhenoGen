"""Local attachment evidence and monotonic one-to-one leaf correspondence."""
from __future__ import annotations

import copy

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .r14_reconstruct import canonical
from .r130_stem_tilt import estimate_stem_tilt


def _axis_at(points: np.ndarray, y: np.ndarray) -> np.ndarray:
    estimate = estimate_stem_tilt(points)
    centers = np.asarray(estimate.get("centers", []), dtype=float)
    if centers.ndim != 2 or len(centers) < 2:
        return np.zeros((len(y), 2), dtype=float)
    order = np.argsort(centers[:, 0])
    centers = centers[order]
    return np.column_stack([
        np.interp(y, centers[:, 0], centers[:, 1]),
        np.interp(y, centers[:, 0], centers[:, 2])])


def detect_attachment_evidence(points: np.ndarray, expected_count: int,
                               bins: int = 128,
                               radial_range: tuple[float, float] = (.022, .14)
                               ) -> list[dict]:
    """Detect likely leaf bases as near-stem foliage density peaks.

    Only geometry visible in the selection views is used. Each result contains a
    height, local radial direction, and confidence. Missing evidence is handled by
    the assignment dustbin rather than by fabricating a peak for every leaf.
    """
    q = canonical(np.asarray(points, dtype=float))
    if len(q) < 200 or expected_count < 1:
        return []
    height = float(np.ptp(q[:, 1]))
    if height <= 1e-5:
        return []
    axis = _axis_at(q, q[:, 1])
    offset = q[:, [0, 2]] - axis
    radial = np.linalg.norm(offset, axis=1)
    lo, hi = radial_range
    hi = min(hi, .3 * height)
    mask = ((radial >= lo) & (radial <= hi)
            & (q[:, 1] >= .035 * height) & (q[:, 1] <= .96 * height))
    if mask.sum() < 80:
        return []
    y = q[mask, 1]
    r = radial[mask]
    edges = np.linspace(0., height, bins + 1)
    weights = np.exp(-(r - lo) / .04)
    histogram, _ = np.histogram(y, edges, weights=weights)
    smooth = gaussian_filter1d(histogram.astype(float), sigma=1.5)
    distance = max(2, bins // max(2 * expected_count, 1))
    prominence = max(float(smooth.max()) * .025, 1e-8)
    peaks, properties = find_peaks(smooth, distance=distance,
                                   prominence=prominence)
    if not len(peaks):
        return []
    keep = np.argsort(properties["prominences"])[::-1][:max(4, 2 * expected_count)]
    peaks = peaks[keep]
    prominences = properties["prominences"][keep]
    peak_max = max(float(prominences.max()), 1e-8)
    evidence = []
    window = max(.018, 2.5 * height / bins)
    masked_points = q[mask]
    masked_axis = axis[mask]
    masked_offset = offset[mask]
    masked_radial = radial[mask]
    for peak, prominence_value in zip(peaks, prominences):
        center = .5 * (edges[peak] + edges[peak + 1])
        local = np.abs(masked_points[:, 1] - center) <= window
        if local.sum() < 8:
            continue
        local_weight = np.exp(-(masked_radial[local] - lo) / .04)
        local_weight *= np.exp(-.5 * ((masked_points[local, 1] - center) / window) ** 2)
        target_y = float(np.average(masked_points[local, 1], weights=local_weight))
        unit = masked_offset[local] / np.maximum(masked_radial[local, None], 1e-8)
        direction = np.average(unit, axis=0, weights=local_weight)
        concentration = float(np.linalg.norm(direction))
        azimuth = float(np.degrees(np.arctan2(direction[1], direction[0])) % 360.)
        confidence = float(np.clip(.65 * prominence_value / peak_max
                                   + .35 * concentration, 0., 1.))
        evidence.append({"height": target_y, "height_fraction": target_y / height,
                         "azimuth_deg_observed": azimuth,
                         "confidence": confidence, "support": int(local.sum())})
    evidence.sort(key=lambda item: item["height"])
    return evidence


def monotonic_leaf_assignment(attachments: np.ndarray, azimuths_deg: np.ndarray,
                              evidence: list[dict], height: float,
                              yaw_deg: float = 0., dustbin_cost: float = .18,
                              azimuth_weight: float = .12) -> list[tuple[int, int]]:
    """Sequence-align ordered leaves to ordered evidence with a leaf dustbin."""
    attachment = np.asarray(attachments, dtype=float)
    azimuth = np.asarray(azimuths_deg, dtype=float)
    n, m = len(attachment), len(evidence)
    if n == 0 or m == 0:
        return []
    target_h = np.asarray([item["height"] for item in evidence])
    target_a = (np.asarray([item["azimuth_deg_observed"] for item in evidence])
                + float(yaw_deg)) % 360.
    confidence = np.asarray([item["confidence"] for item in evidence])
    dh = np.abs(attachment[:, None] - target_h[None]) / max(float(height), 1e-6)
    da = np.abs((azimuth[:, None] - target_a[None] + 180.) % 360. - 180.) / 180.
    pair = dh + azimuth_weight * da + .04 * (1. - confidence[None])

    dp = np.full((n + 1, m + 1), np.inf)
    action = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0] = 0.  # unused evidence carries no cost
    for i in range(1, n + 1):
        dp[i, 0] = i * dustbin_cost
        action[i, 0] = 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = (dp[i - 1, j] + dustbin_cost,
                       dp[i, j - 1],
                       dp[i - 1, j - 1] + pair[i - 1, j - 1])
            action[i, j] = int(np.argmin(choices)) + 1
            dp[i, j] = choices[action[i, j] - 1]
    matches = []
    i, j = n, m
    while i and j:
        choice = action[i, j]
        if choice == 3:
            if pair[i - 1, j - 1] < dustbin_cost:
                matches.append((i - 1, j - 1))
            i -= 1; j -= 1
        elif choice == 1:
            i -= 1
        else:
            j -= 1
    return matches[::-1]


def localize_program(leaves: list[dict], spacing: np.ndarray, evidence: list[dict],
                     height: float, yaw_deg: float, attachment_strength: float,
                     azimuth_strength: float, dustbin_cost: float = .18
                     ) -> tuple[list[dict], np.ndarray, dict]:
    """Move matched leaves toward local evidence while preserving leaf order."""
    out = copy.deepcopy(leaves)
    attachment = np.cumsum(np.asarray(spacing, dtype=float))
    azimuth = np.asarray([float(leaf["leafAzimuthDeg"]) for leaf in out])
    matches = monotonic_leaf_assignment(attachment, azimuth, evidence, height,
                                        yaw_deg=yaw_deg, dustbin_cost=dustbin_cost)
    revised = attachment.copy()
    corrections = []
    for leaf_index, evidence_index in matches:
        item = evidence[evidence_index]
        old_h = revised[leaf_index]
        revised[leaf_index] = ((1. - attachment_strength) * old_h
                               + attachment_strength * float(item["height"]))
        target_a = (float(item["azimuth_deg_observed"]) + yaw_deg) % 360.
        old_a = float(out[leaf_index]["leafAzimuthDeg"])
        delta = (target_a - old_a + 180.) % 360. - 180.
        out[leaf_index]["leafAzimuthDeg"] = (old_a + azimuth_strength * delta) % 360.
        corrections.append({"leaf": leaf_index, "evidence": evidence_index,
                            "height_before": float(old_h),
                            "height_target": float(item["height"]),
                            "azimuth_delta_deg": float(delta),
                            "confidence": float(item["confidence"])})
    revised = np.clip(revised, .005, max(.01, .98 * height))
    revised = np.maximum.accumulate(revised + np.arange(len(revised)) * .002)
    out_spacing = np.maximum(np.diff(np.concatenate([[0.], revised])), .005)
    return out, out_spacing, {"matches": corrections,
                              "matched": len(corrections),
                              "evidence_count": len(evidence)}
