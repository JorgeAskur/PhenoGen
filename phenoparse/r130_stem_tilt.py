"""Estimate and remove global stem tilt from an unlabelled plant cloud."""
from __future__ import annotations

import numpy as np

from .r14_reconstruct import canonical


def _robust_line(y: np.ndarray, value: np.ndarray) -> tuple[float, float]:
    """Iteratively trimmed line fit, returning slope and intercept."""
    keep = np.isfinite(y) & np.isfinite(value)
    coef = np.array([0.0, float(np.median(value[keep]))])
    for _ in range(5):
        if keep.sum() < 4:
            break
        coef = np.polyfit(y[keep], value[keep], 1)
        residual = value - np.polyval(coef, y)
        scale = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        keep = np.abs(residual) <= max(0.012, 2.5 * scale)
    return float(coef[0]), float(coef[1])


def estimate_stem_tilt(points: np.ndarray, bins: int = 24,
                       max_height_fraction: float = 0.72,
                       tracking_radius: float = 0.09) -> dict:
    """Track the dense central axis through height slices of an unlabelled cloud.

    The estimate deliberately uses only the lower 72% of the plant, where the
    stem is present and the tassel cannot dominate.  A local median follows the
    axis from the base upward; robust line fits reject leaf bases that cross the
    tracking cylinder.
    """
    q = canonical(np.asarray(points, dtype=float))
    height = float(np.ptp(q[:, 1]))
    if len(q) < 200 or height <= 1e-6:
        return {"slope_x": 0.0, "slope_z": 0.0, "magnitude_deg": 0.0,
                "direction_deg": 0.0, "quality": 0.0, "centers": []}

    edges = np.linspace(0.025 * height, max_height_fraction * height, bins + 1)
    centers: list[list[float]] = []
    predicted = np.zeros(2)
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = q[(q[:, 1] >= lo) & (q[:, 1] < hi)]
        if len(band) < 20:
            continue
        radial = np.linalg.norm(band[:, [0, 2]] - predicted, axis=1)
        local = band[radial <= tracking_radius]
        if len(local) < 20:
            local = band[radial <= 1.6 * tracking_radius]
        if len(local) < 20:
            continue
        center = np.median(local[:, [0, 2]], axis=0)
        ymid = float(np.median(local[:, 1]))
        centers.append([ymid, float(center[0]), float(center[1])])
        if len(centers) >= 4:
            c = np.asarray(centers)
            sx, ix = _robust_line(c[:, 0], c[:, 1])
            sz, iz = _robust_line(c[:, 0], c[:, 2])
            predicted = np.array([sx * hi + ix, sz * hi + iz])
        else:
            predicted = center

    c = np.asarray(centers, float)
    if len(c) < 5:
        return {"slope_x": 0.0, "slope_z": 0.0, "magnitude_deg": 0.0,
                "direction_deg": 0.0, "quality": 0.0, "centers": centers}
    sx, ix = _robust_line(c[:, 0], c[:, 1])
    sz, iz = _robust_line(c[:, 0], c[:, 2])
    fit = np.column_stack([sx * c[:, 0] + ix, sz * c[:, 0] + iz])
    residual = np.linalg.norm(c[:, 1:] - fit, axis=1)
    quality = float(np.clip(1.0 - np.median(residual) / tracking_radius, 0.0, 1.0))
    magnitude = float(np.degrees(np.arctan(np.hypot(sx, sz))))
    direction = float(np.degrees(np.arctan2(sz, sx)) % 360.0)
    return {"slope_x": sx, "slope_z": sz, "magnitude_deg": magnitude,
            "direction_deg": direction, "quality": quality,
            "centers": c.tolist()}


def axis_vector(estimate: dict, strength: float = 1.0) -> np.ndarray:
    v = np.array([float(estimate["slope_x"]) * strength, 1.0,
                  float(estimate["slope_z"]) * strength])
    return v / np.linalg.norm(v)


def capped_estimate(estimate: dict, maximum_deg: float = 12.0,
                    minimum_quality: float = 0.65) -> dict:
    """Return a copy with unreliable or implausibly large tilt suppressed."""
    out = dict(estimate)
    if float(out.get("quality", 0.0)) < minimum_quality:
        out["slope_x"] = out["slope_z"] = 0.0
    norm = float(np.hypot(out["slope_x"], out["slope_z"]))
    cap = float(np.tan(np.deg2rad(maximum_deg)))
    if norm > cap:
        out["slope_x"] *= cap / norm
        out["slope_z"] *= cap / norm
    out["magnitude_deg"] = float(np.degrees(np.arctan(
        np.hypot(out["slope_x"], out["slope_z"]))))
    out["direction_deg"] = float(np.degrees(np.arctan2(
        out["slope_z"], out["slope_x"])) % 360.0) if out["magnitude_deg"] else 0.0
    return out


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rodrigues rotation mapping one unit vector onto another."""
    a = np.asarray(source, float); a /= np.linalg.norm(a)
    b = np.asarray(target, float); b /= np.linalg.norm(b)
    cross = np.cross(a, b); sine = np.linalg.norm(cross); cosine = float(a @ b)
    if sine < 1e-12:
        return np.eye(3) if cosine > 0 else np.diag([1.0, -1.0, -1.0])
    k = cross / sine
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + sine * K + (1.0 - cosine) * (K @ K)


def untilt(points: np.ndarray, estimate: dict, strength: float = 1.0) -> np.ndarray:
    """Canonicalize a cloud and rotate its estimated stem axis onto +Y."""
    q = canonical(np.asarray(points, float))
    rotation = rotation_between(axis_vector(estimate, strength), np.array([0., 1., 0.]))
    return q @ rotation.T


def apply_tilt(points: np.ndarray, estimate: dict, strength: float = 1.0) -> np.ndarray:
    """Rotate an upright generated cloud onto the measured stem axis."""
    q = canonical(np.asarray(points, float))
    rotation = rotation_between(np.array([0., 1., 0.]), axis_vector(estimate, strength))
    return q @ rotation.T
