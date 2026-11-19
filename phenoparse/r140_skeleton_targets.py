"""Parse fitted maize skeletons and convert them into leaf-placement targets.

The 20-genotype corpus stores one eight-point stem curve followed by one
eight-point curve per leaf.  Source coordinates are Z-up; PhenoParse is Y-up.
Targets are expressed in a stem-local upright frame so global plant pose does
not leak into leaf azimuth, elevation, or attachment height.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .r130_stem_tilt import rotation_between


@dataclass(frozen=True)
class LeafTarget:
    points: np.ndarray
    attachment_height: float
    attachment_fraction: float
    length: float
    azimuth_deg: float
    elevation_deg: float
    droopiness: float


@dataclass(frozen=True)
class SkeletonTargets:
    stem: np.ndarray
    leaves: tuple[LeafTarget, ...]
    origin: np.ndarray
    rotation: np.ndarray


def _xyz_rows(block: str) -> np.ndarray:
    rows = []
    for line in block.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            rows.append([float(x) for x in fields])
        except ValueError:
            continue
    if len(rows) < 8:
        raise ValueError(f"expected eight XYZ rows, found {len(rows)}")
    # Metadata above the curve can also be numeric; the curve is always last.
    return np.asarray(rows[-8:], dtype=np.float64)


def _polyline_distance(point: np.ndarray, curve: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(curve - point, axis=1)))


def _curve_length(curve: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())


def _initial_direction(curve: np.ndarray) -> np.ndarray:
    """Robust leaf-base direction, skipping duplicated Bezier control points."""
    base = curve[0]
    for index in (2, 1, 3, 4):
        vector = curve[index] - base
        if np.linalg.norm(vector) > 1e-6:
            return vector
    return curve[-1] - base


def generator_azimuth_deg(direction: np.ndarray) -> float:
    """Descriptor azimuth: 0 degrees is +X and 90 degrees is +Z."""
    vector = np.asarray(direction, float)
    return float(np.degrees(np.arctan2(vector[2], vector[0])) % 360.0)


def parse_procedural_skeleton(path: str | Path) -> SkeletonTargets:
    text = Path(path).read_text(errors="replace").strip()
    blocks = [b for b in text.replace("\r\n", "\n").split("\n\n") if b.strip()]
    if not blocks:
        raise ValueError("empty procedural skeleton")
    first = blocks[0].splitlines()
    try:
        n_leaf = int(first[0].strip())
    except (ValueError, IndexError) as exc:
        raise ValueError("missing leaf count") from exc
    organ_blocks = ["\n".join(first[1:])] + blocks[1:]
    if len(organ_blocks) != n_leaf + 1:
        raise ValueError(f"declares {n_leaf} leaves but has {len(organ_blocks)-1} blocks")

    # Source (x,y,z), z-up -> model (x,z,y), y-up.
    curves = [_xyz_rows(b)[:, [0, 2, 1]] for b in organ_blocks]
    stem = curves[0]
    if stem[-1, 1] < stem[0, 1]:
        stem = stem[::-1].copy()
    origin = stem[0].copy()

    # A PCA direction is more stable than the endpoint chord when the fitted
    # stem contains duplicate Bezier control points.
    centered = stem - stem.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    if axis[1] < 0:
        axis = -axis
    rotation = rotation_between(axis, np.array([0.0, 1.0, 0.0]))
    stem_upright = (stem - origin) @ rotation.T
    stem_height = max(float(stem_upright[-1, 1]), float(np.ptp(stem_upright[:, 1])), 1e-6)

    targets = []
    for source_curve in curves[1:]:
        curve = source_curve.copy()
        if _polyline_distance(curve[-1], stem) < _polyline_distance(curve[0], stem):
            curve = curve[::-1].copy()
        curve = (curve - origin) @ rotation.T
        direction = _initial_direction(curve)
        horizontal = float(np.hypot(direction[0], direction[2]))
        azimuth = generator_azimuth_deg(direction)
        elevation = float(np.degrees(np.arctan2(direction[1], horizontal)))
        chord = curve[-1] - curve[0]
        chord_elevation = float(np.degrees(np.arctan2(
            chord[1], np.hypot(chord[0], chord[2]))))
        # ProcMaize's coefficient is approximately a negative bend angle.  This
        # bounded conversion is deliberately treated as a candidate, because the
        # real fitted curve and generator do not share a native curvature unit.
        droopiness = float(np.clip(-70.0 - (elevation - chord_elevation), -140.0, -30.0))
        attach = float(curve[0, 1])
        targets.append(LeafTarget(
            points=curve,
            attachment_height=attach,
            attachment_fraction=float(np.clip(attach / stem_height, 0.0, 1.25)),
            length=_curve_length(curve),
            azimuth_deg=azimuth,
            elevation_deg=elevation,
            droopiness=droopiness,
        ))
    targets.sort(key=lambda x: x.attachment_height)
    return SkeletonTargets(stem_upright, tuple(targets), origin, rotation)


def transform_to_skeleton_frame(points_y_up: np.ndarray,
                                skeleton: SkeletonTargets) -> np.ndarray:
    """Apply the skeleton's translation and stem-uprighting transform."""
    return (np.asarray(points_y_up, float) - skeleton.origin) @ skeleton.rotation.T


def circular_blend_deg(source: float, target: float, strength: float) -> float:
    delta = (float(target) - float(source) + 180.0) % 360.0 - 180.0
    return float((float(source) + float(strength) * delta) % 360.0)


def curve_coefficients(leaf: LeafTarget) -> np.ndarray:
    """Nine local residuals at 1/3, 2/3, and the tip, normalized by length."""
    curve = leaf.points
    segment = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segment)])
    total = max(float(arc[-1]), 1e-6)
    fractions = np.array([1/3, 2/3, 1.0])
    sampled = np.column_stack([
        np.interp(fractions * total, arc, curve[:, axis]) for axis in range(3)])
    angle = np.deg2rad(leaf.azimuth_deg)
    elevation = np.deg2rad(leaf.elevation_deg)
    radial = np.array([np.cos(angle), 0.0, np.sin(angle)])
    lateral = np.array([np.sin(angle), 0.0, -np.cos(angle)])
    direction = np.cos(elevation) * radial + np.sin(elevation) * np.array([0., 1., 0.])
    straight = curve[0] + fractions[:, None] * leaf.length * direction
    residual = (sampled - straight) / max(leaf.length, 1e-6)
    local = np.column_stack([residual @ radial, residual[:, 1], residual @ lateral])
    return np.clip(local, -1.5, 1.5).astype(np.float32).reshape(-1)


def monotone_match(predicted_heights: np.ndarray, targets: tuple[LeafTarget, ...],
                   gap_penalty: float = 0.22) -> list[tuple[int, int]]:
    """Order-preserving sequence alignment by normalized attachment height."""
    pred = np.asarray(predicted_heights, float)
    if not len(pred) or not targets:
        return []
    scale = max(float(np.max(pred)), max(t.attachment_height for t in targets), 1e-6)
    a = pred / scale
    b = np.asarray([t.attachment_height for t in targets]) / scale
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf)
    move = np.zeros((n + 1, m + 1), np.int8)
    dp[0, :] = np.arange(m + 1) * gap_penalty
    dp[:, 0] = np.arange(n + 1) * gap_penalty
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            values = (dp[i-1, j-1] + abs(a[i-1] - b[j-1]),
                      dp[i-1, j] + gap_penalty,
                      dp[i, j-1] + gap_penalty)
            move[i, j] = int(np.argmin(values))
            dp[i, j] = values[move[i, j]]
    pairs = []
    i, j = n, m
    while i and j:
        choice = int(move[i, j])
        if choice == 0:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif choice == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]
