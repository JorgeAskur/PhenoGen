"""Locate the stem core in an unlabelled plant cloud (R308).

``canonical`` centres a cloud on the median of all points in its lowest fifth,
lower leaves included, so a plant whose lower leaves point one way is centred
beside its stem (R307).  The stem is instead the densest *vertical* structure:
a slice through it is a small ring or arc of fixed position from slice to
slice, while a slice through a blade is a line that moves with height.  This
module tracks the peak of a blurred occupancy map up the lower plant and fits a
robust line through the peaks.

Measured against the annotated skeleton stem (``r308_anchor_check``), this
detector is *worse* than ``canonical`` (median 28 vs 21 mm at the base), so the
R308 fit does not use it: the observation is already supplied with its stem
base at the origin, and the fix is to stop re-centring it
(``r195_balanced_leaf_refine.to_frame``).  ``compare_anchored`` scores in that
same frame.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .r130_stem_tilt import _robust_line


def _peak(xz: np.ndarray, near: np.ndarray | None, window: float,
          cell: float = .003, sigma_m: float = .008) -> np.ndarray | None:
    if near is not None:
        xz = xz[np.linalg.norm(xz - near, axis=1) <= window]
    if len(xz) < 15:
        return None
    lo = xz.min(0) - 3 * sigma_m
    shape = np.ceil((xz.max(0) + 3 * sigma_m - lo) / cell).astype(int) + 1
    grid = np.zeros(shape)
    index = ((xz - lo) / cell).astype(int)
    np.add.at(grid, (index[:, 0], index[:, 1]), 1.0)
    grid = gaussian_filter(grid, sigma_m / cell)
    i, j = np.unravel_index(np.argmax(grid), grid.shape)
    return lo + (np.array([i, j]) + .5) * cell


def stem_axis(points: np.ndarray, height: float | None = None,
              top_fraction: float = .45, bins: int = 18,
              window: float = .03) -> dict:
    """Stem position as ``x(y)``, ``z(y)`` lines, in the cloud's own frame.

    The lowest slices seed the track from a global density peak, since the stem
    dominates near the ground; later slices search within ``window`` of the
    line predicted from the peaks so far, so a crossing blade cannot pull the
    track away.
    """
    p = np.asarray(points, float)
    base = float(p[:, 1].min())
    height = float(np.ptp(p[:, 1])) if height is None else float(height)
    edges = base + np.linspace(.01, top_fraction, bins + 1) * height
    centres, predicted = [], None
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = p[(p[:, 1] >= lo) & (p[:, 1] < hi)]
        peak = _peak(band[:, [0, 2]], predicted, window if predicted is not None else 1.0)
        if peak is None:
            continue
        centres.append([.5 * (lo + hi), peak[0], peak[1]])
        c = np.asarray(centres)
        if len(c) >= 4:
            sx, ix = _robust_line(c[:, 0], c[:, 1])
            sz, iz = _robust_line(c[:, 0], c[:, 2])
            y = hi + .5 * (hi - lo)
            predicted = np.array([sx * y + ix, sz * y + iz])
        else:
            predicted = np.median(c[:, 1:], axis=0)
    c = np.asarray(centres, float)
    if len(c) < 4:
        centre = np.median(p[p[:, 1] <= base + .2 * height][:, [0, 2]], axis=0)
        return {"base_xz": centre, "slope_xz": np.zeros(2), "centres": c,
                "reliable": False}
    sx, ix = _robust_line(c[:, 0], c[:, 1])
    sz, iz = _robust_line(c[:, 0], c[:, 2])
    return {"base_xz": np.array([sx * base + ix, sz * base + iz]),
            "slope_xz": np.array([sx, sz]), "centres": c, "reliable": True}


def stem_anchored(points: np.ndarray, height: float | None = None) -> np.ndarray:
    """Translate a cloud so its detected stem base sits at x = z = 0.

    Height is left unchanged: the fitting frames already put the ground at the
    cloud's lowest point.
    """
    p = np.asarray(points, float).copy()
    axis = stem_axis(p, height)
    p[:, 0] -= axis["base_xz"][0]
    p[:, 2] -= axis["base_xz"][1]
    return p


def compare_anchored(ref: np.ndarray, gen: np.ndarray, steps: int = 24) -> dict:
    """``compare`` without the leaf-biased x/z re-centring (R308).

    Both clouds are taken in the frame they are supplied in, where the real
    scan's stem base and the procedural stem both sit at x = z = 0; only the
    ground is levelled.  The yaw search, subsampling and symmetric median
    Chamfer are exactly those of ``r14_reconstruct.compare``, so the two numbers
    differ only in how the clouds are centred.
    """
    from .r14_reconstruct import compare
    ref = np.asarray(ref, float).copy(); ref[:, 1] -= ref[:, 1].min()
    gen = np.asarray(gen, float).copy(); gen[:, 1] -= gen[:, 1].min()
    return compare(ref, gen, steps=steps, centre=False)
