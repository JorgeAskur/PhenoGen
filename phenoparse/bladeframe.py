"""A sign-consistent blade frame, and the shape profiles it makes measurable.

Every earlier gate described a leaf in its raw PCA frame. Principal axes are
defined only up to sign, so the blade axis pointed base->tip on one leaf and
tip->base on the next, at random. Magnitudes (extent, amplitude, frequency)
survive that; anything with a direction or an origin does not -- which is why
wave phase read as pure noise and blade torsion could not be measured at all.

Here the frame is pinned:

  e0  along the blade, oriented base -> tip (base = the end nearer the stem axis)
  e2  the blade normal, oriented to have a non-negative world-Y component
  e1  = e2 x e0, completing a right-handed frame

With an origin at the base and a fixed handedness, the cross-section orientation
at each station along the blade is comparable between leaves, so accumulated
torsion is a real quantity rather than an artefact of eigenvector sign.
"""
from __future__ import annotations

import numpy as np

N_STATIONS = 96


def blade_frame(pts: np.ndarray, stem_xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (axes, local coords) with axes rows e0/e1/e2 and origin at the base.

    `stem_xz` is the stem axis position in the world XZ plane; the blade end
    closer to it is the base.
    """
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    e0, e2 = vt[0], vt[2]

    # orient e0 base -> tip: compare the two ends' distance to the stem axis
    proj = (pts - c) @ e0
    lo_end = pts[proj <= np.percentile(proj, 5)].mean(axis=0)
    hi_end = pts[proj >= np.percentile(proj, 95)].mean(axis=0)
    d_lo = np.hypot(lo_end[0] - stem_xz[0], lo_end[2] - stem_xz[1])
    d_hi = np.hypot(hi_end[0] - stem_xz[0], hi_end[2] - stem_xz[1])
    if d_lo > d_hi:                      # the "hi" end is the base -> flip
        e0 = -e0

    if e2[1] < 0:                        # normal points up
        e2 = -e2
    e2 = e2 - np.dot(e2, e0) * e0
    n = np.linalg.norm(e2)
    e2 = e2 / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(e2, e0)

    axes = np.stack([e0, e1, e2])
    local = (pts - c) @ axes.T
    local[:, 0] -= local[:, 0].min()      # origin at the base
    return axes, local


def station_profiles(local: np.ndarray, n: int = N_STATIONS):
    """Per-station cross-section summaries along the blade.

    Returns (width, centre1, centre2, angle): the cross-blade extent, the
    cross-section centroid in the two transverse axes, and the orientation of the
    cross-section's principal transverse direction. `angle` is what carries twist.
    """
    s = local[:, 0]
    span = max(float(np.ptp(s)), 1e-9)
    b = np.clip(((s - s.min()) / span * n).astype(int), 0, n - 1)

    width = np.full(n, np.nan)
    c1 = np.full(n, np.nan)
    c2 = np.full(n, np.nan)
    ang = np.full(n, np.nan)
    for k in range(n):
        sel = local[b == k]
        if len(sel) < 4:
            continue
        width[k] = float(np.ptp(sel[:, 1]))
        c1[k], c2[k] = sel[:, 1].mean(), sel[:, 2].mean()
        # principal transverse direction of this cross-section
        d = sel[:, 1:] - sel[:, 1:].mean(axis=0)
        cov = d.T @ d
        w, v = np.linalg.eigh(cov)
        u = v[:, int(np.argmax(w))]
        if u[0] < 0:                      # resolve the remaining +-u ambiguity
            u = -u
        ang[k] = float(np.arctan2(u[1], u[0]))

    idx = np.arange(n)
    out = []
    for arr in (width, c1, c2, ang):
        good = np.isfinite(arr)
        if good.sum() >= 2:
            arr = arr.copy()
            arr[~good] = np.interp(idx[~good], idx[good], arr[good])
        else:
            arr = np.zeros(n)
        out.append(arr)
    return out


def stem_centerline(stem_pts: np.ndarray, n: int = 40) -> np.ndarray:
    """Centroid of the stem cross-section per height bin, ordered bottom to top."""
    y = stem_pts[:, 1]
    span = max(float(np.ptp(y)), 1e-9)
    b = np.clip(((y - y.min()) / span * n).astype(int), 0, n - 1)
    line = []
    for k in range(n):
        sel = stem_pts[b == k]
        if len(sel) >= 3:
            line.append(sel.mean(axis=0))
    return np.asarray(line) if len(line) >= 3 else np.zeros((0, 3))


def stem_local_features(line: np.ndarray, y_attach: float) -> dict[str, float]:
    """Stem tangent and curvature in the neighbourhood of one leaf's attachment.

    `stemInclinationDeg` bends the stem segment immediately below its leaf, so the
    signal lives in the local tangent -- not anywhere in the blade, which is the
    only geometry the earlier gate looked at.
    """
    if len(line) < 5:
        return {f"stem_{k}": 0.0 for k in
                ("tilt", "tilt_below", "tilt_above", "dtilt", "curv", "dx", "dz", "rel_h")}

    ys = line[:, 1]
    j = int(np.argmin(np.abs(ys - y_attach)))
    lo, hi = max(0, j - 2), min(len(line) - 1, j + 2)

    def tilt(a: int, b: int) -> tuple[float, float, float]:
        if b <= a:
            return 0.0, 0.0, 0.0
        v = line[b] - line[a]
        h = np.hypot(v[0], v[2])
        return float(np.degrees(np.arctan2(h, abs(v[1]) + 1e-12))), float(v[0]), float(v[2])

    t_all, dx, dz = tilt(lo, hi)
    t_below, _, _ = tilt(lo, j)
    t_above, _, _ = tilt(j, hi)
    if len(line) >= 3:
        d2 = line[2:] - 2 * line[1:-1] + line[:-2]
        curv = float(np.linalg.norm(d2[min(max(j - 1, 0), len(d2) - 1)]))
    else:
        curv = 0.0

    return {
        "stem_tilt": t_all, "stem_tilt_below": t_below, "stem_tilt_above": t_above,
        "stem_dtilt": t_above - t_below, "stem_curv": curv,
        "stem_dx": dx, "stem_dz": dz,
        "stem_rel_h": float((y_attach - ys.min()) / max(np.ptp(ys), 1e-9)),
    }
