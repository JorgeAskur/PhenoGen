"""Measure the real stem's centreline and thickness from the scan (R309).

R308 fits leaves around a straight, upright procedural stem standing at the
origin of the supplied frame.  That origin is the annotated skeleton's first
stem point, which often lies 2-6 cm beside the real stem, and real stems also
lean.  A slice through the real stem is a closed ring of sheath surface, so
this module finds that ring in successive height slices of the scan, starting
near the origin, and fits a low-order line through the ring centres.

``reference_stem_line`` runs the same tracker on the full ten-view scan; it is
used only to measure the selection-view estimate, never by a fit.
"""
from __future__ import annotations

import numpy as np


def fit_circle(xz: np.ndarray, radius_range=(.004, .03), trim: float = .008,
               rounds: int = 4) -> tuple[np.ndarray, float] | None:
    """Robust algebraic circle fit; returns (centre, radius) or None."""
    pts = np.asarray(xz, float)
    keep = np.ones(len(pts), bool)
    result = None
    for _ in range(rounds):
        if keep.sum() < 12:
            return result
        p = pts[keep]
        A = np.column_stack([2 * p, np.ones(len(p))])
        b = (p ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        centre = sol[:2]
        r2 = sol[2] + centre @ centre
        if not np.isfinite(r2) or r2 <= 0:
            return result
        radius = float(np.sqrt(r2))
        if not radius_range[0] <= radius <= radius_range[1]:
            return result
        result = (centre, radius)
        keep = np.abs(np.linalg.norm(pts - centre, axis=1) - radius) <= trim
    return result


def ring(xz: np.ndarray, seed: np.ndarray, search: float, rng: np.random.Generator,
         radius_range=(.006, .028), tol: float = .0025, trials: int = 400
         ) -> tuple[np.ndarray, float, float] | None:
    """Find the stem's cross-section: the best-supported, most closed circle.

    A slice through the stem is a ring or a wide arc of the sheath surface; a
    slice through a blade is a line or a shallow curve.  Circles through random
    point triples are scored by inlier count times angular coverage, so a
    closed ring beats a longer but open leaf edge.  Returns (centre, radius,
    coverage) or None.
    """
    xz = np.asarray(xz, float)
    xz = xz[np.linalg.norm(xz - seed, axis=1) <= search]
    if len(xz) < 30:
        return None
    if len(xz) > 1500:
        xz = xz[rng.choice(len(xz), 1500, replace=False)]
    tri = xz[rng.integers(0, len(xz), (trials, 3))]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    d = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1])
             + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = np.abs(d) > 1e-12
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    na, nb, nc = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (na * (b[:, 1] - c[:, 1]) + nb * (c[:, 1] - a[:, 1]) + nc * (a[:, 1] - b[:, 1])) / d
    uz = (na * (c[:, 0] - b[:, 0]) + nb * (a[:, 0] - c[:, 0]) + nc * (b[:, 0] - a[:, 0])) / d
    centre = np.column_stack([ux, uz])
    radius = np.linalg.norm(a - centre, axis=1)
    ok = (radius >= radius_range[0]) & (radius <= radius_range[1]) & (
        np.linalg.norm(centre - seed, axis=1) <= search)
    if not ok.any():
        return None
    best, best_score = None, 0.
    for ctr, rad in zip(centre[ok], radius[ok]):
        offset = xz - ctr
        dist = np.linalg.norm(offset, axis=1)
        inlier = np.abs(dist - rad) <= tol
        if inlier.sum() < 15:
            continue
        angle = np.arctan2(offset[inlier, 1], offset[inlier, 0])
        bins = np.bincount(((angle + np.pi) / (2 * np.pi) * 16).astype(int) % 16,
                           minlength=16)
        coverage = float((bins >= 2).mean())
        score = inlier.sum() * coverage ** 2
        if coverage >= .5 and score > best_score:
            best, best_score = (ctr, rad, coverage, inlier), score
    if best is None:
        return None
    ctr, rad, coverage, inlier = best
    refined = fit_circle(xz[inlier], radius_range, trim=tol)
    if refined is not None and np.linalg.norm(refined[0] - ctr) < .005:
        ctr, rad = refined
    return np.asarray(ctr, float), float(rad), coverage


def candidates(points: np.ndarray, height: float, top_fraction: float,
               step: float = .02, per_slice: int = 3, seed: int = 309,
               search0: float = .07, search_slope: float = .27) -> np.ndarray:
    """Up to ``per_slice`` ring candidates per height slice, searched in a cone
    around the origin wide enough for a few centimetres of base offset plus a
    lean of about 15 degrees.  Rows are (y, x, z, radius).  R314 widens the
    cone (``search0``, ``search_slope``) when the origin is only a rough guess."""
    rng = np.random.default_rng(seed)
    p = np.asarray(points, float)
    base = float(p[:, 1].min())
    out = []
    for y in base + np.arange(.02, top_fraction * height, step):
        band = p[np.abs(p[:, 1] - y) <= .006][:, [0, 2]]
        search = search0 + search_slope * (y - base)
        for _ in range(per_slice):
            found = ring(band, np.zeros(2), search, rng)
            if found is None:
                break
            centre, radius, _ = found
            out.append((y, centre[0], centre[1], radius))
            band = band[np.abs(np.linalg.norm(band - centre, axis=1) - radius) > .006]
    return np.asarray(out, float).reshape(-1, 4)


def consensus_line(c: np.ndarray, tol: float = .01, max_lean_deg: float = 20.,
                   trials: int = 2000, seed: int = 309) -> np.ndarray:
    """Inlier mask of the straight line supported by the most height slices."""
    if len(c) < 3:
        return np.zeros(len(c), bool)
    rng = np.random.default_rng(seed)
    max_slope = np.tan(np.radians(max_lean_deg))
    best, best_key = np.zeros(len(c), bool), (0, 0.)
    for _ in range(trials):
        i, j = rng.choice(len(c), 2, replace=False)
        dy = c[j, 0] - c[i, 0]
        if abs(dy) < .06:
            continue
        slope = (c[j, 1:3] - c[i, 1:3]) / dy
        if np.linalg.norm(slope) > max_slope:
            continue
        pred = c[i, 1:3] + np.outer(c[:, 0] - c[i, 0], slope)
        err = np.linalg.norm(c[:, 1:3] - pred, axis=1)
        inlier = err <= tol
        # one candidate per slice: keep the closest
        for y in np.unique(c[inlier, 0]):
            same = np.flatnonzero(inlier & (c[:, 0] == y))
            if len(same) > 1:
                inlier[same[np.argsort(err[same])[1:]]] = False
        key = (int(inlier.sum()), -float(err[inlier].sum()))
        if key > best_key:
            best, best_key = inlier, key
    return best


def _smooth(samples: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Robust polynomial x(y), z(y) through the ring centres."""
    y = samples[:, 0]
    coef = []
    for axis in (1, 2):
        v = samples[:, axis]
        keep = np.ones(len(y), bool)
        for _ in range(4):
            deg = min(degree, max(0, int(keep.sum()) - 2))
            c = np.polyfit(y[keep], v[keep], deg)
            r = np.abs(v - np.polyval(c, y))
            keep = r <= max(.004, 2.5 * 1.4826 * np.median(r[keep]))
        coef.append(np.pad(c, (degree + 1 - len(c), 0)))
    return coef[0], coef[1]


class StemLine:
    """x(y), z(y) of the stem axis, continued along its end tangent above the
    tracked range."""

    def __init__(self, cx, cz, y_max, radius, y_min=None):
        self.cx, self.cz, self.y_max, self.radius = cx, cz, float(y_max), radius
        # R313: when set, the line continues straight below the lowest ring
        # instead of following the polynomial down to the ground.
        self.y_min = None if y_min is None else float(y_min)

    def __call__(self, y):
        return self.at(y)

    def at(self, y):
        y = np.asarray(y, float)
        low = 0. if self.y_min is None else self.y_min
        inside = np.clip(y, low, self.y_max)
        base = np.stack([np.polyval(self.cx, inside), np.polyval(self.cz, inside)], -1)
        slope = lambda c, at: np.polyval(np.polyder(c), at) if len(c) > 1 else 0.
        extra = np.clip(y - self.y_max, 0., None)
        out = base + np.stack([slope(self.cx, self.y_max) * extra,
                               slope(self.cz, self.y_max) * extra], -1)
        if self.y_min is not None:
            below = np.clip(y, None, low) - low
            out = out + np.stack([slope(self.cx, low) * below,
                                  slope(self.cz, low) * below], -1)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "StemLine":
        return cls(np.asarray(data["cx"]), np.asarray(data["cz"]), data["y_max"],
                   data.get("radius"), data.get("y_min"))

    def to_dict(self):
        out = {"cx": list(map(float, self.cx)), "cz": list(map(float, self.cz)),
               "y_max": self.y_max, "radius": self.radius}
        if self.y_min is not None:
            out["y_min"] = self.y_min
        return out


def stem_line(points: np.ndarray, height: float, top_fraction: float = .7,
              seed: int = 309, extend_below: bool = False) -> tuple[StemLine, np.ndarray]:
    """Stem axis from the scan only: the line most ring candidates agree on.

    The line is refitted to its inlier rings, with a gentle quadratic term when
    at least 40 cm of stem supports it, and continues along its end tangent
    above the highest inlier ring.  Returns the line and the inlier rings.
    """
    c = candidates(points, height, top_fraction, seed=seed)
    inlier = consensus_line(c, seed=seed)
    a = c[inlier]
    if len(a) < 4:
        return StemLine(np.zeros(1), np.zeros(1), 0., None), a
    degree = 2 if np.ptp(a[:, 0]) >= .4 and len(a) >= 8 else 1
    cx, cz = _smooth(a, degree)
    return StemLine(cx, cz, float(a[:, 0].max()), float(np.median(a[:, 3])),
                    float(a[:, 0].min()) if extend_below else None), a


def reference_stem_line(points: np.ndarray, height: float, seed: int = 309
                        ) -> np.ndarray:
    """Inlier ring centres from the full ten-view scan (evaluation only)."""
    return stem_line(points, height, top_fraction=.9, seed=seed)[1]


def straighten(points: np.ndarray, line: StemLine | None) -> np.ndarray:
    """Shift every point sideways by the stem offset at its height, so the
    measured stem stands at x = z = 0 and leaves are fitted around it."""
    p = np.asarray(points, float).copy()
    if line is None:
        return p
    xz = line(p[:, 1])
    p[:, 0] -= xz[:, 0]
    p[:, 2] -= xz[:, 1]
    return p
