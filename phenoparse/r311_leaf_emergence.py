"""Find where leaves leave the stem, from the scan alone (R311).

With the stem located (R309), the plant can be unrolled around it: every point
gets a height ``y``, an azimuth ``theta`` about the stem axis and a radial
distance ``rho`` from it.  The sheath hugs the stem; at the collar the blade
turns outward.  Points just outside the stem surface therefore form one blob
per leaf in the (y, theta) plane, starting at the leaf's collar height and at
its azimuth.  Blobs are kept only if a blade continues outward from them, so a
sheath bulge or a crossing leaf from above is not counted as a new leaf.

Detection uses the selection-view observation only.  The annotated skeleton is
used by ``evaluate`` to score detections and never by ``detect``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import linear_sum_assignment

Y_BIN, THETA_BINS = .01, 36


def unroll(points: np.ndarray) -> np.ndarray:
    """(y, theta in radians, rho) of points already straightened about the stem."""
    p = np.asarray(points, float)
    return np.column_stack([p[:, 1], np.arctan2(p[:, 2], p[:, 0]),
                            np.hypot(p[:, 0], p[:, 2])])


def local_3d_tangent(points: np.ndarray, rho: np.ndarray,
                     span: float = .08, bin_width: float = .01) -> tuple[float, float, int]:
    """Robust base elevation from radial-bin 3-D centres, with angular spread.

    Binning suppresses blade width and point-density imbalance. Pairwise
    directions between separated bins retain sideways travel, unlike a slope
    fitted only against radial distance. A large spread signals a crossing or
    a poorly observed collar; callers can then keep the R315 target.
    """
    points, rho = np.asarray(points, float), np.asarray(rho, float)
    if len(points) < 10:
        return float('nan'), float('inf'), 0
    low = float(rho.min())
    band = (rho >= low) & (rho < low + span)
    centers = []
    for index in range(int(np.ceil(span / bin_width))):
        mask = band & (rho >= low + index * bin_width) & (
            rho < low + (index + 1) * bin_width)
        if mask.sum() >= 3:
            centers.append(np.median(points[mask], axis=0))
    if len(centers) < 4:
        return float('nan'), float('inf'), len(centers)
    centers = np.asarray(centers)
    angles = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            step = centers[j] - centers[i]
            horizontal = float(np.hypot(step[0], step[2]))
            if horizontal >= .02:
                angles.append(float(np.degrees(np.arctan2(step[1], horizontal))))
    if len(angles) < 3:
        return float('nan'), float('inf'), len(centers)
    angle = float(np.median(angles))
    spread = float(1.4826 * np.median(np.abs(np.asarray(angles) - angle)))
    return angle, spread, len(centers)


def detect(points: np.ndarray, stem_radius: float, *, inner: float = .006,
           outer: float = .045, blade_min: float = .06, blade_max: float = .20,
           blur=(1.5, 1.0), threshold: float = .35, min_blade_points: int = 25,
           min_separation_m: float = .03) -> list[dict]:
    """Leaf emergences as dicts of attachment height, azimuth and support.

    ``points`` must be straightened so the stem stands at x = z = 0.
    """
    u = unroll(points)
    radius = stem_radius if stem_radius else .012
    base = float(u[:, 0].min())
    top = float(u[:, 0].max())
    near = u[(u[:, 2] >= radius + inner) & (u[:, 2] <= radius + outer)]
    if len(near) < 20:
        return []
    ny = int(np.ceil((top - base) / Y_BIN)) + 1
    grid = np.zeros((ny, THETA_BINS))
    iy = ((near[:, 0] - base) / Y_BIN).astype(int)
    it = (((near[:, 1] + np.pi) / (2 * np.pi)) * THETA_BINS).astype(int) % THETA_BINS
    np.add.at(grid, (iy, it), 1.)
    # wrap theta before blurring
    padded = np.concatenate([grid[:, -6:], grid, grid[:, :6]], axis=1)
    padded = gaussian_filter(padded, blur)
    density = padded[:, 6:-6]
    density /= max(density.max(), 1e-9)
    mask = density >= threshold
    labels, n = label(mask)
    # join components across the theta wrap
    for row in range(ny):
        a, b = labels[row, 0], labels[row, -1]
        if a and b and a != b:
            labels[labels == b] = a
    blade = u[(u[:, 2] >= blade_min) & (u[:, 2] <= blade_max)]
    found = []
    for k in np.unique(labels):
        if k == 0:
            continue
        cells = np.argwhere(labels == k)
        rows = cells[:, 0]
        lowest = rows.min()
        # azimuth from the lowest few rows, where the blade leaves the stem
        low = cells[rows <= lowest + 3]
        weights = density[low[:, 0], low[:, 1]]
        angle = (low[:, 1] + .5) / THETA_BINS * 2 * np.pi - np.pi
        theta = float(np.arctan2((weights * np.sin(angle)).sum(),
                                 (weights * np.cos(angle)).sum()))
        y0 = base + lowest * Y_BIN
        dtheta = np.angle(np.exp(1j * (blade[:, 1] - theta)))
        support = int(((np.abs(dtheta) <= np.radians(30)) & (blade[:, 0] >= y0 - .05)
                       & (blade[:, 0] <= y0 + .40)).sum())
        if support < min_blade_points:
            continue
        found.append({"height": float(y0), "azimuth_deg": float(np.degrees(theta) % 360),
                      "support": support, "cells": int(len(cells))})
    found.sort(key=lambda f: f["height"])
    # the same leaf split into two blobs close in height and azimuth
    merged = []
    for f in found:
        if merged and f["height"] - merged[-1]["height"] < min_separation_m and abs(
                (f["azimuth_deg"] - merged[-1]["azimuth_deg"] + 180) % 360 - 180) < 40:
            if f["support"] > merged[-1]["support"]:
                merged[-1] = {**f, "height": merged[-1]["height"]}
            continue
        merged.append(f)
    return merged


def detect_blades(points: np.ndarray, stem_radius: float, *, rho_min: float = .04,
                  rho_max: float = .25, voxel: float = .01, min_points: int = 40,
                  min_reach: float = .09, root_span: float = .08,
                  merge_height: float = .04, merge_azimuth: float = 25.,
                  max_root_rho: float | None = None,
                  include_indices: bool = False) -> list[dict]:
    """Leaf emergences from blades (R311 v2).

    Points 4-25 cm from the stem are split into 3-D connected pieces; away from
    the stem, different leaves rarely touch.  A piece that reaches at least
    ``min_reach`` from the stem is a blade.  Its attachment is found by fitting
    height against distance over its innermost ``root_span`` and extending the
    fit back to the stem surface; its azimuth is that of its innermost points.
    """
    from scipy.ndimage import label as label3d
    p = np.asarray(points, float)
    u = unroll(p)
    radius = stem_radius if stem_radius else .012
    keep = (u[:, 2] >= rho_min) & (u[:, 2] <= rho_max)
    q, uq = p[keep], u[keep]
    if len(q) < min_points:
        return []
    lo = q.min(0)
    idx = ((q - lo) / voxel).astype(int)
    grid = np.zeros(idx.max(0) + 1, dtype=bool)
    grid[tuple(idx.T)] = True
    labels, _ = label3d(grid, structure=np.ones((3, 3, 3)))
    point_label = labels[tuple(idx.T)]
    found = []
    for k in np.unique(point_label):
        member = point_label == k
        if member.sum() < min_points:
            continue
        m = uq[member]
        if m[:, 2].max() < min_reach:
            continue
        # a piece that starts far from the stem is the outer part of a blade
        if max_root_rho is not None and m[:, 2].min() > max_root_rho:
            continue
        inner = m[m[:, 2] <= m[:, 2].min() + root_span]
        if len(inner) < 10:
            continue
        # height versus distance from the stem, extended back to the stem surface
        slope, intercept = np.polyfit(inner[:, 2], inner[:, 0], 1)
        y0 = float(np.clip(intercept + slope * radius, inner[:, 0].min() - .12,
                           inner[:, 0].max()))
        closest = inner[inner[:, 2] <= inner[:, 2].min() + .02]
        theta = float(np.arctan2(np.sin(closest[:, 1]).mean(), np.cos(closest[:, 1]).mean()))
        # R315: the blade's rise near the stem, and over a longer radial span,
        # as elevation angles above horizontal
        wide = m[m[:, 2] <= m[:, 2].min() + .20]
        wide_slope = (np.polyfit(wide[:, 2], wide[:, 0], 1)[0] if len(wide) >= 10
                      and np.ptp(wide[:, 2]) > .03 else slope)
        angle3d, spread3d, bins3d = local_3d_tangent(q[member], m[:, 2])
        detection = {"height": y0, "azimuth_deg": float(np.degrees(theta) % 360),
                     "support": int(member.sum()), "reach": float(m[:, 2].max()),
                     "elevation_deg": float(np.degrees(np.arctan(slope))),
                     "elevation_wide_deg": float(np.degrees(np.arctan(wide_slope))),
                     "elevation_local_3d_deg": angle3d,
                     "local_3d_spread_deg": spread3d,
                     "local_3d_bins": bins3d}
        if include_indices:
            detection["component_indices"] = np.flatnonzero(keep)[member].tolist()
        found.append(detection)
    found.sort(key=lambda f: f["height"])
    merged = []
    for f in found:
        dup = next((g for g in merged if abs(f["height"] - g["height"]) < merge_height and abs(
            (f["azimuth_deg"] - g["azimuth_deg"] + 180) % 360 - 180) < merge_azimuth), None)
        if dup is not None:
            if f["support"] > dup["support"]:
                dup.update({k: v for k, v in f.items() if k != "height"})
            continue
        merged.append(dict(f))
    return merged


def match(found: list[dict], truth: list[tuple[float, float]], height_tol: float = .06,
          azimuth_tol: float = 60.) -> dict:
    """One-to-one matches between detections and annotated attachments."""
    if not found or not truth:
        return {"matched": 0, "height_err_mm": [], "azimuth_err_deg": []}
    cost = np.zeros((len(found), len(truth)))
    for i, f in enumerate(found):
        for j, (h, a) in enumerate(truth):
            dh = abs(f["height"] - h) / height_tol
            da = abs((f["azimuth_deg"] - a + 180) % 360 - 180) / azimuth_tol
            cost[i, j] = dh + da if dh <= 1 and da <= 1 else 1e6
    r, c = linear_sum_assignment(cost)
    keep = cost[r, c] < 1e6
    r, c = r[keep], c[keep]
    return {"matched": int(len(r)),
            "height_err_mm": [1000 * abs(found[i]["height"] - truth[j][0]) for i, j in zip(r, c)],
            "azimuth_err_deg": [abs((found[i]["azimuth_deg"] - truth[j][1] + 180) % 360 - 180)
                                for i, j in zip(r, c)]}


def prepared(row: dict, seed_offset: int = 0, cache: Path | None = None):
    """Straightened selection-view points, stem radius and annotated attachments."""
    from .geom import sample_surface
    from .r106_crossview_eval import SELECT_ANGLES, visible_reference
    from .r140_skeleton_targets import parse_procedural_skeleton
    from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
    from .r309_stem_line import stem_line, straighten
    seed = 203000 + int(row["source_index"]) + seed_offset
    path = cache / f"{row['source_index']}_{seed_offset}.npz" if cache else None
    if path is not None and path.exists():
        d = np.load(path)
        return d["points"], float(d["radius"]), [tuple(t) for t in d["truth"]]
    folder = Path(row["path"])
    sk = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
    real = mesh_in_skeleton_frame(folder / "plant_mesh.obj", sk)
    height = float(np.ptp(real.vertices[:, 1]))
    full = sample_surface(real, 240_000, seed=seed + 1000)
    obs = visible_reference(full, SELECT_ANGLES, 120_000, seed + 2000)
    line, _ = stem_line(obs, height, seed=seed)
    line = line if line.radius is not None else None
    points = straighten(obs, line)
    radius = line.radius if line else .012
    truth = []
    for leaf in sk.leaves:
        p0 = leaf.points[0]
        d = leaf.points[min(3, len(leaf.points) - 1)] - p0
        truth.append((float(p0[1]), float(np.degrees(np.arctan2(d[2], d[0])) % 360)))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, points=points, radius=radius, truth=np.asarray(truth).reshape(-1, 2))
    return points, radius, truth


def evaluate(rows: list[dict], seed_offset: int = 0, method: str = "blades",
             cache: Path | None = None, **kwargs) -> dict:
    out = []
    for row in rows:
        points, radius, truth = prepared(row, seed_offset, cache)
        finder = detect_blades if method == "blades" else detect
        found = finder(points, radius, **kwargs)
        m = match(found, truth)
        out.append({"source": row["source_index"], "genotype": row["genotype"],
                    "stage": row["stage"], "true_count": len(truth),
                    "detected": len(found), **m, "found": found, "truth": truth})
    return out


def summarize(results: list[dict]) -> dict:
    tc = np.array([r["true_count"] for r in results])
    dc = np.array([r["detected"] for r in results])
    m = np.array([r["matched"] for r in results])
    herr = [e for r in results for e in r["height_err_mm"]]
    aerr = [e for r in results for e in r["azimuth_err_deg"]]
    out = {"n": len(results), "count_mae": float(np.abs(dc - tc).mean()),
           "count_bias": float((dc - tc).mean()), "exact": int((dc == tc).sum()),
           "recall": float(m.sum() / max(tc.sum(), 1)),
           "precision": float(m.sum() / max(dc.sum(), 1)),
           "height_err_median_mm": float(np.median(herr)) if herr else None,
           "azimuth_err_median_deg": float(np.median(aerr)) if aerr else None}
    for st in (0, 1, 2):
        sel = [r for r in results if r["stage"] == st]
        if sel:
            s = np.array([[r["detected"], r["true_count"], r["matched"]] for r in sel])
            out[f"stage{st}"] = {"count_mae": float(np.abs(s[:, 0] - s[:, 1]).mean()),
                                 "recall": float(s[:, 2].sum() / s[:, 1].sum()),
                                 "precision": float(s[:, 2].sum() / max(s[:, 0].sum(), 1))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("splits/r311_attach_tuning.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--params", default="{}", help="JSON overrides for detect()")
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())["rows"]
    results = evaluate(rows, cache=args.cache, **json.loads(args.params))
    summary = summarize(results)
    print(json.dumps(summary, indent=1))
    args.out.write_text(json.dumps({"summary": summary, "rows": results}, indent=1))


if __name__ == "__main__":
    main()


# Settings chosen on the training-genotype tuning set (reports/r311_tuning_sweep).
TUNED = {"max_root_rho": .06, "merge_height": .04, "min_reach": .09, "min_points": 40}


def anchor_program(leaves: list[dict], spacing: np.ndarray, emergences: list[dict],
                   height_scale: float = .10, max_shift: float = .25,
                   azimuth_weight: float = .5, skip_cost: float = 1.,
                   return_matches: bool = False):
    """Move program leaves onto detected emergences (R312, architecture stage).

    Program slots and detections are aligned in height order by dynamic
    programming, so the leaf order is kept.  A matched leaf takes the detected
    attachment height and azimuth; unmatched leaves keep their relative place
    between the matched ones.  Returns leaves, spacing and the matched mask,
    plus the mapping {program leaf: detection} when ``return_matches`` is set.
    """
    import copy
    heights = np.cumsum(np.asarray(spacing, float))
    n, m = len(heights), len(emergences)
    out = copy.deepcopy(leaves)
    mask = np.zeros(n, bool)
    if n == 0 or m == 0:
        result = (out, np.asarray(spacing, float).copy(), mask)
        return result + ({},) if return_matches else result
    det_h = np.array([e["height"] for e in emergences])
    det_a = np.array([e["azimuth_deg"] for e in emergences])
    prog_a = np.array([float(l["leafAzimuthDeg"]) for l in leaves])

    def pair(i, j):
        dh = abs(heights[i] - det_h[j])
        if dh > max_shift:
            return np.inf
        da = abs((prog_a[i] - det_a[j] + 180) % 360 - 180) / 180
        return dh / height_scale + azimuth_weight * da

    cost = np.full((n + 1, m + 1), np.inf)
    move = np.zeros((n + 1, m + 1), int)
    cost[0, :] = np.arange(m + 1) * skip_cost
    cost[:, 0] = np.arange(n + 1) * skip_cost
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (cost[i - 1, j - 1] + pair(i - 1, j - 1),
                       cost[i - 1, j] + skip_cost, cost[i, j - 1] + skip_cost)
            move[i, j] = int(np.argmin(options))
            cost[i, j] = options[move[i, j]]
    matched = {}
    i, j = n, m
    while i > 0 and j > 0:
        if move[i, j] == 0:
            matched[i - 1] = j - 1; i, j = i - 1, j - 1
        elif move[i, j] == 1:
            i -= 1
        else:
            j -= 1
    new = heights.copy()
    anchors = sorted(matched)
    for i in anchors:
        new[i] = det_h[matched[i]]
        out[i]["leafAzimuthDeg"] = float(det_a[matched[i]])
        mask[i] = True
    if anchors:
        first, last = anchors[0], anchors[-1]
        for i in range(first):
            new[i] = heights[i] * new[first] / max(heights[first], 1e-6)
        for i in range(last + 1, n):
            new[i] = heights[i] + new[last] - heights[last]
        for a, b in zip(anchors[:-1], anchors[1:]):
            for i in range(a + 1, b):
                t = (heights[i] - heights[a]) / max(heights[b] - heights[a], 1e-6)
                new[i] = new[a] + t * (new[b] - new[a])
    new = np.maximum.accumulate(np.maximum(new, .005) + np.arange(n) * 1e-4)
    result = (out, np.maximum(np.diff(np.concatenate([[0.], new])), .005), mask)
    return result + (dict(matched),) if return_matches else result


def base_angle(emergence: dict, mode: str = "mean") -> float:
    """Measured base elevation of a detected blade, in radians (R315).

    The default is the mean of the near-stem and 20 cm radial slopes (R315).
    R317 adds an optional correction for a sharply dropping outer segment.
    NaN when the detection carries no slope.
    """
    if "elevation_deg" not in emergence:
        return float("nan")
    near = float(emergence["elevation_deg"])
    wide = float(emergence["elevation_wide_deg"])
    if mode == "mean":
        degrees = .5 * (near + wide)
    elif mode == "near_if_wide_drops":
        # R317: when the blade's outer 20 cm bends sharply downward, its
        # full-span slope is a poor estimate of the chord at the collar.
        # The 25-degree threshold was chosen on training-genotype leaves.
        degrees = near if near - wide >= 25. else .5 * (near + wide)
    elif mode == "local3d_confident":
        local = float(emergence.get("elevation_local_3d_deg", float('nan')))
        spread = float(emergence.get("local_3d_spread_deg", float('inf')))
        bins = int(emergence.get("local_3d_bins", 0))
        # The 7.8-degree collar-to-skeleton-chord offset was estimated on
        # 225 matched training-genotype leaves (R318), with genotype-held-out
        # validation. High angular spread falls back to the R315 mean.
        degrees = local - 7.8 if bins >= 4 and spread <= 12. and np.isfinite(local) \
            else .5 * (near + wide)
    else:
        raise ValueError(f"unknown emergence angle mode: {mode}")
    return float(np.radians(degrees))


def emergence_angles(n: int, matches: dict, emergences: list[dict],
                     mode: str = "mean") -> np.ndarray:
    """Per-leaf base-angle targets, NaN for leaves without a detection."""
    out = np.full(n, np.nan)
    for leaf, detection in matches.items():
        out[leaf] = base_angle(emergences[detection], mode=mode)
    return out


def anchor_and_insert(leaves: list[dict], spacing: np.ndarray, curves: np.ndarray,
                      present: np.ndarray, emergences: list[dict],
                      return_angles: bool = False,
                      angle_mode: str = "mean", drop_unmatched: bool = False):
    """``anchor_program``, then add a leaf at every detection left unmatched (R313).

    A detected blade with no program leaf is a leaf the count search left out;
    the fitted neighbour then stretches to cover it.  Each new leaf copies the
    parameters and shape of the program leaf nearest in height, takes the
    detected height and azimuth, and is inserted in height order.  Returns
    leaves, spacing, curves, present and the number inserted, plus per-leaf
    base-angle targets (R315) when ``return_angles`` is set.

    ``drop_unmatched`` (R369's D+L baseline) first removes every program leaf
    no detection anchored, so the result has exactly one leaf per detection.
    """
    import copy
    out, new_spacing, mask, matches = anchor_program(leaves, spacing, emergences,
                                                     return_matches=True)
    used = set(matches.values())
    angles = list(emergence_angles(len(out), matches, emergences,
                                   mode=angle_mode))
    heights = list(np.cumsum(new_spacing))
    curves = [np.asarray(c, float).copy() for c in np.asarray(curves).reshape(len(leaves), -1)]
    present = list(np.asarray(present, bool))
    if drop_unmatched and matches:
        keep = sorted(matches)
        out, heights, angles = [out[i] for i in keep], [heights[i] for i in keep], [angles[i] for i in keep]
        curves, present = [curves[i] for i in keep], [present[i] for i in keep]
    inserted = 0
    for index, e in enumerate(emergences):
        if index in used:
            continue
        if not out:
            break
        near = int(np.argmin([abs(h - e["height"]) for h in heights]))
        leaf = copy.deepcopy(out[near])
        leaf["leafAzimuthDeg"] = float(e["azimuth_deg"])
        at = int(np.searchsorted(heights, e["height"]))
        out.insert(at, leaf)
        heights.insert(at, float(e["height"]))
        curves.insert(at, curves[near].copy())
        present.insert(at, True)
        angles.insert(at, base_angle(e, mode=angle_mode))
        inserted += 1
    h = np.maximum.accumulate(np.maximum(np.asarray(heights), .005)
                              + np.arange(len(heights)) * 1e-4)
    spacing_out = np.maximum(np.diff(np.concatenate([[0.], h])), .005)
    result = (out, spacing_out, np.asarray(curves), np.asarray(present, bool), inserted)
    return result + (np.asarray(angles, float),) if return_angles else result
