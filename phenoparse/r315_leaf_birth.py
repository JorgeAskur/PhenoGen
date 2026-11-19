"""Gated leaf birth: add leaves where the scan is still uncovered (R315).

After R313, a sixth of mature plants' real surface is still uncovered and 38%
of top-whorl leaves are missed.  This module proposes leaves the fitted
program lacks, from two sources:

* **residual blades**: selection-view points more than 5 cm from the model's
  visible surface are split into 3-D pieces with the R311 blade detector
  (without the near-stem start requirement, since a missed leaf's base is
  often hidden behind covered leaves) and traced back to the stem;
* **whorl blades**: the R311 detector re-run on the upper 40% of the plant with
  finer pieces that may start further from the stem.  Tuned on the
  training-genotype plants, it raises top-third recall from 48% to 65% but its
  precision falls from 59% to 45%, so its detections are never inserted
  without the exact-render gate.

Candidates that match an existing leaf (within 4 cm of height and 25° of
azimuth) are dropped.  The evaluator inserts the rest one at a time, refits,
and keeps a leaf only if the exact render improves the selection-view score.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.spatial import cKDTree

from .r311_leaf_emergence import base_angle, detect_blades

RESIDUAL = {"rho_min": .04, "max_root_rho": None, "min_points": 60, "min_reach": .10}
WHORL = {"rho_min": .03, "voxel": .006, "max_root_rho": .15, "min_reach": .06,
         "min_points": 25, "root_span": .06}
WHORL_FROM = .6      # fraction of plant height above which whorl blades are sought
UNCOVERED_M = .05


def _near(f: dict, heights, azimuths, height_tol=.04, azimuth_tol=25.) -> bool:
    return any(abs(f["height"] - h) < height_tol
               and abs((f["azimuth_deg"] - a + 180) % 360 - 180) < azimuth_tol
               for h, a in zip(heights, azimuths))


def distinct_support(found: dict, selection: np.ndarray,
                     model_points: np.ndarray, straightened: np.ndarray,
                     distance: float = .03) -> dict:
    """Evidence that a whorl candidate follows a blade absent from the model.

    Count points farther than ``distance`` from the exact rendered hull, and
    require this evidence to continue through several radial bands. A point
    cloud near an existing blade can have large raw support without supporting
    a distinct new leaf.
    """
    indices = np.asarray(found['point_indices'], dtype=int)
    if not len(indices):
        return {'unique_support': 0, 'unique_fraction': 0., 'unique_bands': 0}
    gap = cKDTree(np.asarray(model_points, float)).query(
        np.asarray(selection, float)[indices])[0]
    unique = gap >= distance
    rho = np.hypot(straightened[indices, 0], straightened[indices, 2])
    band = np.floor((rho - rho.min()) / .02).astype(int)
    bands = sum((unique & (band == value)).sum() >= 3 for value in np.unique(band))
    return {'unique_support': int(unique.sum()),
            'unique_fraction': float(unique.mean()), 'unique_bands': int(bands)}


def distinct_enough(evidence: dict) -> bool:
    """Conservative whorl gate; other sources keep the R315 residual gate."""
    return (evidence['unique_support'] >= 20 and
            evidence['unique_fraction'] >= .20 and
            evidence['unique_bands'] >= 3)


def birth_required_gain(distribution: np.ndarray, current_count: int,
                        base_gain: float, weight: float) -> float:
    """Charge an extra leaf for disagreement with the network count posterior."""
    if weight <= 0:
        return base_gain
    probability = np.asarray(distribution, float)
    if current_count + 1 >= len(probability):
        return float('inf')
    nll_increase = np.log((probability[current_count] + 1e-12) /
                          (probability[current_count + 1] + 1e-12))
    return float(base_gain + weight * max(0., nll_increase))


def candidates(model_points: np.ndarray, selection: np.ndarray, straightened: np.ndarray,
               stem_radius: float, heights, azimuths, whorl: bool = True,
               distinct_whorl: bool = False) -> list[dict]:
    """Candidate new leaves, best supported first.

    ``model_points`` is the model's surface visible in the fit views,
    ``selection`` the fit-view observation and ``straightened`` the same points
    straightened about the stem (row-aligned with ``selection``).
    """
    gap = cKDTree(np.asarray(model_points, float)).query(np.asarray(selection, float))[0]
    uncovered = np.asarray(straightened, float)[gap > UNCOVERED_M]
    found = []
    if len(uncovered) >= RESIDUAL["min_points"]:
        found += [dict(f, source="residual") for f in detect_blades(uncovered, stem_radius, **RESIDUAL)]
    if whorl:
        s = np.asarray(straightened, float)
        top_indices = np.flatnonzero(s[:, 1] >= s[:, 1].min() + WHORL_FROM * np.ptp(s[:, 1]))
        top = s[top_indices]
        whorl_found = detect_blades(top, stem_radius, **WHORL,
                                   include_indices=distinct_whorl)
        for f in whorl_found:
            f = dict(f, source="whorl")
            if distinct_whorl:
                f['point_indices'] = top_indices[
                    np.asarray(f.pop('component_indices'), dtype=int)]
                f.update(distinct_support(f, selection, model_points, s))
                if not distinct_enough(f):
                    continue
            found.append(f)
    kept = []
    for f in sorted(found, key=lambda f: -f.get('unique_support', f["support"])):
        if _near(f, heights, azimuths):
            continue
        if _near(f, [k["height"] for k in kept], [k["azimuth_deg"] for k in kept]):
            continue
        kept.append(f)
    return kept


def insert_leaf(leaves: list[dict], spacing: np.ndarray, curves: np.ndarray,
                present: np.ndarray, angles, found: dict,
                angle_mode: str = "mean"):
    """Program with one more leaf at a candidate's height and azimuth.

    The new leaf copies the parameters and shape of the leaf nearest in height.
    Returns leaves, spacing, curves, present and base-angle targets.
    """
    heights = list(np.cumsum(np.asarray(spacing, float)))
    leaves = copy.deepcopy(list(leaves))
    curves = [np.asarray(c, float).copy() for c in np.asarray(curves).reshape(len(leaves), -1)]
    present = list(np.asarray(present, bool))
    angles = list(np.full(len(leaves), np.nan) if angles is None else np.asarray(angles, float))
    near = int(np.argmin([abs(h - found["height"]) for h in heights]))
    leaf = copy.deepcopy(leaves[near])
    leaf["leafAzimuthDeg"] = float(found["azimuth_deg"])
    at = int(np.searchsorted(heights, found["height"]))
    leaves.insert(at, leaf)
    heights.insert(at, float(found["height"]))
    curves.insert(at, curves[near].copy())
    present.insert(at, True)
    angles.insert(at, base_angle(found, mode=angle_mode))
    h = np.maximum.accumulate(np.maximum(np.asarray(heights), .005)
                              + np.arange(len(heights)) * 1e-4)
    return (leaves, np.maximum(np.diff(np.concatenate([[0.], h])), .005),
            np.asarray(curves), np.asarray(present, bool), np.asarray(angles, float))
