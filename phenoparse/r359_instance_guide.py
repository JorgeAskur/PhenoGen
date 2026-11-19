"""R359: R344's detected leaves place the fit's leaves (instance-guided fitting).

R350 found that PhenoParse's remaining false leaves cover real scan points
with the wrong leaf: placement, not clean-up. On the 36 reviewed scans, 74 of
the local reader's (n3) 104 unmatched leaves lie more than 5 cm from every
leaf R344's frozen model detects, and 22 detected leaves match reviewed leaves
that n3 misses.

The fit already places its leaves on emergences, the attachment height and
azimuth of blades that R311's hand-set detector finds. Here each detected
leaf instance gives one emergence instead, measured on that instance's points
alone with the same attachment fit, so two touching leaves cannot share one
piece and a leaf split into two pieces still gives one emergence. The rest of
the pipeline (anchoring, insertion, refinement, birth, merge) is unchanged.

Modes (``--instance-emergence`` in ``r203_locked_exact_eval``):

* ``replace``: only the instances' emergences;
* ``union``: the instances' emergences plus R311's blades that lie near no
  instance emergence (4 cm in height and 25 degrees in azimuth, the merge
  tolerances R311 uses itself).

R344's model and its frozen settings are used unchanged, with the scan's
source index as the sampling seed (as R344 and R350 did). ``--instance-model
r358`` takes the instances from R358 v4's seed-and-query rollout instead
(same sampling and propagation), which finds more leaves (reviewed scans:
331 of 367 matched against R344's 293).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .r311_leaf_emergence import detect_blades, unroll

# one leaf's points: smaller pieces than a whole-plant search may still be
# that leaf's blade, so the size and reach floors are lower than R311's
PIECE = {"rho_min": .03, "min_points": 15, "min_reach": .06, "root_span": .08}
NEAR_HEIGHT, NEAR_AZIMUTH = .04, 25.
_MODELS = {}


def detect_owner(points: np.ndarray, seed: int, model: str = "r344") -> np.ndarray:
    """Per point: the detected instance it belongs to, or -1."""
    from .r344_learned_baseline import sample_input
    points = np.asarray(points, float)
    sample = sample_input(points, seed)
    if model == "r344":
        from .r344_learned_baseline import (frozen_settings, load_model, predict_instances,
                                            raw_outputs)
        if model not in _MODELS:
            _MODELS[model] = (frozen_settings(), load_model())
        chosen, net = _MODELS[model]
        groups = predict_instances(net, raw_outputs(net, sample), chosen["radius"],
                                   chosen["min_points"], chosen["threshold"])
    elif model == "r358":
        import torch
        from .r358_explain_away import V4, SeedQuery, rollout_query
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model not in _MODELS:
            net = SeedQuery().to(device)
            net.load_state_dict(torch.load(V4, map_location=device)["state_dict"])
            _MODELS[model] = net
        masks = rollout_query(_MODELS[model], sample.astype(np.float32), device)
        groups = [np.flatnonzero(m) for m in masks]
    else:
        raise ValueError(model)
    return owner_from_groups(sample, groups, points)


def owner_from_groups(sample: np.ndarray, groups: list[np.ndarray],
                      points: np.ndarray) -> np.ndarray:
    """R344's propagation: every point takes its nearest sampled point's instance."""
    owner = np.full(len(sample), -1)
    for index, group in enumerate(groups):
        owner[group] = index
    return owner[cKDTree(sample).query(points)[1]]


def leaf_emergence(points: np.ndarray, stem_radius: float | None) -> dict | None:
    """One leaf's emergence from its own points (already straightened).

    The blade piece with the most points gives R311's attachment fit. A leaf
    with no blade piece (an upright whorl leaf hugging the stem) gets its
    lowest point within 6 cm of the stem and its points' mean azimuth, with
    no measured slope.
    """
    p = np.asarray(points, float)
    if len(p) < PIECE["min_points"]:
        return None
    pieces = detect_blades(p, stem_radius, **PIECE, merge_height=0.)
    if pieces:
        return dict(max(pieces, key=lambda f: f["support"]), source="instance")
    u = unroll(p)
    near = u[u[:, 2] <= .06]
    if len(near) < 5:
        return None
    theta = np.arctan2(np.sin(u[:, 1]).mean(), np.cos(u[:, 1]).mean())
    return {"height": float(near[:, 0].min()), "azimuth_deg": float(np.degrees(theta) % 360),
            "support": int(len(p)), "reach": float(u[:, 2].max()), "source": "instance"}


def instance_emergences(straightened: np.ndarray, owner: np.ndarray,
                        stem_radius: float | None) -> list[dict]:
    """One emergence per detected instance, sorted by height."""
    out = []
    for k in np.unique(owner[owner >= 0]):
        found = leaf_emergence(np.asarray(straightened)[owner == k], stem_radius)
        if found is not None:
            out.append({**found, "instance": int(k)})
    return sorted(out, key=lambda f: f["height"])


def _near(a: dict, b: dict) -> bool:
    return (abs(a["height"] - b["height"]) < NEAR_HEIGHT
            and abs((a["azimuth_deg"] - b["azimuth_deg"] + 180) % 360 - 180) < NEAR_AZIMUTH)


def combine(instances: list[dict], blades: list[dict] | None, mode: str) -> list[dict]:
    """The emergences the fit anchors on."""
    if mode == "replace" or not blades:
        return list(instances)
    if mode != "union":
        raise ValueError(mode)
    extra = [dict(b, source="blade") for b in blades
             if not any(_near(b, i) for i in instances)]
    return sorted(list(instances) + extra, key=lambda f: f["height"])
