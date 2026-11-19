"""Align a fitted leaf program to its scan using selection-view evidence only.

The R313 selection metric optimizes over whole-plant yaw. The descriptor still
stores the unrotated leaf azimuths, which can leave a reconstruction turned
away from the input scan. Apply the metric's yaw only when independently
detected blade emergences support the new orientation.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.optimize import linear_sum_assignment


def align_program(program: dict, selection_yaw_deg: float) -> dict:
    """Apply `r14_reconstruct.yaw`'s clockwise convention to leaf azimuths."""
    aligned = copy.deepcopy(program)
    yaw = float(selection_yaw_deg) % 360.
    for leaf in aligned["leaves"]:
        leaf["leafAzimuthDeg"] = (float(leaf["leafAzimuthDeg"]) - yaw) % 360.
    aligned["scan_selection_yaw_applied_deg"] = yaw
    return aligned


def emergence_support(program: dict, emergences: list[dict], yaw: float) -> dict:
    """One-to-one support for attachment height and azimuth in the scan frame."""
    heights = np.cumsum(np.asarray(program["spacing"], float))
    present = np.asarray(program["present"], bool)
    azimuth = np.asarray([leaf["leafAzimuthDeg"] for leaf in program["leaves"]])
    heights, azimuth = heights[present], (azimuth[present] - yaw) % 360.
    eh = np.asarray([e["height"] for e in emergences], float)
    ea = np.asarray([e["azimuth_deg"] for e in emergences], float)
    if not len(eh) or not len(heights):
        return {"matched": 0, "detections": len(eh), "mean_cost": None}
    dh = np.abs(heights[:, None] - eh[None, :])
    da = np.abs((azimuth[:, None] - ea[None, :] + 180) % 360 - 180)
    cost = dh / .08 + da / 45.
    accepted = (dh <= .08) & (da <= 45.)
    size = max(cost.shape)
    padded = np.full((size, size), 2.)
    padded[:len(heights), :len(eh)] = np.where(accepted, cost, 2.)
    ii, jj = linear_sum_assignment(padded)
    matched = [(i, j) for i, j in zip(ii, jj)
               if i < len(heights) and j < len(eh) and accepted[i, j]]
    return {"matched": len(matched), "detections": len(eh),
            "mean_cost": float(np.mean([cost[i, j] for i, j in matched]))
            if matched else None}


def selection_yaw_decision(program: dict, emergences: list[dict],
                           *, min_detections: int = 3,
                           min_match_gain: int = 2) -> tuple[dict, dict]:
    """Return the guarded program and a report; no labels or held-out views."""
    yaw = float(program.get("selection", {}).get("yaw_deg", 0.)) % 360.
    emergences = emergences or []
    before = emergence_support(program, emergences, 0.)
    after = emergence_support(program, emergences, yaw)
    applied = (yaw != 0. and len(emergences) >= min_detections
               and after["matched"] >= before["matched"] + min_match_gain)
    report = {"candidate_yaw_deg": yaw, "applied": bool(applied),
              "emergence_support_before": before,
              "emergence_support_after": after,
              "min_detections": min_detections,
              "min_match_gain": min_match_gain}
    return (align_program(program, yaw) if applied else program), report
