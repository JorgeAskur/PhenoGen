"""Use matched R211 centerlines as alternative procedural starting programs."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch


def initialize_from_queries(leaves: list[dict], spacing: np.ndarray,
                            curves: np.ndarray, anchors: list,
                            height: float, blend: float = .5
                            ) -> tuple[list[dict], np.ndarray, np.ndarray, int]:
    """Invert the ribbon coordinates approximately for confident matched curves.

    The fitted branch still uses normal observation loss and exact native render
    selection. It does not add an R211 anchor loss to the optimization target.
    """
    changed = copy.deepcopy(leaves)
    initial_attachment = np.cumsum(np.asarray(spacing, dtype=float))
    attachment = initial_attachment.copy()
    new_curves = np.asarray(curves, dtype=float).reshape(-1, 3, 3).copy()
    used = 0
    for i, anchor in enumerate(anchors):
        if anchor is None:
            continue
        _, target, confidence = anchor
        xyz = target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
        if len(xyz) < 12:
            continue
        direction = xyz[-1, [0, 2]] - xyz[0, [0, 2]]
        if np.linalg.norm(direction) < .04:
            continue
        azimuth = math.atan2(direction[1], direction[0])
        old_azimuth = math.radians(float(leaves[i]["leafAzimuthDeg"]))
        delta = math.atan2(math.sin(azimuth - old_azimuth),
                           math.cos(azimuth - old_azimuth))
        delta = float(np.clip(delta, -.8, .8))
        strength = blend * float(confidence)
        chosen_azimuth = old_azimuth + strength * delta
        changed[i]["leafAzimuthDeg"] = math.degrees(chosen_azimuth) % 360.
        desired_attachment = float(np.clip(xyz[0, 1], 0., height))
        desired_attachment = float(np.clip(desired_attachment,
                                           initial_attachment[i] - .06,
                                           initial_attachment[i] + .06))
        attachment[i] += strength * (desired_attachment - attachment[i])
        leaf_length = max(float(leaves[i]["leafLength"]), .05)
        elevation = math.radians(float(leaves[i]["leafAngle"]))
        for knot, query_index in enumerate((4, 8, 11), start=1):
            relative = xyz[query_index] - xyz[0]
            radial = (relative[0] * math.cos(chosen_azimuth)
                      + relative[2] * math.sin(chosen_azimuth))
            lateral = (relative[0] * math.sin(chosen_azimuth)
                       - relative[2] * math.cos(chosen_azimuth))
            fraction = knot / 3.
            inferred = np.array([radial / leaf_length - fraction * math.cos(elevation),
                                 relative[1] / leaf_length - fraction * math.sin(elevation),
                                 lateral / leaf_length])
            inferred = np.clip(inferred, -.8, .8)
            new_curves[i, knot - 1] += strength * (
                inferred - new_curves[i, knot - 1])
        used += 1
    attachment = np.maximum.accumulate(attachment + np.arange(len(attachment)) * .002)
    new_spacing = np.maximum(np.diff(np.r_[0., attachment]), .005)
    return changed, new_spacing, new_curves.reshape(-1, 9), used
