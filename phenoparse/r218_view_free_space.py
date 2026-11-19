"""Differentiable selection-view silhouette and front-depth consistency.

Reference maps are constructed only from the three views used for inference.
Generated points outside their observed silhouettes, or in front of observed
depth, occupy measured free space and receive a penalty.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, distance_transform_edt

from .r14_reconstruct import canonical


@dataclass
class ViewFreeSpace:
    angles_deg: tuple[float, ...]
    origins: torch.Tensor  # (view, 2), projected horizontal and vertical minima
    spans: torch.Tensor  # (view,), common square projection span
    silhouette_distance: torch.Tensor  # (view, 1, res, res), metres
    observed_depth: torch.Tensor  # (view, 1, res, res), metres
    observed_mask: torch.Tensor  # (view, 1, res, res)
    front_margin_m: float = .015


def build_view_free_space(reference: np.ndarray, angles: list[int] | tuple[int, ...],
                          device: torch.device, resolution: int = 128,
                          dilation_pixels: int = 1,
                          front_margin_m: float = .015) -> ViewFreeSpace:
    """Rasterize observed foreground depth with a conservative one-pixel margin."""
    if resolution < 16 or len(reference) == 0 or not angles:
        raise ValueError("need reference points, views, and resolution >= 16")
    points = canonical(np.asarray(reference, dtype=np.float64))
    origins, spans, distances, depths, masks = [], [], [], [], []
    for angle in angles:
        theta = np.deg2rad(angle)
        u = points[:, 0] * np.cos(theta) + points[:, 2] * np.sin(theta)
        d = -points[:, 0] * np.sin(theta) + points[:, 2] * np.cos(theta)
        v = points[:, 1]
        size = max(float(np.ptp(u)), float(np.ptp(v)), .05)
        pad = .08 * size
        origin = (float(u.min() - pad), float(v.min() - pad))
        span = size + 2 * pad
        ix = np.clip(np.rint((u - origin[0]) / span * (resolution - 1)).astype(int),
                     0, resolution - 1)
        iy = np.clip(np.rint((v - origin[1]) / span * (resolution - 1)).astype(int),
                     0, resolution - 1)
        depth = np.full((resolution, resolution), np.inf, dtype=np.float32)
        np.minimum.at(depth, (iy, ix), d.astype(np.float32))
        occupied = np.isfinite(depth)
        foreground = binary_dilation(occupied, iterations=dilation_pixels)
        nearest = distance_transform_edt(~occupied, return_distances=False,
                                         return_indices=True)
        filled_depth = depth[tuple(nearest)]
        distance = distance_transform_edt(~foreground).astype(np.float32)
        distance *= span / (resolution - 1)
        origins.append(origin); spans.append(span)
        distances.append(distance); depths.append(filled_depth)
        masks.append(foreground.astype(np.float32))
    to_tensor = lambda value: torch.as_tensor(np.asarray(value), device=device,
                                               dtype=torch.float32)
    return ViewFreeSpace(tuple(float(a) for a in angles), to_tensor(origins),
                         to_tensor(spans), to_tensor(distances)[:, None],
                         to_tensor(depths)[:, None], to_tensor(masks)[:, None],
                         float(front_margin_m))


def view_free_space_loss(points: torch.Tensor, maps: ViewFreeSpace,
                         yaw_deg: float = 0.) -> tuple[torch.Tensor, dict]:
    """Mean silhouette-distance and front-of-surface violation in metres."""
    theta = torch.as_tensor(np.deg2rad(yaw_deg), device=points.device,
                            dtype=points.dtype)
    c, s = theta.cos(), theta.sin()
    x = points[:, 0] * c + points[:, 2] * s
    z = -points[:, 0] * s + points[:, 2] * c
    silhouette, front = [], []
    for index, angle in enumerate(maps.angles_deg):
        a = torch.as_tensor(np.deg2rad(angle), device=points.device,
                            dtype=points.dtype)
        u = x * a.cos() + z * a.sin()
        d = -x * a.sin() + z * a.cos()
        v = points[:, 1]
        gx = 2 * (u - maps.origins[index, 0]) / maps.spans[index] - 1
        gy = 2 * (v - maps.origins[index, 1]) / maps.spans[index] - 1
        grid = torch.stack((gx, gy), dim=-1)[None, None]
        def sample(tensor: torch.Tensor) -> torch.Tensor:
            return F.grid_sample(tensor[index:index + 1], grid,
                                 mode="bilinear", padding_mode="border",
                                 align_corners=True).reshape(-1)
        outside = .5 * maps.spans[index] * (
            F.relu(gx.abs() - 1) + F.relu(gy.abs() - 1))
        silhouette.append((sample(maps.silhouette_distance) + outside).mean())
        visibility = sample(maps.observed_mask).clamp(0, 1)
        front.append((visibility * F.relu(
            sample(maps.observed_depth) - d - maps.front_margin_m)).mean())
    sil, dep = torch.stack(silhouette).mean(), torch.stack(front).mean()
    return sil + dep, {"silhouette_m": sil, "front_depth_m": dep}
