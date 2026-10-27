"""Camera pose handling and visible-surface determination.

Identifiability for this task is a property of the *visible* surface: a
parameter that strongly moves an occluded leaf cannot be recovered from a
single-view cloud no matter how much it changes the complete mesh. So
sensitivity must be measured against what the camera actually sees.

Visibility is resolved with a small software z-buffer rather than ray casting --
no embree on Windows, and rasterising a few thousand triangles is far faster
than per-point occlusion queries.

The pose files carry position, a quaternion, and both 4x4 matrices, but no
intrinsics. We project orthographically along the camera forward axis: for a ~1 m
plant viewed from ~1.5 m the difference from a true perspective projection does
not change which surfaces are occluded, which is all this is used for.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geom import Mesh


def load_pose(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (camera position, world->camera 4x4), both in world space."""
    d = json.loads(Path(path).read_text())
    w2c = np.asarray(d["worldToCamera"], dtype=np.float64).reshape(4, 4)
    pos = np.asarray(d["position"], dtype=np.float64)
    return pos, w2c


def camera_frame(world_to_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right / up / forward unit axes of the camera, in world space."""
    r = world_to_cam[:3, :3]
    # rows of the rotation block are the camera axes expressed in world space
    return r[0], r[1], r[2]


def visible_mask(mesh: Mesh, points: np.ndarray, cam_pos: np.ndarray,
                 world_to_cam: np.ndarray, *, res: int = 768,
                 eps: float = 2e-3) -> np.ndarray:
    """Boolean mask over `points`: True where the point is the front-most surface.

    Depth is Euclidean distance to the camera centre rather than a projected
    axis, which avoids depending on whether the pose uses +Z or -Z forward.

    `eps` (metres) is the depth tolerance for calling a sample co-located with
    the nearest rasterised surface. It must exceed the depth quantisation
    implied by `res` over the plant's extent, or front faces get culled.
    """
    right, up, _ = camera_frame(world_to_cam)

    def project(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return p @ right, p @ up, np.linalg.norm(p - cam_pos, axis=1)

    v = mesh.vertices
    vx, vy, vz = project(v)
    px, py, pz = project(points)

    lo_x, hi_x = min(vx.min(), px.min()), max(vx.max(), px.max())
    lo_y, hi_y = min(vy.min(), py.min()), max(vy.max(), py.max())
    span = max(hi_x - lo_x, hi_y - lo_y) or 1.0
    scale = (res - 1) / span

    def to_pixel(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (((a - lo_x) * scale).astype(np.int64),
                ((b - lo_y) * scale).astype(np.int64))

    depth = np.full((res, res), np.inf)

    # Rasterise each triangle by scattering barycentric samples. Cheaper to write
    # and plenty accurate for occlusion at this resolution; triangles here are
    # small relative to the frame.
    tri = mesh.faces
    a, b, c = vz[tri[:, 0]], vz[tri[:, 1]], vz[tri[:, 2]]
    ax, ay = vx[tri[:, 0]], vy[tri[:, 0]]
    bx, by = vx[tri[:, 1]], vy[tri[:, 1]]
    cx, cy = vx[tri[:, 2]], vy[tri[:, 2]]

    rng = np.random.default_rng(0)
    n_bary = 12
    u = rng.random((n_bary, 1))
    w = rng.random((n_bary, 1))
    over = (u + w) > 1.0
    u[over], w[over] = 1.0 - u[over], 1.0 - w[over]

    for i in range(n_bary):
        sx = ax + u[i] * (bx - ax) + w[i] * (cx - ax)
        sy = ay + u[i] * (by - ay) + w[i] * (cy - ay)
        sz = a + u[i] * (b - a) + w[i] * (c - a)
        ix, iy = to_pixel(sx, sy)
        np.minimum.at(depth, (iy, ix), sz)

    ix, iy = to_pixel(px, py)
    ix = np.clip(ix, 0, res - 1)
    iy = np.clip(iy, 0, res - 1)
    nearest = depth[iy, ix]
    return np.isfinite(nearest) & (pz <= nearest + eps)
