"""Mesh loading, tassel separation, and Chamfer distance.

The generator emits the tassel as a named OBJ object (``o tassel``). It is an
L-system regrown from a stored integer seed, so it is not a continuous function
of any descriptor parameter and cannot be predicted or differentiated. Every
metric here can therefore be computed with it excluded.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Mesh:
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray     # (F, 3) int64, 0-based

    def __len__(self) -> int:
        return len(self.faces)


def load_obj(path: str | Path, *, exclude: str | None = None) -> Mesh:
    """Load an OBJ, optionally dropping faces belonging to one named object.

    Only ``v`` and ``f`` are parsed; the generator writes ``x y z r g b`` vertex
    lines, so trailing colour components are ignored. Face indices may be
    ``i``, ``i/j``, or ``i/j/k`` and are 1-based in OBJ, negative meaning
    relative to the current end of the vertex list.
    """
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    skipping = False

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith(("o ", "g ")):
                name = line[2:].strip()
                if exclude is not None:
                    # 'o' and 'g' are emitted as a pair; either may open the block
                    skipping = name == exclude
            elif line.startswith("f ") and not skipping:
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                # fan-triangulate any polygon
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))

    return Mesh(np.asarray(verts, dtype=np.float64),
                np.asarray(faces, dtype=np.int64).reshape(-1, 3))


def load_obj_groups(path: str | Path) -> dict[str, Mesh]:
    """Load an OBJ as one Mesh per named object (`o <name>`).

    The generator names every part -- `stem_0`, `leaf_0` ... `leaf_N`, `tassel` --
    which gives per-leaf segmentation for free, without having to cluster points.
    """
    verts: list[tuple[float, float, float]] = []
    groups: dict[str, list[tuple[int, int, int]]] = {}
    current = "_default"

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("o "):
                current = line[2:].strip()
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):
                    groups.setdefault(current, []).append((idx[0], idx[k], idx[k + 1]))

    V = np.asarray(verts, dtype=np.float64)
    return {name: Mesh(V, np.asarray(f, dtype=np.int64).reshape(-1, 3))
            for name, f in groups.items()}


def used_vertices(mesh: Mesh) -> np.ndarray:
    """The subset of vertices actually referenced by this mesh's faces."""
    return mesh.vertices[np.unique(mesh.faces)]


def sample_surface(mesh: Mesh, n: int, *, seed: int = 0) -> np.ndarray:
    """Uniform area-weighted point sample of the mesh surface."""
    rng = np.random.default_rng(seed)
    tri = mesh.vertices[mesh.faces]                       # (F, 3, 3)
    ab, ac = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(ab, ac), axis=1)
    total = area.sum()
    if total <= 0:
        raise ValueError("mesh has zero surface area")

    pick = rng.choice(len(area), size=n, p=area / total)
    u = rng.random((n, 1))
    v = rng.random((n, 1))
    over = (u + v) > 1.0                                   # reflect into the triangle
    u[over], v[over] = 1.0 - u[over], 1.0 - v[over]
    return tri[pick, 0] + u * ab[pick] + v * ac[pick]


def surface_distance(mesh_a: Mesh, mesh_b: Mesh, n: int = 200_000,
                     *, seed: int = 0) -> dict[str, float]:
    """Symmetric point-to-SURFACE distance between two meshes, in metres.

    Point-to-point Chamfer between two meshes is floored by sample spacing
    (~sqrt(area/n)), which is ~1 mm at n=60k on a maize plant -- far too coarse
    to validate sub-mm agreement, and it conflates a tessellation change with a
    geometry change. Measuring sampled points against the other mesh's exact
    triangles removes that floor, so two different discretizations of the same
    surface correctly score ~0.
    """
    import trimesh

    ta = trimesh.Trimesh(mesh_a.vertices, mesh_a.faces, process=False)
    tb = trimesh.Trimesh(mesh_b.vertices, mesh_b.faces, process=False)

    pa = sample_surface(mesh_a, n, seed=seed)
    pb = sample_surface(mesh_b, n, seed=seed + 1)
    d_ab = trimesh.proximity.closest_point(tb, pa)[1]
    d_ba = trimesh.proximity.closest_point(ta, pb)[1]

    return {
        "mean": float(0.5 * (d_ab.mean() + d_ba.mean())),
        "a_to_b_mean": float(d_ab.mean()),
        "b_to_a_mean": float(d_ba.mean()),
        "p95": float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))),
        "max": float(max(d_ab.max(), d_ba.max())),
    }


def chamfer(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Symmetric Chamfer distance between two point sets, in metres.

    Reported as the mean of both directed means (the usual convention), plus the
    directed halves and a Hausdorff-style max for diagnosing localised
    disagreement that a mean would hide.
    """
    d_ab, _ = cKDTree(b).query(a, k=1)
    d_ba, _ = cKDTree(a).query(b, k=1)
    return {
        "chamfer_mean": float(0.5 * (d_ab.mean() + d_ba.mean())),
        "a_to_b_mean": float(d_ab.mean()),
        "b_to_a_mean": float(d_ba.mean()),
        "max": float(max(d_ab.max(), d_ba.max())),
        "p95": float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))),
    }
