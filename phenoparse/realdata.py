"""Load the real 20-genotype scans and put them in the model's input convention.

The real corpus is NOT the same modality as the training corpus, and the
differences are not cosmetic:

  synthetic   true generator surface, sampled, kept where visible from 3
              turntable angles, voxel-downsampled at 1 mm, Y up
  real        marching-cubes surface of a carved visual hull at ~2 mm voxels,
              closed, Z up

A visual hull fills concavities and thickens thin structure, so a blade that is
0.4 mm thick in the generator becomes a >=2 mm slab with both faces present.
That is exactly the signal leafTwist and the wave parameters live in. Expect the
fine parameters to suffer; the point of the smoke test is to find out how much,
and whether the bulk parameters survive.

Session directory names carry the design:
    <date>-<operator>-Maize_<plot>-<genotype>-<rep>_<date>_<time>_<id>
so genotype, replicate and timestamp are all recoverable without a manifest.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .geom import Mesh

# 85-477-W117HT-1 -> plot 85-477, genotype W117HT, replicate 1
_TOK = re.compile(r"^(\d+-\d+)-(.+?)-(\d+)$")


@dataclass(frozen=True)
class Session:
    path: Path
    plot: str
    genotype: str
    rep: int
    when: datetime

    @property
    def plant(self) -> str:
        """Identity of the physical plant, across its whole time series."""
        return f"{self.plot}-{self.genotype}-{self.rep}"


def sessions(root: Path, min_bytes: int = 1000) -> list[Session]:
    """Every session with a non-trivial mesh, parsed and sorted by time."""
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        mesh = d / "plant_mesh.obj"
        if not mesh.exists() or mesh.stat().st_size < min_bytes:
            continue
        parts = d.name.split("_")
        if len(parts) < 4:
            continue
        m = _TOK.match(parts[1])
        if not m:
            continue
        try:
            when = datetime.strptime(f"{parts[2]} {parts[3][:8]}", "%Y-%m-%d %H-%M-%S")
        except ValueError:
            continue
        out.append(Session(d, m.group(1), m.group(2), int(m.group(3)), when))
    out.sort(key=lambda s: (s.plant, s.when))
    return out


def load_mesh(path: Path) -> Mesh:
    """Minimal OBJ reader: these files are v/f only, no groups, no normals."""
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append(line.split()[1:4])
            elif line.startswith("f "):
                # faces may be 'f a b c' or 'f a//n b//n c//n'
                f.append([p.split("/")[0] for p in line.split()[1:4]])
    return Mesh(np.array(v, dtype=np.float64),
                np.array(f, dtype=np.int64) - 1)


def to_training_frame(mesh: Mesh) -> Mesh:
    """Z-up real scan -> Y-up training convention, base of the plant at y=0.

    Only the axis permutation is applied here. Centring on the stem axis is done
    after sampling, from the points, exactly as precompute.py does it -- the mesh
    has no stem label to centre on.
    """
    v = mesh.vertices[:, [0, 2, 1]].copy()      # (x, z, y) -> x, y=height, z
    v[:, 1] -= v[:, 1].min()
    return Mesh(v, mesh.faces)


def height(mesh: Mesh) -> float:
    return float(mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min())
