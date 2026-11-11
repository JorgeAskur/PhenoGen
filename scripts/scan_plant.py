"""Virtual scans of a generated plant, every day (or chosen days), as the paper captures them.

Two scanners, both already in phenoparse/ and unchanged:
  rig    G19 (phenoparse/g19_synthetic_scan.py): the greenhouse rig's own format. The plant is placed in the rig frame
         (z up, metres, grid floor z = -1), its silhouettes are rendered at the rig's 10 side angles, the 512^3 grid
         (3.9 mm voxels) is carved, and the hull's surface is written as plant_mesh.obj, the file a real scan
         delivers. This is what the reconstruction reads, so real and generated plants pass through the same carving.
  carve  R354's virtual carve (phenoparse/r4_hullcarve.py), as used for the paper's scan realism (FD): 400k surface
         samples paint the silhouettes, a 1.96 mm grid (the rig's finest voxel) is carved, and the carved points are
         turned by a random azimuth (seeded). Written as carved.ply (float32 x y z, metres, y up, base at 0).

    python scripts/scan_plant.py PLANT_DIR OUT_DIR [--mode rig|carve|both] [--days 0 10 20] [--seed 0]

PLANT_DIR is a generator output folder (day_XXX.X/plant.obj per day); OUT_DIR gets one folder per day.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phenoparse import g19_synthetic_scan as g19  # noqa: E402
from phenoparse.geom import load_obj, sample_surface  # noqa: E402
from phenoparse.r4_hullcarve import SAMPLES, carve, silhouettes  # noqa: E402

CARVE_VOXEL = .00196                  # as scripts/g77_realism.py (paper's FD capture)


def rig_scan(obj: Path, out: Path) -> dict:
    v, f = g19.read_obj(obj)
    return g19.make_scan(g19.yup_to_rig(v), f, out)


def carve_scan(obj: Path, out: Path, seed: int) -> dict:
    mesh = load_obj(str(obj))
    pts = sample_surface(mesh, SAMPLES, seed=seed)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-3)
    masks, rad = silhouettes(pts, lo, span)
    pts = carve(masks, lo, span, rad, CARVE_VOXEL)
    a = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    c, s = np.cos(a), np.sin(a)
    pts = (pts @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    head = (f"ply\nformat binary_little_endian 1.0\ncomment virtual carve (R354), seed {seed}\n"
            f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
    (out / "carved.ply").write_bytes(head.encode() + pts.tobytes())
    return {"points": len(pts)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--mode", choices=("rig", "carve", "both"), default="both")
    ap.add_argument("--days", type=float, nargs="*", help="days to scan (nearest generated day); default all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    days = sorted(a.plant_dir.glob("day_*"), key=lambda d: float(d.name[4:]))
    if not days:
        raise SystemExit(f"no day_* folders in {a.plant_dir}")
    if a.days:
        t = np.array([float(d.name[4:]) for d in days])
        days = [days[int(np.argmin(np.abs(t - x)))] for x in a.days]
    for d in days:
        obj = d / "plant.obj"
        if not obj.exists():
            continue
        out = a.out_dir / d.name
        r = {}
        if a.mode in ("rig", "both"):
            r["rig"] = rig_scan(obj, out)
        if a.mode in ("carve", "both"):
            r["carve"] = carve_scan(obj, out, a.seed)
        print(d.name, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
