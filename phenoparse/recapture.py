"""Re-capture the corpus at multiple views.

The shipped dataset holds one random lateral view per plant, and Phase 0 showed
that single view -- not the descriptor, not the geometry -- is what caps every
parameter. G12 measured the view-count curve: nearly all the gain arrives by two
views and everything is flat past three.

This regenerates each plant and captures it from N turntable angles, merging the
visible surface into one cloud.

Meshes come from Maize.exe rather than the pymaize C API because the corpus was
generated with tassels and only the exe builds them; the clouds must contain the
same geometry the originals did. Meshes are written per batch and deleted after
capture -- the full 64k of them is ~393 GB and never needs to exist at once.

Clouds are written as float32 rather than the original float64: coordinates are
metres at millimetre resolution, so float64 spends 24 bytes/point to store ~7
significant digits of nothing. Halves the corpus for no loss.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .g10_carving import SIDE_ANGLES
from .g11_multiview import visible_from
from .g12_viewsweep import pick_angles
from .g2_variance import CONFIG, MAIZE_EXE
from .geom import Mesh, load_obj, sample_surface

VOXEL = 0.001          # matches capture.py's downsample
SAMPLES_PER_M2 = 900_000

# The corpus is TWO populations, not one. Indices 0-31999 come from
# maize_generator_config.xml (mature: height ~0.83 m, ~12 leaves, tassels on);
# 32000-63999 come from small_maize_generator_config.xml (height ~0.35 m, ~7
# leaves, tassels off, tassel seed pinned to 12345). Verified byte-identical
# against archive descriptors at seeds 40000 and 50000.
#
# Regenerating the whole range with one config silently produces the wrong plant
# for half the corpus, which is exactly what the first re-capture pass did.
SMALL_CONFIG = str(Path(CONFIG).with_name("small_maize_generator_config.xml"))
SPLIT_INDEX = 32000


def config_for(index: int) -> str:
    return CONFIG if index < SPLIT_INDEX else SMALL_CONFIG


def capture(mesh: Mesh, angles: list[int], rng_seed: int = 0) -> np.ndarray:
    """Union of the surface visible from each angle, voxel-downsampled."""
    tri = mesh.vertices[mesh.faces]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    n = int(np.clip(area * SAMPLES_PER_M2, 50_000, 600_000))
    pts = sample_surface(mesh, n, seed=rng_seed)

    seen = np.zeros(len(pts), bool)
    for a in angles:
        seen |= visible_from(pts, a)
    pts = pts[seen]

    key = np.floor(pts / VOXEL).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return pts[np.sort(idx)]


def write_ply(path: Path, pts: np.ndarray) -> None:
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"comment PhenoParse multi-view recapture\n"
              f"element vertex {len(pts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "end_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(pts.astype("<f4").tobytes())


def run(out_dir: Path, views: int, start: int, count: int, batch: int,
        tmp: Path, jitter: bool = False) -> dict:
    angles = pick_angles(views)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    (out_dir / "capture_meta.json").write_text(json.dumps({
        "views": views, "angles": angles, "voxel_m": VOXEL,
        "dtype": "float32", "rig_angles": SIDE_ANGLES,
        "source": "Maize.exe --headless (tassels included)",
        "per_plant_random_offset": jitter,
    }, indent=2))
    print(f"angles: {angles}")

    done = 0
    sizes = []
    t0 = time.time()
    for b0 in range(start, start + count, batch):
        nb = min(batch, start + count - b0)
        # never let a batch straddle the population boundary
        if b0 < SPLIT_INDEX < b0 + nb:
            nb = SPLIT_INDEX - b0
        work = tmp / "b"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        subprocess.run([MAIZE_EXE, "--headless", "--config", config_for(b0),
                        "--output", str(work / "m"), "--count", str(nb),
                        "--seed-start", str(b0)],
                       check=True, capture_output=True)

        for i in range(b0, b0 + nb):
            obj = work / f"m_{i:04d}.obj"
            if not obj.exists():
                continue
            # A fixed camera azimuth across the corpus makes self-occlusion a
            # systematic function of leaf orientation -- a cue the model can
            # exploit that would not exist in real capture. capture.py drew a
            # random azimuth per plant for exactly this reason.
            ang = angles
            if jitter:
                off = float(np.random.default_rng(i + 991).random() * 360.0)
                ang = [(a + off) % 360.0 for a in angles]
            pts = capture(load_obj(obj), ang, rng_seed=i)
            dst = out_dir / f"ProcMaize_{i:04d}.ply"
            write_ply(dst, pts)
            sizes.append(dst.stat().st_size)
            done += 1

        shutil.rmtree(work, ignore_errors=True)
        el = time.time() - t0
        rate = done / max(el, 1e-9)
        print(f"  {done}/{count}  {rate:.1f} plants/s  "
              f"mean {np.mean(sizes) / 1e6:.2f} MB  "
              f"eta {(count - done) / max(rate, 1e-9) / 60:.0f} min", flush=True)

    return {"done": done, "angles": angles,
            "mean_mb": float(np.mean(sizes) / 1e6) if sizes else 0.0,
            "total_gb": float(np.sum(sizes) / 1e9) if sizes else 0.0,
            "seconds": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ProcMaize_3view")
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=64000)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--tmp", default="_recap_tmp")
    ap.add_argument("--jitter", action="store_true",
                    help="random per-plant azimuth offset, as capture.py used")
    a = ap.parse_args()
    r = run(Path(a.out), a.views, a.start, a.count, a.batch, Path(a.tmp), a.jitter)
    print(f"\ncaptured {r['done']} plants in {r['seconds'] / 60:.1f} min")
    print(f"mean {r['mean_mb']:.2f} MB/plant, total {r['total_gb']:.1f} GB")
    print(f"projected for 64k: {r['mean_mb'] * 64000 / 1000:.1f} GB")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
