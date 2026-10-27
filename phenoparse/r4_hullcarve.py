"""R4: carve the synthetic corpus into visual hulls at the real rig's resolution.

The real scans are marching-cubes surfaces of a visual hull carved at 1.96 mm.
The model was trained on true generator surfaces with 0.38 mm blades. R2/R3
showed leafWidth over-predicted by 3.4 sigma and twist/wave collapsed to the
prior. This makes both domains hulls so the cost of that carving is a number.

Matching the VOXEL SIZE is what matters, not the grid extent: the artefact is
set by the voxel, and a real rig uses a fixed physical voxel for every plant.
So the grid is sized per plant from its bounding box at a fixed 1.96 mm.

g10_carving.py carves at GRID=176 over the whole plant (~6 mm) which was fine
for its question but is 3x too coarse for this one. At 1.96 mm a mature plant
needs ~460^3 = 97M voxels, so the volume is never materialised as coordinates:
angle 1 is applied to the whole grid through a 2D lookup, and every later angle
touches only the surviving voxels, which is a tiny fraction.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .g10_carving import IMG, SIDE_ANGLES
from .g11_multiview import visible_from
from .g12_viewsweep import pick_angles
from .g2_variance import MAIZE_EXE
from .geom import Mesh, load_obj, sample_surface
from .recapture import SPLIT_INDEX, VOXEL, config_for, write_ply

REAL_VOXEL = 0.00196          # measured off plant_mesh.obj, identical on every scan
SAMPLES = 400_000             # surface samples used to paint the silhouettes
# Safety cap on voxels per axis. A 2 m plant at 1.96 mm needs 1020 vertically,
# which is what the real rig itself uses (its scans top out at exactly 2.00 m).
# Beyond this the voxel is allowed to coarsen rather than exhaust memory.
MAX_GRID = 1100


def silhouettes(pts: np.ndarray, lo: np.ndarray, span: np.ndarray, angles=None):
    """One boolean mask per turntable angle, orthographic, painted from samples.

    Uses a square image over the horizontal diagonal so a rotated plant never
    falls outside the frame -- carve.py's masks come from real cameras that
    always see the whole plant.
    """
    import cv2
    cx, cy, cz = lo + span / 2
    rad = float(np.hypot(span[0], span[2])) / 2 + 1e-6
    angles = SIDE_ANGLES if angles is None else angles
    masks = []
    for a in angles:
        t = np.deg2rad(a)
        u = (pts[:, 0] - cx) * np.cos(t) + (pts[:, 2] - cz) * np.sin(t)
        iu = np.clip(((u + rad) / (2 * rad) * (IMG - 1)).astype(np.int32), 0, IMG - 1)
        iv = np.clip(((pts[:, 1] - lo[1]) / span[1] * (IMG - 1)).astype(np.int32),
                     0, IMG - 1)
        m = np.zeros((IMG, IMG), np.uint8)
        m[iv, iu] = 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        masks.append(m > 0)
    return masks, rad


def carve(masks, lo, span, rad, voxel: float = REAL_VOXEL, angles=None) -> np.ndarray:
    """Voxels surviving every silhouette -> boundary voxel centres, in world units."""
    angles = SIDE_ANGLES if angles is None else angles
    # When the requested voxel would need more than MAX_GRID cells, COARSEN the
    # voxel so the whole plant still fits. Clamping the cell count instead makes
    # the grid stop short and silently cuts the top off a tall plant -- which is
    # exactly what it did until a probe showed three plants ending at precisely
    # MAX_GRID * voxel.
    need = np.ceil(span / voxel).astype(int) + 1
    if need.max() > MAX_GRID:
        voxel = float(span.max() / (MAX_GRID - 1))
        need = np.ceil(span / voxel).astype(int) + 1
    n = np.maximum(2, np.minimum(MAX_GRID, need))
    gx = lo[0] + np.arange(n[0]) * voxel
    gy = lo[1] + np.arange(n[1]) * voxel
    gz = lo[2] + np.arange(n[2]) * voxel
    cx, cz = lo[0] + span[0] / 2, lo[2] + span[2] / 2

    def proj(a):
        t = np.deg2rad(a)
        # u depends only on (x, z); v only on y -- so two small lookups, never a
        # (nx, ny, nz, 3) coordinate array
        u = np.add.outer((gx - cx) * np.cos(t), (gz - cz) * np.sin(t))   # (nx, nz)
        iu = np.clip(((u + rad) / (2 * rad) * (IMG - 1)).astype(np.int32), 0, IMG - 1)
        iv = np.clip(((gy - lo[1]) / span[1] * (IMG - 1)).astype(np.int32), 0, IMG - 1)
        return iu, iv

    # First angle over the full grid, via broadcasting on the two lookups. This
    # is the memory peak -- a 560^3 bool is 175 MB and the int64 index array it
    # produces is larger still, so the volume is dropped as soon as the survivor
    # list exists and indices are held as int32.
    iu, iv = proj(angles[0])
    vol = masks[0][iv[None, :, None], iu[:, None, :]]                    # (nx, ny, nz)
    shape = vol.shape
    idx = np.flatnonzero(vol).astype(np.int32)
    del vol

    # every later angle touches only survivors
    for a, m in zip(angles[1:], masks[1:]):
        if idx.size == 0:
            break
        xi, yi, zi = np.unravel_index(idx, shape)
        t = np.deg2rad(a)
        u = (gx[xi] - cx) * np.cos(t) + (gz[zi] - cz) * np.sin(t)
        iu = np.clip(((u + rad) / (2 * rad) * (IMG - 1)).astype(np.int32), 0, IMG - 1)
        iv = np.clip(((gy[yi] - lo[1]) / span[1] * (IMG - 1)).astype(np.int32),
                     0, IMG - 1)
        idx = idx[m[iv, iu]]
    vol = np.zeros(shape, bool)
    vol.ravel()[idx] = True

    # boundary = occupied voxel with an empty 6-neighbour: the hull's surface,
    # which is what a marching-cubes mesh of it would follow
    inner = np.ones_like(vol)
    inner[1:] &= vol[:-1]; inner[:-1] &= vol[1:]
    inner[:, 1:] &= vol[:, :-1]; inner[:, :-1] &= vol[:, 1:]
    inner[:, :, 1:] &= vol[:, :, :-1]; inner[:, :, :-1] &= vol[:, :, 1:]
    xi, yi, zi = np.nonzero(vol & ~inner)
    return np.stack([gx[xi], gy[yi], gz[zi]], axis=1)


def hull_cloud(mesh: Mesh, angles, seed: int, voxel: float = REAL_VOXEL) -> np.ndarray:
    """Full pipeline for one plant: mesh -> hull surface -> 3-view partial cloud."""
    pts = sample_surface(mesh, SAMPLES, seed=seed)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-3)
    masks, rad = silhouettes(pts, lo, span)
    surf = carve(masks, lo, span, rad, voxel)
    if len(surf) < 200:
        return surf
    # the real scans were put through the same 3-view visibility pass in R2, so
    # the synthetic side gets it too -- otherwise this compares a 360-degree hull
    # against 3-view training data
    seen = np.zeros(len(surf), bool)
    for a in angles:
        seen |= visible_from(surf, a)
    surf = surf[seen]
    if len(surf) < 200:
        return surf
    key = np.floor(surf / VOXEL).astype(np.int64)
    _, u = np.unique(key, axis=0, return_index=True)
    return surf[np.sort(u)]


def blade_thickness(pts: np.ndarray, radius: float = 0.012) -> float:
    """Median nearest 'across the sheet' distance, on a point cloud.

    On a cloud there are no normals, so the sheet partner is found by local PCA:
    the thin direction of a neighbourhood is the sheet normal, and the partner is
    the nearest neighbour lying along it.
    """
    if len(pts) < 500:
        return float("nan")
    tree = cKDTree(pts)
    rng = np.random.default_rng(0)
    probe = rng.choice(len(pts), min(2000, len(pts)), replace=False)
    out = []
    for i in probe:
        js = tree.query_ball_point(pts[i], radius)
        if len(js) < 8:
            continue
        q = pts[js] - pts[js].mean(0)
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        nrm = vt[2]                                   # thin axis of the patch
        d = pts[js] - pts[i]
        along = np.abs(d @ nrm)
        lat = np.linalg.norm(d - np.outer(d @ nrm, nrm), axis=1)
        cand = (along > 1e-9) & (lat < 0.002) & (along > 0.0005)
        if cand.any():
            out.append(along[cand].min())
    return float(np.median(out)) if len(out) > 30 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ProcMaize_hull")
    ap.add_argument("--count", type=int, default=12000,
                    help="total plants, split evenly between the two populations")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=REAL_VOXEL)
    ap.add_argument("--tmp", default="_hull_tmp")
    ap.add_argument("--probe", type=int, default=0,
                    help="carve N plants, report blade thickness, write nothing")
    a = ap.parse_args()

    angles = pick_angles(a.views)
    out_dir, tmp = Path(a.out), Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    # Two CONTIGUOUS blocks, one per population. Maize.exe generates a
    # contiguous seed range in one call, so strided indices would make it build
    # every plant in between -- 60k meshes to carve 8.
    half = max(1, a.count // 2)
    if a.probe:
        half = max(1, a.probe // 2)
    idxs = list(range(0, half)) + list(range(SPLIT_INDEX, SPLIT_INDEX + half))
    print(f"{len(idxs)} plants ({half} mature + {half} small), "
          f"voxel {a.voxel*1000:.2f} mm, views {angles}")

    if not a.probe:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "capture_meta.json").write_text(json.dumps({
            "views": a.views, "angles": angles, "voxel_m": a.voxel,
            "rig_angles": SIDE_ANGLES, "modality": "visual hull surface",
            "matches": "real plant_mesh.obj at 1.96 mm",
        }, indent=2))

    done, sizes, thick = 0, [], []
    t0 = time.time()
    for b0 in range(0, len(idxs), a.batch):
        chunk = idxs[b0:b0 + a.batch]
        # never let one Maize.exe call straddle the population boundary
        for pop in (0, 1):
            part = [i for i in chunk if (i >= SPLIT_INDEX) == bool(pop)]
            if not part:
                continue
            work = tmp / "b"
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            lo, hi = min(part), max(part)
            subprocess.run([MAIZE_EXE, "--headless", "--config", config_for(lo),
                            "--output", str(work / "m"), "--count", str(hi - lo + 1),
                            "--seed-start", str(lo)],
                           check=True, capture_output=True)
            for i in part:
                obj = work / f"m_{i:04d}.obj"
                if not obj.exists():
                    continue
                pts = hull_cloud(load_obj(obj), angles, seed=i, voxel=a.voxel)
                if len(pts) < 500:
                    continue
                if a.probe:
                    t = blade_thickness(pts)
                    thick.append(t)
                    print(f"  plant {i:5d} ({'small' if i >= SPLIT_INDEX else 'mature'})"
                          f"  {len(pts):7d} pts  blade thickness {t*1000:.2f} mm")
                else:
                    dst = out_dir / f"ProcMaize_{i:04d}.ply"
                    write_ply(dst, pts)
                    sizes.append(dst.stat().st_size)
                done += 1
            shutil.rmtree(work, ignore_errors=True)
        if not a.probe:
            el = time.time() - t0
            print(f"  {done}/{len(idxs)}  {done/max(el,1e-9):.2f} plants/s  "
                  f"mean {np.mean(sizes)/1e6:.2f} MB  "
                  f"eta {(len(idxs)-done)/max(done/max(el,1e-9),1e-9)/60:.0f} min",
                  flush=True)

    if a.probe:
        t = np.array([x for x in thick if np.isfinite(x)])
        print(f"\nsynthetic hull blade thickness: median {np.median(t)*1000:.2f} mm "
              f"(n={len(t)})")
        print(f"real scans measured 8.2 mm (7.2-8.7); "
              f"synthetic TRUE surface measured 0.38 mm")
    else:
        print(f"\ncarved {done} plants in {(time.time()-t0)/60:.1f} min, "
              f"{np.sum(sizes)/1e9:.1f} GB")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
