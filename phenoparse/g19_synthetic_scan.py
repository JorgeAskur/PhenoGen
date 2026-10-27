"""G19: turn a generated plant into a scan in the greenhouse rig's format.

The paper compares real and generated plants after the same reconstruction, so a
generated plant has to reach the reconstruction as the rig delivers a real one: a
``plant_mesh.obj`` in the scanner's frame (z up, metres). In the greenhouse data that
mesh is the marching-cubes surface of a visual hull carved on a 512^3 grid spanning
[-1, 1] m on every axis (3.9 mm voxels; the mesh's vertices sit on half-voxel steps),
cut at the grid floor z = -1.

Here a plant mesh is placed in that frame, its silhouettes are rendered at the rig's 10
side angles (and, optionally, from above), the grid's voxels are kept where every
silhouette covers them, and the hull's surface is extracted with marching cubes. The
camera is orthographic: the rig's calibration is not part of the data. How much the
silhouettes are dilated, and whether the top view carves, are set by ``calibrate``:
the reconstruction's own fitted mesh of a real scan is carved here and compared with
that scan's real hull.

usage:
    python -m phenoparse.g19_synthetic_scan calibrate [--scans N]
    python -m phenoparse.g19_synthetic_scan make PLANT.xml OUT_DIR   # a PhenoFrame descriptor (meshed, y up)
    python -m phenoparse.g19_synthetic_scan make PLANT.obj OUT_DIR [--yup]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SIDE_ANGLES = (0, 36, 72, 90, 108, 144, 216, 252, 288, 324)
N = 512                      # voxels per axis
LO, HI = -1., 1.             # grid extent (m), every axis
STEP = (HI - LO) / (N - 1)   # 3.914 mm
PX = STEP / 4                # silhouette pixel size (fine enough for sub-voxel dilation)
BASE_XY = (.10, .0)          # where real stems stand in the rig frame (median of 323 reconstructed scans)
DILATE_MM = 2.9             # silhouette dilation (calibrated against real hulls: reports/g19_synthetic_scan.md)


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in open(path):
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(verts), np.array(faces, int)


def write_obj(path: Path, verts, faces) -> None:
    with open(path, "w") as f:
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces))


def yup_to_rig(verts, base_xy=BASE_XY) -> np.ndarray:
    """A y-up plant mesh (metres, base near the origin) -> the rig frame: z up, the lowest
    point on the grid floor, the stem base at ``base_xy``."""
    v = np.asarray(verts, float)[:, [0, 2, 1]].copy()
    v[:, 2] += LO - v[:, 2].min()
    v[:, 0] += base_xy[0]
    v[:, 1] += base_xy[1]
    return v


def silhouette(verts, faces, project, shape, origin) -> np.ndarray:
    """Rasterise every triangle of the mesh in one orthographic view."""
    uv = project(verts)
    pix = np.round((uv - origin) / PX * 16).astype(np.int32)          # 4 bits of sub-pixel precision
    img = np.zeros(shape, np.uint8)
    for t in pix[faces]:            # one call per triangle: a single fillPoly would fill by parity
        cv2.fillConvexPoly(img, t, 1, lineType=cv2.LINE_8, shift=4)
    return img.astype(bool)


def carve(verts, faces, dilate_mm=0., top=False) -> tuple[np.ndarray, np.ndarray]:
    """Visual hull on the rig's grid, limited to the mesh's bounding box (plus a margin).
    Returns the occupancy and the grid index of its first voxel."""
    pad = 4 + int(np.ceil(dilate_mm / 1000 / STEP))
    lo_i = np.maximum(np.floor((verts.min(0) - LO) / STEP).astype(int) - pad, 0)
    hi_i = np.minimum(np.ceil((verts.max(0) - LO) / STEP).astype(int) + pad, N - 1)
    lo_i[2] = 0                                                          # the floor is the grid's
    gx, gy, gz = (LO + np.arange(lo_i[k], hi_i[k] + 1) * STEP for k in range(3))
    reach = float(np.max(np.abs(np.r_[gx, gy]))) * np.sqrt(2) + 2 * STEP
    u0, v0 = -reach, LO - STEP
    shape = (int(np.ceil((HI - v0) / PX)) + 2, int(np.ceil(2 * reach / PX)) + 2)
    kernel = None
    if dilate_mm > 0:
        r = max(1, int(round(dilate_mm / 1000 / PX)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    rows = np.clip(np.round((gz - v0) / PX).astype(int), 0, shape[0] - 1)
    vol = np.ones((len(gx), len(gy), len(gz)), bool)
    for a in SIDE_ANGLES:
        t = np.radians(a)
        project = lambda p, t=t: np.column_stack([p[:, 0] * np.cos(t) + p[:, 1] * np.sin(t), p[:, 2]])
        img = silhouette(verts, faces, project, shape, np.array([u0, v0]))     # rows: height, columns: u
        if kernel is not None:
            img = cv2.dilate(img.astype(np.uint8), kernel).astype(bool)
        cols = np.clip(np.round((X * np.cos(t) + Y * np.sin(t) - u0) / PX).astype(int), 0, shape[1] - 1)
        vol &= img[rows[None, None, :], cols[:, :, None]]
    if top:
        t_shape = (int(np.ceil(2 * reach / PX)) + 2,) * 2
        img = silhouette(verts, faces, lambda p: p[:, :2], t_shape, np.array([u0, u0]))   # rows: y, columns: x
        if kernel is not None:
            img = cv2.dilate(img.astype(np.uint8), kernel).astype(bool)
        ci = np.clip(np.round((X - u0) / PX).astype(int), 0, t_shape[1] - 1)
        ri = np.clip(np.round((Y - u0) / PX).astype(int), 0, t_shape[0] - 1)
        vol &= img[ri, ci][:, :, None]
    return vol, lo_i


def hull_surface(vol, lo_i) -> tuple[np.ndarray, np.ndarray]:
    """Marching-cubes surface in metres. The volume is padded on every side but the floor,
    so the surface closes everywhere except where the grid cuts the plant."""
    from skimage.measure import marching_cubes
    padded = np.pad(vol, ((1, 1), (1, 1), (0, 1))).astype(np.float32)
    verts, faces, _, _ = marching_cubes(padded, .5)
    verts = (verts - [1, 1, 0] + lo_i) * STEP + LO
    return verts, faces


def make_scan(verts_rig, faces, out_dir: Path, dilate_mm=DILATE_MM, top=False) -> dict:
    vol, lo_i = carve(verts_rig, faces, dilate_mm, top)
    v, f = hull_surface(vol, lo_i)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_obj(out_dir / "plant_mesh.obj", v, f)
    return {"voxels": int(vol.sum()), "vertices": len(v), "faces": len(f)}


def real_voxels(scan_dir: Path) -> np.ndarray:
    """The rig's own occupied voxels (voxels.txt: a count, then i j k per line)."""
    return np.loadtxt(scan_dir / "voxels.txt", skiprows=1, dtype=int).reshape(-1, 3)


def fitted_mesh_in_rig(recon_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """The reconstruction's fitted mesh, moved back from its estimated frame to the rig's."""
    verts, faces = read_obj(recon_dir / "plant.obj")
    frame = json.loads((recon_dir / "report.json").read_text())["frame"]
    yup = verts @ np.asarray(frame["rotation"]) + np.asarray(frame["origin"])
    return yup[:, [0, 2, 1]], faces


def one_sided(a, b) -> float:
    from scipy.spatial import cKDTree
    return float(np.median(cKDTree(b).query(a)[0]))


def calibrate(n_scans=6, settings=((0., False), (0., True), (4., False), (4., True), (8., False), (12., False))):
    """Carve the reconstruction's fitted mesh of real scans and compare with their real
    hulls: voxel count ratio and median one-sided distances between the hull surfaces."""
    from .r74_real_comparison import REAL_ROOT
    from .g17_leaf_tracker import RECON
    done = sorted(d for d in RECON.iterdir() if (d / "plant.xml").exists())
    pick = [done[k] for k in np.linspace(0, len(done) - 1, n_scans).astype(int)]
    rows = []
    for d in pick:
        src = Path(REAL_ROOT) / d.name
        real = real_voxels(src)
        rv, _ = read_obj(src / "plant_mesh.obj")
        fv, ff = fitted_mesh_in_rig(d)
        for dil, top in settings:
            vol, lo_i = carve(fv, ff, dil, top)
            sv, _ = hull_surface(vol, lo_i)
            rng = np.random.default_rng(0)
            a = rv[rng.choice(len(rv), min(40000, len(rv)), replace=False)]
            b = sv[rng.choice(len(sv), min(40000, len(sv)), replace=False)]
            rows.append({"scan": d.name, "dilate_mm": dil, "top": top, "real_voxels": len(real),
                         "synthetic_voxels": int(vol.sum()), "ratio": vol.sum() / len(real),
                         "real_to_synthetic_mm": 1000 * one_sided(a, b), "synthetic_to_real_mm": 1000 * one_sided(b, a)})
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--scans", type=int, default=6)
    m = sub.add_parser("make")
    m.add_argument("mesh", type=Path)
    m.add_argument("out_dir", type=Path)
    m.add_argument("--yup", action="store_true", help="the mesh is y-up (the generator's convention)")
    m.add_argument("--dilate-mm", type=float, default=DILATE_MM)
    m.add_argument("--top", action="store_true")
    a = ap.parse_args()
    if a.mode == "calibrate":
        rows = calibrate(a.scans)
        Path("reports/g19_calibration.json").write_text(json.dumps(rows, indent=1))
        return
    if a.mesh.suffix == ".xml":
        from .g14_sampler import mesh
        a.out_dir.mkdir(parents=True, exist_ok=True)
        obj = mesh(a.mesh, a.out_dir / "generated.obj")
        v, f = read_obj(obj)
        v = yup_to_rig(v)
    else:
        v, f = read_obj(a.mesh)
        if a.yup:
            v = yup_to_rig(v)
    print(make_scan(v, f, a.out_dir, a.dilate_mm, a.top))


if __name__ == "__main__":
    main()
