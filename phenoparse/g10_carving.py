"""G4/G10: how many parameters survive a visual hull?

Carving both domains to visual hulls was chosen so synthetic and real data would
share a modality. That was the right call for a Chamfer-driven target. The target
that actually survived Phase 0 is different: it lives in fine per-leaf geometry --
leafTwist is cross-section torsion, leafWidth is lateral extent, waves are an edge
spectrum. A visual hull cannot represent concavity and fattens thin structure, so
it may reconcile the domains by moving both into a representation where most of
the target is unreadable.

This measures that directly. Synthetic meshes are rendered to silhouettes at the
same 10 turntable angles `maize_voxelization/carve.py` uses, carved to a voxel
hull, and the hull's boundary voxels are then run through the same features as
G8a. Segmentation is again an oracle (hull voxels labelled from the mesh), so the
comparison isolates what the hull representation costs.

The hull is reimplemented here rather than reusing carve.py: that script consumes
PNG masks from the real rig's directory layout and reports IoU against them, while
what is needed here is the hull geometry itself for meshes that never had images.
The turntable model, the angle list and the orthographic projection follow it.

Outputs reports/g10_carving.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .bladeframe import stem_centerline
from .g7_tierc import score
from .g8_occlusion import CIRCULAR, MIN_PTS, TARGETS, labelled_surface, leaf_row
from .geom import load_obj_groups, sample_surface, used_vertices

SIDE_ANGLES = [0, 36, 72, 90, 108, 144, 216, 252, 288, 324]   # from carve.py
IMG = 512
GRID = 176            # voxels per axis; ~6 mm at maize scale, near carve.py's 256
SAMPLES = 300_000     # surface samples used to paint each silhouette


def silhouettes(mesh_pts: np.ndarray, lo: np.ndarray, span: float):
    """One boolean mask per turntable angle, orthographic, painted from samples."""
    import cv2
    masks = []
    cx, cz = lo[0] + span / 2, lo[2] + span / 2
    for a in SIDE_ANGLES:
        t = np.deg2rad(a)
        u = (mesh_pts[:, 0] - cx) * np.cos(t) + (mesh_pts[:, 2] - cz) * np.sin(t)
        v = mesh_pts[:, 1] - lo[1]
        iu = np.clip(((u + span / 2) / span * (IMG - 1)).astype(int), 0, IMG - 1)
        iv = np.clip((v / span * (IMG - 1)).astype(int), 0, IMG - 1)
        m = np.zeros((IMG, IMG), np.uint8)
        m[iv, iu] = 255
        # close pinholes between samples so the silhouette is solid, as a real
        # segmented mask would be
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        masks.append(m > 0)
    return masks


def carve(masks, lo: np.ndarray, span: float) -> np.ndarray:
    """Voxels surviving every silhouette; returns boundary voxel centres."""
    g = np.linspace(0, span, GRID)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    alive = np.ones(len(pts), bool)
    cx = cz = span / 2

    for a, m in zip(SIDE_ANGLES, masks):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        p = pts[idx]
        t = np.deg2rad(a)
        u = (p[:, 0] - cx) * np.cos(t) + (p[:, 2] - cz) * np.sin(t)
        iu = np.clip(((u + span / 2) / span * (IMG - 1)).astype(int), 0, IMG - 1)
        iv = np.clip((p[:, 1] / span * (IMG - 1)).astype(int), 0, IMG - 1)
        alive[idx] = m[iv, iu]

    vol = alive.reshape(GRID, GRID, GRID)
    # boundary = occupied voxel with at least one empty 6-neighbour; this is the
    # hull's visible surface, the analogue of a scanned point cloud
    inner = np.ones_like(vol)
    inner[1:, :, :] &= vol[:-1, :, :]
    inner[:-1, :, :] &= vol[1:, :, :]
    inner[:, 1:, :] &= vol[:, :-1, :]
    inner[:, :-1, :] &= vol[:, 1:, :]
    inner[:, :, 1:] &= vol[:, :, :-1]
    inner[:, :, :-1] &= vol[:, :, 1:]
    surf = vol & ~inner
    out = pts[surf.ravel()]
    return out + lo


def run(count: int, out_json: Path, tmp: Path, archive: Path) -> dict:
    from .maize_api import get_maize
    Maize = get_maize()
    tmp.mkdir(parents=True, exist_ok=True)
    gen = tmp / "gen"
    gen.mkdir(exist_ok=True)

    xmls = sorted(archive.glob("ProcMaize_*[0-9].xml"))[:count]
    print(f"rebuilding meshes for {len(xmls)} plants ...")
    m = Maize()
    for src in xmls:
        m.load_xml(str(src))
        m.save_obj(str(gen / f"p_{src.stem}.obj"))
        shutil.copyfile(src, gen / f"p_{src.stem}.xml")

    print(f"carving at {GRID}^3 from {len(SIDE_ANGLES)} views ...")
    rows, targs = [], {t: [] for t in TARGETS}
    thick = []

    for j, xml in enumerate(sorted(gen.glob("p_*.xml"))):
        groups = load_obj_groups(xml.with_suffix(".obj"))
        if "stem_0" not in groups:
            continue
        surf_pts, surf_lab = labelled_surface(groups, per_m2=600_000)
        allpts = np.vstack([used_vertices(g) for g in groups.values()])
        lo = allpts.min(axis=0) - 0.01
        span = float((allpts.max(axis=0) - lo).max()) + 0.02

        dense = np.vstack([sample_surface(g, max(2000, SAMPLES // len(groups)), seed=5)
                           for g in groups.values()])
        hull = carve(silhouettes(dense, lo, span), lo, span)
        if len(hull) < 500:
            continue

        # how far the hull sits from the true surface: the fattening cost
        d, nn = cKDTree(surf_pts).query(hull, k=1)
        thick.append(float(np.median(d)))
        lab = surf_lab[nn]

        stem_mask = lab == "stem_0"
        stem_xz = (np.array([np.median(hull[stem_mask, 0]), np.median(hull[stem_mask, 2])])
                   if stem_mask.sum() > 20 else np.array([np.median(hull[:, 0]),
                                                          np.median(hull[:, 2])]))
        line = stem_centerline(hull[stem_mask]) if stem_mask.sum() >= 30 else np.zeros((0, 3))

        leaves = list(ET.parse(xml).getroot().iter("leaf"))
        n = len(leaves)
        for i, leaf in enumerate(leaves):
            sel = hull[lab == f"leaf_{i}"]
            if len(sel) < MIN_PTS:
                continue
            rows.append(leaf_row(sel, stem_xz, line, i, n))
            for t in TARGETS:
                targs[t].append(float(leaf.attrib[t]))
        if (j + 1) % 20 == 0:
            print(f"  {j + 1} plants, {len(rows)} leaves")

    if not rows:
        raise SystemExit("no hull leaves scored")
    keys = sorted(rows[0])
    X = np.array([[r[k] for k in keys] for r in rows])
    Xp = np.array([[r[k] for k in ("idx", "t", "n_leaves")] for r in rows])
    print(f"{len(rows)} hull leaves, median hull-to-surface {np.median(thick) * 1000:.1f} mm")

    out = []
    for t in TARGETS:
        circ = t in CIRCULAR
        y = np.asarray(targs[t])
        r_geo, e_geo = score(y, X, circ)
        r_pri, e_pri = score(y, Xp, circ)
        out.append({"param": t, "circular": circ, "hull_r2": r_geo,
                    "prior_r2": r_pri, "gain": r_geo - r_pri,
                    "hull_ang_err": e_geo, "prior_ang_err": e_pri})

    result = {"n_plants": len(xmls), "grid": GRID, "views": len(SIDE_ANGLES),
              "n_leaves": len(rows),
              "median_hull_to_surface_m": float(np.median(thick)), "rows": out}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--out", default="reports/g10_carving.json")
    ap.add_argument("--tmp", default="_g10_tmp")
    ap.add_argument("--archive", default="data/ProceduralDataWithTassels")
    a = ap.parse_args()
    r = run(a.count, Path(a.out), Path(a.tmp), Path(a.archive))
    G8A = {"leafLength": 0.970, "leafWidth": 0.764, "leafAngle": 0.972,
           "droopiness": 0.637, "leafTwist": 0.744, "leafAzimuthDeg": 0.469,
           "waveLAmp": 0.560, "waveLFreq": 0.451, "stemInclinationDeg": 0.563}
    print(f"\n{'parameter':20s} {'cloud (G8a)':>12s} {'hull':>8s} {'cost':>7s} {'prior':>8s}")
    for row in r["rows"]:
        o = G8A[row["param"]]
        print(f"{row['param']:20s} {o:12.3f} {row['hull_r2']:8.3f} "
              f"{o - row['hull_r2']:7.3f} {row['prior_r2']:8.3f}")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
