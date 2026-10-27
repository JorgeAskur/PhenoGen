"""G8a: what does occlusion cost, with segmentation held free?

Every readability figure so far (G5, G6, G7) was measured on a complete mesh whose
per-leaf segmentation came free from OBJ object names. Those are upper bounds. The
real input is a single-view point cloud: roughly half the surface missing, and no
labels.

Two degradations are involved and they must not be conflated:

  occlusion      only part of each leaf is present
  segmentation   which points belong to which leaf is unknown

This measures occlusion ALONE. Per-leaf labels are transferred from the exactly
regenerated mesh to the shipped cloud by nearest labelled vertex, so segmentation
is an oracle and any drop is attributable to missing surface. G8b will remove the
oracle.

Cloud points further than REJECT_M from the mesh are dropped: the corpus was
generated with tassels and the pymaize C API builds none, so tassel points have no
counterpart to label. Verified alignment: median point-to-mesh distance 0.34 mm.

Both feature sets are computed on the same plants in one run, so the complete-mesh
column is a matched baseline rather than a figure carried over from another gate.

Outputs reports/g8_occlusion.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .bladeframe import blade_frame, stem_centerline, stem_local_features
from .g7_tierc import features, score
from .geom import load_obj_groups, sample_surface, used_vertices

REJECT_M = 0.003      # ~2x the labelled-surface sample spacing
MIN_PTS = 64          # a leaf needs this many visible points to be described

TARGETS = [
    "leafLength", "leafWidth", "leafAngle", "droopiness", "leafTwist",
    "leafAzimuthDeg", "waveLAmp", "waveLFreq", "stemInclinationDeg",
]
CIRCULAR = {"leafAzimuthDeg"}


def load_ply(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        fields = []
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                fields.append(line.split()[1:])
            elif line == "end_header":
                break
        dt = np.dtype([(nm, {"double": "f8", "float": "f4"}[t]) for t, nm in fields])
        a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], axis=1).astype(np.float64)


def labelled_surface(groups: dict, per_m2: int = 400_000):
    """Densely sample every group's surface, carrying its label.

    Labelling against mesh *vertices* is wrong here: the generator's vertices sit
    ~7.5 mm apart, so an on-surface cloud point is routinely further than the
    rejection threshold from the nearest vertex and gets discarded. Sampling the
    surface area-proportionally puts labelled points ~1.5 mm apart, which both
    labels correctly and gives an honest basis for measuring visibility.
    """
    pts, labels = [], []
    for name, g in groups.items():
        tri = g.vertices[g.faces]
        area = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
        n = max(int(area * per_m2), 200)
        pts.append(sample_surface(g, n, seed=3))
        labels.append(np.full(n, name, dtype=object))
    return np.vstack(pts), np.concatenate(labels)


def label_cloud(surf: np.ndarray, surf_lab: np.ndarray, cloud: np.ndarray):
    """Label cloud points by nearest sampled surface point, rejecting outliers.

    Rejected points are overwhelmingly tassel: the corpus was generated with
    tassels and the C API builds none, so those points have no counterpart.
    """
    d, j = cKDTree(surf).query(cloud, k=1)
    keep = d <= REJECT_M
    return surf_lab[j[keep]], cloud[keep], float(keep.mean())


def visible_fraction(surf: np.ndarray, mask: np.ndarray, cloud: np.ndarray) -> float:
    """Share of one part's surface that has a cloud point near it.

    Measured on the sampled surface, so it is a genuine area fraction rather than
    a ratio between two differently-scaled point counts.
    """
    if not mask.any() or len(cloud) == 0:
        return 0.0
    d, _ = cKDTree(cloud).query(surf[mask], k=1)
    return float((d <= REJECT_M).mean())


def leaf_row(pts: np.ndarray, stem_xz: np.ndarray, line: np.ndarray,
             i: int, n_leaves: int) -> dict:
    axes, local = blade_frame(pts, stem_xz)
    f = features(local)
    proj = (pts - pts.mean(axis=0)) @ axes[0]
    base = pts[proj <= np.percentile(proj, 5)].mean(axis=0)
    tip = pts[proj >= np.percentile(proj, 95)].mean(axis=0)
    f.update(stem_local_features(line, float(base[1])))

    # World-frame orientation. Everything in features() lives in the blade's own
    # frame, which is exactly what makes it comparable across leaves -- and
    # exactly what erases leafAzimuthDeg, since azimuth IS the blade's compass
    # bearing. These restore it, as sin/cos so the 0/360 wrap stays continuous.
    for nm, vec in (("axis", axes[0]), ("normal", axes[2])):
        ang = np.arctan2(vec[2], vec[0])
        f[f"w_{nm}_s"] = float(np.sin(ang))
        f[f"w_{nm}_c"] = float(np.cos(ang))
        f[f"w_{nm}_y"] = float(vec[1])
    bear = np.arctan2(tip[2] - stem_xz[1], tip[0] - stem_xz[0])
    f["w_bear_s"] = float(np.sin(bear))
    f["w_bear_c"] = float(np.cos(bear))
    bbear = np.arctan2(base[2] - stem_xz[1], base[0] - stem_xz[0])
    f["w_base_s"] = float(np.sin(bbear))
    f["w_base_c"] = float(np.cos(bbear))
    f["w_reach"] = float(np.hypot(tip[0] - stem_xz[0], tip[2] - stem_xz[1]))

    # Orientation-independent bearing. base/tip above rely on blade_frame having
    # picked the right end, which a partial view can get wrong when the base is
    # occluded -- and a flipped e0 puts the bearing 180 deg out. The centroid's
    # bearing from the stem axis, and the mass-weighted mean direction of all
    # points, need no base/tip decision at all.
    cen = pts.mean(axis=0)
    cbear = np.arctan2(cen[2] - stem_xz[1], cen[0] - stem_xz[0])
    f["w_cen_s"] = float(np.sin(cbear))
    f["w_cen_c"] = float(np.cos(cbear))
    off = pts[:, [0, 2]] - stem_xz
    r = np.hypot(off[:, 0], off[:, 1])
    ok = r > 1e-6
    if ok.any():
        u = off[ok] / r[ok, None]
        w = r[ok]                                   # far points fix the bearing best
        mx, mz = float((u[:, 0] * w).sum()), float((u[:, 1] * w).sum())
        nrm = np.hypot(mx, mz) or 1.0
        f["w_mean_s"], f["w_mean_c"] = mz / nrm, mx / nrm
        f["w_conc"] = float(nrm / w.sum())          # 1 = all points one bearing
    else:
        f["w_mean_s"] = f["w_mean_c"] = f["w_conc"] = 0.0
    f["w_cen_r"] = float(np.hypot(cen[0] - stem_xz[0], cen[2] - stem_xz[1]))

    f["idx"] = float(i)
    f["t"] = i / max(n_leaves - 1, 1)
    f["n_leaves"] = float(n_leaves)
    return f


def build(gen: Path, archive: Path, clouds: Path | None = None):
    full_rows, part_rows = [], []
    full_t = {t: [] for t in TARGETS}
    part_t = {t: [] for t in TARGETS}
    kept_fracs, vis_leaf, tot_leaf, pt_frac = [], 0, 0, []

    for xml in sorted(gen.glob("p_*.xml")):
        # meshes are written as p_<ProcMaize_NNNN>.obj so the cloud is recoverable
        ply = (clouds or archive) / (xml.with_suffix("").name.replace("p_", "") + ".ply")
        if not ply.exists():
            continue
        groups = load_obj_groups(xml.with_suffix(".obj"))
        stem = groups.get("stem_0")
        if stem is None:
            continue

        cloud = load_ply(ply)
        surf, surf_lab = labelled_surface(groups)
        lab, pts_kept, kept = label_cloud(surf, surf_lab, cloud)
        kept_fracs.append(kept)

        stem_full = used_vertices(stem)
        stem_xz = np.array([np.median(stem_full[:, 0]), np.median(stem_full[:, 2])])
        line_full = stem_centerline(stem_full)
        stem_part = pts_kept[lab == "stem_0"]
        line_part = stem_centerline(stem_part) if len(stem_part) >= 30 else line_full[:0]

        leaves = list(ET.parse(xml).getroot().iter("leaf"))
        n = len(leaves)
        for i, leaf in enumerate(leaves):
            g = groups.get(f"leaf_{i}")
            if g is None or len(g.faces) < 8:
                continue
            full_pts = used_vertices(g)
            if len(full_pts) < MIN_PTS:
                continue
            tot_leaf += 1
            part_pts = pts_kept[lab == f"leaf_{i}"]
            pt_frac.append(visible_fraction(surf, surf_lab == f"leaf_{i}", part_pts))
            if len(part_pts) < MIN_PTS:
                continue
            vis_leaf += 1

            full_rows.append(leaf_row(full_pts, stem_xz, line_full, i, n))
            part_rows.append(leaf_row(part_pts, stem_xz, line_part, i, n))
            for t in TARGETS:
                full_t[t].append(float(leaf.attrib[t]))
                part_t[t].append(float(leaf.attrib[t]))

    stats = {
        "cloud_points_labelled": float(np.mean(kept_fracs)) if kept_fracs else 0.0,
        "leaves_with_enough_points": vis_leaf / max(tot_leaf, 1),
        "median_visible_point_fraction": float(np.median(pt_frac)) if pt_frac else 0.0,
        "n_leaves_scored": vis_leaf,
    }
    return full_rows, part_rows, full_t, part_t, stats


def select(archive: Path, count: int):
    """Evenly-spaced subsample across the whole index range.

    The corpus is two populations -- mature plants at indices 0-31999 and small
    ones at 32000-63999 -- so taking the first N descriptors samples only the
    mature half and silently reports it as the corpus. Striding covers both.
    """
    xmls = sorted(archive.glob("ProcMaize_*[0-9].xml"))
    if count >= len(xmls):
        return xmls
    idx = np.linspace(0, len(xmls) - 1, count).astype(int)
    return [xmls[i] for i in np.unique(idx)]


def run(count: int, out_json: Path, tmp: Path, archive: Path,
        clouds: Path | None = None) -> dict:
    from .maize_api import get_maize
    Maize = get_maize()
    tmp.mkdir(parents=True, exist_ok=True)
    gen = tmp / "gen"
    gen.mkdir(exist_ok=True)

    xmls = select(archive, count)
    print(f"rebuilding meshes for {len(xmls)} plants ...")
    m = Maize()
    for src in xmls:
        m.load_xml(str(src))
        stem_id = src.stem                       # ProcMaize_NNNN
        m.save_obj(str(gen / f"p_{stem_id}.obj"))
        shutil.copyfile(src, gen / f"p_{stem_id}.xml")

    print("labelling clouds and extracting geometry ...")
    full_rows, part_rows, full_t, part_t, stats = build(gen, archive, clouds)
    if not part_rows:
        raise SystemExit("no leaves scored")
    keys = sorted(full_rows[0])
    Xf = np.array([[r[k] for k in keys] for r in full_rows])
    Xp = np.array([[r[k] for k in keys] for r in part_rows])
    Xprior = np.array([[r[k] for k in ("idx", "t", "n_leaves")] for r in part_rows])
    print(f"{len(part_rows)} leaves scored, {len(keys)} features")
    print(f"cloud points labelled: {stats['cloud_points_labelled']:.1%}   "
          f"leaves with >= {MIN_PTS} pts: {stats['leaves_with_enough_points']:.1%}   "
          f"median visible fraction: {stats['median_visible_point_fraction']:.1%}")

    rows = []
    for t in TARGETS:
        circ = t in CIRCULAR
        yf = np.asarray(full_t[t]); yp = np.asarray(part_t[t])
        r_full, e_full = score(yf, Xf, circ)
        r_part, e_part = score(yp, Xp, circ)
        r_pri, e_pri = score(yp, Xprior, circ)
        rows.append({"param": t, "circular": circ,
                     "complete_mesh_r2": r_full, "partial_cloud_r2": r_part,
                     "prior_r2": r_pri, "drop": r_full - r_part,
                     "gain_over_prior": r_part - r_pri,
                     "complete_ang_err": e_full, "partial_ang_err": e_part,
                     "prior_ang_err": e_pri})

    result = {"n_plants": len(xmls), **stats, "rows": rows}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--out", default="reports/g8_occlusion.json")
    ap.add_argument("--tmp", default="_g8_tmp")
    ap.add_argument("--archive", default="data/ProceduralDataWithTassels")
    ap.add_argument("--clouds", default=None, help="cloud dir if not the archive")
    a = ap.parse_args()
    r = run(a.count, Path(a.out), Path(a.tmp), Path(a.archive),
            Path(a.clouds) if a.clouds else None)
    print(f"\n{'parameter':20s} {'complete':>9s} {'partial':>9s} {'drop':>7s} "
          f"{'prior':>8s} {'gain':>7s}")
    for row in r["rows"]:
        print(f"{row['param']:20s} {row['complete_mesh_r2']:9.3f} "
              f"{row['partial_cloud_r2']:9.3f} {row['drop']:7.3f} "
              f"{row['prior_r2']:8.3f} {row['gain_over_prior']:7.3f}")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
