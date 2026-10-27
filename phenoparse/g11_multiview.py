"""G11: the control G10 needs — 10 views of surface points, no carving.

G10 compared one view of surface points against ten views carved to a hull, which
confounds view count with representation. This holds the view count at ten and
removes the carving, so the two differences separate:

    G8a  1 view,  surface points
    G11  10 views, surface points   <- this
    G10  10 views, carved hull

G11 minus G8a is what extra views buy. G10 minus G11 is what carving costs.

Visibility per view is an orthographic z-buffer over densely sampled surface
points, at the same turntable angles carve.py uses. Segmentation is an oracle, as
in G8a and G10, so all three columns are comparable.

Outputs reports/g11_multiview.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .bladeframe import stem_centerline
from .g7_tierc import score
from .g8_occlusion import CIRCULAR, MIN_PTS, TARGETS, labelled_surface, leaf_row
from .g10_carving import SIDE_ANGLES
from .geom import load_obj_groups

RES = 420          # z-buffer resolution per view
EPS = 0.004        # depth tolerance for calling a sample front-most, metres


def visible_from(pts: np.ndarray, angle_deg: float, res: int = RES) -> np.ndarray:
    """Orthographic z-buffer visibility for one turntable angle."""
    t = np.deg2rad(angle_deg)
    # view direction rotates about Y; u is across, d is depth
    u = pts[:, 0] * np.cos(t) + pts[:, 2] * np.sin(t)
    d = -pts[:, 0] * np.sin(t) + pts[:, 2] * np.cos(t)
    v = pts[:, 1]

    span = max(np.ptp(u), np.ptp(v)) or 1.0
    iu = np.clip(((u - u.min()) / span * (res - 1)).astype(int), 0, res - 1)
    iv = np.clip(((v - v.min()) / span * (res - 1)).astype(int), 0, res - 1)

    buf = np.full((res, res), np.inf)
    np.minimum.at(buf, (iv, iu), d)
    return d <= buf[iv, iu] + EPS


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

    print(f"computing visibility over {len(SIDE_ANGLES)} views ...")
    rows, targs, cover = [], {t: [] for t in TARGETS}, []

    for xml in sorted(gen.glob("p_*.xml")):
        groups = load_obj_groups(xml.with_suffix(".obj"))
        if "stem_0" not in groups:
            continue
        surf, lab = labelled_surface(groups, per_m2=600_000)

        seen = np.zeros(len(surf), bool)
        for a in SIDE_ANGLES:
            seen |= visible_from(surf, a)
        cover.append(float(seen.mean()))

        pts, plab = surf[seen], lab[seen]
        stem_mask = plab == "stem_0"
        stem_xz = (np.array([np.median(pts[stem_mask, 0]), np.median(pts[stem_mask, 2])])
                   if stem_mask.sum() > 20
                   else np.array([np.median(pts[:, 0]), np.median(pts[:, 2])]))
        line = stem_centerline(pts[stem_mask]) if stem_mask.sum() >= 30 else np.zeros((0, 3))

        leaves = list(ET.parse(xml).getroot().iter("leaf"))
        n = len(leaves)
        for i, leaf in enumerate(leaves):
            sel = pts[plab == f"leaf_{i}"]
            if len(sel) < MIN_PTS:
                continue
            rows.append(leaf_row(sel, stem_xz, line, i, n))
            for t in TARGETS:
                targs[t].append(float(leaf.attrib[t]))

    keys = sorted(rows[0])
    X = np.array([[r[k] for k in keys] for r in rows])
    Xp = np.array([[r[k] for k in ("idx", "t", "n_leaves")] for r in rows])
    print(f"{len(rows)} leaves, surface coverage {np.mean(cover):.1%}")

    out = []
    for t in TARGETS:
        circ = t in CIRCULAR
        y = np.asarray(targs[t])
        r_geo, e_geo = score(y, X, circ)
        r_pri, e_pri = score(y, Xp, circ)
        out.append({"param": t, "circular": circ, "multiview_r2": r_geo,
                    "prior_r2": r_pri, "gain": r_geo - r_pri,
                    "multiview_ang_err": e_geo, "prior_ang_err": e_pri})

    result = {"n_plants": len(xmls), "views": len(SIDE_ANGLES),
              "surface_coverage": float(np.mean(cover)), "n_leaves": len(rows),
              "rows": out}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--out", default="reports/g11_multiview.json")
    ap.add_argument("--tmp", default="_g11_tmp")
    ap.add_argument("--archive", default="data/ProceduralDataWithTassels")
    a = ap.parse_args()
    r = run(a.count, Path(a.out), Path(a.tmp), Path(a.archive))
    ONE = {"leafLength": 0.970, "leafWidth": 0.764, "leafAngle": 0.972,
           "droopiness": 0.637, "leafTwist": 0.744, "leafAzimuthDeg": 0.469,
           "waveLAmp": 0.560, "waveLFreq": 0.451, "stemInclinationDeg": 0.563}
    HULL = {"leafLength": 0.987, "leafWidth": 0.658, "leafAngle": 0.978,
            "droopiness": 0.620, "leafTwist": 0.435, "leafAzimuthDeg": 0.658,
            "waveLAmp": 0.446, "waveLFreq": 0.394, "stemInclinationDeg": 0.353}
    print(f"\n{'parameter':20s} {'1-view':>8s} {'10-view':>9s} {'hull':>8s} "
          f"{'views buy':>10s} {'carving costs':>14s}")
    for row in r["rows"]:
        p = row["param"]; mv = row["multiview_r2"]
        print(f"{p:20s} {ONE[p]:8.3f} {mv:9.3f} {HULL[p]:8.3f} "
              f"{mv - ONE[p]:10.3f} {HULL[p] - mv:14.3f}")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
