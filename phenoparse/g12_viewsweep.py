"""G12: how many views do you actually need?

G11 showed 10 views lift every parameter well above the shipped single view. The
curve between 1 and 10 was never measured, and it sizes the re-capture: cost and
storage scale with view count, and 64k plants x 10 views does not fit on disk.

Visibility is computed once per angle per plant, then subsets are unioned, so the
whole sweep costs one pass.

Angle subsets are chosen greedily from the real rig's ten angles to maximise the
minimum circular separation -- the best k views you could actually collect on that
turntable, not an arbitrary prefix.

Outputs reports/g12_viewsweep.json.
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
from .g11_multiview import visible_from
from .geom import load_obj_groups

COUNTS = [1, 2, 3, 4, 6, 8, 10]


def pick_angles(k: int) -> list[int]:
    """Greedy max-min circular separation over the rig's available angles."""
    if k >= len(SIDE_ANGLES):
        return list(SIDE_ANGLES)
    chosen = [SIDE_ANGLES[0]]
    while len(chosen) < k:
        best, best_sep = None, -1.0
        for a in SIDE_ANGLES:
            if a in chosen:
                continue
            sep = min(min(abs(a - c) % 360, 360 - abs(a - c) % 360) for c in chosen)
            if sep > best_sep:
                best, best_sep = a, sep
        chosen.append(best)
    return sorted(chosen)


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

    subsets = {k: pick_angles(k) for k in COUNTS}
    for k, a in subsets.items():
        print(f"  {k:2d} views: {a}")

    rows = {k: [] for k in COUNTS}
    targs = {k: {t: [] for t in TARGETS} for k in COUNTS}
    cover = {k: [] for k in COUNTS}

    print("computing per-angle visibility ...")
    for j, xml in enumerate(sorted(gen.glob("p_*.xml"))):
        groups = load_obj_groups(xml.with_suffix(".obj"))
        if "stem_0" not in groups:
            continue
        surf, lab = labelled_surface(groups, per_m2=600_000)
        vis = {a: visible_from(surf, a) for a in SIDE_ANGLES}
        leaves = list(ET.parse(xml).getroot().iter("leaf"))
        n = len(leaves)

        for k in COUNTS:
            seen = np.zeros(len(surf), bool)
            for a in subsets[k]:
                seen |= vis[a]
            cover[k].append(float(seen.mean()))
            pts, plab = surf[seen], lab[seen]

            sm = plab == "stem_0"
            stem_xz = (np.array([np.median(pts[sm, 0]), np.median(pts[sm, 2])])
                       if sm.sum() > 20
                       else np.array([np.median(pts[:, 0]), np.median(pts[:, 2])]))
            line = stem_centerline(pts[sm]) if sm.sum() >= 30 else np.zeros((0, 3))

            for i, leaf in enumerate(leaves):
                sel = pts[plab == f"leaf_{i}"]
                if len(sel) < MIN_PTS:
                    continue
                rows[k].append(leaf_row(sel, stem_xz, line, i, n))
                for t in TARGETS:
                    targs[k][t].append(float(leaf.attrib[t]))
        if (j + 1) % 25 == 0:
            print(f"  {j + 1} plants")

    out = {}
    keys = sorted(rows[COUNTS[-1]][0])
    for k in COUNTS:
        X = np.array([[r[key] for key in keys] for r in rows[k]])
        res = {}
        for t in TARGETS:
            r2, _ = score(np.asarray(targs[k][t]), X, t in CIRCULAR)
            res[t] = r2
        out[k] = {"angles": subsets[k], "coverage": float(np.mean(cover[k])),
                  "n_leaves": len(rows[k]), "r2": res,
                  "mean_r2": float(np.mean(list(res.values())))}
        print(f"  {k:2d} views -> coverage {out[k]['coverage']:.1%}  "
              f"mean R2 {out[k]['mean_r2']:.3f}")

    result = {"n_plants": len(xmls), "by_views": out}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--out", default="reports/g12_viewsweep.json")
    ap.add_argument("--tmp", default="_g12_tmp")
    ap.add_argument("--archive", default="data/ProceduralDataWithTassels")
    a = ap.parse_args()
    r = run(a.count, Path(a.out), Path(a.tmp), Path(a.archive))

    hdr = "".join(f"{k:>8d}" for k in COUNTS)
    print(f"\n{'parameter':20s}{hdr}")
    for t in TARGETS:
        line = "".join(f"{r['by_views'][k]['r2'][t]:8.3f}" for k in COUNTS)
        print(f"{t:20s}{line}")
    print(f"{'coverage':20s}" + "".join(
        f"{r['by_views'][k]['coverage'] * 100:7.1f}%" for k in COUNTS))
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
