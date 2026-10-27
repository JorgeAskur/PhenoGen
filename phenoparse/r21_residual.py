"""R21: where does the 36.6 mm floor actually live?

Six fitting runs across five parameterisations all plateau at 30-40 mm on mature
plants. "The procedural model cannot represent real maize" is the conclusion, but
as stated it is useless to whoever might fix the model. This turns it into a
list: which parts of the plant the best-fit reconstruction misses, and which
parts it invents.

Two directions, kept separate because they mean different things:

    completeness   real surface with no generated surface near it
                   -> structure the model cannot produce
    accuracy       generated surface with no real surface near it
                   -> structure the model produces that is not there

Attribution uses the fact that the GENERATED side is labelled: the C API writes
`stem_0` and `leaf_i` groups, so every generated hull point inherits a part label
by nearest-surface transfer. Real points inherit the label of whatever generated
part is nearest, which answers "what was supposed to cover this".

Geometry is also binned by normalised height and by radius from the stem axis,
because those separate causes the part labels cannot: a residual in the bottom
band is pot and soil (the real scans contain both and the generator has no
concept of either), and a residual at large radius is outer canopy.

Descriptors come from R17 (the richest fit that saved its parameter vectors;
R19/R20 did not). Its floor is 39.6 mm median against the 36.6 mm pooled best, so
the residual structure is the same even though the magnitude is ~3 mm higher.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .g12_viewsweep import pick_angles
from .geom import load_obj_groups, sample_surface
from .r14_reconstruct import canonical, fit_height, to_hull, yaw
from .r17_fullfit import unpack
from .realdata import load_mesh, sessions, to_training_frame

NEAR = 0.010          # a point is "explained" if something is within 10 mm


def align(ref: np.ndarray, gen: np.ndarray, steps: int = 36):
    """Canonical frames, then the yaw that minimises one-way median distance."""
    ref, gen = canonical(ref), canonical(gen)
    rng = np.random.default_rng(0)
    sub = lambda p, n: p[rng.choice(len(p), n, replace=False)] if len(p) > n else p
    ts = cKDTree(sub(ref, 30_000))
    gs = sub(gen, 12_000)
    ang = min(((np.median(ts.query(yaw(gs, a), k=1)[0]), a)
               for a in np.linspace(0, 360, steps, endpoint=False)))[1]
    return ref, yaw(gen, ang), ang


def part_labels(mesh_path: Path, pts: np.ndarray) -> np.ndarray:
    """Nearest-surface transfer of stem/leaf labels onto hull points.

    -1 stem, 0..k-1 leaf index. The hull loses part identity, so it is recovered
    from the labelled generator surface the hull was carved from.
    """
    groups = load_obj_groups(mesh_path)
    P, L = [], []
    for name, g in groups.items():
        if len(g.faces) == 0:
            continue
        tri = g.vertices[g.faces]
        area = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
        n = max(int(area * 300_000), 300)
        P.append(sample_surface(g, n, seed=5))
        lab = -1 if name.startswith("stem") else (
            int(name.split("_")[1]) if name.startswith("leaf_") else -2)
        L.append(np.full(n, lab, dtype=np.int16))
    if not P:
        return np.full(len(pts), -2, dtype=np.int16)
    surf, lab = np.vstack(P), np.concatenate(L)
    return lab[cKDTree(surf).query(pts, k=1)[1]]


def profile(d: np.ndarray, y: np.ndarray, r: np.ndarray, h: float) -> dict:
    """Share of unexplained points by height band and by radius band."""
    out = {}
    bad = d > NEAR
    tot = max(bad.sum(), 1)
    for name, lo, hi in [("base 0-15%", 0.0, 0.15), ("lower 15-40%", 0.15, 0.40),
                         ("mid 40-70%", 0.40, 0.70), ("upper 70-100%", 0.70, 1.01)]:
        m = (y >= lo * h) & (y < hi * h)
        out[f"h:{name}"] = {"share_of_unexplained": float(bad[m].sum() / tot),
                            "frac_unexplained": float(bad[m].mean()) if m.any() else 0.0,
                            "n": int(m.sum())}
    # Radius is normalised by the plant's own 95th-percentile spread. Absolute
    # bands are not comparable across a 0.75 m and a 2.0 m plant -- 5-15 cm is
    # against the stem on one and mid-canopy on the other, which inverted the
    # apparent trend the first time this was run.
    r95 = max(float(np.percentile(r, 95)), 1e-6)
    rn = r / r95
    for name, lo, hi in [("r<20% (stem)", 0.0, 0.20), ("r 20-50%", 0.20, 0.50),
                         ("r 50-80%", 0.50, 0.80), ("r>80% (tips)", 0.80, 9.9)]:
        m = (rn >= lo) & (rn < hi)
        out[f"r:{name}"] = {"share_of_unexplained": float(bad[m].sum() / tot),
                            "frac_unexplained": float(bad[m].mean()) if m.any() else 0.0,
                            "n": int(m.sum())}
    return out


def radius(p: np.ndarray) -> np.ndarray:
    low = p[p[:, 1] < 0.2 * max(p[:, 1].max(), 1e-6)]
    c = np.median((low if len(low) > 20 else p)[:, [0, 2]], axis=0)
    return np.hypot(p[:, 0] - c[0], p[:, 2] - c[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", required=True)
    ap.add_argument("--r17", default="reports/r17_fullfit.json")
    ap.add_argument("--template", default="data/ProcMaize_cal/archive/ProcMaize_20000.xml")
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_res_tmp")
    ap.add_argument("--out", default="reports/r21_residual.json")
    a = ap.parse_args()

    from .maize_api import get_maize

    fits = {r["plant"]: r for r in json.loads(Path(a.r17).read_text())["rows"]}
    template = ET.parse(a.template)
    d0 = float(template.getroot().find("Tiller/leaves/leaf").attrib["distance"])
    maize = get_maize()()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    angles = pick_angles(a.views)

    ss = sessions(Path(a.real_root))
    by = defaultdict(list)
    for s in ss:
        by[s.plant].append(s)
    picks = []
    for p in sorted(by):
        picks += sorted(by[p], key=lambda x: x.when)[-2:]
    picks = picks[::max(1, len(picks) // 10)][:10]

    rows = []
    for k, s in enumerate(picks):
        f = fits.get(s.plant)
        if f is None:
            continue
        m = to_training_frame(load_mesh(s.path / "plant_mesh.obj"))
        h = float(m.vertices[:, 1].max())
        ref = sample_surface(m, 150_000, seed=1)

        leaves = unpack(np.array(f["theta"]), f["n_leaf"])
        xml, obj = tmp / f"r{k}.xml", tmp / f"r{k}.obj"
        mesh, _ = fit_height(maize, template, xml, obj, leaves, h, d0)
        if mesh is None:
            continue
        gen_raw = to_hull(mesh, angles, seed=k, full=True)
        ref_c, gen_c, ang = align(ref, gen_raw)

        d_ref = cKDTree(gen_c).query(ref_c, k=1)[0]        # completeness
        d_gen = cKDTree(ref_c).query(gen_c, k=1)[0]        # accuracy
        hh = float(ref_c[:, 1].max())
        lab = part_labels(obj, gen_raw)                    # labels in raw frame

        # accuracy by generated part
        by_part = {}
        for name, sel in (("stem", lab == -1), ("leaves", lab >= 0)):
            if sel.sum() > 50:
                by_part[name] = {
                    "share_of_excess": float((d_gen[sel] > NEAR).sum()
                                             / max((d_gen > NEAR).sum(), 1)),
                    "frac_excess": float((d_gen[sel] > NEAR).mean()),
                    "n": int(sel.sum())}

        # Tolerance sweep: separates "the structure is there but misplaced" from
        # "the structure is absent". Misplacement saturates quickly as the
        # tolerance grows; absence does not.
        tol = {}
        for t_mm in (5, 10, 20, 40, 80, 160):
            t = t_mm / 1000.0
            tol[str(t_mm)] = {"complete": float((d_ref <= t).mean()),
                              "accurate": float((d_gen <= t).mean())}
        rows.append({
            "tolerance_sweep": tol,
            "plant": s.plant, "genotype": s.genotype, "height_m": h,
            "n_leaf": f["n_leaf"], "yaw_deg": ang,
            "chamfer_mm": 500 * float(np.median(d_ref) + np.median(d_gen)),
            "completeness_10mm": float((d_ref <= NEAR).mean()),
            "accuracy_10mm": float((d_gen <= NEAR).mean()),
            "unexplained_real": profile(d_ref, ref_c[:, 1], radius(ref_c), hh),
            "excess_generated": profile(d_gen, gen_c[:, 1], radius(gen_c), hh),
            "accuracy_by_part": by_part,
        })
        print(f"  {k:2d} {s.genotype:8s} h={h:.2f}  complete {rows[-1]['completeness_10mm']:.3f}"
              f"  accurate {rows[-1]['accuracy_10mm']:.3f}", flush=True)

    if not rows:
        return

    def agg(key, prefix):
        keys = [k for k in rows[0][key] if k.startswith(prefix)]
        return {k: (float(np.mean([r[key][k]["share_of_unexplained"] for r in rows])),
                    float(np.mean([r[key][k]["frac_unexplained"] for r in rows])))
                for k in keys}

    print(f"\n=== UNEXPLAINED REAL SURFACE (structure the model cannot produce)")
    print(f"{'band':22s}{'share of residual':>19s}{'unexplained in band':>21s}")
    for k, (sh, fr) in agg("unexplained_real", "h:").items():
        print(f"  {k[2:]:20s}{100*sh:16.0f}%{100*fr:20.0f}%")
    for k, (sh, fr) in agg("unexplained_real", "r:").items():
        print(f"  {k[2:]:20s}{100*sh:16.0f}%{100*fr:20.0f}%")

    print(f"\n=== EXCESS GENERATED SURFACE (structure the model invents)")
    for k, (sh, fr) in agg("excess_generated", "h:").items():
        print(f"  {k[2:]:20s}{100*sh:16.0f}%{100*fr:20.0f}%")
    for k, (sh, fr) in agg("excess_generated", "r:").items():
        print(f"  {k[2:]:20s}{100*sh:16.0f}%{100*fr:20.0f}%")

    print(f"\n=== EXCESS BY GENERATED PART")
    for p in ("stem", "leaves"):
        v = [r["accuracy_by_part"][p] for r in rows if p in r["accuracy_by_part"]]
        if v:
            print(f"  {p:20s}{100*np.mean([x['share_of_excess'] for x in v]):16.0f}%"
                  f"{100*np.mean([x['frac_excess'] for x in v]):20.0f}%")

    print(f"\ncompleteness {np.mean([r['completeness_10mm'] for r in rows]):.3f}   "
          f"accuracy {np.mean([r['accuracy_10mm'] for r in rows]):.3f}   "
          f"(fraction within {1000*NEAR:.0f} mm)")

    Path(a.out).write_text(json.dumps({"near_m": NEAR, "rows": rows}, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
