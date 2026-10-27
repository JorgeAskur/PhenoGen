"""G66: each leaf grows, opens and droops as one life, not day by day.

The user (2026-10-21), on the G65 GIFs: "it seems that the plants are growing differently, on the generated plants
new leaves just pop in, and then the leaves dont grow enough, nor droop enough and when they fold, they dont do it
in a way that makes logical sense, they either just fold at the beginning or never do, even if the leaf is huge".

Measured per leaf track (fold 1, leaves that appear during the season; reconstruction vs generated G65):
- pop in: a leaf is first seen at 73% of its final length (0.43 m) in both. The reconstruction cannot separate a
  leaf still in the whorl, so the generator, which learns from it, has no emerging leaves at all;
- droop over a leaf's life: real 97 -> 104 -> 108 -> 120 -> 131 -> 140 deg by 3-day age bins; generated 92 -> 93
  -> 93 -> 100 -> 110 -> 145 (too little through most of the life, then a jump);
- where it folds: the droop exponent of one leaf varies over its life with sd 0.43 generated against 0.23 real
  (G62's spread and G64/G65's per-day shape solve set it day by day), so the bend moves along the leaf;
- opening: real leaf angle falls with age (48.5 -> 38.8); generated rises (45 -> 50) before falling.

What G66 does, per leaf track over the whole generated sequence (after G60, G62's droop spread and G65's shapes;
before G63's breaks):
1. one fold for life: the exponent is the median over the leaf's days, kept within EXPONENT;
2. angle and droop by age: the generated series smoothed over days (SMOOTH), shifted by the real - generated mean at
   the leaf's age (``calibrate``: the training plants' reconstructions against their generated copies, by age bin),
   and droop never decreasing over the leaf's life;
3. emergence: on the PRE days before a leaf's first generated day, the leaf is drawn emerging from the top of the
   plant: rolled up and upright (angle UPRIGHT, droop and twist small), its length growing from EMERGE_FRACTION of its
   first length; over its first UNFURL days it opens to its own angle and droop.
Leaves under 20 cm are not counted in the realism bar's traits; emerging leaves above it are, which the
reconstruction never sees (the comparison is reported with that caveat).

usage:
    python -m phenoparse.g66_leaf_life calibrate --real P [P ...] --generated DIR [DIR ...] --out MODEL
    python -m phenoparse.g66_leaf_life PLANT ... --breaks G63 --spread G62 --shape G64 --life G66 (as G65, plus --life)
"""
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g59_leaf_breaks as g59
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62
from phenoparse import g63_break_timing as g63
from phenoparse import g65_late_look as g65

EXPONENT = (1.0, 2.4)
AGE_BINS = np.array([0., 3., 6., 9., 12., 15.])      # bin starts (days since first seen); last bin open
SMOOTH = 2.                                           # days: Gaussian smoothing of a leaf's angle and droop
PRE, EMERGE_FRACTION, UPRIGHT, UNFURL = 6., .3, 78., 4.
EMERGE_DROOP, EMERGE_TWIST, EMERGE_DISTANCE = 4., 8., .005


def age_bin(a: float) -> int:
    return int(np.clip(np.searchsorted(AGE_BINS, a, side="right") - 1, 0, len(AGE_BINS) - 1))


def tracks_of(folders: list[tuple[float, Path]]) -> dict:
    """track -> [(day, angle, droop)] over the sequence."""
    out = defaultdict(list)
    for day, f in folders:
        tr = json.loads((f / "tracks.json").read_text())
        for t, l in zip(tr, ET.parse(f / "plant.xml").getroot().iter("leaf")):
            out[t].append((day, float(l.get("leafAngle")), -float(l.get("droopiness"))))
    return out


def by_age(folders: list[tuple[float, Path]], start: float) -> list[list]:
    rows = [[] for _ in AGE_BINS]
    for t, s in tracks_of(folders).items():
        if s[0][0] <= start + .5:                    # present at the first scan: its age is unknown
            continue
        for d, a, dr in s:
            rows[age_bin(d - s[0][0])].append((a, dr))
    return rows


def calibrate(real: list[str], generated: list[Path]) -> dict:
    R, G = [[] for _ in AGE_BINS], [[] for _ in AGE_BINS]
    for p in real:
        sc = g23.plant_scans(p)
        for b, v in enumerate(by_age(sc, sc[0][0])):
            R[b] += v
    for g in generated:
        f = [(float(x.name[4:]), x) for x in sorted(g.glob("day_*"))]
        for b, v in enumerate(by_age(f, f[0][0])):
            G[b] += v
    R, G = [np.array(x) for x in R], [np.array(x) for x in G]
    return {"age_bins": AGE_BINS.tolist(),
            "angle_shift": [float(r[:, 0].mean() - g[:, 0].mean()) for r, g in zip(R, G)],
            "droop_shift": [float(r[:, 1].mean() - g[:, 1].mean()) for r, g in zip(R, G)],
            "real": [r.mean(0).tolist() for r in R], "gen": [g.mean(0).tolist() for g in G],
            "n": [[len(r), len(g)] for r, g in zip(R, G)]}


def smooth(days: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = np.exp(-.5 * ((days[:, None] - days[None, :]) / SMOOTH) ** 2)
    return (w @ v) / w.sum(1)


def apply(written: list[Path], model: dict) -> dict:
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    days = np.array([float(x.parent.name[4:]) for x in written])
    trees = [ET.parse(x) for x in written]
    tracks = [json.loads((x.parent / "tracks.json").read_text()) for x in written]
    life = defaultdict(list)                               # track -> [(k, leaf element)]
    for k, (t, tr) in enumerate(zip(trees, tracks)):
        for tid, l in zip(tr, t.getroot().iter("leaf")):
            life[tid].append((k, l))
    shift_a = lambda a: float(np.interp(a, AGE_BINS + 1.5, model["angle_shift"]))
    shift_d = lambda a: float(np.interp(a, AGE_BINS + 1.5, model["droop_shift"]))
    emerged = {}
    for tid, s in life.items():
        ks = np.array([k for k, _ in s])
        d = days[ks]
        first = d[0]
        new = first > days[0] + .5
        ang = np.array([float(l.get("leafAngle")) for _, l in s])
        dr = np.array([-float(l.get("droopiness")) for _, l in s])
        ex = float(np.clip(np.median([float(l.get("droopExponent")) for _, l in s]), *EXPONENT))
        age = d - first
        if new:
            ang = smooth(d, ang) + np.array([shift_a(a) for a in age])
            dr = smooth(d, dr) + np.array([shift_d(a) for a in age])
        else:
            ang, dr = smooth(d, ang), smooth(d, dr)
        dr = np.maximum.accumulate(np.clip(dr, 0., 300.))
        for i, (_, l) in enumerate(s):
            a, x = ang[i], dr[i]
            if new and age[i] < UNFURL:                     # opening out of the whorl
                w = age[i] / UNFURL
                a = UPRIGHT + (a - UPRIGHT) * w
                x = EMERGE_DROOP + (x - EMERGE_DROOP) * w
            l.set("leafAngle", f"{a:.6f}")
            l.set("droopiness", f"{-x:.6f}")
            l.set("droopExponent", f"{ex:.6f}")
        if new:
            emerged[tid] = (first, copy.deepcopy(s[0][1]), ex)
    # emergence: before its first day, the leaf rises out of the top of the plant, rolled and upright
    n_added = 0
    for tid, (first, proto, ex) in emerged.items():
        L1 = float(proto.get("leafLength"))
        for k in np.where((days < first) & (days >= first - PRE))[0]:
            f = EMERGE_FRACTION + (1 - EMERGE_FRACTION) * (days[k] - (first - PRE)) / PRE
            l = copy.deepcopy(proto)
            l.set("leafLength", f"{L1 * f:.6f}")
            l.set("distance", f"{EMERGE_DISTANCE:.6f}")
            l.set("leafAngle", f"{UPRIGHT:.6f}")
            l.set("droopiness", f"{-EMERGE_DROOP:.6f}")
            l.set("droopExponent", f"{ex:.6f}")
            l.set("leafTwist", f"{EMERGE_TWIST:.6f}")
            l.set("sideBend", "0")
            for kk in ("breakPos", "breakAngle"):
                l.attrib.pop(kk, None)
            leaves = trees[k].getroot().find("Tiller").find("leaves")
            leaves.append(l)
            leaves.set("number", str(len(list(leaves.iter("leaf")))))
            tracks[k].append(tid)
            n_added += 1
    for x, t, tr in zip(written, trees, tracks):
        # emerging leaves are the youngest: keep them last (top), in emergence order
        leaves = t.getroot().find("Tiller").find("leaves")
        t.write(x)
        (x.parent / "tracks.json").write_text(json.dumps(tr))
    return {"emerging_leaf_days": n_added, "tracks": len(life)}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, shape: dict, life_model: dict, dev: dict | None = None,
             posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    g65.apply(list(written), shape)
    info_life = apply(list(written), life_model)
    info = g63.apply(list(written), breaks, genotype, seed, plant)
    g21.mesh_all(list(written), get_maize()(str(g59.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g66.json").write_text(json.dumps({"genotype": genotype, **info_life}, indent=1))
    return written


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G66 leaf-life shifts")
        ap.add_argument("calibrate")
        ap.add_argument("--real", nargs="+", required=True)
        ap.add_argument("--generated", nargs="+", type=Path, required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        m = calibrate(a.real, a.generated)
        a.out.write_text(json.dumps(m, indent=1))
        print("age bin: real angle/droop | generated | shift")
        for b, s in enumerate(AGE_BINS):
            print(f"  {s:4.0f}+ {m['real'][b][0]:5.1f} {m['real'][b][1]:6.1f} | {m['gen'][b][0]:5.1f} {m['gen'][b][1]:6.1f} | "
                  f"{m['angle_shift'][b]:+5.1f} {m['droop_shift'][b]:+6.1f}")
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("plant",):
        ap.add_argument(k)
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    for k in ("--breaks", "--spread", "--shape", "--life"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    load = lambda p: json.loads(p.read_text())
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, load(a.variation), load(a.model), load(a.breaks),
                    load(a.spread), load(a.shape), load(a.life), dev=load(a.development), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
