"""G64: leaf midribs shaped as the facility photos show them, not as the reconstruction does.

The user (2026-10-21), on the G63 GIFs: "the plants still do not look good, the leaves look very different, and they
do not seem to grow in the same way as the real plants do"; asked whether to learn from the photos where the
reconstruction misses, the user chose "Learn from the photos".

Why: the generator matches the reconstruction closely (leaf angle, droop and exponent by rank and by leaf age within
a few degrees; side silhouettes), but the reconstruction's midribs differ from the photos'. The rig's own skeleton
(skeleton_procedural.txt, fitted to the voxels carved from the 10 photos) moved into the reconstruction's frame
runs along 14,504 of the 23,472 reconstructed leaves (>= 20 cm, reps 1-3; mean distance 1.4-4 cm), and the pairs
(scripts/g64_skeleton.py) show, by stage and rank from the top:
- the youngest visible leaf stands up: base->tip elevation 36-42 deg on the photos mid/late season against 11-12
  in the reconstruction (rank 2: 31-32 against 21-22);
- older leaves (rank 3+) leave the stem 6-15 deg flatter and then droop less (same overall elevation and rise):
  the reconstruction starts them steeper and arches them more, which reads as a fountain.

What G64 does, after G62 (spread, waves, stem) and before G63's breaks: per leaf, its midrib shape (base elevation
over the first 15%, base->tip elevation, highest point / length; scripts/g64_engine_table.py: the engine's shape for
each angle, droop and exponent, interpolated) is moved by the mean photo - generated difference at its stage and
rank (training plants only: the photos' unbroken paired leaves against the generator's own training plants before
breaks, as G63 adds those; interpolated between stage centres and ranks), and the angle, droop and
exponent that draw the moved shape are solved for (least squares, staying near the leaf's own values).

usage:
    python -m phenoparse.g64_photo_shape estimate --plants P [P ...] --generated DIR [DIR ...] --out MODEL
    python -m phenoparse.g64_photo_shape PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           --breaks G63_MODEL --spread G62_MODEL --shape G64_MODEL [--span D] [...]
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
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

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "g64_engine_table.json"
SKELETON = ROOT / "reports" / "g64_skeleton.json"
STAGE_CENTRES = [6., 18., 30.]
RANKS = [1, 2, 3, 4, 5, 6, 7]                  # 7 = 7 and below
SHAPE = ("base", "chord", "rise")
WEIGHT = np.array([1., 1., 40.])               # rise is a fraction of length: 0.025 ~ 1 deg
STAY = np.array([.02, .005, .3])               # pull toward the leaf's own angle (deg), droop (deg), exponent


def stage_of(day: float) -> int:
    return 0 if day < 12 else 1 if day < 24 else 2


def estimate(plants: list[str], generated: list[Path], skeleton: Path = SKELETON) -> dict:
    """Per stage and rank: the photos' mean midrib shape (paired leaves the G55 refinement does NOT call broken: the
    breaks come from G63) minus the generator's own (its training plants grown from their first scans, G62 applied,
    shapes from their descriptors through the engine table, breaks left out)."""
    want = set(plants)
    photo = {(s, r): [] for s in range(3) for r in RANKS}
    for row in json.loads(skeleton.read_text()):
        if row["plant"] not in want:
            continue
        brk = ROOT / "data" / "g55_breaks" / f"{row['scan']}.json"
        broken = {x["leaf"] for x in json.loads(brk.read_text())["leaves"] if x["broken"]} if brk.exists() else set()
        for p in row["pairs"]:
            if p["leaf"] not in broken:
                photo[(stage_of(row["day"]), min(p["rank"], 7))].append([p["photo"][k] for k in SHAPE])
    gen = {(s, r): [] for s in range(3) for r in RANKS}
    for g in generated:
        for day_dir in sorted(g.glob("day_*"))[::2]:
            day = float(day_dir.name[4:])
            leaves = list(ET.parse(day_dir / "plant.xml").getroot().iter("leaf"))
            vis = [l for l in leaves if float(l.get("leafLength")) >= g24.VISIBLE]
            for j, l in enumerate(vis):
                gen[(stage_of(day), min(len(vis) - j, 7))].append(
                    shape_of(float(l.get("leafAngle")), -float(l.get("droopiness")), float(l.get("droopExponent"))))
    delta, n = np.zeros((3, len(RANKS), len(SHAPE))), np.zeros((3, len(RANKS), 2))
    for key in photo:
        s, r = key
        if len(photo[key]) >= 10 and len(gen[key]) >= 10:
            delta[s, r - 1] = np.mean(photo[key], 0) - np.mean(gen[key], 0)
        n[s, r - 1] = len(photo[key]), len(gen[key])
    return {"plants": sorted(plants), "delta": delta.tolist(), "n": n.tolist(), "shape": SHAPE, "ranks": RANKS,
            "stage_centres": STAGE_CENTRES, "photo_unbroken_only": True}


@lru_cache(maxsize=1)
def interpolator():
    from scipy.interpolate import RegularGridInterpolator
    T = json.loads(TABLE.read_text())
    X = np.array(T["rows"])
    A, D, E = (np.unique(X[:, i]) for i in range(3))
    grid = np.full((len(A), len(D), len(E), 3), np.nan)
    ia, id_, ie = (np.searchsorted(u, X[:, i]) for i, u in enumerate((A, D, E)))
    grid[ia, id_, ie] = X[:, 3:6]
    # fill holes (shapes the measure rejected) from the nearest droop
    for i in range(len(A)):
        for k in range(len(E)):
            for c in range(3):
                col = grid[i, :, k, c]
                ok = ~np.isnan(col)
                if ok.any() and not ok.all():
                    grid[i, ~ok, k, c] = np.interp(D[~ok], D[ok], col[ok])
    f = RegularGridInterpolator((A, D, E), grid, bounds_error=False, fill_value=None)
    return f, (A.min(), A.max()), (D.min(), D.max()), (E.min(), E.max())


def shape_of(angle: float, droop: float, exponent: float) -> np.ndarray:
    f, *_ = interpolator()
    return f([[angle, droop, exponent]])[0]


def solve(angle: float, droop: float, exponent: float, target: np.ndarray) -> tuple[float, float, float]:
    from scipy.optimize import minimize
    f, ab, db, eb = interpolator()
    x0 = np.array([np.clip(angle, *ab), np.clip(droop, *db), np.clip(exponent, *eb)])
    loss = lambda x: float(np.sum((WEIGHT * (f([x])[0] - target)) ** 2) + np.sum((STAY * (x - x0)) ** 2))
    r = minimize(loss, x0, method="L-BFGS-B", bounds=[ab, db, eb])
    return tuple(float(v) for v in r.x)


def delta_at(model: dict, day: float, rank: int) -> np.ndarray:
    D = np.asarray(model["delta"])                              # stage x rank x shape
    r = min(max(rank, 1), 7)
    by_stage = D[:, r - 1]
    return np.array([np.interp(day, model["stage_centres"], by_stage[:, k]) for k in range(len(SHAPE))])


def apply(written: list[Path], model: dict) -> None:
    for xml in written:
        day = float(xml.parent.name[4:])
        tree = ET.parse(xml)
        leaves = list(tree.getroot().iter("leaf"))
        vis = [i for i, l in enumerate(leaves) if float(l.get("leafLength")) >= g24.VISIBLE]
        rank = {i: len(vis) - j for j, i in enumerate(vis)}
        for i in vis:
            l = leaves[i]
            a, d, e = float(l.get("leafAngle")), -float(l.get("droopiness")), float(l.get("droopExponent"))
            target = shape_of(a, d, e) + delta_at(model, day, rank[i])
            a2, d2, e2 = solve(a, d, e, target)
            l.set("leafAngle", f"{a2:.6f}")
            l.set("droopiness", f"{-d2:.6f}")
            l.set("droopExponent", f"{e2:.6f}")
        tree.write(xml)


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, shape: dict, dev: dict | None = None,
             posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    apply(list(written), shape)
    info = g63.apply(list(written), breaks, genotype, seed, plant)
    g21.mesh_all(list(written), get_maize()(str(g59.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g64.json").write_text(json.dumps({"genotype": genotype, "shape_model": shape.get("plants")}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G64 photo shape model")
        ap.add_argument("estimate")
        ap.add_argument("--plants", nargs="+", required=True)
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--generated", nargs="+", type=Path, required=True)
        ap.add_argument("--skeleton", type=Path, default=SKELETON)
        a = ap.parse_args()
        m = estimate(a.plants, a.generated, a.skeleton)
        a.out.write_text(json.dumps(m, indent=1))
        D = np.asarray(m["delta"])
        for s in range(3):
            print(f"stage {s}: " + " | ".join(f"r{r} {D[s, r - 1, 0]:+.0f}/{D[s, r - 1, 1]:+.0f}" for r in RANKS) + "  (base/chord deg)")
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--breaks", type=Path, required=True)
    ap.add_argument("--spread", type=Path, required=True)
    ap.add_argument("--shape", type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), json.loads(a.breaks.read_text()), json.loads(a.spread.read_text()),
                    json.loads(a.shape.read_text()), dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
