"""G59: leaf breaks in the generator, learned from the G55 refinement of the real scans.

The user (2026-10-21): "make sure the leaves break like real maize does", as a native engine parameter learned by
the reconstruction and the generator. The engine build procmaize_break adds ``breakPos`` (b, the fraction along the
blade) and ``breakAngle`` (k, degrees below horizontal the blade end hangs past b); G55 measures them on every
pre-tassel scan of the reps 1-3 plants (v3: stem core, own-hull, 12 cm break radius, wide-arc veto; synthetic
calibration W 2, TAU 10: 4.7% false calls per leaf and scan, 47% of breaks found).

What G59 learns, from the training plants' scans only (data/g55_breaks):
- how often a leaf is broken, by day (stage) and rank from the top: a break is CONFIRMED when two consecutive scans
  of the leaf call it, and it stays broken from then on (as data/g55 statistics); per stage x rank-bin share of
  leaves broken, shrunk toward the stage's share (SHRINK readings), bilinear between bin centres;
- where and how far: (b, k) pairs of the confirmed breaks (median over each leaf's calls), drawn jointly.
The rates are as MEASURED: the scans miss most breaks whose hanging end is under 20 cm (per-scan detection ~20%
there, ~80% at 25-30 cm on the synthetic scans), so they are a lower bound; ``scale`` multiplies them.
Scale (2026-10-21): the user, on the 3-D view of fold 1: "breaks look good, but they should be more prominent", and
chose more broken leaves (over steeper ones). Weighting each confirmed break by 1 / P(confirmed) (two consecutive
calls, per-scan detection logistic in the hanging-end length fitted on the synthetic scans: 3% at 10 cm, 34% at
20 cm, 89% at 30 cm) gives 4.4x (median weight; mean 8.4), too uncertain to use as is (it rests on extrapolating
the detection of short ends from 49 synthetic breaks, and would put late low leaves over 100%). SCALE = 2, half
the median correction, is the model's default; the share is capped at 1.

In a generated plant each leaf (by its generated track) gets one uniform u and one (b, k) draw; it is broken from
the first day u < max over its days so far of the target share at its rank and day, and stays broken. Breaks are
written on the descriptor (native attributes) and meshed with procmaize_break (identical meshes without breaks).
Everything else is the base generator's: G60 (G58 with shrunk genotype-stage offsets when its model has them; with a
G58 model file it is G58 exactly).
Engine note: procmaize_break is built from the procmaize source, which carries the 2026-10-02 sideBend + leafTwist
fix (edges twisted about each section's own turned axis; procmaize/README.md). The frozen pipeline's DLL predates
it (the rebuilt one was never copied over), so G59 meshes differ from G58's even without breaks: blade edges only,
up to 1.6 mm (median 0.04 mm on a B73 day-0 plant); midribs, descriptors and every trait are unchanged.

usage:
    python -m phenoparse.g59_leaf_breaks estimate --plants P [P ...] --out MODEL
    python -m phenoparse.g59_leaf_breaks PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           --breaks BREAK_MODEL [--scale 1] [--span D] [--variation F] [--posture F] [--development F]
MODEL: the base generator's model file (G60s's model_g60s.json, or G58's).
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g60_genotype_stage as g60

ROOT = Path(__file__).resolve().parents[1]
BREAKS = ROOT / "data" / "g55_breaks"
DLL = ROOT / "procmaize_break" / "build" / "maize_c_api.dll"
STAGES = [(0., 12.), (12., 24.), (24., 99.)]
STAGE_CENTRES = [6., 18., 30.]
RANKS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 99)]
RANK_CENTRES = [1.5, 3.5, 5.5, 7.5, 10.]
SHRINK = 50.
SCALE = 2.
MIN_LEN = .2
BREAK_STREAM = 5901


def stage_of(day: float) -> int:
    return next(i for i, (lo, hi) in enumerate(STAGES) if lo <= day < hi)


def rank_bin(r: int) -> int:
    return next(i for i, (lo, hi) in enumerate(RANKS) if lo <= r <= hi)


def load(plants: set[str]) -> dict:
    """plant -> sorted [(day, {track: refine row with rank from the top})], visible leaves only."""
    by = defaultdict(list)
    for f in sorted(BREAKS.glob("*.json")):
        d = json.loads(f.read_text())
        if d["plant"] not in plants:
            continue
        rows = sorted((x for x in d["leaves"] if x["length"] >= MIN_LEN), key=lambda x: x["leaf"])
        leaves = {}
        for pos, x in enumerate(rows):
            t = d["tracks"][x["leaf"]]
            if t < 100000:                       # not a reading of a dropped track
                leaves[t] = {**x, "rank": len(rows) - pos}
        by[d["plant"]].append((d["day"], leaves))
    return {p: sorted(v, key=lambda r: r[0]) for p, v in by.items()}


def estimate(plants: list[str]) -> dict:
    seqs = load(set(plants))
    cells = defaultdict(lambda: [0, 0])
    pairs = []
    for p, seq in seqs.items():
        obs = defaultdict(list)
        for day, leaves in seq:
            for t, x in leaves.items():
                obs[t].append((day, x))
        onset = {}
        for t, o in obs.items():
            for (d0, a), (_, b) in zip(o, o[1:]):
                if a["broken"] and b["broken"]:
                    onset[t] = d0
                    hits = [x for _, x in o if x["broken"]]
                    pairs.append([float(np.median([x["b"] for x in hits])), float(np.median([x["k"] for x in hits]))])
                    break
        for day, leaves in seq:
            for t, x in leaves.items():
                c = cells[(stage_of(day), rank_bin(x["rank"]))]
                c[0] += t in onset and day >= onset[t]
                c[1] += 1
    share = np.zeros((len(STAGES), len(RANKS)))
    n = np.zeros_like(share)
    for s in range(len(STAGES)):
        k_s = sum(cells[(s, r)][0] for r in range(len(RANKS)))
        n_s = sum(cells[(s, r)][1] for r in range(len(RANKS)))
        prior = k_s / n_s if n_s else 0.
        for r in range(len(RANKS)):
            k, m = cells[(s, r)]
            share[s, r] = (k + SHRINK * prior) / (m + SHRINK)
            n[s, r] = m
    cal = json.loads((ROOT / "reports" / "g55_break_calibration.json").read_text())["chosen"]
    return {"plants": sorted(plants), "scale": SCALE, "share": share.tolist(), "readings": n.tolist(), "pairs": pairs,
            "stages": STAGES, "ranks": RANKS, "shrink": SHRINK, "calibration": cal}


def target(model: dict, day: float, rank: int, scale: float) -> float:
    s = np.asarray(model["share"])
    by_stage = [float(np.interp(rank, RANK_CENTRES, row)) for row in s]
    return min(1., scale * float(np.interp(day, STAGE_CENTRES, by_stage)))


def apply(written: list[Path], model: dict, seed: int, scale: float, plant: str = "") -> dict:
    """Mark broken leaves on every day's descriptor (in day order); returns {track: (onset day, b, k)}.
    The stream includes the plant: with the seed alone, every plant grown with seed s drew the same u for its
    n-th leaf, so a fold's 14 genotypes x 5 seeds had only 5 independent break patterns."""
    rng = np.random.default_rng([seed, BREAK_STREAM, zlib.crc32(plant.encode())])
    draws, peak, onset = {}, defaultdict(float), {}
    pairs = model["pairs"]
    for xml in sorted(written, key=lambda x: float(x.parent.name[4:])):
        day = float(xml.parent.name[4:])
        tracks = json.loads((xml.parent / "tracks.json").read_text())
        tree = ET.parse(xml)
        leaves = list(tree.getroot().iter("leaf"))
        vis = [i for i, l in enumerate(leaves) if float(l.get("leafLength")) >= MIN_LEN]
        rank = {i: len(vis) - j for j, i in enumerate(vis)}
        for i, l in enumerate(leaves):
            t = tracks[i]
            if t not in draws:
                b, k = pairs[int(rng.integers(len(pairs)))] if pairs else (1., 0.)
                draws[t] = (float(rng.random()), b, k)
            u, b, k = draws[t]
            if i in rank:
                peak[t] = max(peak[t], target(model, day, rank[i], scale))
            if t not in onset and u < peak[t]:
                onset[t] = (day, b, k)
            if t in onset:
                l.set("breakPos", f"{onset[t][1]:.6f}")
                l.set("breakAngle", f"{onset[t][2]:.6f}")
        tree.write(xml)
    return {str(t): v for t, v in onset.items()}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, scale: float = 1., dev: dict | None = None, posture: Path = g24.POSTURE,
             base=g60.generate) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = base(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    # a post-pass on the finished descriptors (applied inside G50's arrange hook, before G53's lengths and G24's
    # later per-day steps, the ranks were not the final plant's: fold 1 reached 14% of a 25% target at rank 9+)
    info = apply(list(written), breaks, seed, scale, plant)
    g21.mesh_all(list(written), get_maize()(str(DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": scale, "breaks": info, "n_broken": len(info)}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G59 break model")
        ap.add_argument("estimate")
        ap.add_argument("--plants", nargs="+", required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        m = estimate(a.plants)
        a.out.write_text(json.dumps(m, indent=1))
        print(f"{len(m['pairs'])} confirmed breaks on {len(a.plants)} plants; share by stage x rank:")
        for row in m["share"]:
            print("  " + " ".join(f"{x:.3f}" for x in row))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--breaks", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=None, help="default: the break model's scale (1 if none)")
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    brk = json.loads(a.breaks.read_text())
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), brk, a.scale if a.scale is not None else brk.get("scale", 1.),
                    dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
