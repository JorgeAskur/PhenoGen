"""G63: leaf breaks that come gradually, on the genotypes that break, when they break.

The user (2026-10-21), on the G62 GIFs (G61 breaks): "make sure the breaking is gradual, and that it shows only on
plants that show breaking, when they normally show breaking, right now genotypes that dont break are breaking and
the ones that do, do not".

What was wrong with G59/G61:
- Scale. The 2x on the measured rate stood for the breaks the scans miss (short hanging ends), but every generated
  break draws its (b, k) from the DETECTED ones (hanging end ~18 cm, plainly visible), so 2x doubled the visible
  breaks on every genotype: a genotype breaking at half the pooled rate (B65, B104, NC310, PH207, DK8) came out
  at the pooled rate, which is what the user saw as breaking. G63 uses the measured rate (scale 1).
- Genotype and time. G61's one multiplier per genotype, shrunk hard (PRIOR 30), squeezed the real range: measured
  observed / expected broken leaf-scans run from 0 (T9, T146) and 0.3-0.5 (NC310, B65, DK8, PH207) to 1.6-3.0
  (HP301, CML247, R227, PHT73, EP1), and the high ones break from mid-season (first confirmed break ~day 10-15)
  while the low ones break late (day 17-30) if at all. G63 has a multiplier per genotype and stage
  (factor[g][s] = (O + PRIOR f_g) / (E + PRIOR), f_g = (O_g + PRIOR) / (E_g + PRIOR), PRIOR 5 leaf-scans), from
  the training plants' G55 readings as G59 counts them.
- Gradual. A break was drawn at its full angle on its first day. On the real scans the hang deepens: median k of
  the calls 30 deg 4-6 days before the confirmed onset, 60 at onset, 70 two to eight days after, 80-90 after 8-12
  days, while the hanging end stays ~18 cm (b fixed). G63: k(a) = K_FINAL x k_leaf x (1 - RAMP0 exp(-a / RAMP_DAYS)),
  a days since the generated onset; k_leaf from the leaf's (b, k) draw (k a median over its calls, ~70).
Everything else as G59 (draws per leaf track, onset when u < the running peak of the target share, stays broken).
The base: G60 (G60s's model) with G62's leaf spread, edge waves and stem.

usage:
    python -m phenoparse.g63_break_timing estimate --plants P [P ...] --out MODEL
    python -m phenoparse.g63_break_timing PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           --breaks G63_MODEL --spread G62_MODEL [--span D] [--variation F] [--posture F] [--development F]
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
from phenoparse import g59_leaf_breaks as g59
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62

PRIOR = 5.
SCALE = 1.
RAMP0, RAMP_DAYS, K_FINAL, K_MAX = .62, 6., 1.25, 92.
STREAM = 6301


def counts(plants: list[str], share: np.ndarray) -> dict:
    """genotype -> per stage [O broken leaf-scans, E predicted by the pooled share]."""
    out = defaultdict(lambda: np.zeros((len(g59.STAGES), 2)))
    for p, seq in g59.load(set(plants)).items():
        obs = defaultdict(list)
        for day, leaves in seq:
            for t, x in leaves.items():
                obs[t].append((day, x))
        onset = {}
        for t, o in obs.items():
            for (d0, a), (_, b) in zip(o, o[1:]):
                if a["broken"] and b["broken"]:
                    onset[t] = d0
                    break
        c = out[p.split("-")[2]]
        for day, leaves in seq:
            s = g59.stage_of(day)
            for t, x in leaves.items():
                c[s, 0] += t in onset and day >= onset[t]
                c[s, 1] += share[s, g59.rank_bin(x["rank"])]
    return out


def estimate(plants: list[str]) -> dict:
    base = g59.estimate(plants)
    c = counts(plants, np.asarray(base["share"]))
    factor, overall = {}, {}
    for g, v in c.items():
        f = (v[:, 0].sum() + PRIOR) / (v[:, 1].sum() + PRIOR)
        overall[g] = float(f)
        factor[g] = [float((o + PRIOR * f) / (e + PRIOR)) for o, e in v]
    return {**base, "scale": SCALE, "genotype_stage": factor, "genotype": overall,
            "counts": {g: v.tolist() for g, v in c.items()}, "prior": PRIOR,
            "ramp": {"ramp0": RAMP0, "days": RAMP_DAYS, "k_final": K_FINAL, "k_max": K_MAX}}


def target(model: dict, genotype: str, day: float, rank: int) -> float:
    s = np.asarray(model["share"])
    f = model.get("genotype_stage", {}).get(genotype, [1.] * len(g59.STAGES))
    by_stage = [float(np.interp(rank, g59.RANK_CENTRES, row)) * fs for row, fs in zip(s, f)]
    return min(1., model.get("scale", 1.) * float(np.interp(day, g59.STAGE_CENTRES, by_stage)))


def angle(model: dict, k_leaf: float, age: float) -> float:
    r = model["ramp"]
    return float(min(r["k_max"], r["k_final"] * k_leaf) * (1. - r["ramp0"] * np.exp(-age / r["days"])))


def apply(written: list[Path], model: dict, genotype: str, seed: int, plant: str) -> dict:
    rng = np.random.default_rng([seed, STREAM, zlib.crc32(plant.encode())])
    draws, peak, onset = {}, defaultdict(float), {}
    pairs = model["pairs"]
    for xml in sorted(written, key=lambda x: float(x.parent.name[4:])):
        day = float(xml.parent.name[4:])
        tracks = json.loads((xml.parent / "tracks.json").read_text())
        tree = ET.parse(xml)
        leaves = list(tree.getroot().iter("leaf"))
        vis = [i for i, l in enumerate(leaves) if float(l.get("leafLength")) >= g59.MIN_LEN]
        rank = {i: len(vis) - j for j, i in enumerate(vis)}
        for i, l in enumerate(leaves):
            t = tracks[i]
            if t not in draws:
                b, k = pairs[int(rng.integers(len(pairs)))] if pairs else (1., 0.)
                draws[t] = (float(rng.random()), b, k)
            u, b, k = draws[t]
            if i in rank:
                peak[t] = max(peak[t], target(model, genotype, day, rank[i]))
            if t not in onset and u < peak[t]:
                onset[t] = (day, b, k)
            if t in onset:
                d0, b0, k0 = onset[t]
                l.set("breakPos", f"{b0:.6f}")
                l.set("breakAngle", f"{angle(model, k0, day - d0):.6f}")
        tree.write(xml)
    return {str(t): v for t, v in onset.items()}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    info = apply(list(written), breaks, genotype, seed, plant)
    g21.mesh_all(list(written), get_maize()(str(g59.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g63.json").write_text(json.dumps({"genotype": genotype, "factor": breaks.get("genotype_stage", {}).get(genotype),
                                              "ramp": breaks["ramp"], "stem": spread["stem"]}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G63 break model")
        ap.add_argument("estimate")
        ap.add_argument("--plants", nargs="+", required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        m = estimate(a.plants)
        a.out.write_text(json.dumps(m, indent=1))
        print("genotype factor by stage (early, mid, late) | season:")
        for g, f in sorted(m["genotype_stage"].items(), key=lambda x: -m["genotype"][x[0]]):
            print(f"  {g:7s} " + " ".join(f"{x:4.2f}" for x in f) + f" | {m['genotype'][g]:4.2f}")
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
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), json.loads(a.breaks.read_text()), json.loads(a.spread.read_text()),
                    dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
