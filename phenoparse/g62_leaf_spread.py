"""G62: generated plants that look like the real ones in the GIFs: leaf-to-leaf droop spread, and stem thickness.

The user (2026-10-21), on the all-genotype real-vs-generated GIFs: "make sure the gifs look as similar as possible".
Rendered beside the facility photo and the plant's own reconstruction, the generated plant was stiff: its leaves
all arched the same way while the real plant's ranged from near-flat to hanging straight down, and its stem was
far thicker. Measured on the dev folds' held-out plants (scripts/g62_param_bias.py, g62_hang.py, g62_joint.py):

- Droop and droop exponent match the real plants on average (by stage, rank and genotype) but not their spread:
  leaf droop sd 28 deg against 47 (real 5-95%: 40-197 deg; generated 65-154), exponent sd 0.30 against 0.46 (real
  5%: 0.69; generated 1.00). Leaves hanging more than half their length below their attachment: 9.5% real, 3.9%
  generated; real ones have droop 135 deg and exponent 0.74 (the bend near the base: the leaf arches, then hangs).
- The stem: G24 grows the radius 1.0 -> 1.9 cm with the plant's height, from the carved hull (fat by construction).
  The facility photos (pot rim 21 cm across, the render's pot) show 1.8-2.8 cm across at the base of grown plants
  (B73, HP301, CML247, NC310, Mo17): radius 0.9-1.4 cm.

- How a leaf's traits go together: real leaves that leave the stem flatter also bend nearer the base (within a
  plant-day, corr(leafAngle, droopExponent) +0.29 over all leaves; generated -0.04), the "curtain" leaves.

What G62 does, after the base generator (G60) and before the breaks (G61):
1. Spread. Per stage, the leaf's deviation from its plant-day mean (visible leaves) is mapped quantile to quantile
   from the generated training plants' deviations to the real training plants' (their reconstructions), then
   re-centred so the plant-day mean is unchanged: the calibrated means (and the realism bar's plant-level traits)
   stay; only the leaf-to-leaf spread changes. Droop and exponent each; maps interpolated between stage centres
   by day, so a leaf's series stays smooth.
   Before the exponent's map, its deviation gets slope x (the leaf's angle deviation): the real within-plant
   regression slope of exponent on angle minus the generated one (training plants, per stage), so the curtain
   leaves come back; the map then restores the exponent's real spread.
2. Edge waves: the generated blades' edge-wave amplitude ran at 0.35x (early) to 0.8x (late) the reconstructions'
   (G24 scales it by width and flattens the top three leaves, set by eye); G62 scales each leaf's waveLAmp and
   waveRAmp by the real / generated ratio of the stage means (training plants), interpolated by day.
3. Stem radius = min(STEM_MAX_R, STEM_BASE_R + STEM_PER_M x top attachment height), from the photos.

usage:
    python -m phenoparse.g62_leaf_spread calibrate --out MODEL --real P [P ...] --generated DIR [DIR ...]
    python -m phenoparse.g62_leaf_spread PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           --breaks BREAK_MODEL (G61's) --spread SPREAD_MODEL [--scale S] [--span D] [--variation F] [--posture F]
           [--development F]
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g59_leaf_breaks as g59
from phenoparse import g60_genotype_stage as g60
from phenoparse import g61_genotype_breaks as g61

TRAITS = {"droopiness": (-300., 30.), "droopExponent": (.3, 4.)}
STAGE_CENTRES = [6., 18., 30.]
STAGES = [(0., 12.), (12., 24.), (24., 99.)]
Q = np.linspace(0., 1., 41)
STEM_BASE_R, STEM_PER_M, STEM_MAX_R = .006, .0045, .013
STEM_TAPER = g24.STEM_TAPER


def deviations(xml: Path) -> dict:
    ls = [l for l in ET.parse(xml).getroot().iter("leaf") if float(l.get("leafLength")) >= g24.VISIBLE]
    out = {}
    for k in (*TRAITS, "leafAngle"):
        v = np.array([float(l.get(k)) for l in ls])
        out[k] = list(v - v.mean()) if len(v) >= 2 else []
    return out


def stage_of(day: float) -> int:
    return next(i for i, (lo, hi) in enumerate(STAGES) if lo <= day < hi)


def calibrate(real: list[str], generated: list[Path]) -> dict:
    pools = {src: {k: [[] for _ in STAGES] for k in (*TRAITS, "leafAngle")} for src in ("real", "gen")}
    for p in real:
        for d, f in g23.plant_scans(p):
            for k, v in deviations(f / "plant.xml").items():
                pools["real"][k][stage_of(d)] += v
    for g in generated:
        for f in g.glob("day_*"):
            for k, v in deviations(f / "plant.xml").items():
                pools["gen"][k][stage_of(float(f.name[4:]))] += v
    slope = lambda src, s: float(np.polyfit(pools[src]["leafAngle"][s], pools[src]["droopExponent"][s], 1)[0])
    model = {"q": Q.tolist(), "maps": {}, "sd": {},
             "exp_angle_slope": [{"real": slope("real", s), "gen": slope("gen", s)} for s in range(len(STAGES))]}
    # the exponent's map is fitted on the generated deviations after the added slope, so it lands on the real spread
    k = "droopExponent"
    for s in range(len(STAGES)):
        b = model["exp_angle_slope"][s]
        pools["gen"][k][s] = list(np.asarray(pools["gen"][k][s]) + (b["real"] - b["gen"]) * np.asarray(pools["gen"]["leafAngle"][s]))
    for k in TRAITS:
        model["maps"][k] = [{"gen": np.quantile(pools["gen"][k][s], Q).tolist(),
                             "real": np.quantile(pools["real"][k][s], Q).tolist()} for s in range(len(STAGES))]
        model["sd"][k] = [{"gen": float(np.std(pools["gen"][k][s])), "real": float(np.std(pools["real"][k][s])),
                           "n_gen": len(pools["gen"][k][s]), "n_real": len(pools["real"][k][s])} for s in range(len(STAGES))]
    def wave(src_files):
        out = [[] for _ in STAGES]
        for d, f in src_files:
            out[stage_of(d)] += [float(l.get("waveLAmp")) for l in ET.parse(f / "plant.xml").getroot().iter("leaf")
                                 if float(l.get("leafLength")) >= g24.VISIBLE]
        return [float(np.mean(x)) if x else np.nan for x in out]
    wr = wave([(d, f) for p in real for d, f in g23.plant_scans(p)])
    wg = wave([(float(f.name[4:]), f) for g in generated for f in g.glob("day_*")])
    model["wave_scale"] = [r / g if g > 0 else 1. for r, g in zip(wr, wg)]
    model["stem"] = {"base_r": STEM_BASE_R, "per_m": STEM_PER_M, "max_r": STEM_MAX_R}
    return model


def mapped(model: dict, k: str, day: float, dev: np.ndarray) -> np.ndarray:
    per_stage = [np.interp(dev, m["gen"], m["real"]) for m in model["maps"][k]]
    # beyond the generated range, keep the distance from the end of the map
    for s, m in enumerate(model["maps"][k]):
        lo, hi = dev < m["gen"][0], dev > m["gen"][-1]
        per_stage[s][lo] = m["real"][0] + (dev[lo] - m["gen"][0])
        per_stage[s][hi] = m["real"][-1] + (dev[hi] - m["gen"][-1])
    stacked = np.stack(per_stage)                                   # stage x leaf
    return np.array([np.interp(day, STAGE_CENTRES, stacked[:, i]) for i in range(stacked.shape[1])])


def apply(written: list[Path], model: dict) -> None:
    for xml in written:
        day = float(xml.parent.name[4:])
        tree = ET.parse(xml)
        root = tree.getroot()
        ls = [l for l in root.iter("leaf") if float(l.get("leafLength")) >= g24.VISIBLE]
        if len(ls) >= 2:
            ang = np.array([float(l.get("leafAngle")) for l in ls])
            b = np.interp(day, STAGE_CENTRES, [x["real"] - x["gen"] for x in model.get("exp_angle_slope", [])])                 if "exp_angle_slope" in model else 0.
            for k, (lo, hi) in TRAITS.items():
                v = np.array([float(l.get(k)) for l in ls])
                d0 = v - v.mean() + (b * (ang - ang.mean()) if k == "droopExponent" else 0.)
                dev = mapped(model, k, day, d0)
                new = np.clip(v.mean() + dev - dev.mean(), lo, hi)
                for l, x in zip(ls, new):
                    l.set(k, f"{x:.8f}")
        if "wave_scale" in model:
            w = float(np.interp(day, STAGE_CENTRES, model["wave_scale"]))
            for l in root.iter("leaf"):
                for k in ("waveLAmp", "waveRAmp"):
                    l.set(k, f"{float(l.get(k)) * w:.8f}")
        h = np.cumsum([float(l.get("distance")) for l in root.iter("leaf")])
        st = model["stem"]
        radius = min(st["max_r"], st["base_r"] + st["per_m"] * (float(h.max()) if len(h) else 0.))
        tiller = root.find("Tiller")
        tiller.set("radius", f"{radius:.8f}")
        tiller.set("stemShrink", f"{STEM_TAPER * radius:.8f}")
        tree.write(xml)


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, scale: float = 1., dev: dict | None = None,
             posture: Path = g24.POSTURE) -> list[Path]:
    def base(*args, **kwargs):
        written = g60.generate(*args, **kwargs)
        apply(list(written), spread)
        return written
    written = g59.generate(plant, genotype, params, days, seed, out, variation, model, g61.for_genotype(breaks, genotype),
                           scale, dev=dev, posture=posture, base=base)
    (out / "g62.json").write_text(json.dumps({"genotype": genotype, "break_factor": breaks.get("genotype", {}).get(genotype, 1.),
                                              "scale": scale, "stem": spread["stem"]}, indent=1))
    return written


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G62 spread maps")
        ap.add_argument("calibrate")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--real", nargs="+", required=True)
        ap.add_argument("--generated", nargs="+", type=Path, required=True)
        a = ap.parse_args()
        m = calibrate(a.real, a.generated)
        a.out.write_text(json.dumps(m, indent=1))
        print("edge-wave scale by stage:", [round(x, 2) for x in m["wave_scale"]])
        print("exponent on angle slope (real, gen) by stage:", [(round(x["real"], 4), round(x["gen"], 4)) for x in m["exp_angle_slope"]])
        for k in TRAITS:
            print(k, " ".join(f"{s['gen']:.2f}->{s['real']:.2f}" for s in m["sd"][k]), "(within-plant sd by stage)")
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
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    brk = json.loads(a.breaks.read_text())
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), brk, json.loads(a.spread.read_text()),
                    a.scale if a.scale is not None else brk.get("scale", 1.), dev=json.loads(a.development.read_text()),
                    posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
