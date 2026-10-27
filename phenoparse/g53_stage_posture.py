"""G53: leaf posture by rank AND stage, and leaf length by stage, on top of G52.

Why (2026-10-21, after G52): against the test plants, G52's leaves still drooped too little, more so as the
season went on (-4, -9, -10 deg early / mid / late), their angle bias changed sign (-4.4, -1.7, +3.2 deg), and
leaves were 1.7-3.3 cm too long with one leaf too many visible (a leaf over the 20 cm line). G52 calibrated its
posture by rank over the whole season, which early days dominate. G53 replaces that with offsets by rank from
the top AND by day (bilinear between rank-bin centres and stage centres, so a leaf's shape changes smoothly as it
ages and as the season goes on), and adds a leaf-length factor by stage. One set for all genotypes, calibrated on
the training plants pooled (fixed-point rounds). Lengths change only the leaf meshes: attachment heights, the
height curve and everything else are G52's.

usage:
    python -m phenoparse.g53_stage_posture calibrate --model MODEL --work DIR --set G:TRAINING[+...]:FIT [...]
           [--n 4] [--rounds 3] [--variation F]
    python -m phenoparse.g53_stage_posture PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           [--span D] [--variation F] [--posture F] [--development F]
The model is G52's (height spread, growth curves) with ``stage`` holding G53's offsets; G52's own rank offsets are
not applied.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g50_distichous as g50
from phenoparse import g52_growth_curve as g52

STAGES = [(0., 12.), (12., 24.), (24., 99.)]
STAGE_CENTRES = np.array([6., 18., 30.])
RANK_BINS, RANK_CENTRES = g52.RANK_BINS, g52.RANK_CENTRES
KEYS = ("angle", "droop", "exponent")
CAL_SEED = 7300
MIN_LEAF_DAYS = 20


def zero() -> dict:
    return {**{k: [[0.] * len(RANK_CENTRES) for _ in STAGE_CENTRES] for k in KEYS}, "log_length": [0.] * len(STAGE_CENTRES)}


def bilinear(table, day: float, rank: float) -> float:
    by_stage = [float(np.interp(rank, RANK_CENTRES, row)) for row in table]
    return float(np.interp(day, STAGE_CENTRES, by_stage))


def day_of(xml: Path) -> float:
    return float(xml.parent.name[4:])


def apply(xml: Path, stage: dict) -> None:
    tree = ET.parse(xml)
    d = day_of(xml)
    length = float(np.exp(np.interp(d, STAGE_CENTRES, stage["log_length"])))
    leaves = list(tree.getroot().iter("leaf"))
    for l in leaves:
        l.set("leafLength", f"{float(l.get('leafLength')) * length:.8f}")
    vis = [l for l in leaves if float(l.get("leafLength")) >= g24.VISIBLE]
    for i, l in enumerate(vis):
        r = len(vis) - i
        l.set("leafAngle", f"{float(l.get('leafAngle')) + bilinear(stage['angle'], d, r):.8f}")
        l.set("droopiness", f"{float(l.get('droopiness')) - bilinear(stage['droop'], d, r):.8f}")
        l.set("droopExponent", f"{max(float(l.get('droopExponent')) + bilinear(stage['exponent'], d, r), g52.MIN_EXPONENT):.8f}")
    tree.write(xml)


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    stage = model.get("stage", zero())
    original = g50.arrange

    def arrange(written, *args, **kwargs):
        info = original(written, *args, **kwargs)
        for xml in written:
            apply(xml, stage)
        return info

    g52_model = {**model, "rank": {k: [0.] * len(RANK_CENTRES) for k in g52.POSE_KEYS}}
    g50.arrange = arrange
    try:
        written = g52.generate(plant, genotype, params, days, seed, out, variation, g52_model, dev=dev, posture=posture)
    finally:
        g50.arrange = original
    (out / "g53.json").write_text(json.dumps({"stage": stage}, indent=1))
    return written


# ---------------------------------------------------------------- calibration

def stage_of(day: float) -> int:
    return next(i for i, (lo, hi) in enumerate(STAGES) if lo <= day < hi)


def collect(folders: list[tuple[float, Path]]) -> dict:
    """Per stage: posture per rank bin, and every visible leaf's length."""
    out = {"pose": defaultdict(list), "length": defaultdict(list)}
    for d, f in folders:
        s = stage_of(d)
        leaves = list(ET.parse(f / "plant.xml").getroot().iter("leaf"))
        vis = [l for l in leaves if float(l.get("leafLength")) >= g24.VISIBLE]
        for i, l in enumerate(vis):
            b = next(k for k, (lo, hi) in enumerate(RANK_BINS) if lo <= len(vis) - i <= hi)
            out["pose"][(s, b)].append((float(l.get("leafAngle")), -float(l.get("droopiness")), float(l.get("droopExponent"))))
            out["length"][s].append(float(l.get("leafLength")))
    return out


def merge(rows: list[dict]) -> dict:
    out = {"pose": defaultdict(list), "length": defaultdict(list)}
    for r in rows:
        for part in out:
            for k, v in r[part].items():
                out[part][k] += v
    return out


def gaps(real: dict, gen: dict) -> dict:
    g = zero()
    for s in range(len(STAGES)):
        for b in range(len(RANK_BINS)):
            rv, gv = real["pose"].get((s, b), []), gen["pose"].get((s, b), [])
            if len(rv) >= MIN_LEAF_DAYS and len(gv) >= MIN_LEAF_DAYS:
                rm, gm = np.median(np.array(rv), axis=0), np.median(np.array(gv), axis=0)
                for j, k in enumerate(KEYS):
                    g[k][s][b] = float(rm[j] - gm[j])
        rl, gl = real["length"].get(s, []), gen["length"].get(s, [])
        if len(rl) >= MIN_LEAF_DAYS and len(gl) >= MIN_LEAF_DAYS:
            g["log_length"][s] = float(np.log(np.mean(rl) / np.mean(gl)))
    return g


def calibrate(model_path: Path, sets: list, work: Path, n: int = 4, rounds: int = 3, variation: Path = g31.VARIATION,
              posture: Path = g24.POSTURE, development: Path = g24.DEVELOPMENT) -> dict:
    var = json.loads(variation.read_text())
    dev = json.loads(development.read_text())
    real = merge([collect(g23.plant_scans(p)) for _, training, _ in sets for p in training])
    model = json.loads(model_path.read_text())
    model.setdefault("stage", zero())
    model.setdefault("stage_rounds", [])
    model_path.write_text(json.dumps(model, indent=1))
    for rnd in range(len(model["stage_rounds"]), rounds):
        model = json.loads(model_path.read_text())
        rows = []
        for g, training, params in sets:
            fit = json.loads(Path(params).read_text())["parameters"]
            for p in training:
                days = [d for d, _ in g23.plant_scans(p)]
                for j in range(n):
                    out = work / f"round{rnd}" / f"{p}_{j:02d}"
                    if not (out / "g53.json").exists():
                        generate(p, g, fit, days, CAL_SEED + j, out, var, model, dev=dev, posture=posture)
                    rows.append(collect([(float(x.name[4:]), x) for x in sorted(out.glob("day_*"))]))
        gap = gaps(real, merge(rows))
        model["stage_rounds"].append({"round": rnd, "stage": model["stage"], "gap": gap})
        st = model["stage"]
        model["stage"] = {**{k: [[a + b for a, b in zip(st[k][s], gap[k][s])] for s in range(len(STAGES))] for k in KEYS},
                          "log_length": [a + b for a, b in zip(st["log_length"], gap["log_length"])]}
        model_path.write_text(json.dumps(model, indent=1))
        print(f"round {rnd}: length " + " ".join(f"{x:+.3f}" for x in gap["log_length"]) + " | "
              + " | ".join(f"{k} " + " / ".join(" ".join(f"{x:+.1f}" for x in row) for row in gap[k]) for k in KEYS), flush=True)
    return model


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G53 calibration")
        ap.add_argument("calibrate")
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--work", type=Path, required=True)
        ap.add_argument("--set", nargs="+", required=True, help="GENOTYPE:TRAINING[+TRAINING...]:FIT")
        ap.add_argument("--n", type=int, default=4)
        ap.add_argument("--rounds", type=int, default=3)
        ap.add_argument("--variation", type=Path, default=g31.VARIATION)
        ap.add_argument("--posture", type=Path, default=g24.POSTURE)
        ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
        a = ap.parse_args()
        sets = [(x.split(":")[0], x.split(":")[1].split("+"), Path(x.split(":", 2)[2])) for x in a.set]
        calibrate(a.model, sets, a.work, a.n, a.rounds, a.variation, a.posture, a.development)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
