"""G60: G58 with each genotype's leaf length, droop and angle calibrated by stage on its own training plants.

Why (2026-10-21, leave-one-out fold 2): G58 scored 6/18 on fold 2 (a real training sibling in place of the generated
plant scores 9/18; fold 1: G58 13, sibling 10). Its largest miss, mid-season leaf length (5.4 cm against a sibling's
3.0), is a genotype misfit on the training plants themselves (generated minus real, days 12-24: B73 -5.4 cm,
CML247 +6.5, HP301 +7.9), not an odd held-out plant. G53 calibrates length, droop and angle pooled over genotypes
(by stage, and by rank for posture), and the genotype's own level comes from G26 (lengths) and G25 (posture, shrunk
toward the population), which miss by that much for some genotypes. G60 adds, per genotype and stage, an offset to
G53's tables (log length; droop and angle at every rank), set by fixed-point rounds so the generated training
plants' mean visible-leaf length, droop and angle by stage equal the real training plants'. Its target is the
training plants' mean, the best estimate two plants give.

Shrunk (``keep`` in the model; the harness's method g60s): with the full offsets fold 1 fell from 13/18 to 10/18
while fold 2 rose from 6 to 8, since the target is a two-plant mean and part of each offset is that mean's noise.
Per trait and stage the offsets are multiplied by keep = max(0, (V - N) / V), V the offsets' variance over
genotypes, N the noise of a two-plant mean (half the pooled within-genotype variance of a plant's level, from the
training plants), as G46 shrinks a genotype's posture. Fold 1: length 0.90/0.43/0.83, droop 0.63/0.22/0.23, angle
0.89/0.38/0.50 by stage; fold 2: 0.85/0.87/0.58, 0.77/0.75/0.00, 0.77/0.58/0.07.

usage:
    python -m phenoparse.g60_genotype_stage calibrate --model MODEL --work DIR --set G:TRAINING[+...]:FIT [...]
           [--n 2] [--rounds 3] [--variation F] [--posture F] [--development F]
    python -m phenoparse.g60_genotype_stage PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           [--span D] [--variation F] [--posture F] [--development F]
MODEL is G58's model file with ``genotype_stage`` (genotype -> {log_length, droop, angle}: one value per stage).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g53_stage_posture as g53
from phenoparse import g58_count_calibration as g58

TRAITS = ("log_length", "droop", "angle")
CAL_SEED = 6000


def zero() -> dict:
    return {k: [0.] * len(g53.STAGES) for k in TRAITS}


def shifted(model: dict, genotype: str) -> dict:
    """G58's model with the genotype's stage offsets added into G53's tables."""
    off = model.get("genotype_stage", {}).get(genotype)
    if not off:
        return model
    keep = model.get("genotype_stage_keep")
    if keep:
        off = {k: [x * w for x, w in zip(off[k], keep[k])] for k in TRAITS}
    m = copy.deepcopy(model)
    st = m.setdefault("stage", g53.zero())
    for s in range(len(g53.STAGES)):
        st["log_length"][s] += off["log_length"][s]
        for k in ("droop", "angle"):
            st[k][s] = [x + off[k][s] for x in st[k][s]]
    return m


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    written = g58.generate(plant, genotype, params, days, seed, out, variation, shifted(model, genotype), dev=dev,
                           posture=posture)
    (out / "g60.json").write_text(json.dumps({"genotype_stage": model.get("genotype_stage", {}).get(genotype)}, indent=1))
    return written


def levels(folders: list[tuple[float, Path]]) -> dict:
    """Per stage: every visible leaf's log length, droop and angle."""
    import xml.etree.ElementTree as ET
    out = {k: [[] for _ in g53.STAGES] for k in TRAITS}
    for d, f in folders:
        s = g53.stage_of(d)
        for l in ET.parse(f / "plant.xml").getroot().iter("leaf"):
            L = float(l.get("leafLength"))
            if L >= g24.VISIBLE:
                out["log_length"][s].append(np.log(L))
                out["droop"][s].append(-float(l.get("droopiness")))
                out["angle"][s].append(float(l.get("leafAngle")))
    return out


def merge(rows: list[dict]) -> dict:
    return {k: [sum((r[k][s] for r in rows), []) for s in range(len(g53.STAGES))] for k in TRAITS}


def calibrate(model_path: Path, sets: list, work: Path, n: int = 2, rounds: int = 3, variation: Path = g31.VARIATION,
              posture: Path = g24.POSTURE, development: Path = g24.DEVELOPMENT) -> dict:
    var = json.loads(variation.read_text())
    dev = json.loads(development.read_text())
    model = json.loads(model_path.read_text())
    model.setdefault("genotype_stage", {})
    model.setdefault("genotype_stage_rounds", [])
    model_path.write_text(json.dumps(model, indent=1))
    for rnd in range(len(model["genotype_stage_rounds"]), rounds):
        model = json.loads(model_path.read_text())
        log = {}
        for g, training, params in sets:
            fit = json.loads(Path(params).read_text())["parameters"]
            real = merge([levels(g23.plant_scans(p)) for p in training])
            rows = []
            for p in training:
                days = [d for d, _ in g23.plant_scans(p)]
                for j in range(n):
                    out = work / f"round{rnd}" / f"{p}_{j:02d}"
                    if not (out / "g60.json").exists():
                        generate(p, g, fit, days, CAL_SEED + j, out, var, model, dev=dev, posture=posture)
                    rows.append(levels([(float(x.name[4:]), x) for x in sorted(out.glob("day_*"))]))
            gen = merge(rows)
            cur = model["genotype_stage"].get(g, zero())
            gap = {k: [float(np.mean(real[k][s]) - np.mean(gen[k][s])) if len(real[k][s]) >= 20 and len(gen[k][s]) >= 20
                       else 0. for s in range(len(g53.STAGES))] for k in TRAITS}
            model["genotype_stage"][g] = {k: [a + b for a, b in zip(cur[k], gap[k])] for k in TRAITS}
            log[g] = {"offset": cur, "gap": gap}
            print(f"round {rnd} {g}: gap length " + " ".join(f"{x:+.3f}" for x in gap["log_length"]) + " | droop "
                  + " ".join(f"{x:+.1f}" for x in gap["droop"]) + " | angle " + " ".join(f"{x:+.1f}" for x in gap["angle"]),
                  flush=True)
        model["genotype_stage_rounds"].append({"round": rnd, "genotypes": log})
        model_path.write_text(json.dumps(model, indent=1))
    return model


def keep_shares(model: dict, training: dict) -> dict:
    """Per trait and stage, the share of the offsets' spread over genotypes that is not a two-plant mean's noise."""
    off = model["genotype_stage"]
    lv = {g: [levels(g23.plant_scans(p)) for p in ps] for g, ps in training.items() if g in off}
    out = {}
    for k in TRAITS:
        out[k] = []
        for s in range(len(g53.STAGES)):
            w = []
            for g, x in lv.items():
                vals = [np.mean(v[k][s]) for v in x if len(v[k][s]) >= 10]
                if len(vals) >= 2:
                    w.append(float(np.var(vals, ddof=1)))
            v = float(np.var([off[g][k][s] for g in lv], ddof=1))
            noise = float(np.mean(w)) / 2 if w else 0.
            out[k].append(max(0., (v - noise) / v) if v > 0 else 0.)
    return out


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "keep":
        ap = argparse.ArgumentParser(description="G60 shrink shares")
        ap.add_argument("keep")
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--set", nargs="+", required=True, help="GENOTYPE:TRAINING[+TRAINING...]:FIT")
        a = ap.parse_args()
        m = json.loads(a.model.read_text())
        m["genotype_stage_keep"] = keep_shares(m, {x.split(":")[0]: x.split(":")[1].split("+") for x in a.set})
        a.out.write_text(json.dumps(m, indent=1))
        print({k: [round(x, 2) for x in v] for k, v in m["genotype_stage_keep"].items()})
        return
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G60 calibration")
        ap.add_argument("calibrate")
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--work", type=Path, required=True)
        ap.add_argument("--set", nargs="+", required=True, help="GENOTYPE:TRAINING[+TRAINING...]:FIT")
        ap.add_argument("--n", type=int, default=2)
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
