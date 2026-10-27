"""G61: G59's leaf breaks with each genotype's own break rate.

Why (2026-10-21): the user, on the all-genotype GIFs (G60s + G59 at 2x): "the genotypes that dont break are breaking
and the ones that do, do not". G59's rates are by stage and rank only, pooled over genotypes, so every genotype
broke alike (fold 1: 3-7 breaks per plant for all). The real plants differ, consistently over reps (confirmed
breaks per plant, reps 1-3: CML247 9 9 10, R227 9 9 7, HP301 9 4 4; NC310 1 2 1, PH207 1 3 0, B65 2 4 1).

What G61 adds: per genotype, from its training plants only, a multiplier on G59's stage x rank share,
    factor = (O + PRIOR) / (E + PRIOR),
O the genotype's broken leaf-scans (confirmed, kept broken, as G59 counts them), E the leaf-scans G59's pooled
shares predict for those same leaves (stage, rank), PRIOR in leaf-scans (a confirmed break stays broken over several
scans, so PRIOR 30 is a few breaks' worth): a genotype with little data stays near the pooled rate. The share at a
leaf is then min(1, scale x factor x G59's share). Everything else is G59's: the same (b, k) pairs, draws, scale and
post-pass; the base generator is G60 (G60s with its shrunk model).

usage:
    python -m phenoparse.g61_genotype_breaks estimate --plants P [P ...] --out MODEL
    python -m phenoparse.g61_genotype_breaks PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           --breaks BREAK_MODEL [--scale S] [--span D] [--variation F] [--posture F] [--development F]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g59_leaf_breaks as g59

PRIOR = 30.


def counts(plants: list[str], share: np.ndarray) -> dict:
    """genotype -> [O broken leaf-scans, E predicted by ``share`` (stage x rank bin), leaf-scans, confirmed breaks]."""
    out = defaultdict(lambda: [0., 0., 0, 0])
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
        c[3] += len(onset)
        for day, leaves in seq:
            for t, x in leaves.items():
                c[0] += t in onset and day >= onset[t]
                c[1] += share[g59.stage_of(day), g59.rank_bin(x["rank"])]
                c[2] += 1
    return dict(out)


def estimate(plants: list[str]) -> dict:
    base = g59.estimate(plants)
    c = counts(plants, np.asarray(base["share"]))
    factor = {g: (o + PRIOR) / (e + PRIOR) for g, (o, e, _, _) in c.items()}
    return {**base, "genotype": factor, "genotype_counts": c, "prior": PRIOR}


def for_genotype(model: dict, genotype: str) -> dict:
    m = copy.deepcopy(model)
    f = model.get("genotype", {}).get(genotype, 1.)
    m["share"] = (np.asarray(model["share"]) * f).tolist()
    return m


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, scale: float = 1., dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    written = g59.generate(plant, genotype, params, days, seed, out, variation, model, for_genotype(breaks, genotype),
                           scale, dev=dev, posture=posture)
    (out / "g61.json").write_text(json.dumps({"genotype": genotype, "factor": breaks.get("genotype", {}).get(genotype, 1.),
                                              "scale": scale}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G61 break model")
        ap.add_argument("estimate")
        ap.add_argument("--plants", nargs="+", required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        m = estimate(a.plants)
        a.out.write_text(json.dumps(m, indent=1))
        print(f"{len(m['pairs'])} confirmed breaks on {len(a.plants)} plants; genotype factor (O, E leaf-scans, breaks):")
        for g, f in sorted(m["genotype"].items(), key=lambda x: -x[1]):
            o, e, _, n = m["genotype_counts"][g]
            print(f"  {g:7s} {f:4.2f}  ({o:.0f} / {e:.0f}, {n} breaks)")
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
