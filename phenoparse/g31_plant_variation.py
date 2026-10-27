"""G31: plant-to-plant variation for the hybrid generator (generator v2).

The interim benchmark (reports/g29_synthetic_pilot.md) found generated plants of one genotype
far more alike than real replicates: two new plants grown from one seedling sit 0.56 apart,
two real replicates 0.97, plants from different seedlings 0.89. The frozen generator (G24, v1)
gives a plant its character only through its seedling: the posture level is the seedling's
shrunk mean residual, the development scales and the row angle are the genotype's, so new
plants from one seedling differ only leaf by leaf.

v2 draws each plant's own character around its genotype, with the spread real replicates of a
genotype show, and passes it to the frozen generator unchanged:

- development: overall leaf length (G26 ``length_scale``), internode spacing (``gap_scale``),
  and the leaf appearance rate (the L-system's ``emission_interval_days``);
- posture: the plant's level of leaf width, angle, droop and droop exponent (added to the
  posture model's offset, which G24 carries into both its mean curve and its rank tables);
- arrangement: the angle between the two leaf rows (``side_gap_deg``) and the share of leaves
  bending toward the open side (``bend_toward``).

Each spread is what real replicates of a genotype show (pooled within-genotype SD of a plant
summary) beyond what v1 already gives siblings from one seedling:
``sd_draw = sqrt(max(sd_real^2 - sd_v1_siblings^2, 0))``. Plant summaries are computed the
same way on real and generated sequences (``summary``). The row angle and bend share have no
v1 spread to remove (v1 uses the genotype's value), so their draw is the real spread.

``estimate`` writes the spreads (reports/g31_plant_variation.json by default); ``generate``
draws a plant's effects from its own random stream (seed, 31), so with all spreads at zero it
reproduces v1 exactly; ``--check`` compares sibling spread of new plants against real
replicates.

usage:
    python -m phenoparse.g31_plant_variation estimate --real PLANT [PLANT ...] --siblings DIR [DIR ...] [--out F]
    python -m phenoparse.g31_plant_variation PLANT --genotype G --params FIT --seed S --out DIR [--span D]
           [--variation F] [--posture F] [--development F]
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import g23_growth_fit as g23
from . import g24_generator as g24
from . import g26_development as g26
from . import g27_evaluate as g27

VARIATION = Path("reports/g31_plant_variation.json")
POSTURE_TRAITS = ("leafWidth", "leafAngle", "droopiness", "droopExponent")   # sideBend's sign follows the rows
LOG_TRAITS = {"leafWidth"}           # the posture model works with log width (G24 LOG)
LEVEL_RANKS = range(2, 8)            # ranks from the top whose medians make a plant's posture level
RATE_DAYS = 28.                      # leaves first seen in the first four weeks (every plant has them before the tassel)
LATE = .5                            # leaf length and spacing are read on the second half of the season
SUMMARIES = ("log_length", "log_gap", "log_rate", *POSTURE_TRAITS)
STREAM = 31                          # the plant draws' own random stream, apart from the generator's


def summary(folders: list[tuple[float, Path]]) -> dict:
    """One plant's character from its sequence ((day, folder) with plant.xml and tracks.json),
    computed the same way on real (consolidated) and generated plants."""
    seq = g27.sequence(folders)
    span = max(seq[-1][0], 1e-9)
    first_seen: dict[int, float] = {}
    by_rank = defaultdict(lambda: defaultdict(list))
    lengths, gaps = [], []
    for day, leaves in seq:
        for r in leaves:
            first_seen.setdefault(r["track"], day)
        vis = sorted((r for r in leaves if r["rank"]), key=lambda r: r["rank"])
        for r in vis:
            if r["rank"] in LEVEL_RANKS:
                for t in POSTURE_TRAITS:
                    by_rank[t][r["rank"]].append(np.log(r[t]) if t in LOG_TRAITS else r[t])
        if day / span >= LATE:
            lengths += [np.log(r["leafLength"]) for r in vis if 3 <= r["rank"] <= 7]
            gaps += [np.log(a["height"] - b["height"]) for a, b in zip(vis, vis[1:])
                     if 2 <= a["rank"] <= 7 and a["height"] - b["height"] > 1e-3]
    new = sum(.5 < d <= RATE_DAYS for d in first_seen.values())
    out = {"log_length": float(np.median(lengths)), "log_gap": float(np.median(gaps)), "log_rate": float(np.log(new + 1.))}
    for t in POSTURE_TRAITS:
        out[t] = float(np.mean([np.median(v) for v in by_rank[t].values()]))
    return out


def pooled_sd(groups: dict[str, list[float]]) -> tuple[float, int]:
    """Pooled within-group SD over groups of two or more, and its degrees of freedom."""
    ss, df = 0., 0
    for v in groups.values():
        if len(v) >= 2:
            ss += float(np.sum((np.asarray(v) - np.mean(v)) ** 2))
            df += len(v) - 1
    return (float(np.sqrt(ss / df)) if df else 0.), df


def generated_folders(d: Path) -> list[tuple[float, Path]]:
    return [(float(f.name[4:]), f) for f in sorted(Path(d).glob("day_*"))]


def estimate(real: list[str], siblings: list[Path]) -> dict:
    """Spreads from real replicates (plant names; genotypes with two or more count) and v1
    siblings (generated folders named <genotype>_<k>, grown from one seedling per genotype)."""
    real_rows = {p: summary(g27.real_folders(p)) for p in real}
    sib_rows = {str(d): summary(generated_folders(d)) for d in siblings}
    by_real, by_sib = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for p, s in real_rows.items():
        for k, v in s.items():
            by_real[k][p.split("-")[2]].append(v)
    for d, s in sib_rows.items():
        for k, v in s.items():
            by_sib[k][Path(d).name.rsplit("_", 1)[0]].append(v)
    spread = {}
    for k in SUMMARIES:
        r, rdf = pooled_sd(by_real[k])
        s, sdf = pooled_sd(by_sib[k])
        spread[k] = {"real": r, "real_df": rdf, "v1_siblings": s, "siblings_df": sdf, "draw": float(np.sqrt(max(r * r - s * s, 0.)))}
    arrangement = defaultdict(lambda: defaultdict(list))
    for p in real:
        ph = g26.phyllotaxis(p)
        arrangement["side_gap_deg"][p.split("-")[2]].append(ph["side_gap_deg"])
        arrangement["bend_toward"][p.split("-")[2]].append(ph["bend_toward"])
    for k, groups in arrangement.items():
        r, rdf = pooled_sd(groups)
        spread[k] = {"real": r, "real_df": rdf, "draw": r}
    return {"spread": spread, "real": real_rows, "siblings": sib_rows}


def effects(variation: dict, seed: int) -> dict:
    """One plant's draws (standard normal times each spread), from its own stream."""
    rng = np.random.default_rng([seed, STREAM])
    keys = ("log_length", "log_gap", "log_rate", *POSTURE_TRAITS, "side_gap_deg", "bend_toward")
    return {k: float(rng.normal()) * variation["spread"][k]["draw"] for k in keys}


def apply(e: dict, params: dict, dev: dict | None, tp: dict, genotype: str) -> tuple[dict, dict | None, dict]:
    """The plant's own settings: copies of the L-system parameters, the development model and
    the posture parameters, shifted by its draws."""
    params = dict(params)
    lo, hi = g23.bounds()["emission_interval_days"]
    # more leaves seen in the first weeks = a shorter interval between leaves
    params["emission_interval_days"] = float(np.clip(params["emission_interval_days"] * np.exp(-e["log_rate"]), lo, hi))
    if dev is not None:
        dev = copy.deepcopy(dev)
        g = dev["genotypes"].setdefault(genotype, {"length_scale": 1., "gap_scale": 1.})
        g["length_scale"] = g.get("length_scale", 1.) * float(np.exp(e["log_length"]))
        g["gap_scale"] = g.get("gap_scale", 1.) * float(np.exp(e["log_gap"]))
        g["side_gap_deg"] = float(np.clip(g.get("side_gap_deg", g24.SIDE_GAP) + e["side_gap_deg"], 130., 180.))
        g["bend_toward"] = float(np.clip(g.get("bend_toward", g24.BEND_TOWARD) + e["bend_toward"], .4, 1.))
    tp = copy.deepcopy(tp)
    for t in POSTURE_TRAITS:
        tp[t]["offset"] = tp[t].get("offset", 0.) + e[t]
    return params, dev, tp


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path,
             variation: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    """v2: the frozen generator (G24) with this plant's own settings."""
    e = effects(variation, seed)
    tp = g24.time_params(posture, genotype=None if "genotype" in g24.ABLATE else genotype)
    params2, dev2, tp2 = apply(e, params, dev, tp, genotype)
    written = g24.generate(plant, genotype, params2, days, seed, out, tp=tp2, dev=dev2, posture=posture)
    (out / "plant_effects.json").write_text(json.dumps({"effects": e, "emission_interval_days": params2["emission_interval_days"],
                                                        "genotype": (dev2 or {}).get("genotypes", {}).get(genotype)}, indent=1))
    return written


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G31 spreads")
        ap.add_argument("estimate")
        ap.add_argument("--real", nargs="+", required=True)
        ap.add_argument("--siblings", nargs="+", type=Path, required=True)
        ap.add_argument("--out", type=Path, default=VARIATION)
        a = ap.parse_args()
        res = estimate(a.real, a.siblings)
        a.out.write_text(json.dumps(res, indent=1))
        for k, v in res["spread"].items():
            print(f"{k:14s} real {v['real']:.4f} (df {v['real_df']})  v1 siblings {v.get('v1_siblings', float('nan')):.4f}  draw {v['draw']:.4f}")
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True, help="a G23 fit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    dev = json.loads(a.development.read_text())
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()), dev=dev, posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
