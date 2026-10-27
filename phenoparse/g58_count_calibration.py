"""G58: G53 with each genotype's leaf emission calibrated so the delivered generator adds leaves like the real plants.

Why (2026-10-21, leave-one-out fold 1): generated plants fall behind in visible leaves as the season goes on
(-0.3 at day 12, -0.8 at day 30, -1.8 at day 36 on the fold's own training plants), missing from the lowest third
of the stem. The deficit is the same with G50, G52 and G53 (R227, Mo17, B73: -1.88 each), so it comes from the
growth fit: G48 scores its own L-system run (loss ~3-5), but the delivered hybrid generator, scored the same way,
is at 20-47; the fit believes it matches the count and the generator does not. Day by day (R227) the generated
plant runs AHEAD early (+2 leaves on days 2-15) and falls BEHIND late (-1 to -3 after day 24): real plants add
leaves slowly early and fast late, the fit's plastochron profile does the opposite (R227: lower scale 0.62, upper
2.3; the L-system's interval is emission_interval x a profile over phytomer position, lower at the first, 1 at
mid-plant, upper at the last). One rate multiplier cannot fix the shape (tried first: gains matched, ends did not).
G58 calibrates the delivered generator directly, per genotype, by fixed-point rounds on the training plants (as
G53 calibrates posture). Three targets, three parameters, one each: the mean visible count gained since the first
scan on days EARLY (``lower_plastochron_scale``: how fast the first leaves come), on days MID
(``emission_interval_days``: the rate through mid-plant) and from LATE_FROM on (``total_phytomers``: the fits cap
the plant below its real leaf number, Mo17 9.7 with 12 visible on the real plants, PH207 10.5 with 11, where a
maize inbred makes ~18-22). Scales move by the generated / real ratio (at most STEP a round), the total by the
real minus the generated count (at most MAX_STEP); all stay inside the fit's bounds; the upper plastochron scale
keeps the fit's value. Earlier mappings, run and dropped on fold 1: one rate multiplier (gains matched, ends did
not); upper scale on the late gain (with the total raised the late leaves sit mid-plant, where the profile is 1);
the interval on the late gain with the total on the season maximum (Mo17 made its leaves early, hit the cap and
stalled, which read as a slow rate). Everything else is G53's.

Seen as a scan would see it (``first_seen`` in the model; the harness's method g58o): the reconstruction first sees
a new leaf at a median 40 cm (fold 1's training plants: p10 23, p90 56 cm; 3% under 20 cm), since a young leaf
stands rolled in the whorl and the carved hull merges it with the stem. Counting every generated leaf of 20 cm or
more then counts 1-2 whorl leaves the real counts cannot have, and the calibration slows emission to match. With
``first_seen`` (the training plants' first-seen lengths of new leaves), a generated leaf counts with the probability
that a real leaf of its length has been seen (their empirical distribution), and the real counts are as read.
Fold 1 result (2026-10-21): G58 13/18 on the realism bar (G53 9/18), count passes at every stage; G58o 10/18:
it grows ~1 more leaf of 20 cm or more than the reconstructions show (the bar counts those), several genotypes hit
the lower scale's bound, and it weights the first scan's leaves by length although they were seen. Not adopted;
the detection gap is a stated limitation (the full run's synthetic scans, reconstructed, are the like-for-like check).

usage:
    python -m phenoparse.g58_count_calibration calibrate --model MODEL --work DIR --set G:TRAINING[+...]:FIT [...]
           [--n 2] [--rounds 3] [--variation F] [--posture F] [--development F]
    python -m phenoparse.g58_count_calibration PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           [--span D] [--variation F] [--posture F] [--development F]
MODEL is G53's model file with ``plastochron`` (genotype -> {lower scale, interval, total_phytomers}) added.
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
from phenoparse import g53_stage_posture as g53

EARLY, MID = (8., 15.), (18., 26.)
LATE_FROM = 26.
CAL_SEED = 5800
STEP = (.67, 1.5)                  # per-round bound on a scale's change
KEYS = ("lower_plastochron_scale", "emission_interval_days")     # set by the early and the mid gain
TOTAL = "total_phytomers"
MAX_STEP = 3.


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    scales = model.get("plastochron", {}).get(genotype, {})
    params2 = {**params, **{k: float(v) for k, v in scales.items()}}
    written = g53.generate(plant, genotype, params2, days, seed, out, variation, model, dev=dev, posture=posture)
    (out / "g58.json").write_text(json.dumps({"plastochron": {k: params2[k] for k in (*KEYS, TOTAL)}}, indent=1))
    return written


def visible(xml: Path) -> int:
    return sum(float(l.get("leafLength")) >= g24.VISIBLE for l in ET.parse(xml).getroot().iter("leaf"))


def first_seen(plants: list[str]) -> list[float]:
    """Length of each new leaf (not on the first scan) on the scan it is first seen, sorted."""
    from phenoparse import g27_evaluate as g27
    out = []
    for p in plants:
        seq = g27.sequence(g23.plant_scans(p))
        start, seen = {r["track"] for r in seq[0][1]}, set()
        for d, leaves in seq[1:]:
            for r in leaves:
                if r["track"] not in start and r["track"] not in seen:
                    seen.add(r["track"])
                    out.append(float(r["leafLength"]))
    return sorted(out)


def seen(xml: Path, lengths: list[float]) -> float:
    """Expected count of leaves a scan would show: each leaf counts with P(first-seen length <= its length)."""
    q = np.asarray(lengths)
    L = np.array([float(l.get("leafLength")) for l in ET.parse(xml).getroot().iter("leaf")])
    return float(np.searchsorted(q, L, side="right").sum() / len(q))


def gains(counts: list[tuple[float, int]]) -> tuple[float, float, float]:
    """Mean visible count minus the first scan's on days EARLY, on days MID and from LATE_FROM on (nan if none)."""
    def level(lo, hi):
        v = [c for d, c in counts if lo <= d < hi]
        return float(np.mean(v)) - counts[0][1] if v else float("nan")
    return level(*EARLY), level(*MID), level(LATE_FROM, 1e9)


def calibrate(model_path: Path, sets: list, work: Path, n: int = 2, rounds: int = 3, variation: Path = g31.VARIATION,
              posture: Path = g24.POSTURE, development: Path = g24.DEVELOPMENT) -> dict:
    var = json.loads(variation.read_text())
    dev = json.loads(development.read_text())
    model = json.loads(model_path.read_text())
    model.setdefault("plastochron", {})
    model.setdefault("plastochron_rounds", [])
    bounds = g23.bounds()
    model_path.write_text(json.dumps(model, indent=1))
    for rnd in range(len(model["plastochron_rounds"]), rounds):
        model = json.loads(model_path.read_text())
        log = {}
        for g, training, params in sets:
            fit = json.loads(Path(params).read_text())["parameters"]
            real, gen = [], []
            for p in training:
                scans = g23.plant_scans(p)
                days = [d for d, _ in scans]
                real.append(gains([(d, visible(f / "plant.xml")) for d, f in scans]))
                for j in range(n):
                    out = work / f"round{rnd}" / f"{p}_{j:02d}"
                    if not (out / "g58.json").exists():
                        generate(p, g, fit, days, CAL_SEED + j, out, var, model, dev=dev, posture=posture)
                    count = (lambda x: seen(x, model["first_seen"])) if model.get("first_seen") else visible
                    gen.append(gains([(d, count(out / f"day_{d:05.1f}" / "plant.xml")) for d in days]))
            r, q = np.nanmean(np.array(real), axis=0), np.nanmean(np.array(gen), axis=0)
            cur = {k: float(model["plastochron"].get(g, {}).get(k, fit[k])) for k in (*KEYS, TOTAL)}
            dt = float(np.clip(r[2] - q[2], -MAX_STEP, MAX_STEP)) if np.isfinite(r[2] - q[2]) else 0.
            new = {TOTAL: float(np.clip(cur[TOTAL] + dt, *bounds[TOTAL]))}
            for j, k in enumerate(KEYS):           # a longer interval where the generator gains too many leaves
                ok = r[j] > 0 and q[j] > 0 and np.isfinite(r[j]) and np.isfinite(q[j])
                new[k] = float(np.clip(cur[k] * (np.clip(q[j] / r[j], *STEP) if ok else 1.), *bounds[k]))
            log[g] = {"scales": cur, "real_gain": r.tolist(), "generated_gain": q.tolist(), "next": new}
            model["plastochron"][g] = new
            print(f"round {rnd} {g}: gain early real {r[0]:.2f} gen {q[0]:.2f}, mid real {r[1]:.2f} gen {q[1]:.2f}, "
                  f"late real {r[2]:.2f} gen {q[2]:.2f} | lower {cur[KEYS[0]]:.2f} -> {new[KEYS[0]]:.2f}, "
                  f"interval {cur[KEYS[1]]:.2f} -> {new[KEYS[1]]:.2f}, total {cur[TOTAL]:.1f} -> {new[TOTAL]:.1f}", flush=True)
        model["plastochron_rounds"].append({"round": rnd, "genotypes": log})
        model_path.write_text(json.dumps(model, indent=1))
    return model


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G58 calibration")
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
