"""G52: height from the genotype's real growth curve, and leaf angle by leaf length, on top of G51.

Why (reports/growth_realism.md, 2026-10-21; the bar: a generated plant differs from the real plant no more than
two real plants of one genotype do):
- Height. G51's generated plants missed the test plants' top attachment by 13.5 cm mid-season and 18 cm late,
  where the genotype's training plant itself is 5.6 and 11.9 cm from them. Even grown from the training plant's
  own first scan, the L-system's height path missed that plant by 7.4 cm mid-season (B104 14, DK8 17): its curve
  has the wrong shape for some genotypes and shifts with the start plant's stage. All plants were sown the same
  day, so the genotype's real curve is a direct model: top(t) = top_start + (C(t) - C(0)) s_plant, where C is the
  training plants' mean top visible attachment by day (made non-decreasing and lightly smoothed), past the last
  training day continued by the L-system's own increments (G48's flowering stop), and s_plant = exp(HEIGHT_SD z)
  with G51's spread and stream. The lowest visible attachment keeps G51's handling (the L-system's, scaled by s).
- Droop like real maize (the user: "make sure the leaves droop like real maize does"). Late in the season the real
  plants' low leaves hang: tip below the leaf base by 0.12 x length at ranks 9-10 from the top and 0.34 x length at
  11+, where G50's sat at +0.06 and -0.07. They leave the stem lower (41 and 30 deg against 49 and 37) and bend
  earlier along the blade (droop exponent 1.31 against 1.70 at 11+); the top leaves droop a little more too. G51's
  droop by leaf length matched mean droop but not this, and overshot the benchmark's rank medians. G52 instead
  offsets leaf angle, droop and droop exponent by rank from the top among the visible leaves (piecewise linear
  between rank-bin centres, so a leaf's shape changes smoothly as it ages down the plant), one set for all
  genotypes (old leaves hang in every maize line), calibrated on the training plants pooled. G51's per-genotype
  droop offsets are not used.

Twist, fold, alternation (G50) and everything else are G51's.

usage:
    python -m phenoparse.g52_growth_curve curve --model MODEL --genotype G --training P [P ...]
    python -m phenoparse.g52_growth_curve calibrate --model MODEL --work DIR --set G:TRAINING[+TRAINING...]:FIT [...]
           [--n 4] [--rounds 3] [--variation F]
    python -m phenoparse.g52_growth_curve PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           [--span D] [--variation F] [--posture F] [--development F]
The G52 model starts with G51's height spread; ``rank`` holds the pooled posture offsets by rank.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g26_development as g26
from phenoparse import g31_plant_variation as g31
from phenoparse import g50_distichous as g50
from phenoparse import g51_height_shape as g51

CAL_SEED = 7200
SMOOTH_DAYS = 2.                      # half-width of the moving median on the training curve
RANK_BINS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 99)]
RANK_CENTRES = np.array([1.5, 3.5, 5.5, 7.5, 9.5, 12.])
POSE_KEYS = ("angle", "droop", "exponent")
MIN_EXPONENT = .5


# ---------------------------------------------------------------- the genotype's real growth curve

def curve(training: list[str]) -> dict:
    """Mean over the training plants of top visible attachment by day (each plant's readings interpolated onto a
    daily grid over its own pre-tassel days; the mean over plants present each day), lightly smoothed and made
    non-decreasing."""
    per = []
    for p in training:
        scans = g23.plant_scans(p)
        d = np.array([x for x, _ in scans])
        t = np.array([g51.leaf_rows(f / "plant.xml")[0].max() if len(g51.leaf_rows(f / "plant.xml")[0]) else 0.
                      for _, f in scans])
        per.append((d, t))
    grid = np.arange(0., max(d[-1] for d, _ in per) + 1e-9, 1.)
    rows = []
    for d, t in per:
        sm = np.array([np.median(t[np.abs(d - x) <= SMOOTH_DAYS]) if (np.abs(d - x) <= SMOOTH_DAYS).any() else np.nan
                       for x in grid])
        sm[grid > d[-1]] = np.nan
        rows.append(sm)
    mean = np.nanmean(np.array(rows), axis=0)
    mean = np.maximum.accumulate(np.where(np.isnan(mean), -np.inf, mean))
    return {"days": grid.tolist(), "top": mean.tolist(), "training": list(training)}


def curve_top(c: dict, days: np.ndarray, lsys_top: np.ndarray) -> np.ndarray:
    """C(t): the real curve within its days, then the L-system's increments from the curve's last day."""
    cd, ct = np.asarray(c["days"]), np.asarray(c["top"])
    out = np.interp(days, cd, ct)
    beyond = days > cd[-1]
    if beyond.any():
        anchor = float(np.interp(cd[-1], days, lsys_top))
        out[beyond] = ct[-1] + np.maximum(lsys_top[beyond] - anchor, 0.)
    return np.maximum.accumulate(out)


# ---------------------------------------------------------------- generation

def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    gm = model["genotypes"][genotype]
    z = float(np.random.default_rng([seed, g51.HEIGHT_STREAM]).normal())        # G51's draw
    scale = float(np.exp(model["height_sd"] * z))
    rank = model.get("rank", {k: [0.] * len(RANK_CENTRES) for k in POSE_KEYS})
    original_develop, original_arrange = g26.develop, g50.arrange
    day_arr = np.asarray(days, float)

    def develop(model_, genotype_, days_, present, top, bottom, node, start, rng):
        top, bottom = np.asarray(top, float), np.asarray(bottom, float)
        c = curve_top(gm["curve"], day_arr, top)
        new_top = top[0] + (c - c[0]) * scale
        new_bottom = np.minimum(bottom[0] + (bottom - bottom[0]) * scale, new_top)
        return original_develop(model_, genotype_, days_, present, new_top, new_bottom, node, start, rng)

    def arrange(written, *args, **kwargs):
        import xml.etree.ElementTree as ET
        info = original_arrange(written, *args, **kwargs)
        for xml in written:
            tree = ET.parse(xml)
            vis = [l for l in tree.getroot().iter("leaf") if float(l.get("leafLength")) >= g24.VISIBLE]
            for i, l in enumerate(vis):                       # stem order: rank from the top = n - i
                r = len(vis) - i
                off = {k: float(np.interp(r, RANK_CENTRES, rank[k])) for k in POSE_KEYS}
                l.set("leafAngle", f"{float(l.get('leafAngle')) + off['angle']:.8f}")
                l.set("droopiness", f"{float(l.get('droopiness')) - off['droop']:.8f}")      # droop = -droopiness
                l.set("droopExponent", f"{max(float(l.get('droopExponent')) + off['exponent'], MIN_EXPONENT):.8f}")
            tree.write(xml)
        return info

    # G51 below with its height handling switched off (scale 1, no offset); G52's develop and angle run inside it
    g51_model = {"height_sd": 0., "genotypes": {genotype: {"log_height": 0., "droop": [0.] * len(g51.CLASSES)}}}
    g26.develop, g50.arrange = develop, arrange
    try:
        written = g51.generate(plant, genotype, params, days, seed, out, variation, {}, g51_model, dev=dev, posture=posture)
    finally:
        g26.develop, g50.arrange = original_develop, original_arrange
    (out / "g52.json").write_text(json.dumps({"height_scale": scale, "height_z": z, "curve_training": gm["curve"]["training"],
                                              "rank_offsets": rank}, indent=1))
    return written


# ---------------------------------------------------------------- calibration (posture by rank, pooled)

def by_rank(folders: list[Path]) -> dict:
    import xml.etree.ElementTree as ET
    out = {k: defaultdict(list) for k in POSE_KEYS}
    for f in folders:
        vis = [l for l in ET.parse(f / "plant.xml").getroot().iter("leaf") if float(l.get("leafLength")) >= g24.VISIBLE]
        for i, l in enumerate(vis):
            r = len(vis) - i
            b = next(k for k, (lo, hi) in enumerate(RANK_BINS) if lo <= r <= hi)
            out["angle"][b].append(float(l.get("leafAngle")))
            out["droop"][b].append(-float(l.get("droopiness")))
            out["exponent"][b].append(float(l.get("droopExponent")))
    return out


def merge(rows: list[dict]) -> dict:
    out = {k: defaultdict(list) for k in POSE_KEYS}
    for r in rows:
        for k in POSE_KEYS:
            for b, v in r[k].items():
                out[k][b] += v
    return out


def rank_gap(real: dict, gen: dict) -> dict:
    """Real minus generated median per rank bin and trait (0 where either side has fewer than 20 leaf-days)."""
    return {k: [float(np.median(real[k][b]) - np.median(gen[k][b])) if len(real[k][b]) >= 20 and len(gen[k][b]) >= 20 else 0.
                for b in range(len(RANK_BINS))] for k in POSE_KEYS}


def calibrate(model_path: Path, sets: list, work: Path, n: int = 4, rounds: int = 3,
              variation: Path = g31.VARIATION) -> dict:
    """Fixed-point rounds on the pooled training plants: grow ``n`` plants from each training plant's first scan over
    its own days, then move each rank bin's offsets by the pooled real median minus the generated median.
    ``sets``: (genotype, training plants, growth fit) per genotype."""
    var = json.loads(variation.read_text())
    dev = json.loads(g24.DEVELOPMENT.read_text())
    real = merge([by_rank([f for _, f in g23.plant_scans(p)]) for _, training, _ in sets for p in training])
    model = json.loads(model_path.read_text())
    model.setdefault("rank", {k: [0.] * len(RANK_CENTRES) for k in POSE_KEYS})
    model.setdefault("rank_rounds", [])
    model_path.write_text(json.dumps(model, indent=1))
    for rnd in range(len(model["rank_rounds"]), rounds):
        model = json.loads(model_path.read_text())
        gen = []
        for g, training, params in sets:
            fit = json.loads(Path(params).read_text())["parameters"]
            for p in training:
                days = [d for d, _ in g23.plant_scans(p)]
                for j in range(n):
                    out = work / f"round{rnd}" / f"{p}_{j:02d}"
                    if not (out / "g52.json").exists():
                        generate(p, g, fit, days, CAL_SEED + j, out, var, model, dev=dev)
                    gen.append(by_rank(sorted(out.glob("day_*"))))
        gap = rank_gap(real, merge(gen))
        model["rank_rounds"].append({"round": rnd, "rank": model["rank"], "gap": gap})
        model["rank"] = {k: [a + b for a, b in zip(model["rank"][k], gap[k])] for k in POSE_KEYS}
        model_path.write_text(json.dumps(model, indent=1))
        print(f"round {rnd}: " + "  ".join(f"{k} " + " ".join(f"{x:+.2f}" for x in gap[k]) for k in POSE_KEYS), flush=True)
    return model


def main() -> None:
    import sys
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    if sub == "calibrate":
        ap = argparse.ArgumentParser(description="G52 posture-by-rank calibration")
        ap.add_argument(sub)
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--work", type=Path, required=True)
        ap.add_argument("--set", nargs="+", required=True, help="GENOTYPE:TRAINING[+TRAINING...]:FIT")
        ap.add_argument("--n", type=int, default=4)
        ap.add_argument("--rounds", type=int, default=3)
        ap.add_argument("--variation", type=Path, default=g31.VARIATION)
        a = ap.parse_args()
        sets = [(x.split(":")[0], x.split(":")[1].split("+"), Path(x.split(":", 2)[2])) for x in a.set]
        calibrate(a.model, sets, a.work, a.n, a.rounds, a.variation)
        return
    if sub == "curve":
        ap = argparse.ArgumentParser(description="G52 growth curve")
        ap.add_argument(sub)
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--genotype", required=True)
        ap.add_argument("--training", nargs="+", required=True)
        a = ap.parse_args()
        model = json.loads(a.model.read_text())
        model["genotypes"].setdefault(a.genotype, {})["curve"] = curve(a.training)
        a.model.write_text(json.dumps(model, indent=1))
        c = model["genotypes"][a.genotype]["curve"]
        print(f"{a.genotype}: curve over {len(c['days'])} days, top {100 * c['top'][0]:.0f} -> {100 * c['top'][-1]:.0f} cm")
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
