"""G46: generator v3.1 = v3 (G38) with three changes aimed at each genotype's own character.

The genotype map (G45, interim) put every genotype's generated plants beside, not around, the plant they
were grown from, shifted the same way in all seven genotypes: more visible leaves early, longer and
narrower leaves, flatter top leaves. The leaf count split (scratchpad diagnosis, 10-19) traced the count to
the start plant's leaves: real plants lose their lowest start leaves one by one over weeks (B104-1 3.7 ->
2.0 between the first week and days 18-24), G23's loss is one step (``start_drop_share`` of the lowest
leaves, all on ``start_drop_day``), and the growth fit made up the count with a slower leaf appearance
(new leaves first seen in four weeks, log -0.33). Three changes, each switchable (``parts``):

- ``loss``: each start leaf, from the lowest up, is lost on the day the genotype's training plants last
  show their start leaf of that place (median over plants; a leaf seen on the last scan is never lost),
  shifted per plant by a draw with the real plant-to-plant spread. Replaces G23's step (``g23.dropped``
  is swapped while G24 runs, as G38 swaps ``rank_shape``).
- ``shrink``: how far a genotype's leaf posture by rank (G25 ``genotype_rank_median``) is kept, from the
  data: between-genotype variance B and plant-to-plant variance W of a plant's rank level, per trait and
  for the top three ranks and the rest, so the kept share is B / (B + W / n_plants). G24 keeps
  n / (n + 30) with n = readings, which counts a plant's 30 scans as 30 plants. Enters G24 as an
  effective reading count, ``30 k / (1 - k)``.
- ``calibrate``: each genotype's plant summaries (G31: leaf length, spacing, appearance rate, width,
  angle, droop, droop exponent), averaged over generated plants, set equal to its training plants' mean,
  by fixed-point rounds on a per-genotype offset added to every plant's G31 draws (as the width spread
  was calibrated for v3, on training plants only).

With ``parts`` empty the output is v3's, byte for byte (same seeds, same streams).

usage:
    python -m phenoparse.g46_genotype_calibration estimate --training P [P ...] --extra P [P ...] --out MODEL
    python -m phenoparse.g46_genotype_calibration calibrate --model MODEL --genotype G --training P [P ...] --params FIT
           --work DIR [--parts ...] [--n 16] [--rounds 2] [--variation F]
    python -m phenoparse.g46_genotype_calibration PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           [--parts loss shrink calibrate] [--span D] [--variation F] [--posture F] [--development F]
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import g23_growth_fit as g23
from . import g24_generator as g24
from . import g27_evaluate as g27
from . import g31_plant_variation as g31
from . import g38_generator_v3 as g38

HOLD, WIDTH_SCALE = 5., .35           # v3
PARTS = ("loss", "shrink", "calibrate")
GROUPS = {"top": (1, 2, 3), "rest": (4, 5, 6, 7)}   # G25 ranks (7 = seventh and below)
LOSS_STREAM = 46                      # the plant's loss shift has its own stream (v3's draws are untouched)
MAX_KEEP = .95                        # never keep a genotype's posture level fully (one plant's noise)
CAL_SEED = 7001                       # calibration plants' seeds, apart from every benchmark seed


# ---------------------------------------------------------------- loss of the start leaves

def start_leaf_loss(folders: list[tuple[float, Path]]) -> list[float]:
    """Day (since the first scan) each start leaf is last seen, lowest first; inf if still there on the
    last scan. Start leaves: the tracks of the first scan, ordered by their height on it."""
    seq = g27.sequence(folders)
    first = sorted(seq[0][1], key=lambda r: r["height"])
    last_day = seq[-1][0]
    out = []
    for r in first:
        seen = [d for d, leaves in seq if any(x["track"] == r["track"] for x in leaves)]
        out.append(float("inf") if seen[-1] >= last_day else float(seen[-1]))
    return out


def schedule(losses: list[list[float]]) -> list[float]:
    """The genotype's day of loss by place from the bottom: the median over its plants (where they have
    a start leaf there)."""
    n = max(len(x) for x in losses)
    return [float(np.median([x[k] for x in losses if k < len(x)])) for k in range(n)]


def plant_shift(loss: list[float], sched: list[float]) -> float | None:
    """How much earlier (-) or later (+) one plant loses its start leaves than the schedule: the median
    over the places where both lose the leaf."""
    d = [a - b for a, b in zip(loss, sched) if np.isfinite(a) and np.isfinite(b)]
    return float(np.median(d)) if d else None


def gradual_dropped(sched: list[float], shift: float):
    """A drop-in for ``g23.dropped``: a start leaf (place ``rank`` from the bottom) is gone after its
    day in the schedule, moved by the plant's shift."""
    def dropped(leaf: dict, day: float, params: dict, n_start: int) -> bool:
        k = leaf["rank"]
        return bool(leaf["observed"] and k is not None and k < len(sched) and day > sched[k] + shift)
    return dropped


# ---------------------------------------------------------------- posture level by rank

def rank_levels(folders: list[tuple[float, Path]]) -> dict[str, dict[int, float]]:
    """One plant's median angle, droop and droop exponent by rank from the top (7 = seventh and below)."""
    by = defaultdict(lambda: defaultdict(list))
    for _, leaves in g27.sequence(folders):
        for r in leaves:
            if r["rank"]:
                for t in g24.SHAPED:
                    by[t][min(r["rank"], 7)].append(r[t])
    return {t: {k: float(np.median(v)) for k, v in d.items()} for t, d in by.items()}


def variance_parts(levels: dict[str, list[dict]]) -> dict:
    """Between-genotype (B) and plant-to-plant (W) variance of a plant's rank level, per trait and
    rank group. ``levels``: genotype -> its plants' ``rank_levels``. W pools the genotypes with two or
    more plants; B is the spread of genotype means less W / n_g (at least 0)."""
    out = {}
    for t in g24.SHAPED:
        out[t] = {}
        for name, ranks in GROUPS.items():
            ss, df, B = 0., 0, []
            values = {r: {g: [p[t][r] for p in plants if r in p.get(t, {})] for g, plants in levels.items()} for r in ranks}
            for r in ranks:
                for v in values[r].values():
                    if len(v) >= 2:
                        ss += float(np.sum((np.asarray(v) - np.mean(v)) ** 2))
                        df += len(v) - 1
            W = ss / df if df else 0.
            for r in ranks:
                m = [(float(np.mean(v)), len(v)) for v in values[r].values() if v]
                if len(m) >= 3:
                    B.append(max(float(np.var([x for x, _ in m], ddof=1)) - W * float(np.mean([1 / n for _, n in m])), 0.))
            out[t][name] = {"between": float(np.mean(B)) if B else 0., "within": W, "within_df": df}
    return out


def keep_share(parts: dict, n_plants: int) -> float:
    B, W = parts["between"], parts["within"]
    return float(min(B / (B + W / max(n_plants, 1)), MAX_KEEP)) if B + W > 0 else 0.


def shrunk(tp: dict, genotype: str, shrink: dict, n_plants: int) -> dict:
    """Posture parameters whose genotype rank levels are kept by the data's share: each rank's reading
    count replaced by the count at which G24's n / (n + RANK_SHRINK) equals that share."""
    tp = copy.deepcopy(tp)
    for t in g24.SHAPED:
        gm = ((tp[t].get("residual_shape") or {}).get("genotype_rank_median") or {}).get(genotype)
        if not gm:
            continue
        for r, (med, _) in list(gm.items()):
            group = next(name for name, ranks in GROUPS.items() if min(int(r), 7) in ranks)
            k = keep_share(shrink[t][group], n_plants)
            gm[r] = [med, g24.RANK_SHRINK * k / (1 - k)]
    return tp


# ---------------------------------------------------------------- the generator

def effects(variation: dict, seed: int, model: dict, genotype: str, parts) -> dict:
    """v3's plant draws, plus the genotype's calibration offset."""
    e = g31.effects(variation, seed)
    if "calibrate" in parts:
        off = model.get("offsets", {}).get(genotype, {})
        e = {k: v + off.get(k, 0.) for k, v in e.items()}
    return e


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, parts=PARTS, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    e = effects(variation, seed, model, genotype, parts)
    tp = g38.settings(g24.time_params(posture, genotype=genotype), HOLD, WIDTH_SCALE)
    if "shrink" in parts:
        tp = shrunk(tp, genotype, model["shrink"], model["n_plants"].get(genotype, 1))
    params2, dev2, tp2 = g31.apply(e, params, dev, tp, genotype)
    original_shape, held = g38.held_rank_shape(HOLD)
    original_drop = g23.dropped
    shift = None
    if "loss" in parts:
        shift = float(np.random.default_rng([seed, LOSS_STREAM]).normal()) * model["loss_shift_sd"]
        g23.dropped = gradual_dropped(model["schedules"][genotype], shift)
    g24.rank_shape = held
    try:
        written = g24.generate(plant, genotype, params2, days, seed, out, tp=tp2, dev=dev2, posture=posture)
    finally:
        g24.rank_shape = original_shape
        g23.dropped = original_drop
    (out / "plant_effects.json").write_text(json.dumps({"effects": e, "hold": HOLD, "width_scale": WIDTH_SCALE,
                                                        "parts": list(parts), "loss_shift": shift,
                                                        "emission_interval_days": params2["emission_interval_days"],
                                                        "genotype": (dev2 or {}).get("genotypes", {}).get(genotype)}, indent=1))
    return written


# ---------------------------------------------------------------- estimation and calibration

def estimate(training: list[str], extra: list[str]) -> dict:
    """The model file: loss schedules and n_plants per genotype (``training``, the plants the generator
    is fitted on); the loss shift spread and W (genotypes with two or more plants among ``training`` +
    ``extra``) and B (every genotype there). ``extra``: other plants that may inform the spreads (never
    a plant the generator is tested on)."""
    by_g = defaultdict(list)
    for p in training:
        by_g[p.split("-")[2]].append(p)
    more = defaultdict(list)
    for p in extra:
        more[p.split("-")[2]].append(p)
    losses = {p: start_leaf_loss(g27.real_folders(p)) for p in {*training, *extra}}
    sched = {g: schedule([losses[p] for p in ps]) for g, ps in by_g.items()}
    shifts, df = [], 0
    for g in {*by_g, *more}:
        ps = sorted({*by_g.get(g, []), *more.get(g, [])})
        if len(ps) < 2:
            continue
        s = schedule([losses[p] for p in ps])
        v = [x for x in (plant_shift(losses[p], s) for p in ps) if x is not None]
        if len(v) >= 2:
            shifts.append(float(np.var(v, ddof=1)) * (len(v) - 1))
            df += len(v) - 1
    levels = defaultdict(list)
    for p in sorted({*training, *extra}):
        levels[p.split("-")[2]].append(rank_levels(g27.real_folders(p)))
    return {"training": sorted(training), "extra": sorted(extra), "schedules": sched,
            "n_plants": {g: len(ps) for g, ps in by_g.items()},
            "loss_shift_sd": float(np.sqrt(sum(shifts) / df)) if df else 0., "loss_shift_df": df,
            "shrink": variance_parts(dict(levels)), "offsets": {}, "calibration": {}}


def target(training: list[str]) -> dict:
    s = [g31.summary(g27.real_folders(p)) for p in training]
    return {k: float(np.mean([x[k] for x in s])) for k in g31.SUMMARIES}


def update(offset: dict, goal: dict, got: dict, gain: float = 1.) -> dict:
    return {k: offset.get(k, 0.) + gain * (goal[k] - got[k]) for k in goal}


def calibrate(model_path: Path, genotype: str, training: list[str], params: Path, work: Path, parts=PARTS,
              n: int = 16, rounds: int = 2, variation: Path = g31.VARIATION) -> dict:
    """Fixed-point rounds: grow ``n`` plants (from the training plants' first scans in turn, over their own
    days) with the current offset, then move the offset by the training mean minus the generated mean.
    Writes the offset into the model file after each round."""
    goal = target(training)
    # resume after the last recorded round (its offset update is already in the model file)
    history = json.loads(model_path.read_text()).get("calibration", {}).get(genotype, {}).get("rounds", [])[:rounds]
    for rnd in range(len(history), rounds):
        model = json.loads(model_path.read_text())
        dirs = []
        for j in range(n):
            out = work / genotype / f"round{rnd}" / f"{j:02d}"
            if not (out / "plant_effects.json").exists():
                subprocess.run([sys.executable, "-m", "phenoparse.g46_genotype_calibration", training[j % len(training)],
                                "--genotype", genotype, "--params", str(params), "--seed", str(CAL_SEED + j), "--out", str(out),
                                "--model", str(model_path), "--parts", *parts, "--variation", str(variation)],
                               stdout=subprocess.DEVNULL, check=True)
            dirs.append(out)
        s = [g31.summary(g31.generated_folders(d)) for d in dirs]
        got = {k: float(np.mean([x[k] for x in s])) for k in g31.SUMMARIES}
        off = model["offsets"].get(genotype, {})
        history.append({"round": rnd, "offset": off, "generated": got, "gap": {k: goal[k] - got[k] for k in goal}})
        model["offsets"][genotype] = update(off, goal, got)
        model["calibration"][genotype] = {"goal": goal, "rounds": history, "parts": list(parts), "n": n}
        model_path.write_text(json.dumps(model, indent=1))
    return model["calibration"][genotype]


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G46 model file")
        ap.add_argument("estimate")
        ap.add_argument("--training", nargs="+", required=True)
        ap.add_argument("--extra", nargs="*", default=[])
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        m = estimate(a.training, a.extra)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(m, indent=1))
        print(f"loss shift sd {m['loss_shift_sd']:.2f} d (df {m['loss_shift_df']})")
        for t, v in m["shrink"].items():
            print(f"{t:14s} " + "  ".join(f"{g}: B {x['between']:.3g} W {x['within']:.3g} keep(1) {keep_share(x, 1):.2f} "
                                          f"keep(3) {keep_share(x, 3):.2f}" for g, x in v.items()))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G46 calibration")
        ap.add_argument("calibrate")
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--genotype", required=True)
        ap.add_argument("--training", nargs="+", required=True)
        ap.add_argument("--params", type=Path, required=True)
        ap.add_argument("--work", type=Path, required=True)
        ap.add_argument("--parts", nargs="*", default=list(PARTS))
        ap.add_argument("--n", type=int, default=16)
        ap.add_argument("--rounds", type=int, default=2)
        ap.add_argument("--variation", type=Path, default=g31.VARIATION)
        a = ap.parse_args()
        c = calibrate(a.model, a.genotype, a.training, a.params, a.work, a.parts, a.n, a.rounds, a.variation)
        for r in c["rounds"]:
            print(f"{a.genotype} round {r['round']}: " + "  ".join(f"{k} {v:+.3f}" for k, v in r["gap"].items()))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True, help="a G23 fit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    dev = json.loads(a.development.read_text())
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), tuple(a.parts), dev=dev, posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
