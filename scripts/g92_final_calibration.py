"""G92: the last calibration round (generator v3.4 = v3.3 with leaf emission and leaf width recalibrated per genotype).

Why (2026-11-03, training plants only): v3.3's per-genotype means against its own genotype's training plants are within
sampling noise for most traits, but not leaf count and width:
- leaf count: Mo17 +1.6 SD (keeps adding leaves to 12, the real plants stop near 10), W117HT +1.0, B73/B65/T234 -1.0;
  VA59's plants show their first leaf 3-5 days late (no leaf seen before day 4.7-6.5) and the generated ones on day
  1.8, which also puts VA59's top attachment 2.6 SD high all season. G58 set each genotype's leaf emission (lower
  plastochron scale, emission interval, total phytomers) on the G53 generator, counting every leaf of visible length
  in plant.xml; the final chain has since added leaf life (G66, leaves die), the whorl and the seen view (G69), and
  the evaluation counts the leaves of plant_seen.xml, as a scan sees them;
- leaf width: generated plants are 0.32 SD narrower on average (as reconstructed: seenWidth); G25's genotype width
  offsets were never calibrated on the delivered generator.
G92 repeats G58's fixed-point rounds on the v3.3 chain with the evaluation's own measurement (G80: traits of
plant_seen.xml, G81's smoothing, on G80's day grid), each training plant regrown from its own first scan over its
own days (N_CAL plants). Every calibration plant has its own seed, CAL_SEED + 100 gi + 10 pi + j (genotype gi,
  training plant pi): a plant's draws depend only on its seed, and a first run with seeds 9201 + j shared by every
  genotype (as G58's 5800 + j) gave all genotypes the same two width draws, 10% narrower than G90's v3.3 plants.
  The same seeds every round (common random numbers). Per genotype and round:
- count, as G58: total_phytomers += real - generated late level (days >= 24, at most MAX_STEP); lower plastochron scale
  and emission interval x generated / real gain since the first scan on days 3-9 and 12-21 (at most STEP);
- width: log width offset (G25 genotype_offset) += log(real / generated mean seen width), all days. Applied shrunk
  as G46/G60 shrink a genotype's posture: the change is the mean change over genotypes plus keep x the genotype's
  departure from it, keep = max(0, (V - N) / V), V the departures' variance, N the noise variance of the gap: a
  3-plant real mean plus an N_CAL x 3-plant generated mean (pooled within-genotype variances of a plant's mean log
  width / plants). The rendered leaf keeps its look: G69's photo width scale ws (hang file) is divided by the same
  factor, so plant.xml widths (seen width x ws) are unchanged and only the seen width (as a scan reconstructs it) moves.
Nothing reads the held-out plants until v3.4 is grown (``grow``) and scored once by G80/G81/G87.

Inputs written: data/generator_v34/{model.json (v3.3's + plastochron), posture.json (G25 + width offsets),
hang.json (G69 + compensated ws)};
variation stays data/generator_v32/variation.json. Generator code unchanged (the frozen G70 module).

    python scripts/g92_final_calibration.py calibrate [N]   # rounds + a check round (resumes; N workers)
    python scripts/g92_final_calibration.py grow [N]        # v3.4 new plants (independent seeds, G90) + regrowth
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g83_spread_sweep as g83  # noqa: E402
import g90_independent_seeds as g90  # noqa: E402
from phenoparse import g23_growth_fit as g23  # noqa: E402
from phenoparse import g58_count_calibration as g58  # noqa: E402

fin, h, R = g83.fin, g83.h, g83.R
OUT = ROOT / "data" / "g92_final"
V34 = ROOT / "data" / "generator_v34"
VARIATION = ROOT / "data" / "generator_v32" / "variation.json"
MODEL_V33 = ROOT / "data" / "generator_v33" / "model.json"
ROUNDS = 3
N_CAL = 5
CAL_SEED = 92000
EARLY, MID, LATE_FROM = (3., 9.), (12., 21.), 24.
STEP, MAX_STEP = g58.STEP, g58.MAX_STEP
KEYS, TOTAL = g58.KEYS, g58.TOTAL


def command(start, g, training, seed, out, model: Path = V34 / "model.json", posture: Path = V34 / "posture.json",
            hang: Path = V34 / "hang.json") -> list:
    cmd = g83.command(start, g, training, seed, out, VARIATION)
    cmd[cmd.index("--model") + 1] = model
    cmd[cmd.index("--posture") + 1] = posture
    cmd[cmd.index("--hang") + 1] = hang
    return cmd


def run(job) -> None:
    cmd, out = job
    for _ in range(2):                                    # the evaluator can fail to start under load (G90)
        if (out / "generation.json").exists():
            return
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "run.log", "w") as log:
            code = subprocess.run([str(x) for x in cmd], stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL).returncode
        print(f"{out.parent.name}/{out.name}: exit {code}", flush=True)


def start_inputs() -> None:
    """Round 0's inputs: v3.3's model with the frozen plastochron, G25 as frozen."""
    V34.mkdir(parents=True, exist_ok=True)
    if not (V34 / "model.json").exists():
        model = json.loads(MODEL_V33.read_text())
        model["g92_rounds"] = []
        (V34 / "model.json").write_text(json.dumps(model))
    if not (V34 / "posture.json").exists():
        (V34 / "posture.json").write_text((h.d(R) / "g25.json").read_text())
    if not (V34 / "hang.json").exists():
        (V34 / "hang.json").write_text((h.d(R) / "g69.json").read_text())


def levels(seq: dict) -> dict:
    """Count gains since the first scan (early, mid), late count level, mean seen width (cm), from one series."""
    import g80_genotype_level as g80
    import g81_trait_bands as g81
    a = g81.grid(seq)
    c, w = a[:, g80.TRAITS.index("count")], a[:, g80.TRAITS.index("width")]
    c0 = float(seq["count"][0])
    win = lambda lo, hi: c[(g80.GRID >= lo) & (g80.GRID <= hi)]
    with np.errstate(all="ignore"):
        return {"early": float(np.nanmean(win(*EARLY))) - c0, "mid": float(np.nanmean(win(*MID))) - c0,
                "late": float(np.nanmean(c[g80.GRID >= LATE_FROM])), "width": float(np.nanmean(w)),
                "grid": a.tolist()}


def grow_round(rnd: int, workers: int) -> dict:
    training, _ = fin.split(R)
    jobs = []
    for gi, (g, ts) in enumerate(sorted(training.items())):
        for pi, p in enumerate(ts):
            for j in range(N_CAL):
                out = OUT / f"round{rnd}" / f"{p}_{j:02d}"
                jobs.append((command(p, g, ts, CAL_SEED + 100 * gi + 10 * pi + j, out), out))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, jobs))
    import g80_genotype_level as g80
    return {g: [levels(g80.read(g80.gen_folders(OUT / f"round{rnd}" / f"{p}_{j:02d}")))
                for p in ts for j in range(N_CAL)] for g, ts in sorted(training.items())}


def real_levels() -> dict:
    import g80_genotype_level as g80
    data = g80.load()
    return {g: [levels(data["real"][p]) for p in ts] for g, ts in sorted(data["training"].items())}


def mean(rows: list, k: str) -> float:
    v = np.array([r[k] for r in rows], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def width_noise(plants: dict) -> float:
    """Noise variance of a genotype's mean log width over its plants (pooled within-genotype variance / plants)."""
    dev = [np.log(r["width"]) - np.mean([np.log(x["width"]) for x in rows]) for rows in plants.values() for r in rows]
    n_g = np.mean([len(rows) for rows in plants.values()])
    return float(np.sum(np.square(dev)) / max(len(dev) - len(plants), 1)) / n_g


def update(rnd: int, real: dict, gen: dict) -> dict:
    model = json.loads((V34 / "model.json").read_text())
    posture = json.loads((V34 / "posture.json").read_text())
    hang = json.loads((V34 / "hang.json").read_text())
    offsets = posture["traits"]["leafWidth"]["genotype_offset"]
    training, _ = fin.split(R)
    bounds = g23.bounds()
    log, dw = {}, {}
    for g in sorted(real):
        fit = json.loads(Path(h.fit_path(R, g, training[g])).read_text())["parameters"]
        cur = {k: float(model["plastochron"].get(g, {}).get(k, fit[k])) for k in (*KEYS, TOTAL)}
        r = [mean(real[g], k) for k in ("early", "mid", "late")]
        q = [mean(gen[g], k) for k in ("early", "mid", "late")]
        dt = float(np.clip(r[2] - q[2], -MAX_STEP, MAX_STEP)) if np.isfinite(r[2] - q[2]) else 0.
        new = {TOTAL: float(np.clip(cur[TOTAL] + dt, *bounds[TOTAL]))}
        for j, k in enumerate(KEYS):           # a longer interval / slower first leaves where the generator gains more
            ok = all(np.isfinite([r[j], q[j]])) and r[j] > .05 and q[j] > .05
            new[k] = float(np.clip(cur[k] * (np.clip(q[j] / r[j], *STEP) if ok else 1.), *bounds[k]))
        model["plastochron"][g] = new
        dw[g] = float(np.log(mean(real[g], "width") / mean(gen[g], "width")))
        log[g] = {"plastochron": cur, "next": new, "real": dict(zip(("early", "mid", "late"), r)),
                  "generated": dict(zip(("early", "mid", "late"), q)), "width_real": mean(real[g], "width"),
                  "width_generated": mean(gen[g], "width"), "log_width_gap": dw[g]}
        print(f"round {rnd} {g:7s} count early {r[0]:5.2f}/{q[0]:5.2f} mid {r[1]:5.2f}/{q[1]:5.2f} late {r[2]:5.2f}/"
              f"{q[2]:5.2f} | lower {cur[KEYS[0]]:.2f}->{new[KEYS[0]]:.2f} interval {cur[KEYS[1]]:.2f}->"
              f"{new[KEYS[1]]:.2f} total {cur[TOTAL]:.1f}->{new[TOTAL]:.1f} | width {log[g]['width_real']:.2f}/"
              f"{log[g]['width_generated']:.2f}", flush=True)
    noise = width_noise(real) + width_noise(gen)
    m = float(np.mean(list(dw.values())))
    var = float(np.var([v - m for v in dw.values()], ddof=1))
    keep = max(0., (var - noise) / var) if var > 0 else 0.
    for g, v in dw.items():
        change = m + keep * (v - m)
        offsets[g] = float(offsets.get(g, 0.) + change)
        gh = hang["genotype"].setdefault(g, {})
        gh["ws"] = float(gh.get("ws", 1.) * np.exp(-change))       # the rendered width stays the same
    model["g92_rounds"].append({"round": rnd, "genotypes": log, "width_mean_gap": m, "width_keep": keep,
                                "width_noise_var": noise, "width_gap_var": var})
    print(f"round {rnd}: width mean log gap {m:+.3f}, keep {keep:.2f} (gap var {var:.4f}, noise {noise:.4f})", flush=True)
    (V34 / "model.json").write_text(json.dumps(model))
    (V34 / "posture.json").write_text(json.dumps(posture))
    (V34 / "hang.json").write_text(json.dumps(hang))
    return model


def summary(real: dict, gen: dict) -> dict:
    """Generated minus training mean in units of the pooled within-genotype SD, per trait (mean over days)."""
    import g80_genotype_level as g80
    out = {}
    sds = []
    for g in real:
        a = np.array([r["grid"] for r in real[g]], float)
        with np.errstate(all="ignore"):
            sds.append(np.nanstd(a, axis=0, ddof=1))
    with np.errstate(all="ignore"):
        sd = np.nanmean(np.stack(sds), axis=0)
        for g in real:
            a = np.nanmean(np.array([r["grid"] for r in real[g]], float), axis=0)
            b = np.nanmean(np.array([r["grid"] for r in gen[g]], float), axis=0)
            out[g] = dict(zip(g80.TRAITS, map(float, np.nanmean((b - a) / sd, axis=0))))
    rms = {t: float(np.sqrt(np.nanmean([out[g][t] ** 2 for g in out]))) for t in g80.TRAITS}
    bias = {t: float(np.nanmean([out[g][t] for g in out])) for t in g80.TRAITS}
    return {"per_genotype": out, "rms": rms, "mean": bias}


def calibrate(workers: int) -> None:
    start_inputs()
    real = real_levels()
    checks = {}
    for rnd in range(ROUNDS + 1):                         # the last round only measures (the check)
        gen = grow_round(rnd, workers)
        checks[rnd] = summary(real, gen)
        print(f"round {rnd} gen - train (SD): rms " + " ".join(f"{k} {v:.2f}" for k, v in checks[rnd]["rms"].items()),
              flush=True)
        model = json.loads((V34 / "model.json").read_text())
        if rnd < ROUNDS and len(model["g92_rounds"]) == rnd:
            update(rnd, real, gen)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1))


def grow(workers: int) -> None:
    training, held = fin.split(R)
    G = sorted(training)
    jobs = []
    for gi, g in enumerate(G):
        ts = training[g]
        for k in range(g90.N_NEW):
            out = OUT / "v34" / "new" / f"{g}_{k:02d}"
            jobs.append((command(ts[k % len(ts)], g, ts, g90.seed(gi, k), out), out))
    for g, p in sorted(held.items()):
        for s in h.SEEDS:
            out = OUT / "v34" / "regrow" / f"{p}_s{s}"
            jobs.append((command(p, g, training[g], s, out), out))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, jobs))
    n = sum((d / "generation.json").exists() for d in (OUT / "v34" / "new").glob("*_*"))
    print("v34 new", n, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    {"calibrate": calibrate, "grow": grow}[stage](workers)
