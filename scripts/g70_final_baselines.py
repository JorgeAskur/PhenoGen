"""The baselines and population measures on the G70 final split (reps 1-3 of 20 genotypes train, rep 4 held out):
the deck's comparison slide, genotype map and genotype-recognition use, redone on the final run.

Methods, all trained on the same 60 plants and started from the same scans:
- ours: G70 as frozen (scripts/g70_freeze.py), the final run's models in data/g70_final/f4;
- neural: the G33 sequence model, trained on the 60 training plants (genotype embedding over 20 genotypes);
- typical: G40, every leaf position the median of the genotype's training readings (no variety).

    python scripts/g70_final_baselines.py train            # the neural model
    python scripts/g70_final_baselines.py regrow [N]       # neural and typical regrow the 20 held-out plants (5 seeds)
    python scripts/g70_final_baselines.py new [N]          # 20 new plants per genotype per method (N parallel workers)
    python scripts/g70_final_baselines.py score            # reports/g70_final_baselines.{json,md}
New plant k of a genotype starts from training plant k mod 3 (rotating seedlings, option A) with seed 3001+k, over that
plant's own scan days. Regrowth of ours is the final run's own (data/g70_final/f4/gen_g70). Outputs under
data/g70_final/baselines/. Resumes.
"""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g70_final as fin  # noqa: E402

h = fin.h
h.METHOD = "g70"
R = fin.FOLD
PY = sys.executable
OUT = ROOT / "data" / "g70_final" / "baselines"
MODEL = OUT / "neural.pt"
METHODS = ["ours", "neural", "typical"]
SEEDS = range(5)
N_NEW = 20
REPORT = ROOT / "reports" / "g70_final_baselines"


def done(out: Path) -> bool:
    return (out / "generation.json").exists()


def command(m: str, start: str, g: str, training: list[str], seed: int, out: Path) -> list:
    if m == "ours":
        d = h.d(R)
        return [PY, "-m", h.MODULES["g70"], start, "--breaks", d / "g63.json", "--spread", d / "g62.json",
                "--shape", d / "g64.json", "--life", d / "g66.json", "--hang", d / "g69.json", "--photo", d / "g70.json",
                "--genotype", g, "--params", h.fit_path(R, g, training), "--seed", seed, "--out", out,
                "--model", h.model_file(R), "--variation", h.VARIATION, "--posture", d / "g25.json",
                "--development", d / "g26.json"]
    if m == "neural":
        return [PY, "-m", "phenoparse.g33_neural_baseline", "generate", start, "--genotype", g, "--model", MODEL,
                "--out", out, "--seed", seed]
    assert m == "typical", m
    return [PY, "-m", "phenoparse.g40_typical_baseline", start, "--genotype", g, "--training", *training, "--out", out]


def run(job) -> None:
    m, start, g, training, seed, out = job
    if done(out):
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{m}.log", "a") as log:
        code = subprocess.run([str(x) for x in command(m, start, g, training, seed, out)], stdout=log, stderr=log,
                              stdin=subprocess.DEVNULL).returncode
    print(f"{m} {out.parent.name}/{out.name}: exit {code}", flush=True)


def pool(jobs: list, n: int) -> None:
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(run, jobs))


def train() -> None:
    training, _ = fin.split(R)
    OUT.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists():
        plants = sorted(p for ps in training.values() for p in ps)
        subprocess.run([PY, "-m", "phenoparse.g33_neural_baseline", "train", "--training", *plants, "--out", str(MODEL)],
                       check=True, stdin=subprocess.DEVNULL)


def regrow(n: int) -> None:
    training, held = fin.split(R)
    jobs = []
    for g, p in sorted(held.items()):
        jobs += [("neural", p, g, training[g], s, OUT / f"neural_s{s}" / p) for s in SEEDS]
        jobs.append(("typical", p, g, training[g], 0, OUT / "typical_s0" / p))
    pool(jobs, n)
    for g, p in held.items():                      # deterministic: one sequence stands for every seed
        for s in SEEDS[1:]:
            if not done(OUT / f"typical_s{s}" / p) and done(OUT / "typical_s0" / p):
                shutil.copytree(OUT / "typical_s0" / p, OUT / f"typical_s{s}" / p, dirs_exist_ok=True)


def new(n: int) -> None:
    training, _ = fin.split(R)
    jobs = []
    for m in METHODS:
        for g, ts in sorted(training.items()):
            for k in range(N_NEW):
                out = OUT / "new" / m / f"{g}_{k:02d}"
                if m == "typical" and k >= len(ts):    # deterministic: the same sequence for every new plant of a seedling
                    continue
                jobs.append((m, ts[k % len(ts)], g, ts, 3001 + k, out))
    pool(jobs, n)
    for g, ts in training.items():
        for k in range(len(ts), N_NEW):
            src, dst = OUT / "new" / "typical" / f"{g}_{k % len(ts):02d}", OUT / "new" / "typical" / f"{g}_{k:02d}"
            if done(src) and not done(dst):
                shutil.copytree(src, dst, dirs_exist_ok=True)


def score() -> None:
    import g70_final_benchmark as bm               # reads plant_seen.xml where a generated day has one
    from phenoparse import g27_evaluate as g27, g28_benchmark as g28, g39_genotype_transfer as g39
    training, held = fin.split(R)
    genotypes = sorted(held)
    train = sorted(p for ps in training.values() for p in ps)
    folders = lambda d: [(float(f.name[4:]), f) for f in sorted(Path(d).glob("day_*"))]
    real = {p: g28.load(g27.real_folders(p)) for p in train + sorted(held.values())}
    sc = g28.scales(list(real.values()))
    regrow_dir = {"ours": lambda p, s: h.gen_dir(R) / f"{p}_s{s}", "neural": lambda p, s: OUT / f"neural_s{s}" / p,
                  "typical": lambda p, s: OUT / f"typical_s{s}" / p}
    out = {"chance": 1 / len(genotypes), "n_genotypes": len(genotypes)}
    # real references
    sib_real = [g28.distance(real[a], real[b], sc) for g in genotypes for a, b in combinations(training[g] + [held[g]], 2)]
    nov_real = [min(g28.distance(real[held[g]], real[q], sc) for q in training[g]) for g in genotypes]
    test = {g: [g39.features(g27.real_folders(held[g]))] for g in genotypes}
    rtrain = {g: [g39.features(g27.real_folders(p)) for p in training[g]] for g in genotypes}
    out["real"] = {"siblings": float(np.mean(sib_real)), "novelty": float(np.mean(nov_real)),
                   "recognition": {k: g39.score(rtrain, test, k)["plant_day"] for k in g39.KINDS}}
    for m in METHODS:
        dist = []
        for s in SEEDS:
            ds = [g28.distance(real[p], g28.load(folders(regrow_dir[m](p, s))), sc) for p in held.values()
                  if done(regrow_dir[m](p, s))]
            if len(ds) == len(held):
                dist.append(float(np.mean(ds)))
        gen = {g: [d for d in sorted((OUT / "new" / m).glob(f"{g}_*")) if done(d)] for g in genotypes}
        seqs = {g: [g28.load(folders(d)) for d in v] for g, v in gen.items()}
        sib = [g28.distance(a, b, sc) for v in seqs.values() for a, b in combinations(v, 2)]
        nov = [min(g28.distance(x, real[q], sc) for q in training[g]) for g, v in seqs.items() for x in v]
        gtrain = {g: [g39.features(folders(d)) for d in v] for g, v in gen.items()}
        rec = {k: g39.score(gtrain, test, k)["plant_day"] for k in g39.KINDS} if min(map(len, gen.values())) else None
        out[m] = {"regrowth": float(np.mean(dist)) if dist else None, "regrowth_by_seed": dist,
                  "siblings": float(np.mean(sib)) if sib else None, "novelty": float(np.mean(nov)) if nov else None,
                  "recognition": rec, "n_new": sum(map(len, gen.values()))}
        print(m, json.dumps(out[m]), flush=True)
    REPORT.with_suffix(".json").write_text(json.dumps(out, indent=1))
    f = lambda v: "—" if v is None else f"{v:.2f}"
    lines = ["# Baselines on the G70 final split (rep 4 held out, 20 genotypes)", "",
             "Regrowth: distance from a held-out plant's regrowth (from its first scan, 5 seeds) to its own real season "
             "(lower is closer). Variety: mean distance between two new plants of a genotype (real: between its four "
             "real plants). Novelty: a new plant's distance to the nearest training plant of its genotype (real: the "
             "held-out plant's). Recognition: genotype classifiers trained on the method's new plants only, tested on "
             f"the 20 held-out real plants (plant-day accuracy; chance {out['chance']:.2f}).", "",
             "| | regrowth (lower: closer) | variety | novelty | recognition (" + ", ".join(g39.KINDS) + ") |", "|---|---|---|---|---|",
             f"| real plants | {f(json.loads((ROOT / 'reports' / 'g70_final_benchmark.json').read_text())['mean']['sibling'])} "
             f"(sibling) | {f(out['real']['siblings'])} | {f(out['real']['novelty'])} | "
             + ", ".join(f(v) for v in out["real"]["recognition"].values()) + " (trained on the 60 real plants) |"]
    for m in METHODS:
        o = out[m]
        lines.append(f"| {m} | {f(o['regrowth'])} | {f(o['siblings'])} | {f(o['novelty'])} | "
                     + (", ".join(f(v) for v in o["recognition"].values()) if o["recognition"] else "—") + " |")
    REPORT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    del bm


if __name__ == "__main__":
    stage = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    {"train": train, "regrow": lambda: regrow(n), "new": lambda: new(n), "score": score}[stage]()
