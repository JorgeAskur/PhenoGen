"""Generator v2 (G31 plant variation) on the interim benchmark: the same plants, seeds and models
as v1 (scripts/g4d_interim_benchmark.py), with each plant's own character drawn.

    python scripts/g31_interim.py grow        # 5 new plants per genotype + the 7 held-out plants regrown, 5 seeds
    python scripts/g31_interim.py score       # sibling spread, 1-NNA, regrowth distance: v1 against v2

Spreads: data/g31_interim_variation.json, estimated on the three genotypes with two replicates
that are not interim test plants (F7, HP301, Mo17). Outputs: data/g28_interim/new/ours_v2/,
data/g28_interim/ours_v2_s{seed}/. Resumes: finished sequences are skipped.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g4d_interim_benchmark as ib  # noqa: E402

VARIATION = Path("data/g31_interim_variation.json")


def fit_of(train: str) -> Path:
    return next(Path("data/g23_growth_fit").glob(f"{train.split('-')[2]}_{train}.json"))


def grow() -> None:
    jobs = []
    for train in ib.TRAIN:
        g = train.split("-")[2]
        for k in range(5):
            jobs.append((ib.NEW / "ours_v2" / f"{g}_{k}", [train, "--genotype", g, "--params", str(fit_of(train)),
                                                          "--seed", str(2001 + k), "--span", "36"]))
    for held, train in zip(ib.HELD, ib.TRAIN):
        g = held.split("-")[2]
        for s in ib.SEEDS:
            jobs.append((ib.ROOT / f"ours_v2_s{s}" / held, [held, "--genotype", g, "--params", str(fit_of(train)), "--seed", str(s)]))
    for out, args in jobs:
        if (out / "plant_effects.json").exists():
            continue
        code = subprocess.run([sys.executable, "-m", "phenoparse.g31_plant_variation", *args, "--out", str(out),
                               "--variation", str(VARIATION)], stdout=subprocess.DEVNULL).returncode
        print(out, "exit", code, flush=True)


def score() -> dict:
    from phenoparse import g27_evaluate as g27, g28_benchmark as g28
    real = {p.split("-")[2]: g28.load(g27.real_folders(p)) for p in ib.HELD}
    repl = {p.split("-")[2]: g28.load(g27.real_folders(p)) for p in ib.TRAIN}
    sc = g28.scales(list(real.values()) + list(repl.values()))
    load_dir = lambda d: g28.load([(float(f.name[4:]), f) for f in sorted(Path(d).glob("day_*"))])
    G = list(real)
    out = {"real_replicates": float(np.mean([g28.distance(real[g], repl[g], sc) for g in G]))}
    for v in ("ours", "ours_v2"):
        gen = {g: [load_dir(ib.NEW / v / f"{g}_{k}") for k in range(5)] for g in G}
        sib = float(np.mean([g28.distance(gen[g][i], gen[g][j], sc) for g in G for i in range(5) for j in range(i + 1, 5)]))
        one = [g28.population(list(real.values()), [gen[g][k] for g in G], sc) for k in range(5)]
        reg = []
        for s in ib.SEEDS:
            rows = g28.regrowth([(p, str(ib.ROOT / f"{v}_s{s}" / "{plant}")) for p in ib.HELD], ib.references())["rows"]
            reg.append(np.mean([r["to_own_real"] for r in rows]))
        out[v] = {"siblings": sib, **{m: float(np.mean([o[m] for o in one])) for m in ("mmd", "cov", "1nna")},
                  "regrowth": float(np.mean(reg)), "regrowth_sd": float(np.std(reg))}
    print(json.dumps(out, indent=1))
    Path("reports/g31_interim.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    {"grow": grow, "score": score}[sys.argv[1]]()
