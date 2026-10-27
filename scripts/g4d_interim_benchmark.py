"""Interim benchmark on the held-out second replicates (before the final replicate-4 test).

Seven second-replicate plants (B104, B65, B73, DK8, CML247, EP1, F196), each regrown from its
own first scan by every variant (ours, the L-system baseline, five ablations) with seeds 0-4,
and new plants per genotype for the population metrics. Writes reports/g4d_interim_benchmark.json.

usage:
    python scripts/g4d_interim_benchmark.py regrowth       # distance, genotype accuracy, tails, over seeds
    python scripts/g4d_interim_benchmark.py new            # generate 5 new plants per genotype (ours, L-system)
    python scripts/g4d_interim_benchmark.py population     # MMD / COV / 1-NNA against the held-out plants
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phenoparse import g27_evaluate as g27, g28_benchmark as g28, g30_tail_metrics as g30  # noqa: E402

HELD = ["85-509-B104-2", "85-517-B65-2", "85-504-B73-2", "85-502-DK8-2", "85-508-CML247-2", "85-510-EP1-2", "85-501-F196-2"]
TRAIN = ["85-493-B104-1", "85-488-B65-1", "85-480-B73-1", "85-479-DK8-1", "85-485-CML247-1", "85-492-EP1-1", "85-497-F196-1"]
VARIANTS = ["ours", "lsystem", "no_genotype", "no_length", "no_age", "no_arrangement", "no_temporal"]
SEEDS = [0, 1, 2, 3, 4]
ROOT = Path("data/g28_interim")
NEW = ROOT / "new"
OUT = Path("reports/g4d_interim_benchmark.json")


def references() -> list[str]:
    return sorted(f.stem.replace("g21_consolidated_", "") for f in Path("reports").glob("g21_consolidated_85-*.json") if "_v" not in f.stem)


def ms(v):
    return {"mean": float(np.mean(v)), "sd": float(np.std(v))}


def regrowth() -> dict:
    refs = references()
    out = {}
    for m in VARIANTS:
        dist, acc = [], []
        for s in SEEDS:
            pat = str(ROOT / f"{m}_s{s}" / "{plant}")
            reg = g28.regrowth([(p, pat) for p in HELD], refs)
            dist.append(np.mean([r["to_own_real"] for r in reg["rows"]]))
            acc.append(g27.evaluate(TRAIN + HELD, pat, held_out=HELD)["genotype_from_generated"]["accuracy"])
        tails = g30.compare(HELD, str(ROOT / f"{m}_s{{seed}}" / "{plant}"), SEEDS)
        out[m] = {"distance": ms(dist), "genotype_accuracy": ms(acc), "tails": tails}
        print(f"{m:15s} distance {np.mean(dist):.3f} ± {np.std(dist):.3f}   genotype {np.mean(acc):.2f} ± {np.std(acc):.2f}"
              f"   curl {tails['generated']['curl'][0]:.3f}   share gap {tails['share_gap']:.3f}", flush=True)
    reg = g28.regrowth([(p, str(ROOT / "ours_s0" / "{plant}")) for p in HELD], refs)
    out["_scale"] = {"replicate_floor": float(np.mean([r["replicate_floor"] for r in reg["rows"]])),
                     "other_genotypes": float(np.mean([r["other_genotypes"] for r in reg["rows"]])),
                     "real_tails": out["ours"]["tails"]["real"]}
    return out


def new() -> None:
    for train in TRAIN:
        g = train.split("-")[2]
        fit = next(Path("data/g23_growth_fit").glob(f"{g}_{train}.json"))
        v7 = next(Path("data/g23_growth_fit/v7").glob(f"{g}_{train}.json"))
        for k in range(5):
            for variant, params, extra in (("ours", fit, []), ("lsystem", v7, ["--lsystem-only"])):
                out = NEW / variant / f"{g}_{k}"
                if out.exists():
                    continue
                subprocess.run([sys.executable, "-m", "phenoparse.g24_generator", train, "--genotype", g, "--params", str(params),
                                "--seed", str(2001 + k), "--span", "36", "--out", str(out), *extra],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(g, "done", flush=True)


def population() -> dict:
    real = {p.split("-")[2]: g28.load(g27.real_folders(p)) for p in HELD}
    repl = {p.split("-")[2]: g28.load(g27.real_folders(p)) for p in TRAIN}
    sc = g28.scales(list(real.values()) + list(repl.values()))
    load_dir = lambda d: g28.load([(float(f.name[4:]), f) for f in sorted(d.glob("day_*"))])
    out = {}
    for variant in ("ours", "lsystem"):
        gen = {g: [load_dir(NEW / variant / f"{g}_{k}") for k in range(5)] for g in real}
        pooled = g28.population(list(real.values()), [x for v in gen.values() for x in v], sc)
        within = float(np.mean([min(g28.distance(real[g], x, sc) for x in gen[g]) for g in real]))
        # one generated plant per genotype (7 vs 7), averaged over the five choices: siblings grown from one
        # seedling are each other's nearest neighbours, which inflates 1-NNA and lowers COV for 35 plants
        one = [g28.population(list(real.values()), [gen[g][k] for g in real], sc) for k in range(5)]
        out[variant] = {**pooled, "mmd_within_genotype": within,
                        "one_per_genotype": {m: float(np.mean([o[m] for o in one])) for m in ("mmd", "cov", "1nna")}}
    out["real_replicate"] = {**g28.population(list(real.values()), list(repl.values()), sc),
                             "mmd_within_genotype": float(np.mean([g28.distance(real[g], repl[g], sc) for g in real]))}
    for k, v in out.items():
        o = v.get("one_per_genotype", {"mmd": v["mmd"], "cov": v["cov"], "1nna": v["1nna"]})
        print(f"{k:15s} MMD {v['mmd']:.3f}  within genotype {v['mmd_within_genotype']:.3f}  COV {v['cov']:.2f}  1-NNA {v['1nna']:.2f}"
              f"   | one per genotype: MMD {o['mmd']:.3f}  COV {o['cov']:.2f}  1-NNA {o['1nna']:.2f}")
    return out


def main() -> None:
    stage = sys.argv[1]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if stage == "regrowth":
        res["regrowth"] = regrowth()
    elif stage == "new":
        new()
        return
    elif stage == "population":
        res["population"] = population()
    OUT.write_text(json.dumps(res, indent=1))
    print(OUT)


if __name__ == "__main__":
    main()
