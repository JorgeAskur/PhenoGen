"""G83: how much plant-to-plant spread is missing, and can the generator reach the real outliers?

G81 found the generated 10-90% band covers 41% of the held-out real plant-days (80% expected), with real days below or
above every generated plant 40% of the time (10% expected). Here the frozen G70 generator (unchanged) grows the same
20 new plants per genotype as data/g70_final/baselines/new/ours (seedling k mod 3, seed 3001 + k), with G31's
per-plant draws scaled by K (the variation file's "draw" spreads times K; every other input is the final run's).
K = 1 is the frozen run itself. This is an analysis, not a new generator: nothing is chosen on the held-out plants.

    python scripts/g83_spread_sweep.py gen [N]       # data/g83_spread/k<K>/<genotype>_<kk> (resumes; N workers)
    python scripts/g83_spread_sweep.py score         # reports/g83_spread_sweep.{json,md}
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
import g70_final as fin  # noqa: E402

h = fin.h
h.METHOD = "g70"
R = fin.FOLD
PY = sys.executable
OUT = ROOT / "data" / "g83_spread"
FROZEN = ROOT / "data" / "g70_final" / "baselines" / "new" / "ours"
KS = [1.5, 2., 3.]
N_NEW = 20
REPORT = ROOT / "reports" / "g83_spread_sweep"


def variation(k: float) -> Path:
    path = OUT / f"variation_k{k:g}.json"
    if not path.exists():
        v = json.loads(Path(h.VARIATION).read_text())
        for s in v["spread"].values():
            s["draw"] = float(s["draw"]) * k
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(v))
    return path


def command(start: str, g: str, training: list[str], seed: int, out: Path, var: Path) -> list:
    d = h.d(R)
    return [PY, "-m", h.MODULES["g70"], start, "--breaks", d / "g63.json", "--spread", d / "g62.json",
            "--shape", d / "g64.json", "--life", d / "g66.json", "--hang", d / "g69.json", "--photo", d / "g70.json",
            "--genotype", g, "--params", h.fit_path(R, g, training), "--seed", seed, "--out", out,
            "--model", h.model_file(R), "--variation", var, "--posture", d / "g25.json",
            "--development", d / "g26.json"]


def run(job) -> None:
    start, g, training, seed, out, var = job
    if (out / "generation.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run.log", "w") as log:
        code = subprocess.run([str(x) for x in command(start, g, training, seed, out, var)], stdout=log,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    print(f"{out.parent.name}/{out.name}: exit {code}", flush=True)


def gen(n: int) -> None:
    training, _ = fin.split(R)
    jobs = []
    for k in KS:
        var = variation(k)
        for g, ts in sorted(training.items()):
            for i in range(N_NEW):
                jobs.append((ts[i % len(ts)], g, ts, 3001 + i, OUT / f"k{k:g}" / f"{g}_{i:02d}", var))
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(run, jobs))
    print("gen done", flush=True)


def folders(d: Path) -> dict:
    return dict([(1., FROZEN)] + [(k, d / f"k{k:g}") for k in KS])


def score() -> None:
    import g80_genotype_level as g80
    import g81_trait_bands as g81
    from itertools import combinations
    import g70_final_benchmark  # noqa: F401  (reads plant_seen.xml where a generated day has one)
    from phenoparse import g27_evaluate as g27, g28_benchmark as g28
    data = g80.load()
    training, held = data["training"], data["held"]
    G = sorted(held)
    real = {p: g81.grid(s) for p, s in data["real"].items()}
    real_seq = {p: g28.load(g27.real_folders(p)) for p in data["real"]}
    sc = g28.scales(list(real_seq.values()))
    sib_real = [g28.distance(real_seq[a], real_seq[b], sc) for g in G for a, b in combinations(training[g] + [held[g]], 2)]
    nov_real = [min(g28.distance(real_seq[held[g]], real_seq[q], sc) for q in training[g]) for g in G]
    out = {"real": {"variety": float(np.mean(sib_real)), "novelty": float(np.mean(nov_real))}}
    seen = lambda f: [(float(x.name[4:]), x) for x in sorted(f.glob("day_*"))]
    for k, base in folders(OUT).items():
        dirs = {g: [base / f"{g}_{i:02d}" for i in range(N_NEW) if (base / f"{g}_{i:02d}" / "generation.json").exists()]
                for g in G}
        if min(map(len, dirs.values())) < N_NEW:
            print(f"k{k:g}: incomplete", {g: len(v) for g, v in dirs.items() if len(v) < N_NEW})
            continue
        new = {g: np.stack([g81.grid(g80.read(seen(d))) for d in dirs[g]]) for g in G}
        b = {g: g81.bands(new[g]) for g in G}
        cov = g81.boot([g81.score(real[held[g]], b[g]) for g in G])
        cov_train = g81.boot([{key: np.nanmean([g81.score(real[p], b[g])[key] for p in training[g]], axis=0)
                               for key in ("inside", "below", "above")} for g in G], 1)
        seqs = {g: [g28.load(g80.gen_folders(d)) for d in dirs[g]] for g in G}
        variety = [g28.distance(a, c, sc) for v in seqs.values() for a, c in combinations(v, 2)]
        novelty = [min(g28.distance(x, real_seq[q], sc) for q in training[g]) for g, v in seqs.items() for x in v]
        per_g = {g: {key: float(np.nanmean(g81.score(real[held[g]], b[g])[key])) for key in ("inside", "below", "above")}
                 for g in G}
        out[f"k{k:g}"] = {"held-out": cov, "training": cov_train, "variety": float(np.mean(variety)),
                          "novelty": float(np.mean(novelty)), "per genotype": per_g}
        print(f"k{k:g}", "inside", round(cov["point"]["inside"]["all"]["all traits"], 3), "variety",
              round(out[f"k{k:g}"]["variety"], 3), flush=True)
    REPORT.with_suffix(".json").write_text(json.dumps(out, indent=1))
    write_md(out)


def write_md(out: dict) -> None:
    import g80_genotype_level as g80
    f = lambda v: f"{100 * v:.0f}%"
    names = {k: g80.gr.TRAITS[k][0] for k in g80.TRAITS}
    cols = list(g80.TRAITS) + ["all traits"]
    ks = [k for k in out if k.startswith("k")]
    L = ["# Spread sweep: per-plant draws scaled by K (G83)", "",
         "The frozen generator with G31's per-plant spreads times K (K = 1 is the frozen run). 20 new plants per genotype "
         "from the training seedlings. Coverage of the 10–90% band (expected 80%) and share of days outside the full "
         "generated range (expected 10%), on the held-out real plants (rep 4) and the training plants. Variety = mean "
         "distance between two new plants of a genotype; novelty = a new plant's distance to its nearest training plant "
         f"(real: variety {out['real']['variety']:.2f}, novelty {out['real']['novelty']:.2f}). Descriptive: nothing is "
         "chosen on the held-out plants.", "",
         "| K | held-out inside band | held-out outside range | training inside band | training outside range | variety | novelty |",
         "|---|---|---|---|---|---|---|"]
    for k in ks:
        o = out[k]
        ho, tr = o["held-out"]["point"], o["training"]["point"]
        hc, tc = o["held-out"]["ci"], o["training"]["ci"]
        L.append(f"| {k[1:]} | {f(ho['inside']['all']['all traits'])} [{f(hc['inside']['all']['all traits'][0])}, "
                 f"{f(hc['inside']['all']['all traits'][1])}] | {f(ho['below']['all']['all traits'] + ho['above']['all']['all traits'])} | "
                 f"{f(tr['inside']['all']['all traits'])} | {f(tr['below']['all']['all traits'] + tr['above']['all']['all traits'])} | "
                 f"{o['variety']:.2f} | {o['novelty']:.2f} |")
    L.extend(["", "Held-out coverage of the band, by trait:", "", "| K | " + " | ".join(names.get(c, c) for c in cols) + " |",
              "|---" * (len(cols) + 1) + "|"])
    for k in ks:
        L.append(f"| {k[1:]} | " + " | ".join(f(out[k]["held-out"]["point"]["inside"]["all"][c]) for c in cols) + " |")
    L.extend(["", "Held-out plants outside every generated plant (below + above), by genotype:", "",
              "| genotype | " + " | ".join(f"K {k[1:]}" for k in ks) + " |", "|---" * (len(ks) + 1) + "|"])
    for g in out[ks[0]]["per genotype"]:
        L.append(f"| {g} | " + " | ".join(f(out[k]["per genotype"][g]["below"] + out[k]["per genotype"][g]["above"]) for k in ks) + " |")
    REPORT.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    stage = sys.argv[1]
    {"gen": lambda: gen(int(sys.argv[2]) if len(sys.argv) > 2 else 3), "score": score}[stage]()
