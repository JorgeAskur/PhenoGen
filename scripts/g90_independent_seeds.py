"""G90: new plants with independent seeds per genotype, and generator v3.3 (v3.2 + G89's height spread).

Why (2026-11-03): a plant's draws depend only on its seed (G31 stream 31, G51 stream 5101), and the frozen protocol
grows new plant k of EVERY genotype with seed 3001 + k. So all 20 genotypes share one sample of 20 draws, and its
luck is everyone's: over seeds 3001-3020 the height draw has SD 0.67 (expected 1), the leaf-length draw 1.27, the
droop draw mean -0.39. That biases every genotype's generated spread the same way (height a third too narrow,
leaf length too wide). Sharing seeds is right for genotype strips and designed genotypes (one plant's randomness,
genotype changed); for a genotype's distribution each genotype needs its own draws.

- seeds: new plant k of the genotype with index gi (sorted names) gets seed SEED0 + 100 gi + k;
- v3.2i: v3.2 (G86 spreads, frozen model) with these seeds, to separate the seed effect from v3.3's;
- v3.3: v3.2 + G52 height_sd 0.111 -> 0.134 (data/generator_v33/model.json, fitted on the training plants'
  per-day height spread by scripts/g89_timing_fit.py, which also found no need for a timing shift), with these
  seeds; and its regrowth (each held-out plant, seeds 0-4, the frozen protocol).
Generator code unchanged (the frozen G70 module); only --variation and --model differ.

    python scripts/g90_independent_seeds.py [N]      # resumes; N workers
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g83_spread_sweep as g83  # noqa: E402

fin, h, R = g83.fin, g83.h, g83.R
OUT = ROOT / "data" / "g90_independent"
VARIATION = ROOT / "data" / "generator_v32" / "variation.json"
MODEL_V33 = ROOT / "data" / "generator_v33" / "model.json"
SEED0 = 20000
N_NEW = 20


def seed(gi: int, k: int) -> int:
    return SEED0 + 100 * gi + k


def job(start, g, training, s, out, model: Path):
    cmd = g83.command(start, g, training, s, out, VARIATION)
    cmd[cmd.index("--model") + 1] = model
    return cmd, out


def run(j) -> None:
    import subprocess
    cmd, out = j
    for attempt in range(2):                          # the growth model's evaluator can fail to start under load
        if (out / "generation.json").exists():
            return
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "run.log", "w") as log:
            code = subprocess.run([str(x) for x in cmd], stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL).returncode
        print(f"{out.parent.name}/{out.name}: exit {code}", flush=True)
        if code == 0:
            return


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    training, held = fin.split(R)
    G = sorted(training)
    jobs = []
    for name, model in (("v33", MODEL_V33), ("v32i", h.model_file(R))):
        for gi, g in enumerate(G):
            ts = training[g]
            for k in range(N_NEW):
                jobs.append(job(ts[k % len(ts)], g, ts, seed(gi, k), OUT / name / "new" / f"{g}_{k:02d}", model))
        if name == "v33":
            jobs += [job(p, g, training[g], s, OUT / name / "regrow" / f"{p}_s{s}", model)
                     for g, p in sorted(held.items()) for s in h.SEEDS]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, jobs))
    for name in ("v33", "v32i"):
        n = sum(1 for d in (OUT / name / "new").glob("*_*") if (d / "generation.json").exists())
        print(name, "new", n, flush=True)


if __name__ == "__main__":
    main()
