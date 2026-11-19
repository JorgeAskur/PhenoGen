"""Grow new maize plants of a genotype, day by day.

    python grow.py GENOTYPE --out DIR [--seedling PLANT_OR_INDEX] [--seed S] [--count N] [--workers W]

Each plant starts from a real seedling of the genotype (its first scan) and grows over that seedling's scan days.
- --seedling: a training plant of the genotype (0, 1, 2, or its name, e.g. 85-480-B73-1), or any real plant name
  (e.g. a held-out plant, to regrow it). Default 0. With --count, plant k starts from training seedling k mod 3.
- --seed: fixes every random draw of the plant; with --count, plant k gets seed S + k. Give different genotypes
  different seeds when comparing them: a plant's draws depend only on its seed.
- Each grown plant then gets the generator's last step (scripts/genotype_refine.py): it is moved onto its genotype's
  mean curves and given the within-genotype spread real plants show. That spread is drawn from the plant folder's name
  (with --count, <GENOTYPE>_<k>). --no-refine skips the step.
Output: DIR/day_XXX.X/ per day (plant.xml, plant_seen.xml, plant.obj, tracks.json); with --count, DIR/<GENOTYPE>_<k>/.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("genotype")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seedling", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=0, help="grow N plants into DIR/<GENOTYPE>_<k>")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-refine", action="store_true", help="skip the genotype mean correction and spread")
    a = ap.parse_args()

    import os
    os.chdir(ROOT)
    import g92_final_calibration as gen                          # the generator command, as used for the dataset
    training, _ = gen.fin.split(gen.R)
    if a.genotype not in training:
        raise SystemExit(f"unknown genotype {a.genotype}; one of {', '.join(sorted(training))}")
    seedlings = training[a.genotype]

    def start(s: str) -> str:
        return seedlings[int(s)] if s.isdigit() else s

    if a.count:
        jobs = [(seedlings[k % len(seedlings)], a.seed + k, a.out / f"{a.genotype}_{k:02d}") for k in range(a.count)]
    else:
        jobs = [(start(a.seedling), a.seed, a.out)]

    def run(job) -> int:
        plant, seed, out = job
        cmd = [str(x) for x in gen.command(plant, a.genotype, seedlings, seed, out)]
        code = subprocess.run(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                              stdout=None if len(jobs) == 1 else subprocess.DEVNULL).returncode
        if code == 0 and not a.no_refine:
            import genotype_refine
            genotype_refine.refine(out, a.genotype)
        print(f"{out}: {'done' if code == 0 else f'failed (exit {code})'}", flush=True)
        return code

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        codes = list(ex.map(run, jobs))
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
