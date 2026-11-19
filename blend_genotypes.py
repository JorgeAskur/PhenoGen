"""Grow plants between two genotypes: every fitted genotype entry is blended at mixes t = 0, 0.25, 0.5, 0.75 and 1.

    python blend_genotypes.py run A B [--out DIR] [--plants N] [--workers W]   # e.g. EP1 T9
    python blend_genotypes.py check A B [--out DIR]    # t = 0 and t = 1 reproduce direct runs of A and B, file for file

- Numbers are blended linearly; height curves on a daily grid; measured samples through their quantiles. Each leaf picks
  its photo shape in A's samples and in B's with the same draw and grows into the blend of the two, so a leaf morphs
  continuously from its A shape to its B shape.
- Plant k grows from training seedling k mod 6 (A's three, then B's) with seed 3001 + k, so every mix sees the same
  seedlings and seeds. Default 12 plants per mix.
- The last step (scripts/genotype_refine.py) uses the blend of A's and B's mean corrections, (1 - t) A + t B; --no-refine
  skips it.
Output: DIR/<A>-<B>/t<t>/k<k>/day_XXX.X/ (default DIR: out/blends); the blended inputs go to data/blends/inputs/.
"""
import argparse
import filecmp
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def setup():
    os.chdir(ROOT)
    import g71_genotype_interp as g71
    import g92_final_calibration as g92
    base = g71.inputs

    def final_inputs() -> dict:            # the final generator's fitted entries, as grow.py uses them
        return {**base(), "model": g92.V34 / "model.json", "variation": g92.VARIATION, "posture": g92.V34 / "posture.json",
                "hang": g92.V34 / "hang.json"}

    g71.inputs = final_inputs
    g71.OUT = ROOT / "data" / "blends"
    return g71


def generate(g71, job) -> int:
    start, genotype, p, out, seed, env = job
    code = 0
    for _ in range(2):                          # the growth evaluator can fail to start under load: one retry
        if (out / "g70.json").exists():
            return 0
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(x) for x in g71.command(start, genotype, p, out)]
        cmd[cmd.index("--seed") + 1] = str(seed)
        with open(out / "run.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env={**os.environ, **env}).returncode
        print(f"{out}: exit {code}", flush=True)
    return code


def finish(out: Path, key: str, refine: bool) -> None:
    if refine and (out / "g70.json").exists():
        import genotype_refine
        genotype_refine.refine(out, key)


def run(A: str, B: str, out: Path, n: int, workers: int, refine: bool) -> None:
    g71 = setup()
    training, _ = g71.fin.split(g71.R)
    starts = training[A] + training[B]
    jobs = []
    for t in g71.TS:
        p = g71.build(A, B, t)
        for k in range(n):
            jobs.append((starts[k % len(starts)], g71.MIX, p, out / f"{A}-{B}" / f"t{t:.2f}" / f"k{k:02d}", 3001 + k,
                         {"G71_PAIRED": f"{A},{B},{t!r}"}, f"{A}-{B}@{t:.2f}"))

    def one(job):
        code = generate(g71, job[:6])
        finish(job[3], job[6], refine)
        return code

    with ThreadPoolExecutor(max(1, workers)) as ex:
        codes = list(ex.map(one, jobs))
    sys.exit(max(codes))


def check(A: str, B: str, out: Path, refine: bool) -> None:
    g71 = setup()
    training, _ = g71.fin.split(g71.R)
    starts = training[A] + training[B]
    bad = 0
    for g, t, k in ((A, 0., 0), (B, 1., 3)):
        mixed = out / f"{A}-{B}" / f"t{t:.2f}" / f"k{k:02d}"
        direct = out / f"{A}-{B}" / f"direct_{g}" / f"k{k:02d}"        # same folder name: same spread draws
        p = {**g71.inputs(), "params": Path(g71.h.fit_path(g71.R, g, training[g])), "profiles": g71.g23.PROFILES}
        generate(g71, (starts[k], g, p, direct, 3001 + k, {}))
        finish(direct, g, refine)
        days = sorted(d.name for d in mixed.glob("day_*"))
        diff = [] if days and days == sorted(d.name for d in direct.glob("day_*")) else ["day list"]
        for d in days if not diff else []:
            diff += [f"{d}/{f.name}" for f in sorted((mixed / d).iterdir())
                     if not filecmp.cmp(f, direct / d / f.name, shallow=False)]
        bad += bool(diff)
        print(("IDENTICAL " if not diff else "DIFFERENT ") + f"{mixed} vs {direct} ({len(days)} days) {diff[:5]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("run", "check"))
    ap.add_argument("A")
    ap.add_argument("B")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "blends")
    ap.add_argument("--plants", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-refine", action="store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    if a.command == "run":
        run(a.A, a.B, out, a.plants, a.workers, not a.no_refine)
    else:
        check(a.A, a.B, out, not a.no_refine)
