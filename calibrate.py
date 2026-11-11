"""Refit the generator's models on the training plants (replicates 1-3; replicate 4 stays held out).

    python calibrate.py STAGE [GENOTYPE ...] --real-plants DIR --raw DIR      # one stage, all or some genotypes
    python calibrate.py all --real-plants DIR --raw DIR                       # the whole chain
    python calibrate.py STAGE --dev-fold R ...                                # development fold R (1-3) held out
    python calibrate.py final-round [--workers W] ...                         # leaf emission and width round

Stages, in order: fits, models, prep, calibrate, count, genostage, breaks, spread, breakcal, photoshape, life, reach,
arc, photoleaf, generate, realism. Each resumes. The shipped models are overwritten: back up data/ first.
--real-plants: the full consolidated real plants (one descriptor per scan day); missing scan folders are copied in
once. --raw: the raw greenhouse folder (voxels and skeletons).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONSOLIDATED = ROOT / "data" / "g21_consolidated"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage")
    ap.add_argument("genotypes", nargs="*")
    ap.add_argument("--real-plants", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--dev-fold", type=int)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    env = dict(os.environ)
    if a.raw:
        env["REAL_ROOT"] = str(a.raw.resolve())
    if a.real_plants:
        new = [d for d in a.real_plants.iterdir() if d.is_dir() and not (CONSOLIDATED / d.name).exists()]
        if new:
            print(f"copying {len(new)} scan folders into the real-plant folder", flush=True)
        for d in new:
            shutil.copytree(d, CONSOLIDATED / d.name)

    if a.stage == "final-round":
        cmd = [sys.executable, "scripts/g92_final_calibration.py", "calibrate", str(a.workers)]
    elif a.dev_fold:
        cmd = [sys.executable, "scripts/g56_dev_folds.py", a.stage, str(a.dev_fold), "--method", "g70"] + a.genotypes
    else:
        cmd = [sys.executable, "scripts/g70_final.py", a.stage] + a.genotypes
    sys.exit(subprocess.call(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL))


if __name__ == "__main__":
    main()
