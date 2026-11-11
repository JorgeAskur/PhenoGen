"""Grow plants between two genotypes: each fitted genotype entry is blended at mixes t = 0, 0.25, 0.5, 0.75 and 1.

    python blend_genotypes.py run A B        # e.g. B73 CML247: two strips of plants (each genotype's first seedling)
    python blend_genotypes.py check A B      # t = 0 and t = 1 reproduce the plain genotypes byte for byte
    python blend_genotypes.py summary A B    # traits along each strip

Numbers are blended linearly; height curves on a daily grid; measured samples through their quantiles; photo leaf
shapes as a mixture.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("run", "check", "summary"):
        raise SystemExit(__doc__)
    os.chdir(ROOT)
    sys.exit(subprocess.call([sys.executable, "scripts/g71_genotype_interp.py"] + sys.argv[1:], stdin=subprocess.DEVNULL))
