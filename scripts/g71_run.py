"""Run the frozen G70 generator (phenoparse.g70_true_leaf, unchanged) with G23's genotype-profile folder and its
base-descriptor folder pointed elsewhere: G71's mixed genotype has no profile among the collaborator's
(EvoEngine growth_share/profiles), and each G71 run writes its start descriptor to its own folder, not the shared
data/g23_growth_fit/base, where a frozen run's descriptor of the same seedling would be overwritten.

    python scripts/g71_run.py PROFILES_DIR BASE_DIR <g70_true_leaf arguments>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phenoparse import g23_growth_fit as g23  # noqa: E402

g23.PROFILES, g23.OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.argv = [sys.argv[0]] + sys.argv[3:]

from phenoparse import g70_true_leaf  # noqa: E402

g70_true_leaf.main()
