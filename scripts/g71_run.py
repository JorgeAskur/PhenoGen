"""Run the frozen G70 generator (phenoparse.g70_true_leaf, unchanged) with G23's genotype-profile folder and its
base-descriptor folder pointed elsewhere: G71's mixed genotype has no profile among the collaborator's
(EvoEngine growth_share/profiles), and each G71 run writes its start descriptor to its own folder, not the shared
data/g23_growth_fit/base, where a frozen run's descriptor of the same seedling would be overwritten.

    python scripts/g71_run.py PROFILES_DIR BASE_DIR <g70_true_leaf arguments>
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phenoparse import g23_growth_fit as g23  # noqa: E402

g23.PROFILES, g23.OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.argv = [sys.argv[0]] + sys.argv[3:]

from phenoparse import g70_true_leaf  # noqa: E402

# paired leaf shapes (G71_PAIRED="A,B,t"): G70 picks a leaf's photo sample by a draw u that depends on the plant, the
# seed and the leaf only; here the leaf picks with that u in A's samples and in B's, and grows into the blend of the
# two, (1 - t) a + t b of the length ratio and every shape key. Each leaf then morphs continuously from its A shape to
# its B shape; t = 0 is exactly A's pick and t = 1 exactly B's.
if os.environ.get("G71_PAIRED"):
    A, B, t = os.environ["G71_PAIRED"].split(",")
    t = float(t)
    photo = json.loads(Path(sys.argv[sys.argv.index("--photo") + 1]).read_text())
    original_pick = g70_true_leaf.pick

    def pick(samples, rank, u, tol=g70_true_leaf.RANK_TOL):
        a, b = original_pick(photo.get(A, []), rank, u, tol), original_pick(photo.get(B, []), rank, u, tol)
        if a is None or b is None:
            return a if b is None else b
        return {**a, **{k: (1 - t) * a[k] + t * b[k] for k in ("ratio",) + g70_true_leaf.KEYS}}

    g70_true_leaf.pick = pick

if os.environ.get("G71_KEYED"):         # G72: leaf-keyed draws in the growth step (a morph, not the frozen generator)
    sys.path.insert(0, str(ROOT / "scripts"))
    import g72_keyed_rng
    g72_keyed_rng.install()

g70_true_leaf.main()
