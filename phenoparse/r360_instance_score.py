"""R360: detected leaf instances inside the fit's decisions.

R359 placed the fit's leaves on R358 v4's detected leaves, but every later
decision (count candidate and blend strength, each refinement pass, each
leaf birth) still keeps whatever lowers the selection-view coverage Chamfer.
That score rewards covering points, not drawing the right leaves: picking the
best of three seeds by it gives 322 matched leaves against a 326 mean, and
agreement with the detected leaves gives 333 (R359 seed study). Balanced
refinement passes are accepted on only about half the reviewed scans.

Two changes, both off by default:

* **instance groups** (``r195.assign_observations``): each leaf matched one to
  one to a detected instance fits that instance's points in the balanced and
  whorl refinement, instead of the points nearest to it;
* **instance score** (this module): every exact render is also scored against
  the detected instances the way the evaluation scores against reviewed
  leaves. Each rendered leaf (sampled from its own OBJ group) and each
  instance is matched one to one by the median instance-point distance,
  capped at 75 mm. The score is the mean over instances and leaves of their
  matched distance, the cap for any left unmatched (so 0 to 75 mm). The fit's
  decisions use coverage Chamfer + ``beta`` x this score; the program is saved
  with its coverage Chamfer alone, so the merge's reproduction check still
  holds.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

CAP_M = .075
LEAF_SAMPLES = 800


def correspondence_mm(leaves: list[np.ndarray], instances: list[np.ndarray],
                      cap: float = CAP_M) -> tuple[float, int]:
    """Mean matched distance over instances and leaves (unmatched: the cap), in mm.

    Returns the score and the number of matched pairs.
    """
    n_leaf, n_inst = len(leaves), len(instances)
    if not n_leaf and not n_inst:
        return 0., 0
    if not n_leaf or not n_inst:
        return 1000 * cap, 0
    distance = np.empty((n_leaf, n_inst))
    for i, leaf in enumerate(leaves):
        tree = cKDTree(leaf)
        for j, inst in enumerate(instances):
            distance[i, j] = np.median(tree.query(inst)[0])
    clipped = np.minimum(distance, cap)
    rows, cols = linear_sum_assignment(clipped)
    pairs = [(i, j) for i, j in zip(rows, cols) if distance[i, j] < cap]
    matched = sum(clipped[i, j] for i, j in pairs)
    unmatched = (n_leaf - len(pairs)) + (n_inst - len(pairs))
    return 1000 * (2 * matched + cap * unmatched) / (n_leaf + n_inst), len(pairs)


def rendered_leaves(obj: Path, seed: int, samples: int = LEAF_SAMPLES) -> list[np.ndarray]:
    from .r341_maizefield3d_exact_score import exact_leaf_points
    return exact_leaf_points(Path(obj), seed, n_per_leaf=samples)


def instance_score(obj: Path, instances: list[np.ndarray], seed: int) -> tuple[float, int]:
    """Score one exact render against the detected instances in the fit's own frame.

    No floor shift: ``r313_coverage.coverage`` moves each cloud onto its own
    floor, so a render whose low leaf droops below the scan floor is raised by
    that much (up to 14 cm on 5 of the 36 reviewed n5 fits). No yaw: the
    leaves are placed on the instances' azimuths, so the fit's frame is the
    instances' frame; the coverage yaw can be alternate phyllotaxy's mirror
    (210 deg on scan 595, which the yaw guard rejects).
    """
    return correspondence_mm(rendered_leaves(obj, seed), instances)


class InstanceObjective:
    """Wraps a selection scorer: chamfer_mm becomes coverage + beta x instance score."""

    def __init__(self, base_select, beta: float):
        self.base, self.beta = base_select, beta
        self.reference, self.instances = None, []

    def set_scan(self, reference: np.ndarray, owner: np.ndarray) -> None:
        self.reference = reference
        self.instances = [np.asarray(reference)[owner == k]
                          for k in np.unique(owner[owner >= 0])]

    def __call__(self, mesh, ref, angles, seed):
        metric = self.base(mesh, ref, angles, seed)
        obj = getattr(mesh, "source_obj", None)
        if self.beta <= 0 or ref is not self.reference or obj is None:
            return metric
        score, pairs = instance_score(obj, self.instances, seed)
        return {**metric, "coverage_chamfer_mm": metric["chamfer_mm"],
                "instance_mm": score, "instance_pairs": pairs,
                "instances": len(self.instances),
                "chamfer_mm": metric["chamfer_mm"] + self.beta * score}


def coverage_only(metric: dict | None) -> dict | None:
    """The metric as saved with a program: chamfer_mm is the coverage Chamfer."""
    if not metric or "coverage_chamfer_mm" not in metric:
        return metric
    return {**metric, "objective_mm": metric["chamfer_mm"],
            "chamfer_mm": metric["coverage_chamfer_mm"]}


def instance_pair_finder(selection: np.ndarray, seed: int):
    """vmerge (R360): the merge's candidate pairs plus every leaf lying on no
    R358 v4 instance of ``selection`` (detected with sampling seed ``seed``, as
    the fit did). The merge's coverage check still decides each removal."""
    from .r342_duplicate_merge import duplicate_pairs
    from .r350_instance_merge import claims
    from .r359_instance_guide import detect_owner
    selection = np.asarray(selection, float)
    owner = detect_owner(selection, seed, "r358")
    instances = [selection[owner == k] for k in np.unique(owner[owner >= 0])]

    def finder(program: dict) -> list[tuple[float, int, int]]:
        unclaimed = [(1., i, i) for i, c in enumerate(claims(program, instances)) if c is None]
        return sorted(duplicate_pairs(program) + unclaimed)
    return finder
