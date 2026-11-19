"""R350: leaves detected by R344's model as evidence for the duplicate merge.

Rules: ``reports/r350_protocol.md``. Each fitted leaf claims the detected
instance nearest its centreline (median of 64 centreline samples to the
instance's points), when that distance is under the merge's 5 cm. Two fitted
leaves claiming the same instance form a candidate pair. The merge's own
acceptance check then decides, unchanged. Leaves that claim no instance are
never candidates, so leaves the detector did not see are kept.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .r342_duplicate_merge import MERGE_DISTANCE_M, duplicate_pairs


def claims(program: dict, instances: list[np.ndarray],
           threshold: float = MERGE_DISTANCE_M) -> list[tuple[int, float] | None]:
    """Per fitted leaf: (instance index, median distance), or None."""
    from .r210_real_leaf_instances import resample_polyline
    from .r303_leaf_correspondence import fitted_leaves
    trees = [cKDTree(points) for points in instances if len(points)]
    index = [k for k, points in enumerate(instances) if len(points)]
    out = []
    for line in fitted_leaves(program):
        samples = resample_polyline(line, 64)
        if not trees:
            out.append(None)
            continue
        distance = [float(np.median(tree.query(samples)[0])) for tree in trees]
        best = int(np.argmin(distance))
        out.append((index[best], distance[best]) if distance[best] < threshold else None)
    return out


def instance_pairs(program: dict, instances: list[np.ndarray],
                   threshold: float = MERGE_DISTANCE_M) -> list[tuple[float, int, int]]:
    """Pairs of fitted leaves claiming the same instance, closest claims first."""
    claimed = claims(program, instances, threshold)
    pairs = []
    for i in range(len(claimed)):
        for k in range(i + 1, len(claimed)):
            if claimed[i] and claimed[k] and claimed[i][0] == claimed[k][0]:
                pairs.append((max(claimed[i][1], claimed[k][1]), i, k))
    return sorted(pairs)


def pair_finder(instances: list[np.ndarray], union: bool = True):
    """The merge's pairing: centreline pairs plus instance pairs (I-union), or instance pairs only."""
    def find(program: dict) -> list[tuple[float, int, int]]:
        pairs = instance_pairs(program, instances)
        if union:
            seen = {(a, b) for _, a, b in pairs}
            pairs += [p for p in duplicate_pairs(program) if (p[1], p[2]) not in seen]
        return sorted(pairs)
    return find


_MODEL = None


def detect(points: np.ndarray, seed: int) -> list[np.ndarray]:
    """R344's frozen model and settings on one selection-view cloud."""
    global _MODEL
    from .r344_learned_baseline import frozen_settings, load_model, predict_points
    if _MODEL is None:
        _MODEL = (frozen_settings(), load_model())
    chosen, model = _MODEL
    return predict_points(model, points, seed, chosen)


def load_instances(path: Path) -> list[np.ndarray]:
    saved = np.load(path)
    return [saved["points"][saved["owner"] == k] for k in np.unique(saved["owner"])]


def save_instances(path: Path, leaves: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points=np.concatenate(leaves) if leaves else np.zeros((0, 3)),
                        owner=np.repeat(np.arange(len(leaves)), [len(l) for l in leaves]))
