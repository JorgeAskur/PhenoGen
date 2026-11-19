"""Build confidence-weighted real leaf-instance centerline supervision.

R151 reduced each fitted real leaf to procedural parameters and nine spline
coefficients.  This stage retains a dense, stem-relative centerline for every
leaf so a set decoder can learn organ identity, cardinality, and placement from
the real skeleton geometry directly.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np

from .model import MAX_LEAVES
from .r140_skeleton_targets import LeafTarget, parse_procedural_skeleton
from .r145_state_aware import ABSENT
from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES


N_CENTERLINE_POINTS = 12


def resample_polyline(points: np.ndarray, count: int = N_CENTERLINE_POINTS
                      ) -> np.ndarray:
    """Arc-length resample a 3-D polyline, tolerating duplicate controls."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        raise ValueError("a leaf centerline needs at least two points")
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], segment > 1e-9])
    points = points[keep]
    if len(points) < 2:
        return np.repeat(points[:1], count, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
        np.diff(points, axis=0), axis=1))])
    samples = np.linspace(0.0, float(arc[-1]), count)
    return np.column_stack([
        np.interp(samples, arc, points[:, axis]) for axis in range(3)])


def instance_confidence(leaf: LeafTarget, stem: np.ndarray,
                        height: float) -> tuple[float, dict[str, float]]:
    """Geometry-only confidence for a fitted leaf trace.

    The fitted skeleton is already topology-filtered.  Confidence discounts
    traces whose base misses the stem or whose control polygon is locally
    jagged; it does not use the input camera views and therefore does not mark
    an occluded but valid leaf as bad supervision.
    """
    dense = resample_polyline(leaf.points, 24)
    segment_start, segment_vector = stem[:-1], np.diff(stem, axis=0)
    denominator = np.maximum(np.sum(segment_vector * segment_vector, axis=1), 1e-12)
    projection = np.sum((dense[0] - segment_start) * segment_vector, axis=1) / denominator
    closest = segment_start + np.clip(projection, 0.0, 1.0)[:, None] * segment_vector
    base_distance = float(np.min(np.linalg.norm(closest - dense[0], axis=1)))
    direction = np.diff(dense, axis=0)
    norm = np.linalg.norm(direction, axis=1)
    unit = direction / np.maximum(norm[:, None], 1e-9)
    cosine = np.sum(unit[:-1] * unit[1:], axis=1)
    smoothness = float(np.clip((np.median(cosine) + 1.0) / 2.0, 0.0, 1.0))
    relative_length = float(leaf.length / max(height, 1e-9))
    plausible = float(0.025 <= relative_length <= 1.5)
    base_score = float(np.exp(-base_distance / max(.025 * height, 1e-6)))
    confidence = float(np.clip(base_score * (.5 + .5 * smoothness) * plausible,
                               0.05, 1.0))
    return confidence, {"base_distance_fraction": base_distance / height,
                        "smoothness": smoothness,
                        "relative_length": relative_length}


def build_instances(cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    paths = cache["path"].astype(str)
    state = cache["state"]
    centerline = np.zeros((len(paths), MAX_LEAVES, N_CENTERLINE_POINTS, 3),
                          dtype=np.float32)
    confidence = np.zeros((len(paths), MAX_LEAVES), dtype=np.float32)
    base_distance = np.zeros_like(confidence)
    smoothness = np.zeros_like(confidence)
    relative_length = np.zeros_like(confidence)
    count = np.zeros(len(paths), dtype=np.int64)
    for row, path in enumerate(paths):
        skeleton = parse_procedural_skeleton(Path(path) / "skeleton_procedural.txt")
        height = max(float(np.ptp(skeleton.stem[:, 1])), 1e-6)
        stem_base = skeleton.stem[0]
        leaves = skeleton.leaves[:MAX_LEAVES]
        count[row] = len(leaves)
        for leaf_index, leaf in enumerate(leaves):
            curve = (resample_polyline(leaf.points) - stem_base) / height
            score, diagnostic = instance_confidence(leaf, skeleton.stem, height)
            centerline[row, leaf_index] = curve.astype(np.float32)
            confidence[row, leaf_index] = score
            base_distance[row, leaf_index] = diagnostic["base_distance_fraction"]
            smoothness[row, leaf_index] = diagnostic["smoothness"]
            relative_length[row, leaf_index] = diagnostic["relative_length"]
        expected = int(np.sum(state[row] != ABSENT))
        if expected != len(leaves):
            raise ValueError(f"{path}: cache has {expected} leaves, skeleton has "
                             f"{len(leaves)}")
    return {"centerline": centerline, "confidence": confidence,
            "base_distance_fraction": base_distance, "smoothness": smoothness,
            "relative_length": relative_length, "count": count,
            "path": paths, "genotype": cache["genotype"].astype(str),
            "plant": cache["plant"].astype(str), "stage": cache["stage"]}


def summarize(instances: dict[str, np.ndarray]) -> dict:
    valid = instances["confidence"] > 0
    genotype = instances["genotype"].astype(str)
    split = {
        "train": ~np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES),
        "validation": np.isin(genotype, VAL_GENOTYPES),
        "test": np.isin(genotype, TEST_GENOTYPES),
    }
    confidence = instances["confidence"][valid]
    return {
        "scans": int(len(genotype)), "leaf_instances": int(valid.sum()),
        "centerline_points_per_leaf": N_CENTERLINE_POINTS,
        "split_scans": {key: int(mask.sum()) for key, mask in split.items()},
        "count": {"mean": float(np.mean(instances["count"])),
                  "median": float(np.median(instances["count"])),
                  "min": int(np.min(instances["count"])),
                  "max": int(np.max(instances["count"]))},
        "confidence": {"mean": float(np.mean(confidence)),
                       "median": float(np.median(confidence)),
                       "p10": float(np.percentile(confidence, 10)),
                       "p90": float(np.percentile(confidence, 90))},
        "genotypes": sorted(np.unique(genotype).tolist()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path,
                        default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--out", type=Path,
                        default=Path("data/r210_real_leaf_instances.npz"))
    parser.add_argument("--report", type=Path,
                        default=Path("reports/r210_real_leaf_instances.json"))
    args = parser.parse_args()
    with np.load(args.cache) as loaded:
        cache = {key: loaded[key] for key in loaded.files}
    instances = build_instances(cache)
    report = summarize(instances)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **instances)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
