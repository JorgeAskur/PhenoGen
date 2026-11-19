"""Locked external evaluation on the ten diverse 2021 JN point clouds."""
from __future__ import annotations

import argparse
import json
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from .g11_multiview import visible_from
from .g12_viewsweep import pick_angles
from .model import MAX_LEAVES, blind_model_from_config
from .precompute import MEAN, N_POINTS
from .r2_smoke import VOXEL
from .r80_fine_refine import FineObjective, decode_count, raw_prediction
from .r81_amortized_refine import feature_vector
from .r86_count_proposals import wide_count_hypotheses
from .r88_stage_gated import (STAGE_TO_ID, ensemble_predict, metric,
                              summarize)


def load_ply_points(path: str | Path) -> np.ndarray:
    import trimesh

    cloud = trimesh.load(Path(path), process=False)
    points = np.asarray(cloud.vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < N_POINTS:
        raise ValueError(f"invalid point cloud {path}: {points.shape}")
    return points


def to_training_points(points: np.ndarray, stem_band: float = 0.2) -> np.ndarray:
    """Convert a Z-up metric cloud to the centred Y-up model convention."""
    q = np.asarray(points, dtype=np.float64)[:, [0, 2, 1]].copy()
    q[:, 1] -= q[:, 1].min()
    low = q[q[:, 1] <= stem_band * max(q[:, 1].max(), 1e-6)]
    centre = np.median((low if len(low) > 20 else q)[:, [0, 2]], axis=0)
    q[:, 0] -= centre[0]
    q[:, 2] -= centre[1]
    return q


def prepare_point_cloud(points: np.ndarray, angles: list[float], seed: int,
                        n_points: int = N_POINTS) -> np.ndarray:
    """Apply the frozen three-view visibility, voxel, and sampling policy."""
    seen = np.zeros(len(points), dtype=bool)
    for angle in angles:
        seen |= visible_from(points, angle)
    visible = points[seen]
    if len(visible) < n_points // 4:
        raise ValueError("too few visible points")
    key = np.floor(visible / VOXEL).astype(np.int64)
    _, index = np.unique(key, axis=0, return_index=True)
    visible = visible[np.sort(index)]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(visible), n_points, replace=len(visible) < n_points)
    return visible[pick].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/r91_external_manifest.json")
    ap.add_argument("--ckpt", default="checkpoints/v6_full_seed0.pt")
    ap.add_argument("--residual", default="checkpoints/r88_stage_gated.pt")
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--out", default="reports/r91_external_evaluation.json")
    ap.add_argument("--tmp", default="_r91_external_tmp")
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--reference-points", type=int, default=150_000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base_ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    base = blind_model_from_config(base_ckpt.get("config", {})).to(dev)
    base.load_state_dict(base_ckpt["state_dict"])
    base.twist_prior = MEAN["leafTwist"]
    base.eval()

    learned = torch.load(args.residual, map_location="cpu", weights_only=False)
    states = learned["states"]
    norm = {"mu": np.asarray(learned["mu"]), "sd": np.asarray(learned["sd"]),
            "shrinkage": float(learned.get("shrinkage", 1.0))}
    angles = pick_angles(args.views)

    from .maize_api import get_maize
    maize, template = get_maize()(), ET.parse(args.template)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.resume and out.exists():
        rows = json.loads(out.read_text()).get("rows", [])
    done = {row["path"] for row in rows}

    for i, record in enumerate(manifest):
        if record["path"] in done:
            continue
        started = time.time()
        full = to_training_points(load_ply_points(record["path"]))
        height = float(np.ptp(full[:, 1]))
        rng = np.random.default_rng(record["seed"] + 10_000)
        index = rng.choice(len(full), min(args.reference_points, len(full)), replace=False)
        reference = full[index]
        points = prepare_point_cloud(full, angles, record["seed"])
        param, logits, _ = raw_prediction(base, points, dev)
        argmax = int(np.clip(np.argmax(logits), 1, MAX_LEAVES))
        proposals = wide_count_hypotheses(logits, MAX_LEAVES, compact=True)
        scored = []
        for count, probability, source in proposals:
            leaves, spacing = decode_count(param, count, MEAN["leafTwist"])
            objective = FineObjective(
                reference, maize, template, tmp, f"c_{i}_{count}", height,
                angles, leaves, spacing, seed=record["seed"])
            score, values = objective(np.zeros(11))
            scored.append((score, values, count, leaves, spacing, source, probability))

        arg = next(item for item in scored if item[2] == argmax)
        top3 = min(scored[:3], key=lambda item: item[0])
        wide = min(scored, key=lambda item: item[0])
        features, _ = feature_vector(points, param, logits, wide[2])
        theta, uncertainty = ensemble_predict(
            states, features, STAGE_TO_ID[record["stage"]], norm, dev)
        objective = FineObjective(
            reference, maize, template, tmp, f"n_{i}", height, angles,
            wide[3], wide[4], seed=record["seed"])
        neural_score, neural_values = objective(theta)
        wide_metric = metric(wide[0], wide[1], wide[2])
        neural_metric = metric(neural_score, neural_values, wide[2])
        safe = neural_metric if neural_score < wide[0] else wide_metric
        row = dict(record, height_m=height,
                   argmax=metric(arg[0], arg[1], arg[2]),
                   top3=metric(top3[0], top3[1], top3[2]),
                   wide=wide_metric, wide_source=wide[5], neural=neural_metric,
                   safeguarded=dict(safe), safeguard_accepted=neural_score < wide[0],
                   theta={name: float(value) for name, value in zip(
                       learned["parameter_names"], theta)},
                   uncertainty={name: float(value) for name, value in zip(
                       learned["parameter_names"], uncertainty)},
                   minutes=(time.time() - started) / 60.0)
        rows.append(row)
        payload = {"config": vars(args), "locked_external_test": True,
                   "summary": summarize(rows), "rows": rows}
        out.write_text(json.dumps(payload, indent=2))
        print(f"{i+1}/{len(manifest)} {record['genotype']} h={height:.2f}m "
              f"arg {arg[0]:.2f} top3 {top3[0]:.2f} wide {wide[0]:.2f} "
              f"net {neural_score:.2f} safe {safe['chamfer_mm']:.2f}", flush=True)

    result = {"config": vars(args), "locked_external_test": True,
              "summary": summarize(rows), "rows": rows}
    out.write_text(json.dumps(result, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
