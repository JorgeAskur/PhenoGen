"""Tune a probabilistic count/precision selector on validation genotypes only."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch

from .geom import sample_surface
from .maize_api import get_maize
from .model import MAX_LEAVES
from .r2_smoke import prepare
from .r14_reconstruct import compare, to_hull
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r146_state_real_train import VAL_GENOTYPES, load_state_model
from .r155_spline_override_eval import build_override
from .r163_count_match_eval import joint_program
from .r169_continuous_refine import blend_program, continuous_refine
from .r187_multihypothesis_refine_eval import predict_inputs


def count_distribution(state_probability: torch.Tensor) -> np.ndarray:
    """Poisson-binomial distribution over the number of non-absent slots."""
    probability = state_probability.detach().float().cpu().numpy()
    if probability.ndim == 3:
        probability = probability[0]
    present = np.clip(1.0 - probability[:, 0], 1e-5, 1.0 - 1e-5)
    distribution = np.asarray([1.0])
    for value in present:
        following = np.zeros(len(distribution) + 1)
        following[:-1] += distribution * (1.0 - value)
        following[1:] += distribution * value
        distribution = following
    return distribution / distribution.sum()


def count_candidates(distribution: np.ndarray, radius: int = 2) -> list[int]:
    mode = int(np.argmax(distribution))
    return [value for value in range(mode - radius, mode + radius + 1)
            if 1 <= value <= min(MAX_LEAVES, len(distribution) - 1)]


def select_validation_indices(genotype: np.ndarray, stage: np.ndarray,
                              per_genotype: int) -> np.ndarray:
    selected = []
    genotype = genotype.astype(str)
    for name in VAL_GENOTYPES:
        available = np.flatnonzero(genotype == name)
        chosen = []
        for stage_id in np.unique(stage[available]):
            group = available[stage[available] == stage_id]
            if len(group):
                chosen.append(int(group[len(group) // 2]))
        remaining = [int(index) for index in available if index not in chosen]
        need = max(0, per_genotype - len(chosen))
        if need and remaining:
            take = np.linspace(0, len(remaining) - 1, min(need, len(remaining))).round().astype(int)
            chosen.extend(remaining[index] for index in np.unique(take))
        selected.extend(chosen[:per_genotype])
    return np.asarray(selected, dtype=np.int64)


def candidate_objective(candidate: dict, count_weight: float,
                        precision_weight: float) -> float:
    metric = candidate["selection"]
    return (float(metric["chamfer_mm"])
            + count_weight * float(candidate["count_nll"])
            + precision_weight * (1.0 - float(metric["accuracy_10mm"])))


def evaluate_configuration(rows: list[dict], count_weight: float,
                           precision_weight: float) -> dict:
    chosen = [min(row["candidates"], key=lambda candidate:
                  candidate_objective(candidate, count_weight, precision_weight))
              for row in rows]
    heldout = np.asarray([candidate["heldout"]["chamfer_mm"] for candidate in chosen])
    error = np.asarray([abs(candidate["count"] - row["skeleton_count"])
                        for candidate, row in zip(chosen, rows)])
    return {"count_weight": float(count_weight),
            "precision_weight": float(precision_weight),
            "heldout_chamfer_median_mm": float(np.median(heldout)),
            "heldout_chamfer_mean_mm": float(np.mean(heldout)),
            "count_mae": float(np.mean(error)),
            "count_accuracy": float(np.mean(error == 0)),
            "selected_counts": [int(candidate["count"]) for candidate in chosen]}


def tune_selector(rows: list[dict], tolerance_mm: float = .5) -> tuple[dict, list[dict]]:
    grid = [evaluate_configuration(rows, count_weight, precision_weight)
            for count_weight in (0.0, .25, .5, 1.0, 2.0, 4.0)
            for precision_weight in (0.0, 1.0, 2.0, 5.0, 10.0)]
    best_chamfer = min(item["heldout_chamfer_mean_mm"] for item in grid)
    admissible = [item for item in grid
                  if item["heldout_chamfer_mean_mm"] <= best_chamfer + tolerance_mm]
    selected = min(admissible, key=lambda item:
                   (item["count_mae"], -item["count_accuracy"],
                    item["heldout_chamfer_mean_mm"], item["count_weight"],
                    item["precision_weight"]))
    return selected, grid


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--initial", type=Path, default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--per-genotype", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=.035)
    parser.add_argument("--line-strengths", default="0.5,0.75,1")
    parser.add_argument("--reference-points", type=int, default=60_000)
    parser.add_argument("--tolerance-mm", type=float, default=.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tmp", type=Path, default=Path("_r190_count_validation_tmp"))
    parser.add_argument("--out", type=Path, default=Path("reports/r190_count_prior_validation.json"))
    args = parser.parse_args()

    with np.load(args.cache) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    indices = select_validation_indices(data["genotype"], data["stage"], args.per_genotype)
    indices = indices[:args.limit or None]
    strengths = tuple(float(value) for value in args.line_strengths.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_model = load_state_model(args.checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    args.tmp.mkdir(exist_ok=True)
    rows = []
    for item, source_index in enumerate(indices):
        folder = Path(str(data["path"][source_index]))
        skeleton = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        real_mesh = mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton)
        seed = 19000 + int(source_index)
        full = sample_surface(real_mesh, args.reference_points * 2, seed=seed + 1000)
        selection_ref = visible_reference(full, SELECT_ANGLES, args.reference_points, seed + 2000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points, seed + 3000)
        points = prepare(real_mesh, SELECT_ANGLES, seed=seed)
        initial_parameter, state_output = predict_inputs(state_model, initial, points, device)
        distribution = count_distribution(state_output["state_probability"])
        candidates = []
        height = float(np.ptp(real_mesh.vertices[:, 1]))
        for candidate_index, count in enumerate(count_candidates(distribution)):
            leaves, spacing, curves, present = joint_program(
                initial_parameter, state_output, count, 1.0, .5)
            with torch.enable_grad():
                refined = continuous_refine(
                    leaves, spacing, curves, selection_ref, height, device,
                    steps=args.steps, learning_rate=args.lr, stem_radius=stem_radius,
                    seed=seed + 4000 + candidate_index)
            rendered = []
            for strength in strengths:
                final_leaves, final_spacing, final_curves = blend_program(
                    leaves, spacing, curves, refined, strength)
                mesh = build_override(
                    maize, template, args.tmp / f"select_{item}_{count}_{strength:g}.xml",
                    args.tmp / f"select_{item}_{count}_{strength:g}.obj", final_leaves,
                    final_spacing, final_curves, height, stem_radius, present)
                metric = score(mesh, selection_ref, SELECT_ANGLES, seed)
                rendered.append((metric["chamfer_mm"], strength, mesh, metric,
                                 final_leaves, final_spacing, final_curves))
            best = min(rendered, key=lambda value: value[0])
            heldout = score(best[2], heldout_ref, HOLDOUT_ANGLES, seed)
            candidates.append({"count": int(count),
                               "count_probability": float(distribution[count]),
                               "count_nll": float(-np.log(distribution[count] + 1e-12)),
                               "strength": float(best[1]),
                               "selection": best[3], "heldout": heldout})
        row = {"source_index": int(source_index), "path": str(folder),
               "genotype": str(data["genotype"][source_index]),
               "stage": int(data["stage"][source_index]),
               "skeleton_count": len(skeleton.leaves),
               "count_mode": int(np.argmax(distribution)),
               "count_distribution": distribution.tolist(), "candidates": candidates}
        rows.append(row)
        partial = {"protocol": "validation count-prior tuning", "rows": rows}
        args.out.write_text(json.dumps(partial, indent=2))
        best_chamfer = min(candidates, key=lambda candidate:
                           candidate["selection"]["chamfer_mm"])
        print(f"{item+1}/{len(indices)} {row['genotype']:4s} stage={row['stage']} "
              f"truth={row['skeleton_count']} mode={row['count_mode']} "
              f"chamfer_count={best_chamfer['count']}", flush=True)
    selected, grid = tune_selector(rows, args.tolerance_mm)
    result = {"protocol": "B104/T234-only probabilistic count/precision selector tuning",
              "configuration": {"per_genotype": args.per_genotype, "steps": args.steps,
                                "line_strengths": strengths,
                                "reference_points": args.reference_points,
                                "tolerance_mm": args.tolerance_mm},
              "selected": selected, "grid": grid, "rows": rows}
    args.out.write_text(json.dumps(result, indent=2))
    shutil.rmtree(args.tmp, ignore_errors=True)
    print(json.dumps(selected, indent=2), flush=True)


if __name__ == "__main__":
    main()
