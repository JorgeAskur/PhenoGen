"""Render-supervised leaf-count proposals on top of R160 native splines."""
from __future__ import annotations

import argparse
import copy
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
from .precompute import MEAN, SIGMA
from .r2_smoke import prepare
from .r14_reconstruct import compare, to_hull
from .r80_fine_refine import decode_count
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r115_phyllotaxy import regularize_azimuths
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r146_state_real_train import load_state_model
from .r155_spline_override_eval import build_override


def candidate_counts(r99_count: int, state_count: int) -> list[int]:
    """Compact count set around the state estimate plus a conservative midpoint."""
    midpoint = int(round((r99_count + state_count) / 2))
    values = [state_count - 1, state_count, state_count + 1, midpoint]
    return [value for value in dict.fromkeys(values)
            if 1 <= value <= MAX_LEAVES and value != r99_count]


def joint_program(initial_parameter: np.ndarray, state_output: dict, count: int,
                  attachment_strength: float,
                  phyllotaxy_strength: float = .25) -> tuple[list[dict], np.ndarray,
                                                              np.ndarray, np.ndarray]:
    leaves, spacing = decode_count(initial_parameter, count, MEAN["leafTwist"])
    curve_parameter = state_output["param"][0, :count].float().cpu().numpy()
    curves = state_output["curve"][0, :count].float().cpu().numpy()
    states = state_output["state"][0, :count].cpu().numpy()
    present = states != 0
    for index in np.flatnonzero(present):
        leaves[index]["leafLength"] = float(np.clip(
            curve_parameter[index, 0] * SIGMA["leafLength"] + MEAN["leafLength"],
            .05, 1.3))
        leaves[index]["leafAngle"] = float(np.clip(
            curve_parameter[index, 2] * SIGMA["leafAngle"] + MEAN["leafAngle"],
            -10., 100.))
    leaves, _ = regularize_azimuths(leaves, phyllotaxy_strength)
    if attachment_strength > 0:
        base_height = np.cumsum(spacing)
        target_height = np.maximum(
            curve_parameter[:, 8] * SIGMA["insertionHeight"]
            + MEAN["insertionHeight"], 0.)
        revised = base_height.copy()
        revised[present] = ((1. - attachment_strength) * base_height[present]
                            + attachment_strength * target_height[present])
        revised = np.maximum.accumulate(revised + np.arange(count) * .002)
        spacing = np.maximum(np.diff(np.concatenate([[0.], revised])), .005)
    return leaves, spacing, curves, present


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


def summarize(rows):
    result = {"n": len(rows),
              "selected_count_change": int(sum(r["selected"] == "count_matched"
                                                 for r in rows))}
    for split in ("selection", "heldout"):
        result[split] = {}
        for method in ("current", "count_matched"):
            values = [row[split][method] for row in rows]
            result[split][method] = {
                "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in values])),
                "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in values])),
                "completeness_median": float(np.median(
                    [x["completeness_10mm"] for x in values])),
                "accuracy_median": float(np.median([x["accuracy_10mm"] for x in values])),
            }
        delta = np.asarray([row[split]["count_matched"]["chamfer_mm"]
                            - row[split]["current"]["chamfer_mm"] for row in rows])
        result[split].update(wins=int(np.sum(delta < -1e-9)),
                             losses=int(np.sum(delta > 1e-9)),
                             ties=int(np.sum(np.abs(delta) <= 1e-9)),
                             mean_delta_mm=float(delta.mean()))
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="reports/r160_attachment_spline_eval.json")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--out", default="reports/r163_count_match_eval.json")
    parser.add_argument("--tmp", default="_r163_count_tmp")
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    rows0 = json.loads(Path(args.current).read_text())["rows"][:args.limit or None]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_model = load_state_model(args.checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    temporary = Path(args.tmp); temporary.mkdir(exist_ok=True)
    rows = []

    for index, old in enumerate(rows0):
        folder = Path(old["path"])
        skeleton = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        real_mesh = mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton)
        full = sample_surface(real_mesh, args.reference_points * 2, seed=old["seed"] + 1000)
        selection_ref = visible_reference(full, SELECT_ANGLES, args.reference_points,
                                          old["seed"] + 2000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points,
                                        old["seed"] + 3000)
        points = prepare(real_mesh, SELECT_ANGLES, seed=old["seed"])
        xyz = torch.from_numpy(points).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            state_context = state_model.encode_context(xyz)
            generated = state_model.greedy_from_context(
                state_model.memory(*state_context), state_context[0], state_context[2],
                point_xyz=state_context[4])
            initial_context = initial.encode_context(xyz)
            initial_generated = initial.greedy_from_context(
                initial.memory(*initial_context), initial_context[0], initial_context[2],
                point_xyz=initial_context[4])
        initial_parameter = initial_generated["param"][0].float().cpu().numpy()
        r99_count = int(old["predicted_count"])
        state_count = int(np.clip(generated["state_count"][0].item(), 1, MAX_LEAVES))
        attachment = float(old.get("selected_attachment_strength", 0.))
        height = float(np.ptp(real_mesh.vertices[:, 1]))
        candidates = []
        for count in candidate_counts(r99_count, state_count):
            leaves, spacing, curves, present = joint_program(
                initial_parameter, generated, count, attachment)
            mesh = build_override(
                maize, template, temporary / f"select_{index}_{count}.xml",
                temporary / f"select_{index}_{count}.obj", leaves, spacing, curves,
                height, stem_radius, present)
            metric = score(mesh, selection_ref, SELECT_ANGLES, old["seed"])
            candidates.append((metric["chamfer_mm"], count, leaves, spacing,
                               curves, present, metric))
        best = min(candidates, key=lambda x: x[0])
        use_count = best[0] < old["selection"]["safeguarded"]["chamfer_mm"]
        if use_count:
            held_mesh = build_override(
                maize, template, temporary / f"held_{index}_{best[1]}.xml",
                temporary / f"held_{index}_{best[1]}.obj", best[2], best[3], best[4],
                height, stem_radius, best[5])
            held = score(held_mesh, heldout_ref, HOLDOUT_ANGLES, old["seed"])
            selection, selected_count = best[6], best[1]
        else:
            selection = old["selection"]["safeguarded"]
            held = old["heldout"]["safeguarded"]
            selected_count = r99_count
        row = {key: old[key] for key in ("path", "plant", "genotype", "stage", "seed")}
        row.update(r99_count=r99_count, state_count=state_count,
                   selected_count=selected_count,
                   skeleton_count=len(skeleton.leaves),
                   selected="count_matched" if use_count else "current",
                   selection={"current": old["selection"]["safeguarded"],
                              "count_matched": selection},
                   heldout={"current": old["heldout"]["safeguarded"],
                            "count_matched": held},
                   candidates=[{"count": item[1], "metrics": item[6]}
                               for item in candidates])
        rows.append(row)
        Path(args.out).write_text(json.dumps({"summary": summarize(rows), "rows": rows}, indent=2))
        print(f"{index+1}/{len(rows0)} {old['genotype']:6s} counts "
              f"{r99_count}/{state_count}/{len(skeleton.leaves)} -> {selected_count} "
              f"select {old['selection']['safeguarded']['chamfer_mm']:.2f}->{selection['chamfer_mm']:.2f} "
              f"held {old['heldout']['safeguarded']['chamfer_mm']:.2f}->{held['chamfer_mm']:.2f} "
              f"{row['selected']}", flush=True)

    result = {"protocol": "R160 plus state-count proposals selected on input views",
              "summary": summarize(rows), "rows": rows}
    Path(args.out).write_text(json.dumps(result, indent=2))
    if not args.keep:
        shutil.rmtree(temporary, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
