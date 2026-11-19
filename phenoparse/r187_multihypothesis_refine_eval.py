"""Multi-hypothesis continuous fitting with exact input-view selection.

R170 optimizes one count/attachment/phyllotaxy initialization.  This experiment
optimizes a compact set of alternative procedural programs with the ribbon proxy,
exact-renders only the best proxy hypotheses, and retains the existing R170 result
unless an alternative wins on the input views by a fixed margin.
"""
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
from .r146_state_real_train import load_state_model
from .r155_spline_override_eval import build_override
from .r163_count_match_eval import joint_program
from .r169_continuous_refine import blend_program, continuous_refine


def hypothesis_grid(count: int, attachment: float, phyllotaxy: float
                    ) -> list[tuple[int, float, float, str]]:
    """Return bounded alternatives around the selected R170 initialization."""
    proposals: list[tuple[int, float, float, str]] = []
    for value in (count - 1, count + 1):
        if 1 <= value <= MAX_LEAVES:
            proposals.append((value, attachment, phyllotaxy,
                              "count-1" if value < count else "count+1"))
    for value in (0.0, 0.5, 1.0):
        if abs(value - phyllotaxy) > 1e-8:
            proposals.append((count, attachment, value, f"phyllotaxy-{value:g}"))
    for value in (0.0, 1.0):
        if abs(value - attachment) > 1e-8:
            proposals.append((count, value, phyllotaxy, f"attachment-{value:g}"))
    unique = {}
    for proposal in proposals:
        unique.setdefault(proposal[:3], proposal)
    return list(unique.values())


def selected_metric(row: dict, split: str) -> dict:
    return row[split][row["selected"]]


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows),
              "accepted": int(sum(row["selected"] == "multihypothesis" for row in rows))}
    for split in ("selection", "heldout"):
        result[split] = {}
        for method in ("r170", "multihypothesis"):
            values = [row[split][method] for row in rows]
            result[split][method] = {
                "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in values])),
                "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in values])),
                "completeness_median": float(np.median(
                    [x["completeness_10mm"] for x in values])),
                "accuracy_median": float(np.median([x["accuracy_10mm"] for x in values]))}
        delta = np.asarray([row[split]["multihypothesis"]["chamfer_mm"]
                            - row[split]["r170"]["chamfer_mm"] for row in rows])
        result[split].update(wins=int(np.sum(delta < -1e-9)),
                             losses=int(np.sum(delta > 1e-9)),
                             ties=int(np.sum(np.abs(delta) <= 1e-9)),
                             mean_delta_mm=float(delta.mean()))
    return result


@torch.no_grad()
def predict_inputs(state_model, initial, points: np.ndarray, device):
    xyz = torch.from_numpy(points).unsqueeze(0).to(device)
    state_context = state_model.encode_context(xyz)
    generated = state_model.greedy_from_context(
        state_model.memory(*state_context), state_context[0], state_context[2],
        point_xyz=state_context[4])
    initial_context = initial.encode_context(xyz)
    initial_generated = initial.greedy_from_context(
        initial.memory(*initial_context), initial_context[0], initial_context[2],
        point_xyz=initial_context[4])
    return initial_generated["param"][0].float().cpu().numpy(), generated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="reports/r170_continuous_refine_eval.json")
    parser.add_argument("--seeds", default="reports/r164_azimuth_render_eval.json")
    parser.add_argument("--attachment", default="reports/r160_attachment_spline_eval.json")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--initial", type=Path, default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=.035)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--line-strengths", default="0.25,0.5,0.75,1")
    parser.add_argument("--min-gain-mm", type=float, default=.25)
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tmp", default="_r187_multihypothesis_tmp")
    parser.add_argument("--out", default="reports/r187_multihypothesis_eval.json")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    current = json.loads(Path(args.current).read_text())["rows"][:args.limit or None]
    seed_rows = {row["path"]: row for row in
                 json.loads(Path(args.seeds).read_text())["rows"]}
    attachment_rows = {row["path"]: row for row in
                       json.loads(Path(args.attachment).read_text())["rows"]}
    strengths = tuple(float(value) for value in args.line_strengths.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_model = load_state_model(args.checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    temporary = Path(args.tmp); temporary.mkdir(exist_ok=True)
    rows = []
    for index, old in enumerate(current):
        baseline_selection = selected_metric(old, "selection")
        baseline_heldout = selected_metric(old, "heldout")
        seed_row = seed_rows[old["path"]]
        attach = float(attachment_rows[old["path"]].get(
            "selected_attachment_strength", 0.0))
        count, phy = int(seed_row["selected_count"]), float(seed_row["selected_strength"])
        folder = Path(old["path"])
        skeleton = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        real_mesh = mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton)
        full = sample_surface(real_mesh, args.reference_points * 2, seed=old["seed"] + 1000)
        selection_ref = visible_reference(full, SELECT_ANGLES, args.reference_points,
                                          old["seed"] + 2000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points,
                                        old["seed"] + 3000)
        points = prepare(real_mesh, SELECT_ANGLES, seed=old["seed"])
        initial_parameter, state_output = predict_inputs(state_model, initial, points, device)
        height = float(np.ptp(real_mesh.vertices[:, 1]))

        hypotheses = []
        for hypothesis_index, (candidate_count, candidate_attach, candidate_phy,
                               label) in enumerate(hypothesis_grid(count, attach, phy)):
            leaves, spacing, curves, present = joint_program(
                initial_parameter, state_output, candidate_count, candidate_attach,
                candidate_phy)
            with torch.enable_grad():
                refined = continuous_refine(
                    leaves, spacing, curves, selection_ref, height, device,
                    steps=args.steps, learning_rate=args.lr, stem_radius=stem_radius,
                    seed=old["seed"] + 18700 + hypothesis_index)
            hypotheses.append({"label": label, "count": candidate_count,
                               "attachment": candidate_attach,
                               "phyllotaxy": candidate_phy, "leaves": leaves,
                               "spacing": spacing, "curves": curves, "present": present,
                               "refined": refined, "proxy_initial_mm": refined.proxy_initial * 1000,
                               "proxy_final_mm": refined.proxy_final * 1000})
        ranked = sorted(hypotheses, key=lambda item: item["proxy_final_mm"])
        exact_candidates = []
        for rank, hypothesis in enumerate(ranked[:max(1, args.top_k)]):
            for strength in strengths:
                leaves, spacing, curves = blend_program(
                    hypothesis["leaves"], hypothesis["spacing"], hypothesis["curves"],
                    hypothesis["refined"], strength)
                mesh = build_override(
                    maize, template, temporary / f"select_{index}_{rank}_{strength:g}.xml",
                    temporary / f"select_{index}_{rank}_{strength:g}.obj", leaves,
                    spacing, curves, height, stem_radius, hypothesis["present"])
                metric = score(mesh, selection_ref, SELECT_ANGLES, old["seed"])
                exact_candidates.append({"score": metric["chamfer_mm"],
                                         "hypothesis": hypothesis, "strength": strength,
                                         "leaves": leaves, "spacing": spacing,
                                         "curves": curves, "metrics": metric})
        best = min(exact_candidates, key=lambda item: item["score"])
        accept = baseline_selection["chamfer_mm"] - best["score"] >= args.min_gain_mm
        if accept:
            hypothesis = best["hypothesis"]
            mesh = build_override(
                maize, template, temporary / f"held_{index}.xml",
                temporary / f"held_{index}.obj", best["leaves"], best["spacing"],
                best["curves"], height, stem_radius, hypothesis["present"])
            final_selection = best["metrics"]
            final_heldout = score(mesh, heldout_ref, HOLDOUT_ANGLES, old["seed"])
            chosen = {key: hypothesis[key] for key in
                      ("label", "count", "attachment", "phyllotaxy",
                       "proxy_initial_mm", "proxy_final_mm")}
            chosen["strength"] = best["strength"]
        else:
            final_selection, final_heldout = baseline_selection, baseline_heldout
            chosen = None
        row = {key: old[key] for key in ("path", "plant", "genotype", "stage", "seed")}
        row.update(selected="multihypothesis" if accept else "r170",
                   baseline={"count": count, "attachment": attach, "phyllotaxy": phy},
                   chosen=chosen,
                   hypotheses=[{key: item[key] for key in
                                ("label", "count", "attachment", "phyllotaxy",
                                 "proxy_initial_mm", "proxy_final_mm")}
                               for item in ranked],
                   candidates=[{"label": item["hypothesis"]["label"],
                                "count": item["hypothesis"]["count"],
                                "attachment": item["hypothesis"]["attachment"],
                                "phyllotaxy": item["hypothesis"]["phyllotaxy"],
                                "strength": item["strength"], "metrics": item["metrics"]}
                               for item in exact_candidates],
                   selection={"r170": baseline_selection,
                              "multihypothesis": final_selection},
                   heldout={"r170": baseline_heldout,
                            "multihypothesis": final_heldout})
        rows.append(row)
        Path(args.out).write_text(json.dumps({"summary": summarize(rows), "rows": rows}, indent=2))
        label = chosen["label"] if chosen else "R170"
        print(f"{index+1}/{len(current)} {old['genotype']:6s} {label:16s} "
              f"select {baseline_selection['chamfer_mm']:.2f}->{final_selection['chamfer_mm']:.2f} "
              f"held {baseline_heldout['chamfer_mm']:.2f}->{final_heldout['chamfer_mm']:.2f}",
              flush=True)
    result = {
        "protocol": "alternative count/attachment/phyllotaxy seeds; proxy top-k; exact input-view selection; R170 fallback",
        "configuration": {"steps": args.steps, "lr": args.lr, "top_k": args.top_k,
                          "line_strengths": strengths, "min_gain_mm": args.min_gain_mm,
                          "reference_points": args.reference_points},
        "summary": summarize(rows), "rows": rows}
    Path(args.out).write_text(json.dumps(result, indent=2))
    if not args.keep:
        shutil.rmtree(temporary, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
