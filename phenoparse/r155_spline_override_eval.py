"""Evaluate R151 leaf curves through the generator's native spline override.

R152 moved vertices after meshing, which distorted the blade and made the curve
head look worse than it is.  This experiment writes ``useCtrlOverrides=1`` and
the predicted center/edge splines into the descriptor before regeneration.
Leaf count, scalar placement, and internode spacing remain the R99 baseline so
the comparison isolates the learned centerline representation.
"""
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
from .precompute import MEAN
from .precompute import SIGMA
from .r2_smoke import prepare
from .r14_reconstruct import compare, regenerate, to_hull
from .r25_place_eval import build
from .r80_fine_refine import decode_count
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r115_phyllotaxy import regularize_azimuths
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r146_state_real_train import load_state_model


N_CTRL = 8


def _set_spline(leaf: ET.Element, name: str, points: np.ndarray) -> None:
    """Replace one descriptor spline with the engine's attribute payload."""
    for old in leaf.findall(name):
        leaf.remove(old)
    element = ET.SubElement(leaf, name, count=str(len(points)))
    for index, point in enumerate(points):
        for axis, value in zip("xyz", point):
            element.set(f"p{index}{axis}", f"{float(value):.8f}")


def predicted_splines(leaf: dict, coefficients: np.ndarray, stem_radius: float,
                      n_ctrl: int = N_CTRL, coefficient_cap: float = .6
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn nine R151 residuals into local center/left/right B-splines.

    The head predicts radial, vertical, and lateral offsets at arc fractions
    1/3, 2/3, and 1, normalized by leaf length.  In descriptor coordinates,
    x is lateral, y is radial, and z follows the upright stem.
    """
    length = max(float(leaf["leafLength"]), .02)
    elevation = np.deg2rad(float(leaf["leafAngle"]))
    residual = np.clip(np.asarray(coefficients, float).reshape(3, 3),
                       -coefficient_cap, coefficient_cap)
    knots = np.array([0., 1 / 3, 2 / 3, 1.])
    anchors = np.zeros((4, 3), dtype=float)
    anchors[0] = [0., stem_radius, 0.]
    # R151 coefficient columns are radial, vertical, lateral.  Descriptor
    # columns are lateral, radial, vertical.
    anchors[1:, 0] = length * residual[:, 2]
    anchors[1:, 1] = stem_radius + length * (
        knots[1:] * np.cos(elevation) + residual[:, 0])
    anchors[1:, 2] = length * (
        knots[1:] * np.sin(elevation) + residual[:, 1])

    sample = np.linspace(0., 1., n_ctrl)
    center = np.column_stack([
        np.interp(sample, knots, anchors[:, axis]) for axis in range(3)])
    half_width = .5 * max(float(leaf["leafWidth"]), .005)
    taper = max(float(leaf.get("widthTaper", 3.0)), .05)
    width = half_width * np.maximum(0., 1. - sample ** taper)
    left, right = center.copy(), center.copy()
    left[:, 0] -= width
    right[:, 0] += width
    left[-1] = right[-1] = center[-1]
    return center, left, right


def write_override_descriptor(template: ET.ElementTree, output: Path,
                              leaves: list[dict], distances: np.ndarray,
                              curves: np.ndarray, stem_radius: float,
                              override_mask: np.ndarray | None = None,
                              shape_residuals: np.ndarray | None = None,
                              stem_line=None, curve_cap: float | None = None) -> None:
    """Write native splines for supervised slots and procedural fallback otherwise.

    ``stem_line`` (R309), a callable y -> (x, z), bends the stem through
    explicit control points at the base and at every leaf's attachment height,
    so each leaf leaves the stem where the measured stem is.  ``curve_cap``
    (R313) replaces the 0.6 cap on shape residuals, which stops a third of
    mature real leaves short of their droop.
    """
    tree = copy.deepcopy(template)
    root = tree.getroot()
    tassel = root.find("Tassel")
    if tassel is not None:
        tassel.set("enabled", "0")
    holder = root.find("Tiller/leaves")
    if holder is None or holder.find("leaf") is None:
        raise ValueError("descriptor template has no Tiller/leaves/leaf")
    prototype = copy.deepcopy(holder.find("leaf"))
    for element in list(holder):
        holder.remove(element)
    d = np.asarray(distances, float)
    mask = (np.ones(len(leaves), dtype=bool) if override_mask is None
            else np.asarray(override_mask, bool))
    if shape_residuals is not None:
        shape_residuals = np.asarray(shape_residuals, dtype=float)
        if shape_residuals.shape != (len(leaves), N_CTRL, 3):
            raise ValueError("shape residuals must be leaf x control x local xyz")
        if not np.isfinite(shape_residuals).all():
            raise ValueError("shape residuals must be finite")
    for index, (leaf, coefficient) in enumerate(zip(leaves, curves)):
        element = copy.deepcopy(prototype)
        for child in list(element):
            element.remove(child)
        element.set("id", str(index))
        element.set("distance", f"{float(d[index] if d.size > 1 else d[0]):.8f}")
        for key, value in leaf.items():
            if key == "leafModel":
                continue
            element.set(key, value if isinstance(value, str) else f"{float(value):.8f}")
        # R353: a native leaf is drawn by the generator from its own parameters.
        if leaf.get("leafModel") == "native":
            element.set("useCtrlOverrides", "0")
            element.set("splinePoints", str(int(leaf.get("splinePoints", 40))))
        elif index < len(mask) and mask[index]:
            element.set("useCtrlOverrides", "1")
            element.set("splinePoints", str(N_CTRL))
            center, left, right = (
                predicted_splines(leaf, coefficient, stem_radius) if curve_cap is None
                else predicted_splines(leaf, coefficient, stem_radius,
                                       coefficient_cap=curve_cap))
            if shape_residuals is not None:
                residual = np.clip(shape_residuals[index], -.05, .05)
                center, left, right = (center + residual, left + residual,
                                       right + residual)
            _set_spline(element, "ctrlCenter", center)
            _set_spline(element, "ctrlLeft", left)
            _set_spline(element, "ctrlRight", right)
        else:
            element.set("useCtrlOverrides", "0")
        holder.append(element)
    holder.set("number", str(len(leaves)))
    if stem_line is not None:
        tiller = root.find("Tiller")
        heights = np.concatenate([[0.], np.cumsum(np.maximum(
            np.broadcast_to(d, (len(leaves),)), 0.))])
        xz = np.asarray(stem_line(heights), float)
        tiller.set("useStemCtrlOverrides", "1")
        _set_spline(tiller, "stemCtrl", np.column_stack([xz[:, 0], heights, xz[:, 1]]))
    tree.write(output, encoding="UTF-8", xml_declaration=True)


def build_override(maize, template: ET.ElementTree, xml: Path, obj: Path,
                   leaves: list[dict], distances: np.ndarray, curves: np.ndarray,
                   target_height: float, stem_radius: float,
                   override_mask: np.ndarray | None = None, iters: int = 2,
                   shape_residuals: np.ndarray | None = None,
                   return_spacing: bool = False, stem_line=None,
                   curve_cap: float | None = None):
    """Regenerate native splines while fitting observable total plant height.

    ``return_spacing`` additionally reports the height-calibrated internode
    distances, so a differentiable proxy can be fitted in the same frame the
    exact renderer will actually produce.  The returned mesh is unchanged.
    """
    d = np.asarray(distances, float).copy()
    mesh, used = None, d
    for _ in range(iters):
        write_override_descriptor(template, xml, leaves, d, curves, stem_radius,
                                  override_mask, shape_residuals, stem_line,
                                  curve_cap)
        mesh = regenerate(maize, xml, obj)
        used = d
        height = float(np.ptp(mesh.vertices[:, 1]))
        if height <= 1e-6:
            break
        d = d * float(np.clip(target_height / height, .4, 2.5))
    # ``used`` is the spacing that produced ``mesh``; ``d`` is one correction
    # further on and has not been rendered.
    return (mesh, used) if return_spacing else mesh


def score(mesh, reference, angles, seed):
    generated = to_hull(mesh, angles, seed=seed, full=False)
    return compare(reference, generated)


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows)}
    for split in ("selection", "heldout"):
        result[split] = {}
        for method in ("r99", "native", "safeguarded"):
            values = [row[split][method] for row in rows]
            result[split][method] = {
                "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in values])),
                "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in values])),
                "completeness_median": float(np.median(
                    [x["completeness_10mm"] for x in values])),
                "accuracy_median": float(np.median([x["accuracy_10mm"] for x in values])),
            }
        for method in ("native", "safeguarded"):
            delta = np.asarray([row[split][method]["chamfer_mm"]
                                - row[split]["r99"]["chamfer_mm"] for row in rows])
            result[split][method].update(
                wins=int(np.sum(delta < -1e-9)), losses=int(np.sum(delta > 1e-9)),
                ties=int(np.sum(np.abs(delta) <= 1e-9)), mean_delta_mm=float(delta.mean()))
    return result


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="reports/r141_skeleton_refine_eval.json")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--out", default="reports/r155_spline_override_eval.json")
    parser.add_argument("--tmp", default="_r155_spline_tmp")
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--joint", action="store_true",
                        help="pair curves with R151 length/elevation for present slots")
    parser.add_argument("--joint-azimuth", action="store_true",
                        help="also use the state decoder's corrected azimuth on present slots")
    parser.add_argument("--strengths", default="0.25",
                        help="comma-separated phyllotaxy strengths for spline candidates")
    parser.add_argument("--attachment-strengths", default="0",
                        help="comma-separated blends toward R151 attachment heights")
    args = parser.parse_args()

    source = json.loads(Path(args.baseline).read_text())["rows"][:args.limit or None]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    curve_model = load_state_model(args.checkpoint, device).eval()
    initial, _, _ = load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)
    maize, template = get_maize()(), ET.parse(args.template)
    tiller = template.getroot().find("Tiller")
    stem_radius = float(tiller.attrib.get("radius", .012))
    temporary = Path(args.tmp)
    temporary.mkdir(exist_ok=True)
    strengths = tuple(float(value) for value in args.strengths.split(","))
    attachment_strengths = tuple(float(value) for value
                                 in args.attachment_strengths.split(","))
    if (not strengths or not attachment_strengths
            or any(value < 0 or value > 1 for value in strengths + attachment_strengths)):
        raise ValueError("strengths must be between zero and one")
    rows = []

    for index, old in enumerate(source):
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
            curve_context = curve_model.encode_context(xyz)
            curve_generated = curve_model.greedy_from_context(
                curve_model.memory(*curve_context), curve_context[0], curve_context[2],
                point_xyz=curve_context[4])
            initial_context = initial.encode_context(xyz)
            initial_generated = initial.greedy_from_context(
                initial.memory(*initial_context), initial_context[0], initial_context[2],
                point_xyz=initial_context[4])
        parameter = initial_generated["param"][0].float().cpu().numpy()
        count = int(old["predicted_count"])
        leaves, spacing = decode_count(parameter, count, MEAN["leafTwist"])
        baseline_leaves, _ = regularize_azimuths(leaves, .25)
        curves = curve_generated["curve"][0, :count].float().cpu().numpy()
        state = curve_generated["state"][0, :count].cpu().numpy()
        override_mask = state != 0
        native_leaves = copy.deepcopy(leaves)
        if args.joint:
            curve_parameter = curve_generated["param"][0, :count].float().cpu().numpy()
            for leaf_index in np.flatnonzero(override_mask):
                native_leaves[leaf_index]["leafLength"] = float(np.clip(
                    curve_parameter[leaf_index, 0] * SIGMA["leafLength"]
                    + MEAN["leafLength"], .05, 1.3))
                native_leaves[leaf_index]["leafAngle"] = float(np.clip(
                    curve_parameter[leaf_index, 2] * SIGMA["leafAngle"]
                    + MEAN["leafAngle"], -10., 100.))
                if args.joint_azimuth:
                    azimuth = curve_parameter[leaf_index, 4:6]
                    native_leaves[leaf_index]["leafAzimuthDeg"] = float(
                        np.degrees(np.arctan2(azimuth[0], azimuth[1])) % 360.)
        height = float(np.ptp(real_mesh.vertices[:, 1]))

        base_selection_mesh = build(
            maize, template, temporary / f"base_s_{index}.xml",
            temporary / f"base_s_{index}.obj", baseline_leaves, spacing, height)
        base_selection = score(base_selection_mesh, selection_ref, SELECT_ANGLES, old["seed"])
        candidates = []
        for strength in strengths:
            candidate_leaves, _ = regularize_azimuths(native_leaves, strength)
            for attachment_strength in attachment_strengths:
                candidate_spacing = spacing
                if attachment_strength > 0:
                    if not args.joint:
                        raise ValueError("attachment refinement requires --joint")
                    base_heights = np.cumsum(spacing)
                    target_heights = np.maximum(
                        curve_parameter[:, 8] * SIGMA["insertionHeight"]
                        + MEAN["insertionHeight"], 0.)
                    revised = base_heights.copy()
                    revised[override_mask] = (
                        (1. - attachment_strength) * base_heights[override_mask]
                        + attachment_strength * target_heights[override_mask])
                    revised = np.maximum.accumulate(revised + np.arange(count) * .002)
                    candidate_spacing = np.maximum(
                        np.diff(np.concatenate([[0.], revised])), .005)
                tag = f"{strength:g}_{attachment_strength:g}"
                candidate_mesh = build_override(
                    maize, template, temporary / f"native_s_{index}_{tag}.xml",
                    temporary / f"native_s_{index}_{tag}.obj", candidate_leaves,
                    candidate_spacing, curves, height, stem_radius, override_mask)
                candidate_metric = score(candidate_mesh, selection_ref, SELECT_ANGLES,
                                         old["seed"])
                candidates.append((candidate_metric["chamfer_mm"], strength,
                                   attachment_strength, candidate_leaves,
                                   candidate_spacing, candidate_metric))
        (_, selected_strength, selected_attachment, selected_leaves,
         selected_spacing, native_selection) = min(candidates, key=lambda x: x[0])
        choose_native = native_selection["chamfer_mm"] < base_selection["chamfer_mm"]

        base_heldout_mesh = build(
            maize, template, temporary / f"base_h_{index}.xml",
            temporary / f"base_h_{index}.obj", baseline_leaves, spacing, height)
        base_heldout = score(base_heldout_mesh, heldout_ref, HOLDOUT_ANGLES, old["seed"])
        native_heldout_mesh = build_override(
            maize, template, temporary / f"native_h_{index}.xml",
            temporary / f"native_h_{index}.obj", selected_leaves, selected_spacing,
            curves, height,
            stem_radius, override_mask)
        native_heldout = score(native_heldout_mesh, heldout_ref, HOLDOUT_ANGLES, old["seed"])

        row = {key: old[key] for key in ("path", "plant", "genotype", "stage", "seed")}
        row.update(predicted_count=count, overridden_leaves=int(override_mask.sum()),
                   geometry_source="r151_joint" if args.joint else "r99",
                   azimuth_source="state_decoder" if args.joint_azimuth else "r99",
                   selected_strength=selected_strength,
                   selected_attachment_strength=selected_attachment,
                   selected="native" if choose_native else "r99",
                   curve_abs_mean=float(np.abs(curves).mean()),
                   selection={"r99": base_selection, "native": native_selection,
                              "safeguarded": native_selection if choose_native else base_selection},
                   heldout={"r99": base_heldout, "native": native_heldout,
                            "safeguarded": native_heldout if choose_native else base_heldout},
                   strength_candidates=[{"strength": strength,
                                         "attachment_strength": attachment,
                                         "metrics": metrics}
                                        for _, strength, attachment, _, _, metrics
                                        in candidates])
        rows.append(row)
        Path(args.out).write_text(json.dumps({"summary": summarize(rows), "rows": rows}, indent=2))
        print(f"{index + 1}/{len(source)} {old['genotype']:6s} "
              f"override={int(override_mask.sum())}/{count} phy={selected_strength:g} "
              f"attach={selected_attachment:g} "
              f"select {base_selection['chamfer_mm']:.2f}->{native_selection['chamfer_mm']:.2f} "
              f"held {base_heldout['chamfer_mm']:.2f}->{native_heldout['chamfer_mm']:.2f} "
              f"{'native' if choose_native else 'r99'}", flush=True)

    result = {"protocol": "native descriptor ctrlCenter/ctrlLeft/ctrlRight; R99 placement",
              "summary": summarize(rows), "rows": rows}
    Path(args.out).write_text(json.dumps(result, indent=2))
    if not args.keep:
        shutil.rmtree(temporary, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
