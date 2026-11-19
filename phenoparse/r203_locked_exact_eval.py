"""Frozen end-to-end exact evaluation on the locked R202 real test manifest."""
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

from .geom import Mesh, sample_surface
from .maize_api import get_maize
from .r2_smoke import prepare
from .r91_external_eval import load_ply_points, prepare_point_cloud
from .r14_reconstruct import compare, to_hull
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r293_differentiable_native import native_continuous_refine
from .r302_leaf_shape_basis import s_rate
from .r303_leaf_correspondence import organ_score

# The rig captures ten angles.  Three fit and select, three are held out for
# reporting, and these four have never been used.  Gating acceptance on them
# keeps the decision off the views the fit already saw, without touching the
# held-out set.
AUXILIARY_ANGLES = [36, 90, 108, 288]
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r146_state_real_train import load_state_model
from .r155_spline_override_eval import build_override
from .r163_count_match_eval import joint_program
from .r167_leaf_query import load_query_model
from .r169_continuous_refine import blend_program, continuous_refine
from .r187_multihypothesis_refine_eval import predict_inputs
from .r190_count_prior_validation import (candidate_objective, count_candidates,
                                          count_distribution)
from .r195_balanced_leaf_refine import balanced_continuous_refine
from .r214_instance_anchor_eval import match_instance_anchors
from .r218_view_free_space import build_view_free_space
from .r308_stem_anchor import compare_anchored
from .r309_stem_line import stem_line as track_stem_line, straighten
from .r311_leaf_emergence import (TUNED as EMERGENCE_SETTINGS, anchor_and_insert,
                                  anchor_program, detect_blades, emergence_angles)
from .r315_leaf_birth import (birth_required_gain, candidates as birth_candidates,
                              distinct_enough, distinct_support, insert_leaf)
from .r313_coverage import coverage
from .r314_scan_frame import (compare_frames, estimate_frame as estimate_scan_frame,
                              skeleton_in_frame, to_frame as frame_points)
from .realdata import load_mesh
from .r223_count_proposals import expanded_count_candidates
from .r224_query_initialization import initialize_from_queries
from .r228_organ_evidence_train import load_synthetic_prior
from .r248_mask_instance_anchors import match_mask_anchors
from .r249_partial_mask_anchors import match_partial_mask_anchors
from .r250_leaf_local_curve_train import load_curve_model
from .r253_joint_leaf_set_train import load_joint_model
from .r254_joint_instance_anchors import match_joint_anchors
from .r282_query_control_mapper import load_control_mapper, map_query_controls
from .g11_multiview import visible_from
from .r320_heuristic_initialization import heuristic_inputs
from .r353_native_leaf import load_prior as load_native_prior, to_native
from .r354_native_head import load_native_model, native_for_slots, predicted_native
from .r355_local_native import load_reader, local_native
from .r359_instance_guide import (combine as combine_emergences, detect_owner,
                                  instance_emergences)
from .r360_instance_score import InstanceObjective, coverage_only
from .scan_yaw_alignment import selection_yaw_decision


STAGES = ("count_base", "balanced", "whorl")


def score(mesh, reference, angles, seed):
    return compare(reference, to_hull(mesh, angles, seed=seed, full=False))


def summarize(rows: list[dict]) -> dict:
    result = {"n": len(rows)}
    scored = [row for row in rows if row["skeleton_count"] is not None]
    truth = np.asarray([row["skeleton_count"] for row in scored])
    count = np.asarray([row["selected_count"] for row in scored])
    # R314: scans without an annotation have no true count.
    result["count"] = ({"mae": float(np.mean(np.abs(count - truth))),
                        "accuracy": float(np.mean(count == truth))} if scored else None)
    for split in ("selection", "heldout"):
        result[split] = {}
        stages = STAGES + tuple(stage for stage in ("trajectory", "query_init", "anchor", "view")
                                if rows and stage in rows[0][split])
        for stage in stages:
            values = [row[split][stage] for row in rows]
            result[split][stage] = {
                "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in values])),
                "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in values])),
                "completeness_median": float(np.median(
                    [x["completeness_10mm"] for x in values])),
                "accuracy_median": float(np.median([x["accuracy_10mm"] for x in values]))}
        for before, after in zip(stages[:-1], stages[1:]):
            delta = np.asarray([row[split][after]["chamfer_mm"]
                                - row[split][before]["chamfer_mm"] for row in rows])
            result[split][f"{before}_to_{after}"] = {
                "wins": int(np.sum(delta < -1e-9)),
                "losses": int(np.sum(delta > 1e-9)),
                "ties": int(np.sum(np.abs(delta) <= 1e-9)),
                "mean_delta_mm": float(delta.mean())}
    result["accepted"] = {
        "balanced": int(sum(row["balanced"]["accepted"] for row in rows)),
        "whorl": int(sum(row["whorl"]["accepted"] for row in rows))}
    for branch in ("trajectory", "query_init"):
        if rows and branch in rows[0]:
            result["accepted"][branch] = int(sum(
                row[branch]["accepted"] for row in rows))
    if rows and "anchor" in rows[0]:
        result["accepted"]["anchor"] = int(sum(
            row["anchor"]["accepted"] for row in rows))
    if rows and "view" in rows[0]:
        result["accepted"]["view"] = int(sum(
            row["view"]["accepted"] for row in rows))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
                        default=Path("splits/r202_locked_exact_test.json"))
    parser.add_argument("--allow-development-manifest", action="store_true",
                        help="explicitly allow an unlocked validation manifest")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r151_curve_state.pt"))
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/r99_real_adapted.pt"))
    parser.add_argument("--initialization", choices=("learned", "heuristic"),
                        default="learned",
                        help="R320 fixed scan-height procedural baseline")
    parser.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    parser.add_argument("--count-weight", type=float, default=.25)
    parser.add_argument("--precision-weight", type=float, default=0.)
    parser.add_argument("--count-radius", type=int, default=2)
    parser.add_argument("--expanded-counts", action="store_true")
    parser.add_argument("--count-tail-threshold", type=float, default=.02)
    parser.add_argument("--global-steps", type=int, default=80)
    parser.add_argument("--balanced-steps", type=int, default=80)
    parser.add_argument("--whorl-steps", type=int, default=60)
    parser.add_argument("--blade-weight", type=float, default=0.,
                        help="R372: pull each leaf onto its detected leaf's skeleton where "
                             "visible, in the count-stage fit and the refinement (needs "
                             "--instance-emergence)")
    parser.add_argument("--independent-leaves", action="store_true",
                        help="R369's D+L baseline: one leaf per detected leaf, each fitted "
                             "once to its own detected points with the count-stage step "
                             "budget; no count search, exact-render choice, refinement, "
                             "birth or instance score (needs --instance-groups)")
    parser.add_argument("--global-lr", type=float, default=.035)
    parser.add_argument("--shape-basis", type=Path, default=None,
                        help="restrict refinement of leaf shape to the leading "
                             "real-leaf directions in this basis (R302)")
    parser.add_argument("--shape-modes", type=int, default=3)
    parser.add_argument("--shape-stages", choices=("all", "refine"), default="all",
                        help="restrict leaf shape in every stage, or only in the "
                             "balanced/whorl refinement after an unrestricted "
                             "count search (R305)")
    parser.add_argument("--shape-project-start", action="store_true",
                        help="start restricted refinement from the incoming "
                             "shape projected onto the real-leaf subspace")
    parser.add_argument("--fit-frame", choices=("canonical", "given"),
                        default="canonical",
                        help="frame of the observation in balanced/whorl "
                             "refinement: re-centred by canonical() (frozen), "
                             "or as supplied with the stem base at the origin, "
                             "the count stage's frame (R308)")
    parser.add_argument("--stem-line", action="store_true",
                        help="track the real stem in the selection views, fit "
                             "leaves around it and render the stem along it (R309)")
    parser.add_argument("--select-metric", choices=("canonical", "anchored", "coverage", "coverage-frame"),
                        default="canonical",
                        help="selection-view Chamfer used for every fit decision: "
                             "the locked re-centred metric, or the stem-anchored "
                             "one of R308 (R309)")
    parser.add_argument("--emergence-anchor", action="store_true",
                        help="architecture stage: detect where leaves leave the "
                             "stem in the selection views and move the count "
                             "programs' leaves onto them before fitting (R312)")
    parser.add_argument("--fit-width", action="store_true",
                        help="also fit each blade's width (R312)")
    parser.add_argument("--staged", action="store_true",
                        help="in every refinement, move the architecture first and "
                             "then the per-leaf parameters (R312)")
    parser.add_argument("--emergence-insert", action="store_true",
                        help="with --emergence-anchor, also add a leaf at every "
                             "detected emergence no program leaf matches (R313)")
    parser.add_argument("--droop-capacity", action="store_true",
                        help="raise the shape-residual cap from 0.6 to 1.2 in the "
                             "renderer and the fits, with a real-leaf prior that "
                             "keeps shapes within 3 SD of real leaves (R313; "
                             "needs --shape-basis)")
    parser.add_argument("--curve-limit", type=float, default=None,
                        help="with --droop-capacity, replace its 1.2 residual cap "
                             "(R346 uses 3.0 as a numerical guard only)")
    parser.add_argument("--leaf-model", choices=("override", "native"), default="override",
                        help="native: every leaf is ProcMaize's own midrib from its "
                             "angle, droopiness, droop exponent and sideways bend, with "
                             "no spline overrides (R353; PhenoParse's ProcMaize build)")
    parser.add_argument("--native-head", type=Path, default=None,
                        help="with --leaf-model native, start every leaf from this R354 "
                             "head's predicted native parameters instead of converting "
                             "the predicted curve")
    parser.add_argument("--local-native", type=Path, default=None,
                        help="with --leaf-model native, start every leaf's shape from what "
                             "its own points show, read by this R355 local reader after the "
                             "leaves are placed on the detected emergences")
    parser.add_argument("--yaw-guard", action="store_true",
                        help="refine at the selection's whole-plant yaw only when the "
                             "detected emergences support it (R332's export check, applied "
                             "before refinement); otherwise refine at 0 (R356)")
    parser.add_argument("--instance-emergence", choices=("replace", "union"), default=None,
                        help="with --emergence-anchor, place leaves on the leaf instances "
                             "R344's frozen model detects, one emergence per instance "
                             "(replace), or on those plus R311's blades near no instance "
                             "(union) (R359)")
    parser.add_argument("--instance-model", choices=("r344", "r358"), default="r344",
                        help="with --instance-emergence, the instance detector: R344's "
                             "PointGroup or R358 v4's seed-and-query rollout")
    parser.add_argument("--instance-score", type=float, default=0.,
                        help="with --instance-emergence, every fit decision uses the "
                             "selection coverage Chamfer plus this weight times the "
                             "rendered leaves' correspondence to the detected instances "
                             "(mm, R360); saved programs keep the coverage Chamfer")
    parser.add_argument("--instance-groups", action="store_true",
                        help="with --instance-emergence, each leaf matched one to one to a "
                             "detected leaf instance fits that instance's points in the "
                             "balanced and whorl refinement (R360)")
    parser.add_argument("--keep-anchored-heights", action="store_true",
                        help="when at least 3 leaf emergences are detected, render after the "
                             "anchoring without rescaling the internodes to the plant height, "
                             "so the detected attachment heights stand (R357)")
    parser.add_argument("--render-all-fitted", action="store_true",
                        help="render every leaf of a candidate with its fitted shape, "
                             "including slots the learned model called absent (R346)")
    parser.add_argument("--stem-extend-below", action="store_true",
                        help="continue the stem line straight below its lowest "
                             "ring (R313 fix of the R309 extrapolation defect)")
    parser.add_argument("--emergence-angle", type=float, default=0.,
                        help="weight pulling each anchored or inserted leaf's base "
                             "chord toward the detected blade's slope (R315; "
                             "needs --emergence-anchor)")
    parser.add_argument("--emergence-angle-mode",
                        choices=("mean", "near_if_wide_drops", "local3d_confident"),
                        default="mean",
                        help="how to turn near-stem and wide blade slopes into "
                             "a base-angle target; the R315 mean stays default")
    parser.add_argument("--leaf-birth", type=int, default=0,
                        help="after refinement, try up to this many new leaves where "
                             "the scan is still uncovered, each kept only if the exact "
                             "render improves the selection score (R315)")
    parser.add_argument("--birth-sources", choices=("residual", "whorl", "both"),
                        default="both",
                        help="where leaf-birth candidates come from (R315)")
    parser.add_argument("--birth-count-weight", type=float, default=0.,
                        help="R318: additional mm of exact-render gain per nat of "
                             "count-posterior loss caused by a new leaf")
    parser.add_argument("--birth-distinct-whorl", action="store_true",
                        help="R318: require a whorl candidate to have uncovered "
                             "3-D support distinct from the current rendered plant")
    parser.add_argument("--bend-prior", type=float, default=0.,
                        help="weight of a penalty, in every fitting stage, against "
                             "leaves turning upward or reversing sideways by more "
                             "than 10 degrees, which real leaves do not do (R316)")
    parser.add_argument("--input-frame", choices=("skeleton", "scan"), default="skeleton",
                        help="frame the scan is fitted in: the annotated skeleton's "
                             "(frozen) or one estimated from the selection views "
                             "alone, so no annotation is used before evaluation (R314)")
    parser.add_argument("--force-count", choices=("none", "skeleton"), default="none",
                        help="ORACLE DIAGNOSTIC: search only the annotated skeleton's "
                             "leaf count (R310 re-test of R296); never a deployable "
                             "configuration")
    parser.add_argument("--refine-passes", type=int, default=1,
                        help="repeat balanced and whorl refinement from each "
                             "accepted exact render until a pass is rejected")
    parser.add_argument("--count-topk", type=int, default=1,
                        help="refine this many count programs and choose "
                             "between them after refinement")
    parser.add_argument("--fit-views", choices=("select", "all"), default="select",
                        help="fit and select on the three selection views, or "
                             "on those plus the four never-used rig angles")
    parser.add_argument("--gate-angles", choices=("selection", "auxiliary"),
                        default="selection",
                        help="views that decide refinement accept/reject and "
                             "blend strength; auxiliary uses four rig angles "
                             "the fit never sees")
    parser.add_argument("--stage1-proxy", choices=("ribbon", "native"),
                        default="ribbon",
                        help="differentiable proxy used by the count search")
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="shift every per-scan seed, for replication")
    parser.add_argument("--spacing-frame", choices=("descriptor", "rendered"),
                        default="descriptor",
                        help="fit the differentiable proxy at the descriptor's "
                             "stored internode spacing (frozen behaviour) or at "
                             "the height-calibrated spacing the exact renderer "
                             "will actually produce (R293)")
    parser.add_argument("--calibration-iters", type=int, default=5,
                        help="render iterations used to converge the spacing "
                             "when --spacing-frame rendered")
    parser.add_argument("--spline-proxy", choices=("linear", "bspline"),
                        default="linear", help="differentiable spline hypothesis")
    parser.add_argument("--balanced-lr", type=float, default=.025)
    parser.add_argument("--whorl-lr", type=float, default=.018)
    parser.add_argument("--balanced-weight", type=float, default=1.)
    parser.add_argument("--whorl-span", type=float, default=.12)
    parser.add_argument("--trajectory-weight", type=float, default=0.)
    parser.add_argument("--post-trajectory-weight", type=float, default=0.)
    parser.add_argument("--post-query-init", action="store_true")
    parser.add_argument("--post-steps", type=int, default=60)
    parser.add_argument("--instance-checkpoint", type=Path,
                        default=Path("checkpoints/r211_instance_query.pt"))
    parser.add_argument("--organ-anchor-checkpoint", type=Path,
                        help="optional R246 point-mask model for the anchor stage")
    parser.add_argument("--organ-anchor-mode", choices=("radial", "partial", "learned", "joint"),
                        default="radial")
    parser.add_argument("--organ-curve-checkpoint", type=Path,
                        default=Path("checkpoints/r250_leaf_local_curve.pt"))
    parser.add_argument("--joint-anchor-checkpoint", type=Path,
                        help="optional R253 joint mask/trajectory checkpoint")
    parser.add_argument("--anchor-steps", type=int, default=60)
    parser.add_argument("--anchor-lr", type=float, default=.018)
    parser.add_argument("--anchor-weight", type=float, default=0.)
    parser.add_argument("--anchor-control-no-loss", action="store_true",
                        help="run the optional stage with matched anchors but zero anchor loss")
    parser.add_argument("--anchor-min-confidence", type=float, default=.75)
    parser.add_argument("--anchor-max-attachment-gap", type=float, default=.25)
    parser.add_argument("--anchor-max-curve-gap", type=float, default=.35)
    parser.add_argument("--anchor-prefix-search", type=int, default=0,
                        help="try confidence-ranked anchors one leaf at a time up to this prefix")
    parser.add_argument("--joint-curve-weight", type=float, default=0.,
                        help="optional query-curve evidence added to joint masks")
    parser.add_argument("--joint-curve-radius", type=float, default=.06,
                        help="height-normalized support radius for curve evidence")
    parser.add_argument("--joint-presence-weight", type=float, default=0.,
                        help="optional query-presence log odds added to joint masks")
    parser.add_argument("--joint-transport-steps", type=int, default=0,
                        help="optional entropic-transport refinement of joint curves")
    parser.add_argument("--joint-transport-lr", type=float, default=.025)
    parser.add_argument("--joint-rotation-consensus", action="store_true",
                        help="align and average R253 queries over four Y rotations")
    parser.add_argument("--joint-control-mapper", type=Path,
                        help="optional learned query-to-procedural control inverse")
    parser.add_argument("--joint-control-strength", type=float, default=.7)
    parser.add_argument("--view-weight", type=float, default=0.)
    parser.add_argument("--view-control-no-loss", action="store_true",
                        help="run the same extra fit with zero view loss")
    parser.add_argument("--view-steps", type=int, default=60)
    parser.add_argument("--view-lr", type=float, default=.018)
    parser.add_argument("--view-resolution", type=int, default=128)
    parser.add_argument("--view-front-margin-m", type=float, default=.015)
    parser.add_argument("--line-strengths", default="0.25,0.5,0.75,1")
    parser.add_argument("--min-gain-mm", type=float, default=.25)
    parser.add_argument("--reference-points", type=int, default=120_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--source-indices", default="",
                        help="optional comma-separated manifest source indices")
    parser.add_argument("--save-final-dir", type=Path,
                        help="optional directory for selected final OBJ meshes")
    parser.add_argument("--save-whorl-dir", type=Path,
                        help="optional directory for baseline whorl OBJ meshes")
    parser.add_argument("--save-prebirth-dir", type=Path,
                        help="optional exact OBJ and program snapshot before leaf-birth proposals")
    parser.add_argument("--save-program-dir", type=Path,
                        help="optional directory for selected whorl descriptor programs")
    parser.add_argument("--tmp", type=Path, default=Path("_r203_locked_eval_tmp"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r203_locked_exact_eval.json"))
    args = parser.parse_args()
    if (args.anchor_weight > 0 or args.anchor_control_no_loss) and (
            args.view_weight > 0 or args.view_control_no_loss):
        raise ValueError("run anchor and view branches in separate experiments")
    if args.organ_anchor_checkpoint is not None and not (
            args.anchor_weight > 0 or args.anchor_control_no_loss):
        raise ValueError("organ-anchor-checkpoint requires an anchor stage")
    if args.joint_anchor_checkpoint is not None and not (
            args.anchor_weight > 0 or args.anchor_control_no_loss):
        raise ValueError("joint-anchor-checkpoint requires an anchor stage")
    if args.organ_anchor_checkpoint is not None and args.joint_anchor_checkpoint is not None:
        raise ValueError("choose either separate organ anchors or the joint model")
    if args.organ_anchor_mode == "learned" and args.organ_anchor_checkpoint is None:
        raise ValueError("learned organ anchors require an organ-anchor-checkpoint")
    if args.organ_anchor_mode == "joint" and args.joint_anchor_checkpoint is None:
        raise ValueError("joint organ anchors require a joint-anchor-checkpoint")
    if args.joint_control_mapper is not None and args.joint_anchor_checkpoint is None:
        raise ValueError("joint-control-mapper requires a joint anchor model")

    if args.fit_views == "all" and (
            args.gate_angles == "auxiliary" or args.anchor_weight > 0
            or args.anchor_control_no_loss or args.view_weight > 0
            or args.view_control_no_loss or args.post_trajectory_weight > 0
            or args.post_query_init):
        raise ValueError("--fit-views all uses the auxiliary angles for fitting; "
                         "it cannot combine with the auxiliary gate or the "
                         "post-lock branches, which assume three selection views")
    # R353: native leaves have no curves, so every curve option is switched
    # off; runners may still pass them with their fixed option lists.
    if args.leaf_model == "native":
        if args.stage1_proxy == "native":
            raise ValueError("--leaf-model native fits with the ribbon proxy")
        args.shape_basis, args.shape_project_start = None, False
        args.droop_capacity, args.curve_limit, args.bend_prior = False, None, 0.
    if args.shape_basis is not None and (
            args.stage1_proxy == "native" or args.anchor_weight > 0
            or args.anchor_control_no_loss or args.view_weight > 0
            or args.view_control_no_loss or args.post_trajectory_weight > 0
            or args.post_query_init):
        raise ValueError("--shape-basis constrains the ribbon count search and "
                         "the balanced/whorl stages only")
    shape_basis = (np.load(args.shape_basis)["components"][:args.shape_modes]
                   if args.shape_basis is not None else None)
    shape_keyword = ({"shape_basis": shape_basis}
                     if shape_basis is not None else {})
    if shape_basis is not None and args.shape_project_start:
        shape_keyword["shape_mean"] = np.load(args.shape_basis)["mean"]
    # R313: droop capacity.  Empty unless requested.
    count_droop_keyword, refine_droop_keyword, curve_cap = {}, {}, None
    if args.droop_capacity:
        if shape_basis is None:
            raise ValueError("--droop-capacity needs --shape-basis for its prior")
        basis_file = np.load(args.shape_basis)
        prior = (basis_file["mean"], shape_basis,
                 basis_file["coefficient_std"][:args.shape_modes])
        curve_cap = 1.2 if args.curve_limit is None else float(args.curve_limit)
        count_droop_keyword = {"curve_limit": curve_cap, "curve_step": .4, "shape_prior": prior}
        refine_droop_keyword = {"curve_limit": curve_cap, "curve_step": .3, "shape_prior": prior}
    elif args.curve_limit is not None:
        raise ValueError("--curve-limit changes the --droop-capacity cap")
    # R312: empty unless requested, so the default calls are unchanged.
    stage_keyword = {**({"fit_width": True} if args.fit_width else {}),
                     **({"schedule": "staged"} if args.staged else {})}
    # R316: likewise.
    bend_keyword = {"bend_weight": args.bend_prior} if args.bend_prior > 0 else {}
    # R353: native leaves have no curves, so the curve options do not apply.
    native = args.leaf_model == "native"
    if native:
        native_prior = load_native_prior()
        count_droop_keyword = {"native_prior": native_prior}
        refine_droop_keyword = {"native_prior": native_prior}
    as_native = ((lambda leaves, curves: to_native(leaves, curves, stem_radius))
                 if native else (lambda leaves, curves: (leaves, curves)))
    count_shape_keyword = (shape_keyword if args.shape_stages == "all"
                           else {})
    if args.refine_passes < 1 or args.count_topk < 1:
        raise ValueError("--refine-passes and --count-topk must be at least 1")
    manifest = json.loads(args.manifest.read_text())
    if not manifest.get("locked") and not args.allow_development_manifest:
        raise ValueError("R203 requires a locked manifest")
    sources = manifest["rows"]
    if args.source_indices:
        requested = {int(value) for value in args.source_indices.split(",")}
        sources = [row for row in sources if int(row["source_index"]) in requested]
        missing = requested - {int(row["source_index"]) for row in sources}
        if missing:
            raise ValueError(f"source indices not in manifest: {sorted(missing)}")
    sources = sources[:args.limit or None]
    strengths = tuple(float(value) for value in args.line_strengths.split(","))
    if args.independent_leaves:
        if not args.instance_groups or args.instance_emergence is None:
            parser.error("--independent-leaves needs --instance-emergence and --instance-groups")
        if args.leaf_birth or args.instance_score > 0:
            parser.error("--independent-leaves runs without leaf birth or instance score")
        strengths = (1.,)
    # R293: build_override rescales internode spacing to match the observed
    # height, so fitting at the stored spacing optimises a differently scaled
    # plant from the one that gets scored.  In "rendered" mode every stage
    # hands the next the height-calibrated spacing that produced its own mesh.
    # In "descriptor" mode FIT is the original key and the path is unchanged.
    rendered_frame = args.spacing_frame == "rendered"
    FIT = "fit_spacing" if rendered_frame else "spacing"
    # R300: the network still sees the three selection views it was trained
    # on; only the fit and the selection decisions see the wider set.
    fit_angles = (SELECT_ANGLES + AUXILIARY_ANGLES if args.fit_views == "all"
                  else SELECT_ANGLES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.native_head is not None and (args.leaf_model != "native"
                                         or args.initialization != "learned"):
        raise ValueError("--native-head needs --leaf-model native and learned initialization")
    state_model = (load_state_model(args.checkpoint, device).eval()
                   if args.initialization == "learned" else None)
    native_model = (load_native_model(args.native_head, device)
                    if args.native_head is not None else None)
    if args.local_native is not None and args.leaf_model != "native":
        raise ValueError("--local-native needs --leaf-model native")
    local_reader = (load_reader(args.local_native, device)
                    if args.local_native is not None else None)
    needs_query = (args.post_query_init or ((args.anchor_weight > 0
                    or args.anchor_control_no_loss)
                    and args.organ_anchor_checkpoint is None
                    and args.joint_anchor_checkpoint is None))
    instance_model = (load_query_model(args.instance_checkpoint, device).eval()
                      if needs_query else None)
    organ_model = None
    curve_model = None
    joint_model = (load_joint_model(args.joint_anchor_checkpoint, device)
                   if args.joint_anchor_checkpoint is not None else None)
    control_mapper = (load_control_mapper(args.joint_control_mapper, device)
                      if args.joint_control_mapper is not None else None)
    if args.organ_anchor_checkpoint is not None:
        organ_model = load_synthetic_prior(Path("checkpoints/v6_full_seed0.pt"), device)
        saved = torch.load(args.organ_anchor_checkpoint, map_location=device,
                           weights_only=False)
        organ_model.load_state_dict(saved["state_dict"])
        organ_model.eval()
        if args.organ_anchor_mode == "learned":
            curve_model = load_curve_model(args.organ_curve_checkpoint, device)
    initial = (load_models(args.initial, Path("checkpoints/r88_stage_gated.pt"), device)[0]
               if args.initialization == "learned" else None)
    maize, template = get_maize()(), ET.parse(args.template)
    stem_radius = float(template.getroot().find("Tiller").attrib.get("radius", .012))
    args.tmp.mkdir(exist_ok=True)
    if args.save_final_dir is not None:
        args.save_final_dir.mkdir(parents=True, exist_ok=True)
    if args.save_whorl_dir is not None:
        args.save_whorl_dir.mkdir(parents=True, exist_ok=True)
    if args.save_prebirth_dir is not None:
        args.save_prebirth_dir.mkdir(parents=True, exist_ok=True)
    if args.save_program_dir is not None:
        args.save_program_dir.mkdir(parents=True, exist_ok=True)
    # R357: renders after the anchoring skip the height rescale when the
    # detected emergences fix the attachments (``height_iters`` set per scan).
    height_iters = {"iters": None}
    def render(*a, **k):
        out = build_override(
            *a, **({"stem_line": stem_axis} if stem_axis is not None else {}),
            **({"curve_cap": curve_cap} if curve_cap is not None else {}),
            **({"iters": height_iters["iters"]} if height_iters["iters"] is not None and "iters" not in k
               else {}), **k)
        # R360: the instance score reads each leaf from the render's OBJ groups
        (out[0] if isinstance(out, tuple) else out).source_obj = Path(a[3])
        return out
    select_score = ((lambda mesh, ref, angles, seed: compare_anchored(
        ref, to_hull(mesh, angles, seed=seed, full=False)))
        if args.select_metric == "anchored" else
        (lambda mesh, ref, angles, seed: coverage(
            ref, to_hull(mesh, angles, seed=seed, full=False)))
        if args.select_metric == "coverage" else
        # R361: coverage in the fit's frame, with no floor shift
        (lambda mesh, ref, angles, seed: coverage(
            ref, to_hull(mesh, angles, seed=seed, full=False), floor=False))
        if args.select_metric == "coverage-frame" else score)
    if args.instance_score > 0:
        if args.instance_emergence is None:
            raise ValueError("--instance-score needs --instance-emergence")
        select_score = InstanceObjective(select_score, args.instance_score)
    stem_axis = None
    rows = []
    for item, source in enumerate(sources):
        seed = 203000 + int(source["source_index"]) + args.seed_offset
        folder = Path(source["path"])
        # The annotated skeleton is read for evaluation (leaf-level metrics,
        # true count).  With --input-frame scan it touches nothing else.
        skeleton_file = folder / "skeleton_procedural.txt"
        skeleton = (parse_procedural_skeleton(skeleton_file) if skeleton_file.exists()
                    else None)
        if skeleton is None and args.input_frame != "scan":
            raise FileNotFoundError(f"{skeleton_file} is needed unless --input-frame scan")
        frame_record = None
        point_cloud = source.get("point_cloud")
        if point_cloud is not None and args.input_frame != "scan":
            raise ValueError("point-cloud input requires --input-frame scan")
        if point_cloud is not None:
            # A TLS PLY is already a partial surface.  Keep the original raw
            # coordinates for frame estimation and never use segmented colors.
            raw_points = load_ply_points(point_cloud)[:, [0, 2, 1]]
            selection_raw = visible_reference(
                raw_points, SELECT_ANGLES, args.reference_points, seed + 2000)
            frame = estimate_scan_frame(selection_raw, seed=seed)
            full = frame_points(raw_points, frame)
            eval_skeleton = None
            frame_record = {"passes": frame["passes"], "tilt_deg": frame["tilt_deg"],
                            "rotation": frame["rotation"].tolist(),
                            "origin": frame["origin"].tolist()}
            points = prepare_point_cloud(full, SELECT_ANGLES, seed=seed)
            y = points[:, 1]
            low = points[y <= y.min() + .2 * (y.max() - y.min() + 1e-9)]
            axis = np.median((low if len(low) > 20 else points)[:, [0, 2]], axis=0)
            points -= np.array([axis[0], y.min(), axis[1]], dtype=np.float32)
            height = float(np.ptp(full[:, 1]))
        elif args.input_frame == "scan":
            # R314: estimate the plant frame from what the rig's selection views
            # see, in the scanner's own frame (turntable axis vertical).
            raw = load_mesh(folder / "plant_mesh.obj")
            raw_mesh = Mesh(raw.vertices[:, [0, 2, 1]], raw.faces)
            selection_raw = visible_reference(
                sample_surface(raw_mesh, args.reference_points * 2, seed=seed + 1000),
                SELECT_ANGLES, args.reference_points, seed + 2000)
            frame = estimate_scan_frame(selection_raw, seed=seed)
            real_mesh = Mesh(frame_points(raw_mesh.vertices, frame), raw_mesh.faces)
            eval_skeleton = (skeleton_in_frame(skeleton, frame) if skeleton is not None
                             else None)
            frame_record = {"passes": frame["passes"], "tilt_deg": frame["tilt_deg"],
                            "rotation": frame["rotation"].tolist(),
                            "origin": frame["origin"].tolist(),
                            **(compare_frames(frame, skeleton) if skeleton is not None
                               else {})}
        else:
            real_mesh = mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton)
            eval_skeleton = skeleton
        if point_cloud is None:
            full = sample_surface(real_mesh, args.reference_points * 2, seed=seed + 1000)
        selection_ref = visible_reference(full, fit_angles, args.reference_points,
                                          seed + 2000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points,
                                        seed + 3000)
        gate_angles = (AUXILIARY_ANGLES if args.gate_angles == "auxiliary"
                       else SELECT_ANGLES)
        gate_ref = (visible_reference(full, gate_angles, args.reference_points,
                                      seed + 5000)
                    if args.gate_angles == "auxiliary" else selection_ref)
        gate = lambda mesh: (score(mesh, gate_ref, gate_angles, seed)
                             if args.gate_angles == "auxiliary" else None)
        if point_cloud is None:
            points = prepare(real_mesh, SELECT_ANGLES, seed=seed)
            height = float(np.ptp(real_mesh.vertices[:, 1]))
        initial_parameter, state_output = (
            predict_inputs(state_model, initial, points, device)
            if args.initialization == "learned" else heuristic_inputs(height, device))
        if native_model is not None:
            # R354: native shapes for the slots R151 generated
            state_output["native"] = native_for_slots(
                native_model, torch.from_numpy(points).unsqueeze(0).to(device), state_output)
        distribution = count_distribution(state_output["state_probability"])
        # R309: the stem line is measured on the selection views only.
        stem_axis = None
        if args.stem_line:
            stem_axis, _ = track_stem_line(selection_ref, height, seed=seed,
                                           extend_below=args.stem_extend_below)
            if stem_axis.radius is None:
                stem_axis = None
        fit_ref = (straighten(selection_ref, stem_axis) if stem_axis is not None
                   else selection_ref)
        emergences = (detect_blades(fit_ref, stem_axis.radius if stem_axis is not None
                                    else stem_radius, **EMERGENCE_SETTINGS)
                      if args.emergence_anchor else None)
        instance_owner = None
        blade_skeletons = None
        if emergences is not None and args.instance_emergence is not None:
            # R359: one emergence per detected leaf instance (R344 or R358 v4)
            owner = detect_owner(selection_ref, int(source["source_index"]),
                                 args.instance_model)
            instance_owner = owner if args.instance_groups else None
            if args.blade_weight > 0:
                from .r372_blade_targets import instance_skeletons
                blade_skeletons = instance_skeletons(fit_ref, owner, seed)
            if args.instance_score > 0:
                select_score.set_scan(selection_ref, owner)
            emergences = combine_emergences(
                instance_emergences(fit_ref, owner, stem_axis.radius if stem_axis is not None
                                    else stem_radius),
                emergences, args.instance_emergence)

        proposals, proposal_diagnostics = (expanded_count_candidates(
            distribution, int(source["stage"]), radius=args.count_radius,
            tail_threshold=args.count_tail_threshold)
            if args.expanded_counts else (count_candidates(
                distribution, radius=args.count_radius), None))
        if args.force_count == "skeleton":
            proposals = [len(skeleton.leaves)]
        if args.independent_leaves:
            # R369 D+L: one leaf per detected leaf; no count prior
            n_detected = int(len(np.unique(instance_owner[instance_owner >= 0])))
            proposals = [min(max(n_detected, 1), len(distribution) - 1)]
        count_serial = []
        count_best = None
        count_programs = {}
        for candidate_index, count in enumerate(proposals):
            leaves, spacing, curves, present = joint_program(
                initial_parameter, state_output, count, 1., .5)
            if args.render_all_fitted:
                # R346: slots the model called absent are still fitted, so the
                # exact render must draw the shape the fit optimises.
                present = np.ones(len(present), dtype=bool)
            if args.native_head is not None:
                # R354: the head's native shape for every slot the program keeps
                leaves = predicted_native(leaves, state_output)
            leaves, curves = as_native(leaves, curves)
            if rendered_frame:
                _, spacing = render(
                    maize, template, args.tmp / f"cal_{item}_{count}.xml",
                    args.tmp / f"cal_{item}_{count}.obj", leaves, spacing, curves,
                    height, stem_radius, present, iters=args.calibration_iters,
                    return_spacing=True)
            inserted = 0
            angle_targets = None
            height_iters["iters"] = (1 if args.keep_anchored_heights and emergences is not None
                                     and len(emergences) >= 3 else None)
            if emergences is not None and args.emergence_insert:
                leaves, spacing, curves, present, inserted, angle_targets = anchor_and_insert(
                    leaves, spacing, curves, present, emergences, return_angles=True,
                    angle_mode=args.emergence_angle_mode,
                    drop_unmatched=args.independent_leaves)
                leaves, curves = as_native(leaves, curves)
                count = len(leaves)
            elif emergences is not None:
                leaves, spacing, _, matches = anchor_program(leaves, spacing, emergences,
                                                             return_matches=True)
                angle_targets = emergence_angles(len(leaves), matches, emergences,
                                                 mode=args.emergence_angle_mode)
            if local_reader is not None:
                # R355: each placed leaf reads its native shape from its own points
                leaves = local_native(local_reader, fit_ref, leaves, spacing,
                                      seed=seed + candidate_index)
            # R315: empty unless requested, so the default call is unchanged
            count_angle_keyword = ({"base_angle_target": angle_targets,
                                    "base_angle_weight": args.emergence_angle}
                                   if args.emergence_angle > 0 and angle_targets is not None
                                   else {})
            with torch.enable_grad():
                if args.independent_leaves:
                    # R369 D+L: each leaf fits only its own detected leaf's points
                    independent = dict(
                        steps=args.global_steps, learning_rate=args.global_lr,
                        stem_radius=stem_radius, observation_owner=instance_owner,
                        seed=seed + 4000 + candidate_index, spline_proxy=args.spline_proxy,
                        **count_shape_keyword, **stage_keyword, **count_droop_keyword,
                        **count_angle_keyword, **bend_keyword)
                    if args.fit_frame != "canonical":
                        independent["observation_frame"] = args.fit_frame
                    refined = balanced_continuous_refine(
                        leaves, spacing, curves, fit_ref, height, device, **independent)
                elif args.stage1_proxy == "native":
                    refined = native_continuous_refine(
                        leaves, spacing, curves, fit_ref, height, device,
                        steps=args.global_steps, learning_rate=args.global_lr,
                        stem_radius=stem_radius,
                        seed=seed + 4000 + candidate_index)
                else:
                    refined = continuous_refine(
                        leaves, spacing, curves, fit_ref, height, device,
                        steps=args.global_steps, learning_rate=args.global_lr,
                        stem_radius=stem_radius, seed=seed + 4000 + candidate_index,
                        spline_proxy=args.spline_proxy, **count_shape_keyword,
                        **stage_keyword, **count_droop_keyword, **count_angle_keyword,
                        **bend_keyword,
                        **({"blade_skeletons": blade_skeletons, "blade_weight": args.blade_weight}
                           if blade_skeletons else {}))
            for strength in strengths:
                final_leaves, final_spacing, final_curves = blend_program(
                    leaves, spacing, curves, refined, strength)
                obj_path = args.tmp / f"count_{item}_{count}_{strength:g}.obj"
                mesh, used_spacing = render(
                    maize, template, args.tmp / f"count_{item}_{count}_{strength:g}.xml",
                    obj_path, final_leaves,
                    final_spacing, final_curves, height, stem_radius, present,
                    return_spacing=True)
                metric = select_score(mesh, selection_ref, fit_angles, seed)
                candidate = {"count": int(count),
                             "count_probability": float(distribution[count]),
                             "count_nll": float(-np.log(distribution[count] + 1e-12)),
                             "strength": strength, "selection": metric}
                objective = candidate_objective(
                    candidate, args.count_weight, args.precision_weight)
                count_serial.append({**candidate, "objective": objective})
                program = {**candidate, "objective": objective,
                           "mesh": mesh, "leaves": final_leaves,
                           "spacing": final_spacing,
                           "fit_spacing": used_spacing,
                           "curves": final_curves,
                           "present": present, "path": obj_path,
                           "angle_targets": angle_targets}
                if count_best is None or objective < count_best["objective"]:
                    count_best = program
                if (count not in count_programs
                        or objective < count_programs[count]["objective"]):
                    count_programs[count] = program
        assert count_best is not None

        def refine_yaw(active, start):
            """R356: the selection yaw, or 0 when the emergences do not support it."""
            yaw = float(active["selection"]["yaw_deg"])
            if not args.yaw_guard or yaw % 360. == 0.:
                return yaw
            program = {"leaves": active["leaves"], "spacing": active[FIT],
                       "present": start["present"], "selection": active["selection"]}
            _, decision = selection_yaw_decision(program, emergences or [])
            return yaw if decision["applied"] else 0.

        def refine_from(start, tag, passes=None):
            """Balanced then whorl refinement from one count program.

            Each stage repeats from its own accepted exact render until a pass
            is rejected or ``--refine-passes`` is reached.  One pass, the
            default, reproduces the frozen path exactly.
            """
            count_metric = start["selection"]
            count_gate = gate(start["mesh"]) or count_metric
            active = {"selection": count_metric, "gate": count_gate,
                      "mesh": start["mesh"],
                      "leaves": start["leaves"], "spacing": start["spacing"],
                      "fit_spacing": start["fit_spacing"],
                      "curves": start["curves"], "path": start["path"]}
            out = {"count_metric": count_metric, "count_mesh": start["mesh"]}
            for stage in ("balanced", "whorl"):
                balanced_stage = stage == "balanced"
                accepted_passes, chosen, refined, candidates = 0, None, None, []
                for pass_index in range(args.refine_passes if passes is None else passes):
                    keyword = dict(
                        yaw_deg=refine_yaw(active, start),
                        steps=args.balanced_steps if balanced_stage else args.whorl_steps,
                        learning_rate=(args.balanced_lr if balanced_stage
                                       else args.whorl_lr),
                        stem_radius=stem_radius, balanced_weight=args.balanced_weight,
                        trajectory_weight=args.trajectory_weight,
                        seed=seed + (6000 if balanced_stage else 8000) + 100 * pass_index,
                        spline_proxy=args.spline_proxy, **shape_keyword)
                    if instance_owner is not None:
                        # R360: rows of fit_ref, as straighten keeps the order
                        keyword["observation_owner"] = instance_owner
                    if blade_skeletons:
                        keyword.update(blade_skeletons=blade_skeletons,
                                       blade_weight=args.blade_weight)
                    if args.fit_frame != "canonical":
                        keyword["observation_frame"] = args.fit_frame
                    keyword.update(stage_keyword)
                    keyword.update(refine_droop_keyword)
                    keyword.update(bend_keyword)
                    if args.emergence_angle > 0 and start.get("angle_targets") is not None:
                        keyword.update(base_angle_target=start["angle_targets"],
                                       base_angle_weight=args.emergence_angle)
                    if not balanced_stage:
                        keyword.update(whorl_soft=True,
                                       whorl_span_fraction=args.whorl_span)
                    with torch.enable_grad():
                        refined = balanced_continuous_refine(
                            active["leaves"], active[FIT], active["curves"],
                            fit_ref, height, device, **keyword)
                    stem = f"{tag}{stage}{pass_index or ''}_{item}"
                    best = None
                    for strength in strengths:
                        leaves, spacing, curves = blend_program(
                            active["leaves"], active[FIT], active["curves"],
                            refined, strength)
                        obj_path = args.tmp / f"{stem}_{strength:g}.obj"
                        mesh, used_spacing = render(
                            maize, template, args.tmp / f"{stem}_{strength:g}.xml",
                            obj_path, leaves, spacing, curves, height, stem_radius,
                            start["present"], return_spacing=True)
                        metric = select_score(mesh, selection_ref, fit_angles, seed)
                        decide = gate(mesh) or metric
                        entry = {"strength": strength, "selection": metric,
                                 "gate": decide}
                        if args.refine_passes > 1:
                            entry["pass"] = pass_index
                        candidates.append(entry)
                        if best is None or decide["chamfer_mm"] < best["gate"]["chamfer_mm"]:
                            best = {"strength": strength, "selection": metric,
                                    "gate": decide, "mesh": mesh, "leaves": leaves,
                                    "spacing": spacing, "fit_spacing": used_spacing,
                                    "curves": curves, "path": obj_path}
                    if active["gate"]["chamfer_mm"] - best["gate"]["chamfer_mm"] \
                            < args.min_gain_mm:
                        break
                    accepted_passes += 1
                    chosen = best
                    active = best
                out[stage] = {"accepted": accepted_passes > 0,
                              "passes_accepted": accepted_passes,
                              "best": chosen, "refined": refined,
                              "candidates": candidates, "active": active}
            return out

        # R300: optionally refine several count programs and choose afterwards,
        # by the same objective the count search uses, now on the final render.
        starts = sorted(count_programs.values(), key=lambda item: item["objective"])
        starts = starts[:args.count_topk] if args.count_topk > 1 else [count_best]
        outcomes = [(start, refine_from(start, "" if index == 0 else f"k{index}_",
                                        passes=0 if args.independent_leaves else None))
                    for index, start in enumerate(starts)]
        final_objective = lambda start, outcome: candidate_objective(
            {"selection": outcome["whorl"]["active"]["selection"],
             "count_nll": start["count_nll"]},
            args.count_weight, args.precision_weight)
        topk_payload = ([{"count": int(start["count"]),
                          "objective_before": float(start["objective"]),
                          "final_selection_mm": float(
                              outcome["whorl"]["active"]["selection"]["chamfer_mm"]),
                          "final_objective": float(final_objective(start, outcome))}
                         for start, outcome in outcomes]
                        if args.count_topk > 1 else None)
        count_best, outcome = min(outcomes,
                                  key=lambda item: final_objective(*item))

        count_metric, count_mesh = outcome["count_metric"], outcome["count_mesh"]
        balanced_accept = outcome["balanced"]["accepted"]
        balanced_best = outcome["balanced"]["best"]
        balanced_refined = outcome["balanced"]["refined"]
        balanced_candidates = outcome["balanced"]["candidates"]
        active = outcome["balanced"]["active"]
        balanced_metric, balanced_mesh = active["selection"], active["mesh"]
        whorl_accept = outcome["whorl"]["accepted"]
        whorl_best = outcome["whorl"]["best"]
        whorl_refined = outcome["whorl"]["refined"]
        whorl_candidates = outcome["whorl"]["candidates"]
        whorl_final = outcome["whorl"]["active"]
        final_present = np.asarray(count_best["present"])
        prebirth_record = None
        if args.save_prebirth_dir is not None:
            prebirth_record = {"selected_count": int(len(whorl_final["leaves"])),
                               "selection": coverage_only(whorl_final["selection"])}
            prebirth_path = args.save_prebirth_dir / f"source_{source['source_index']}"
            shutil.copy2(whorl_final["path"], prebirth_path.with_suffix(".obj"))
            prebirth_program = {"source_index": int(source["source_index"]),
                                "path": str(folder), "stage": int(source["stage"]),
                                "seed": seed, "leaves": whorl_final["leaves"],
                                "spacing": np.asarray(whorl_final[FIT]).tolist(),
                                "curves": np.asarray(whorl_final["curves"]).tolist(),
                                "present": final_present.tolist(), "height": height,
                                "stem_radius": stem_radius,
                                "selection": coverage_only(whorl_final["selection"])}
            if stem_axis is not None:
                prebirth_program["stem_line"] = stem_axis.to_dict()
            if curve_cap is not None:
                prebirth_program["curve_cap"] = curve_cap
            prebirth_path.with_suffix(".json").write_text(
                json.dumps(prebirth_program, indent=2, default=float) + "\n",
                encoding="utf-8")

        # R315: gated leaf birth where the scan is still uncovered.
        birth_payload = None
        if args.leaf_birth > 0:
            current = {**whorl_final, "present": final_present,
                       "angle_targets": count_best.get("angle_targets")}
            current_gate = (gate(current["mesh"]) or current["selection"])["chamfer_mm"]
            heights = np.cumsum(np.asarray(current[FIT], float))
            birth_model_points = to_hull(current["mesh"], fit_angles, seed=seed, full=False)
            proposals_birth = birth_candidates(
                birth_model_points,
                selection_ref, fit_ref,
                stem_axis.radius if stem_axis is not None else stem_radius,
                heights, [float(leaf["leafAzimuthDeg"]) for leaf in current["leaves"]],
                whorl=args.birth_sources != "residual",
                distinct_whorl=args.birth_distinct_whorl)
            if args.birth_sources == "whorl":
                proposals_birth = [f for f in proposals_birth if f["source"] == "whorl"]
            birth_payload = []
            for k, found in enumerate(proposals_birth[:args.leaf_birth]):
                if args.birth_distinct_whorl and found['source'] == 'whorl':
                    evidence = distinct_support(found, selection_ref,
                                                birth_model_points, fit_ref)
                    if not distinct_enough(evidence):
                        birth_payload.append({"source": found["source"],
                                              "height": found["height"],
                                              "azimuth_deg": found["azimuth_deg"],
                                              "support": found["support"],
                                              **evidence,
                                              "gate_before_mm": current_gate,
                                              "gate_after_mm": current_gate,
                                              "accepted": False,
                                              "rejected_reason": "not_distinct"})
                        continue
                leaves_b, spacing_b, curves_b, present_b, angles_b = insert_leaf(
                    current["leaves"], current[FIT], current["curves"],
                    current["present"], current["angle_targets"], found,
                    angle_mode=args.emergence_angle_mode)
                leaves_b, curves_b = as_native(leaves_b, curves_b)
                path_b = args.tmp / f"birth{k}_{item}.obj"
                mesh_b, used_b = render(maize, template, args.tmp / f"birth{k}_{item}.xml",
                                        path_b, leaves_b, spacing_b, curves_b, height,
                                        stem_radius, present_b, return_spacing=True)
                start_b = {"selection": select_score(mesh_b, selection_ref, fit_angles, seed),
                           "mesh": mesh_b, "leaves": leaves_b, "spacing": spacing_b,
                           "fit_spacing": used_b, "curves": curves_b, "path": path_b,
                           "present": present_b, "angle_targets": angles_b}
                result_b = refine_from(start_b, f"birth{k}_", passes=1)["whorl"]["active"]
                gate_b = (gate(result_b["mesh"]) or result_b["selection"])["chamfer_mm"]
                required_gain = birth_required_gain(
                    distribution, len(current["leaves"]), args.min_gain_mm,
                    args.birth_count_weight)
                accepted_b = current_gate - gate_b >= required_gain
                birth_payload.append({"source": found["source"], "height": found["height"],
                                      "azimuth_deg": found["azimuth_deg"],
                                      "support": found["support"],
                                      **({key: found[key] for key in
                                          ('unique_support', 'unique_fraction', 'unique_bands')
                                          if key in found}),
                                      "required_gain_mm": required_gain,
                                      "gate_before_mm": current_gate,
                                      "gate_after_mm": gate_b, "accepted": bool(accepted_b)})
                if accepted_b:
                    current = {**result_b, "present": present_b, "angle_targets": angles_b}
                    current_gate = gate_b
                    if args.birth_distinct_whorl:
                        birth_model_points = to_hull(
                            current["mesh"], fit_angles, seed=seed, full=False)
            whorl_final = {key: current[key] for key in
                           ("selection", "gate", "mesh", "leaves", "spacing",
                            "fit_spacing", "curves", "path") if key in current}
            final_present = np.asarray(current["present"])

        if args.save_program_dir is not None:
            payload = {"source_index": int(source["source_index"]),
                       "path": str(folder), "stage": int(source["stage"]),
                       "seed": seed, "leaves": whorl_final["leaves"],
                       "spacing": np.asarray(whorl_final[FIT]).tolist(),
                       "curves": np.asarray(whorl_final["curves"]).tolist(),
                       "present": final_present.tolist(),
                       "height": height, "stem_radius": stem_radius,
                       "selection": coverage_only(whorl_final["selection"])}
            if stem_axis is not None:
                payload["stem_line"] = stem_axis.to_dict()
            if curve_cap is not None:
                payload["curve_cap"] = curve_cap
            (args.save_program_dir / f"source_{source['source_index']}.json").write_text(
                json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
        final = whorl_final
        trajectory_payload = None
        query_payload = None
        if args.post_trajectory_weight > 0 and int(source["stage"]) == 2:
            views = []
            for angle in SELECT_ANGLES:
                observed = full[visible_from(full, angle)]
                if len(observed) > 12_000:
                    rng = np.random.default_rng(seed + angle + 11000)
                    observed = observed[rng.choice(len(observed), 12_000, replace=False)]
                views.append(observed)
            with torch.enable_grad():
                trajectory_refined = balanced_continuous_refine(
                    whorl_final["leaves"], whorl_final["spacing"],
                    whorl_final["curves"], fit_ref, height, device,
                    yaw_deg=whorl_final["selection"]["yaw_deg"],
                    steps=args.post_steps, learning_rate=args.whorl_lr,
                    stem_radius=stem_radius, balanced_weight=args.balanced_weight,
                    whorl_soft=True, whorl_span_fraction=args.whorl_span,
                    trajectory_weight=args.post_trajectory_weight,
                    trajectory_view_observations=views, seed=seed + 14000)
            candidates = []
            best = None
            for strength in strengths:
                leaves, spacing, curves = blend_program(
                    whorl_final["leaves"], whorl_final["spacing"],
                    whorl_final["curves"], trajectory_refined, strength)
                obj_path = args.tmp / f"trajectory_{item}_{strength:g}.obj"
                mesh = render(maize, template,
                    args.tmp / f"trajectory_{item}_{strength:g}.xml", obj_path,
                    leaves, spacing, curves, height, stem_radius,
                    count_best["present"])
                metric = select_score(mesh, selection_ref, SELECT_ANGLES, seed)
                candidates.append({"strength": strength, "selection": metric})
                if best is None or metric["chamfer_mm"] < best["selection"]["chamfer_mm"]:
                    best = {"strength": strength, "selection": metric,
                            "mesh": mesh, "path": obj_path, "leaves": leaves,
                            "spacing": spacing, "curves": curves}
            accepted = (trajectory_refined.corrections["trajectory_supported_leaves"] > 0
                        and whorl_final["selection"]["chamfer_mm"]
                        - best["selection"]["chamfer_mm"] >= args.min_gain_mm)
            if accepted:
                final = best
            trajectory_payload = {"accepted": accepted,
                "chosen_strength": best["strength"] if accepted else None,
                "corrections": trajectory_refined.corrections,
                "candidates": candidates}
        trajectory_final = final
        if args.post_query_init and int(source["stage"]) >= 1:
            anchors, diagnostics = match_instance_anchors(
                instance_model, points, whorl_final["leaves"],
                whorl_final["spacing"], whorl_final["curves"], height,
                whorl_final["selection"]["yaw_deg"], device,
                args.anchor_min_confidence, args.anchor_max_attachment_gap,
                args.anchor_max_curve_gap)
            query_leaves, query_spacing, query_curves, used = initialize_from_queries(
                whorl_final["leaves"], whorl_final["spacing"],
                whorl_final["curves"], anchors, height)
            query_candidates = []
            query_best = None
            if used:
                with torch.enable_grad():
                    query_refined = balanced_continuous_refine(
                        query_leaves, query_spacing, query_curves,
                        fit_ref, height, device,
                        yaw_deg=whorl_final["selection"]["yaw_deg"],
                        steps=args.post_steps, learning_rate=args.whorl_lr,
                        stem_radius=stem_radius, balanced_weight=args.balanced_weight,
                        whorl_soft=True, whorl_span_fraction=args.whorl_span,
                        seed=seed + 16000)
                for strength in strengths:
                    leaves, spacing, curves = blend_program(
                        query_leaves, query_spacing, query_curves,
                        query_refined, strength)
                    obj_path = args.tmp / f"query_{item}_{strength:g}.obj"
                    mesh = render(maize, template,
                        args.tmp / f"query_{item}_{strength:g}.xml", obj_path,
                        leaves, spacing, curves, height, stem_radius,
                        count_best["present"])
                    metric = select_score(mesh, selection_ref, SELECT_ANGLES, seed)
                    query_candidates.append({"strength": strength,
                                             "selection": metric})
                    if query_best is None or metric["chamfer_mm"] < query_best["selection"]["chamfer_mm"]:
                        query_best = {"strength": strength, "selection": metric,
                                      "mesh": mesh, "path": obj_path,
                                      "leaves": leaves, "spacing": spacing,
                                      "curves": curves}
            accepted = (query_best is not None and final["selection"]["chamfer_mm"]
                        - query_best["selection"]["chamfer_mm"] >= args.min_gain_mm)
            if accepted:
                final = query_best
            query_payload = {"accepted": accepted, "used_queries": used,
                "diagnostics": diagnostics,
                "chosen_strength": query_best["strength"] if accepted else None,
                "candidates": query_candidates}
        query_final = final
        anchor_payload = None
        view_payload = None
        if args.anchor_weight > 0 or args.anchor_control_no_loss:
            if joint_model is not None:
                anchors, anchor_diagnostics = match_joint_anchors(
                    joint_model, points, whorl_final["leaves"],
                    whorl_final["spacing"], whorl_final["curves"], height,
                    whorl_final["selection"]["yaw_deg"], device,
                    min_confidence=args.anchor_min_confidence,
                    max_attachment_gap=args.anchor_max_attachment_gap,
                    max_curve_gap=args.anchor_max_curve_gap,
                    curve_weight=args.joint_curve_weight,
                    curve_radius=args.joint_curve_radius,
                    presence_weight=args.joint_presence_weight,
                     transport_steps=args.joint_transport_steps,
                     transport_lr=args.joint_transport_lr,
                     rotation_consensus=args.joint_rotation_consensus)
            elif organ_model is not None:
                matcher = (match_partial_mask_anchors if args.organ_anchor_mode == "partial"
                           else match_mask_anchors)
                anchors, anchor_diagnostics = matcher(
                    organ_model, points, whorl_final["leaves"],
                    whorl_final["spacing"], whorl_final["curves"], height,
                    whorl_final["selection"]["yaw_deg"], device,
                    min_confidence=args.anchor_min_confidence,
                    max_attachment_gap=args.anchor_max_attachment_gap,
                    max_curve_gap=args.anchor_max_curve_gap,
                    **({"curve_model": curve_model} if curve_model is not None else {}))
            else:
                anchors, anchor_diagnostics = match_instance_anchors(
                    instance_model, points, whorl_final["leaves"], whorl_final["spacing"],
                    whorl_final["curves"], height, whorl_final["selection"]["yaw_deg"],
                    device, args.anchor_min_confidence,
                    args.anchor_max_attachment_gap, args.anchor_max_curve_gap)
            full_count = len([x for x in anchors if x is not None])
            anchor_start_leaves = whorl_final["leaves"]
            anchor_start_spacing = whorl_final["spacing"]
            anchor_start_curves = whorl_final["curves"]
            mapper_diagnostics = None
            if control_mapper is not None:
                (anchor_start_leaves, anchor_start_spacing, anchor_start_curves,
                 mapper_used, mapper_rows) = map_query_controls(
                    control_mapper, whorl_final["leaves"], whorl_final["spacing"],
                    whorl_final["curves"], anchors, height, device,
                    args.joint_control_strength)
                mapper_diagnostics = {"used": mapper_used,
                                      "strength": args.joint_control_strength,
                                      "rows": mapper_rows}
            anchor_hypotheses = [(full_count, anchors)]
            ranked = sorted(anchor_diagnostics["anchors"],
                            key=lambda row: (-row["confidence"],
                                             row["curve_gap_fraction"],
                                             row["attachment_gap_fraction"]))
            anchor_candidates = []
            anchor_best = None
            for hypothesis_index, (prefix, hypothesis) in enumerate(anchor_hypotheses):
                with torch.enable_grad():
                    anchor_refined = balanced_continuous_refine(
                        anchor_start_leaves, anchor_start_spacing,
                        anchor_start_curves, fit_ref, height, device,
                        yaw_deg=whorl_final["selection"]["yaw_deg"],
                        steps=args.anchor_steps, learning_rate=args.anchor_lr,
                        stem_radius=stem_radius, balanced_weight=args.balanced_weight,
                        whorl_soft=True, whorl_span_fraction=args.whorl_span,
                        anchor_targets=hypothesis,
                        anchor_weight=(0. if args.anchor_control_no_loss
                                       else args.anchor_weight),
                        seed=seed + 10000 + (0 if hypothesis_index == 0 else prefix))
                for strength in strengths:
                    leaves, spacing, curves = blend_program(
                        whorl_final["leaves"], whorl_final["spacing"],
                        whorl_final["curves"], anchor_refined, strength)
                    stem = f"anchor_{item}_p{prefix}_{strength:g}"
                    obj_path = args.tmp / f"{stem}.obj"
                    mesh = render(
                        maize, template, args.tmp / f"{stem}.xml",
                        obj_path, leaves, spacing, curves,
                        height, stem_radius, count_best["present"])
                    metric = select_score(mesh, selection_ref, SELECT_ANGLES, seed)
                    candidate = {"prefix": prefix, "strength": strength,
                                 "selection": metric, "mesh": mesh,
                                 "leaves": leaves, "spacing": spacing,
                                 "curves": curves, "path": obj_path,
                                 "refined": anchor_refined}
                    anchor_candidates.append({"prefix": prefix,
                                              "strength": strength,
                                              "selection": metric})
                    if (anchor_best is None or metric["chamfer_mm"]
                            < anchor_best["selection"]["chamfer_mm"]):
                        anchor_best = candidate
                # The complete trusted set remains the preferred hypothesis.
                # Search smaller confidence-ranked prefixes only when that set
                # cannot clear the unchanged input-view acceptance margin.
                if (hypothesis_index == 0 and args.anchor_prefix_search > 0
                        and anchor_diagnostics["anchors"]
                        and whorl_final["selection"]["chamfer_mm"]
                        - anchor_best["selection"]["chamfer_mm"] < args.min_gain_mm):
                    maximum = min(args.anchor_prefix_search, len(ranked))
                    for candidate_prefix in range(1, maximum + 1):
                        if candidate_prefix == full_count:
                            continue
                        subset = [None] * len(anchors)
                        for row in ranked[:candidate_prefix]:
                            subset[row["leaf_index"]] = anchors[row["leaf_index"]]
                        anchor_hypotheses.append((candidate_prefix, subset))
            anchor_accept = (anchor_diagnostics["accepted_anchors"] > 0
                             and whorl_final["selection"]["chamfer_mm"]
                             - anchor_best["selection"]["chamfer_mm"]
                             >= args.min_gain_mm)
            if anchor_accept:
                final = anchor_best
            anchor_payload = {
                "accepted": anchor_accept,
                "source": ("R253 joint masks/curves" if joint_model is not None else
                           f"R246 masks ({args.organ_anchor_mode})" if organ_model is not None
                           else "R211 queries"),
                "chosen_strength": anchor_best["strength"] if anchor_accept else None,
                "chosen_prefix": anchor_best["prefix"] if anchor_accept else None,
                "diagnostics": anchor_diagnostics,
                "control_mapper": mapper_diagnostics,
                "corrections": anchor_best["refined"].corrections,
                "candidates": anchor_candidates}
        if args.view_weight > 0 or args.view_control_no_loss:
            view_maps = build_view_free_space(
                selection_ref, SELECT_ANGLES, device,
                resolution=args.view_resolution,
                front_margin_m=args.view_front_margin_m)
            with torch.enable_grad():
                view_refined = balanced_continuous_refine(
                    whorl_final["leaves"], whorl_final["spacing"],
                    whorl_final["curves"], fit_ref, height, device,
                    yaw_deg=whorl_final["selection"]["yaw_deg"],
                    steps=args.view_steps, learning_rate=args.view_lr,
                    stem_radius=stem_radius, balanced_weight=args.balanced_weight,
                    whorl_soft=True, whorl_span_fraction=args.whorl_span,
                    view_consistency=view_maps,
                    view_weight=(0. if args.view_control_no_loss
                                 else args.view_weight),
                    seed=seed + 12000)
            view_candidates = []
            view_best = None
            for strength in strengths:
                leaves, spacing, curves = blend_program(
                    whorl_final["leaves"], whorl_final["spacing"],
                    whorl_final["curves"], view_refined, strength)
                obj_path = args.tmp / f"view_{item}_{strength:g}.obj"
                mesh = render(
                    maize, template, args.tmp / f"view_{item}_{strength:g}.xml",
                    obj_path, leaves, spacing, curves,
                    height, stem_radius, count_best["present"])
                metric = select_score(mesh, selection_ref, SELECT_ANGLES, seed)
                candidate = {"strength": strength, "selection": metric,
                             "mesh": mesh, "path": obj_path}
                view_candidates.append({"strength": strength,
                                        "selection": metric})
                if (view_best is None or metric["chamfer_mm"]
                        < view_best["selection"]["chamfer_mm"]):
                    view_best = candidate
            view_accept = (whorl_final["selection"]["chamfer_mm"]
                           - view_best["selection"]["chamfer_mm"]
                           >= args.min_gain_mm)
            if view_accept:
                final = view_best
            view_payload = {
                "accepted": view_accept,
                "chosen_strength": view_best["strength"] if view_accept else None,
                "corrections": view_refined.corrections,
                "candidates": view_candidates}
        if args.save_final_dir is not None:
            shutil.copy2(final["path"],
                         args.save_final_dir / f"source_{source['source_index']}.obj")
        if args.save_whorl_dir is not None:
            shutil.copy2(whorl_final["path"],
                         args.save_whorl_dir / f"source_{source['source_index']}.obj")
        metrics = {
            "selection": {"count_base": count_metric,
                          "balanced": balanced_metric,
                          "whorl": whorl_final["selection"]},
            "heldout": {
                "count_base": score(count_mesh, heldout_ref, HOLDOUT_ANGLES, seed),
                "balanced": score(balanced_mesh, heldout_ref, HOLDOUT_ANGLES, seed),
                "whorl": score(whorl_final["mesh"], heldout_ref, HOLDOUT_ANGLES, seed)}}
        if args.post_trajectory_weight > 0:
            metrics["selection"]["trajectory"] = trajectory_final["selection"]
            metrics["heldout"]["trajectory"] = score(
                trajectory_final["mesh"], heldout_ref, HOLDOUT_ANGLES, seed)
        if args.post_query_init:
            metrics["selection"]["query_init"] = query_final["selection"]
            metrics["heldout"]["query_init"] = score(
                query_final["mesh"], heldout_ref, HOLDOUT_ANGLES, seed)
        if anchor_payload is not None:
            metrics["selection"]["anchor"] = final["selection"]
            metrics["heldout"]["anchor"] = score(
                final["mesh"], heldout_ref, HOLDOUT_ANGLES, seed)
        if view_payload is not None:
            metrics["selection"]["view"] = final["selection"]
            metrics["heldout"]["view"] = score(
                final["mesh"], heldout_ref, HOLDOUT_ANGLES, seed)
        row = {**source, "seed": seed,
               "skeleton_count": len(skeleton.leaves) if skeleton is not None else None,
               "state_count_mode": int(np.argmax(distribution)),
               # R315: leaf birth can add leaves after the count stage
               "selected_count": (int(len(whorl_final["leaves"])) if birth_payload
                                  else int(count_best["count"])),
               "count_distribution": distribution.tolist(),
               "count_proposals": proposal_diagnostics,
               "count_base": {"chosen": {key: count_best[key] for key in
                                           ("count", "count_probability", "count_nll",
                                            "strength", "objective")},
                              "candidates": count_serial},
               "balanced": {"accepted": balanced_accept,
                            "passes_accepted": outcome["balanced"]["passes_accepted"],
                            "chosen_strength": (balanced_best["strength"]
                                                if balanced_accept else None),
                            "corrections": (balanced_refined.corrections
                                            if balanced_refined is not None else None),
                            "candidates": balanced_candidates},
               "whorl": {"accepted": whorl_accept,
                         "passes_accepted": outcome["whorl"]["passes_accepted"],
                         "chosen_strength": (whorl_best["strength"]
                                             if whorl_accept else None),
                         "corrections": (whorl_refined.corrections
                                         if whorl_refined is not None else None),
                         "candidates": whorl_candidates}, **metrics}
        # R301/R302: leaf realism, tracked alongside Chamfer.  Fraction of
        # program leaves bending >=20 degrees one way and >=20 degrees back.
        row["shape"] = {
            "s_fraction_count_base": s_rate(count_best["leaves"], count_best["curves"]),
            "s_fraction_final": s_rate(whorl_final["leaves"], whorl_final["curves"]),
            "leaves": len(whorl_final["leaves"])}
        # R304: leaf-level metrics against the real skeleton, recorded for
        # evaluation only.  Computed after every decision, so the skeleton --
        # built from all ten views -- never influences the fit.
        organ_program = lambda item: {
            "leaves": item["leaves"], "spacing": item["fit_spacing"],
            "curves": item["curves"], "height": height, "stem_radius": stem_radius,
            "stem_line": stem_axis.to_dict() if stem_axis is not None else None}
        if eval_skeleton is not None:
            row["organ"] = {"count_base": organ_score(organ_program(count_best), eval_skeleton),
                            "final": organ_score(organ_program(whorl_final), eval_skeleton)}
        if frame_record is not None:
            row["input_frame"] = frame_record
        if prebirth_record is not None:
            row["prebirth"] = prebirth_record
        if birth_payload is not None:
            row["leaf_birth"] = birth_payload
        # R308: held-out Chamfer without the leaf-biased re-centring, so a
        # stem placed beside the real one is scored as such.  Evaluation only.
        row["heldout_anchored"], row["heldout_coverage"] = {}, {}
        for stage, mesh in (("count_base", count_mesh), ("whorl", whorl_final["mesh"])):
            hull = to_hull(mesh, HOLDOUT_ANGLES, seed=seed, full=False)
            row["heldout_anchored"][stage] = compare_anchored(heldout_ref, hull)
            # R313: coverage of the real surface, which a median cannot see.
            # R361: in coverage-frame mode the held-out score skips the floor shift too
            row["heldout_coverage"][stage] = coverage(
                heldout_ref, hull, floor=args.select_metric != "coverage-frame")
        if stem_axis is not None:
            row["stem_line"] = stem_axis.to_dict()
        if emergences is not None:
            row["emergences"] = emergences
        if topk_payload is not None:
            row["count_topk"] = topk_payload
        if anchor_payload is not None:
            row["anchor"] = anchor_payload
        if view_payload is not None:
            row["view"] = view_payload
        if args.post_trajectory_weight > 0:
            row["trajectory"] = trajectory_payload or {"accepted": False,
                "reason": "not mature"}
        if args.post_query_init:
            row["query_init"] = query_payload or {"accepted": False,
                "reason": "early stage"}
        rows.append(row)
        partial = {"protocol": ("frozen R202 locked exact evaluation" if manifest.get("locked")
                                else "unlocked validation development experiment"),
                   "manifest": str(args.manifest), "summary": summarize(rows),
                   "rows": rows}
        args.out.write_text(json.dumps(partial, indent=2), encoding="utf-8")
        print(f"{item+1}/{len(sources)} {source['genotype']:6s} stage={source['stage']} "
              f"counts truth/mode/final="
              f"{len(skeleton.leaves) if skeleton is not None else '-'}/{np.argmax(distribution)}/"
              f"{count_best['count']} held "
              f"{metrics['heldout']['count_base']['chamfer_mm']:.2f}->"
              f"{metrics['heldout']['balanced']['chamfer_mm']:.2f}->"
              f"{metrics['heldout']['whorl']['chamfer_mm']:.2f}"
              + (f"->{metrics['heldout']['anchor']['chamfer_mm']:.2f}"
                 if "anchor" in metrics["heldout"] else "")
              + (f"->{metrics['heldout']['view']['chamfer_mm']:.2f}"
                 if "view" in metrics["heldout"] else ""), flush=True)
    result = {
        "protocol": ("locked scan-disjoint exact evaluation" if manifest.get("locked")
                     else "unlocked validation development experiment")
                    + ("; uncertainty expanded count search" if args.expanded_counts
                       else "; state-mode +/-2 count search")
                    + "; fixed attachment=1 and phyllotaxy=0.5; hard balanced leaves; soft terminal whorl; selection views only for decisions",
        "manifest": str(args.manifest),
        "configuration": {key: value for key, value in vars(args).items()
                          if key not in ("out", "tmp")},
        "summary": summarize(rows), "rows": rows}
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    shutil.rmtree(args.tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
