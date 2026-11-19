"""Missed leaves and leaf-angle bias by attachment height (R315).

Fitted leaves (the evaluator's organ-metric proxy) are matched to the annotated
skeleton's leaf traces exactly as ``r303_leaf_correspondence.score`` does.
Real leaves are split into thirds of plant height by their attachment height,
where plant height is the top of the skeleton, leaf tips included. For each
third the report gives the share of real leaves with no fitted match, and the
mean absolute and signed (fitted - real) base-angle error of matched pairs.

For scan-frame runs the skeleton is first re-expressed in the run's estimated
frame, as in the evaluator. Runs recorded before the frame itself was saved
(R314) have it recomputed from the scan, which is deterministic, and checked
against the recorded tilt. Evaluation only.

usage: python -m phenoparse.r315_diagnose RESULTS.json PROGRAM_DIR [RESULTS.json PROGRAM_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .geom import Mesh, sample_surface
from .r106_crossview_eval import SELECT_ANGLES, visible_reference
from .r140_skeleton_targets import parse_procedural_skeleton
from .r303_leaf_correspondence import (fitted_leaves, match, real_leaves_from_skeleton,
                                       rotate, traits)
from .r314_scan_frame import estimate_frame, skeleton_in_frame
from .realdata import load_mesh

THIRDS = ("lower", "middle", "top")
REFERENCE_POINTS = 120_000   # the evaluator's default --reference-points


def scan_frame(row: dict) -> dict:
    """The run's estimated frame: recorded, or recomputed as the evaluator did."""
    record = row["input_frame"]
    if "rotation" in record:
        return {key: np.asarray(record[key], float) for key in ("rotation", "origin")}
    raw = load_mesh(Path(row["path"]) / "plant_mesh.obj")
    raw_mesh = Mesh(raw.vertices[:, [0, 2, 1]], raw.faces)
    seed = int(row["seed"])
    selection = visible_reference(
        sample_surface(raw_mesh, REFERENCE_POINTS * 2, seed=seed + 1000),
        SELECT_ANGLES, REFERENCE_POINTS, seed + 2000)
    frame = estimate_frame(selection, seed=seed)
    if abs(frame["tilt_deg"] - record["tilt_deg"]) > 1e-6:
        raise ValueError(f"source {row['source_index']}: recomputed frame differs "
                         f"from the recorded one")
    return frame


def plant(row: dict, program: dict, cap: float = .15, yaw_steps: int = 24) -> list[dict]:
    """One record per real leaf: its third, whether it is matched, and angle error."""
    skeleton = parse_procedural_skeleton(Path(row["path"]) / "skeleton_procedural.txt")
    if "input_frame" in row:
        skeleton = skeleton_in_frame(skeleton, scan_frame(row))
    real = real_leaves_from_skeleton(skeleton)
    fitted = fitted_leaves({"leaves": program["leaves"], "spacing": program["spacing"],
                            "curves": program["curves"], "height": program["height"],
                            "stem_radius": program["stem_radius"],
                            "stem_line": program.get("stem_line")})
    best = None
    for k in range(yaw_steps):
        rotated = rotate(fitted, 360. * k / yaw_steps)
        pairs, _, total = match(rotated, real, cap)
        if best is None or total < best[0]:
            best = (total, rotated, pairs)
    _, rotated, pairs = best
    partner = {j: i for i, j in pairs}
    top = max([float(np.asarray(skeleton.stem)[:, 1].max())]
              + [float(np.asarray(leaf.points)[:, 1].max()) for leaf in skeleton.leaves])
    out = []
    for j, leaf in enumerate(real):
        fraction = skeleton.leaves[j].attachment_height / top
        record = {"third": THIRDS[int(np.clip(3 * fraction, 0, 2))],
                  "matched": j in partner}
        if j in partner:
            record["angle_err_deg"] = traits(rotated[partner[j]])[1] - traits(leaf)[1]
        out.append(record)
    return out


def summarize(leaves: list[dict]) -> dict:
    out = {}
    for third in THIRDS:
        group = [leaf for leaf in leaves if leaf["third"] == third]
        errors = np.array([leaf["angle_err_deg"] for leaf in group if leaf["matched"]])
        out[third] = {"real_leaves": len(group),
                      "missed": float(np.mean([not leaf["matched"] for leaf in group]))
                      if group else None,
                      "angle_abs_deg": float(np.abs(errors).mean()) if len(errors) else None,
                      "angle_signed_deg": float(errors.mean()) if len(errors) else None}
    return out


def diagnose(results: Path, programs: Path) -> dict:
    leaves = []
    for row in json.loads(results.read_text())["rows"]:
        program = json.loads((programs / f"source_{row['source_index']}.json").read_text())
        leaves += plant(row, program)
    return summarize(leaves)


def main() -> None:
    args = sys.argv[1:]
    print(f"{'run':<34} {'third':<7} {'real':>5} {'missed':>7} {'|angle|':>8} {'signed':>7}")
    for results, programs in zip(args[::2], args[1::2]):
        for third, s in diagnose(Path(results), Path(programs)).items():
            print(f"{Path(results).stem:<34} {third:<7} {s['real_leaves']:>5} "
                  f"{s['missed']:>7.0%} {s['angle_abs_deg']:>6.1f} deg "
                  f"{s['angle_signed_deg']:>+5.1f} deg")


if __name__ == "__main__":
    main()
