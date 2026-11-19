"""Scan-only reverse-birth count screen on saved mature R316 programs."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geom import Mesh, sample_surface
from .maize_api import get_maize
from .r14_reconstruct import to_hull
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r140_skeleton_targets import parse_procedural_skeleton
from .r155_spline_override_eval import build_override
from .r302_leaf_shape_basis import s_rate
from .r303_leaf_correspondence import organ_score
from .r313_coverage import coverage
from .r314_scan_frame import skeleton_in_frame, to_frame
from .r315_diagnose import plant as leaf_diagnosis
from .r309_stem_line import StemLine
from .realdata import load_mesh


SOURCES = (20012, 20013, 20014, 20015, 20030, 20031, 20032, 20033)
MIN_IMPROVEMENT_MM = .25
MAX_MISS_INCREASE = .005


def angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180.) % 360. - 180.)


def match_births(program: dict, births: list[dict]) -> list[tuple[int, int, float, float]]:
    """One-to-one accepted-birth to final-slot matching, without annotations."""
    if not births:
        return []
    heights = np.cumsum(np.asarray(program["spacing"], float))
    azimuth = [float(leaf["leafAzimuthDeg"]) for leaf in program["leaves"]]
    cost = np.zeros((len(births), len(heights)))
    for j, birth in enumerate(births):
        for i, (h, a) in enumerate(zip(heights, azimuth)):
            dh = abs(h - birth["height"])
            da = angle_gap(a, birth["azimuth_deg"])
            cost[j, i] = dh / .10 + da / 45.
    birth_index, leaf_index = linear_sum_assignment(cost)
    matched = []
    for j, i in zip(birth_index, leaf_index):
        dh = abs(heights[i] - births[j]["height"])
        da = angle_gap(azimuth[i], births[j]["azimuth_deg"])
        if dh <= .15 and da <= 60.:
            matched.append((int(j), int(i), float(dh), float(da)))
    return matched


def remove_leaf(program: dict, index: int) -> dict:
    output = copy.deepcopy(program)
    heights = np.cumsum(np.asarray(output["spacing"], float))
    heights = np.delete(heights, index)
    output["spacing"] = np.maximum(np.diff(np.concatenate([[0.], heights])), .005).tolist()
    for key in ("leaves", "curves", "present"):
        del output[key][index]
    return output


def render(program: dict, maize, template, tmp: Path, tag: str,
           return_spacing: bool = False):
    stem = (StemLine.from_dict(program["stem_line"])
            if program.get("stem_line") is not None else None)
    return build_override(
        maize, template, tmp / f"{tag}.xml", tmp / f"{tag}.obj",
        program["leaves"], np.asarray(program["spacing"], float),
        np.asarray(program["curves"], float), float(program["height"]),
        float(program["stem_radius"]), np.asarray(program["present"], bool),
        iters=1, stem_line=stem, curve_cap=program.get("curve_cap"),
        return_spacing=return_spacing)


def references(row: dict):
    frame = {key: np.asarray(row["input_frame"][key], float)
             for key in ("rotation", "origin")}
    raw = load_mesh(Path(row["path"]) / "plant_mesh.obj")
    real = Mesh(to_frame(raw.vertices[:, [0, 2, 1]], frame), raw.faces)
    seed = int(row["seed"])
    full = sample_surface(real, 240_000, seed=seed + 1000)
    selection = visible_reference(full, SELECT_ANGLES, 120_000, seed + 2000)
    heldout = visible_reference(full, HOLDOUT_ANGLES, 120_000, seed + 3000)
    skeleton = parse_procedural_skeleton(Path(row["path"]) / "skeleton_procedural.txt")
    return selection, heldout, skeleton_in_frame(skeleton, frame)


def score_mesh(mesh, selection: np.ndarray, heldout: np.ndarray, seed: int) -> dict:
    return {"selection": coverage(selection, to_hull(mesh, SELECT_ANGLES,
                                                     seed=seed, full=False)),
            "heldout": coverage(heldout, to_hull(mesh, HOLDOUT_ANGLES,
                                                 seed=seed, full=False))}


def evaluate_one(row: dict, maize, template, tmp: Path, programs: Path) -> dict:
    source = int(row["source_index"])
    program = json.loads((Path("reports/r316_pool_bend_programs") /
                          f"source_{source}.json").read_text())
    selection, heldout, skeleton = references(row)
    seed = int(row["seed"])
    original = score_mesh(render(program, maize, template, tmp, f"source{source}_base"),
                          selection, heldout, seed)
    expected = row["heldout_coverage"]["whorl"]
    if abs(original["heldout"]["chamfer_mm"] - expected["chamfer_mm"]) > .02:
        raise ValueError(f"source {source}: baseline held-out render mismatch")
    if abs(original["selection"]["chamfer_mm"] - program["selection"]["chamfer_mm"]) > .02:
        raise ValueError(f"source {source}: baseline selection render mismatch")
    accepted_births = [b for b in row.get("leaf_birth", []) if b["accepted"]]
    current = program
    current_score = original
    remaining = list(accepted_births)
    decisions = []
    for round_index in range(len(accepted_births)):
        matches = match_births(current, remaining)
        tested = []
        for birth_index, leaf_index, dh, da in matches:
            candidate = remove_leaf(current, leaf_index)
            metric = score_mesh(render(candidate, maize, template, tmp,
                                       f"source{source}_r{round_index}_leaf{leaf_index}"),
                                selection, heldout, seed)
            gain = current_score["selection"]["chamfer_mm"] - metric["selection"]["chamfer_mm"]
            miss_increase = (metric["selection"]["miss_5cm"]
                             - current_score["selection"]["miss_5cm"])
            tested.append({"birth_index": birth_index, "leaf_index": leaf_index,
                           "height_gap_mm": 1000 * dh, "azimuth_gap_deg": da,
                           "selection_gain_mm": gain,
                           "selection_miss_increase": miss_increase,
                           "accepted": gain >= MIN_IMPROVEMENT_MM
                           and miss_increase <= MAX_MISS_INCREASE,
                           "program": candidate, "score": metric})
        if not tested:
            break
        eligible = [t for t in tested if t["accepted"]]
        decisions.append([{k: v for k, v in t.items() if k not in ("program", "score")}
                          for t in tested])
        if not eligible:
            break
        chosen = max(eligible, key=lambda x: x["selection_gain_mm"])
        current, current_score = chosen["program"], chosen["score"]
        del remaining[chosen["birth_index"]]
    programs.mkdir(parents=True, exist_ok=True)
    (programs / f"source_{source}.json").write_text(json.dumps(current, indent=2))
    leaf_rows = [l for l in leaf_diagnosis(row, current) if l["third"] == "top"]
    return {"source_index": source, "plant": row["plant"], "genotype": row["genotype"],
            "stage": row["stage"], "real_count": int(row["skeleton_count"]),
            "base_count": len(program["leaves"]), "final_count": len(current["leaves"]),
            "births": len(accepted_births), "decisions": decisions,
            "baseline": original, "candidate": current_score,
            "organ_baseline": organ_score(program, skeleton),
            "organ_candidate": organ_score(current, skeleton),
            "s_rate_baseline": s_rate(program["leaves"], program["curves"]),
            "s_rate_candidate": s_rate(current["leaves"], current["curves"]),
            "top_real": len(leaf_rows),
            "top_missed": sum(not leaf["matched"] for leaf in leaf_rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-indices", default="")
    ap.add_argument("--out", type=Path, default=Path("reports/r321_birth_prune.json"))
    ap.add_argument("--tmp", type=Path, default=Path("_r321_birth_prune_tmp"))
    args = ap.parse_args()
    requested = ({int(v) for v in args.source_indices.split(",") if v}
                 if args.source_indices else set(SOURCES))
    rows = {int(r["source_index"]): r for r in
            json.loads(Path("reports/r316_pool_bend.json").read_text())["rows"]}
    if not requested <= set(SOURCES):
        raise ValueError("source outside frozen R321 mature cohort")
    resolved_tmp = args.tmp.resolve()
    root = Path.cwd().resolve()
    if (not resolved_tmp.is_relative_to(root) or resolved_tmp == root
            or not resolved_tmp.name.startswith("_r321_birth_prune_tmp")
            or resolved_tmp.exists()):
        raise ValueError(f"temporary directory must be a new R321 path in workspace: {resolved_tmp}")
    args.tmp.mkdir(parents=True)
    maize, template = get_maize()(), ET.parse(
        "data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    out = []
    try:
        for source in sorted(requested):
            result = evaluate_one(rows[source], maize, template, args.tmp,
                                  Path("reports/r321_birth_prune_programs"))
            out.append(result)
            args.out.write_text(json.dumps({"rows": out}, indent=2))
            print(f"{len(out)}/{len(requested)} source={source}: "
                  f"{result['base_count']} -> {result['final_count']} leaves", flush=True)
    finally:
        shutil.rmtree(resolved_tmp, ignore_errors=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
