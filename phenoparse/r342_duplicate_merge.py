"""Merge duplicate fitted leaves after fitting (R342).

On the reviewed local scans, a third of the fitted leaves that match no
visible leaf are duplicates: their nearest reviewed leaf is already matched
to another fitted leaf. When two fitted leaves lie within 50 mm of each other
(symmetric median centreline distance), one of them is removed if an exact
render of the program without it keeps the selection-view coverage score
within 0.25 mm and the selection-view miss fraction within 0.5 points. Only
the fitted program and the selection views are used. Protocol:
``reports/r342_protocol.md``. It passed its one MaizeField3D validation
(R343) and runs in ``phenoparse.reconstruct`` through ``merge_saved_fit``.

usage (development, on the saved scan-only R315 fits of the 36 reviewed
scans): python -m phenoparse.r342_duplicate_merge [--source-indices ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .r210_real_leaf_instances import resample_polyline
from .r303_leaf_correspondence import fitted_leaves

MERGE_DISTANCE_M = .05
MAX_SCORE_RISE_MM = .25
MAX_MISS_RISE = .005
MAX_DELETIONS = 5


def centreline_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric median distance between two resampled centrelines (m)."""
    return float(np.median(np.concatenate([cKDTree(b).query(a)[0],
                                           cKDTree(a).query(b)[0]])))


def duplicate_pairs(program: dict, threshold: float = MERGE_DISTANCE_M
                    ) -> list[tuple[float, int, int]]:
    lines = [resample_polyline(line, 64) for line in fitted_leaves(program)]
    pairs = []
    for i in range(len(lines)):
        for k in range(i + 1, len(lines)):
            distance = centreline_distance(lines[i], lines[k])
            if distance < threshold:
                pairs.append((distance, i, k))
    return sorted(pairs)


def remove_leaf(program: dict, index: int) -> dict:
    """The program without one leaf; every other leaf keeps its height."""
    output = json.loads(json.dumps(program))
    heights = np.delete(np.cumsum(np.asarray(output["spacing"], float)), index)
    output["spacing"] = np.maximum(np.diff(np.concatenate([[0.], heights])), .005).tolist()
    for key in ("leaves", "curves", "present"):
        del output[key][index]
    return output


def merge_duplicates(program: dict, render_score, baseline_score: dict,
                     threshold: float = MERGE_DISTANCE_M,
                     max_score_rise_mm: float = MAX_SCORE_RISE_MM,
                     max_miss_rise: float = MAX_MISS_RISE,
                     max_deletions: int = MAX_DELETIONS,
                     pair_finder=None) -> tuple[dict, dict, list[dict]]:
    """Scan-only duplicate removal.

    ``render_score(program)`` renders a program exactly and returns its
    selection-view coverage dict; ``baseline_score`` is that of ``program``.
    ``pair_finder(program)`` may replace the centreline pairing (R350).
    Returns the merged program, its score and the decisions taken.
    """
    current, score, decisions = program, baseline_score, []
    for _ in range(max_deletions):
        pairs = (pair_finder(current) if pair_finder is not None
                 else duplicate_pairs(current, threshold))
        candidates = sorted({i for _, a, b in pairs for i in (a, b)})
        tried = []
        for index in candidates:
            candidate = remove_leaf(current, index)
            result = render_score(candidate)
            rise = result["chamfer_mm"] - score["chamfer_mm"]
            miss = result["miss_5cm"] - score["miss_5cm"]
            tried.append({"leaf": index, "score_rise_mm": float(rise),
                          "miss_rise": float(miss),
                          "acceptable": rise <= max_score_rise_mm and miss <= max_miss_rise,
                          "program": candidate, "score": result})
        decisions.append({"pairs": [{"distance_mm": 1000 * d, "leaves": [a, b]}
                                    for d, a, b in pairs],
                          "tried": [{k: v for k, v in t.items()
                                     if k not in ("program", "score")} for t in tried]})
        acceptable = [t for t in tried if t["acceptable"]]
        if not acceptable:
            break
        best = min(acceptable, key=lambda t: t["score"]["chamfer_mm"])
        decisions[-1]["removed"] = best["leaf"]
        current, score = best["program"], best["score"]
        current["selection"] = score
    return current, score, decisions


def merge_saved_fit(program: dict, render_score, tolerance_mm: float = .02,
                    pair_finder=None) -> tuple[dict, dict]:
    """The merge on a finished fit, once its exact render reproduces the fit.

    Returns the program to export and a record for the report. A fit whose
    render does not reproduce its recorded selection score is returned
    unchanged, since the merge's tolerances are measured from that score.
    """
    baseline = render_score(program)
    recorded = (program.get("selection") or {}).get("chamfer_mm")
    if recorded is None or abs(baseline["chamfer_mm"] - recorded) > tolerance_mm:
        return program, {"applied": False, "removed": 0,
                         "reason": "the exact render does not reproduce the fitted "
                                   "selection score",
                         "recorded_mm": recorded, "rendered_mm": baseline["chamfer_mm"]}
    merged, score, decisions = merge_duplicates(program, render_score, baseline,
                                                pair_finder=pair_finder)
    return merged, {"applied": True,
                    "removed": len(program["leaves"]) - len(merged["leaves"]),
                    "selection_before": baseline, "selection_after": score,
                    "decisions": decisions}


def scan_scorer(row: dict, maize, template, tmp: Path, floor: bool = True):
    """Render-and-score on a mesh scan's selection views, as the evaluator scores.

    ``row`` is the evaluator's row for the scan: its path, input frame and
    seed rebuild the same selection-view reference without any annotation.
    ``floor=False`` scores as a fit run with ``--select-metric coverage-frame``
    (R361) did.
    """
    from .geom import Mesh, sample_surface
    from .r106_crossview_eval import SELECT_ANGLES, visible_reference
    from .r14_reconstruct import to_hull
    from .r313_coverage import coverage
    from .r314_scan_frame import to_frame
    from .r321_birth_prune import render
    from .realdata import load_mesh
    frame = {key: np.asarray(row["input_frame"][key], float) for key in ("rotation", "origin")}
    raw = load_mesh(Path(row["path"]) / "plant_mesh.obj")
    seed = int(row["seed"])
    real = Mesh(to_frame(raw.vertices[:, [0, 2, 1]], frame), raw.faces)
    selection = visible_reference(sample_surface(real, 240_000, seed=seed + 1000),
                                  SELECT_ANGLES, 120_000, seed + 2000)
    tmp.mkdir(parents=True, exist_ok=True)
    counter = iter(range(10 ** 6))

    def render_score(candidate: dict) -> dict:
        mesh = render(candidate, maize, template, tmp, f"merge_{next(counter)}")
        return coverage(selection, to_hull(mesh, SELECT_ANGLES, seed=seed, full=False),
                        floor=floor)

    render_score.selection = selection        # R346: per-leaf scan support
    return render_score


def _develop() -> None:
    """Apply the merge to the saved reviewed-scan R315 fits and score it (R342)."""
    from .maize_api import get_maize
    from .r106_crossview_eval import SELECT_ANGLES
    from .r14_reconstruct import to_hull
    from .r313_coverage import coverage
    from .r321_birth_prune import references, render
    from .r328_manual_correspondence import pair_score
    from .r330_reviewed_correspondence import model_artifacts
    from .r331_placement_oracle import source_groups
    from .scan_yaw_alignment import selection_yaw_decision

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source-indices", default="")
    parser.add_argument("--out", type=Path, default=Path("reports/r342_duplicate_merge.json"))
    parser.add_argument("--programs", type=Path,
                        default=Path("reports/r342_duplicate_merge_programs"))
    parser.add_argument("--tmp", type=Path, default=Path("_r342_merge_tmp"))
    args = parser.parse_args()
    manifest = json.loads(Path("splits/r330_reviewed_all_stages.json").read_text())
    wanted = ({int(x) for x in args.source_indices.split(",")}
              if args.source_indices else None)
    cache = np.load("data/r151_curve_state_targets.npz")
    labels = {c: np.load(f"annotations/{c}/manual_labels.npz") for c in ("r241", "r273")}
    maize = get_maize()()
    template = ET.parse(Path("data/ProcMaize_v5/archive/ProcMaize_20000.xml"))
    args.tmp.mkdir(parents=True, exist_ok=True)
    args.programs.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.out.exists():
        rows = json.loads(args.out.read_text())["rows"]
    done = {r["source_index"] for r in rows}
    for item in manifest["rows"]:
        source = int(item["source_index"])
        if (wanted is not None and source not in wanted) or source in done:
            continue
        eval_row, program = model_artifacts("r315", source)
        selection, _, _ = references(eval_row)
        seed = int(eval_row["seed"])
        counter = iter(range(10 ** 6))

        def render_score(candidate: dict) -> dict:
            mesh = render(candidate, maize, template, args.tmp,
                          f"source{source}_{next(counter)}")
            return coverage(selection, to_hull(mesh, SELECT_ANGLES, seed=seed, full=False))

        baseline = render_score(program)
        if abs(baseline["chamfer_mm"] - program["selection"]["chamfer_mm"]) > .02:
            raise ValueError(f"source {source}: baseline render does not reproduce "
                             f"{program['selection']['chamfer_mm']:.4f} mm "
                             f"({baseline['chamfer_mm']:.4f})")
        merged, merged_score, decisions = merge_duplicates(program, render_score, baseline)
        (args.programs / f"source_{source}.json").write_text(json.dumps(merged, indent=2))
        groups = source_groups(source, item, cache, labels[item["annotation_cohort"]])
        emergences = eval_row.get("emergences") or []
        scores = {}
        for name, candidate in (("r315", program), ("merged", merged)):
            guarded, decision = selection_yaw_decision(candidate, emergences)
            scores[name] = {**{k: v for k, v in pair_score(guarded, groups, .075).items()
                               if k not in ("pairs", "candidate_counts_per_manual_leaf")},
                            "yaw_applied": decision["applied"]}
        rows.append({"source_index": source, "genotype": item["genotype"],
                     "plant": item["plant"], "stage": int(item["stage"]),
                     "selection_before": baseline, "selection_after": merged_score,
                     "removed": len(program["leaves"]) - len(merged["leaves"]),
                     "decisions": decisions, "manual": scores})
        print(f"{source} {item['genotype']} stage {item['stage']}: removed "
              f"{rows[-1]['removed']}, matched {scores['r315']['matched']}->"
              f"{scores['merged']['matched']}, fitted {scores['r315']['fitted_leaves']}->"
              f"{scores['merged']['fitted_leaves']}", flush=True)
        args.out.write_text(json.dumps({"protocol": "reports/r342_protocol.md",
                                        "rows": rows}, indent=2), encoding="utf-8")
    summary = {}
    for cohort, subset in (("mature", [r for r in rows if r["stage"] == 2]), ("all", rows)):
        entry = {}
        for name in ("r315", "merged"):
            matched = sum(r["manual"][name]["matched"] for r in subset)
            fitted = sum(r["manual"][name]["fitted_leaves"] for r in subset)
            visible = sum(r["manual"][name]["manual_leaves"] for r in subset)
            entry[name] = {"matched": matched, "fitted": fitted, "visible": visible,
                           "recall": matched / visible, "precision": matched / fitted}
        entry["scans"] = len(subset)
        entry["plants_with_removal"] = sum(r["removed"] > 0 for r in subset)
        summary[cohort] = entry
    m, a = summary["mature"], summary["all"]
    summary["development_rule"] = {
        "mature_precision_rises": m["merged"]["precision"] > m["r315"]["precision"],
        "mature_matches_fall_at_most_1": m["r315"]["matched"] - m["merged"]["matched"] <= 1,
        "all_matches_fall_at_most_1": a["r315"]["matched"] - a["merged"]["matched"] <= 1}
    summary["development_rule"]["passes"] = all(summary["development_rule"].values())
    args.out.write_text(json.dumps({"protocol": "reports/r342_protocol.md",
                                    "summary": summary, "rows": rows}, indent=2),
                        encoding="utf-8")
    shutil.rmtree(args.tmp, ignore_errors=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _develop()
