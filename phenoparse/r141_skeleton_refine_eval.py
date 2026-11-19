"""Held-out-view test of skeleton-assisted per-leaf placement refinement."""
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

from .geom import Mesh, sample_surface
from .maize_api import get_maize
from .model import MAX_LEAVES
from .precompute import MEAN
from .r2_smoke import prepare
from .r14_reconstruct import compare, to_hull
from .r25_place_eval import build
from .r80_fine_refine import decode_count
from .r103_integrated_eval import load_models
from .r106_crossview_eval import HOLDOUT_ANGLES, SELECT_ANGLES, visible_reference
from .r115_phyllotaxy import regularize_azimuths
from .r140_skeleton_targets import (circular_blend_deg, monotone_match,
                                    parse_procedural_skeleton,
                                    transform_to_skeleton_frame)
from .realdata import load_mesh

STRENGTHS = (0.25, 0.5, 0.75, 1.0)
MODES = ("direction", "full")


def mesh_in_skeleton_frame(path: Path, skeleton) -> Mesh:
    raw = load_mesh(path)
    yup = raw.vertices[:, [0, 2, 1]]
    return Mesh(transform_to_skeleton_frame(yup, skeleton), raw.faces)


def placement_refine(leaves: list[dict], spacing: np.ndarray, targets,
                     strength: float, mode: str,
                     default_droopiness: float) -> tuple[list[dict], np.ndarray, list[tuple[int, int]]]:
    out = copy.deepcopy(leaves)
    dist = np.asarray(spacing, float).copy()
    heights = np.cumsum(dist)
    pairs = monotone_match(heights, targets)
    if not pairs:
        return out, dist, pairs
    top = max(float(heights[-1]), 1e-4)
    revised = heights.copy()
    for pred_index, target_index in pairs:
        target = targets[target_index]
        out[pred_index]["leafAzimuthDeg"] = circular_blend_deg(
            out[pred_index]["leafAzimuthDeg"], target.azimuth_deg, strength)
        revised[pred_index] = ((1.0 - strength) * heights[pred_index]
                               + strength * np.clip(target.attachment_fraction, 0, 1) * top)
        if mode == "full":
            out[pred_index]["leafAngle"] = float(np.clip(
                (1.0 - strength) * out[pred_index]["leafAngle"]
                + strength * target.elevation_deg, -10.0, 100.0))
            ratio = np.clip(target.length / max(out[pred_index]["leafLength"], 1e-4),
                            0.55, 1.8)
            out[pred_index]["leafLength"] = float(out[pred_index]["leafLength"]
                                                   * ratio ** strength)
            current = float(out[pred_index].get("droopiness", default_droopiness))
            out[pred_index]["droopiness"] = float((1.0 - strength) * current
                                                    + strength * target.droopiness)
    # Maintain the biological leaf order and a small positive internode.
    revised = np.maximum.accumulate(revised + np.arange(len(revised)) * 0.002)
    dist = np.maximum(np.diff(np.concatenate([[0.0], revised])), 0.005)
    return out, dist, pairs


def parameter_errors(leaves, spacing, targets, pairs):
    heights = np.cumsum(spacing)
    if not pairs:
        return {"matched": 0}
    dh, da, de, dl = [], [], [], []
    top = max(float(heights[-1]), 1e-6)
    for i, j in pairs:
        target = targets[j]
        dh.append(abs(heights[i] / top - np.clip(target.attachment_fraction, 0, 1)))
        da.append(abs((leaves[i]["leafAzimuthDeg"] - target.azimuth_deg + 180) % 360 - 180))
        de.append(abs(leaves[i]["leafAngle"] - target.elevation_deg))
        dl.append(abs(leaves[i]["leafLength"] - target.length))
    return {"matched": len(pairs), "attachment_fraction_mae": float(np.mean(dh)),
            "azimuth_mae_deg": float(np.mean(da)),
            "elevation_mae_deg": float(np.mean(de)),
            "length_mae_mm": float(1000 * np.mean(dl))}


def score(reference, maize, template, tmp, tag, height, angles, leaves, spacing, seed):
    mesh = build(maize, template, tmp / f"{tag}.xml", tmp / f"{tag}.obj",
                 leaves, spacing, height)
    generated = to_hull(mesh, angles, seed=seed, full=False)
    return compare(reference, generated)


def summarize(rows):
    out = {"n": len(rows), "changed": sum(r["selected"]["mode"] != "baseline" for r in rows),
           "count_error_mae": float(np.mean([abs(r["predicted_count"] - r["skeleton_count"])
                                              for r in rows])) if rows else 0.0}
    for split in ("selection", "heldout"):
        out[split] = {}
        for key in ("baseline", "refined"):
            vals = [r[split][key] for r in rows]
            out[split][key] = {
                "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in vals])),
                "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in vals])),
                "completeness_median": float(np.median([x["completeness_10mm"] for x in vals])),
                "accuracy_median": float(np.median([x["accuracy_10mm"] for x in vals])),
            }
        delta = np.asarray([r[split]["refined"]["chamfer_mm"]
                            - r[split]["baseline"]["chamfer_mm"] for r in rows])
        out[split].update(wins=int(np.sum(delta < -1e-9)), losses=int(np.sum(delta > 1e-9)),
                          ties=int(np.sum(np.abs(delta) <= 1e-9)),
                          relative_median_improvement=float(1 - out[split]["refined"]["chamfer_median_mm"]
                                                             / out[split]["baseline"]["chamfer_median_mm"]))
    for stage in ("early", "middle", "mature"):
        sub = [r for r in rows if r["stage"] == stage]
        if sub:
            out[stage] = {"n": len(sub),
                          "baseline_median_mm": float(np.median([r["heldout"]["baseline"]["chamfer_mm"] for r in sub])),
                          "refined_median_mm": float(np.median([r["heldout"]["refined"]["chamfer_mm"] for r in sub]))}
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="reports/r103_integrated_development.json")
    ap.add_argument("--ar", type=Path, default=Path("checkpoints/r99_real_adapted.pt"))
    ap.add_argument("--r88", type=Path, default=Path("checkpoints/r88_stage_gated.pt"))
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--out", default="reports/r141_skeleton_refine_eval.json")
    ap.add_argument("--tmp", default="_r141_skeleton_tmp")
    ap.add_argument("--reference-points", type=int, default=120_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    source = json.loads(Path(args.records).read_text())["rows"]
    records = [r for r in source if (Path(r["path"]) / "skeleton_procedural.txt").exists()
               and (Path(r["path"]) / "topology.txt").read_text().strip().lower() == "true"]
    records = records[:args.limit or None]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ar, _, _ = load_models(args.ar, args.r88, device)
    maize, template = get_maize()(), ET.parse(args.template)
    proto = template.getroot().find("Tiller/leaves/leaf")
    default_droop = float(proto.attrib.get("droopiness", -70.0))
    tmp = Path(args.tmp); tmp.mkdir(exist_ok=True)
    output = Path(args.out)
    rows = json.loads(output.read_text()).get("rows", []) if args.resume and output.exists() else []
    done = {r["path"] for r in rows}
    for index, record in enumerate(records):
        if record["path"] in done:
            continue
        folder = Path(record["path"])
        skeleton = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        mesh = mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton)
        full = sample_surface(mesh, args.reference_points * 2, seed=record["seed"] + 1000)
        selection_ref = visible_reference(full, SELECT_ANGLES, args.reference_points,
                                          record["seed"] + 2000)
        heldout_ref = visible_reference(full, HOLDOUT_ANGLES, args.reference_points,
                                        record["seed"] + 3000)
        points = prepare(mesh, SELECT_ANGLES, seed=record["seed"])
        xyz = torch.from_numpy(points).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            context = ar.encode_context(xyz)
            generated = ar.greedy_from_context(ar.memory(*context), context[0], context[2],
                                                point_xyz=context[4])
        param = generated["param"][0].float().cpu().numpy()
        count = int(np.clip(context[2][0].argmax().item(), 1, MAX_LEAVES))
        leaves, spacing = decode_count(param, count, MEAN["leafTwist"])
        leaves, _ = regularize_azimuths(leaves, 0.25)
        height = float(np.ptp(mesh.vertices[:, 1]))
        baseline_select = score(selection_ref, maize, template, tmp, f"b_s_{index}",
                                height, SELECT_ANGLES, leaves, spacing, record["seed"])
        candidates = [{"mode": "baseline", "strength": 0.0, "metrics": baseline_select,
                       "leaves": leaves, "spacing": spacing, "pairs": monotone_match(np.cumsum(spacing), skeleton.leaves)}]
        for mode in MODES:
            for strength in STRENGTHS:
                refined, dist, pairs = placement_refine(leaves, spacing, skeleton.leaves,
                                                        strength, mode, default_droop)
                values = score(selection_ref, maize, template, tmp,
                               f"{mode[0]}_{index}_{int(100*strength)}", height,
                               SELECT_ANGLES, refined, dist, record["seed"])
                candidates.append({"mode": mode, "strength": strength, "metrics": values,
                                   "leaves": refined, "spacing": dist, "pairs": pairs})
        chosen = min(candidates, key=lambda x: x["metrics"]["chamfer_mm"])
        baseline_hold = score(heldout_ref, maize, template, tmp, f"b_h_{index}", height,
                              HOLDOUT_ANGLES, leaves, spacing, record["seed"])
        refined_hold = baseline_hold if chosen["mode"] == "baseline" else score(
            heldout_ref, maize, template, tmp, f"r_h_{index}", height, HOLDOUT_ANGLES,
            chosen["leaves"], chosen["spacing"], record["seed"])
        base_pairs = candidates[0]["pairs"]
        row = {k: record[k] for k in ("path", "plant", "genotype", "stage", "seed")}
        row.update(predicted_count=count, skeleton_count=len(skeleton.leaves),
                   selected={"mode": chosen["mode"], "strength": chosen["strength"]},
                   selection={"baseline": baseline_select, "refined": chosen["metrics"]},
                   heldout={"baseline": baseline_hold, "refined": refined_hold},
                   placement={"baseline": parameter_errors(leaves, spacing, skeleton.leaves, base_pairs),
                              "refined": parameter_errors(chosen["leaves"], chosen["spacing"],
                                                          skeleton.leaves, chosen["pairs"])},
                   candidates=[{"mode": c["mode"], "strength": c["strength"],
                                "metrics": c["metrics"]} for c in candidates])
        rows.append(row)
        payload = {"protocol": "reports/r140_skeleton_refine_protocol.md",
                   "summary": summarize(rows), "rows": rows}
        output.write_text(json.dumps(payload, indent=2))
        print(f"{len(rows)}/{len(records)} {record['stage']:6s} {record['genotype']:6s} "
              f"n {count}/{len(skeleton.leaves)} {chosen['mode']} {chosen['strength']:.2f} "
              f"select {baseline_select['chamfer_mm']:.2f}->{chosen['metrics']['chamfer_mm']:.2f} "
              f"held {baseline_hold['chamfer_mm']:.2f}->{refined_hold['chamfer_mm']:.2f}", flush=True)
    result = {"protocol": "reports/r140_skeleton_refine_protocol.md",
              "summary": summarize(rows), "rows": rows}
    output.write_text(json.dumps(result, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
