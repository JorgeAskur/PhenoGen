"""G3: per-parameter identifiability on the visible surface.

The proposal plots pairwise descriptor distance against Chamfer over random
pairs. That mostly recovers "big plants differ from small plants" -- it is a
global statistic, while identifiability is local. Instead, perturb each
continuous per-leaf parameter alone and measure how far the surface moves,
separately over the whole mesh and over only what the camera can see.

A parameter that moves an occluded leaf is unrecoverable from a single-view
cloud regardless of its effect on the complete mesh, so the visible-surface
column is the one that bounds what any model can achieve.

Perturbations are scaled to the parameter's own empirical spread across the
corpus, so the resulting displacements are directly comparable between
parameters with different units (metres, degrees, dimensionless).

Note: this measures single-parameter sensitivity only. Parameter *combinations*
whose joint effect cancels will not show up here; that needs the Jacobian null
space, which becomes cheap once the differentiable layer exists.

Outputs reports/g3_sensitivity.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from .maize_api import get_maize

from .geom import Mesh, load_obj, sample_surface
from .visibility import load_pose, visible_mask

# Continuous per-leaf parameters that shape the blade surface.
PARAMS = [
    "leafLength", "leafWidth", "leafAngle", "droopiness", "widthTaper",
    "leafTwist", "leafCurl", "leafAzimuthDeg", "stemInclinationDeg", "distance",
    "waveLAmp", "waveLFreq", "waveRAmp", "waveRFreq",
    "surfaceNoiseAmp", "surfaceNoiseFreq", "midribWidth", "midribTipTaperStart",
    "liguleWrapLengthScale", "liguleUnfoldSharpness", "sheathOuterScale",
]
N_SAMPLE = 40_000
FRACTION_OF_STD = 0.5


def corpus_spread(xmls: list[Path]) -> dict[str, dict[str, float]]:
    """Empirical mean/std of each parameter over every leaf in the corpus."""
    vals: dict[str, list[float]] = {p: [] for p in PARAMS}
    for x in xmls:
        for leaf in ET.parse(x).getroot().iter("leaf"):
            for p in PARAMS:
                if p in leaf.attrib:
                    vals[p].append(float(leaf.attrib[p]))
    out = {}
    for p, v in vals.items():
        if not v:
            continue
        sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        out[p] = {"mean": statistics.fmean(v), "std": sd, "n": len(v)}
    return out


def perturbed_mesh(xml: Path, param: str, delta: float, tmp: Path) -> Mesh:
    """Regenerate the plant with `delta` added to `param` on every leaf."""
    tree = ET.parse(xml)
    for leaf in tree.getroot().iter("leaf"):
        if param in leaf.attrib:
            leaf.set(param, repr(float(leaf.attrib[param]) + delta))
    out_xml = tmp / f"{xml.stem}_{param}.xml"
    tree.write(out_xml)

    out_obj = tmp / f"{xml.stem}_{param}.obj"
    m = get_maize()()
    m.load_xml(str(out_xml))
    m.save_obj(str(out_obj))
    return load_obj(out_obj)


def displacement(points: np.ndarray, mesh: Mesh) -> np.ndarray:
    """Distance from each point to the nearest point on `mesh`'s surface."""
    import trimesh
    t = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    return trimesh.proximity.closest_point(t, points)[1]


def reverse_displacement(mesh_pert: Mesh, mesh_base: Mesh, n: int) -> float:
    """Mean distance from the perturbed surface back to the baseline surface.

    Needed because the forward direction alone is blind to growth: if a
    perturbation only *adds* surface (a wider blade, a longer leaf), every
    baseline point still lies on the perturbed mesh and the forward distance
    collapses to ~0. Width-like parameters are badly under-ranked without this.
    """
    import trimesh
    pts = sample_surface(mesh_pert, n, seed=11)
    t = trimesh.Trimesh(mesh_base.vertices, mesh_base.faces, process=False)
    return float(trimesh.proximity.closest_point(t, pts)[1].mean())


def run(export_dir: Path, out_json: Path, n_plants: int, tmp: Path) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    xmls = sorted(export_dir.glob("plant_*.xml"))
    spread = corpus_spread(xmls)
    xmls = xmls[:n_plants]

    per_param: dict[str, dict[str, list[float]]] = {
        p: {"full": [], "visible": []} for p in spread
    }
    vis_fracs = []

    for xml in xmls:
        base_obj = tmp / f"{xml.stem}_base.obj"
        m = get_maize()()
        m.load_xml(str(xml))
        m.save_obj(str(base_obj))
        base = load_obj(base_obj)

        pts = sample_surface(base, N_SAMPLE, seed=7)
        cam_pos, w2c = load_pose(xml.with_name(f"{xml.stem}_camera_pose.json"))
        vis = visible_mask(base, pts, cam_pos, w2c)
        vis_fracs.append(float(vis.mean()))
        print(f"{xml.stem}: {vis.mean():.1%} of sampled surface visible")

        for p, s in spread.items():
            step = s["std"] * FRACTION_OF_STD
            if step == 0.0:
                step = abs(s["mean"]) * 0.05
            if step == 0.0:
                continue
            pert = perturbed_mesh(xml, p, step, tmp)
            d = displacement(pts, pert)
            rev = reverse_displacement(pert, base, N_SAMPLE // 4)
            # symmetric: average the two directions, as Chamfer does
            per_param[p]["full"].append(0.5 * (float(d.mean()) + rev))
            if vis.any():
                per_param[p]["visible"].append(0.5 * (float(d[vis].mean()) + rev))

    rows = []
    for p, d in per_param.items():
        if not d["full"]:
            continue
        full = statistics.fmean(d["full"])
        visible = statistics.fmean(d["visible"]) if d["visible"] else float("nan")
        rows.append({
            "param": p,
            "perturbation": spread[p]["std"] * FRACTION_OF_STD or abs(spread[p]["mean"]) * 0.05,
            "corpus_std": spread[p]["std"],
            "full_surface_mm": full * 1e3,
            "visible_surface_mm": visible * 1e3,
            "visible_over_full": visible / full if full else float("nan"),
        })
    rows.sort(key=lambda r: r["visible_surface_mm"], reverse=True)

    result = {
        "n_plants": len(xmls),
        "points_sampled": N_SAMPLE,
        "perturbation": f"{FRACTION_OF_STD} x corpus std (5% of mean where std==0)",
        "mean_visible_fraction": statistics.fmean(vis_fracs),
        "ranking": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir",
                    default=r"C:/Users/csuser/Documents/ProceduralModelMaize/plant_export")
    ap.add_argument("--out", default="reports/g3_sensitivity.json")
    ap.add_argument("--plants", type=int, default=5)
    ap.add_argument("--tmp", default="_g3_tmp")
    a = ap.parse_args()

    r = run(Path(a.export_dir), Path(a.out), a.plants, Path(a.tmp))
    print(f"\nvisible fraction of surface: {r['mean_visible_fraction']:.1%}")
    print(f"\n{'parameter':22s} {'full(mm)':>10s} {'visible(mm)':>12s} {'vis/full':>9s}")
    for row in r["ranking"]:
        print(f"{row['param']:22s} {row['full_surface_mm']:10.3f} "
              f"{row['visible_surface_mm']:12.3f} {row['visible_over_full']:9.2f}")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
