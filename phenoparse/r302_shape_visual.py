"""Fitted leaf centerlines over the real scan, current best vs real-leaf restriction.

Centerlines come from the native-style proxy (median 4 mm from the exact mesh in
the rendered frame, R293), which lives in the same skeleton frame the fit uses,
so they overlay the real scan without re-alignment.  S-shaped leaves (R301
definition) are drawn in red.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .geom import sample_surface
from .r140_skeleton_targets import parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r169_continuous_refine import _physical_arrays
from .r293_differentiable_native import native_surface_points
from .r301_leaf_shape_audit import is_s, leaf_shape, program_centerline

REAL, GOOD, BAD = "#b9c0bb", "#0f6b5c", "#c2412d"
STAGE = {0: "early", 1: "mid", 2: "mature"}


def centerlines(program: dict) -> tuple[np.ndarray, list[bool]]:
    leaves, curves = program["leaves"], np.asarray(program["curves"]).reshape(-1, 9)
    base = _physical_arrays(leaves, np.asarray(program["spacing"]), curves,
                            torch.device("cpu"))
    angle = lambda key: torch.deg2rad(torch.tensor(
        [float(x.get(key, 0.)) for x in leaves], dtype=torch.float32))
    with torch.no_grad():
        points = native_surface_points(
            base["length"], base["width"], base["elevation"], base["azimuth"],
            torch.as_tensor(np.asarray(program["spacing"]), dtype=torch.float32),
            base["curves"], base["taper"], program["height"], program["stem_radius"],
            angle("leafTwist"), angle("stemInclinationDeg"), include_stem=False,
            droop=base["droop"], exponent=base["exponent"],
            side=base["side"])            # R353: native leaves use their own midrib
    lines = points.reshape(len(leaves), 24, 5, 3)[:, :, 2].numpy()
    flags = [bool(is_s(leaf_shape(program_centerline(l, c)), 20.)["any"])
             for l, c in zip(leaves, curves)]
    return lines, flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="15,659,26")
    parser.add_argument("--base", type=Path, default=Path("reports/r302_dev_base.json"))
    parser.add_argument("--new", type=Path, default=Path("reports/r302_dev_shape.json"))
    parser.add_argument("--base-programs", type=Path,
                        default=Path("reports/r302_dev_base_programs"))
    parser.add_argument("--new-programs", type=Path,
                        default=Path("reports/r302_dev_shape_programs"))
    parser.add_argument("--out", type=Path, default=Path("reports/r302_shape_visual.png"))
    args = parser.parse_args()

    results = [{r["source_index"]: r for r in json.loads(path.read_text())["rows"]}
               for path in (args.base, args.new)]
    sources = [int(x) for x in args.sources.split(",")]
    fig, axes = plt.subplots(len(sources), 2, figsize=(9.6, 4.9 * len(sources)),
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for column, title in enumerate(("Current best (free leaf shape)",
                                    "Real-leaf shape restriction")):
        axes[0, column].set_title(title, fontweight="bold", fontsize=12, pad=8)
    for row_index, source in enumerate(sources):
        row = results[0][source]
        folder = Path(row["path"])
        skeleton = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        real = sample_surface(mesh_in_skeleton_frame(folder / "plant_mesh.obj", skeleton),
                              60_000, seed=1)
        drawn = []
        for column, (programs, result) in enumerate(
                ((args.base_programs, results[0]), (args.new_programs, results[1]))):
            program = json.loads((programs / f"source_{source}.json").read_text())
            lines, flags = centerlines(program)
            ax = axes[row_index, column]
            ax.scatter(real[:, 0], real[:, 1], s=.3, c=REAL, alpha=.35, linewidths=0,
                       rasterized=True)
            for line, s_shaped in zip(lines, flags):
                ax.plot(line[:, 0], line[:, 1], color=BAD if s_shaped else GOOD,
                        lw=2.2 if s_shaped else 1.6, solid_capstyle="round")
            drawn.append(lines.reshape(-1, 3))
            held = result[source]["heldout"]["whorl"]["chamfer_mm"]
            label = (f"Chamfer {held:.1f} mm   ·   {sum(flags)}/{len(flags)} "
                     "leaves S-shaped")
            organ = result[source].get("organ", {}).get("final")
            if organ:
                label += (f"\nleaf shape error {organ['ordered_mm']:.0f} mm   ·   "
                          f"leaf angle error {organ['elevation_err_deg']:.0f}°")
            ax.set_xlabel(label, fontsize=10.5,
                          color=BAD if sum(flags) else GOOD, labelpad=5)
        stacked = np.concatenate([real] + drawn)
        x_lo, x_hi = np.quantile(stacked[:, 0], [.003, .997])
        y_lo, y_hi = np.quantile(stacked[:, 1], [.001, .999])
        pad = .05 * max(x_hi - x_lo, y_hi - y_lo)
        for ax in axes[row_index]:
            ax.set_xlim(x_lo - pad, x_hi + pad)
            ax.set_ylim(y_lo - pad, y_hi + pad)
            ax.set_aspect("equal")
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#d8ddd8")
        axes[row_index, 0].set_ylabel(
            f"{row['genotype']} · {STAGE[row['stage']]}\nsource {source}",
            fontsize=10.5, fontweight="bold", labelpad=10)
    fig.suptitle("Fitted leaf centerlines (side view) over the real scan  ·  "
                 "red = S-shaped leaf", fontsize=11.5, color="#3b4442")
    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
