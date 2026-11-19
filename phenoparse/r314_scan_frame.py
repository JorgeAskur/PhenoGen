"""Estimate the plant frame from the scan alone (R314).

Every evaluation so far placed a scan in its *annotated* skeleton's frame
before fitting: the skeleton's first stem point at the origin and its stem axis
upright (``r141_skeleton_refine_eval.mesh_in_skeleton_frame``).  In the raw
scanner frame the annotation tilts plants by a median 5° (up to 39°) and moves
the stem start a median 8 cm sideways; vertically it sits at the lowest scan
point.  A deployment only has the scan, so this module estimates the same kind
of frame from the scan:

1. a rough centre from the median of the lowest 15% of points;
2. the stem's sheath rings (R309 detector) in a wide search cone, and the
   straight line most height slices agree on, allowing up to 45° of lean;
3. a minimal rotation that stands that line upright, with the origin at the
   line's lowest point and the ground at the lowest scan point;
4. a second, standard pass in the new frame to refine the line.

Frames use the skeleton convention: ``frame = (raw - origin) @ rotation.T``.
Only the points passed in are used; the annotation is read only by
``evaluate``, to score the estimate.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .r130_stem_tilt import rotation_between
from .r309_stem_line import candidates, consensus_line

PASSES = ((.15, .30, 45.), (.07, .27, 20.))   # (search0, search_slope, max lean)


def _line(points: np.ndarray, search0: float, slope: float, max_lean: float,
          seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(direction, base point) of the consensus stem line, or None."""
    height = float(np.ptp(points[:, 1]))
    c = candidates(points, height, .7, seed=seed, search0=search0, search_slope=slope)
    inlier = consensus_line(c, max_lean_deg=max_lean, seed=seed)
    a = c[inlier]
    if len(a) < 4:
        return None
    sx, ix = np.polyfit(a[:, 0], a[:, 1], 1)
    sz, iz = np.polyfit(a[:, 0], a[:, 2], 1)
    direction = np.array([sx, 1., sz]); direction /= np.linalg.norm(direction)
    y0 = float(points[:, 1].min())
    return direction, np.array([ix + sx * y0, y0, iz + sz * y0])


def estimate_frame(points: np.ndarray, seed: int = 314) -> dict:
    """Rotation and origin that put the scan's stem upright at x = z = 0.

    Returns ``rotation`` (3×3), ``origin`` (raw coordinates), ``passes`` (how
    many ring passes succeeded; 0 means only the rough centre was used) and
    ``tilt_deg`` (the total uprighting rotation).
    """
    raw = np.asarray(points, float)
    y0 = float(raw[:, 1].min())
    low = raw[raw[:, 1] <= y0 + .15 * float(np.ptp(raw[:, 1]))]
    centre = np.median(low[:, [0, 2]], axis=0)
    rotation = np.eye(3)
    origin = np.array([centre[0], y0, centre[1]])
    passes = 0
    for search0, slope, lean in PASSES:
        frame = (raw - origin) @ rotation.T
        found = _line(frame, search0, slope, lean, seed)
        if found is None:
            break
        direction, base = found
        step = rotation_between(direction, np.array([0., 1., 0.]))
        origin = origin + base @ rotation
        rotation = step @ rotation
        passes += 1
    # ground at the lowest scan point in the final frame
    frame = (raw - origin) @ rotation.T
    origin = origin + np.array([0., frame[:, 1].min(), 0.]) @ rotation
    tilt = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
    return {"rotation": rotation, "origin": origin, "passes": passes, "tilt_deg": tilt}


def to_frame(points: np.ndarray, frame: dict) -> np.ndarray:
    return (np.asarray(points, float) - frame["origin"]) @ frame["rotation"].T


def skeleton_in_frame(skeleton, frame: dict):
    """The annotated skeleton re-expressed in an estimated frame (evaluation only)."""
    back = lambda p: np.asarray(p, float) @ skeleton.rotation + skeleton.origin
    move = lambda p: to_frame(back(p), frame)
    leaves = tuple(replace(leaf, points=move(leaf.points),
                           attachment_height=float(move(leaf.points)[0, 1]))
                   for leaf in skeleton.leaves)
    return replace(skeleton, stem=move(skeleton.stem), leaves=leaves,
                   origin=np.asarray(frame["origin"], float),
                   rotation=np.asarray(frame["rotation"], float))


def compare_frames(frame: dict, skeleton) -> dict:
    """How far an estimated frame is from the annotated one."""
    up_est = frame["rotation"].T @ np.array([0., 1., 0.])
    up_sk = skeleton.rotation.T @ np.array([0., 1., 0.])
    tilt_err = float(np.degrees(np.arccos(np.clip(up_est @ up_sk, -1., 1.))))
    # estimated origin expressed in the annotated frame
    o = (frame["origin"] - skeleton.origin) @ skeleton.rotation.T
    return {"tilt_error_deg": tilt_err, "origin_offset_xz_m": float(np.hypot(o[0], o[2])),
            "origin_offset_y_m": float(o[1])}


def evaluate(rows: list[dict], seed_offset: int = 0) -> list[dict]:
    """Score the estimate against the annotation and the full-scan stem rings."""
    from .geom import sample_surface
    from .r106_crossview_eval import SELECT_ANGLES, visible_reference
    from .r140_skeleton_targets import parse_procedural_skeleton
    from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
    from .r309_stem_line import reference_stem_line
    from .realdata import load_mesh
    from .geom import Mesh

    out = []
    for row in rows:
        seed = 203000 + int(row["source_index"]) + seed_offset
        folder = Path(row["path"])
        sk = parse_procedural_skeleton(folder / "skeleton_procedural.txt")
        mesh = load_mesh(folder / "plant_mesh.obj")
        raw_mesh = Mesh(mesh.vertices[:, [0, 2, 1]], mesh.faces)
        # the input a deployment would see: selection views about the scanner axis
        full_raw = sample_surface(raw_mesh, 240_000, seed=seed + 1000)
        selection_raw = visible_reference(full_raw, SELECT_ANGLES, 120_000, seed + 2000)
        frame = estimate_frame(selection_raw, seed=seed)
        rec = {"source": row["source_index"], "genotype": row["genotype"],
               "stage": row["stage"], "passes": frame["passes"],
               "tilt_deg": frame["tilt_deg"], **compare_frames(frame, sk)}
        # distance from the estimated origin to the real stem, measured by rings
        # in the full ten-view scan in the annotated frame
        full_sk = sample_surface(mesh_in_skeleton_frame(folder / "plant_mesh.obj", sk),
                                 240_000, seed=seed + 1000)
        rings = reference_stem_line(full_sk, float(np.ptp(full_sk[:, 1])))
        o = (frame["origin"] - sk.origin) @ sk.rotation.T
        if len(rings) >= 3:
            low = rings[np.argsort(rings[:, 0])[:3]]
            ring_base = np.median(low[:, 1:3], axis=0)
            rec["origin_to_stem_ring_m"] = float(np.hypot(o[0] - ring_base[0], o[2] - ring_base[1]))
            rec["annotation_to_stem_ring_m"] = float(np.hypot(*ring_base))
            # stem direction from the full-scan rings, compared with both frames
            if np.ptp(rings[:, 0]) > .2:
                sx = np.polyfit(rings[:, 0], rings[:, 1], 1)[0]
                sz = np.polyfit(rings[:, 0], rings[:, 2], 1)[0]
                ring_up = np.array([sx, 1., sz]) / np.linalg.norm([sx, 1., sz])
                ring_up_raw = sk.rotation.T @ ring_up
                up_est = frame["rotation"].T @ np.array([0., 1., 0.])
                up_sk = sk.rotation.T @ np.array([0., 1., 0.])
                angle = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1., 1.))))
                rec["tilt_vs_rings_deg"] = angle(up_est, ring_up_raw)
                rec["annotation_tilt_vs_rings_deg"] = angle(up_sk, ring_up_raw)
        out.append(rec)
        print(rec["source"], rec["genotype"], rec["stage"],
              f"tilt {rec['tilt_deg']:.1f} err {rec['tilt_error_deg']:.1f} deg",
              f"origin vs annotation {1000 * rec['origin_offset_xz_m']:.0f} mm",
              f"vs stem rings {1000 * rec.get('origin_to_stem_ring_m', np.nan):.0f} mm",
              f"(annotation vs rings {1000 * rec.get('annotation_to_stem_ring_m', np.nan):.0f} mm)",
              flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("splits/r311_attach_tuning.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = evaluate(json.loads(args.manifest.read_text())["rows"])
    key = lambda k: [r[k] for r in rows if k in r]
    summary = {
        "n": len(rows),
        "tilt_error_deg_median": float(np.median(key("tilt_error_deg"))),
        "tilt_error_deg_p90": float(np.percentile(key("tilt_error_deg"), 90)),
        "origin_vs_annotation_mm_median": 1000 * float(np.median(key("origin_offset_xz_m"))),
        "origin_vs_stem_rings_mm_median": 1000 * float(np.median(key("origin_to_stem_ring_m"))),
        "origin_vs_stem_rings_mm_p90": 1000 * float(np.percentile(key("origin_to_stem_ring_m"), 90)),
        "annotation_vs_stem_rings_mm_median": 1000 * float(np.median(key("annotation_to_stem_ring_m"))),
        "tilt_vs_rings_deg_median": float(np.median(key("tilt_vs_rings_deg"))),
        "tilt_vs_rings_deg_p90": float(np.percentile(key("tilt_vs_rings_deg"), 90)),
        "annotation_tilt_vs_rings_deg_median": float(np.median(key("annotation_tilt_vs_rings_deg"))),
        "annotation_tilt_vs_rings_deg_p90": float(np.percentile(key("annotation_tilt_vs_rings_deg"), 90)),
        "no_ring_line": int(sum(r["passes"] == 0 for r in rows))}
    print(json.dumps(summary, indent=1))
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
