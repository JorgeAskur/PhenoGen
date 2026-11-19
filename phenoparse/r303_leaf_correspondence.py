"""Organ-level evaluation: does each fitted leaf match one real leaf?

Chamfer asks only whether every point has *some* nearby point on the other
surface.  It is indifferent to which fitted leaf covers which real leaf, so one
crumpled leaf can serve the points of two.  This metric matches fitted leaves to
the real skeleton's leaf traces one-to-one (Hungarian assignment, same skeleton
frame the fit works in, yaw searched identically for every condition) and scores
each matched pair:

* ordered error -- mean distance between the two centrelines compared point by
  point from base to tip, so shape and orientation both count;
* matched-nearest error -- mean distance from each real trace point to the
  nearest point of its matched fitted leaf, which tolerates partial traces;
* recall / precision -- real and fitted leaves matched within ``cap``;
* trait errors -- length, base elevation and azimuth of matched pairs.

Skeleton traces come from the same carved hulls, so this is not independent of
the observation; it is independent of the Chamfer objective.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

# Must precede any model import: the R151/R99 checkpoints carry 32 leaf slots.
os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .r140_skeleton_targets import parse_procedural_skeleton
from .r210_real_leaf_instances import resample_polyline
from .r301_leaf_shape_audit import is_s, leaf_shape, program_centerline
from .r302_shape_visual import centerlines

N = 12


def real_leaves(folder: Path) -> list[np.ndarray]:
    """Skeleton leaf traces, oriented base to tip."""
    return real_leaves_from_skeleton(
        parse_procedural_skeleton(folder / 'skeleton_procedural.txt'))


def organ_score(program: dict, skeleton) -> dict:
    """Leaf-level metrics of one program against a parsed skeleton.

    ``program`` needs leaves, curves, height, stem_radius, and the spacing that
    produced its rendered mesh, so the proxy matches the scored geometry.
    """
    return score(fitted_leaves(program), real_leaves_from_skeleton(skeleton))


def real_leaves_from_skeleton(skeleton) -> list[np.ndarray]:
    out = []
    for leaf in skeleton.leaves:
        pts = np.asarray(leaf.points, dtype=float)
        anchor = np.array([0., leaf.attachment_height, 0.])
        first = np.hypot(np.linalg.norm(pts[0, [0, 2]]), pts[0, 1] - anchor[1])
        last = np.hypot(np.linalg.norm(pts[-1, [0, 2]]), pts[-1, 1] - anchor[1])
        out.append(resample_polyline(pts if first <= last else pts[::-1], N))
    return out


def fitted_leaves(program: dict) -> list[np.ndarray]:
    lines, _ = centerlines(program)
    if program.get("stem_line") is not None:
        # R309: the rendered stem follows a measured line; move each leaf to
        # where it leaves that stem.
        from .r309_stem_line import StemLine
        stem = StemLine.from_dict(program["stem_line"])
        lines = [line + np.array([*stem([line[0, 1]])[0][:1], 0.,
                                  *stem([line[0, 1]])[0][1:]]) for line in lines]
    return [resample_polyline(line, N) for line in lines]


def rotate(lines: list[np.ndarray], degrees: float) -> list[np.ndarray]:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    out = []
    for line in lines:
        r = line.copy()
        r[:, 0], r[:, 2] = c * line[:, 0] - s * line[:, 2], s * line[:, 0] + c * line[:, 2]
        out.append(r)
    return out


def traits(line: np.ndarray) -> tuple[float, float, float]:
    length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    head = line[min(3, len(line) - 1)] - line[0]
    elevation = math.degrees(math.atan2(head[1], np.linalg.norm(head[[0, 2]]) + 1e-9))
    azimuth = math.degrees(math.atan2(head[2], head[0]))
    return length, elevation, azimuth


def match(fitted, real, cap):
    ordered = np.array([[np.linalg.norm(f - r, axis=1).mean() for r in real]
                        for f in fitted]) if fitted and real else np.zeros((0, 0))
    size = max(len(fitted), len(real))
    cost = np.full((size, size), cap)
    cost[:len(fitted), :len(real)] = np.minimum(ordered, cap)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(i, j) for i, j in zip(rows, cols)
             if i < len(fitted) and j < len(real) and ordered[i, j] < cap]
    return pairs, ordered, float(cost[rows, cols].sum())


def score(fitted, real, cap=.15, yaw_steps=24):
    best = None
    for k in range(yaw_steps):
        rotated = rotate(fitted, 360. * k / yaw_steps)
        pairs, ordered, total = match(rotated, real, cap)
        if best is None or total < best[0]:
            best = (total, rotated, pairs, ordered)
    _, rotated, pairs, ordered = best
    near, dl, de, da = [], [], [], []
    for i, j in pairs:
        near.append(cKDTree(resample_polyline(rotated[i], 48)).query(real[j])[0].mean())
        (lf, ef, af), (lr, er, ar) = traits(rotated[i]), traits(real[j])
        dl.append(abs(lf - lr)), de.append(abs(ef - er))
        da.append(abs((af - ar + 180.) % 360. - 180.))
    matched = len(pairs)
    return {'ordered_mm': 1000 * float(np.mean([ordered[i, j] for i, j in pairs])) if pairs else None,
            'nearest_mm': 1000 * float(np.mean(near)) if near else None,
            'recall': matched / max(len(real), 1),
            'precision': matched / max(len(fitted), 1),
            'length_err_mm': 1000 * float(np.mean(dl)) if dl else None,
            'elevation_err_deg': float(np.mean(de)) if de else None,
            'azimuth_err_deg': float(np.mean(da)) if da else None,
            'n_fitted': len(fitted), 'n_real': len(real)}


def prefit_programs(rows: list[dict], template: Path, tmp: Path) -> dict[int, dict]:
    """The network's program in the rendered frame, before any fitting."""
    import xml.etree.ElementTree as ET

    import torch

    from .maize_api import get_maize
    from .r2_smoke import prepare
    from .r103_integrated_eval import load_models
    from .r106_crossview_eval import SELECT_ANGLES
    from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
    from .r146_state_real_train import load_state_model
    from .r155_spline_override_eval import build_override
    from .r163_count_match_eval import joint_program
    from .r187_multihypothesis_refine_eval import predict_inputs

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_model = load_state_model(Path('checkpoints/r151_curve_state.pt'), device).eval()
    initial, _, _ = load_models(Path('checkpoints/r99_real_adapted.pt'),
                                Path('checkpoints/r88_stage_gated.pt'), device)
    maize, tree = get_maize()(), ET.parse(template)
    stem_radius = float(tree.getroot().find('Tiller').attrib.get('radius', .012))
    tmp.mkdir(parents=True, exist_ok=True)
    out = {}
    for row in rows:
        folder = Path(row['path'])
        skeleton = parse_procedural_skeleton(folder / 'skeleton_procedural.txt')
        mesh = mesh_in_skeleton_frame(folder / 'plant_mesh.obj', skeleton)
        height = float(np.ptp(mesh.vertices[:, 1]))
        points = prepare(mesh, SELECT_ANGLES, seed=int(row['seed']))
        with torch.no_grad():
            parameter, state = predict_inputs(state_model, initial, points, device)
        leaves, spacing, curves, present = joint_program(
            parameter, state, int(row['selected_count']), 1., .5)
        _, spacing = build_override(maize, tree, tmp / 'p.xml', tmp / 'p.obj', leaves,
                                    spacing, curves, height, stem_radius, present,
                                    iters=5, return_spacing=True)
        out[int(row['source_index'])] = {
            'leaves': leaves, 'spacing': np.asarray(spacing).tolist(),
            'curves': np.asarray(curves).tolist(), 'height': height,
            'stem_radius': stem_radius}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True,
                        help='evaluator JSON supplying scans, counts and Chamfer')
    parser.add_argument('--conditions', nargs='+', required=True,
                        help='name=program_dir; the name "prefit" builds network programs')
    parser.add_argument('--template', type=Path,
                        default=Path('data/ProcMaize_v5/archive/ProcMaize_20000.xml'))
    parser.add_argument('--chamfer', nargs='*', default=[],
                        help='name=evaluator JSON with held-out Chamfer for a condition')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.run.read_text())['rows']
    chamfer = {}
    for item in args.chamfer:
        name, path = item.split('=', 1)
        chamfer[name] = {r['source_index']: r['heldout']['whorl']['chamfer_mm']
                         for r in json.loads(Path(path).read_text())['rows']}
    results = {}
    for item in args.conditions:
        name, source = item.split('=', 1)
        programs = (prefit_programs(rows, args.template, Path('_r303_tmp'))
                    if source == 'prefit' else
                    {r['source_index']: json.loads(
                        (Path(source) / f"source_{r['source_index']}.json").read_text())
                     for r in rows})
        per = []
        for row in rows:
            program = programs[row['source_index']]
            fitted = fitted_leaves(program)
            real = real_leaves(Path(row['path']))
            s = score(fitted, real)
            s['source_index'] = row['source_index']
            s['stage'] = row['stage']
            s['s_rate'] = float(np.mean([
                is_s(leaf_shape(program_centerline(l, c)), 20.)['any'] for l, c in
                zip(program['leaves'], np.asarray(program['curves']).reshape(-1, 9))]))
            if name in chamfer:
                s['heldout_chamfer_mm'] = chamfer[name][row['source_index']]
            per.append(s)
        results[name] = per
    args.out.write_text(json.dumps(results, indent=2))

    keys = [('heldout_chamfer_mm', 'Chamfer', '{:6.2f}'), ('ordered_mm', 'ordered', '{:6.1f}'),
            ('nearest_mm', 'nearest', '{:6.1f}'), ('recall', 'recall', '{:6.0%}'),
            ('precision', 'precis.', '{:6.0%}'), ('length_err_mm', 'len err', '{:6.0f}'),
            ('elevation_err_deg', 'elev err', '{:7.1f}'), ('azimuth_err_deg', 'azim err', '{:7.1f}'),
            ('s_rate', 'S-rate', '{:6.0%}')]
    print(f"{'condition':<14} " + ' '.join(f'{label:>8}' for _, label, _ in keys))
    for name, per in results.items():
        cells = []
        for key, _, fmt in keys:
            values = [p[key] for p in per if p.get(key) is not None]
            cells.append(f'{fmt.format(np.mean(values)):>8}' if values else f"{'-':>8}")
        print(f'{name:<14} ' + ' '.join(cells))
    names = list(results)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            x = np.array([p['ordered_mm'] or np.nan for p in results[names[a]]])
            y = np.array([p['ordered_mm'] or np.nan for p in results[names[b]]])
            ok = ~np.isnan(x) & ~np.isnan(y)
            print(f'  ordered error, {names[b]} vs {names[a]}: better on '
                  f'{int((y[ok] < x[ok]).sum())}/{ok.sum()} scans')


if __name__ == '__main__':
    main()
