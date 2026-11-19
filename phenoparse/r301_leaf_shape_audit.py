"""How often are fitted leaves S-shaped, and does the optimiser make them so?

A leaf counts as S-shaped in a plane when its cumulative bending angle, followed
from base to tip, both rises by at least ``threshold`` degrees and falls by at
least ``threshold`` degrees somewhere along its length: it bends one way and
then substantially back.  Using run-up and drawdown of the cumulative turn,
rather than summing signed turns, keeps small zig-zag jitter in real skeleton
traces from registering as S-shapes.

Two planes are checked.  The profile plane (horizontal reach against height)
catches a leaf that droops and then curls up again; the plan plane (reach
against sideways offset) catches a leaf that wiggles left and right.

Three populations use the same definition and the same 12-point arc-length
resampling:

* real leaves traced from the voxel skeletons (R210), high-confidence only;
* the network's program before any fitting, at the count R294 selected;
* the final R294 program after count search, balanced and whorl refinement.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from .r210_real_leaf_instances import resample_polyline

ANCHOR = np.array([0., 1 / 3, 2 / 3, 1.])


def _basis(samples: int = 24) -> np.ndarray:
    knot = np.r_[np.zeros(4), np.linspace(0., 1., 6)[1:-1], np.ones(4)]
    return BSpline(knot, np.eye(8), 3)(np.linspace(0., 1., samples))


BASIS = _basis()


def program_centerline(leaf: dict, curve: np.ndarray,
                       stem_radius: float = .012) -> np.ndarray:
    """Leaf centerline as the native spline override builds it.

    Four anchors (base, 1/3, 2/3, tip) carry the straight chord at the leaf's
    elevation plus the per-anchor curve offsets; they are interpolated to eight
    controls and evaluated as an open-uniform cubic B-spline, as in Maize.cpp.
    Returned as (sideways, up, outward) so the vertical axis is y, matching the
    skeleton frame of the real traces.
    """
    if leaf.get('leafModel') == 'native':
        # R353: the generator's own midrib; ``curve`` is unused.
        from .r353_native_leaf import leaf_shape, native_centerline
        exponent, side = leaf_shape(leaf)
        center = native_centerline(float(leaf['leafLength']), float(leaf['leafAngle']),
                                   float(leaf['droopiness']), stem_radius,
                                   samples=len(BASIS), exponent=exponent, side_deg=side)
        return np.stack([center[:, 0], center[:, 2], center[:, 1]], axis=1)
    length = float(leaf['leafLength'])
    elevation = math.radians(float(leaf['leafAngle']))
    curve = np.asarray(curve, dtype=float).reshape(3, 3)
    anchors = np.zeros((4, 3))
    anchors[0, 1] = stem_radius
    anchors[1:, 0] = length * curve[:, 2]
    anchors[1:, 1] = stem_radius + length * (ANCHOR[1:] * math.cos(elevation)
                                             + curve[:, 0])
    anchors[1:, 2] = length * (ANCHOR[1:] * math.sin(elevation) + curve[:, 1])
    fraction = np.linspace(0., 1., 8)
    index = np.clip(np.searchsorted(ANCHOR, fraction, side='right'), 1, 3)
    mix = ((fraction - ANCHOR[index - 1])
           / (ANCHOR[index] - ANCHOR[index - 1]))[:, None]
    controls = anchors[index - 1] * (1 - mix) + anchors[index] * mix
    center = BASIS @ controls                         # (lateral, radial, up)
    return np.stack([center[:, 0], center[:, 2], center[:, 1]], axis=1)


def _excursions(xy: np.ndarray) -> tuple[float, float]:
    """Largest rise and largest fall of the cumulative turning angle (deg).

    Steps much shorter than typical are dropped: where a drooping tip hangs
    vertically its plan-view steps shrink to nothing and their heading is
    noise, not shape.
    """
    step = np.diff(xy, axis=0)
    length = np.linalg.norm(step, axis=1)
    keep = length > max(.25 * np.median(length), 1e-9)
    step = step[keep]
    if len(step) < 3:
        return 0., 0.
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    cumulative = np.degrees(heading - heading[0])
    rise = fall = 0.
    low = high = cumulative[0]
    for value in cumulative[1:]:
        rise = max(rise, value - low)
        fall = max(fall, high - value)
        low, high = min(low, value), max(high, value)
    return rise, fall


def leaf_shape(points: np.ndarray) -> dict:
    """Profile and plan excursions of one leaf centerline (y up)."""
    points = resample_polyline(np.asarray(points, dtype=float), 12)
    # The same light [1, 2, 1] smoothing for every population: it barely moves a
    # fitted spline but removes the voxel jitter in real skeleton traces, which
    # would otherwise register as spurious back-and-forth bending.
    for _ in range(2):
        points[1:-1] = .25 * points[:-2] + .5 * points[1:-1] + .25 * points[2:]
    rel = points - points[0]
    horizontal = rel[-1, [0, 2]]
    if np.linalg.norm(horizontal) < 1e-6:        # near-vertical leaf
        spread = rel[:, [0, 2]]
        horizontal = spread[np.argmax(np.linalg.norm(spread, axis=1))]
    outward = horizontal / max(np.linalg.norm(horizontal), 1e-9)
    sideways = np.array([-outward[1], outward[0]])
    reach = rel[:, [0, 2]] @ outward
    offset = rel[:, [0, 2]] @ sideways
    profile = _excursions(np.stack([reach, rel[:, 1]], axis=1))
    plan = _excursions(np.stack([reach, offset], axis=1))
    return {'profile': profile, 'plan': plan}


def is_s(shape: dict, threshold: float) -> dict:
    flag = {plane: min(shape[plane]) >= threshold for plane in ('profile', 'plan')}
    flag['any'] = flag['profile'] or flag['plan']
    return flag


def summarise(shapes: list[dict], threshold: float) -> dict:
    flags = [is_s(s, threshold) for s in shapes]
    n = max(len(flags), 1)
    return {'n_leaves': len(flags),
            **{plane: sum(f[plane] for f in flags) / n
               for plane in ('profile', 'plan', 'any')}}


def real_shapes(cache: Path, min_confidence: float, paths: set | None = None):
    data = np.load(cache, allow_pickle=True)
    out = []
    for row in range(len(data['path'])):
        if paths is not None and str(data['path'][row]) not in paths:
            continue
        for slot in range(data['centerline'].shape[1]):
            if data['confidence'][row, slot] >= min_confidence:
                out.append(leaf_shape(data['centerline'][row, slot]))
    return out


def program_shapes(leaves: list[dict], curves) -> list[dict]:
    curves = np.asarray(curves, dtype=float).reshape(len(leaves), 9)
    return [leaf_shape(program_centerline(leaf, curve))
            for leaf, curve in zip(leaves, curves)]


def initial_programs(rows: list[dict]) -> dict[int, tuple[list, np.ndarray]]:
    """The network's program before any fitting, at the count R294 selected."""
    import torch

    from .r2_smoke import prepare
    from .r103_integrated_eval import load_models
    from .r106_crossview_eval import SELECT_ANGLES
    from .r140_skeleton_targets import parse_procedural_skeleton
    from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
    from .r146_state_real_train import load_state_model
    from .r163_count_match_eval import joint_program
    from .r187_multihypothesis_refine_eval import predict_inputs

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_model = load_state_model(Path('checkpoints/r151_curve_state.pt'), device).eval()
    initial, _, _ = load_models(Path('checkpoints/r99_real_adapted.pt'),
                                Path('checkpoints/r88_stage_gated.pt'), device)
    out = {}
    for row in rows:
        folder = Path(row['path'])
        skeleton = parse_procedural_skeleton(folder / 'skeleton_procedural.txt')
        mesh = mesh_in_skeleton_frame(folder / 'plant_mesh.obj', skeleton)
        points = prepare(mesh, SELECT_ANGLES, seed=int(row['seed']))
        with torch.no_grad():
            parameter, state = predict_inputs(state_model, initial, points, device)
        leaves, _, curves, _ = joint_program(parameter, state,
                                             int(row['selected_count']), 1., .5)
        out[int(row['source_index'])] = (leaves, np.asarray(curves))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path,
                        default=Path('reports/r294_locked_rendered.json'))
    parser.add_argument('--programs', type=Path,
                        default=Path('reports/r294_locked_rendered_programs'))
    parser.add_argument('--real', type=Path,
                        default=Path('data/r210_real_leaf_instances.npz'))
    parser.add_argument('--min-confidence', type=float, default=.5)
    parser.add_argument('--out', type=Path,
                        default=Path('reports/r301_leaf_shape_audit.json'))
    args = parser.parse_args()

    rows = json.loads(args.run.read_text())['rows']
    final = {}
    for row in rows:
        program = json.loads((args.programs / f"source_{row['source_index']}.json")
                             .read_text())
        final[row['source_index']] = program_shapes(program['leaves'],
                                                    program['curves'])
    before = {source: program_shapes(*program)
              for source, program in initial_programs(rows).items()}
    real_all = real_shapes(args.real, args.min_confidence)
    real_locked = real_shapes(args.real, args.min_confidence,
                              {str(row['path']) for row in rows})

    report = {'thresholds': {}}
    for threshold in (20., 30.):
        report['thresholds'][f'{threshold:g}'] = {
            'real_all_scans': summarise(real_all, threshold),
            'real_locked_scans': summarise(real_locked, threshold),
            'network_before_fit': summarise(
                [s for v in before.values() for s in v], threshold),
            'final_after_refinement': summarise(
                [s for v in final.values() for s in v], threshold)}

    per_scan = []
    for row in rows:
        source = row['source_index']
        f = [is_s(s, 20.)['any'] for s in final[source]]
        b = [is_s(s, 20.)['any'] for s in before[source]]
        per_scan.append({'source_index': source, 'stage': row['stage'],
                         'genotype': row['genotype'],
                         's_fraction_before': float(np.mean(b)) if b else 0.,
                         's_fraction_final': float(np.mean(f)) if f else 0.,
                         'heldout_mm': row['heldout']['whorl']['chamfer_mm'],
                         'refinement_gain_mm': (row['heldout']['count_base']['chamfer_mm']
                                                - row['heldout']['whorl']['chamfer_mm'])})
    report['per_scan'] = per_scan
    args.out.write_text(json.dumps(report, indent=2))

    for threshold, table in report['thresholds'].items():
        print(f'\nS-shaped leaves, threshold {threshold} deg')
        print(f"  {'population':<26} {'leaves':>7} {'profile':>8} {'plan':>7} {'either':>7}")
        for name, value in table.items():
            print(f"  {name:<26} {value['n_leaves']:>7} {value['profile']:>8.1%} "
                  f"{value['plan']:>7.1%} {value['any']:>7.1%}")
    frac = np.array([r['s_fraction_final'] for r in per_scan])
    held = np.array([r['heldout_mm'] for r in per_scan])
    rank = lambda v: np.argsort(np.argsort(v))
    print(f"\nper scan: Spearman(S fraction, held-out Chamfer) = "
          f"{np.corrcoef(rank(frac), rank(held))[0, 1]:+.2f}")
    for stage in (0, 1, 2):
        m = [r for r in per_scan if r['stage'] == stage]
        print(f"  stage {stage}: S before {np.mean([r['s_fraction_before'] for r in m]):5.1%}"
              f"  after {np.mean([r['s_fraction_final'] for r in m]):5.1%}"
              f"  held-out {np.mean([r['heldout_mm'] for r in m]):6.2f} mm")


if __name__ == '__main__':
    main()
