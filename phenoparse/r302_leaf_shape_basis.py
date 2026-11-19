"""A real-leaf shape basis for constraining refinement (R302).

R301 found that refinement bends 36% of leaves into S-shapes against 5% in real
plants, and that the network's own predictions contain none.  Each leaf's shape
is nine curve offsets (three anchors x three components), which the optimiser
moves freely.  Real leaves, fitted into the same nine numbers (the R151 curve
targets), occupy a much smaller subspace.  This module learns that subspace from
the training genotypes only -- never the B104/T234 validation genotypes or the
six locked test genotypes -- so refinement can be restricted to directions real
leaves actually vary in.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .precompute import MEAN, SIGMA
from .r145_state_aware import ABSENT
from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
from .r301_leaf_shape_audit import is_s, leaf_shape, program_centerline


def training_curves(cache: Path) -> tuple[np.ndarray, np.ndarray]:
    """Curve offsets and leaf angles of present leaves in training genotypes."""
    data = np.load(cache, allow_pickle=True)
    genotype = data['genotype'].astype(str)
    train = ~np.isin(genotype, list(TEST_GENOTYPES) + list(VAL_GENOTYPES))
    present = data['state'][train] != ABSENT
    curves = data['curve'][train][present].reshape(-1, 9).astype(np.float64)
    angle = (data['target'][train][present][:, 2] * SIGMA['leafAngle']
             + MEAN['leafAngle'])
    return curves, angle


def build_basis(curves: np.ndarray) -> dict:
    mean = curves.mean(0)
    _, singular, rows = np.linalg.svd(curves - mean, full_matrices=False)
    explained = singular ** 2 / np.sum(singular ** 2)
    return {'mean': mean, 'components': rows, 'explained': explained,
            'coefficient_std': singular / np.sqrt(len(curves) - 1)}


def project(curves: np.ndarray, basis: dict, modes: int) -> np.ndarray:
    """Nearest point on the affine subspace ``mean + span(first modes)``."""
    rows = basis['components'][:modes]
    centred = np.asarray(curves, dtype=np.float64).reshape(-1, 9) - basis['mean']
    return basis['mean'] + (centred @ rows.T) @ rows


def s_rate(leaves: list[dict], curves: np.ndarray, threshold: float = 20.) -> float:
    flags = [is_s(leaf_shape(program_centerline(leaf, curve)), threshold)['any']
             for leaf, curve in zip(leaves, np.asarray(curves).reshape(-1, 9))]
    return float(np.mean(flags)) if flags else 0.


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path,
                        default=Path('data/r151_curve_state_targets.npz'))
    parser.add_argument('--programs', type=Path,
                        default=Path('reports/r294_locked_rendered_programs'))
    parser.add_argument('--out', type=Path, default=Path('data/r302_leaf_shape_basis.npz'))
    args = parser.parse_args()

    curves, angle = training_curves(args.cache)
    basis = build_basis(curves)
    np.savez(args.out, **basis)
    print(f'{len(curves)} present leaves from the training genotypes')
    print('variance explained: ' + '  '.join(
        f'{k} modes {basis["explained"][:k].sum():.1%}' for k in range(1, 7)))

    real_leaves = [{'leafLength': .6, 'leafAngle': float(a)} for a in angle]
    print(f'\nS-rate of the real training leaves themselves: '
          f'{s_rate(real_leaves, curves):.1%}')

    print('\nR294 final locked programs, projected onto the real-leaf subspace:')
    leaves, fitted = [], []
    for path in sorted(args.programs.glob('source_*.json')):
        program = json.loads(path.read_text())
        leaves += program['leaves']
        fitted.append(np.asarray(program['curves']).reshape(-1, 9))
    fitted = np.concatenate(fitted)
    print(f'  as fitted: S-rate {s_rate(leaves, fitted):.1%}')
    for modes in (2, 3, 4, 5):
        projected = project(fitted, basis, modes)
        residual = np.abs(projected - fitted).mean()
        print(f'  {modes} modes: S-rate {s_rate(leaves, projected):5.1%}   '
              f'mean change to the curve offsets {residual:.3f}')


if __name__ == '__main__':
    main()
