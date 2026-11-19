"""High-recall leaf-count proposals for real reconstruction.

The frozen count posterior can be confidently wrong after domain shift.  These
proposals union its top classes with local alternatives, broad biological anchor
counts, and skeleton-derived alternatives.  The final count is always selected
by the existing fine reconstruction score; the skeleton is a proposal source,
not a trusted label.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


ANCHORS = (6, 10, 14, 18, 22, 26)


def load_skeleton_counts(path: str | Path, min_voxels: int = 25) -> dict[str, int]:
    import pandas as pd

    df = pd.read_csv(path, usecols=["plant_id", "leaf_voxel_count"])
    df = df[df.leaf_voxel_count >= min_voxels]
    return {str(k): int(len(g)) for k, g in df.groupby("plant_id")}


def wide_count_hypotheses(logits: np.ndarray, max_leaves: int,
                          skeleton_count: int | None = None,
                          compact: bool = False) -> list[tuple[int, float, str]]:
    """Return unique, ordered high-recall count candidates with provenance."""
    z = np.asarray(logits, float)
    p = np.exp(z - z.max())
    p /= p.sum()
    hi = min(max_leaves, len(p) - 1)
    valid = range(1, hi + 1)
    top = sorted(valid, key=lambda n: (-p[n], n))[:3]
    arg = int(np.clip(np.argmax(z), 1, hi))

    raw: list[tuple[int, str]] = [(n, "logit_top3") for n in top]
    if arg not in top:
        # Keep the reported argmax available for an exact baseline even when
        # class zero wins and clipping maps it outside the valid-class top three.
        raw.append((arg, "logit_argmax"))
    if not compact:
        raw += [(arg + d, "logit_neighborhood") for d in (-4, -2, 2, 4)]
    raw += [(n, "biological_anchor") for n in ANCHORS]
    if skeleton_count is not None:
        # Synthetic validation shows an average downward bias of ~1.25 leaves.
        # The compact policy rounds that correction to one leaf; the exhaustive
        # policy retains the raw count and four offsets for diagnostic sweeps.
        offsets = (1,) if compact else range(5)
        raw += [(skeleton_count + d, "skeleton") for d in offsets]

    out, seen = [], set()
    for n, source in raw:
        n = int(np.clip(n, 1, hi))
        if n in seen:
            continue
        seen.add(n)
        out.append((n, float(p[n]), source))
    return out
