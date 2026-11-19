"""Bounded, uncertainty-triggered count proposals for the exact evaluator."""
from __future__ import annotations

import numpy as np

from .r190_count_prior_validation import count_candidates


def expanded_count_candidates(distribution: np.ndarray, stage: int,
                              radius: int = 2, tail_threshold: float = .02,
                              max_extra: int = 2) -> tuple[list[int], dict]:
    """Expand only toward credible probability mass outside the fixed window.

    Stage changes the search cap, not the model probabilities or objective. The
    stage label is derived from observable plant height, never true leaf count.
    """
    p = np.asarray(distribution, dtype=float)
    base = count_candidates(p, radius=radius)
    mode = int(np.argmax(p))
    cap = {0: 3, 1: 4, 2: 5}[int(stage)]
    eligible = [i for i in range(1, len(p))
                if i not in base and abs(i - mode) <= cap]
    lower_mass = float(sum(p[i] for i in eligible if i < min(base)))
    upper_mass = float(sum(p[i] for i in eligible if i > max(base)))
    extras: list[int] = []
    for side_mass, side in ((lower_mass, -1), (upper_mass, 1)):
        if side_mass >= tail_threshold:
            values = [i for i in eligible if (i - mode) * side > 0]
            if values:
                extras.append(max(values, key=lambda i: p[i]))
    extras = sorted(extras, key=lambda i: p[i], reverse=True)[:max_extra]
    return base + extras, {"mode": mode, "base": base, "extra": extras,
                           "lower_tail_mass": lower_mass,
                           "upper_tail_mass": upper_mass}
