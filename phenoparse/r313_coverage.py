"""Coverage-aware scores (R313).

The locked Chamfer, and every fit decision until now, is a *median* distance.
A median ignores the worst half of the points, so a missing leaf or an
uncovered hanging leaf end costs almost nothing while most of the plant is
covered.  The R313 viewer check showed exactly those two failures.

``coverage`` scores a reconstruction in the stem-anchored frame of R308
(clouds levelled, not re-centred; yaw searched as in ``compare``).  It reports:

* ``chamfer_mm`` -- symmetric mean distance with each distance truncated at
  10 cm, so every uncovered region counts in proportion to its size while one
  stray outlier cannot dominate.  Named ``chamfer_mm`` so it can drive every
  existing fit decision unchanged (``--select-metric coverage``);
* ``miss_5cm`` -- fraction of real points more than 5 cm from the
  reconstruction: real surface left uncovered (missed leaves, short tips);
* ``extra_5cm`` -- fraction of reconstructed points more than 5 cm from the
  real scan: surface placed where there is no plant;
* ``completeness_3cm`` -- fraction of real points within 3 cm.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .r14_reconstruct import compare, yaw

TRUNCATE_M = .10


def coverage(ref: np.ndarray, gen: np.ndarray, steps: int = 24, floor: bool = True) -> dict:
    """Coverage Chamfer of ``gen`` against ``ref``, yaw-searched.

    ``floor`` (the default, as before) moves each cloud onto its own lowest
    point first. R361: in a fit's own frame both clouds already share the
    ground, and a model whose low leaf droops below the scan floor would be
    raised by that much (3.3-13.9 cm on 5 of the 36 reviewed n5 fits);
    ``floor=False`` compares them where they are.
    """
    ref = np.asarray(ref, float).copy()
    gen = np.asarray(gen, float).copy()
    if floor:
        ref[:, 1] -= ref[:, 1].min()
        gen[:, 1] -= gen[:, 1].min()
    angle = compare(ref, gen, steps=steps, centre=False)["yaw_deg"]
    g = yaw(gen, angle)
    d_ref = cKDTree(g).query(ref, k=1)[0]
    d_gen = cKDTree(ref).query(g, k=1)[0]
    return {"chamfer_mm": 1000 * .5 * float(np.minimum(d_ref, TRUNCATE_M).mean()
                                            + np.minimum(d_gen, TRUNCATE_M).mean()),
            "miss_5cm": float((d_ref > .05).mean()),
            "extra_5cm": float((d_gen > .05).mean()),
            "completeness_3cm": float((d_ref < .03).mean()),
            # the fields ``compare`` returns, so fit decisions can use either
            "completeness_10mm": float((d_ref < .01).mean()),
            "accuracy_10mm": float((d_gen < .01).mean()),
            "n_ref": len(ref), "n_gen": len(g),
            "yaw_deg": float(angle)}
