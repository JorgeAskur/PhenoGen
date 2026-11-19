"""Fixed scan-height procedural starting point without learned parameters."""
from __future__ import annotations

import numpy as np
import torch

from .model import MAX_LEAVES
from .precompute import MEAN, SIGMA


def heuristic_inputs(height: float, device: torch.device) -> tuple[np.ndarray, dict]:
    """Generate an intentionally simple height/count/golden-angle descriptor.

    The evaluator passes its measured scan-mesh height, the same height it
    uses to calibrate every procedural reconstruction. No annotation, prior
    reconstruction or neural prediction enters this initializer.
    """
    count = int(np.clip(round(3.0 + 5.0 * height), 2, MAX_LEAVES - 2))
    p = np.zeros((MAX_LEAVES, 9), dtype=np.float32)
    for i in range(MAX_LEAVES):
        length = float(np.clip(.12 + .18 * height, .14, .55))
        insertion = float((i + 1) / (count + 1) * .8 * height)
        p[i, 0] = (length - MEAN["leafLength"]) / SIGMA["leafLength"]
        p[i, 1] = (.05 - MEAN["leafWidth"]) / SIGMA["leafWidth"]
        p[i, 2] = (30. - MEAN["leafAngle"]) / SIGMA["leafAngle"]
        p[i, 3] = 0.
        angle = np.deg2rad((i * 137.507764) % 360.)
        p[i, 4:6] = [np.sin(angle), np.cos(angle)]
        p[i, 6:8] = 0.
        p[i, 8] = (insertion - MEAN["insertionHeight"]) / SIGMA["insertionHeight"]
    state = np.zeros((1, MAX_LEAVES), dtype=np.int64)
    state[0, :count] = 2  # visible leaf; 0 means absent
    probability = np.zeros((1, MAX_LEAVES, 3), dtype=np.float32)
    probability[0, :count] = [.01, .01, .98]
    probability[0, count:] = [.99, .005, .005]
    output = {"param": torch.from_numpy(p[None]).to(device),
              "curve": torch.zeros((1, MAX_LEAVES, 9), device=device),
              "state": torch.from_numpy(state).to(device),
              "state_probability": torch.from_numpy(probability).to(device)}
    return p, output
