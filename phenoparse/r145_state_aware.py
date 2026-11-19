"""State-aware autoregressive leaves for incomplete real observations."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .r94_autoregressive import FeedbackAutoregressiveLeafDecoder

ABSENT, VISIBLE, OCCLUDED = 0, 1, 2
STATE_NAMES = ("absent", "visible", "occluded")


class StateAwareLeafDecoder(FeedbackAutoregressiveLeafDecoder):
    """R99 decoder plus a visible/occluded/absent state for every leaf slot."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_head = nn.Linear(self.param_head.in_features, len(STATE_NAMES))
        self.curve_head = nn.Linear(self.param_head.in_features, 9)
        nn.init.zeros_(self.state_head.weight)
        nn.init.zeros_(self.state_head.bias)
        nn.init.zeros_(self.curve_head.weight)
        nn.init.zeros_(self.curve_head.bias)

    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        output["state_logits"] = self.state_head(output["hidden"])
        output["curve"] = self.curve_head(output["hidden"])
        return output

    @torch.no_grad()
    def greedy_from_context(self, *args, **kwargs):
        output = super().greedy_from_context(*args, **kwargs)
        output["state_logits"] = self.state_head(output["hidden"])
        output["curve"] = self.curve_head(output["hidden"])
        output["state_probability"] = output["state_logits"].softmax(-1)
        output["state"] = output["state_logits"].argmax(-1)
        output["state_count"] = (output["state"] != ABSENT).sum(-1)
        return output


def state_aware_loss(output: dict[str, torch.Tensor], target: torch.Tensor,
                     state: torch.Tensor, class_weight: torch.Tensor | None = None,
                     occluded_geometry_weight: float = 0.45,
                     stability_weight: float = 0.2,
                     curve_target: torch.Tensor | None = None,
                     curve_weight: float = 0.5) -> tuple[torch.Tensor, dict]:
    """Placement-only descriptor loss plus balanced per-slot state likelihood."""
    present = state != ABSENT
    geometry_weight = torch.where(state == OCCLUDED,
                                  torch.full_like(state, occluded_geometry_weight,
                                                  dtype=target.dtype),
                                  present.to(target.dtype))
    scalar_columns = [0, 2, 8]  # length, elevation, attachment
    scalar = F.smooth_l1_loss(output["param"][..., scalar_columns],
                              target[..., scalar_columns], reduction="none", beta=0.5)
    scalar = (scalar * geometry_weight.unsqueeze(-1)).sum()
    scalar = scalar / geometry_weight.sum().clamp(min=1) / len(scalar_columns)
    pred_az = F.normalize(output["param"][..., 4:6], dim=-1)
    target_az = F.normalize(target[..., 4:6], dim=-1)
    angular = ((1 - (pred_az * target_az).sum(-1)) * geometry_weight).sum()
    angular = angular / geometry_weight.sum().clamp(min=1)
    state_loss = F.cross_entropy(output["state_logits"].flatten(0, 1),
                                 state.flatten(), weight=class_weight)
    stable_columns = [1, 3, 6, 7]
    stable = F.smooth_l1_loss(output["param"][..., stable_columns],
                              target[..., stable_columns], reduction="none", beta=.5)
    stable = (stable * geometry_weight.unsqueeze(-1)).sum()
    stable = stable / geometry_weight.sum().clamp(min=1) / len(stable_columns)
    curve = target.new_zeros(())
    if curve_target is not None:
        curve = F.smooth_l1_loss(output["curve"], curve_target, reduction="none", beta=.1)
        curve = (curve * geometry_weight.unsqueeze(-1)).sum()
        curve = curve / geometry_weight.sum().clamp(min=1) / curve_target.shape[-1]
    total = scalar + angular + state_loss + stability_weight * stable + curve_weight * curve
    return total, {"scalar": float(scalar.detach()),
                   "angular": float(angular.detach()),
                   "state": float(state_loss.detach()),
                   "stable": float(stable.detach()), "curve": float(curve.detach())}
