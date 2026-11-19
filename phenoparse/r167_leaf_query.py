"""Set-predicted maize leaves with stem-relative attachment supervision.

The earlier autoregressive decoder assumes that leaf slot ``i`` always maps to
the ``i``th traced leaf.  Missing or occluded organs violate that assumption and
shift every later target.  This module predicts an unordered set of leaf
programs and uses bipartite matching during training.  Attachment is represented
as a continuous fraction along an explicitly predicted stem spline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .model import AZ_COLS, MAX_LEAVES, N_PARAM
from .precompute import MEAN, SIGMA
from .r145_state_aware import ABSENT, STATE_NAMES


@dataclass(frozen=True)
class MatchWeights:
    attachment: float = 4.0
    length: float = 1.0
    elevation: float = 0.75
    azimuth: float = 1.0
    curve: float = 0.25
    state: float = 0.25


def poisson_binomial_probability(present: torch.Tensor) -> torch.Tensor:
    """Differentiable count distribution for independent leaf presences."""
    distribution = present.new_ones((len(present), 1))
    for probability in present.unbind(1):
        absent = distribution * (1.0 - probability[:, None])
        added = distribution * probability[:, None]
        distribution = F.pad(absent, (0, 1)) + F.pad(added, (1, 0))
    return distribution


class SetLeafQueryDecoder(nn.Module):
    """Parallel leaf queries conditioned on frozen point and slot features."""

    def __init__(self, context_model: nn.Module, dim: int = 128, layers: int = 3,
                 heads: int = 4, dropout: float = 0.1, point_tokens: int = 256,
                 attachment_range: float = 0.35):
        super().__init__()
        self.context_model = context_model
        for parameter in self.context_model.parameters():
            parameter.requires_grad_(False)
        width = int(context_model.enc.width)
        self.dim = int(dim)
        self.layers = int(layers)
        self.point_tokens = int(point_tokens)
        self.attachment_range = float(attachment_range)
        self.slot_proj = nn.Linear(N_PARAM + 2, dim)
        self.count_proj = nn.Linear(MAX_LEAVES + 1, dim)
        self.point_proj = nn.Sequential(nn.Linear(width + 3, dim), nn.LayerNorm(dim))
        self.query = nn.Embedding(MAX_LEAVES, dim)
        self.stem_query = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
        self.param_head = nn.Linear(dim, N_PARAM)
        self.state_head = nn.Linear(dim, len(STATE_NAMES))
        self.curve_head = nn.Linear(dim, 9)
        self.attachment_head = nn.Linear(dim, 1)
        self.stem_head = nn.Linear(dim, 8 * 3)
        # R210 adds two globally consistent instance outputs.  The residual
        # count head starts from the frozen backbone count distribution, while
        # the dense centerline head starts from the decoded straight blade.
        # Zero initialization preserves the behaviour of older R168 weights.
        self.count_head = nn.Linear(dim + 2 * (MAX_LEAVES + 1), MAX_LEAVES + 1)
        self.centerline_head = nn.Linear(dim, 12 * 3)
        for head in (self.param_head, self.state_head, self.curve_head,
                     self.attachment_head, self.stem_head, self.count_head,
                     self.centerline_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.context_model.eval()
        return self

    @torch.no_grad()
    def encode_context(self, xyz: torch.Tensor) -> tuple[torch.Tensor, ...]:
        captured: list[torch.Tensor] = []

        def capture(_module, _inputs, output):
            captured.append(output.detach())

        handle = self.context_model.enc.register_forward_hook(capture)
        try:
            output = self.context_model(xyz)
        finally:
            handle.remove()
        features = captured[-1]
        n = min(self.point_tokens, xyz.shape[1])
        index = torch.linspace(0, xyz.shape[1] - 1, n,
                               device=xyz.device).round().long()
        if "state_logits" in output:
            context_present = 1.0 - output["state_logits"].softmax(-1)[..., ABSENT]
        else:
            context_present = output["exists"].sigmoid()
        return (output["param"].detach(), output["exists"].detach(),
                output["count"].detach(), features[:, index], xyz[:, index],
                context_present.detach())

    def forward(self, xyz: torch.Tensor) -> dict[str, torch.Tensor]:
        base, exists, count, point_features, point_xyz, context_present = (
            self.encode_context(xyz))
        batch, leaves, _ = base.shape
        position = torch.linspace(0.0, 1.0, leaves, device=xyz.device)
        position = position.view(1, leaves, 1).expand(batch, -1, -1)
        stable = self.slot_proj(torch.cat(
            [base, exists.sigmoid().unsqueeze(-1), position], dim=-1))
        memory = torch.cat([
            self.count_proj(count.softmax(-1)).unsqueeze(1), stable,
            self.point_proj(torch.cat([point_features, point_xyz], dim=-1))], dim=1)
        queries = stable + self.query.weight.unsqueeze(0)
        queries = torch.cat([self.stem_query.expand(batch, -1, -1), queries], dim=1)
        hidden = self.norm(self.decoder(queries, memory))
        stem_hidden, leaf_hidden = hidden[:, 0], hidden[:, 1:]

        param = base + self.param_head(leaf_hidden)
        height = xyz[..., 1].amax(1) - xyz[..., 1].amin(1)
        height = height.clamp(min=0.1)
        base_height = base[..., 8] * float(SIGMA["insertionHeight"]) + float(
            MEAN["insertionHeight"])
        base_fraction = base_height / height.unsqueeze(-1)
        attachment = (base_fraction + self.attachment_range * torch.tanh(
            self.attachment_head(leaf_hidden).squeeze(-1))).clamp(0.0, 1.25)
        param = param.clone()
        param[..., 8] = ((attachment * height.unsqueeze(-1)
                          - float(MEAN["insertionHeight"]))
                         / float(SIGMA["insertionHeight"]))
        stem = self.stem_head(stem_hidden).reshape(batch, 8, 3)
        # The canonical stem starts at the origin and ends at normalized height 1.
        stem = stem + torch.stack([
            torch.zeros(8, device=xyz.device, dtype=xyz.dtype),
            torch.linspace(0.0, 1.0, 8, device=xyz.device, dtype=xyz.dtype),
            torch.zeros(8, device=xyz.device, dtype=xyz.dtype)], dim=-1)
        state_logits = self.state_head(leaf_hidden)
        query_count = poisson_binomial_probability(
            1.0 - state_logits.softmax(-1)[..., ABSENT])
        count_logits = query_count.clamp(min=1e-8).log() + self.count_head(
            torch.cat([leaf_hidden.mean(1), query_count, count.softmax(-1)], dim=-1))

        # A dense, stem-relative instance curve makes the supervision from the
        # real fitted skeleton explicit instead of reducing it entirely to nine
        # spline coefficients.  Coordinates are normalized by observed height.
        fractions = torch.linspace(0.0, 1.0, 12, device=xyz.device,
                                   dtype=xyz.dtype).view(1, 1, 12, 1)
        physical_length = (param[..., 0] * float(SIGMA["leafLength"])
                           + float(MEAN["leafLength"])).clamp(.02, 1.8)
        elevation = torch.deg2rad(param[..., 2] * float(SIGMA["leafAngle"])
                                  + float(MEAN["leafAngle"]))
        azimuth = torch.atan2(param[..., 4], param[..., 5])
        direction = torch.stack([
            elevation.cos() * azimuth.cos(), elevation.sin(),
            elevation.cos() * azimuth.sin()], dim=-1)
        base_point = torch.stack([
            torch.zeros_like(attachment), attachment,
            torch.zeros_like(attachment)], dim=-1)
        straight = (base_point.unsqueeze(2)
                    + fractions * (physical_length / height.unsqueeze(-1))
                    .unsqueeze(-1).unsqueeze(-1) * direction.unsqueeze(2))
        residual = .35 * torch.tanh(
            self.centerline_head(leaf_hidden).reshape(batch, leaves, 12, 3))
        centerline = straight + fractions * residual
        return {"param": param, "state_logits": state_logits,
                "state_probability": state_logits.softmax(-1),
                "state": state_logits.argmax(-1),
                "curve": self.curve_head(leaf_hidden),
                "attachment_fraction": attachment, "stem": stem,
                "centerline": centerline, "count_logits": count_logits,
                "count_probability": count_logits.softmax(-1),
                "global_count": count_logits.argmax(-1),
                "hidden": leaf_hidden, "height": height}

    @torch.no_grad()
    def predict(self, xyz: torch.Tensor, min_probability: float = 0.0
                ) -> dict[str, torch.Tensor]:
        self.eval()
        output = self(xyz)
        present_probability = 1.0 - output["state_probability"][..., ABSENT]
        state = output["state"]
        if min_probability > 0:
            state = torch.where(present_probability >= min_probability, state,
                                torch.zeros_like(state))
        # Procedural consumers expect leaves ordered by their stem attachment.
        order = output["attachment_fraction"].argsort(dim=-1)
        for key in ("param", "state_logits", "state_probability", "state", "curve",
                    "attachment_fraction", "centerline", "hidden"):
            value = output[key]
            gather = order
            while gather.ndim < value.ndim:
                gather = gather.unsqueeze(-1)
            output[key] = torch.gather(value, 1, gather.expand_as(value))
        output["present_probability"] = torch.gather(present_probability, 1, order)
        output["state_count"] = (output["state"] != ABSENT).sum(-1)
        return output


def _pairwise_cost(output: dict[str, torch.Tensor], target: torch.Tensor,
                   state: torch.Tensor, curve: torch.Tensor,
                   attachment: torch.Tensor, batch_index: int,
                   target_index: torch.Tensor, weights: MatchWeights) -> torch.Tensor:
    pred = output["param"][batch_index]
    tgt = target[batch_index, target_index]
    cost = weights.length * (pred[:, None, 0] - tgt[None, :, 0]).abs()
    cost = cost + weights.elevation * (pred[:, None, 2] - tgt[None, :, 2]).abs()
    cost = cost + weights.attachment * (
        output["attachment_fraction"][batch_index, :, None]
        - attachment[batch_index, target_index][None, :]).abs()
    pa = F.normalize(pred[:, AZ_COLS], dim=-1)
    ta = F.normalize(tgt[:, AZ_COLS], dim=-1)
    cost = cost + weights.azimuth * (1.0 - pa @ ta.T)
    cost = cost + weights.curve * torch.cdist(
        output["curve"][batch_index], curve[batch_index, target_index], p=1) / 9.0
    logp = output["state_logits"][batch_index].log_softmax(-1)
    cost = cost - weights.state * logp[:, state[batch_index, target_index]]
    return cost


def bipartite_matches(output: dict[str, torch.Tensor], target: torch.Tensor,
                      state: torch.Tensor, curve: torch.Tensor,
                      attachment: torch.Tensor,
                      weights: MatchWeights = MatchWeights()
                      ) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return query/target pairs; assignment itself is outside autograd."""
    result = []
    for b in range(len(target)):
        target_index = torch.nonzero(state[b] != ABSENT, as_tuple=False).flatten()
        if not len(target_index):
            empty = torch.empty(0, dtype=torch.long, device=target.device)
            result.append((empty, empty))
            continue
        cost = _pairwise_cost(output, target, state, curve, attachment,
                              b, target_index, weights)
        query_np, local_np = linear_sum_assignment(cost.detach().float().cpu().numpy())
        query = torch.as_tensor(query_np, dtype=torch.long, device=target.device)
        matched_target = target_index[torch.as_tensor(
            local_np, dtype=torch.long, device=target.device)]
        result.append((query, matched_target))
    return result


def set_leaf_loss(output: dict[str, torch.Tensor], target: torch.Tensor,
                  state: torch.Tensor, curve: torch.Tensor,
                  attachment: torch.Tensor, stem: torch.Tensor,
                  class_weight: torch.Tensor | None = None,
                  attachment_weight: float = 3.0,
                  stem_weight: float = 0.5,
                  curve_weight: float = 0.5,
                  state_weight: float = 2.0,
                  cardinality_weight: float = 0.25,
                  matches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
                  ) -> tuple[torch.Tensor, dict, list]:
    if matches is None:
        matches = bipartite_matches(output, target, state, curve, attachment)
    query_state = torch.full_like(state, ABSENT)
    scalar_terms, angular_terms, curve_terms, attachment_terms = [], [], [], []
    for b, (query_index, target_index) in enumerate(matches):
        if not len(query_index):
            continue
        query_state[b, query_index] = state[b, target_index]
        pred = output["param"][b, query_index]
        tgt = target[b, target_index]
        scalar_terms.append(F.smooth_l1_loss(
            pred[..., [0, 1, 2, 3, 6, 7]], tgt[..., [0, 1, 2, 3, 6, 7]],
            reduction="mean", beta=.5))
        pa = F.normalize(pred[..., AZ_COLS], dim=-1)
        ta = F.normalize(tgt[..., AZ_COLS], dim=-1)
        angular_terms.append((1.0 - (pa * ta).sum(-1)).mean())
        curve_terms.append(F.smooth_l1_loss(
            output["curve"][b, query_index], curve[b, target_index], beta=.1))
        attachment_terms.append(F.smooth_l1_loss(
            output["attachment_fraction"][b, query_index],
            attachment[b, target_index], beta=.05))

    zero = target.new_zeros(())
    scalar = torch.stack(scalar_terms).mean() if scalar_terms else zero
    angular = torch.stack(angular_terms).mean() if angular_terms else zero
    curve_loss = torch.stack(curve_terms).mean() if curve_terms else zero
    attachment_loss = (torch.stack(attachment_terms).mean()
                       if attachment_terms else zero)
    state_loss = F.cross_entropy(output["state_logits"].flatten(0, 1),
                                 query_state.flatten(), weight=class_weight)
    expected_count = 1.0 - output["state_logits"].softmax(-1)[..., ABSENT]
    true_count = (state != ABSENT).sum(-1).to(expected_count.dtype)
    cardinality = F.smooth_l1_loss(expected_count.sum(-1), true_count, beta=1.0)
    stem_loss = F.smooth_l1_loss(output["stem"], stem, beta=.02)
    total = (scalar + angular + state_weight * state_loss + curve_weight * curve_loss
             + attachment_weight * attachment_loss + stem_weight * stem_loss)
    total = total + cardinality_weight * cardinality
    parts = {"scalar": float(scalar.detach()), "angular": float(angular.detach()),
             "state": float(state_loss.detach()), "curve": float(curve_loss.detach()),
             "cardinality": float(cardinality.detach()),
             "attachment": float(attachment_loss.detach()),
             "stem": float(stem_loss.detach())}
    return total, parts, matches


def load_query_model(path: str | Path, device: torch.device) -> SetLeafQueryDecoder:
    from .r146_state_real_train import load_state_model
    saved = torch.load(path, map_location=device, weights_only=False)
    source = load_state_model(Path(saved["source_checkpoint"]), device)
    config = saved["config"]
    model = SetLeafQueryDecoder(
        source.context_model, dim=int(config["dim"]), layers=int(config["layers"]),
        heads=int(config.get("heads", 4)), point_tokens=int(config["point_tokens"]),
        attachment_range=float(config.get("attachment_range", .35))).to(device)
    missing, unexpected = model.load_state_dict(saved["decoder_state_dict"], strict=False)
    allowed_missing = ("context_model.", "count_head.", "centerline_head.")
    assert not unexpected and all(key.startswith(allowed_missing) for key in missing), (
        missing, unexpected)
    return model
