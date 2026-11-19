"""Autoregressive leaf-program decoder conditioned on the retained v6 model."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import AZ_COLS, MAX_LEAVES, N_PARAM, SCALAR_COLS


class AutoregressiveLeafDecoder(nn.Module):
    """Generate ordered leaf tokens and an end-of-sequence decision.

    The frozen v6 model provides noisy, unordered observation tokens. The causal
    decoder consumes the previously generated leaf and cross-attends to all v6
    slots. Leaves are canonically ordered by insertion height.
    """

    def __init__(self, context_model: nn.Module, dim: int = 128, layers: int = 3,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.context_model = context_model
        for parameter in self.context_model.parameters():
            parameter.requires_grad_(False)
        self.slot_proj = nn.Linear(N_PARAM + 2, dim)
        self.count_proj = nn.Linear(MAX_LEAVES + 1, dim)
        self.leaf_proj = nn.Linear(N_PARAM, dim)
        self.start = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Embedding(MAX_LEAVES + 1, dim)
        layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
        self.param_head = nn.Linear(dim, N_PARAM)
        self.stop_head = nn.Linear(dim, 1)
        nn.init.zeros_(self.param_head.weight)
        nn.init.zeros_(self.param_head.bias)
        nn.init.zeros_(self.stop_head.weight)
        nn.init.zeros_(self.stop_head.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.context_model.eval()
        return self

    @torch.no_grad()
    def encode_context(self, xyz: torch.Tensor) -> tuple[torch.Tensor, ...]:
        self.context_model.eval()
        output = self.context_model(xyz)
        return output["param"].detach(), output["exists"].detach(), output["count"].detach()

    def memory(self, slot_param: torch.Tensor, exists: torch.Tensor,
               count_logits: torch.Tensor) -> torch.Tensor:
        batch, leaves, _ = slot_param.shape
        position = torch.linspace(0.0, 1.0, leaves, device=slot_param.device)
        position = position.view(1, leaves, 1).expand(batch, -1, -1)
        slot = self.slot_proj(torch.cat(
            [slot_param, exists.sigmoid().unsqueeze(-1), position], dim=-1))
        count = self.count_proj(count_logits.softmax(-1)).unsqueeze(1)
        return torch.cat([count, slot], dim=1)

    def decode_teacher(self, memory: torch.Tensor, previous: torch.Tensor,
                       base_param: torch.Tensor, count_logits: torch.Tensor,
                       token_noise: float = 0.0) -> dict[str, torch.Tensor]:
        batch, leaves, _ = previous.shape
        if self.training and token_noise > 0:
            previous = previous + token_noise * torch.randn_like(previous)
        token = self.leaf_proj(previous)
        token = torch.cat([self.start.expand(batch, -1, -1), token], dim=1)
        position = self.position(torch.arange(leaves + 1, device=previous.device))
        token = token + position.unsqueeze(0)
        causal = torch.triu(torch.ones(leaves + 1, leaves + 1,
                                      dtype=torch.bool, device=previous.device), diagonal=1)
        hidden = self.norm(self.decoder(token, memory, tgt_mask=causal))
        residual = self.param_head(hidden[:, :leaves])
        return {"param": base_param + residual, "residual": residual,
                "stop": count_logits + self.stop_head(hidden).squeeze(-1),
                "hidden": hidden[:, :leaves]}

    def forward(self, xyz: torch.Tensor, target: torch.Tensor,
                token_noise: float = 0.0,
                self_condition: float = 0.0,
                valid: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        context = self.encode_context(xyz)
        memory = self.memory(*context)
        if self.training and self_condition > 0:
            with torch.no_grad():
                first = self.decode_teacher(memory, target, context[0], context[2])
            use_prediction = (torch.rand(target.shape[:2], device=target.device)
                              < self_condition).unsqueeze(-1)
            previous = torch.where(use_prediction, first["param"], target)
        else:
            previous = target
        return self.decode_teacher(
            memory, previous, context[0], context[2], token_noise)

    @torch.no_grad()
    def greedy_from_context(self, memory: torch.Tensor, base_param: torch.Tensor,
                            count_logits: torch.Tensor,
                            min_leaves: int = 1,
                            point_xyz: torch.Tensor | None = None,
                            stage: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        self.eval()
        batch = memory.shape[0]
        generated = []
        stop_probability = []
        for step in range(MAX_LEAVES + 1):
            if generated:
                leaves = torch.stack(generated, dim=1)
                token = torch.cat([self.start.expand(batch, -1, -1),
                                   self.leaf_proj(leaves)], dim=1)
            else:
                token = self.start.expand(batch, -1, -1)
            position = self.position(torch.arange(step + 1, device=memory.device))
            hidden = self.norm(self.decoder(token + position.unsqueeze(0), memory))[:, -1]
            stop_logit = count_logits[:, step] + self.stop_head(hidden).squeeze(-1)
            stop_probability.append(stop_logit)
            if step == MAX_LEAVES:
                break
            generated.append(base_param[:, step] + self.param_head(hidden))
        stop_logits = torch.stack(stop_probability, dim=1)
        counts = stop_logits[:, min_leaves:].argmax(dim=1) + min_leaves
        return {"param": torch.stack(generated, dim=1), "count": counts,
                "stop_logits": stop_logits,
                "stop_probability": stop_logits.softmax(dim=1)}


def autoregressive_loss(output: dict[str, torch.Tensor], target: torch.Tensor,
                        valid: torch.Tensor, nleaf: torch.Tensor,
                        stop_weight: float = 0.5,
                        residual_weight: float = 0.0,
                        geometry_weight: float = 0.0,
                        topology_weight: float = 0.0,
                        phyllotaxy_weight: float = 0.0) -> tuple[torch.Tensor, dict]:
    mask = valid.unsqueeze(-1)
    scalar = (F.huber_loss(output["param"][..., SCALAR_COLS],
                           target[..., SCALAR_COLS], reduction="none", delta=1.0)
              * mask).sum() / mask.sum().clamp(min=1) / len(SCALAR_COLS)
    pred_az = F.normalize(output["param"][..., AZ_COLS], dim=-1)
    angular = (((1.0 - (pred_az * target[..., AZ_COLS]).sum(-1)) * valid).sum()
               / valid.sum().clamp(min=1))

    # Exactly one sequence position is EOS, so a categorical objective directly
    # trains the relative peak used by greedy decoding. Independent BCE logits
    # were well calibrated under teacher forcing but collapsed at threshold time.
    stop = F.cross_entropy(output["stop"], nleaf.long().clamp(1, MAX_LEAVES))
    residual = ((output.get("residual", torch.zeros_like(output["param"])).square()
                 * mask).sum() / mask.sum().clamp(min=1) / output["param"].shape[-1])
    geometry, topology = coarse_geometry_loss(output["param"], target, valid)
    phyllotaxy = distichous_azimuth_loss(output["param"], valid)
    total = (scalar + angular + stop_weight * stop + residual_weight * residual
             + geometry_weight * geometry + topology_weight * topology
             + phyllotaxy_weight * phyllotaxy)
    return total, {"scalar": float(scalar.detach()),
                   "angular": float(angular.detach()), "stop": float(stop.detach()),
                   "residual": float(residual.detach()),
                   "geometry": float(geometry.detach()),
                   "topology": float(topology.detach()),
                   "phyllotaxy": float(phyllotaxy.detach())}


class PointConditionedAutoregressiveLeafDecoder(AutoregressiveLeafDecoder):
    """Causal decoder that also attends to frozen per-point observation features."""

    def __init__(self, context_model: nn.Module, dim: int = 128, layers: int = 3,
                 heads: int = 4, dropout: float = 0.1, point_tokens: int = 256):
        super().__init__(context_model, dim=dim, layers=layers, heads=heads,
                         dropout=dropout)
        width = int(context_model.enc.width)
        self.point_tokens = int(point_tokens)
        self.point_proj = nn.Sequential(nn.Linear(width + 3, dim), nn.LayerNorm(dim))
        # The frozen v6 count classifier outperformed the learned R94 EOS head.
        for parameter in self.stop_head.parameters():
            parameter.requires_grad_(False)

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
        feat = captured[-1]
        points = min(self.point_tokens, xyz.shape[1])
        index = torch.linspace(0, xyz.shape[1] - 1, points,
                               device=xyz.device).round().long()
        return (output["param"].detach(), output["exists"].detach(),
                output["count"].detach(), feat[:, index], xyz[:, index])

    def memory(self, slot_param: torch.Tensor, exists: torch.Tensor,
               count_logits: torch.Tensor, point_feat: torch.Tensor,
               point_xyz: torch.Tensor) -> torch.Tensor:
        stable = super().memory(slot_param, exists, count_logits)
        points = self.point_proj(torch.cat([point_feat, point_xyz], dim=-1))
        return torch.cat([stable, points], dim=1)


def coarse_leaf_centerlines(param: torch.Tensor, samples: int = 7) -> torch.Tensor:
    """Differentiable low-resolution render in the training coordinate frame."""
    mean = param.new_tensor([0.308974, 0.0621128, 28.4106, 12.1907,
                             0.0, 0.0, 0.00820731, 14.1787, 0.898])
    sigma = param.new_tensor([0.101029, 0.0126797, 25.4985, 44.4579,
                              1.0, 1.0, 0.00375139, 7.00163, 0.731])
    physical = param * sigma + mean
    length = physical[..., 0].clamp(0.02, 1.5)
    angle = torch.deg2rad(physical[..., 2].clamp(0.0, 90.0))
    az = F.normalize(param[..., AZ_COLS], dim=-1)
    insertion = physical[..., 8].clamp(min=0.0)
    t = torch.linspace(0.0, 1.0, samples, device=param.device, dtype=param.dtype)
    horizontal = length.unsqueeze(-1) * torch.cos(angle).unsqueeze(-1) * t
    vertical = length.unsqueeze(-1) * torch.sin(angle).unsqueeze(-1) * t
    x = horizontal * az[..., 0].unsqueeze(-1)
    z = horizontal * az[..., 1].unsqueeze(-1)
    y = insertion.unsqueeze(-1) + vertical
    return torch.stack([x, y, z], dim=-1)


def coarse_geometry_loss(pred: torch.Tensor, target: torch.Tensor,
                         valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centerline reconstruction plus simple phytomer topology constraints."""
    mask = valid.unsqueeze(-1).unsqueeze(-1)
    pp, tt = coarse_leaf_centerlines(pred), coarse_leaf_centerlines(target)
    geometry = (F.smooth_l1_loss(pp, tt, reduction="none", beta=0.03) * mask).sum()
    geometry = geometry / mask.sum().clamp(min=1) / pp.shape[-2] / 3
    adjacent = valid[:, 1:] & valid[:, :-1]
    insertion_violation = F.relu(pred[:, :-1, 8] - pred[:, 1:, 8])
    az = F.normalize(pred[..., AZ_COLS], dim=-1)
    alternate = ((az[:, :-1] * az[:, 1:]).sum(-1) + 1.0).square()
    topology = ((insertion_violation.square() + 0.1 * alternate) * adjacent).sum()
    topology = topology / adjacent.sum().clamp(min=1)
    return geometry, topology


def distichous_azimuth_loss(param: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Penalize departures from opposite directions in adjacent phytomers.

    The unsquared `1 + cosine` term is zero for perfect opposition, one for
    orthogonal leaves, and two for complete directional collapse.
    """
    adjacent = valid[:, 1:] & valid[:, :-1]
    azimuth = F.normalize(param[..., AZ_COLS], dim=-1)
    cosine = (azimuth[:, :-1] * azimuth[:, 1:]).sum(-1)
    return (((1.0 + cosine) * adjacent).sum()
            / adjacent.sum().clamp(min=1))


class FeedbackAutoregressiveLeafDecoder(PointConditionedAutoregressiveLeafDecoder):
    """Stage-aware decoder conditioned on residuals from a coarse partial render."""

    def __init__(self, context_model: nn.Module, dim: int = 128, layers: int = 3,
                 heads: int = 4, dropout: float = 0.1, point_tokens: int = 256):
        super().__init__(context_model, dim=dim, layers=layers, heads=heads,
                         dropout=dropout, point_tokens=point_tokens)
        self.stage_embedding = nn.Embedding(3, dim)
        self.feedback_proj = nn.Linear(9, dim)
        nn.init.zeros_(self.stage_embedding.weight)
        nn.init.zeros_(self.feedback_proj.weight)
        nn.init.zeros_(self.feedback_proj.bias)

    @staticmethod
    def stage_from_points(point_xyz: torch.Tensor) -> torch.Tensor:
        height = point_xyz[..., 1].amax(1) - point_xyz[..., 1].amin(1)
        return torch.where(height < 0.9, torch.zeros_like(height, dtype=torch.long),
                           torch.where(height < 1.55,
                                       torch.ones_like(height, dtype=torch.long),
                                       torch.full_like(height, 2, dtype=torch.long)))

    def feedback(self, point_xyz: torch.Tensor, previous: torch.Tensor,
                 valid: torch.Tensor | None = None) -> torch.Tensor:
        """Summarize which observed points a partial leaf program explains."""
        batch, leaves, _ = previous.shape
        centers = coarse_leaf_centerlines(previous)
        dist = torch.cdist(point_xyz.float(), centers.float().flatten(1, 2))
        dist = dist.view(batch, point_xyz.shape[1], leaves, centers.shape[-2]).amin(-1)
        if valid is not None:
            dist = dist.masked_fill(~valid.unsqueeze(1), float("inf"))
        stem = torch.linalg.vector_norm(point_xyz[..., [0, 2]].float(), dim=-1)
        cumulative = torch.cummin(torch.cat([stem.unsqueeze(-1), dist], dim=-1), dim=-1).values
        d = cumulative.clamp(max=0.5).transpose(1, 2)
        near1 = torch.exp(-d / 0.01).mean(-1)
        near3 = torch.exp(-d / 0.03).mean(-1)
        near7 = torch.exp(-d / 0.07).mean(-1)
        unexplained = torch.sigmoid((d - 0.03) / 0.01)
        mass = unexplained.sum(-1, keepdim=True).clamp(min=1.0)
        centroid = torch.einsum("bsp,bpc->bsc", unexplained, point_xyz.float()) / mass
        return torch.cat([d.mean(-1, keepdim=True),
                          d.square().mean(-1, keepdim=True).sqrt(),
                          near1.unsqueeze(-1), near3.unsqueeze(-1), near7.unsqueeze(-1),
                          (unexplained.mean(-1)).unsqueeze(-1), centroid], dim=-1).to(previous.dtype)

    def decode_teacher_feedback(self, memory: torch.Tensor, previous: torch.Tensor,
                                base_param: torch.Tensor, count_logits: torch.Tensor,
                                point_xyz: torch.Tensor, valid: torch.Tensor | None,
                                stage: torch.Tensor, token_noise: float = 0.0) -> dict:
        batch, leaves, _ = previous.shape
        noisy = previous
        if self.training and token_noise > 0:
            noisy = noisy + token_noise * torch.randn_like(noisy)
        token = torch.cat([self.start.expand(batch, -1, -1),
                           self.leaf_proj(noisy)], dim=1)
        position = self.position(torch.arange(leaves + 1, device=previous.device))
        token = token + position.unsqueeze(0) + self.stage_embedding(stage).unsqueeze(1)
        token = token + self.feedback_proj(self.feedback(point_xyz, previous, valid))
        causal = torch.triu(torch.ones(leaves + 1, leaves + 1,
                                      dtype=torch.bool, device=previous.device), diagonal=1)
        hidden = self.norm(self.decoder(token, memory, tgt_mask=causal))
        residual = self.param_head(hidden[:, :leaves])
        return {"param": base_param + residual, "residual": residual,
                "stop": count_logits + self.stop_head(hidden).squeeze(-1),
                "hidden": hidden[:, :leaves]}

    def forward(self, xyz: torch.Tensor, target: torch.Tensor,
                token_noise: float = 0.0, self_condition: float = 0.0,
                valid: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        context = self.encode_context(xyz)
        memory = self.memory(*context)
        stage = self.stage_from_points(context[4])
        previous = target
        if self.training and self_condition > 0:
            with torch.no_grad():
                first = self.decode_teacher_feedback(
                    memory, target, context[0], context[2], context[4], valid, stage)
            use_prediction = (torch.rand(target.shape[:2], device=target.device)
                              < self_condition).unsqueeze(-1)
            previous = torch.where(use_prediction, first["param"], target)
        return self.decode_teacher_feedback(memory, previous, context[0], context[2],
                                            context[4], valid, stage, token_noise)

    @torch.no_grad()
    def greedy_from_context(self, memory: torch.Tensor, base_param: torch.Tensor,
                            count_logits: torch.Tensor, min_leaves: int = 1,
                            point_xyz: torch.Tensor | None = None,
                            stage: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if point_xyz is None:
            raise ValueError("Feedback decoder requires point_xyz")
        self.eval()
        batch = memory.shape[0]
        stage = self.stage_from_points(point_xyz) if stage is None else stage
        generated, stop_logits, generated_hidden = [], [], []
        for step in range(MAX_LEAVES + 1):
            if generated:
                leaves = torch.stack(generated, dim=1)
                token = torch.cat([self.start.expand(batch, -1, -1),
                                   self.leaf_proj(leaves)], dim=1)
                padded = torch.cat([leaves, leaves.new_zeros(
                    batch, MAX_LEAVES - leaves.shape[1], N_PARAM)], dim=1)
                valid = torch.arange(MAX_LEAVES, device=memory.device)[None] < len(generated)
                valid = valid.expand(batch, -1)
            else:
                token = self.start.expand(batch, -1, -1)
                padded = base_param.new_zeros(batch, MAX_LEAVES, N_PARAM)
                valid = torch.zeros(batch, MAX_LEAVES, dtype=torch.bool, device=memory.device)
            feedback = self.feedback(point_xyz, padded, valid)[:, step]
            position = self.position(torch.arange(step + 1, device=memory.device))
            token = token + position.unsqueeze(0) + self.stage_embedding(stage).unsqueeze(1)
            token[:, -1] = token[:, -1] + self.feedback_proj(feedback)
            hidden = self.norm(self.decoder(token, memory))[:, -1]
            stop_logits.append(count_logits[:, step] + self.stop_head(hidden).squeeze(-1))
            if step < MAX_LEAVES:
                generated_hidden.append(hidden)
                generated.append(base_param[:, step] + self.param_head(hidden))
        stop_logits = torch.stack(stop_logits, dim=1)
        count = stop_logits[:, min_leaves:].argmax(-1) + min_leaves
        return {"param": torch.stack(generated, dim=1), "count": count,
                "stop_logits": stop_logits,
                "stop_probability": stop_logits.softmax(-1),
                "hidden": torch.stack(generated_hidden, dim=1)}
