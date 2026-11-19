"""Joint leaf-query masks, presence, bases, and trajectories.

The decoder is initialized from R211, whose frozen context model descends from
the synthetic-trained descriptor network. A new query-mask head is first
trained on the existing synthetic oracle masks, then the complete joint model
is fine-tuned only on R251 training reviews and selected on B104/T234.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from .model import AZ_COLS, MAX_LEAVES
from .r140_skeleton_targets import parse_procedural_skeleton
from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
from .r145_state_aware import ABSENT
from .r167_leaf_query import SetLeafQueryDecoder, load_query_model
from .r210_real_leaf_instances import resample_polyline
from .r250_leaf_local_curve_train import N_GROUP_POINTS, LeafCurveModel, load_curve_model


MASK_COORDINATE_MODES = ("raw", "height", "height_center", "height_lower")


def mask_coordinate_features(xyz: torch.Tensor,
                             plant_height: torch.Tensor | None = None,
                             mode: str = "raw") -> torch.Tensor:
    """Coordinates exposed directly to the point-mask head.

    The encoder continues to receive the original scan coordinates.  Normalized
    modes remove vertical origin and scale; centered modes additionally remove
    horizontal translation using either the whole plant or its lower 35%.
    """
    if mode not in MASK_COORDINATE_MODES:
        raise ValueError(f"unknown mask coordinate mode: {mode}")
    if mode == "raw":
        return xyz
    ymin = xyz[..., 1].amin(1)
    height = (plant_height if plant_height is not None else
              xyz[..., 1].amax(1) - ymin).clamp_min(.1)
    center = torch.zeros((len(xyz), 3), dtype=xyz.dtype, device=xyz.device)
    center[:, 1] = ymin
    if mode == "height_center":
        center[:, 0] = xyz[..., 0].median(1).values
        center[:, 2] = xyz[..., 2].median(1).values
    elif mode == "height_lower":
        for batch_index in range(len(xyz)):
            lower = xyz[batch_index, :, 1] <= ymin[batch_index] + .35 * height[batch_index]
            points = xyz[batch_index, lower]
            center[batch_index, 0] = points[:, 0].median()
            center[batch_index, 2] = points[:, 2].median()
    return (xyz - center[:, None]) / height[:, None, None]


class JointLeafSetModel(nn.Module):
    """Attach each decoded leaf query to a point mask in the same embedding."""

    def __init__(self, decoder: SetLeafQueryDecoder,
                 local_curve: LeafCurveModel | None = None, mask_dim: int = 96,
                 mask_coordinate_mode: str = "raw"):
        super().__init__()
        self.decoder = decoder
        width = int(decoder.context_model.enc.width)
        self.point_mask = nn.Sequential(nn.Linear(width + 3, mask_dim),
                                        nn.LayerNorm(mask_dim), nn.GELU(),
                                        nn.Linear(mask_dim, mask_dim))
        self.query_mask = nn.Sequential(nn.Linear(decoder.dim, mask_dim),
                                        nn.LayerNorm(mask_dim))
        self.stem_mask = nn.Linear(mask_dim, 1)
        self.local_curve = local_curve
        self.mask_dim = int(mask_dim)
        if mask_coordinate_mode not in MASK_COORDINATE_MODES:
            raise ValueError(f"unknown mask coordinate mode: {mask_coordinate_mode}")
        self.mask_coordinate_mode = mask_coordinate_mode

    def forward(self, xyz: torch.Tensor, plant_height: torch.Tensor | None = None,
                use_local_curve: bool = True) -> dict[str, torch.Tensor]:
        captured: list[torch.Tensor] = []

        def capture(_module, _inputs, output):
            captured.append(output.detach())

        handle = self.decoder.context_model.enc.register_forward_hook(capture)
        try:
            output = self.decoder(xyz)
        finally:
            handle.remove()
        mask_xyz = mask_coordinate_features(
            xyz, plant_height, self.mask_coordinate_mode)
        point = self.point_mask(torch.cat([captured[-1], mask_xyz], dim=-1))
        query = self.query_mask(output["hidden"])
        leaf_logits = torch.einsum("bpd,bld->bpl", point, query) / self.mask_dim ** .5
        output["mask_logits"] = torch.cat([self.stem_mask(point), leaf_logits], -1)
        if use_local_curve and self.local_curve is not None:
            height = (plant_height if plant_height is not None else
                      (xyz[..., 1].amax(1) - xyz[..., 1].amin(1)).clamp_min(.1))
            normalized = xyz / height[:, None, None]
            features = self.local_curve.point(normalized)
            weights = (leaf_logits.transpose(1, 2) / .25).softmax(-1)
            feature_mean = torch.einsum("blp,bpd->bld", weights, features)
            feature_rms = torch.einsum(
                "blp,bpd->bld", weights, features.square()).clamp_min(1e-8).sqrt()
            point_mean = torch.einsum("blp,bpc->blc", weights, normalized)
            difference = normalized[:, None] - point_mean[:, :, None]
            point_scale = torch.einsum(
                "blp,blpc->blc", weights, difference.square()).clamp_min(1e-8).sqrt()
            # R252's fourth pooled statistic is the coordinate minimum.  Mean
            # minus one standard deviation is its smooth, query-weighted proxy.
            pooled = torch.cat([feature_rms, feature_mean, point_mean,
                                point_mean - point_scale], dim=-1)
            output["local_centerline"] = self.local_curve.head(
                pooled).reshape(len(xyz), MAX_LEAVES, 12, 3)
        return output


def output_centerline(output: dict[str, torch.Tensor]) -> torch.Tensor:
    if "local_centerline" in output:
        return output["local_centerline"]
    return output["centerline"]


def load_joint_model(path: Path, device: torch.device) -> JointLeafSetModel:
    saved = torch.load(path, map_location=device, weights_only=False)
    warm = Path(saved.get("warm_start", "checkpoints/r211_instance_query.pt"))
    curve = Path(saved.get("curve_start", "checkpoints/r252_manual_trajectory_curve.pt"))
    model = JointLeafSetModel(load_query_model(warm, device),
                              load_curve_model(curve, device),
                              int(saved.get("mask_dim", 96)),
                              str(saved.get("mask_coordinate_mode", "raw"))).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def synthetic_matches(output: dict[str, torch.Tensor], target: torch.Tensor,
                      valid: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    matches = []
    for b in range(len(target)):
        truth = torch.nonzero(valid[b], as_tuple=False).flatten()
        pred = output["param"][b]
        tgt = target[b, truth]
        scalar = [index for index in range(pred.shape[-1]) if index not in AZ_COLS]
        cost = torch.cdist(pred[:, scalar], tgt[:, scalar], p=1) / len(scalar)
        pa = F.normalize(pred[:, AZ_COLS], dim=-1)
        ta = F.normalize(tgt[:, AZ_COLS], dim=-1)
        cost = cost + 1.5 * (1. - pa @ ta.T)
        row, col = linear_sum_assignment(cost.detach().cpu().numpy())
        matches.append((torch.as_tensor(row, device=target.device),
                        truth[torch.as_tensor(col, device=target.device)]))
    return matches


def remap_synthetic(label: torch.Tensor,
                    matches: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    result = torch.full_like(label, -100)
    for b, (query, truth) in enumerate(matches):
        result[b, label[b] == -1] = 0
        for q, t in zip(query.tolist(), truth.tolist()):
            result[b, label[b] == t] = q + 1
    return result


class SyntheticMaskDataset(Dataset):
    def __init__(self, shards: list[Path], limit: int, points: int, seed: int):
        rows = []
        remaining = limit
        for path in shards:
            if remaining <= 0:
                break
            with np.load(path) as loaded:
                take = min(remaining, len(loaded["xyz"]))
                rows.append({key: loaded[key][:take] for key in
                             ("xyz", "label", "target", "valid")})
            remaining -= take
        if not rows:
            raise ValueError("no synthetic mask data found")
        self.xyz = np.concatenate([row["xyz"] for row in rows])
        self.label = np.concatenate([row["label"] for row in rows])
        self.target = np.concatenate([row["target"] for row in rows])
        self.valid = np.concatenate([row["valid"] for row in rows])
        self.points, self.seed = points, seed

    def __len__(self):
        return len(self.xyz)

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index)
        chosen = rng.choice(len(self.xyz[index]), self.points, replace=False)
        target = np.zeros((MAX_LEAVES, self.target.shape[-1]), np.float32)
        valid = np.zeros(MAX_LEAVES, bool)
        n = min(MAX_LEAVES, self.target.shape[1])
        target[:n], valid[:n] = self.target[index, :n], self.valid[index, :n]
        return (torch.from_numpy(self.xyz[index, chosen]),
                torch.from_numpy(self.label[index, chosen].astype(np.int64)),
                torch.from_numpy(target), torch.from_numpy(valid))


class ManualJointDataset(Dataset):
    def __init__(self, cache_path: Path, labels_path: Path, trajectory_path: Path,
                 split_name: str, train: bool):
        with np.load(cache_path) as loaded:
            xyz, paths = loaded["xyz"].astype(np.float32), loaded["path"].astype(str)
        with np.load(labels_path) as loaded:
            labels = loaded["label"].astype(np.int16)
            label_paths = loaded["path"].astype(str)
            point_indices = loaded["point_indices"].astype(int)
        with np.load(trajectory_path) as loaded:
            controls = loaded["control_xyz"].astype(np.float32)
            control_count = loaded["control_count"].astype(int)
            reviewed = loaded["leaf_reviewed"].astype(bool)
            full = loaded["tip_visible"].astype(bool)
            split = loaded["split"].astype(str)
            trajectory_paths = loaded["path"].astype(str)
        if not (np.array_equal(paths, label_paths) and
                np.array_equal(paths, trajectory_paths)):
            raise ValueError("manual joint inputs are misaligned")
        self.rows = []
        for source in np.flatnonzero(split == split_name):
            skeleton = parse_procedural_skeleton(Path(paths[source]) / "skeleton_procedural.txt")
            height = max(float(np.ptp(skeleton.stem[:, 1])), .1)
            curves = np.zeros((MAX_LEAVES + 1, 12, 3), np.float32)
            geometry = np.zeros(MAX_LEAVES + 1, bool)
            complete = np.zeros(MAX_LEAVES + 1, bool)
            for leaf_id in np.flatnonzero(reviewed[source]):
                if leaf_id == 0 or leaf_id > MAX_LEAVES:
                    continue
                n = int(control_count[source, leaf_id])
                curves[leaf_id] = resample_polyline(
                    controls[source, leaf_id, :n], 12).astype(np.float32) / height
                geometry[leaf_id] = True
                complete[leaf_id] = full[source, leaf_id]
            self.rows.append({"xyz": xyz[source, point_indices],
                              "label": labels[source, point_indices],
                              "curve": curves, "geometry": geometry,
                              "full": complete, "height": height,
                              "source": int(source)})
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        xyz, curve = row["xyz"].copy(), row["curve"].copy()
        if self.train:
            angle = np.random.uniform(-np.pi, np.pi)
            cosine, sine = np.cos(angle), np.sin(angle)
            for array in (xyz, curve):
                x, z = array[..., 0].copy(), array[..., 2].copy()
                array[..., 0] = cosine * x + sine * z
                array[..., 2] = -sine * x + cosine * z
            xyz += np.random.normal(0., .0015, xyz.shape)
        return (torch.from_numpy(xyz.astype(np.float32)),
                torch.from_numpy(row["label"].astype(np.int64)),
                torch.from_numpy(curve), torch.from_numpy(row["geometry"]),
                torch.from_numpy(row["full"]),
                torch.tensor(row["height"], dtype=torch.float32),
                torch.tensor(row["source"], dtype=torch.int64))


class PseudoMaskDataset(Dataset):
    """Conservative real skeleton masks, restricted to training genotypes."""

    def __init__(self, cache_path: Path, labels_path: Path, points: int):
        with np.load(cache_path) as loaded:
            xyz = loaded["xyz"].astype(np.float32)
            paths = loaded["path"].astype(str)
            genotype = loaded["genotype"].astype(str)
        with np.load(labels_path) as loaded:
            labels = loaded["label"].astype(np.int16)
            label_paths = loaded["path"].astype(str)
        if not np.array_equal(paths, label_paths):
            raise ValueError("pseudo masks and real cache are misaligned")
        self.indices = np.flatnonzero(~np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES))
        self.xyz, self.labels, self.points = xyz, labels, points

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        source = self.indices[item]
        chosen = np.linspace(0, len(self.xyz[source]) - 1,
                             self.points).round().astype(int)
        return (torch.from_numpy(self.xyz[source, chosen]),
                torch.from_numpy(self.labels[source, chosen].astype(np.int64)))


def mask_pair_cost(logits: torch.Tensor, truth: torch.Tensor,
                   leaf_ids: torch.Tensor) -> torch.Tensor:
    valid = truth >= 0
    leaf_logits = logits[valid, 1:].T
    target = torch.stack([(truth[valid] == leaf_id).float() for leaf_id in leaf_ids])
    positive = -(F.logsigmoid(leaf_logits) @ target.T) / target.sum(1).clamp_min(1)[None]
    negative_target = 1. - target
    negative = (-(F.logsigmoid(-leaf_logits) @ negative_target.T) /
                negative_target.sum(1).clamp_min(1)[None])
    return positive + .2 * negative


def mask_only_matches(logits: torch.Tensor, label: torch.Tensor
                      ) -> list[tuple[torch.Tensor, torch.Tensor]]:
    result = []
    for b in range(len(label)):
        leaf_ids = torch.unique(label[b, label[b] > 0], sorted=True)
        if not len(leaf_ids):
            empty = torch.empty(0, dtype=torch.long, device=label.device)
            result.append((empty, empty))
            continue
        cost = mask_pair_cost(logits[b], label[b], leaf_ids)
        row, col = linear_sum_assignment(cost.detach().cpu().numpy())
        result.append((torch.as_tensor(row, device=label.device),
                       leaf_ids[torch.as_tensor(col, device=label.device)]))
    return result


def remap_real_masks(label: torch.Tensor,
                     matches: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    result = torch.full_like(label, -100)
    for b, (query, leaf_ids) in enumerate(matches):
        result[b, label[b] == 0] = 0
        for q, leaf_id in zip(query.tolist(), leaf_ids.tolist()):
            result[b, label[b] == leaf_id] = q + 1
    return result


def manual_matches(output: dict[str, torch.Tensor], label: torch.Tensor,
                   curve: torch.Tensor, geometry: torch.Tensor,
                   full: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    result = []
    for b in range(len(label)):
        leaf_ids = torch.unique(label[b, label[b] > 0], sorted=True)
        cost = mask_pair_cost(output["mask_logits"][b], label[b], leaf_ids)
        has_geometry = geometry[b, leaf_ids]
        if bool(has_geometry.any()):
            ids = leaf_ids[has_geometry]
            predicted_curve = output_centerline(output)
            base = torch.cdist(predicted_curve[b, :, 0], curve[b, ids, 0])
            cost[:, has_geometry] += 2.5 * base
            full_geometry = full[b, leaf_ids]
            if bool(full_geometry.any()):
                ids = leaf_ids[full_geometry]
                distance = torch.linalg.vector_norm(
                    predicted_curve[b, :, None] - curve[b, ids][None], dim=-1).mean(-1)
                cost[:, full_geometry] += 2. * distance
        row, col = linear_sum_assignment(cost.detach().cpu().numpy())
        result.append((torch.as_tensor(row, device=label.device),
                       leaf_ids[torch.as_tensor(col, device=label.device)]))
    return result


def manual_joint_loss(output: dict[str, torch.Tensor], label: torch.Tensor,
                      curve: torch.Tensor, geometry: torch.Tensor,
                      full: torch.Tensor) -> tuple[torch.Tensor, dict]:
    matches = manual_matches(output, label, curve, geometry, full)
    predicted_curve = output_centerline(output)
    remapped = torch.full_like(label, -100)
    base_losses, curve_losses, tip_losses, presence_losses = [], [], [], []
    for b, (query, leaf_ids) in enumerate(matches):
        remapped[b, label[b] == 0] = 0
        for q, leaf_id in zip(query.tolist(), leaf_ids.tolist()):
            remapped[b, label[b] == leaf_id] = q + 1
        probability = 1. - output["state_probability"][b, query, ABSENT]
        presence_losses.append(-probability.clamp_min(1e-6).log().mean())
        has = geometry[b, leaf_ids]
        if bool(has.any()):
            q, ids = query[has], leaf_ids[has]
            base_losses.append(F.smooth_l1_loss(
                predicted_curve[b, q, 0], curve[b, ids, 0], beta=.02))
        complete = full[b, leaf_ids]
        if bool(complete.any()):
            q, ids = query[complete], leaf_ids[complete]
            curve_losses.append(F.smooth_l1_loss(
                predicted_curve[b, q], curve[b, ids], beta=.03))
            tip_losses.append(F.smooth_l1_loss(
                predicted_curve[b, q, -1], curve[b, ids, -1], beta=.03))
    mask = F.cross_entropy(output["mask_logits"].flatten(0, 1), remapped.flatten(),
                           ignore_index=-100)
    zero = mask.new_zeros(())
    presence = torch.stack(presence_losses).mean() if presence_losses else zero
    base = torch.stack(base_losses).mean() if base_losses else zero
    trajectory = torch.stack(curve_losses).mean() if curve_losses else zero
    tip = torch.stack(tip_losses).mean() if tip_losses else zero
    total = mask + .25 * presence + 3. * base + 4. * trajectory + tip
    return total, {"mask": float(mask.detach()), "presence": float(presence.detach()),
                   "base": float(base.detach()), "curve": float(trajectory.detach()),
                   "tip": float(tip.detach())}


@torch.no_grad()
def evaluate_manual(model: JointLeafSetModel, loader: DataLoader,
                    device: torch.device) -> dict:
    model.eval()
    correct = labeled = 0
    ious, base_error, curve_error, tip_error, visible_count_error = [], [], [], [], []
    rows = []
    for batch in loader:
        xyz, label, curve, geometry, full, height, source = (
            value.to(device) for value in batch)
        output = model(xyz, height)
        predicted_curve = output_centerline(output)
        matches = manual_matches(output, label, curve, geometry, full)
        for b, (query, leaf_ids) in enumerate(matches):
            remapped = torch.full_like(label[b], -100)
            remapped[label[b] == 0] = 0
            for q, leaf_id in zip(query.tolist(), leaf_ids.tolist()):
                remapped[label[b] == leaf_id] = q + 1
                predicted = output["mask_logits"][b].argmax(-1) == q + 1
                truth = label[b] == leaf_id
                ious.append(float((predicted & truth).sum() /
                                  (predicted | truth).sum().clamp_min(1)))
            valid = remapped >= 0
            predicted_class = output["mask_logits"][b].argmax(-1)
            correct += int((predicted_class[valid] == remapped[valid]).sum())
            labeled += int(valid.sum())
            predicted_visible = len(torch.unique(predicted_class[predicted_class > 0]))
            visible_count_error.append(abs(predicted_visible - len(leaf_ids)))
            has = geometry[b, leaf_ids]
            if bool(has.any()):
                q, ids = query[has], leaf_ids[has]
                distance = torch.linalg.vector_norm(
                    predicted_curve[b, q] - curve[b, ids], dim=-1) * height[b]
                base_error.extend(distance[:, 0].cpu().tolist())
            complete = full[b, leaf_ids]
            if bool(complete.any()):
                q, ids = query[complete], leaf_ids[complete]
                distance = torch.linalg.vector_norm(
                    predicted_curve[b, q] - curve[b, ids], dim=-1) * height[b]
                curve_error.extend(distance.mean(-1).cpu().tolist())
                tip_error.extend(distance[:, -1].cpu().tolist())
            rows.append({"source_index": int(source[b]), "visible_leaves": len(leaf_ids),
                         "predicted_visible_groups": predicted_visible})
    return {"scans": len(loader.dataset), "matched_point_accuracy": correct / max(labeled, 1),
            "matched_leaf_iou": float(np.mean(ious)),
            "visible_count_mae": float(np.mean(visible_count_error)),
            "base_mean_m": float(np.mean(base_error)),
            "centerline_mean_m": float(np.mean(curve_error)),
            "tip_mean_m": float(np.mean(tip_error)), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-start", type=Path, default=Path("checkpoints/r211_instance_query.pt"))
    parser.add_argument("--curve-start", type=Path,
                        default=Path("checkpoints/r252_manual_trajectory_curve.pt"))
    parser.add_argument("--synthetic-glob", default="data/cache_v4rig/shard_*.npz")
    parser.add_argument("--synthetic-scans", type=int, default=1000)
    parser.add_argument("--synthetic-epochs", type=int, default=2)
    parser.add_argument("--pseudo-labels", type=Path,
                        default=Path("data/r227_real_organ_labels.npz"))
    parser.add_argument("--pseudo-epochs", type=int, default=2)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--mask-lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--cache", type=Path, default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--labels", type=Path, default=Path("annotations/r241/manual_labels.npz"))
    parser.add_argument("--trajectories", type=Path,
                        default=Path("annotations/r251/manual_trajectories.npz"))
    parser.add_argument("--out", type=Path, default=Path("reports/r253_joint_leaf_set_train.json"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/r253_joint_leaf_set.pt"))
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JointLeafSetModel(load_query_model(args.warm_start, device),
                              load_curve_model(args.curve_start, device)).to(device)

    synthetic = SyntheticMaskDataset([Path(p) for p in sorted(glob.glob(args.synthetic_glob))],
                                     args.synthetic_scans, args.points, args.seed)
    synthetic_loader = DataLoader(synthetic, batch_size=args.batch, shuffle=True)
    for parameter in model.decoder.parameters():
        parameter.requires_grad_(False)
    mask_parameters = list(model.point_mask.parameters()) + list(model.query_mask.parameters()) + list(model.stem_mask.parameters())
    optimizer = torch.optim.AdamW(mask_parameters, lr=args.mask_lr, weight_decay=1e-4)
    synthetic_history = []
    for epoch in range(args.synthetic_epochs):
        model.train(); losses = []
        for xyz, label, target, valid in synthetic_loader:
            xyz, label, target, valid = (value.to(device) for value in (xyz, label, target, valid))
            output = model(xyz, use_local_curve=False)
            truth = remap_synthetic(label, synthetic_matches(output, target, valid))
            loss = F.cross_entropy(output["mask_logits"].flatten(0, 1), truth.flatten(),
                                   ignore_index=-100)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mask_parameters, 1.); optimizer.step()
            losses.append(float(loss.detach()))
        synthetic_history.append({"epoch": epoch, "mask_loss": float(np.mean(losses))})
        print(f"synthetic epoch {epoch:02d} mask {np.mean(losses):.3f}", flush=True)

    pseudo = PseudoMaskDataset(args.cache, args.pseudo_labels, args.points)
    pseudo_loader = DataLoader(pseudo, batch_size=args.batch, shuffle=True)
    optimizer = torch.optim.AdamW(mask_parameters, lr=args.mask_lr, weight_decay=1e-4)
    pseudo_history = []
    for epoch in range(args.pseudo_epochs):
        model.train(); losses = []
        for xyz, label in pseudo_loader:
            xyz, label = xyz.to(device), label.to(device)
            output = model(xyz, use_local_curve=False)
            truth = remap_real_masks(label, mask_only_matches(output["mask_logits"], label))
            loss = F.cross_entropy(output["mask_logits"].flatten(0, 1), truth.flatten(),
                                   ignore_index=-100)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mask_parameters, 1.); optimizer.step()
            losses.append(float(loss.detach()))
        pseudo_history.append({"epoch": epoch, "mask_loss": float(np.mean(losses))})
        print(f"pseudo-real epoch {epoch:02d} mask {np.mean(losses):.3f}", flush=True)

    loaders = {name: DataLoader(ManualJointDataset(
                    args.cache, args.labels, args.trajectories, name, name == "train"),
                    batch_size=args.batch, shuffle=name == "train")
               for name in ("train", "validation")}
    baseline = evaluate_manual(model, loaders["validation"], device)
    for parameter in model.decoder.parameters():
        parameter.requires_grad_(True)
    for parameter in model.decoder.context_model.parameters():
        parameter.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.decoder.parameters() if p.requires_grad], "lr": args.lr},
        {"params": list(model.local_curve.parameters()), "lr": args.lr},
        {"params": mask_parameters, "lr": args.mask_lr}], weight_decay=2e-4)
    best_score = (1. - baseline["matched_point_accuracy"] +
                  3. * baseline["centerline_mean_m"] + baseline["base_mean_m"])
    best_state, best_epoch, stale, history = copy.deepcopy(model.state_dict()), -1, 0, []
    for epoch in range(args.epochs):
        model.train(); losses, parts = [], []
        for batch in loaders["train"]:
            xyz, label, curve, geometry, full, height, _source = (
                value.to(device) for value in batch)
            output = model(xyz, plant_height=height)
            loss, row = manual_joint_loss(output, label, curve, geometry, full)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.); optimizer.step()
            losses.append(float(loss.detach())); parts.append(row)
        validation = evaluate_manual(model, loaders["validation"], device)
        score = (1. - validation["matched_point_accuracy"] +
                 3. * validation["centerline_mean_m"] + validation["base_mean_m"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "selection_score": float(score), "validation": validation,
                        "parts": {key: float(np.mean([row[key] for row in parts]))
                                  for key in parts[0]}})
        print(f"manual epoch {epoch:03d} loss {np.mean(losses):.3f} score {score:.3f} "
              f"mask {validation['matched_point_accuracy']:.3f} curve "
              f"{validation['centerline_mean_m']:.3f} base {validation['base_mean_m']:.3f}",
              flush=True)
        if score < best_score - 1e-4:
            best_score, best_epoch, best_state, stale = (
                float(score), epoch, copy.deepcopy(model.state_dict()), 0)
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    validation = evaluate_manual(model, loaders["validation"], device)
    report = {"config": {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()},
              "provenance": {"query_decoder": "R211; synthetic descriptor initialization plus weak real instances",
                             "mask_head": "synthetic oracle-mask pretraining",
                             "manual_finetune": "R251 train only"},
              "manual_scans": {name: len(loader.dataset) for name, loader in loaders.items()},
              "synthetic_history": synthetic_history, "pseudo_history": pseudo_history,
              "pseudo_scans": len(pseudo), "baseline_validation": baseline,
              "best_epoch": best_epoch, "best_score": best_score,
              "validation": validation, "test_evaluated": False, "history": history}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "mask_dim": model.mask_dim,
                "warm_start": str(args.warm_start), "best_epoch": best_epoch,
                "curve_start": str(args.curve_start),
                "validation": validation}, args.out_ckpt)
    print(json.dumps({"baseline_validation": baseline, "best_epoch": best_epoch,
                      "validation": validation, "test_evaluated": False}, indent=2))


if __name__ == "__main__":
    main()
