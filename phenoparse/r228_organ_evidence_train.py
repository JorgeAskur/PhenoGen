"""Adapt synthetic-pretrained organ segmentation to real skeleton traces.

This is a separate observation branch: it leaves R203 and R151 weights intact.
It predicts ordered visible leaf evidence per point and a global total count.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model import MAX_LEAVES, blind_model_from_config
from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES


class OrganDataset(Dataset):
    def __init__(self, xyz: np.ndarray, labels: np.ndarray,
                 count: np.ndarray, indices: np.ndarray, points: int,
                 train: bool):
        self.xyz, self.labels, self.count = xyz, labels, count
        self.indices = np.asarray(indices)
        self.points, self.train = points, train

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        i = int(self.indices[item])
        if self.train:
            selected = np.random.choice(len(self.xyz[i]), self.points, replace=False)
        else:
            selected = np.linspace(0, len(self.xyz[i]) - 1,
                                   self.points).round().astype(int)
        return (torch.from_numpy(self.xyz[i, selected].copy()),
                torch.from_numpy(self.labels[i, selected].astype(np.int64)),
                torch.tensor(int(self.count[i]), dtype=torch.long))


class OrganEvidenceModel(nn.Module):
    def __init__(self, encoder: nn.Module, segmentation: nn.Module,
                 count_head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.segmentation = segmentation
        self.count_head = count_head
        self.count_residual = nn.Sequential(
            nn.Linear(2 * (MAX_LEAVES + 1), 128), nn.GELU(),
            nn.Linear(128, MAX_LEAVES + 1))
        nn.init.zeros_(self.count_residual[-1].weight)
        nn.init.zeros_(self.count_residual[-1].bias)
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def forward(self, xyz: torch.Tensor) -> dict[str, torch.Tensor]:
        # Retain the synthetic model's two-pass stem-relative encoding. The
        # first pass supplies centroids; the second supplies organ features.
        with torch.no_grad():
            first = self.encoder(xyz, torch.zeros_like(xyz))
            probability = self.segmentation(first).softmax(-1)[..., 1:]
            weight = probability.transpose(1, 2)
            centroid = torch.bmm(weight, xyz) / weight.sum(-1, keepdim=True).clamp(min=1e-3)
            owner = probability.argmax(-1)
            per_point = torch.gather(centroid, 1,
                                     owner.unsqueeze(-1).expand(-1, -1, 3))
        features = self.encoder(xyz, xyz - per_point)
        logits = self.segmentation(features)
        base_count = self.count_head(features.max(1).values)
        mass = logits.softmax(-1).mean(1)
        count = base_count + self.count_residual(torch.cat(
            [mass, base_count.softmax(-1)], -1))
        return {"organ_logits": logits, "count_logits": count,
                "organ_mass": mass, "features": features}


def load_synthetic_prior(path: Path, device: torch.device) -> OrganEvidenceModel:
    saved = torch.load(path, map_location=device, weights_only=False)
    base = blind_model_from_config(saved.get("config", {})).to(device)
    base.load_state_dict(saved["state_dict"])
    return OrganEvidenceModel(copy.deepcopy(base.enc), copy.deepcopy(base.seg),
                              copy.deepcopy(base.count)).to(device)


@torch.no_grad()
def evaluate(model: OrganEvidenceModel, loader: DataLoader,
             device: torch.device) -> dict:
    model.eval()
    count_error, exact, correct, labeled, stem_correct, stem_total = [], [], 0, 0, 0, 0
    for xyz, label, truth in loader:
        xyz, label, truth = xyz.to(device), label.to(device), truth.to(device)
        output = model(xyz)
        predicted = output["count_logits"].argmax(-1)
        count_error.extend((predicted - truth).abs().cpu().tolist())
        exact.extend((predicted == truth).cpu().tolist())
        mask = label >= 0
        organ = output["organ_logits"].argmax(-1)
        correct += int(((organ == label) & mask).sum())
        labeled += int(mask.sum())
        stem = label == 0
        stem_correct += int(((organ == 0) & stem).sum())
        stem_total += int(stem.sum())
    return {"count_mae": float(np.mean(count_error)),
            "count_exact": float(np.mean(exact)),
            "confident_point_accuracy": correct / max(labeled, 1),
            "stem_recall": stem_correct / max(stem_total, 1),
            "n": len(count_error)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path,
                        default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/r227_real_organ_labels.npz"))
    parser.add_argument("--synthetic-checkpoint", type=Path,
                        default=Path("checkpoints/v6_full_seed0.pt"))
    parser.add_argument("--warm-start", type=Path,
                        help="optional R228 organ checkpoint for further adaptation")
    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--stem-weight", type=float, default=1.)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--count-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=228)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r228_organ_evidence_training.json"))
    parser.add_argument("--out-ckpt", type=Path,
                        default=Path("checkpoints/r228_organ_evidence.pt"))
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(args.cache) as loaded:
        cache = {key: loaded[key] for key in loaded.files}
    with np.load(args.labels) as loaded:
        labels = {key: loaded[key] for key in loaded.files}
    if not np.array_equal(cache["path"].astype(str), labels["path"].astype(str)):
        raise ValueError("organ labels and real cache are not aligned")
    genotype = cache["genotype"].astype(str)
    count = (cache["state"] != 0).sum(-1).astype(np.int64)
    splits = {"train": np.flatnonzero(~np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES)),
              "validation": np.flatnonzero(np.isin(genotype, VAL_GENOTYPES)),
              "test": np.flatnonzero(np.isin(genotype, TEST_GENOTYPES))}
    loaders = {name: DataLoader(OrganDataset(
        cache["xyz"], labels["label"], count, index, args.points,
        train=name == "train"), batch_size=args.batch,
        shuffle=name == "train") for name, index in splits.items()}
    model = load_synthetic_prior(args.synthetic_checkpoint, device)
    if args.warm_start is not None:
        saved = torch.load(args.warm_start, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
    if args.unfreeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad],
         "lr": args.encoder_lr},
        {"params": list(model.segmentation.parameters())
                   + list(model.count_head.parameters())
                   + list(model.count_residual.parameters()), "lr": args.lr}],
        weight_decay=1e-4)
    baseline = {name: evaluate(model, loaders[name], device)
                for name in ("validation", "test")}
    best_score, best_state, best_epoch, stale, history = float("inf"), None, -1, 0, []
    for epoch in range(args.epochs):
        model.train(); losses = []
        for xyz, label, truth in loaders["train"]:
            xyz, label, truth = xyz.to(device), label.to(device), truth.to(device)
            angle = (torch.rand(len(xyz), device=device) * 2 - 1) * torch.pi
            cosine, sine = angle.cos()[:, None], angle.sin()[:, None]
            old_x, old_z = xyz[..., 0].clone(), xyz[..., 2].clone()
            xyz[..., 0] = old_x * cosine + old_z * sine
            xyz[..., 2] = -old_x * sine + old_z * cosine
            output = model(xyz)
            class_weight = torch.ones(MAX_LEAVES + 1, device=device)
            class_weight[0] = args.stem_weight
            organ_loss = F.cross_entropy(output["organ_logits"].flatten(0, 1),
                                         label.flatten(), weight=class_weight,
                                         ignore_index=-1)
            count_loss = F.cross_entropy(output["count_logits"], truth)
            loss = organ_loss + args.count_weight * count_loss
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                           1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        val = evaluate(model, loaders["validation"], device)
        score = val["count_mae"] + (1. - val["confident_point_accuracy"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "selection_score": score, **val})
        print(f"epoch {epoch:02d} loss {np.mean(losses):.3f} val count "
              f"{val['count_mae']:.3f} point {val['confident_point_accuracy']:.3f}",
              flush=True)
        if score < best_score - 1e-4:
            best_score, best_state, best_epoch, stale = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    final = {name: evaluate(model, loaders[name], device)
             for name in ("validation", "test")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": vars(args),
                                    "splits": {k: len(v) for k, v in splits.items()},
                                    "baseline": baseline, "best_epoch": best_epoch,
                                    "final": final, "history": history},
                                   indent=2, default=str) + "\n")
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "synthetic_checkpoint": str(args.synthetic_checkpoint),
                "points": args.points, "best_epoch": best_epoch}, args.out_ckpt)
    print(json.dumps({"baseline": baseline, "final": final,
                      "best_epoch": best_epoch}, indent=2))


if __name__ == "__main__":
    main()
