"""Learn full leaf centerlines from sparse, partly observed leaf point groups.

Training uses real fitted-skeleton traces as weak geometric targets and
skeleton-derived organ groups as inputs. Test genotypes are excluded. This
model is a geometry-completion experiment, not manual centerline supervision.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .r140_skeleton_targets import parse_procedural_skeleton
from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES


N_GROUP_POINTS = 64
N_CURVE_POINTS = 12


class LeafCurveModel(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(3, width), nn.GELU(),
                                   nn.Linear(width, width), nn.GELU(),
                                   nn.Linear(width, width), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * width + 6, 2 * width), nn.GELU(),
                                  nn.Linear(2 * width, width), nn.GELU(),
                                  nn.Linear(width, N_CURVE_POINTS * 3))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        features = self.point(points)
        pooled = torch.cat([features.max(1).values, features.mean(1),
                            points.mean(1), points.amin(1)], dim=-1)
        curve = self.head(pooled).reshape(-1, N_CURVE_POINTS, 3)
        return curve


def make_examples(cache_path: Path, label_path: Path, instance_path: Path,
                  min_support: int = 18) -> dict[str, list[tuple[np.ndarray, np.ndarray, float]]]:
    with np.load(cache_path) as loaded:
        xyz = loaded["xyz"].astype(np.float32)
        paths = loaded["path"].astype(str)
        genotype = loaded["genotype"].astype(str)
    with np.load(label_path) as loaded:
        label = loaded["label"].astype(np.int16)
        label_paths = loaded["path"].astype(str)
    with np.load(instance_path) as loaded:
        centerline = loaded["centerline"].astype(np.float32)
        count = loaded["count"].astype(int)
        instance_paths = loaded["path"].astype(str)
    if not (np.array_equal(paths, label_paths)
            and np.array_equal(paths, instance_paths)):
        raise ValueError("real cache, pseudo-labels, and centerlines are not aligned")
    result: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {
        "train": [], "validation": []}
    for scan_index, path in enumerate(paths):
        if genotype[scan_index] in TEST_GENOTYPES:
            continue
        split = "validation" if genotype[scan_index] in VAL_GENOTYPES else "train"
        skeleton = parse_procedural_skeleton(Path(path) / "skeleton_procedural.txt")
        height = max(float(np.ptp(skeleton.stem[:, 1])), .1)
        low = skeleton.stem[skeleton.stem[:, 1] <= skeleton.stem[0, 1] + .2 * height]
        axis = np.median((low if len(low) else skeleton.stem)[:, [0, 2]], axis=0)
        for leaf_index in range(int(count[scan_index])):
            group = xyz[scan_index, label[scan_index] == leaf_index + 1]
            if len(group) < min_support:
                continue
            target = centerline[scan_index, leaf_index].copy()
            target[:, 0] -= axis[0] / height
            target[:, 2] -= axis[1] / height
            result[split].append((group / height, target, height))
    return result


class LeafGroupDataset(Dataset):
    def __init__(self, examples: list[tuple[np.ndarray, np.ndarray, float]],
                 train: bool):
        self.examples, self.train = examples, train

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        group, curve, height = self.examples[index]
        if self.train:
            keep = np.random.choice(len(group), max(12, int(len(group) *
                                    np.random.uniform(.35, 1.))), replace=False)
            chosen = np.random.choice(keep, N_GROUP_POINTS,
                                      replace=len(keep) < N_GROUP_POINTS)
            points = group[chosen].copy()
            target = curve.copy()
            angle = np.random.uniform(-np.pi, np.pi)
            cosine, sine = np.cos(angle), np.sin(angle)
            for array in (points, target):
                x, z = array[:, 0].copy(), array[:, 2].copy()
                array[:, 0] = cosine * x + sine * z
                array[:, 2] = -sine * x + cosine * z
        else:
            chosen = np.linspace(0, len(group) - 1, N_GROUP_POINTS).round().astype(int)
            points = group[chosen].copy()
            target = curve.copy()
        return (torch.from_numpy(points.astype(np.float32)),
                torch.from_numpy(target.astype(np.float32)),
                torch.tensor(height, dtype=torch.float32))


def curve_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    body = F.smooth_l1_loss(predicted, target, beta=.04)
    base = F.smooth_l1_loss(predicted[:, 0], target[:, 0], beta=.04)
    tip = F.smooth_l1_loss(predicted[:, -1], target[:, -1], beta=.04)
    return body + .6 * base + .2 * tip


@torch.no_grad()
def evaluate(model: LeafCurveModel, loader: DataLoader,
             device: torch.device) -> dict:
    model.eval()
    body, base, tip = [], [], []
    for points, target, height in loader:
        prediction = model(points.to(device)).cpu()
        distance = torch.linalg.vector_norm(prediction - target, dim=-1)
        body.extend((distance.mean(1) * height).tolist())
        base.extend((distance[:, 0] * height).tolist())
        tip.extend((distance[:, -1] * height).tolist())
    return {"centerline_mean_m": float(np.mean(body)),
            "base_mean_m": float(np.mean(base)),
            "tip_mean_m": float(np.mean(tip)), "leaves": len(body)}


@torch.no_grad()
def predict_curve(model: LeafCurveModel, group: np.ndarray,
                  height: float, device: torch.device) -> np.ndarray:
    """Return twelve full centerline points in observation-frame metres."""
    points = np.asarray(group, np.float32)
    if len(points) < 12:
        raise ValueError("leaf group has too few observed points")
    chosen = np.linspace(0, len(points) - 1, N_GROUP_POINTS).round().astype(int)
    normalized = torch.from_numpy((points[chosen] / max(height, .1))[None]).to(device)
    model.eval()
    return (model(normalized)[0].cpu().numpy() * max(height, .1)).astype(np.float32)


def load_curve_model(path: Path, device: torch.device) -> LeafCurveModel:
    saved = torch.load(path, map_location=device, weights_only=False)
    model = LeafCurveModel(saved["width"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data/r151_curve_state_targets.npz"))
    parser.add_argument("--labels", type=Path, default=Path("data/r227_real_organ_labels.npz"))
    parser.add_argument("--instances", type=Path, default=Path("data/r210_real_leaf_instances.npz"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=250)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r250_leaf_local_curve_train.json"))
    parser.add_argument("--out-ckpt", type=Path,
                        default=Path("checkpoints/r250_leaf_local_curve.pt"))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    examples = make_examples(args.cache, args.labels, args.instances)
    loaders = {name: DataLoader(LeafGroupDataset(group, train=name == "train"),
                                batch_size=args.batch, shuffle=name == "train")
               for name, group in examples.items()}
    model = LeafCurveModel(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_epoch, best_state, stale, history = float("inf"), -1, None, 0, []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for points, target, _ in loaders["train"]:
            prediction = model(points.to(device))
            loss = curve_loss(prediction, target.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model, loaders["validation"], device)
        score = validation["centerline_mean_m"] + .5 * validation["base_mean_m"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation": validation, "selection_score_m": score})
        print(f"epoch {epoch:02d} loss {np.mean(losses):.4f} "
              f"val curve {validation['centerline_mean_m']:.3f} m "
              f"base {validation['base_mean_m']:.3f} m", flush=True)
        if score < best - 1e-5:
            best, best_epoch, best_state, stale = (
                score, epoch, copy.deepcopy(model.state_dict()), 0)
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    result = {"config": {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()},
              "examples": {name: len(group) for name, group in examples.items()},
              "best_epoch": best_epoch,
              "final_validation": evaluate(model, loaders["validation"], device),
              "history": history}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "width": args.width,
                "best_epoch": best_epoch}, args.out_ckpt)
    print(json.dumps({"examples": result["examples"],
                      "best_epoch": best_epoch,
                      "final_validation": result["final_validation"]}, indent=2))


if __name__ == "__main__":
    main()
