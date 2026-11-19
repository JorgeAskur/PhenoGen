"""Learned leaf-instance baseline: PointGroup on a Point Transformer (R344).

Rules: ``reports/r344_learned_baseline_protocol.md``. The model segments leaf
instances directly from the input points, with no procedural model or
fitting. It trains on the data PhenoParse's learned parts used: the synthetic
``cache_v5_c32`` plants and the 480 real training-genotype scans with their
skeleton-derived point labels. Settings are chosen on the 80 B104/T234 real
validation scans. MaizeField3D is validation only: ``--maizefield3d`` runs
once, after the settings are frozen, and reads labels only after every
prediction is saved.

The architecture follows PointGroup (Jiang et al., CVPR 2020) and the Point
Transformer segmentation network (Zhao et al., ICCV 2021), in plain PyTorch.

usage:
    python -m phenoparse.r344_learned_baseline --train
    python -m phenoparse.r344_learned_baseline --select
    python -m phenoparse.r344_learned_baseline --local
    python -m phenoparse.r344_learned_baseline --maizefield3d
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path("reports/r344_learned_baseline")
CHECKPOINT = Path("checkpoints/r344_pointgroup.pt")
SETTINGS = ROOT / "settings.json"
SYNTHETIC = Path("data/cache_v5_c32")
REAL = Path("data/r151_curve_state_targets.npz")
REAL_LABELS = Path("data/r227_real_organ_labels.npz")

N_POINTS = 4096
IGNORE = -100
STEM, LEAF = 0, 1
ITERATIONS = 30_000
SCORE_START = 10_000
BATCH_SYNTHETIC, BATCH_REAL = 12, 4
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
RADII = (.01, .02, .03, .05)
MIN_POINTS = (10, 25, 50)
THRESHOLDS = (.1, .3, .5)
NMS_IOU = .3
TRAIN_RADIUS, TRAIN_MIN_POINTS = .03, 25
MIN_TARGET_POINTS = 20
CAP = .075


# ---------------------------------------------------------------- labels, data

def synthetic_labels(label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``cache_v5_c32`` labels: -1 stem, k >= 0 leaf k."""
    label = np.asarray(label, np.int64)
    return np.where(label < 0, STEM, LEAF), np.where(label >= 0, label, -1)


def real_labels(label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r227 labels: -1 ignored, 0 stem, k >= 1 leaf k."""
    label = np.asarray(label, np.int64)
    semantic = np.where(label < 0, IGNORE, np.where(label == 0, STEM, LEAF))
    return semantic, np.where(label >= 1, label, -1)


def augment(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random yaw about the vertical (y) axis, scale 0.9-1.1, clipped jitter."""
    angle = rng.uniform(0., 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    xyz = (xyz @ rotation.T) * rng.uniform(.9, 1.1)
    return xyz + np.clip(rng.normal(0., .002, xyz.shape), -.005, .005)


def real_split(genotypes: np.ndarray) -> np.ndarray:
    from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
    return np.array(["test" if g in TEST_GENOTYPES else "val" if g in VAL_GENOTYPES
                     else "train" for g in genotypes.astype(str)])


class PlantSet:
    """Point clouds with semantic and instance labels, sampled to N_POINTS."""

    def __init__(self, xyz: np.ndarray, labels: np.ndarray, convert):
        self.xyz, self.labels, self.convert = xyz, labels, convert

    def __len__(self) -> int:
        return len(self.xyz)

    def sample(self, index: int, rng: np.random.Generator, train: bool = True):
        xyz = self.xyz[index]
        pick = rng.choice(len(xyz), N_POINTS, replace=len(xyz) < N_POINTS)
        semantic, instance = self.convert(self.labels[index][pick])
        points = xyz[pick].astype(np.float64)
        return (augment(points, rng) if train else points), semantic, instance


def synthetic_set(part: str, shards: int | None = None) -> PlantSet:
    keep = {int(name.split("_")[1]) for name in
            Path(f"splits/random_{part}.txt").read_text().split() if name}
    xyz, labels = [], []
    for shard in sorted(SYNTHETIC.glob("shard_*.npz"))[:shards]:
        data = np.load(shard)
        rows = np.isin(data["pid"], list(keep))
        xyz.append(data["xyz"][rows])
        labels.append(data["label"][rows])
    return PlantSet(np.concatenate(xyz), np.concatenate(labels), synthetic_labels)


def real_set(part: str) -> PlantSet:
    cache, labels = np.load(REAL), np.load(REAL_LABELS)
    if not np.array_equal(cache["path"], labels["path"]):
        raise ValueError("real cache and r227 labels are not aligned")
    rows = real_split(cache["genotype"]) == part
    return PlantSet(cache["xyz"][rows], labels["label"][rows], real_labels)


# ---------------------------------------------------------------- geometry ops

def knn(query: torch.Tensor, key: torch.Tensor, k: int) -> torch.Tensor:
    """Indices (B, M, k) of the k nearest ``key`` points to each ``query`` point."""
    return torch.cdist(query, key).topk(min(k, key.shape[1]), dim=-1, largest=False).indices


def gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """values (B, N, C) and index (B, M, k) -> (B, M, k, C)."""
    batch, count, k = index.shape
    flat = index.reshape(batch, count * k, 1).expand(-1, -1, values.shape[-1])
    return torch.gather(values, 1, flat).reshape(batch, count, k, values.shape[-1])


def farthest_point_sample(xyz: torch.Tensor, count: int) -> torch.Tensor:
    """Farthest-point sampling from index 0, as in the Point Transformer code."""
    batch, n, _ = xyz.shape
    index = torch.zeros(batch, count, dtype=torch.long, device=xyz.device)
    distance = torch.full((batch, n), float("inf"), device=xyz.device)
    farthest = torch.zeros(batch, dtype=torch.long, device=xyz.device)
    rows = torch.arange(batch, device=xyz.device)
    for i in range(count):
        index[:, i] = farthest
        centre = xyz[rows, farthest][:, None]
        distance = torch.minimum(distance, ((xyz - centre) ** 2).sum(-1))
        farthest = distance.argmax(-1)
    return index


def interpolate(source_xyz: torch.Tensor, target_xyz: torch.Tensor,
                source_x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Inverse-distance interpolation from the k nearest source points."""
    distance, index = torch.cdist(target_xyz, source_xyz).topk(
        min(k, source_xyz.shape[1]), dim=-1, largest=False)
    weight = 1. / (distance + 1e-8)
    weight = weight / weight.sum(-1, keepdim=True)
    return (gather(source_x, index) * weight[..., None]).sum(2)


def norm(layer: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    """BatchNorm1d over the last dimension of any-rank input."""
    return layer(x.reshape(-1, x.shape[-1])).reshape(x.shape)


# ---------------------------------------------------------------- the network

class PointTransformerLayer(nn.Module):
    """Vector self-attention over k neighbours with a learned position encoding."""

    def __init__(self, planes: int, share: int = 8):
        super().__init__()
        self.share = share
        self.q, self.k, self.v = (nn.Linear(planes, planes) for _ in range(3))
        self.p1, self.p_bn, self.p2 = nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Linear(3, planes)
        self.w_bn1 = nn.BatchNorm1d(planes)
        self.w1 = nn.Linear(planes, planes // share)
        self.w_bn2 = nn.BatchNorm1d(planes // share)
        self.w2 = nn.Linear(planes // share, planes // share)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor, neighbours: torch.Tensor):
        query = self.q(x)
        key, value = gather(self.k(x), neighbours), gather(self.v(x), neighbours)
        relative = gather(xyz, neighbours) - xyz[:, :, None]
        position = self.p2(F.relu(norm(self.p_bn, self.p1(relative))))
        weight = key - query[:, :, None] + position
        weight = self.w1(F.relu(norm(self.w_bn1, weight)))
        weight = self.w2(F.relu(norm(self.w_bn2, weight))).softmax(dim=2)
        batch, count, k, channels = value.shape
        grouped = (value + position).view(batch, count, k, self.share, channels // self.share)
        return (grouped * weight[:, :, :, None]).sum(2).reshape(batch, count, channels)


class PointTransformerBlock(nn.Module):
    def __init__(self, planes: int, share: int = 8):
        super().__init__()
        self.l1, self.b1 = nn.Linear(planes, planes, bias=False), nn.BatchNorm1d(planes)
        self.attention, self.b2 = PointTransformerLayer(planes, share), nn.BatchNorm1d(planes)
        self.l3, self.b3 = nn.Linear(planes, planes, bias=False), nn.BatchNorm1d(planes)

    def forward(self, xyz, x, neighbours):
        y = F.relu(norm(self.b1, self.l1(x)))
        y = F.relu(norm(self.b2, self.attention(xyz, y, neighbours)))
        return F.relu(x + norm(self.b3, self.l3(y)))


class TransitionDown(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, neighbours: int):
        super().__init__()
        self.stride, self.neighbours = stride, neighbours
        self.linear = nn.Linear(cin if stride == 1 else cin + 3, cout, bias=False)
        self.bn = nn.BatchNorm1d(cout)

    def forward(self, xyz, x):
        if self.stride == 1:
            return xyz, F.relu(norm(self.bn, self.linear(x)))
        index = farthest_point_sample(xyz, xyz.shape[1] // self.stride)
        centre = torch.gather(xyz, 1, index[..., None].expand(-1, -1, 3))
        neighbours = knn(centre, xyz, self.neighbours)
        grouped = torch.cat([gather(xyz, neighbours) - centre[:, :, None],
                             gather(x, neighbours)], -1)
        return centre, F.relu(norm(self.bn, self.linear(grouped))).max(dim=2).values


class TransitionUp(nn.Module):
    def __init__(self, cin: int, cout: int | None = None):
        super().__init__()
        self.top = cout is None
        if self.top:
            self.l1, self.b1 = nn.Linear(2 * cin, cin), nn.BatchNorm1d(cin)
            self.l2 = nn.Linear(cin, cin)
        else:
            self.l1, self.b1 = nn.Linear(cout, cout), nn.BatchNorm1d(cout)
            self.l2, self.b2 = nn.Linear(cin, cout), nn.BatchNorm1d(cout)

    def forward(self, xyz, x, coarse_xyz=None, coarse_x=None):
        if self.top:
            mean = F.relu(self.l2(x.mean(1, keepdim=True))).expand_as(x)
            return F.relu(norm(self.b1, self.l1(torch.cat([x, mean], -1))))
        fine = F.relu(norm(self.b1, self.l1(x)))
        return fine + interpolate(coarse_xyz, xyz, F.relu(norm(self.b2, self.l2(coarse_x))))


class PointGroupNet(nn.Module):
    """Point Transformer U-Net with PointGroup's semantic and offset heads."""

    PLANES, BLOCKS = (32, 64, 128, 256, 512), (2, 3, 4, 6, 3)
    STRIDES, NEIGHBOURS = (1, 4, 4, 4, 4), (8, 16, 16, 16, 16)

    def __init__(self, share: int = 8):
        super().__init__()
        cin, self.down, self.enc = 3, nn.ModuleList(), nn.ModuleList()
        for planes, blocks, stride, k in zip(self.PLANES, self.BLOCKS, self.STRIDES,
                                              self.NEIGHBOURS):
            self.down.append(TransitionDown(cin, planes, stride, k))
            self.enc.append(nn.ModuleList(PointTransformerBlock(planes, share)
                                          for _ in range(blocks)))
            cin = planes
        ups = [TransitionUp(512)] + [TransitionUp(self.PLANES[i + 1], self.PLANES[i])
                                     for i in range(3, -1, -1)]
        self.up = nn.ModuleList(ups)
        self.dec = nn.ModuleList(PointTransformerBlock(p, share)
                                 for p in (512, 256, 128, 64, 32))
        self.semantic = nn.Sequential(nn.Linear(32, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                      nn.Linear(32, 2))
        self.offset = nn.Sequential(nn.Linear(32, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                    nn.Linear(32, 3))
        self.score = ScoreNet(32)

    def forward(self, xyz: torch.Tensor):
        levels, x = [], xyz
        for down, blocks, k in zip(self.down, self.enc, self.NEIGHBOURS):
            xyz, x = down(xyz, x)
            neighbours = knn(xyz, xyz, k)
            for block in blocks:
                x = block(xyz, x, neighbours)
            levels.append((xyz, x, neighbours))
        coarse_xyz, coarse_x = None, None
        for depth, (up, block) in enumerate(zip(self.up, self.dec)):
            xyz, skip, neighbours = levels[4 - depth]
            x = (up(xyz, skip) if depth == 0 else up(xyz, skip, coarse_xyz, coarse_x))
            x = block(xyz, x, neighbours)
            coarse_xyz, coarse_x = xyz, x
        batch, count, _ = x.shape
        flat = x.reshape(batch * count, -1)
        return (self.semantic(flat).reshape(batch, count, 2),
                self.offset(flat).reshape(batch, count, 3), x)


class ScoreNet(nn.Module):
    """PointGroup's proposal scorer, as a PointNet over each group's points."""

    def __init__(self, channels: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(channels + 3, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU())
        self.out = nn.Linear(64, 1)

    def forward(self, features: torch.Tensor, xyz: torch.Tensor,
                groups: list[np.ndarray]) -> torch.Tensor:
        """features (N, C) and xyz (N, 3) of one plant; groups index into them."""
        member = torch.as_tensor(np.concatenate(groups), device=features.device)
        owner = torch.as_tensor(np.repeat(np.arange(len(groups)), [len(g) for g in groups]),
                                device=features.device)
        points = xyz[member]
        centre = torch.zeros(len(groups), 3, device=xyz.device).index_add_(0, owner, points)
        centre = centre / torch.bincount(owner, minlength=len(groups))[:, None]
        hidden = self.mlp(torch.cat([features[member], points - centre[owner]], -1))
        pooled = torch.full((len(groups), hidden.shape[1]), -torch.inf,
                            device=hidden.device).scatter_reduce(
            0, owner[:, None].expand_as(hidden), hidden, reduce="amax")
        return self.out(pooled).squeeze(-1)


# ---------------------------------------------------------------- losses, groups

def offset_targets(xyz: torch.Tensor, instance: torch.Tensor):
    """Vector from each labelled leaf point to its instance centroid."""
    batch, count, _ = xyz.shape
    slots = int(instance.max().item()) + 2 if instance.numel() else 1
    slot = torch.where(instance >= 0, instance, slots - 1)
    total = torch.zeros(batch, slots, 3, device=xyz.device).scatter_add_(
        1, slot[..., None].expand(-1, -1, 3), xyz)
    number = torch.zeros(batch, slots, device=xyz.device).scatter_add_(
        1, slot, torch.ones_like(slot, dtype=xyz.dtype))
    centroid = total / number.clamp(min=1)[..., None]
    return torch.gather(centroid, 1, slot[..., None].expand(-1, -1, 3)) - xyz, instance >= 0


def point_losses(semantic_logits, offsets, xyz, semantic, instance) -> dict:
    target, valid = offset_targets(xyz, instance)
    semantic_loss = F.cross_entropy(semantic_logits.reshape(-1, 2), semantic.reshape(-1),
                                    ignore_index=IGNORE)
    if valid.any():
        predicted, wanted = offsets[valid], target[valid]
        offset_loss = (predicted - wanted).abs().sum(-1).mean()
        direction_loss = -F.cosine_similarity(predicted, wanted, dim=-1, eps=1e-8).mean()
    else:
        offset_loss = direction_loss = offsets.sum() * 0.
    return {"semantic": semantic_loss, "offset": offset_loss, "direction": direction_loss}


def radius_groups(points: np.ndarray, radius: float, min_points: int) -> list[np.ndarray]:
    """Connected components of the radius graph with at least ``min_points``."""
    if len(points) < max(min_points, 1):
        return []
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label)
    return [np.flatnonzero(label == group) for group in np.flatnonzero(sizes >= min_points)]


def proposals(xyz: np.ndarray, leaf_probability: np.ndarray, offsets: np.ndarray,
              radius: float, min_points: int) -> list[np.ndarray]:
    """PointGroup's dual set: groups in original and in shifted coordinates."""
    leaf = np.flatnonzero(leaf_probability > .5)
    found = []
    for coordinates in (xyz[leaf], xyz[leaf] + offsets[leaf]):
        found.extend(leaf[group] for group in radius_groups(coordinates, radius, min_points))
    return found


def masks(groups: list[np.ndarray], count: int) -> np.ndarray:
    out = np.zeros((len(groups), count), dtype=bool)
    for row, group in enumerate(groups):
        out[row, group] = True
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """IoU between boolean mask rows, optionally only over ``valid`` points."""
    if valid is not None:
        a, b = a[:, valid], b[:, valid]
    a, b = a.astype(np.float32), b.astype(np.float32)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.)


def score_targets(groups: list[np.ndarray], instance: np.ndarray,
                  semantic: np.ndarray) -> np.ndarray:
    """PointGroup's soft score targets from each group's best IoU with a leaf."""
    ids = np.unique(instance[instance >= 0])
    if not len(groups):
        return np.zeros(0)
    if not len(ids):
        return np.zeros(len(groups))
    truth = instance[None] == ids[:, None]
    best = iou_matrix(masks(groups, len(instance)), truth, semantic != IGNORE).max(1)
    return np.clip((best - .25) / .5, 0., 1.)


def non_maximum_suppression(groups: list[np.ndarray], scores: np.ndarray,
                            count: int, threshold: float = NMS_IOU) -> list[int]:
    if not groups:
        return []
    overlap = iou_matrix(masks(groups, count), masks(groups, count))
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if all(overlap[i, j] <= threshold for j in keep):
            keep.append(int(i))
    return keep


# ---------------------------------------------------------------- training

def draw_batch(synthetic: PlantSet, real: PlantSet, rng: np.random.Generator):
    items = ([synthetic.sample(int(i), rng) for i in rng.integers(len(synthetic), size=BATCH_SYNTHETIC)]
             + [real.sample(int(i), rng) for i in rng.integers(len(real), size=BATCH_REAL)])
    return [np.stack(part) for part in zip(*items)]


def learning_rate(iteration: int) -> float:
    return .5 * LEARNING_RATE * (1 + math.cos(math.pi * iteration / ITERATIONS))


def train(iterations: int = ITERATIONS, seed: int = 0, score_start: int = SCORE_START,
          checkpoint: Path = CHECKPOINT, root: Path = ROOT, shards: int | None = None) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    started = time.time()
    synthetic, real = synthetic_set("train", shards), real_set("train")
    print(f"synthetic {len(synthetic)}, real {len(real)} training plants "
          f"(loaded in {time.time() - started:.0f}s)", flush=True)
    model = PointGroupNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    log, window = [], []
    root.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for iteration in range(iterations):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(iteration)
        xyz, semantic, instance = draw_batch(synthetic, real, rng)
        xyz_t = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        semantic_t = torch.as_tensor(semantic, device=device)
        instance_t = torch.as_tensor(instance, device=device)
        logits, offsets, features = model(xyz_t)
        losses = point_losses(logits, offsets, xyz_t, semantic_t, instance_t)
        if iteration >= score_start:
            losses["score"] = score_loss(model, xyz, xyz_t, logits, offsets, features,
                                         semantic, instance)
        total = sum(losses.values())
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        window.append({name: float(value.detach()) for name, value in losses.items()})
        if (iteration + 1) % 100 == 0:
            mean = {name: float(np.mean([w[name] for w in window if name in w]))
                    for name in window[-1]}
            log.append({"iteration": iteration + 1, "seconds": round(time.time() - started),
                        **mean})
            print(json.dumps(log[-1]), flush=True)
            window = []
        if (iteration + 1) % 5000 == 0 or iteration + 1 == iterations:
            torch.save({"state_dict": model.state_dict(), "iteration": iteration + 1,
                        "seed": seed, "protocol": "reports/r344_learned_baseline_protocol.md"},
                       checkpoint)
            (root / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def score_loss(model, xyz, xyz_t, logits, offsets, features, semantic, instance):
    probability = logits.detach().softmax(-1)[..., LEAF].cpu().numpy()
    shift = offsets.detach().cpu().numpy()
    predicted, wanted = [], []
    for b in range(len(xyz)):
        groups = proposals(xyz[b], probability[b], shift[b], TRAIN_RADIUS, TRAIN_MIN_POINTS)
        if not groups:
            continue
        predicted.append(model.score(features[b], xyz_t[b], groups))
        wanted.append(torch.as_tensor(score_targets(groups, instance[b], semantic[b]),
                                      dtype=torch.float32, device=xyz_t.device))
    if not predicted:
        return logits.sum() * 0.
    return F.binary_cross_entropy_with_logits(torch.cat(predicted), torch.cat(wanted))


# ---------------------------------------------------------------- inference

def load_model(device: str = "cuda") -> PointGroupNet:
    saved = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = PointGroupNet().to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def checkpoint_hash() -> str:
    return hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()


@torch.no_grad()
def raw_outputs(model: PointGroupNet, xyz: np.ndarray) -> dict:
    """Leaf probability, offsets and features for one plant of N_POINTS points."""
    device = next(model.parameters()).device
    xyz_t = torch.as_tensor(xyz[None], dtype=torch.float32, device=device)
    logits, offsets, features = model(xyz_t)
    return {"xyz": xyz, "xyz_t": xyz_t[0], "features": features[0],
            "leaf": logits[0].softmax(-1)[:, LEAF].cpu().numpy(),
            "offsets": offsets[0].cpu().numpy()}


@torch.no_grad()
def predict_instances(model: PointGroupNet, raw: dict, radius: float,
                      min_points: int, threshold: float) -> list[np.ndarray]:
    """Leaf instances as index arrays into ``raw['xyz']``."""
    groups = proposals(raw["xyz"], raw["leaf"], raw["offsets"], radius, min_points)
    if not groups:
        return []
    scores = torch.sigmoid(model.score(raw["features"], raw["xyz_t"], groups)).cpu().numpy()
    keep = non_maximum_suppression(groups, scores, len(raw["xyz"]))
    return [groups[i] for i in keep if scores[i] >= threshold]


def sample_input(points: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), N_POINTS, replace=len(points) < N_POINTS)]


def propagate(sample: np.ndarray, groups: list[np.ndarray], points: np.ndarray
              ) -> list[np.ndarray]:
    """Give every input point the instance of its nearest sampled point."""
    owner = np.full(len(sample), -1)
    for index, group in enumerate(groups):
        owner[group] = index
    nearest = owner[cKDTree(sample).query(points)[1]]
    return [points[nearest == index] for index in range(len(groups))
            if np.any(nearest == index)]


def match_counts(predicted: list[np.ndarray], labelled: list[np.ndarray],
                 cap: float = CAP) -> int:
    """R341's matching: median labelled-point distance, one-to-one, under ``cap``."""
    if not predicted or not labelled:
        return 0
    trees = [cKDTree(points) for points in predicted]
    distance = np.asarray([[np.median(tree.query(group)[0]) for group in labelled]
                           for tree in trees])
    size = max(distance.shape)
    cost = np.full((size, size), cap)
    cost[:distance.shape[0], :distance.shape[1]] = np.minimum(distance, cap)
    rows, cols = linear_sum_assignment(cost)
    return int(sum(1 for i, j in zip(rows, cols) if i < len(predicted)
                   and j < len(labelled) and distance[i, j] < cap))


# ---------------------------------------------------------------- selection

def select() -> dict:
    """Choose r, N and tau on the 80 B104/T234 validation scans (r227 targets)."""
    model = load_model()
    cache, labels = np.load(REAL), np.load(REAL_LABELS)
    rows = np.flatnonzero(real_split(cache["genotype"]) == "val")
    plants = []
    for row in rows:
        xyz = cache["xyz"][row].astype(np.float64)
        label = labels["label"][row]
        ids, counts = np.unique(label[label >= 1], return_counts=True)
        targets = [xyz[label == leaf] for leaf in ids[counts >= MIN_TARGET_POINTS]]
        plants.append((raw_outputs(model, xyz), targets))
    grid = []
    for radius in RADII:
        for min_points in MIN_POINTS:
            for threshold in THRESHOLDS:
                matched = labelled = predicted = 0
                for raw, targets in plants:
                    found = [raw["xyz"][g] for g in
                             predict_instances(model, raw, radius, min_points, threshold)]
                    matched += match_counts(found, targets)
                    labelled += len(targets)
                    predicted += len(found)
                grid.append({"radius": radius, "min_points": min_points,
                             "threshold": threshold, "matched": matched,
                             "labelled": labelled, "predicted": predicted,
                             "f1": 2 * matched / (labelled + predicted)})
                print(json.dumps(grid[-1]), flush=True)
    best = max(grid, key=lambda g: (round(g["f1"], 12), -g["min_points"], -g["threshold"]))
    payload = {"protocol": "reports/r344_learned_baseline_protocol.md",
               "checkpoint": str(CHECKPOINT), "checkpoint_sha256": checkpoint_hash(),
               "scans": len(rows), "chosen": best, "grid": grid}
    if SETTINGS.exists():
        raise ValueError(f"{SETTINGS} exists: settings are chosen once")
    SETTINGS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("chosen", json.dumps(best))
    return payload


def frozen_settings() -> dict:
    settings = json.loads(SETTINGS.read_text())
    if settings["checkpoint_sha256"] != checkpoint_hash():
        raise ValueError("the checkpoint changed after the settings were chosen")
    return settings["chosen"]


def predict_points(model: PointGroupNet, points: np.ndarray, seed: int,
                   chosen: dict) -> list[np.ndarray]:
    sample = sample_input(points, seed)
    groups = predict_instances(model, raw_outputs(model, sample), chosen["radius"],
                               chosen["min_points"], chosen["threshold"])
    return propagate(sample, groups, points)


# ---------------------------------------------------------------- evaluation

def local() -> dict:
    """The 36 reviewed scans, scored as R330/R342 (a development check)."""
    from .r330_reviewed_correspondence import model_artifacts
    from .r331_placement_oracle import source_groups
    from .r336_component_trajectory import selection_points
    from .r342_track_baseline import score_lines
    chosen, model = frozen_settings(), load_model()
    manifest = json.loads(Path("splits/r330_reviewed_all_stages.json").read_text())
    cache = np.load(REAL)
    labels = {c: np.load(f"annotations/{c}/manual_labels.npz") for c in ("r241", "r273")}
    split = real_split(cache["genotype"])
    rows = []
    for item in manifest["rows"]:
        source = int(item["source_index"])
        eval_row, _ = model_artifacts("r315", source)
        leaves = predict_points(model, selection_points(eval_row), source, chosen)
        groups = source_groups(source, item, cache, labels[item["annotation_cohort"]])
        score = score_lines(leaves, groups)
        rows.append({"source_index": source, "genotype": item["genotype"],
                     "stage": int(item["stage"]), "real_split": str(split[source]), **score})
        print(f"{source} {item['genotype']} stage {item['stage']}: "
              f"{score['matched']}/{score['manual_leaves']}, {score['fitted_leaves']} instances",
              flush=True)
    summary = {}
    for cohort, subset in (("mature", [r for r in rows if r["stage"] == 2]), ("all", rows)):
        matched = sum(r["matched"] for r in subset)
        visible = sum(r["manual_leaves"] for r in subset)
        found = sum(r["fitted_leaves"] for r in subset)
        summary[cohort] = {"scans": len(subset), "matched": matched, "visible": visible,
                           "leaves": found, "recall": matched / visible,
                           "precision": matched / found if found else 0.}
    (ROOT / "local.json").write_text(json.dumps(
        {"note": "30 of 36 scans are real training scans for this model and for R151",
         "settings": chosen, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def maizefield3d() -> dict:
    """One run on R343's 60 validation plants; labels read only after predicting."""
    import zipfile
    from .r340_maizefield3d_score import labeled_groups
    from .r341_maizefield3d_exact_score import score_exact
    from .r343_maizefield3d_validation import DATA, INFERENCE, selection_reference
    from .r343_maizefield3d_validation import ROOT as R343
    output = ROOT / "maizefield3d.json"
    if output.exists():
        raise ValueError(f"{output} exists: the MaizeField3D check runs once")
    chosen, model = frozen_settings(), load_model()
    payload = json.loads(INFERENCE.read_text())
    predictions = ROOT / "maizefield3d_predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    for source in payload["rows"]:
        index = int(source["source_index"])
        path = predictions / f"source_{index}.npz"
        if path.exists():
            continue
        row = json.loads((R343 / "r315" / "eval" / f"source_{index}.json").read_text())["rows"][0]
        leaves = predict_points(model, selection_reference(row, source["point_cloud"]),
                                index, chosen)
        np.savez_compressed(path, points=np.concatenate(leaves) if leaves else np.zeros((0, 3)),
                            owner=np.repeat(np.arange(len(leaves)), [len(l) for l in leaves]))
        print(f"PREDICT {source['id']}: {len(leaves)} instances", flush=True)
    r343 = {r["source_index"]: r for r in
            json.loads((R343 / "summary.json").read_text())["rows"]}
    rows = []
    with zipfile.ZipFile(DATA / "SegmentedPCD_100k.zip") as archive:
        for source in payload["rows"]:
            index = int(source["source_index"])
            row = json.loads((R343 / "r315" / "eval" / f"source_{index}.json").read_text())["rows"][0]
            frame = {key: np.asarray(row["input_frame"][key], float) for key in ("rotation", "origin")}
            groups, _ = labeled_groups(archive, source["id"], frame)
            saved = np.load(predictions / f"source_{index}.npz")
            leaves = [saved["points"][saved["owner"] == k] for k in np.unique(saved["owner"])]
            entry = {"id": source["id"], "source_index": index, "labeled": len(groups),
                     "instances": len(leaves)}
            result = score_exact(leaves, groups) if leaves else None
            for cap in ("50", "75", "100"):
                matched = result["thresholds"][cap]["matched"] if result else 0
                entry[cap] = {"matched": matched, "recall": matched / len(groups),
                              "precision": matched / len(leaves) if leaves else 0.}
            entry["r315_75"] = r343[index]["r315"]
            entry["merged_75"] = r343[index]["merged"]
            rows.append(entry)
    summary = {"plants": len(rows), "labeled": sum(r["labeled"] for r in rows),
               "instances": sum(r["instances"] for r in rows)}
    for cap in ("50", "75", "100"):
        matched = sum(r[cap]["matched"] for r in rows)
        summary[cap] = {"matched": matched, "recall": matched / summary["labeled"],
                        "precision": matched / summary["instances"] if summary["instances"] else 0.}
    difference = [r["75"]["matched"] - r["r315_75"]["matched"] for r in rows]
    summary["against_r315_75"] = {"baseline_more_matches": sum(d > 0 for d in difference),
                                  "baseline_fewer_matches": sum(d < 0 for d in difference)}
    output.write_text(json.dumps({"protocol": "reports/r344_learned_baseline_protocol.md",
                                  "settings": chosen, "summary": summary, "rows": rows},
                                 indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--train", "--select", "--local", "--maizefield3d"):
        action.add_argument(flag, action="store_true")
    parser.add_argument("--smoke", type=Path, default=None,
                        help="smoke test: a short run on one shard, written to this folder")
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if args.train and args.smoke:
        train(args.iterations, score_start=args.iterations // 2,
              checkpoint=args.smoke / "smoke.pt", root=args.smoke, shards=1)
    elif args.train:
        train()
    elif args.select:
        select()
    elif args.local:
        local()
    else:
        maizefield3d()


if __name__ == "__main__":
    main()
