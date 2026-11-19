"""R358: an autoregressive leaf proposer that explains points away.

The R151 decoder proposes leaf slots one at a time, but each step sees only
the previous slots' parameters, never what they already cover. It can put two
slots on one blade (duplicates, the main false-leaf source) and decides the
count without asking whether anything is left unexplained.

Here every step sees the cloud plus a flag on the points earlier leaves
explain, and marks the points of the next leaf (bottom to top, by attachment
height); a stop head ends the sequence when no leaf is left. The marked points
are the leaf's own points: its attachment, azimuth and length follow from
them, and R355's local reader can read its native shape from them.

Network: a small DGCNN (three EdgeConv layers, k = 16) on 4,096 points with
(x, y, z, explained) per point, a per-point head for "next leaf" and a global
stop head.

Training (``--train``): the regenerated corpus (R354) with its oracle point
labels; leaves with fewer than 50 points are not targets (nothing to find).
Each sample is one plant at a random step. The explained flag is the earlier
leaves' points with noise, as a real run's mistakes would leave them: 0-15%
of them dropped and 0-10% of the next leaf's points flagged too. R347's and
R349's evaluation plants are excluded.

usage:
    python -m phenoparse.r358_explain_away --build
    python -m phenoparse.r358_explain_away --train
    python -m phenoparse.r358_explain_away --train-own --epochs 8
    python -m phenoparse.r358_explain_away --train-any --epochs 12
    python -m phenoparse.r358_explain_away --train-query --epochs 10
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

SYN_CACHE = Path("data/cache_v6n_c32")
DATA = Path("data/r358_explain_sets.npz")
CKPT = Path("checkpoints/r358_explain_away.pt")
POINTS, MIN_LEAF_POINTS, K = 4096, 50, 16


def _excluded() -> set[int]:
    return {r["pid"] for path in (Path("splits/r347_synthetic.json"), Path("splits/r349_synthetic.json"))
            for r in json.loads(path.read_text())["rows"]}


def build(max_shards: int | None = None) -> dict:
    """4,096-point clouds, per-point leaf rank (bottom to top; -1 for stem/hidden), by split."""
    from .precompute import MEAN, SIGMA
    split = {part: {int(x.split("_")[1]) for x in Path(f"splits/cluster_{part}.txt").read_text().split()}
             for part in ("train", "val", "test")}
    excluded = _excluded()
    rng = np.random.default_rng(358)
    out = {part: {"xyz": [], "rank": [], "count": []} for part in split}
    for shard in sorted(SYN_CACHE.glob("shard_*.npz"))[:max_shards]:
        with np.load(shard) as loaded:
            d = {k: loaded[k] for k in ("xyz", "label", "target", "valid", "pid")}
        for j, pid in enumerate(d["pid"].tolist()):
            part = next((p for p, ids in split.items() if pid in ids), None)
            if part is None or pid in excluded:
                continue
            pick = rng.choice(len(d["xyz"][j]), POINTS, replace=False)
            xyz, label = d["xyz"][j][pick], d["label"][j][pick].astype(np.int64)
            counts = np.bincount(label[label >= 0], minlength=32)
            height = d["target"][j][:, 8] * SIGMA["insertionHeight"] + MEAN["insertionHeight"]
            leaves = [k for k in np.flatnonzero(d["valid"][j]) if counts[k] >= MIN_LEAF_POINTS * POINTS / 8192]
            order = sorted(leaves, key=lambda k: height[k])
            rank = np.full(POINTS, -1, np.int8)
            for r, k in enumerate(order):
                rank[label == k] = r
            out[part]["xyz"].append(xyz.astype(np.float32)); out[part]["rank"].append(rank)
            out[part]["count"].append(len(order))
    arrays = {f"{part}_{k}": np.asarray(v) for part, d in out.items() for k, v in d.items() if d["xyz"]}
    if max_shards is None:
        np.savez_compressed(DATA, **arrays)
    counts = {part: len(d["xyz"]) for part, d in out.items()}
    print(counts, flush=True)
    return arrays


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """(B, N, C) -> (B, N, k) neighbour indices, nearest first (self included)."""
    return torch.cdist(x, x).topk(k, largest=False).indices


def edge(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """EdgeConv input: (B, N, k, 2C) of [x_i, x_j - x_i]."""
    neighbours = x[torch.arange(x.shape[0], device=x.device)[:, None, None], idx]
    centre = x.unsqueeze(2).expand_as(neighbours)
    return torch.cat([centre, neighbours - centre], -1)


class EdgeConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * cin, cout), nn.LayerNorm(cout), nn.GELU(),
                                 nn.Linear(cout, cout))

    def forward(self, x, idx):
        return self.mlp(edge(x, idx)).amax(2)


class ExplainAway(nn.Module):
    """Per-point 'next leaf' logits and a stop logit from (xyz, explained)."""

    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = EdgeConv(4, 64), EdgeConv(64, 64), EdgeConv(64, 128)
        self.lift = nn.Sequential(nn.Linear(256, 512), nn.GELU())
        self.point = nn.Sequential(nn.Linear(256 + 512, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(),
                                   nn.Linear(64, 1))
        self.stop = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, xyz: torch.Tensor, explained: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([xyz, explained.unsqueeze(-1)], -1)
        idx = knn(xyz, K)
        f1 = self.e1(x, idx); f2 = self.e2(f1, idx); f3 = self.e3(f2, idx)
        local = torch.cat([f1, f2, f3], -1)
        glob = self.lift(local).amax(1)
        per_point = self.point(torch.cat([local, glob.unsqueeze(1).expand(-1, local.shape[1], -1)], -1))
        return per_point.squeeze(-1), self.stop(glob).squeeze(-1)


def sample_steps(rank: np.ndarray, count: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each plant, a random step: noisy explained flags, next-leaf targets, stop labels."""
    b, n = rank.shape
    explained = np.zeros((b, n), np.float32)
    target = np.zeros((b, n), np.float32)
    stop = np.zeros(b, np.float32)
    for i in range(b):
        step = rng.integers(0, count[i] + 1)
        done = (rank[i] >= 0) & (rank[i] < step)
        drop = rng.random(n) < rng.uniform(0., .15)
        explained[i] = done & ~drop
        if step == count[i]:
            stop[i] = 1.
        else:
            nxt = rank[i] == step
            target[i] = nxt
            leak = nxt & (rng.random(n) < rng.uniform(0., .10))
            explained[i] = np.maximum(explained[i], leak)
    return explained, target, stop


def train(epochs: int = 30, batch: int = 8, lr: float = 1e-3, seed: int = 358, limit: int | None = None) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    xyz, rank, count = data["train_xyz"][:limit], data["train_rank"][:limit], data["train_count"][:limit]
    model = ExplainAway().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best, best_state, history = -1., None, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(xyz))
        losses = []
        for s in range(0, len(order) - batch + 1, batch):
            idx = order[s:s + batch]
            explained, target, stop = sample_steps(rank[idx], count[idx], rng)
            pts = torch.from_numpy(xyz[idx]).to(device)
            # random yaw: the task does not depend on the plant's orientation
            turn = torch.rand(len(idx), device=device) * 2 * np.pi
            c, s_ = turn.cos()[:, None], turn.sin()[:, None]
            pts = torch.stack([pts[..., 0] * c - pts[..., 2] * s_, pts[..., 1],
                               pts[..., 0] * s_ + pts[..., 2] * c], -1)
            logits, stop_logit = model(pts, torch.from_numpy(explained).to(device))
            tgt = torch.from_numpy(target).to(device)
            pos = tgt.sum().clamp(min=1.); neg = tgt.numel() - pos
            point_loss = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=(neg / pos).clamp(max=50.))
            stop_loss = F.binary_cross_entropy_with_logits(stop_logit, torch.from_numpy(stop).to(device))
            loss = point_loss + stop_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        metrics = evaluate_steps(model, data, "val", device, rng=np.random.default_rng(1))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **metrics})
        print(f"epoch {epoch} loss {np.mean(losses):.4f} {metrics}", flush=True)
        if metrics["next_leaf_iou"] + metrics["stop_accuracy"] > best:
            best, best_state = metrics["next_leaf_iou"] + metrics["stop_accuracy"], copy.deepcopy(model.state_dict())
    torch.save({"state_dict": {k: v.cpu() for k, v in best_state.items()}}, CKPT)
    model.load_state_dict(best_state)
    report = {"history": history, "test_steps": evaluate_steps(model, data, "test", device, np.random.default_rng(2)),
              "test_rollout": rollout_metrics(model, data, "test", device)}
    Path("reports/r358_explain_away.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("test", report["test_steps"], report["test_rollout"], flush=True)
    return report


@torch.no_grad()
def evaluate_steps(model, data, part, device, rng, batch: int = 16, limit: int = 1000) -> dict:
    """Single steps with noisy explained flags: IoU of the next leaf and stop accuracy."""
    model.eval()
    xyz, rank, count = (data[f"{part}_{k}"][:limit] for k in ("xyz", "rank", "count"))
    ious, stops = [], []
    for s in range(0, len(xyz), batch):
        explained, target, stop = sample_steps(rank[s:s + batch], count[s:s + batch], rng)
        logits, stop_logit = model(torch.from_numpy(xyz[s:s + batch]).to(device),
                                   torch.from_numpy(explained).to(device))
        pred = (logits.sigmoid() > .5).cpu().numpy()
        for i in range(len(pred)):
            if stop[i] == 0:
                t = target[i] > 0
                ious.append((pred[i] & t).sum() / max((pred[i] | t).sum(), 1))
        stops.extend(((stop_logit.sigmoid().cpu().numpy() > .5) == (stop > .5)).tolist())
    return {"next_leaf_iou": float(np.mean(ious)), "stop_accuracy": float(np.mean(stops))}


@torch.no_grad()
def rollout(model, xyz: np.ndarray, device, max_leaves: int = 32, min_points: int = 12) -> list[np.ndarray]:
    """Run the proposer on one cloud: a list of per-leaf point masks, bottom to top."""
    model.eval()
    pts = torch.from_numpy(xyz[None].astype(np.float32)).to(device)
    explained = torch.zeros(1, len(xyz), device=device)
    leaves = []
    for _ in range(max_leaves):
        logits, stop_logit = model(pts, explained)
        mask = (logits.sigmoid() > .5) & (explained < .5)
        if stop_logit.sigmoid().item() > .5 or int(mask.sum()) < min_points:
            break
        leaves.append(mask[0].cpu().numpy())
        explained = torch.maximum(explained, mask.float())
    return leaves


@torch.no_grad()
def rollout_metrics(model, data, part, device, limit: int = 300) -> dict:
    """Full rollouts: count error and leaf detection (IoU >= 0.5, one to one) against truth."""
    from scipy.optimize import linear_sum_assignment
    xyz, rank, count = (data[f"{part}_{k}"][:limit] for k in ("xyz", "rank", "count"))
    errors, tp, n_pred, n_true = [], 0, 0, 0
    for i in range(len(xyz)):
        pred = rollout(model, xyz[i], device)
        truth = [rank[i] == r for r in range(count[i])]
        errors.append(len(pred) - count[i])
        n_pred += len(pred); n_true += len(truth)
        if pred and truth:
            iou = np.array([[(p & t).sum() / max((p | t).sum(), 1) for t in truth] for p in pred])
            r, c = linear_sum_assignment(-iou)
            tp += int((iou[r, c] >= .5).sum())
    e = np.asarray(errors)
    return {"plants": len(e), "count_mae": float(np.abs(e).mean()), "count_bias": float(e.mean()),
            "exact_count": float((e == 0).mean()), "precision": tp / max(n_pred, 1), "recall": tp / max(n_true, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--train-own", action="store_true",
                        help="fine-tune on the model's own histories with tolerant targets (v2)")
    parser.add_argument("--train-any", action="store_true",
                        help="v3: any remaining leaf, random-subset histories, real scans")
    parser.add_argument("--train-query", action="store_true",
                        help="v4: seed, then the leaf through the query point")
    parser.add_argument("--augment", action="store_true",
                        help="with --train-query: R362's scanner-style corruption of synthetic plants")
    parser.add_argument("--evaluate-real", action="store_true",
                        help="v4 against R344 on its selection scans and the reviewed scans")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.build:
        build()
    if args.train:
        train(args.epochs, limit=args.limit)
    if args.train_own:
        train_own(args.epochs)
    if args.train_any:
        train_any(args.epochs)
    if args.train_query:
        train_query(args.epochs, augment=args.augment)
    if args.evaluate_real:
        evaluate_real()



# ---------------------------------------------------------------------------
# Training on the model's own histories (DAgger-style), R358 v2.
#
# v1 rolled out poorly on held-out synthetic plants (count bias -1.75, leaf
# precision 0.70, recall 0.60) although single steps were good (IoU 0.90):
# rollouts end on the stop head with almost every leaf point explained, i.e.
# some steps mark two leaves at once. v1 only ever saw clean histories, and a
# lowest-leaf target is ambiguous when leaves attach at nearly the same height.

TIE_M = .03


def leaf_heights(xyz: np.ndarray, rank: np.ndarray, count: int) -> np.ndarray:
    """Attachment height of each ranked leaf: its lowest point near the stem axis."""
    r = np.hypot(xyz[:, 0], xyz[:, 2])
    out = np.zeros(count)
    for k in range(count):
        pts = xyz[rank == k]
        near = pts[np.hypot(pts[:, 0], pts[:, 2]) < .08]
        out[k] = (near if len(near) else pts)[:, 1].min()
    return out


def tolerant_targets(xyz, rank, count, explained) -> tuple[list[np.ndarray], float]:
    """Candidate next leaves given a (possibly imperfect) history, and the stop label.

    A leaf is remaining while less than half of its points are explained. The
    candidates are the remaining leaves attaching within ``TIE_M`` of the lowest
    remaining one; each candidate mask excludes already explained points.
    """
    remaining = [k for k in range(count) if explained[rank == k].mean() < .5]
    if not remaining:
        return [], 1.
    h = leaf_heights(xyz, rank, count)
    low = min(h[k] for k in remaining)
    return [(rank == k) & (explained < .5) for k in remaining if h[k] <= low + TIE_M], 0.


@torch.no_grad()
def own_histories(model, xyz: torch.Tensor, steps: np.ndarray) -> torch.Tensor:
    """Explained flags after each plant's own rollout of ``steps[i]`` steps (batched)."""
    model.eval()
    explained = torch.zeros(xyz.shape[:2], device=xyz.device)
    for s in range(int(steps.max())):
        active = torch.from_numpy(steps > s).to(xyz.device)
        if not bool(active.any()):
            break
        logits, stop_logit = model(xyz, explained)
        mask = ((logits.sigmoid() > .5) & (explained < .5) & (stop_logit.sigmoid() < .5)[:, None]).float()
        explained = torch.where(active[:, None], torch.maximum(explained, mask), explained)
    model.train()
    return explained


def train_own(epochs: int = 8, batch: int = 8, lr: float = 1e-4, seed: int = 359,
              own_share: float = .3) -> dict:
    """Fine-tune from v1 on a mix of noisy oracle and own histories.

    The stop head learns only from the oracle histories. A first try that also
    took stop labels from own histories (half own, lr 3e-4) collapsed into
    stopping early (validation count bias -1.34 -> -5.69 in two epochs): after a
    step that merged two leaves, both count as done, so "stop" became the label
    instead of "do not merge" (``reports/r358_train_own_v1_collapsed.log``).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    xyz, rank, count = data["train_xyz"], data["train_rank"], data["train_count"]
    model = ExplainAway().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device)["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best, best_state = None, None
    history = [{"epoch": -1, **rollout_metrics(model, data, "val", device, limit=150)}]
    print("before", history[0], flush=True)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(xyz))
        losses = []
        for s in range(0, len(order) - batch + 1, batch):
            idx = order[s:s + batch]
            pts = torch.from_numpy(xyz[idx]).to(device)
            turn = torch.rand(len(idx), device=device) * 2 * np.pi
            c, s_ = turn.cos()[:, None], turn.sin()[:, None]
            pts = torch.stack([pts[..., 0] * c - pts[..., 2] * s_, pts[..., 1],
                               pts[..., 0] * s_ + pts[..., 2] * c], -1)
            noisy, _, _ = sample_steps(rank[idx], count[idx], rng)
            own = rng.random(len(idx)) < own_share
            steps = np.array([rng.integers(0, count[i] + 1) for i in idx])
            explained = torch.from_numpy(noisy).to(device)
            if own.any():
                mine = own_histories(model, pts, np.where(own, steps, 0))
                explained = torch.where(torch.from_numpy(own).to(device)[:, None], mine, explained)
            logits, stop_logit = model(pts, explained)
            e_np = explained.cpu().numpy()
            point_losses, stops, stop_rows = [], [], []
            for b, i in enumerate(idx):
                cands, stop = tolerant_targets(xyz[i], rank[i], count[i], e_np[b])
                if not own[b]:
                    stops.append(stop); stop_rows.append(b)
                if not cands:
                    continue
                per = []
                for cand in cands:
                    # A fixed positive weight, a whole leaf's (about 300 of 4,096 points):
                    # a remnant's own ratio (capped at 50) made extra points nearly free,
                    # masks swelled over neighbours and rollouts collapsed
                    # (reports/r358_train_own_v2_collapsed.log).
                    tgt = torch.from_numpy(cand.astype(np.float32)).to(device)
                    per.append(F.binary_cross_entropy_with_logits(
                        logits[b], tgt, pos_weight=torch.tensor(13., device=device)))
                point_losses.append(torch.stack(per).min())
            stop_loss = (F.binary_cross_entropy_with_logits(stop_logit[stop_rows], torch.tensor(stops, device=device))
                         if stop_rows else stop_logit.sum() * 0.)
            loss = (torch.stack(point_losses).mean() if point_losses else 0.) + stop_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        metrics = rollout_metrics(model, data, "val", device, limit=150)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **metrics})
        print(f"epoch {epoch} loss {np.mean(losses):.4f} {metrics}", flush=True)
        score = metrics["precision"] + metrics["recall"] - .1 * metrics["count_mae"]
        if best is None or score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    out = CKPT.with_name("r358_explain_away_own.pt")
    torch.save({"state_dict": {k: v.cpu() for k, v in best_state.items()}}, out)
    model.load_state_dict(best_state)
    report = {"history": history, "test_rollout": rollout_metrics(model, data, "test", device)}
    Path("reports/r358_explain_away_own.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("test", report["test_rollout"], flush=True)
    return report


# ---------------------------------------------------------------------------
# R358 v3: any remaining leaf, in any order, with real scans.
#
# v1 and v2 asked for the lowest remaining leaf. When two leaves attach at
# nearly the same height the target flips between them, the network hedges
# and marks both, and the rollout loses a leaf (v1: 19% of steps merge two
# leaves). v3 asks for any one remaining leaf: the loss is the smallest of the
# per-leaf losses over every remaining leaf (as in recurrent instance
# segmentation), and histories are random subsets of leaves rather than
# bottom-up prefixes, so the rollout may explain leaves in any order. The
# per-point loss uses a fixed positive weight (v2's lesson) plus a soft Dice
# term. Batches mix the regenerated synthetic plants with R344's real
# training-genotype scans and their skeleton-derived labels (6 + 2 per batch);
# unlabelled real points carry no loss.

REAL_CACHE = Path("data/r151_curve_state_targets.npz")
REAL_LABELS = Path("data/r227_real_organ_labels.npz")
V3 = CKPT.with_name("r358_explain_away_v3.pt")
# 13 (v2's whole-leaf ratio) let the network hedge: marking every remaining leaf
# cost less than missing the one it should pick, so steps marked 3-8 leaves at once
# (reports/r358_train_v3a_hedged.log). With 1, Dice carries the class imbalance.
POS_WEIGHT = 1.
REAL_MIN_POINTS = 20


def real_sets(parts=("train", "val")) -> dict:
    """R344's real scans at 4,096 points: xyz, leaf id (-1 none), loss weight, count."""
    from .r344_learned_baseline import real_split
    cache, labels = np.load(REAL_CACHE), np.load(REAL_LABELS)
    if not np.array_equal(cache["path"], labels["path"]):
        raise ValueError("real cache and r227 labels are not aligned")
    split = real_split(cache["genotype"])
    all_xyz, all_label = cache["xyz"], labels["label"]
    rng = np.random.default_rng(3580)
    out = {}
    for part in parts:
        xyz_all, leaf_all, weight_all, count_all = [], [], [], []
        for row in np.flatnonzero(split == part):
            xyz, label = all_xyz[row], all_label[row].astype(np.int64)
            pick = rng.choice(len(xyz), POINTS, replace=len(xyz) < POINTS)
            xyz, label = xyz[pick].astype(np.float32), label[pick]
            ids, counts = np.unique(label[label >= 1], return_counts=True)
            keep = ids[counts >= REAL_MIN_POINTS]
            leaf = np.full(POINTS, -1, np.int8)
            for k, i in enumerate(keep):
                leaf[label == i] = k
            # unlabelled points and leaves too small to be targets carry no loss
            small = (label >= 1) & ~np.isin(label, keep)
            weight = ((label >= 0) & ~small).astype(np.float32)
            xyz_all.append(xyz); leaf_all.append(leaf); weight_all.append(weight)
            count_all.append(len(keep))
        out[part] = {"xyz": np.asarray(xyz_all), "rank": np.asarray(leaf_all),
                     "weight": np.asarray(weight_all), "count": np.asarray(count_all)}
    return out


def sample_any(leaf: np.ndarray, count: np.ndarray, rng):
    """Random-subset histories: explained flags, (B, L, N) remaining-leaf masks, stop labels."""
    b, n = leaf.shape
    width = max(int(count.max()), 1)
    explained = np.zeros((b, n), np.float32)
    cands = np.zeros((b, width, n), np.float32)
    stop = np.zeros(b, np.float32)
    for i in range(b):
        order = rng.permutation(count[i])
        done = order[:rng.integers(0, count[i] + 1)]
        flagged = np.isin(leaf[i], done) & (leaf[i] >= 0)
        explained[i] = flagged & ~(rng.random(n) < rng.uniform(0., .15))
        left = sorted(set(range(count[i])) - set(done.tolist()))
        if not left:
            stop[i] = 1.
            continue
        for j, k in enumerate(left):
            cands[i, j] = leaf[i] == k
        # part of one remaining leaf already flagged, as a sloppy earlier step leaves it
        partial = leaf[i] == rng.choice(left)
        explained[i] = np.maximum(explained[i], partial & (rng.random(n) < rng.uniform(0., .10)))
    return explained, cands, stop


def any_leaf_loss(logits, cands, weight, explained):
    """Per non-stop plant: the smallest weighted BCE + Dice over its remaining leaves."""
    target = cands * (1. - explained[:, None])                       # (B, L, N)
    valid = target.sum(-1) > 0                                         # (B, L)
    w = weight[:, None]
    z = logits[:, None].expand_as(target)
    bce = F.binary_cross_entropy_with_logits(
        z, target, pos_weight=torch.tensor(POS_WEIGHT, device=logits.device), reduction="none")
    bce = (bce * w).sum(-1) / w.sum(-1).clamp(min=1.)
    p = torch.sigmoid(z) * w * (1. - explained[:, None])
    dice = 1. - (2 * (p * target).sum(-1) + 1.) / (p.sum(-1) + target.sum(-1) + 1.)
    loss = torch.where(valid, bce + dice, torch.full_like(bce, float("inf")))
    return loss.min(1).values[valid.any(1)]


def _turn(pts: torch.Tensor) -> torch.Tensor:
    angle = torch.rand(len(pts), device=pts.device) * 2 * np.pi
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    return torch.stack([pts[..., 0] * c - pts[..., 2] * s, pts[..., 1],
                        pts[..., 0] * s + pts[..., 2] * c], -1)


def train_any(epochs: int = 12, synthetic_batch: int = 6, real_batch: int = 2, lr: float = 3e-4,
              seed: int = 3583, init: Path | None = CKPT) -> dict:
    """v3 training; the checkpoint with the best real-validation rollout F1 is kept."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA) as loaded:
        data = {k: loaded[k] for k in loaded.files if not k.startswith("test")}
    real = real_sets()
    data.update({f"real_{part}_{k}": v for part, d in real.items() for k, v in d.items()})
    syn = {k: data[f"train_{k}"] for k in ("xyz", "rank", "count")}
    syn["weight"] = np.ones(syn["rank"].shape, np.float32)
    rr = real["train"]
    print(f"synthetic {len(syn['xyz'])}, real {len(rr['xyz'])} training plants", flush=True)
    model = ExplainAway().to(device)
    if init is not None and init.exists():
        model.load_state_dict(torch.load(init, map_location=device)["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = len(syn["xyz"]) // synthetic_batch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * steps)
    best, history = None, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(syn["xyz"]))
        losses = []
        for s in range(steps):
            parts = [(syn, order[s * synthetic_batch:(s + 1) * synthetic_batch]),
                     (rr, rng.integers(len(rr["xyz"]), size=real_batch))]
            xyz = np.concatenate([d["xyz"][i] for d, i in parts])
            leaf = np.concatenate([d["rank"][i] for d, i in parts])
            weight = np.concatenate([d["weight"][i] for d, i in parts])
            count = np.concatenate([d["count"][i] for d, i in parts])
            explained, cands, stop = sample_any(leaf, count, rng)
            pts = _turn(torch.from_numpy(xyz).to(device))
            e = torch.from_numpy(explained).to(device)
            logits, stop_logit = model(pts, e)
            point = any_leaf_loss(logits, torch.from_numpy(cands).to(device),
                                  torch.from_numpy(weight).to(device), e)
            loss = (point.mean() if len(point) else 0.) + F.binary_cross_entropy_with_logits(
                stop_logit, torch.from_numpy(stop).to(device))
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); scheduler.step()
            losses.append(float(loss.detach()))
        syn_metrics = rollout_metrics(model, data, "val", device, limit=150)
        real_metrics = rollout_metrics(model, data, "real_val", device, limit=80)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "synthetic_val": syn_metrics, "real_val": real_metrics})
        print(f"epoch {epoch} loss {np.mean(losses):.4f} syn {syn_metrics} real {real_metrics}", flush=True)
        f1 = 2 * real_metrics["precision"] * real_metrics["recall"] / max(
            real_metrics["precision"] + real_metrics["recall"], 1e-9)
        if best is None or f1 > best:
            best = f1
            torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch}, V3)
    report = {"history": history, "best_real_val_f1": best}
    Path("reports/r358_explain_away_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# R358 v4: seed, then query (the leaf through one point).
#
# v3 let the network pick any remaining leaf. It never committed: with a
# positive weight of 13 every step marked 3-8 leaves at once
# (reports/r358_train_v3a_hedged.log); with 1, real-scan rollouts stayed at
# precision and recall 0.14-0.16 after two epochs (reports/r358_train_v3.log).
# A free choice among symmetric leaves gives no gradient towards any one.
#
# v4 removes the choice. One network, two read-outs:
#   * seed: from (xyz, explained) alone, per point, "on a leaf nothing has
#     explained yet" (stem, background and explained points are 0);
#   * mask: given also a query point (a one-hot flag and every point's
#     distance to it), the points of the leaf through the query.
# A rollout takes the most confident unexplained seed as the query, marks its
# leaf, and stops when no unexplained point is a seed. The mask target is
# unambiguous, as in interactive (click) segmentation; the seed carries the
# explaining away.

V4 = CKPT.with_name("r358_explain_away_v4.pt")
SEED_MIN_POINTS = 12


class SeedQuery(nn.Module):
    """Per-point seed logits (no query) or leaf-mask logits (with a query)."""

    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = EdgeConv(6, 64), EdgeConv(64, 64), EdgeConv(64, 128)
        self.lift = nn.Sequential(nn.Linear(256, 512), nn.GELU())
        self.seed = nn.Sequential(nn.Linear(256 + 512, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(),
                                  nn.Linear(64, 1))
        self.mask = nn.Sequential(nn.Linear(256 + 512, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(),
                                  nn.Linear(64, 1))

    def forward(self, xyz, explained, query=None):
        b, n, _ = xyz.shape
        if query is None:
            flag = torch.zeros(b, n, device=xyz.device)
            dist = torch.zeros(b, n, device=xyz.device)
        else:
            flag = F.one_hot(query, n).float()
            centre = xyz[torch.arange(b, device=xyz.device), query]
            dist = (xyz - centre[:, None]).norm(dim=-1)
        x = torch.cat([xyz, explained.unsqueeze(-1), flag.unsqueeze(-1), dist.unsqueeze(-1)], -1)
        idx = knn(xyz, K)
        f1 = self.e1(x, idx); f2 = self.e2(f1, idx); f3 = self.e3(f2, idx)
        local = torch.cat([f1, f2, f3], -1)
        glob = self.lift(local).amax(1)
        h = torch.cat([local, glob.unsqueeze(1).expand(-1, n, -1)], -1)
        return (self.seed if query is None else self.mask)(h).squeeze(-1)


def sample_query(leaf: np.ndarray, count: np.ndarray, rng):
    """Random-subset histories with seed targets, a query point and its leaf's mask.

    Rows with no remaining leaf get query -1 (no mask loss).
    """
    b, n = leaf.shape
    explained = np.zeros((b, n), np.float32)
    seed = np.zeros((b, n), np.float32)
    query = np.full(b, -1, np.int64)
    mask = np.zeros((b, n), np.float32)
    for i in range(b):
        order = rng.permutation(count[i])
        done = order[:rng.integers(0, count[i] + 1)]
        flagged = np.isin(leaf[i], done) & (leaf[i] >= 0)
        explained[i] = flagged & ~(rng.random(n) < rng.uniform(0., .15))
        left = sorted(set(range(count[i])) - set(done.tolist()))
        seed[i] = np.isin(leaf[i], left) & (leaf[i] >= 0) & (explained[i] < .5)
        if not left:
            continue
        k = rng.choice(left)
        members = np.flatnonzero((leaf[i] == k) & (explained[i] < .5))
        if not len(members):
            continue
        query[i] = rng.choice(members)
        mask[i] = (leaf[i] == k) & (explained[i] < .5)
    return explained, seed, query, mask


def _weighted_bce_dice(logits, target, weight):
    pos = (target * weight).sum(-1).clamp(min=1.)
    neg = ((1 - target) * weight).sum(-1)
    pw = (neg / pos).clamp(max=20.)[:, None]
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = bce * weight * (1 + (pw - 1) * target)
    bce = bce.sum(-1) / weight.sum(-1).clamp(min=1.)
    p = torch.sigmoid(logits) * weight
    dice = 1. - (2 * (p * target).sum(-1) + 1.) / (p.sum(-1) + (target * weight).sum(-1) + 1.)
    return bce + dice


@torch.no_grad()
def rollout_query(model, xyz: np.ndarray, device, max_leaves: int = 32,
                  min_points: int = SEED_MIN_POINTS) -> list[np.ndarray]:
    """Seed, query, mark; until no unexplained point is a seed."""
    model.eval()
    pts = torch.from_numpy(xyz[None].astype(np.float32)).to(device)
    explained = torch.zeros(1, len(xyz), device=device)
    leaves = []
    for _ in range(2 * max_leaves):
        seed = model(pts, explained).sigmoid()[0] * (explained[0] < .5)
        if int((seed > .5).sum()) < min_points or len(leaves) >= max_leaves:
            break
        q = int(seed.argmax())
        mask = (model(pts, explained, torch.tensor([q], device=device)).sigmoid()[0] > .5) & (explained[0] < .5)
        mask[q] = True
        if int(mask.sum()) >= min_points:
            leaves.append(mask.cpu().numpy())
        else:
            # a seed whose leaf is too small to keep: explain its neighbourhood and go on
            mask[knn(pts, K)[0, q]] = True
        explained = torch.maximum(explained, mask.float()[None])
    return leaves


@torch.no_grad()
def rollout_query_metrics(model, data, part, device, limit: int = 300) -> dict:
    from scipy.optimize import linear_sum_assignment
    xyz, rank, count = (data[f"{part}_{k}"][:limit] for k in ("xyz", "rank", "count"))
    errors, tp, n_pred, n_true = [], 0, 0, 0
    for i in range(len(xyz)):
        pred = rollout_query(model, xyz[i], device)
        truth = [rank[i] == r for r in range(count[i])]
        errors.append(len(pred) - count[i])
        n_pred += len(pred); n_true += len(truth)
        if pred and truth:
            iou = np.array([[(p & t).sum() / max((p | t).sum(), 1) for t in truth] for p in pred])
            r, c = linear_sum_assignment(-iou)
            tp += int((iou[r, c] >= .5).sum())
    e = np.asarray(errors)
    return {"plants": len(e), "count_mae": float(np.abs(e).mean()), "count_bias": float(e.mean()),
            "exact_count": float((e == 0).mean()), "precision": tp / max(n_pred, 1), "recall": tp / max(n_true, 1)}


def train_query(epochs: int = 10, synthetic_batch: int = 6, real_batch: int = 2, lr: float = 1e-3,
                seed: int = 3584, augment: bool = False, make_model=None,
                out_ckpt: Path | None = None, report: Path | None = None) -> dict:
    """v4 training; the checkpoint with the best real-validation rollout F1 is kept.

    ``augment`` (R362) corrupts every synthetic training plant (``corrupt``)
    and saves to ``V4A`` instead of ``V4``. ``make_model``, ``out_ckpt`` and
    ``report`` train another network the same way (R367's sparse voxel encoder).
    """
    out_ckpt = out_ckpt or (V4A if augment else V4)
    report = report or Path(f"reports/r358_explain_away_v4{'_aug' if augment else ''}.json")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA) as loaded:
        data = {k: loaded[k] for k in loaded.files if not k.startswith("test")}
    real = real_sets()
    data.update({f"real_{part}_{k}": v for part, d in real.items() for k, v in d.items()})
    syn = {k: data[f"train_{k}"] for k in ("xyz", "rank", "count")}
    syn["weight"] = np.ones(syn["rank"].shape, np.float32)
    rr = real["train"]
    print(f"synthetic {len(syn['xyz'])}, real {len(rr['xyz'])} training plants", flush=True)
    model = (make_model or SeedQuery)().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = len(syn["xyz"]) // synthetic_batch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * steps)
    best, history = None, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(syn["xyz"]))
        losses = []
        for s in range(steps):
            parts = [(syn, order[s * synthetic_batch:(s + 1) * synthetic_batch]),
                     (rr, rng.integers(len(rr["xyz"]), size=real_batch))]
            xyz = np.concatenate([d["xyz"][i] for d, i in parts])
            leaf = np.concatenate([d["rank"][i] for d, i in parts])
            if augment:
                for b in range(synthetic_batch):
                    xyz[b], leaf[b] = corrupt(xyz[b], leaf[b], rng)
            weight = torch.from_numpy(np.concatenate([d["weight"][i] for d, i in parts])).to(device)
            count = np.concatenate([d["count"][i] for d, i in parts])
            explained, seed_t, query, mask = sample_query(leaf, count, rng)
            pts = _turn(torch.from_numpy(xyz).to(device))
            e = torch.from_numpy(explained).to(device)
            seed_loss = _weighted_bce_dice(model(pts, e), torch.from_numpy(seed_t).to(device), weight).mean()
            has = query >= 0
            loss = seed_loss
            if has.any():
                rows = torch.from_numpy(np.flatnonzero(has)).to(device)
                logits = model(pts[rows], e[rows], torch.from_numpy(query[has]).to(device))
                loss = loss + _weighted_bce_dice(logits, torch.from_numpy(mask[has]).to(device),
                                                 weight[rows]).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); scheduler.step()
            losses.append(float(loss.detach()))
        syn_metrics = rollout_query_metrics(model, data, "val", device, limit=150)
        real_metrics = rollout_query_metrics(model, data, "real_val", device, limit=80)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "synthetic_val": syn_metrics, "real_val": real_metrics})
        print(f"epoch {epoch} loss {np.mean(losses):.4f} syn {syn_metrics} real {real_metrics}", flush=True)
        f1 = 2 * real_metrics["precision"] * real_metrics["recall"] / max(
            real_metrics["precision"] + real_metrics["recall"], 1e-9)
        if best is None or f1 > best:
            best = f1
            torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch}, out_ckpt)
        report.write_text(json.dumps({"history": history, "best_real_val_f1": best}, indent=2),
                          encoding="utf-8")
    return {"history": history, "best_real_val_f1": best}


def predict_leaves(model, points: np.ndarray, seed: int, device) -> list[np.ndarray]:
    """v4 on one scan, R344's way: 4,096 sampled points, then every point takes its
    nearest sample's leaf."""
    from .r344_learned_baseline import propagate, sample_input
    sample = sample_input(np.asarray(points, float), seed)
    masks = rollout_query(model, sample.astype(np.float32), device)
    return propagate(sample, [np.flatnonzero(m) for m in masks], np.asarray(points, float))


def evaluate_real() -> dict:
    """v4 against R344 with R344's own matching: its 80 selection scans and the
    36 reviewed scans (R330 correspondence at 75 mm)."""
    from .r330_reviewed_correspondence import model_artifacts
    from .r331_placement_oracle import source_groups
    from .r336_component_trajectory import selection_points
    from .r342_track_baseline import score_lines
    from .r344_learned_baseline import MIN_TARGET_POINTS, match_counts, real_split
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeedQuery().to(device)
    model.load_state_dict(torch.load(V4, map_location=device)["state_dict"])
    cache, labels = np.load(REAL_CACHE), np.load(REAL_LABELS)
    out = {}
    matched = labelled = predicted = 0
    for row in np.flatnonzero(real_split(cache["genotype"]) == "val"):
        xyz, label = cache["xyz"][row].astype(np.float64), labels["label"][row]
        ids, counts = np.unique(label[label >= 1], return_counts=True)
        targets = [xyz[label == leaf] for leaf in ids[counts >= MIN_TARGET_POINTS]]
        found = predict_leaves(model, xyz, int(row), device)
        matched += match_counts(found, targets); labelled += len(targets); predicted += len(found)
    out["selection_scans"] = {"scans": 80, "matched": matched, "labelled": labelled,
                              "predicted": predicted, "f1": 2 * matched / (labelled + predicted)}
    print(out["selection_scans"], flush=True)
    manifest = json.loads(Path("splits/r330_reviewed_all_stages.json").read_text())
    reviewed = {c: np.load(f"annotations/{c}/manual_labels.npz") for c in ("r241", "r273")}
    rows = []
    for item in manifest["rows"]:
        source = int(item["source_index"])
        eval_row, _ = model_artifacts("r315", source)
        leaves = predict_leaves(model, selection_points(eval_row), source, device)
        groups = source_groups(source, item, cache, reviewed[item["annotation_cohort"]])
        rows.append({"source_index": source, "stage": int(item["stage"]), **score_lines(leaves, groups)})
    summary = {}
    for cohort, subset in (("mature", [r for r in rows if r["stage"] == 2]), ("all", rows)):
        m = sum(r["matched"] for r in subset); v = sum(r["manual_leaves"] for r in subset)
        f = sum(r["fitted_leaves"] for r in subset)
        summary[cohort] = {"matched": m, "visible": v, "leaves": f, "recall": m / v,
                           "precision": m / f if f else 0., "f1": 2 * m / (v + f)}
    out["reviewed"] = {"summary": summary, "rows": rows}
    print(json.dumps(summary, indent=2), flush=True)
    Path("reports/r358_v4_real.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# R362: scanner-style corruption of the synthetic plants (v4 with --augment).
#
# v4 reaches F1 0.901 on R344's selection scans but 0.864 on the held-out
# test genotypes, where it predicts 22% more leaves than are labelled. Real
# scans have holes, uneven density, stray points and missing tips that the
# carved synthetic hulls do not. Each synthetic training plant is corrupted
# and resampled back to 4,096 points; real training scans are unchanged.

V4A = CKPT.with_name("r358_explain_away_v4_aug.pt")


def corrupt(xyz: np.ndarray, leaf: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """One synthetic plant with holes, uneven density, clipped tips, jitter and
    stray points, resampled to its original size. Stray points get leaf -1."""
    n = len(xyz)
    keep = np.ones(n, bool)
    span = np.ptp(xyz, 0).max()
    for _ in range(rng.integers(0, 5)):                       # holes: 2-6 cm spheres
        centre = xyz[rng.integers(n)]
        keep &= np.linalg.norm(xyz - centre, axis=1) > rng.uniform(.01, .03)
    # uneven density: keep probability varying smoothly with height and azimuth
    phase = rng.uniform(0, 2 * np.pi, 2)
    theta = np.arctan2(xyz[:, 2], xyz[:, 0])
    p = .55 + .45 * (.5 + .25 * np.sin(phase[0] + 6 * xyz[:, 1] / max(span, 1e-6))
                     + .25 * np.sin(phase[1] + theta))
    keep &= rng.random(n) < p
    for k in np.unique(leaf[leaf >= 0]):                       # clipped tips
        if rng.random() < .3:
            member = leaf == k
            radius = np.hypot(xyz[member, 0], xyz[member, 2])
            cut = np.quantile(radius, 1 - rng.uniform(.1, .3))
            idx = np.flatnonzero(member)
            keep[idx[radius > cut]] = False
    kept = np.flatnonzero(keep)
    if len(kept) < n // 4:
        kept = np.arange(n)
    pick = kept[rng.integers(len(kept), size=n)]
    out_xyz, out_leaf = xyz[pick].copy(), leaf[pick].copy()
    out_xyz += rng.normal(0, rng.uniform(0, .004), out_xyz.shape)  # jitter
    stray = rng.random(n) < rng.uniform(0, .02)                    # stray points
    lo, hi = xyz.min(0), xyz.max(0)
    out_xyz[stray] = rng.uniform(lo, hi, (int(stray.sum()), 3))
    out_leaf[stray] = -1
    return out_xyz.astype(np.float32), out_leaf


if __name__ == "__main__":
    main()
