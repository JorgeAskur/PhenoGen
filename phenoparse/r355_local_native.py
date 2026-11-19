"""R355: per-leaf local queries for native leaf shape (the user's option A).

R354 showed the proposal network's leaf slots cannot read leaf bending from
its 256 whole-plant point tokens, even with a trainable decoder copy (sideways
bend 20.4 deg against 20.4 for the prior), while a small PointNet on one
leaf's own points learns it (3.2 deg). Here every leaf slot gathers its own
points and reads its native shape from them:

- **gather**: the points in a sector around the slot's leaf (its stem height,
  azimuth and length), in the slot's frame (lateral, radial, up about the
  attachment on the stem axis);
- **read**: a PointNet maps them to leafAngle, droopiness, droopExponent and
  sideBend (normalised by the traced-leaf prior).

Counts, states, lengths, azimuths and attachments keep coming from R151 and the
fit; this branch only replaces the start of each leaf's native shape.

Training gathers exactly as inference does, from slot placements jittered like
prediction errors (height +-3 cm, azimuth +-12 deg, length +-15%), so the
reader sees contamination from neighbouring leaves and missing parts. Stage 1
uses the regenerated corpus (R354, exact targets; R347's and R349's synthetic
evaluation plants excluded); stage 2 fine-tunes on R151's real scans against
native fits of their traced leaves (R146's genotype splits).

usage:
    python -m phenoparse.r355_local_native --build
    python -m phenoparse.r355_local_native --train synthetic
    python -m phenoparse.r355_local_native --train real
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .r354_native_head import NAMES, REAL_CACHE, REAL_NATIVE, SYN_CACHE, from_unit, normaliser, to_unit

POINTS, MIN_POINTS = 256, 24
JITTER = {"height": .03, "azimuth": 12., "length": .15}
DATA = Path("data/r355_local_sets.npz")
SYNTHETIC_CKPT = Path("checkpoints/r355_local_synthetic.pt")
REAL_CKPT = Path("checkpoints/r355_local_native.pt")
EXCLUDE = (Path("splits/r347_synthetic.json"), Path("splits/r349_synthetic.json"))


def gather(cloud: np.ndarray, height: float, azimuth_deg: float, length: float,
           rng: np.random.Generator | None = None, points: int = POINTS) -> np.ndarray | None:
    """A leaf slot's points, (points, 3) as (lateral, radial, up) about its attachment.

    ``cloud`` is in the plant frame (stem axis at x = z = 0, y up), azimuth in
    the generator's convention (radial = (cos, 0, sin)). Keeps points 3.5 cm
    or more from the axis, within 35 deg of the slot's azimuth, from 0.5
    lengths below the attachment to 0.7 above it and up to 1.2 lengths out.
    None when fewer than ``MIN_POINTS`` remain. On 150 regenerated plants,
    with exact placements, a median 78% of the kept points are the slot's
    leaf and 86% of the leaf is kept (50 deg, 0.7/0.9 and 2 cm: 50% and 91%).
    """
    phi = math.radians(azimuth_deg)
    x, y, z = cloud[:, 0], cloud[:, 1] - height, cloud[:, 2]
    radial = x * math.cos(phi) + z * math.sin(phi)
    lateral = x * math.sin(phi) - z * math.cos(phi)
    r = np.hypot(x, z)
    length = max(float(length), .05)
    keep = ((r > .035) & (radial > 0) & (np.abs(np.arctan2(lateral, radial)) < math.radians(35.))
            & (y > -.5 * length) & (y < .7 * length) & (r < 1.2 * length))
    if keep.sum() < MIN_POINTS:
        return None
    local = np.column_stack([lateral[keep], radial[keep], y[keep]]).astype(np.float32)
    rng = rng or np.random.default_rng(0)
    return local[rng.choice(len(local), points, replace=len(local) < points)] / length


class LocalReader(nn.Module):
    """PointNet over a slot's local points (in leaf lengths) plus its log length."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(3, 64, 1), nn.GELU(), nn.Conv1d(64, 128, 1), nn.GELU(),
                                   nn.Conv1d(128, 256, 1))
        self.head = nn.Sequential(nn.Linear(257, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, points: torch.Tensor, log_length: torch.Tensor) -> torch.Tensor:
        feature = self.local(points.transpose(1, 2)).amax(-1)
        return self.head(torch.cat([feature, log_length[:, None]], -1))


def _excluded() -> set[int]:
    return {r["pid"] for path in EXCLUDE for r in json.loads(path.read_text())["rows"]}


def _jittered(rng, height, azimuth, length):
    return (height + rng.uniform(-1, 1) * JITTER["height"],
            azimuth + rng.uniform(-1, 1) * JITTER["azimuth"],
            length * math.exp(rng.uniform(-1, 1) * JITTER["length"]))


def build() -> dict:
    """Gather every usable slot of the synthetic and real training scans once."""
    from .precompute import MEAN, SIGMA
    from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
    mean, sd = normaliser()
    rng = np.random.default_rng(355)
    out = {}

    def add(part, pts, length, native):
        d = out.setdefault(part, {"points": [], "log_length": [], "native": []})
        d["points"].append(pts); d["log_length"].append(math.log(length)); d["native"].append(native)

    native = np.load(SYN_CACHE / "native.npz")
    by_pid = dict(zip(native["pid"].tolist(), native["native"]))
    excluded = _excluded()
    split = {part: {int(x.split("_")[1]) for x in Path(f"splits/cluster_{part}.txt").read_text().split()}
             for part in ("train", "val", "test")}
    for shard in sorted(SYN_CACHE.glob("shard_*.npz")):
        with np.load(shard) as loaded:
            d = {k: loaded[k] for k in ("xyz", "target", "valid", "pid")}
        for j, pid in enumerate(d["pid"].tolist()):
            part = next((p for p, ids in split.items() if pid in ids), None)
            if part is None or pid in excluded or pid not in by_pid:
                continue
            target = d["target"][j]
            for k in np.flatnonzero(d["valid"][j]):
                if not np.isfinite(by_pid[pid][k, 0]):
                    continue
                length = float(target[k, 0] * SIGMA["leafLength"] + MEAN["leafLength"])
                height = float(target[k, 8] * SIGMA["insertionHeight"] + MEAN["insertionHeight"])
                azimuth = math.degrees(math.atan2(target[k, 4], target[k, 5]))
                h, a, l = _jittered(rng, height, azimuth, length)
                pts = gather(d["xyz"][j], h, a, l, rng)
                if pts is not None:
                    add(f"syn_{part}", pts, l, to_unit(by_pid[pid][k], mean, sd))
    from .r140_skeleton_targets import parse_procedural_skeleton
    cache = np.load(REAL_CACHE, allow_pickle=True)
    real_native = np.load(REAL_NATIVE)["native"]
    for row, path in enumerate(cache["path"]):
        genotype = str(cache["genotype"][row])
        part = "test" if genotype in TEST_GENOTYPES else "val" if genotype in VAL_GENOTYPES else "train"
        skeleton = parse_procedural_skeleton(Path(str(path)) / "skeleton_procedural.txt")
        for k, leaf in enumerate(skeleton.leaves[:32]):
            if not np.isfinite(real_native[row, k, 0]):
                continue
            h, a, l = _jittered(rng, leaf.attachment_height, leaf.azimuth_deg, leaf.length)
            pts = gather(cache["xyz"][row], h, a, l, rng)
            if pts is not None:
                add(f"real_{part}", pts, l, to_unit(real_native[row, k], mean, sd))
    arrays = {f"{part}_{key}": np.asarray(values, np.float32)
              for part, d in out.items() for key, values in d.items()}
    np.savez_compressed(DATA, **arrays)
    counts = {part: len(d["points"]) for part, d in out.items()}
    print(counts, flush=True)
    return counts


def _errors(model, data, prefix, mean, sd, device) -> dict:
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(torch.from_numpy(data[f"{prefix}_points"][s:s + 2048]).to(device),
                                torch.from_numpy(data[f"{prefix}_log_length"][s:s + 2048]).to(device)).cpu()
                          for s in range(0, len(data[f"{prefix}_points"]), 2048)]).numpy()
    error = np.abs(from_unit(pred, mean, sd) - from_unit(data[f"{prefix}_native"], mean, sd))
    return {f"{name}_median_abs": float(np.median(error[:, k])) for k, name in enumerate(NAMES)}


def train(stage: str, epochs: int, lr: float, fraction: float = 1., save: bool = True,
          seed: int = 355) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, sd = normaliser()
    with np.load(DATA) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    prefix = "syn" if stage == "synthetic" else "real"
    model = LocalReader().to(device)
    if stage == "real":
        model.load_state_dict(torch.load(SYNTHETIC_CKPT, map_location=device)["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    points, log_length, native = (data[f"{prefix}_train_{k}"] for k in ("points", "log_length", "native"))
    if fraction < 1.:
        keep = np.random.default_rng(seed).permutation(len(points))[:int(round(fraction * len(points)))]
        points, log_length, native = points[keep], log_length[keep], native[keep]
    history = [{"epoch": -1, **_errors(model, data, f"{prefix}_val", mean, sd, device)}]
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(len(points))
        for s in range(0, len(order) - 127, 128 if stage == "real" else 256):
            idx = order[s:s + (128 if stage == "real" else 256)]
            pts = torch.from_numpy(points[idx]).to(device)
            # random rotation about the up axis would change the slot frame; only
            # mirror the lateral axis, which flips the sign of the sideways bend
            flip = torch.rand(len(idx), device=device) < .5
            pts = torch.where(flip[:, None, None], pts * pts.new_tensor([-1., 1., 1.]), pts)
            target = torch.from_numpy(native[idx]).to(device)
            side_mean = (0. - mean[3]) / sd[3]                  # unit value of a zero bend
            target = torch.where(flip[:, None], target * target.new_tensor([1., 1., 1., -1.])
                                 + target.new_tensor([0., 0., 0., 2 * side_mean]), target)
            pred = model(pts, torch.from_numpy(log_length[idx]).to(device))
            loss = F.smooth_l1_loss(pred, target, beta=.5)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        metrics = _errors(model, data, f"{prefix}_val", mean, sd, device)
        score = (metrics["leafAngle_median_abs"] / sd[0] + metrics["droopiness_median_abs"] / sd[1]
                 + metrics["droopExponent_median_abs"] + metrics["sideBend_median_abs"] / sd[3])
        history.append({"epoch": epoch, "score": float(score), **metrics})
        print(f"{stage} f{fraction:g} epoch {epoch} {metrics}", flush=True)
        if score < best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    report = {"stage": stage, "fraction": fraction, "train_leaves": len(points), "history": history,
              "test": _errors(model, data, f"{prefix}_test", mean, sd, device)}
    if stage == "real":
        report["synthetic_test_after_real"] = _errors(model, data, "syn_test", mean, sd, device)
    if save:
        torch.save({"state_dict": {k: v.cpu() for k, v in best_state.items()}, "stage": stage},
                   SYNTHETIC_CKPT if stage == "synthetic" else REAL_CKPT)
    name = f"reports/r355_local_{stage}" + ("" if fraction == 1. else f"_f{fraction:g}") + ".json"
    Path(name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{stage} f{fraction:g} test {report['test']}", flush=True)
    return report


def load_reader(path: Path = REAL_CKPT, device=None) -> LocalReader:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LocalReader().to(device)
    model.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    return model.eval()


@torch.no_grad()
def local_native(reader: LocalReader, cloud: np.ndarray, leaves: list[dict], spacing: np.ndarray,
                 seed: int = 0) -> list[dict]:
    """A program's leaves with the native shape each one's own points show.

    ``cloud`` and the program share the fit frame (stem axis at x = z = 0, y
    up from the stem base). Leaves with too few points keep their shape.
    """
    from .r353_native_leaf import (ANGLE_RANGE, DROOP_RANGE, EXPONENT_RANGE, NATIVE,
                                   SIDE_RANGE, SPLINE_POINTS)
    mean, sd = normaliser()
    heights = np.cumsum(np.asarray(spacing, float))
    rng = np.random.default_rng(seed)
    device = next(reader.parameters()).device
    out = []
    for leaf, height in zip(leaves, heights):
        pts = gather(np.asarray(cloud, np.float32), float(height), float(leaf["leafAzimuthDeg"]),
                     float(leaf["leafLength"]), rng)
        if pts is None:
            out.append(dict(leaf)); continue
        unit = reader(torch.from_numpy(pts[None]).to(device),
                      torch.tensor([math.log(max(float(leaf["leafLength"]), .05))], device=device))
        angle, droop, exponent, side = from_unit(unit.cpu().numpy(), mean, sd)[0]
        out.append({**leaf, "leafAngle": float(np.clip(angle, *ANGLE_RANGE)),
                    "droopiness": float(np.clip(droop, *DROOP_RANGE)),
                    "droopExponent": float(np.clip(exponent, *EXPONENT_RANGE)),
                    "sideBend": float(np.clip(side, *SIDE_RANGE)),
                    "splinePoints": SPLINE_POINTS, "leafModel": NATIVE})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--train", choices=("synthetic", "real"))
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if args.build:
        build()
    if args.learning_curve:
        for fraction in (.25, .5):
            train("synthetic", args.epochs, args.lr, fraction, save=False)
    if args.train:
        train(args.train, args.epochs, args.lr if args.train == "synthetic" else args.lr / 3)


if __name__ == "__main__":
    main()
