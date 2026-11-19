"""R354: a native-parameter head on the R151 proposal, trained on regenerated plants.

The R151 state-aware decoder gives every leaf slot a feature vector; its
curve head reads the nine spline-point residuals from it linearly. A native
head reads ProcMaize's own leaf shape from the same features: leafAngle,
droopiness, droopExponent and sideBend (PhenoParse's ProcMaize build). The
rest of the network is frozen, so counts, states, lengths, azimuths and
attachments are unchanged.

Two training modes (``--tune``):
- ``head``: only the native head learns, on R151's frozen slot features. On
  the regenerated corpus this learned leafAngle (30 -> 14 deg) but nothing of
  droopiness, droop exponent or sideways bend in three epochs: the frozen
  features do not carry them.
- ``decoder``: the head plus its own copy of R151's decoder (the point
  backbone stays frozen). The copy is used only for native shapes: it is run
  teacher-forced on the slot parameters the frozen R151 decoder generates, so
  its slots are the program's slots, and counts, states, lengths, azimuths and
  attachments still come from R151 unchanged.

Two stages:
1. ``--stage synthetic``: the regenerated v5 corpus (``r354_native_corpus``),
   whose native parameters are exact. Leaf slots weigh 1 when the leaf has at
   least 50 points in the cloud, 0.45 when it has some, 0 when it is hidden.
2. ``--stage real``: fine-tuning on the R151 real scans, whose targets are the
   native fits to their traced leaves (``r353_native_leaf.fit_native``).
   R146's genotype splits apply. Occluded leaves weigh 0.45, as in R146.

Targets are normalised by the traced-leaf prior; the exponent is learned in
log units.

usage:
    python -m phenoparse.r354_native_head --real-targets
    python -m phenoparse.r354_native_head --stage synthetic
    python -m phenoparse.r354_native_head --stage real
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

from .r145_state_aware import ABSENT, OCCLUDED, StateAwareLeafDecoder

BASE = Path("checkpoints/r151_curve_state.pt")
SYNTHETIC_CKPT = Path("checkpoints/r354_native_synthetic.pt")
REAL_CKPT = Path("checkpoints/r354_native_head.pt")
REAL_CACHE = Path("data/r151_curve_state_targets.npz")
REAL_NATIVE = Path("data/r354_real_native_targets.npz")
SYN_CACHE = Path("data/cache_v6n_c32")
NAMES = ("leafAngle", "droopiness", "droopExponent", "sideBend")


def normaliser(prior_path: Path = Path("data/r353_native_prior.json")) -> tuple[np.ndarray, np.ndarray]:
    p = json.loads(prior_path.read_text())
    mean = np.array([p["angle_mean"], p["droop_mean"], p["log_exponent_mean"], p["side_mean"]], np.float32)
    sd = np.array([p["angle_sd"], p["droop_sd"], p["log_exponent_sd"], p["side_sd"]], np.float32)
    return mean, sd


def to_unit(native: np.ndarray, mean, sd) -> np.ndarray:
    """(…, 4) leafAngle, droopiness, droopExponent, sideBend -> normalised, exponent in logs."""
    out = np.array(native, np.float32, copy=True)
    out[..., 2] = np.log(np.clip(out[..., 2], 1e-3, None))
    return (out - mean) / sd


def from_unit(unit: np.ndarray, mean, sd) -> np.ndarray:
    out = np.asarray(unit, np.float32) * sd + mean
    out[..., 2] = np.exp(out[..., 2])
    return out


class NativeStateDecoder(StateAwareLeafDecoder):
    """R151's decoder plus a native leaf-shape head (R354)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        width = self.param_head.in_features
        self.native_head = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 4))
        nn.init.zeros_(self.native_head[-1].weight)
        nn.init.zeros_(self.native_head[-1].bias)

    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        output["native"] = self.native_head(output["hidden"])
        return output

    @torch.no_grad()
    def greedy_from_context(self, *args, **kwargs):
        output = super().greedy_from_context(*args, **kwargs)
        output["native"] = self.native_head(output["hidden"])
        return output


def load_native_model(path: Path, device) -> NativeStateDecoder:
    """R151's state model with a native head; ``path`` is R151 or an R354 checkpoint.

    A ``decoder``-tuned R354 checkpoint also restores its decoder copy.
    """
    from .model import blind_model_from_config
    saved = torch.load(path, map_location=device, weights_only=False)
    head, tuned = None, None
    if "native_head" in saved:                       # an R354 checkpoint
        head, tuned = saved["native_head"], saved.get("decoder")
        saved = torch.load(saved["base"], map_location=device, weights_only=False)
    base_saved = torch.load(saved["base_checkpoint"], map_location=device, weights_only=False)
    base = blind_model_from_config(base_saved.get("config", {})).to(device)
    base.load_state_dict(base_saved["state_dict"]); base.eval()
    cfg = saved["config"]
    model = NativeStateDecoder(base, dim=cfg["dim"], layers=cfg["layers"], heads=4,
                               point_tokens=cfg.get("point_tokens", 256)).to(device)
    missing, unexpected = model.load_state_dict(saved["decoder_state_dict"], strict=False)
    allowed = ("context_model.", "state_head.", "curve_head.", "native_head.")
    assert not unexpected and all(k.startswith(allowed) for k in missing), (missing, unexpected)
    if tuned is not None:
        model.load_state_dict(tuned, strict=False)
    if head is not None:
        model.native_head.load_state_dict(head)
    return model.eval()


@torch.no_grad()
def native_for_slots(native_model: NativeStateDecoder, xyz: torch.Tensor, generated: dict) -> torch.Tensor:
    """Native shapes for the slots a frozen R151 decoder generated (normalised units).

    The native model reads its slot features teacher-forced on those slots'
    parameters, as in training, so slot k describes the program's leaf k.
    """
    native_model.eval()
    valid = generated["state"] != ABSENT
    output = native_model(xyz, generated["param"].to(xyz.dtype), token_noise=0.,
                          self_condition=0., valid=valid)
    return output["native"]


def predicted_native(leaves: list[dict], output: dict) -> list[dict]:
    """Leaves of a count program with the head's native shape per slot.

    ``leaves`` are the program's first slots in order, as ``joint_program``
    decodes them; ``output`` is the head's greedy output for the scan.
    """
    from .r353_native_leaf import (ANGLE_RANGE, DROOP_RANGE, EXPONENT_RANGE, NATIVE,
                                   SIDE_RANGE, SPLINE_POINTS)
    mean, sd = normaliser()
    values = from_unit(output["native"][0, :len(leaves)].float().cpu().numpy(), mean, sd)
    out = []
    for leaf, (angle, droop, exponent, side) in zip(leaves, values):
        out.append({**leaf, "leafAngle": float(np.clip(angle, *ANGLE_RANGE)),
                    "droopiness": float(np.clip(droop, *DROOP_RANGE)),
                    "droopExponent": float(np.clip(exponent, *EXPONENT_RANGE)),
                    "sideBend": float(np.clip(side, *SIDE_RANGE)),
                    "splinePoints": SPLINE_POINTS, "leafModel": NATIVE})
    return out


def real_targets() -> dict:
    """Native fits to every traced leaf of R151's real cache, by slot."""
    from .r140_skeleton_targets import parse_procedural_skeleton
    from .r353_native_leaf import fit_native
    cache = np.load(REAL_CACHE, allow_pickle=True)
    native = np.full((len(cache["path"]), 32, 4), np.nan, np.float32)
    for row, path in enumerate(cache["path"]):
        skeleton = parse_procedural_skeleton(Path(str(path)) / "skeleton_procedural.txt")
        for slot, leaf in enumerate(skeleton.leaves[:32]):
            if leaf.length < .05:
                continue
            phi = math.radians(leaf.azimuth_deg)
            p = leaf.points - leaf.points[0]
            radial = np.array([math.cos(phi), 0., math.sin(phi)])
            lateral = np.array([math.sin(phi), 0., -math.cos(phi)])
            fit = fit_native(np.column_stack([p @ lateral, p @ radial, p[:, 1]]),
                             float(leaf.length), 0., leaf.elevation_deg)
            native[row, slot] = [fit[name] for name in NAMES]
        if (row + 1) % 100 == 0:
            print(f"real targets {row + 1}/{len(native)}", flush=True)
    np.savez_compressed(REAL_NATIVE, native=native)
    return {"rows": len(native), "leaves": int(np.isfinite(native[..., 0]).sum())}


def synthetic_data(mean, sd) -> dict:
    """Train/val tensors from the regenerated cache, by R94's cluster splits."""
    native = np.load(SYN_CACHE / "native.npz")
    by_pid = dict(zip(native["pid"].tolist(), native["native"]))
    split = {part: {int(x.split("_")[1]) for x in Path(f"splits/cluster_{part}.txt").read_text().split()}
             for part in ("train", "val", "test")}
    out = {part: {"xyz": [], "target": [], "native": [], "weight": []} for part in split}
    for shard in sorted(SYN_CACHE.glob("shard_*.npz")):
        # Read each array once: an npz decompresses a key on every access, and a
        # slice of it is a view that keeps the whole shard array alive.
        with np.load(shard) as loaded:
            d = {key: loaded[key] for key in ("xyz", "label", "target", "valid", "pid")}
        for j, pid in enumerate(d["pid"].tolist()):
            part = next((p for p, ids in split.items() if pid in ids), None)
            if part is None or pid not in by_pid:
                continue
            counts = np.bincount(np.clip(d["label"][j][d["label"][j] >= 0], 0, 31), minlength=32)
            weight = np.where(counts >= 50, 1., np.where(counts > 0, .45, 0.)) * d["valid"][j]
            target_native = by_pid[pid]
            weight = weight * np.isfinite(target_native[:, 0])
            out[part]["xyz"].append(d["xyz"][j].copy()); out[part]["target"].append(d["target"][j].copy())
            out[part]["native"].append(np.nan_to_num(to_unit(target_native, mean, sd)))
            out[part]["weight"].append(weight.astype(np.float32))
    return {part: {k: np.stack(v) for k, v in items.items()} for part, items in out.items() if items["xyz"]}


def real_data(mean, sd) -> dict:
    from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
    cache = np.load(REAL_CACHE, allow_pickle=True)
    native = np.load(REAL_NATIVE)["native"]
    state = cache["state"]
    weight = np.where(state == ABSENT, 0., np.where(state == OCCLUDED, .45, 1.)) * np.isfinite(native[..., 0])
    genotype = cache["genotype"].astype(str)
    parts = {"train": ~np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES),
             "val": np.isin(genotype, VAL_GENOTYPES), "test": np.isin(genotype, TEST_GENOTYPES)}
    return {part: {"xyz": cache["xyz"][m], "target": cache["target"][m],
                   "native": np.nan_to_num(to_unit(native[m], mean, sd)),
                   "weight": weight[m].astype(np.float32), "state": state[m]}
            for part, m in parts.items()}


def native_loss(output, native, weight):
    error = F.smooth_l1_loss(output["native"], native, reduction="none", beta=.5).mean(-1)
    return (error * weight).sum() / weight.sum().clamp(min=1)


@torch.no_grad()
def evaluate(model, data: dict, mean, sd, device, reference=None, batch: int = 16) -> dict:
    """As at inference: the frozen R151 decoder (``reference``) generates the slots
    and the native model reads them; per-parameter median absolute error on weighted slots.
    The ``true_slots_`` errors read the true slots instead (teacher-forced), which
    separates reading leaf shape from slot alignment.
    """
    model.eval()
    reference = model if reference is None else reference
    errors = {"": [[] for _ in NAMES], "true_slots_": [[] for _ in NAMES]}
    for start in range(0, len(data["xyz"]), batch):
        xyz = torch.from_numpy(data["xyz"][start:start + batch]).to(device)
        context = reference.encode_context(xyz)
        generated = reference.greedy_from_context(reference.memory(*context), context[0], context[2],
                                                  point_xyz=context[4])
        weight = data["weight"][start:start + batch]
        forced = model(xyz, torch.from_numpy(data["target"][start:start + batch]).to(device),
                       token_noise=0., self_condition=0., valid=torch.from_numpy(weight > 0).to(device))
        true = from_unit(data["native"][start:start + batch], mean, sd)
        keep = weight > 0
        for prefix, native in (("", native_for_slots(model, xyz, generated)),
                               ("true_slots_", forced["native"])):
            pred = from_unit(native.float().cpu().numpy(), mean, sd)
            for k in range(4):
                errors[prefix][k].extend(np.abs(pred[..., k] - true[..., k])[keep].tolist())
    return {f"{prefix}{name}_median_abs": float(np.median(e))
            for prefix, rows in errors.items() for name, e in zip(NAMES, rows)} | {
        "slots": len(errors[""][0])}


def train(stage: str, epochs: int, batch: int, lr: float, seed: int,
          fraction: float = 1., save: bool = True, tune: str = "decoder") -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, sd = normaliser()
    data = synthetic_data(mean, sd) if stage == "synthetic" else real_data(mean, sd)
    start = BASE if stage == "synthetic" else SYNTHETIC_CKPT
    model = load_native_model(start, device)
    reference = load_native_model(BASE, device)      # frozen R151: generates the slots
    for parameter in [*model.parameters(), *reference.parameters()]:
        parameter.requires_grad_(False)
    head = list(model.native_head.parameters())
    decoder = ([p for name, p in model.named_parameters()
                if not name.startswith(("context_model.", "native_head."))]
               if tune == "decoder" else [])
    for parameter in head + decoder:
        parameter.requires_grad_(True)
    trainable = head + decoder
    optimizer = torch.optim.AdamW([{"params": head, "lr": lr},
                                   {"params": decoder, "lr": .2 * lr}], weight_decay=1e-4)
    keep_state = lambda: copy.deepcopy({k: v for k, v in model.state_dict().items()
                                        if not k.startswith("context_model.")})
    train_set = data["train"]
    if fraction < 1.:
        # learning curve: a fixed random subset of the training plants
        keep = np.random.default_rng(seed).permutation(len(train_set["xyz"]))[
            :int(round(fraction * len(train_set["xyz"])))]
        train_set = {k: v[keep] for k, v in train_set.items()}
    n = len(train_set["xyz"])
    baseline = evaluate(model, data["val"], mean, sd, device, reference)
    history, best, best_state = [{"epoch": -1, **baseline}], float("inf"), None
    print(f"{stage}: train {n}, val {len(data['val']['xyz'])}; before {baseline}", flush=True)
    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(n)
        losses = []
        for s in range(0, n - batch + 1, batch):
            idx = order[s:s + batch]
            xyz = torch.from_numpy(train_set["xyz"][idx]).to(device)
            target = torch.from_numpy(train_set["target"][idx]).to(device)
            native = torch.from_numpy(train_set["native"][idx]).to(device)
            weight = torch.from_numpy(train_set["weight"][idx]).to(device)
            valid = (torch.from_numpy(train_set["state"][idx]).to(device) != ABSENT
                     if "state" in train_set else weight > 0)
            output = model(xyz, target, token_noise=.01, self_condition=.25, valid=valid)
            loss = native_loss(output, native, weight)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.); optimizer.step()
            model.context_model.eval()
            losses.append(float(loss.detach()))
        metrics = evaluate(model, data["val"], mean, sd, device, reference)
        score = float(sum(metrics[f"true_slots_{name}_median_abs"] / s for name, s in
                          zip(NAMES, (sd[0], sd[1], math.exp(sd[2]) - 1, sd[3]))))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "score": score, **metrics})
        print(f"epoch {epoch} loss {np.mean(losses):.4f} val {metrics}", flush=True)
        if score < best:
            best, best_state = score, keep_state()
    model.load_state_dict(best_state, strict=False)
    test = evaluate(model, data["test"], mean, sd, device, reference)
    out = SYNTHETIC_CKPT if stage == "synthetic" else REAL_CKPT
    if save:
        native_head = {k.removeprefix("native_head."): v.cpu() for k, v in best_state.items()
                       if k.startswith("native_head.")}
        tuned = ({k: v.cpu() for k, v in best_state.items() if not k.startswith("native_head.")}
                 if tune == "decoder" else None)
        torch.save({"base": str(BASE), "native_head": native_head, "decoder": tuned, "tune": tune,
                    "stage": stage, "normaliser": {"mean": mean.tolist(), "sd": sd.tolist()}}, out)
    report = {"stage": stage, "checkpoint": str(out) if save else None, "history": history,
              "test": test, "train_plants": n,
              "config": {"epochs": epochs, "batch": batch, "lr": lr, "seed": seed, "fraction": fraction,
                         "tune": tune}}
    name = f"reports/r354_native_head_{stage}" + ("" if fraction == 1. else f"_f{fraction:g}")
    Path(name + ".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{stage} test {test}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--real-targets", action="store_true")
    parser.add_argument("--stage", choices=("synthetic", "real"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=354)
    parser.add_argument("--tune", choices=("head", "decoder"), default="decoder")
    parser.add_argument("--learning-curve", action="store_true",
                        help="synthetic stage on 25%%, 50%% and 100%% of the training plants, "
                             "saving only the full run's checkpoint")
    args = parser.parse_args()
    if args.real_targets:
        print(real_targets())
    if args.learning_curve:
        for fraction in (.25, .5, 1.):
            train("synthetic", args.epochs, args.batch, args.lr, args.seed, fraction,
                  save=fraction == 1., tune=args.tune)
    elif args.stage:
        train(args.stage, args.epochs, args.batch, args.lr, args.seed, tune=args.tune)


if __name__ == "__main__":
    main()
