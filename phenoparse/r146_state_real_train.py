"""Adapt R99 to real skeleton placement and per-leaf observation states."""
from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

from .g11_multiview import visible_from
from .model import MAX_LEAVES, blind_model_from_config
from .precompute import MEAN, N_POINTS, SIGMA
from .r74_real_comparison import REAL_ROOT
from .r94_autoregressive import FeedbackAutoregressiveLeafDecoder
from .r103_integrated_eval import load_models
from .r106_crossview_eval import SELECT_ANGLES
from .r140_skeleton_targets import curve_coefficients, parse_procedural_skeleton
from .r141_skeleton_refine_eval import mesh_in_skeleton_frame
from .r145_state_aware import ABSENT, OCCLUDED, VISIBLE, StateAwareLeafDecoder, state_aware_loss
from .realdata import sessions

TEST_GENOTYPES = ("B65", "B73", "F196", "HP301", "Mo17", "PHT73")
VAL_GENOTYPES = ("B104", "T234")
PLACEMENT_ROWS = (0, 2, 4, 5, 8)
VIEW_SETS = ([0], [144], [252], [0, 144], [144, 252], list(SELECT_ANGLES))


def fast_prepare(vertices: np.ndarray, angles, seed: int,
                 n_points: int = N_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Use marching-cubes surface vertices without costly surface resampling."""
    seen = np.zeros(len(vertices), bool)
    for angle in angles:
        seen |= visible_from(vertices, angle)
    visible = vertices[seen]
    key = np.floor(visible / 0.001).astype(np.int64)
    _, unique = np.unique(key, axis=0, return_index=True)
    visible = visible[np.sort(unique)]
    rng = np.random.default_rng(seed)
    xyz = visible[rng.choice(len(visible), n_points, replace=len(visible) < n_points)].copy()
    y = xyz[:, 1]
    low = xyz[y <= y.min() + .2 * max(float(np.ptp(y)), 1e-6)]
    center = np.median((low if len(low) > 20 else xyz)[:, [0, 2]], axis=0)
    xyz -= np.array([center[0], y.min(), center[1]])
    return xyz.astype(np.float32), visible


def choose_sessions(root: Path, cap_per_genotype: int) -> list:
    by = defaultdict(list)
    for scan in sessions(root):
        if ((scan.path / "skeleton_procedural.txt").exists()
                and (scan.path / "topology.txt").exists()
                and (scan.path / "topology.txt").read_text().strip().lower() == "true"):
            by[scan.genotype].append(scan)
    chosen = []
    for genotype in sorted(by):
        seq = sorted(by[genotype], key=lambda x: (x.plant, x.when))
        if cap_per_genotype and len(seq) > cap_per_genotype:
            index = np.linspace(0, len(seq) - 1, cap_per_genotype).round().astype(int)
            seq = [seq[i] for i in np.unique(index)]
        chosen.extend(seq)
    return chosen


def load_initial(path: Path, device) -> FeedbackAutoregressiveLeafDecoder:
    model, _, _ = load_models(path, Path("checkpoints/r88_stage_gated.pt"), device)
    return model


def load_state_model(path: Path, device) -> StateAwareLeafDecoder:
    saved = torch.load(path, map_location=device, weights_only=False)
    base_saved = torch.load(saved["base_checkpoint"], map_location=device, weights_only=False)
    base = blind_model_from_config(base_saved.get("config", {})).to(device)
    base.load_state_dict(base_saved["state_dict"]); base.eval()
    cfg = saved["config"]
    model = StateAwareLeafDecoder(base, dim=cfg["dim"], layers=cfg["layers"], heads=4,
                                  point_tokens=cfg.get("point_tokens", 256)).to(device)
    missing, unexpected = model.load_state_dict(saved["decoder_state_dict"], strict=False)
    allowed = ("context_model.", "state_head.", "curve_head.")
    assert not unexpected and all(k.startswith(allowed) for k in missing), (missing, unexpected)
    return model


@torch.no_grad()
def build_cache(root: Path, initial_checkpoint: Path, output: Path,
                cap_per_genotype: int, n_points: int, device) -> dict:
    scans = choose_sessions(root, cap_per_genotype)
    xyzs, states, curves, skeleton_data, metadata = [], [], [], [], []
    for index, scan in enumerate(scans):
        try:
            skeleton = parse_procedural_skeleton(scan.path / "skeleton_procedural.txt")
            if not (2 <= len(skeleton.leaves) <= MAX_LEAVES):
                continue
            mesh = mesh_in_skeleton_frame(scan.path / "plant_mesh.obj", skeleton)
            input_angles = VIEW_SETS[index % len(VIEW_SETS)]
            xyz, visible = fast_prepare(mesh.vertices, input_angles, index + 14600, n_points)
            tree = cKDTree(visible)
            state = np.full(MAX_LEAVES, ABSENT, dtype=np.int64)
            curve = np.zeros((MAX_LEAVES, 9), dtype=np.float32)
            for leaf_index, leaf in enumerate(skeleton.leaves):
                distance = tree.query(leaf.points, k=1)[0]
                # A traced leaf is visible only when its whole fitted centerline
                # is supported by this input view subset. Partial/no support is
                # the occluded state; it remains a real leaf, unlike ABSENT.
                state[leaf_index] = VISIBLE if np.mean(distance < .025) >= .99 else OCCLUDED
                curve[leaf_index] = curve_coefficients(leaf)
            xyzs.append(xyz); states.append(state); curves.append(curve); skeleton_data.append(skeleton.leaves)
            height = float(np.ptp(mesh.vertices[:, 1]))
            stage = 0 if height < .9 else 1 if height < 1.55 else 2
            metadata.append((scan.genotype, scan.plant, str(scan.path), stage))
        except Exception as exc:
            print(f"skip {scan.path.name}: {type(exc).__name__}: {exc}", flush=True)
        if (index + 1) % 100 == 0:
            print(f"prepared {index+1}/{len(scans)}", flush=True)
    xyz = np.asarray(xyzs, np.float32)
    state = np.asarray(states, np.int64)
    initial = load_initial(initial_checkpoint, device).eval()
    params = []
    for start in range(0, len(xyz), 8):
        points = torch.from_numpy(xyz[start:start+8]).to(device)
        context = initial.encode_context(points)
        generated = initial.greedy_from_context(initial.memory(*context), context[0], context[2],
                                                 point_xyz=context[4])
        params.append(generated["param"].float().cpu().numpy())
    target = np.concatenate(params).astype(np.float32)
    for row, leaves in zip(target, skeleton_data):
        for i, leaf in enumerate(leaves):
            row[i, 0] = (leaf.length - MEAN["leafLength"]) / SIGMA["leafLength"]
            row[i, 2] = (leaf.elevation_deg - MEAN["leafAngle"]) / SIGMA["leafAngle"]
            angle = np.deg2rad(leaf.azimuth_deg)
            row[i, 4], row[i, 5] = np.sin(angle), np.cos(angle)
            row[i, 8] = (leaf.attachment_height - MEAN["insertionHeight"]) / SIGMA["insertionHeight"]
    genotype, plant, path, stage = map(np.asarray, zip(*metadata))
    payload = {"xyz": xyz, "target": target, "state": state,
               "curve": np.asarray(curves, np.float32),
               "genotype": genotype, "plant": plant, "path": path,
               "stage": stage.astype(np.int64)}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    print(f"wrote {output}: {len(xyz)} scans; states {Counter(state.ravel())}", flush=True)
    return payload


class SkeletonDataset(Dataset):
    def __init__(self, data, indices):
        self.data, self.indices = data, np.asarray(indices)
    def __len__(self): return len(self.indices)
    def __getitem__(self, item):
        i = self.indices[item]
        return (torch.from_numpy(self.data["xyz"][i]),
                torch.from_numpy(self.data["target"][i]),
                torch.from_numpy(self.data["state"][i]),
                torch.from_numpy(self.data["curve"][i]))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); count_pred, count_true, scalar, angular, state_ok, state_n = [], [], [], [], 0, 0
    curve_errors=[]
    for xyz, target, state, curve in loader:
        xyz, target, state, curve = xyz.to(device), target.to(device), state.to(device), curve.to(device)
        context = model.encode_context(xyz)
        output = model.greedy_from_context(model.memory(*context), context[0], context[2],
                                           point_xyz=context[4])
        pred_state = output["state"]
        present = state != ABSENT
        count_pred.append(output["state_count"].cpu()); count_true.append(present.sum(-1).cpu())
        state_ok += (pred_state == state).sum().item(); state_n += state.numel()
        w = present.float()
        se = (output["param"][..., [0, 2, 8]] - target[..., [0, 2, 8]]).square().mean(-1)
        scalar.extend(((se * w).sum(-1) / w.sum(-1).clamp(min=1)).sqrt().cpu().tolist())
        pa = torch.nn.functional.normalize(output["param"][..., 4:6], dim=-1)
        ta = torch.nn.functional.normalize(target[..., 4:6], dim=-1)
        ae = torch.rad2deg(torch.acos((pa * ta).sum(-1).clamp(-1, 1)))
        angular.extend(((ae * w).sum(-1) / w.sum(-1).clamp(min=1)).cpu().tolist())
        ce=(output["curve"]-curve).square().mean(-1)
        curve_errors.extend((((ce*w).sum(-1)/w.sum(-1).clamp(min=1)).sqrt()).cpu().tolist())
    cp, ct = map(torch.cat, (count_pred, count_true))
    return {"n": len(cp), "count_mae": float((cp-ct).abs().float().mean()),
            "count_accuracy": float((cp == ct).float().mean()),
            "state_accuracy": state_ok/state_n, "placement_rmse_std": float(np.mean(scalar)),
            "azimuth_mae_deg": float(np.mean(angular)),
            "curve_rmse": float(np.mean(curve_errors))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REAL_ROOT)
    ap.add_argument("--initial", type=Path, default=Path("checkpoints/r99_real_adapted.pt"))
    ap.add_argument("--cache", type=Path, default=Path("data/r146_skeleton_state_targets.npz"))
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--cap-per-genotype", type=int, default=80)
    ap.add_argument("--n-points", type=int, default=N_POINTS)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--full-decoder", action="store_true")
    ap.add_argument("--yaw-augment", action="store_true")
    ap.add_argument("--drift-weight", type=float, default=.05)
    ap.add_argument("--seed", type=int, default=146)
    ap.add_argument("--out", default="reports/r146_state_real_training.json")
    ap.add_argument("--out-ckpt", default="checkpoints/r146_state_aware.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.cache.exists() and not args.rebuild_cache:
        with np.load(args.cache) as loaded:
            data = {key: loaded[key] for key in loaded.files}
    else:
        data = build_cache(args.root, args.initial, args.cache, args.cap_per_genotype,
                           args.n_points, device)
    genotype = data["genotype"].astype(str)
    train_idx = np.flatnonzero(~np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES))
    val_idx = np.flatnonzero(np.isin(genotype, VAL_GENOTYPES))
    test_idx = np.flatnonzero(np.isin(genotype, TEST_GENOTYPES))
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise RuntimeError(f"empty split {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    train = DataLoader(SkeletonDataset(data, train_idx), batch_size=args.batch, shuffle=True)
    val = DataLoader(SkeletonDataset(data, val_idx), batch_size=args.batch*2)
    test = DataLoader(SkeletonDataset(data, test_idx), batch_size=args.batch*2)
    model = load_state_model(args.initial, device)
    for parameter in model.parameters(): parameter.requires_grad_(False)
    if args.full_decoder:
        for name, parameter in model.named_parameters():
            if not name.startswith("context_model.") and not name.startswith("stop_head."):
                parameter.requires_grad_(True)
    else:
        model.state_head.weight.requires_grad_(True); model.state_head.bias.requires_grad_(True)
        model.param_head.weight.requires_grad_(True); model.param_head.bias.requires_grad_(True)
    weight_mask = torch.zeros_like(model.param_head.weight); bias_mask = torch.zeros_like(model.param_head.bias)
    weight_mask[list(PLACEMENT_ROWS)] = 1; bias_mask[list(PLACEMENT_ROWS)] = 1
    model.param_head.weight.register_hook(lambda grad: grad * weight_mask)
    model.param_head.bias.register_hook(lambda grad: grad * bias_mask)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0)
    counts = np.bincount(data["state"][train_idx].ravel(), minlength=3).astype(float)
    class_weight = torch.tensor(np.sqrt(counts.sum()/np.maximum(counts, 1)),
                                dtype=torch.float32, device=device)
    class_weight /= class_weight.mean()
    anchors = [p.detach().clone() for p in trainable]
    best_score, best_state, history, stale = float("inf"), None, [], 0
    print(f"split train/val/test {len(train_idx)}/{len(val_idx)}/{len(test_idx)}; "
          f"state weights {class_weight.tolist()}", flush=True)
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for xyz, target, state, curve in train:
            xyz, target, state, curve = (x.to(device) for x in (xyz, target, state, curve))
            if args.yaw_augment:
                turn = (torch.rand(len(xyz), device=device) * 2 - 1) * torch.pi
                cosine, sine = turn.cos(), turn.sin()
                old_x, old_z = xyz[..., 0].clone(), xyz[..., 2].clone()
                xyz[..., 0] = old_x * cosine[:, None] + old_z * sine[:, None]
                xyz[..., 2] = -old_x * sine[:, None] + old_z * cosine[:, None]
                target = target.clone()
                # The point transform above rotates generator azimuth phi to
                # phi-turn: (cos(phi), sin(phi)) -> (cos(phi-turn), sin(phi-turn)).
                azimuth = torch.atan2(target[..., 4], target[..., 5]) - turn[:, None]
                target[..., 4], target[..., 5] = azimuth.sin(), azimuth.cos()
            output = model(xyz, target, token_noise=.01, self_condition=.25,
                           valid=state != ABSENT)
            loss, _ = state_aware_loss(output, target, state, class_weight,
                                       curve_target=curve)
            drift = sum((p-a).square().mean() for p,a in zip(trainable, anchors))
            loss = loss + args.drift_weight*drift
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, .5); optimizer.step()
            losses.append(float(loss.detach()))
        if epoch % 4 == 0 or epoch == args.epochs-1:
            metrics = evaluate(model, val, device)
            score = metrics["count_mae"] + metrics["placement_rmse_std"] + metrics["azimuth_mae_deg"]/90
            metrics.update(epoch=epoch, train_loss=float(np.mean(losses)), score=score)
            history.append(metrics)
            print(f"epoch {epoch:03d} loss {np.mean(losses):.3f} val score {score:.3f} "
                  f"count {metrics['count_mae']:.2f} place {metrics['placement_rmse_std']:.2f} "
                  f"az {metrics['azimuth_mae_deg']:.1f}", flush=True)
            if score < best_score-1e-4:
                best_score, stale = score, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 4
            if stale >= args.patience: break
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test, device)
    state = {k:v.cpu() for k,v in best_state.items() if not k.startswith("context_model.")}
    payload = {"config": vars(args), "splits": {"test_genotypes": TEST_GENOTYPES,
               "val_genotypes": VAL_GENOTYPES, "train_n":len(train_idx), "val_n":len(val_idx),
               "test_n":len(test_idx)}, "state_counts": counts.tolist(), "history": history,
               "best_val_score":best_score, "test":test_metrics,
               "trainable_parameters": int(sum(p.numel() for p in trainable)),
               "effective_placement_parameters": int(weight_mask.sum()+bias_mask.sum()
                                                       +model.state_head.weight.numel()+model.state_head.bias.numel())}
    Path(args.out).write_text(json.dumps(payload, indent=2, default=str))
    source = torch.load(args.initial, map_location="cpu", weights_only=False)
    torch.save({"decoder_state_dict":state, "config":source["config"],
                "base_checkpoint":source["base_checkpoint"], "adaptation":payload}, args.out_ckpt)
    print(json.dumps({"best_val":best_score,"test":test_metrics},indent=2),flush=True)


if __name__ == "__main__": main()
