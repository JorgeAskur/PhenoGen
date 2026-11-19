"""Train and evaluate a stage-gated real-data residual correction network.

The input is a frozen v6 prediction plus observable scan summaries.  A shared
trunk feeds separate early, middle, and mature correction experts.  Five models
are trained with different seeds; their mean proposes eleven executable program
corrections and their disagreement is recorded as epistemic uncertainty.

Evaluation separates the two requested changes:
  v6 argmax -> top-3 count rerank -> wide count rerank -> neural correction
and keeps the exact fine-metric safeguard from R81.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import MAX_LEAVES, blind_model_from_config
from .precompute import MEAN
from .r2_smoke import prepare
from .r74_real_comparison import REAL_ROOT, make_manifest
from .r80_fine_refine import (LOWER, PARAM_NAMES, UPPER, FineObjective,
                              decode_count, raw_prediction)
from .r81_amortized_refine import TARGET_SCALE, feature_vector
from .r86_count_proposals import load_skeleton_counts, wide_count_hypotheses
from .realdata import load_mesh, to_training_frame


STAGES = ("early", "middle", "mature")
STAGE_TO_ID = {name: i for i, name in enumerate(STAGES)}


def default_target_files() -> list[str]:
    """Discover the fixed-fit supervision shards produced by R80/R82/R87."""
    fixed = [Path("reports/r80_fine_refine.json"),
             Path("reports/r82_expanded_targets.json")]
    shards = sorted(Path("reports").glob("r87_targets_*.json"))
    shards += sorted(Path("reports").glob("r87_remaining_*.json"))
    return [str(p) for p in fixed + shards if p.exists()]


class StageGatedResidual(nn.Module):
    def __init__(self, n_feature: int, hidden: int = 64, expert_hidden: int = 32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(n_feature, hidden), nn.GELU(),
                                   nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                   nn.GELU())
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, expert_hidden), nn.GELU(),
                          nn.Linear(expert_hidden, len(PARAM_NAMES)))
            for _ in STAGES
        ])

    def forward(self, x: torch.Tensor, stage: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        all_out = torch.stack([head(h) for head in self.experts], dim=1)
        idx = stage.long().view(-1, 1, 1).expand(-1, 1, len(PARAM_NAMES))
        return all_out.gather(1, idx).squeeze(1)


def load_records(paths: list[str]) -> dict[str, dict]:
    out = {}
    for path in paths:
        p = Path(path)
        if p.exists():
            data = json.loads(p.read_text())
            if isinstance(data, dict):
                data = data.get("rows", data.get("manifest", []))
            for row in data:
                out[row["path"]] = row
    return out


def build_feature_cache(target_files: list[str], manifest_files: list[str], model,
                        dev, angles, out: Path) -> dict:
    targets = {}
    for path in target_files:
        for row in json.loads(Path(path).read_text())["rows"]:
            targets[row["path"]] = row
    records = load_records(manifest_files)
    xs, ys, stages, genotypes, paths = [], [], [], [], []
    feature_names = None
    for i, (path, row) in enumerate(targets.items()):
        record = records.get(path, row)
        stage = row.get("stage", record.get("stage", "mature"))
        seed = int(record.get("seed", 1000 + i))
        mesh = to_training_frame(load_mesh(Path(path) / "plant_mesh.obj"))
        pts = prepare(mesh, angles, seed=seed)
        if pts is None:
            continue
        p, logits, _ = raw_prediction(model, pts, dev)
        x, feature_names = feature_vector(pts, p, logits, row["reranked"]["count"])
        xs.append(x)
        ys.append([row["refined"]["theta"][k] for k in PARAM_NAMES])
        stages.append(STAGE_TO_ID[stage])
        genotypes.append(row["genotype"])
        paths.append(path)
    payload = {"x": np.asarray(xs, np.float32), "y": np.asarray(ys, np.float32),
               "stage": np.asarray(stages, np.int64),
               "genotype": np.asarray(genotypes), "path": np.asarray(paths),
               "feature_names": np.asarray(feature_names)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    return payload


def train_ensemble(data: dict, val_genotypes: set[str], seeds: list[int], dev,
                   epochs: int = 2500, patience: int = 250) -> tuple[list[dict], dict]:
    x, y, stage = data["x"], data["y"] / TARGET_SCALE, data["stage"]
    val = np.array([g in val_genotypes for g in data["genotype"]])
    train = ~val
    if train.sum() < 20 or val.sum() < 4:
        raise RuntimeError(f"invalid split: {train.sum()} train, {val.sum()} validation")
    mu, sd = x[train].mean(0), x[train].std(0)
    sd[sd < 1e-6] = 1.0
    xx = (x - mu) / sd
    xt = torch.from_numpy(xx).float().to(dev)
    yt = torch.from_numpy(y).float().to(dev)
    st = torch.from_numpy(stage).long().to(dev)
    tr = torch.from_numpy(train).to(dev)
    va = torch.from_numpy(val).to(dev)

    states, histories = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        net = StageGatedResidual(x.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
        best, best_state, stale = float("inf"), None, 0
        hist = []
        for epoch in range(epochs):
            net.train()
            pred = net(xt[tr], st[tr])
            loss = torch.nn.functional.smooth_l1_loss(pred, yt[tr], beta=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                vl = torch.nn.functional.mse_loss(net(xt[va], st[va]), yt[va]).item()
            if vl < best - 1e-6:
                best, stale = vl, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                stale += 1
            if epoch % 100 == 0:
                hist.append({"epoch": epoch, "train": float(loss.item()), "val": vl})
            if stale >= patience:
                break
        states.append({k: v.cpu() for k, v in best_state.items()})
        histories.append({"seed": seed, "best_val_mse": best,
                          "epochs": epoch + 1, "trace": hist})
        print(f"seed {seed}: val MSE {best:.4f} at {epoch+1} epochs", flush=True)

    # A small real corpus can learn the right correction direction but overstate
    # its magnitude. Select one conservative ensemble scale on held-out genotypes.
    val_predictions = []
    with torch.no_grad():
        for state in states:
            net = StageGatedResidual(x.shape[1]).to(dev)
            net.load_state_dict(state)
            net.eval()
            val_predictions.append(net(xt[va], st[va]).cpu().numpy())
    val_mean = np.mean(val_predictions, axis=0)
    shrinkage_candidates = np.linspace(0.0, 1.0, 9)
    shrinkage_mse = {
        float(scale): float(np.mean((scale * val_mean - y[val]) ** 2))
        for scale in shrinkage_candidates
    }
    shrinkage = min(shrinkage_mse, key=shrinkage_mse.get)
    print(f"validation correction shrinkage: {shrinkage:.3f}", flush=True)
    return states, {"mu": mu, "sd": sd, "train_n": int(train.sum()),
                    "val_n": int(val.sum()), "histories": histories,
                    "shrinkage": float(shrinkage),
                    "shrinkage_val_mse": shrinkage_mse}


@torch.no_grad()
def ensemble_predict(states: list[dict], x: np.ndarray, stage: int,
                     norm: dict, dev) -> tuple[np.ndarray, np.ndarray]:
    xx = torch.from_numpy(((x - norm["mu"]) / norm["sd"])[None]).float().to(dev)
    ss = torch.tensor([stage], device=dev)
    preds = []
    for state in states:
        net = StageGatedResidual(len(x)).to(dev)
        net.load_state_dict(state)
        net.eval()
        preds.append(net(xx, ss)[0].cpu().numpy() * TARGET_SCALE)
    p = np.asarray(preds)
    scale = float(norm.get("shrinkage", 1.0))
    return np.clip(scale * p.mean(0), LOWER, UPPER), scale * p.std(0)


def metric(score, m, count):
    return {"count": int(count), "chamfer_mm": float(score),
            "completeness_10mm": float(m["completeness_10mm"]),
            "accuracy_10mm": float(m["accuracy_10mm"])}


def summarize(rows):
    out = {"n": len(rows), "by_stage": {}}
    for stage in ("all",) + STAGES:
        q = [r for r in rows if stage == "all" or r["stage"] == stage]
        if not q:
            continue
        s = {"n": len(q)}
        for name in ("argmax", "top3", "wide", "neural", "safeguarded"):
            s[name + "_median_mm"] = float(np.median([r[name]["chamfer_mm"] for r in q]))
            s[name + "_completeness_median"] = float(np.median(
                [r[name]["completeness_10mm"] for r in q]))
            s[name + "_accuracy_median"] = float(np.median(
                [r[name]["accuracy_10mm"] for r in q]))
        base = s["argmax_median_mm"]
        s["wide_relative_improvement"] = float(1.0 - s["wide_median_mm"] / base)
        s["safeguarded_relative_improvement"] = float(
            1.0 - s["safeguarded_median_mm"] / base)
        s["wide_wins_over_top3"] = int(sum(
            r["wide"]["chamfer_mm"] < r["top3"]["chamfer_mm"] - 1e-9 for r in q))
        s["neural_raw_wins_over_wide"] = int(sum(
            r["neural"]["chamfer_mm"] < r["wide"]["chamfer_mm"] - 1e-9 for r in q))
        s["safeguard_accepts"] = int(sum(r["safeguard_accepted"] for r in q))
        s["safeguarded_wins"] = int(sum(r["safeguarded"]["chamfer_mm"] <
                                           r["argmax"]["chamfer_mm"] - 1e-9 for r in q))
        out["by_stage"][stage] = s
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--manifests", nargs="+", default=[
        "data/r74_real_inputs/manifest.json", "data/r87_train_manifest.json"])
    ap.add_argument("--min-targets", type=int, default=100,
                    help="refuse to train on an accidentally incomplete fit corpus")
    ap.add_argument("--feature-cache", default="data/r88_features.npz")
    ap.add_argument("--ckpt", default="checkpoints/v6_full_seed0.pt")
    ap.add_argument("--out-ckpt", default="checkpoints/r88_stage_gated.pt")
    ap.add_argument("--out", default="reports/r88_stage_gated.json")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--eval-only", action="store_true")
    ap.add_argument("--real-root", default=str(REAL_ROOT))
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--skeleton-csv",
                    default="C:/Users/csuser/Documents/maize_voxelization/batch/maize_traits_all_cal.csv")
    ap.add_argument("--val-genotypes", nargs="+", default=["B104", "T234"])
    ap.add_argument("--test-genotypes", nargs="+",
                    default=["B73", "PHT73", "B65", "HP301", "Mo17", "F196"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rebuild-features", action="store_true")
    ap.add_argument("--tmp", default="_r88_tmp")
    a = ap.parse_args()
    if a.targets is None and not a.eval_only:
        a.targets = default_target_files()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    base = blind_model_from_config(ck.get("config", {})).to(dev)
    base.load_state_dict(ck["state_dict"])
    base.twist_prior = MEAN["leafTwist"]
    base.eval()
    angles = pick_angles(3)

    if a.eval_only:
        learned = torch.load(a.out_ckpt, map_location="cpu", weights_only=False)
        states = learned["states"]
        norm = {"mu": np.asarray(learned["mu"]), "sd": np.asarray(learned["sd"]),
                "shrinkage": float(learned.get("shrinkage", 1.0)),
                "shrinkage_val_mse": learned.get("shrinkage_val_mse", {}),
                "train_n": int(learned.get("train_n", 0)),
                "val_n": int(learned.get("val_n", 0)),
                "histories": learned.get("histories", [])}
        training_n = norm["train_n"] + norm["val_n"]
    else:
        cache = Path(a.feature_cache)
        if cache.exists() and not a.rebuild_features:
            with np.load(cache) as z:
                data = {k: z[k] for k in z.files}
        else:
            data = build_feature_cache(a.targets, a.manifests, base, dev, angles, cache)
        if len(data["x"]) < a.min_targets:
            raise RuntimeError(
                f"feature corpus has {len(data['x'])} targets; need at least {a.min_targets}")
        print(f"feature corpus: {len(data['x'])} targets, "
              f"{len(set(data['genotype']))} genotypes", flush=True)
        states, norm = train_ensemble(data, set(a.val_genotypes), a.seeds, dev)
        training_n = len(data["x"])
        torch.save({"states": states, "feature_names": data["feature_names"].tolist(),
                    "parameter_names": PARAM_NAMES, "stages": STAGES,
                    "target_scale": TARGET_SCALE.tolist(),
                    "mu": norm["mu"], "sd": norm["sd"],
                    "shrinkage": norm["shrinkage"],
                    "shrinkage_val_mse": norm["shrinkage_val_mse"],
                    "train_n": norm["train_n"], "val_n": norm["val_n"],
                    "val_genotypes": a.val_genotypes,
                    "histories": norm["histories"]}, a.out_ckpt)

    training = {"n": training_n, "train_n": norm["train_n"],
                "val_n": norm["val_n"], "histories": norm["histories"],
                "shrinkage": norm["shrinkage"],
                "shrinkage_val_mse": norm["shrinkage_val_mse"]}
    if a.train_only:
        Path(a.out).write_text(json.dumps(
            {"config": vars(a), "development_set": True,
             "training": training, "summary": {}, "rows": []}, indent=2))
        print(f"wrote {a.out} and {a.out_ckpt}", flush=True)
        return

    manifest = [r for r in make_manifest(Path(a.real_root))
                if r["genotype"] in set(a.test_genotypes)]
    skeleton = load_skeleton_counts(a.skeleton_csv)
    from .maize_api import get_maize
    import xml.etree.ElementTree as ET
    maize, template = get_maize()(), ET.parse(a.template)
    tmp = Path(a.tmp)
    tmp.mkdir(exist_ok=True)
    rows = []
    for i, record in enumerate(manifest):
        mesh = to_training_frame(load_mesh(Path(record["path"]) / "plant_mesh.obj"))
        h = float(np.ptp(mesh.vertices[:, 1]))
        ref = sample_surface(mesh, 150_000, seed=1)
        pts = prepare(mesh, angles, seed=record["seed"])
        p, logits, _ = raw_prediction(base, pts, dev)
        argmax = int(np.clip(np.argmax(logits), 1, MAX_LEAVES))
        proposals = wide_count_hypotheses(
            logits, MAX_LEAVES,
            skeleton.get(Path(record["path"]).name), compact=True)
        scored = []
        for count, probability, source in proposals:
            leaves, dist = decode_count(p, count, MEAN["leafTwist"])
            ob = FineObjective(ref, maize, template, tmp, f"c_{i}_{count}", h,
                               angles, leaves, dist, seed=record["seed"])
            score, met = ob(np.zeros(len(PARAM_NAMES)))
            scored.append((score, met, count, leaves, dist, source))
        arg = next(q for q in scored if q[2] == argmax)
        top3 = min(scored[:3], key=lambda q: q[0])
        wide = min(scored, key=lambda q: q[0])
        x, _ = feature_vector(pts, p, logits, wide[2])
        theta, uncertainty = ensemble_predict(
            states, x, STAGE_TO_ID[record["stage"]], norm, dev)
        ob = FineObjective(ref, maize, template, tmp, f"n_{i}", h,
                           angles, wide[3], wide[4], seed=record["seed"])
        neural_score, neural_met = ob(theta)
        neural = metric(neural_score, neural_met, wide[2])
        wide_m = metric(wide[0], wide[1], wide[2])
        safe = neural if neural_score < wide[0] else wide_m
        row = dict(record, height_m=h, argmax=metric(arg[0], arg[1], arg[2]),
                   top3=metric(top3[0], top3[1], top3[2]), wide=wide_m,
                   wide_source=wide[5], neural=neural, safeguarded=dict(safe),
                   safeguard_accepted=neural_score < wide[0],
                   theta={k: float(v) for k, v in zip(PARAM_NAMES, theta)},
                   uncertainty={k: float(v) for k, v in zip(PARAM_NAMES, uncertainty)})
        rows.append(row)
        print(f"{i+1}/{len(manifest)} {record['stage']:6s} {record['genotype']:6s} "
              f"arg {arg[0]:6.2f} top3 {top3[0]:6.2f} wide {wide[0]:6.2f} "
              f"net {neural_score:6.2f} safe {safe['chamfer_mm']:6.2f}", flush=True)

    summary = summarize(rows)
    result = {"config": vars(a), "development_set": True,
              "training": training,
              "summary": summary, "rows": rows}
    Path(a.out).write_text(json.dumps(result, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(summary, indent=2), flush=True)
    suffix = "" if a.eval_only else f" and {a.out_ckpt}"
    print(f"wrote {a.out}{suffix}", flush=True)


if __name__ == "__main__":
    main()
