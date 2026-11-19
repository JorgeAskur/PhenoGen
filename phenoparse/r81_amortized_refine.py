"""R81: learn R80's scan-conditioned corrections and test unseen genotypes.

The eight R80 fitted descriptors are pseudo-labels.  This module trains two very
small correction predictors on them (a robust global median and ridge regression
from scan/model summary features), chooses the method by leave-one-out target
error, and evaluates all remaining mature *genotypes* without fitting correction
targets on those plants.

The test-time pipeline retains R80's cheap top-3 count reranking.  The learned
continuous correction costs one additional generator evaluation.  A scan-score
safeguard keeps the reranked descriptor whenever that learned proposal is worse.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import MAX_LEAVES, blind_model_from_config
from .precompute import MEAN
from .r2_smoke import prepare
from .r74_real_comparison import REAL_ROOT, make_manifest
from .r80_fine_refine import (LOWER, PARAM_NAMES, UPPER, FineObjective,
                              decode_count, raw_prediction, top_count_hypotheses)
from .realdata import load_mesh, to_training_frame


# Normalize heterogeneous targets (log scale versus degrees) for fitting/CV.
TARGET_SCALE = np.array([0.25, 0.25, 0.25, 0.20,
                         12.0, 12.0, 12.0,
                         0.25, 0.25, 0.25, 0.30])
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def _three_band(values: np.ndarray) -> list[float]:
    values = np.asarray(values, float)
    chunks = np.array_split(values, 3)
    return [float(x.mean()) if len(x) else 0.0 for x in chunks]


def feature_vector(pts: np.ndarray, p: np.ndarray, count_logits: np.ndarray,
                   count: int) -> tuple[np.ndarray, list[str]]:
    """Compact observable features for predicting the eleven corrections."""
    leaves, dist = decode_count(p, count, MEAN["leafTwist"])
    xyz = np.asarray(pts, float)
    h = max(float(np.ptp(xyz[:, 1])), 1e-6)
    radius = np.linalg.norm(xyz[:, [0, 2]], axis=1)
    y = (xyz[:, 1] - xyz[:, 1].min()) / h

    names, values = [], []
    def add(name, value):
        names.append(name)
        values.append(float(value))

    add("height", h)
    for b, (lo, hi) in enumerate(((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))):
        v = radius[(y >= lo) & (y < hi)]
        if len(v) < 10:
            v = radius
        add(f"scan_r50_b{b}", np.quantile(v, 0.50))
        add(f"scan_r90_b{b}", np.quantile(v, 0.90))

    z = np.asarray(count_logits, float)
    prob = np.exp(z - z.max())
    prob /= prob.sum()
    valid = np.sort(prob[1:min(MAX_LEAVES + 1, len(prob))])[::-1]
    add("count", count / MAX_LEAVES)
    add("count_probability", prob[count])
    add("count_margin", valid[0] - valid[1] if len(valid) > 1 else valid[0])
    add("count_entropy", -(prob * np.log(prob + 1e-12)).sum() / math.log(len(prob)))

    for key in ("leafLength", "leafWidth", "leafAngle", "waveLAmp"):
        for b, value in enumerate(_three_band(np.array([x[key] for x in leaves]))):
            add(f"pred_{key}_b{b}", value)
    for b, value in enumerate(_three_band(dist)):
        add(f"pred_spacing_b{b}", value)
    return np.asarray(values, np.float64), names


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-8] = 1.0
    xx = (x - mu) / sd
    ym = y.mean(0)
    # Dual form is stable when there are far more features than eight examples.
    coef = xx.T @ np.linalg.solve(xx @ xx.T + alpha * np.eye(len(xx)), y - ym)
    return {"mu": mu, "sd": sd, "ym": ym, "coef": coef, "alpha": alpha}


def ridge_predict(model: dict, x: np.ndarray) -> np.ndarray:
    return model["ym"] + ((x - model["mu"]) / model["sd"]) @ model["coef"]


def choose_predictor(x: np.ndarray, y: np.ndarray) -> tuple[str, float, dict]:
    """Choose global median or ridge strength using leave-one-out target MSE."""
    errors = {"global_median": []}
    for alpha in RIDGE_ALPHAS:
        errors[f"ridge_{alpha:g}"] = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        errors["global_median"].append(
            float(np.mean(((np.median(y[keep], axis=0) - y[i]) / TARGET_SCALE) ** 2)))
        for alpha in RIDGE_ALPHAS:
            pred = ridge_predict(fit_ridge(x[keep], y[keep], alpha), x[i])
            errors[f"ridge_{alpha:g}"].append(
                float(np.mean(((pred - y[i]) / TARGET_SCALE) ** 2)))
    cv = {k: float(np.mean(v)) for k, v in errors.items()}
    selected = min(cv, key=cv.get)
    if selected == "global_median":
        model = {"theta": np.median(y, axis=0)}
        alpha = float("nan")
    else:
        alpha = float(selected.split("_")[1])
        model = fit_ridge(x, y, alpha)
    return selected, alpha, {"cv_mse": cv, "model": model}


def _metrics(score: float, m: dict, count: int) -> dict:
    return {"count": int(count), "chamfer_mm": float(score),
            "completeness_10mm": float(m["completeness_10mm"]),
            "accuracy_10mm": float(m["accuracy_10mm"])}


def _summarize(rows: list[dict], selected: str) -> dict:
    out = {"n": len(rows), "selected_predictor": selected}
    for condition in ("argmax", "reranked", "global_median", "ridge", "selected_raw",
                      "selected_safeguarded"):
        v = [r[condition] for r in rows]
        out[condition] = {
            "chamfer_median_mm": float(np.median([x["chamfer_mm"] for x in v])),
            "chamfer_mean_mm": float(np.mean([x["chamfer_mm"] for x in v])),
            "completeness_median": float(np.median([x["completeness_10mm"] for x in v])),
            "accuracy_median": float(np.median([x["accuracy_10mm"] for x in v])),
        }
    base = np.array([r["argmax"]["chamfer_mm"] for r in rows])
    safe = np.array([r["selected_safeguarded"]["chamfer_mm"] for r in rows])
    out["relative_improvement"] = float(1.0 - np.median(safe) / np.median(base))
    out["wins"] = int((safe < base - 1e-9).sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["reports/r80_fine_refine.json"])
    ap.add_argument("--real-root", default=str(REAL_ROOT))
    ap.add_argument("--ckpt", default="checkpoints/v6_full_seed0.pt")
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--test-stages", nargs="+", default=["mature"],
                    choices=("early", "middle", "mature"))
    ap.add_argument("--count-policy", choices=("topk", "wide"), default="topk")
    ap.add_argument("--skeleton-csv",
                    default="C:/Users/csuser/Documents/maize_voxelization/batch/maize_traits_all_cal.csv")
    ap.add_argument("--tmp", default="_r81_tmp")
    ap.add_argument("--out", default="reports/r81_amortized_refine.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = blind_model_from_config(ck.get("config", {})).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.twist_prior = MEAN["leafTwist"]
    model.eval()
    angles = pick_angles(3)
    skeleton_counts = {}
    if a.count_policy == "wide" and Path(a.skeleton_csv).exists():
        from .r86_count_proposals import load_skeleton_counts
        skeleton_counts = load_skeleton_counts(a.skeleton_csv)

    target_rows = []
    for target_path in a.targets:
        target_rows.extend(json.loads(Path(target_path).read_text())["rows"])
    # Resume-safe target generation can create duplicates across files; a scan is
    # one supervision example regardless of how many result files mention it.
    target_rows = list({r["path"]: r for r in target_rows}.values())
    train_genotypes = {r["genotype"] for r in target_rows}
    manifest = make_manifest(Path(a.real_root))
    by_path = {r["path"]: r for r in manifest}
    test = [r for r in manifest
            if r["stage"] in a.test_stages and r["genotype"] not in train_genotypes]
    if not test:
        raise RuntimeError("No genotype-disjoint mature test scans")

    # Extract training features from the frozen model; no geometry optimisation.
    train_x, train_y, feature_names = [], [], None
    for row in target_rows:
        record = by_path[row["path"]]
        mesh = to_training_frame(load_mesh(Path(record["path"]) / "plant_mesh.obj"))
        pts = prepare(mesh, angles, seed=record["seed"])
        p, logits, _ = raw_prediction(model, pts, dev)
        x, names = feature_vector(pts, p, logits, row["reranked"]["count"])
        feature_names = names
        train_x.append(x)
        train_y.append([row["refined"]["theta"][k] for k in PARAM_NAMES])
    train_x, train_y = np.asarray(train_x), np.asarray(train_y)
    selected, alpha, learned = choose_predictor(train_x, train_y)
    global_theta = np.median(train_y, axis=0)
    ridge_alpha = alpha if np.isfinite(alpha) else 1000.0
    ridge_model = fit_ridge(train_x, train_y, ridge_alpha)
    print(f"train={len(train_x)} genotypes={sorted(train_genotypes)}", flush=True)
    print(f"test={len(test)} unseen genotypes={[r['genotype'] for r in test]}", flush=True)
    print(f"LOO selected {selected}; ridge alpha={ridge_alpha:g}", flush=True)
    print(json.dumps(learned["cv_mse"], indent=2), flush=True)

    from .maize_api import get_maize
    maize = get_maize()()
    template = ET.parse(a.template)
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, record in enumerate(test):
        started = time.time()
        mesh = to_training_frame(load_mesh(Path(record["path"]) / "plant_mesh.obj"))
        h = float(mesh.vertices[:, 1].max())
        ref = sample_surface(mesh, 150_000, seed=1)
        pts = prepare(mesh, angles, seed=record["seed"])
        p, logits, _ = raw_prediction(model, pts, dev)
        argmax = int(np.clip(np.argmax(logits), 1, MAX_LEAVES))
        if a.count_policy == "wide":
            from .r86_count_proposals import wide_count_hypotheses
            wide = wide_count_hypotheses(
                logits, MAX_LEAVES, skeleton_counts.get(Path(record["path"]).name))
            hyps = [(n, probability) for n, probability, _ in wide]
        else:
            hyps = top_count_hypotheses(logits, a.top_k)
            if argmax not in [n for n, _ in hyps]:
                hyps[-1] = (argmax, 0.0)
        scored = []
        for count, probability in hyps:
            leaves, dist = decode_count(p, count, MEAN["leafTwist"])
            ob = FineObjective(ref, maize, template, tmp, f"count_{i}_{count}", h,
                               angles, leaves, dist, seed=record["seed"])
            score, m = ob(np.zeros(len(PARAM_NAMES)))
            scored.append((score, m, count, probability, leaves, dist))
        arg = next(x for x in scored if x[2] == argmax)
        best = min(scored, key=lambda x: x[0])

        x, _ = feature_vector(pts, p, logits, best[2])
        ridge_theta = np.clip(ridge_predict(ridge_model, x), LOWER, UPPER)
        if selected == "global_median":
            selected_theta = global_theta
        else:
            selected_theta = ridge_theta

        proposals = {}
        for name, theta in (("global_median", global_theta), ("ridge", ridge_theta)):
            ob = FineObjective(ref, maize, template, tmp, f"{name}_{i}", h,
                               angles, best[4], best[5], seed=record["seed"])
            score, m = ob(theta)
            proposals[name] = _metrics(score, m, best[2])
            proposals[name]["theta"] = {k: float(v) for k, v in zip(PARAM_NAMES, theta)}

        selected_result = proposals["global_median" if selected == "global_median" else "ridge"]
        reranked_result = _metrics(best[0], best[1], best[2])
        safeguard = (selected_result if selected_result["chamfer_mm"] < best[0]
                     else reranked_result)
        row = dict(record, height_m=h,
                   argmax=_metrics(arg[0], arg[1], arg[2]),
                   reranked=reranked_result,
                   global_median=proposals["global_median"], ridge=proposals["ridge"],
                   selected_raw=selected_result,
                   selected_safeguarded=dict(safeguard),
                   safeguard_accepted=selected_result["chamfer_mm"] < best[0],
                   minutes=(time.time() - started) / 60.0)
        rows.append(row)
        print(f"{i+1}/{len(test)} {record['genotype']:7s} "
              f"arg {arg[0]:6.2f} rerank {best[0]:6.2f} "
              f"global {proposals['global_median']['chamfer_mm']:6.2f} "
              f"ridge {proposals['ridge']['chamfer_mm']:6.2f} "
              f"safe {safeguard['chamfer_mm']:6.2f}", flush=True)

    summary = _summarize(rows, selected)
    serial_model = {"alpha": ridge_alpha,
                    "mu": ridge_model["mu"].tolist(), "sd": ridge_model["sd"].tolist(),
                    "ym": ridge_model["ym"].tolist(), "coef": ridge_model["coef"].tolist()}
    result = {"config": vars(a), "development_set": True,
              "split": {"train_genotypes": sorted(train_genotypes),
                        "test_genotypes": [r["genotype"] for r in test]},
              "feature_names": feature_names, "parameter_names": PARAM_NAMES,
              "selection": {"selected": selected, "cv_mse": learned["cv_mse"]},
              "global_theta": global_theta.tolist(), "ridge_model": serial_model,
              "summary": summary, "rows": rows}
    Path(a.out).write_text(json.dumps(result, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
