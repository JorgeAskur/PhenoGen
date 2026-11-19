"""R80: fine-metric analysis-by-synthesis refinement on real scans.

This is the small, decisive reconstruction experiment proposed after R77:

1. Decode the top-K leaf-count hypotheses from the frozen v6 model and choose
   the one that best reconstructs the observed scan.
2. Starting from that descriptor, optimise eleven low-dimensional corrections
   directly against the final 1.96 mm reconstruction metric.

Unlike R15--R20, every accepted update is judged by ``r14_reconstruct.compare``
on a full-resolution hull.  There is no 6 mm search proxy whose optimum can fail
to transfer to the reported metric.  The compact correction vector preserves the
model's per-leaf prediction while allowing systematic real-domain bias to move:

    3 canopy length scales, 1 width scale, 3 canopy angle offsets,
    3 internode-spacing scales, 1 wave-amplitude scale.

The search is deliberately modest and deterministic.  It is an inference-time
test of whether scan consistency contains useful corrective signal, not a claim
that coordinate search is the final optimiser.
"""
from __future__ import annotations

import argparse
import copy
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
from .model import AZ_COLS, MAX_LEAVES, blind_model_from_config
from .precompute import MEAN, SIGMA
from .r14_reconstruct import compare, to_hull
from .r25_place_eval import PRED, build
from .r2_smoke import prepare
from .r74_real_comparison import REAL_ROOT, make_manifest
from .realdata import load_mesh, to_training_frame


# Search coordinates are dimensionless except angle offsets (degrees).
PARAM_NAMES = (
    "length_low_log", "length_mid_log", "length_high_log",
    "width_log",
    "angle_low_deg", "angle_mid_deg", "angle_high_deg",
    "spacing_low_log", "spacing_mid_log", "spacing_high_log",
    "wave_amp_log",
)
LOWER = np.array([-0.35, -0.35, -0.35, -0.30,
                  -20.0, -20.0, -20.0,
                  -0.35, -0.35, -0.35, -0.45])
UPPER = -LOWER
INITIAL_STEP = np.array([0.14, 0.14, 0.14, 0.12,
                         8.0, 8.0, 8.0,
                         0.14, 0.14, 0.14, 0.18])


def _profile(knots: np.ndarray, n: int) -> np.ndarray:
    """Smooth three-knot canopy profile at leaf slots ordered by height."""
    u = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.5])
    return np.interp(u, [0.0, 0.5, 1.0], np.asarray(knots, float))


def apply_corrections(leaves: list[dict], dist: np.ndarray,
                      theta: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Apply bounded, biologically interpretable corrections to a prediction."""
    t = np.clip(np.asarray(theta, float), LOWER, UPPER)
    n = len(leaves)
    length = np.exp(_profile(t[0:3], n))
    width = math.exp(float(t[3]))
    angle = _profile(t[4:7], n)
    spacing = np.exp(_profile(t[7:10], n))
    wave = math.exp(float(t[10]))

    out = copy.deepcopy(leaves)
    for i, lf in enumerate(out):
        lf["leafLength"] = float(max(0.02, lf["leafLength"] * length[i]))
        lf["leafWidth"] = float(max(0.005, lf["leafWidth"] * width))
        lf["leafAngle"] = float(np.clip(lf["leafAngle"] + angle[i], 0.0, 90.0))
        lf["waveLAmp"] = float(max(0.0, lf["waveLAmp"] * wave))
        lf["waveRAmp"] = lf["waveLAmp"]
    d = np.maximum(np.asarray(dist, float) * spacing, 0.005)
    return out, d


@torch.no_grad()
def raw_prediction(model, pts: np.ndarray, dev) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    o = model(torch.from_numpy(pts).unsqueeze(0).to(dev))
    return (o["param"][0].cpu().numpy(),
            o["count"][0].cpu().numpy(),
            o["exists"][0].cpu().numpy())


def decode_count(p: np.ndarray, n: int, twist_prior: float | None) -> tuple[list[dict], np.ndarray]:
    """Decode the first n canonical leaf slots and their insertion spacings."""
    n = int(np.clip(n, 1, min(MAX_LEAVES, len(p))))
    leaves, insertion = [], []
    for i in range(n):
        lf = {name: float(p[i, ci] * SIGMA[name] + MEAN[name])
              for ci, name in PRED}
        if twist_prior is not None:
            lf["leafTwist"] = float(twist_prior)
        az = p[i, AZ_COLS]
        lf["leafAzimuthDeg"] = float(np.degrees(np.arctan2(az[0], az[1])) % 360.0)
        lf["waveRAmp"] = lf["waveLAmp"]
        lf["waveRFreq"] = lf["waveLFreq"]
        lf["leafLength"] = max(lf["leafLength"], 0.02)
        lf["leafWidth"] = max(lf["leafWidth"], 0.005)
        leaves.append(lf)
        if p.shape[1] > 8:
            insertion.append(float(p[i, 8] * SIGMA["insertionHeight"]
                                   + MEAN["insertionHeight"]))
    if insertion:
        ins = np.sort(np.asarray(insertion, float))
        dist = np.maximum(np.diff(np.concatenate([[0.0], ins])), 0.005)
    else:
        dist = np.full(n, 0.05, dtype=float)
    return leaves, dist


def top_count_hypotheses(logits: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Top count classes, excluding the physically invalid zero-leaf class."""
    z = np.asarray(logits, float)
    z = z - z.max()
    prob = np.exp(z) / np.exp(z).sum()
    hi = min(MAX_LEAVES, len(prob) - 1)
    order = sorted(range(1, hi + 1), key=lambda i: (-prob[i], i))[:k]
    return [(int(i), float(prob[i])) for i in order]


class FineObjective:
    """Exact reporting metric objective with deterministic geometry sampling."""
    def __init__(self, ref, maize, template, tmp: Path, tag: str, target_h: float,
                 angles, leaves, dist, seed: int, full: bool = True):
        self.ref = ref
        self.maize, self.template = maize, template
        self.tmp, self.tag = tmp, tag
        self.target_h, self.angles = target_h, angles
        self.leaves, self.dist, self.seed = leaves, dist, seed
        self.full = bool(full)
        self.n_eval = 0
        self.cache: dict[tuple[float, ...], tuple[float, dict]] = {}
        self.best = (float("inf"), np.zeros(len(PARAM_NAMES)), None)

    def __call__(self, theta: np.ndarray) -> tuple[float, dict | None]:
        t = np.clip(np.asarray(theta, float), LOWER, UPPER)
        key = tuple(np.round(t, 8))
        if key in self.cache:
            return self.cache[key]
        self.n_eval += 1
        try:
            leaves, dist = apply_corrections(self.leaves, self.dist, t)
            mesh = build(self.maize, self.template,
                         self.tmp / f"{self.tag}.xml", self.tmp / f"{self.tag}.obj",
                         leaves, dist, self.target_h)
            if mesh is None or len(mesh.faces) < 10:
                raise RuntimeError("generator returned no mesh")
            gen = to_hull(mesh, self.angles, seed=self.seed, full=self.full)
            if len(gen) < 500:
                raise RuntimeError("generated hull is empty")
            metrics = compare(self.ref, gen)
            score = float(metrics["chamfer_mm"])
        except Exception as exc:
            score, metrics = 1e6, {"error": f"{type(exc).__name__}: {exc}"}
        result = (score, metrics)
        self.cache[key] = result
        if score < self.best[0]:
            self.best = (score, t.copy(), metrics)
        return result


def coordinate_search(ob: FineObjective, max_evals: int) -> None:
    """Greedy signed coordinate search, halving steps after each sweep."""
    theta = np.zeros(len(PARAM_NAMES), dtype=float)
    score, _ = ob(theta)
    step = INITIAL_STEP.copy()
    sweep = 0
    while ob.n_eval < max_evals:
        improved = False
        for j in range(len(theta)):
            if ob.n_eval >= max_evals:
                break
            local = [(score, theta.copy())]
            for sign in (1.0, -1.0):
                if ob.n_eval >= max_evals:
                    break
                cand = theta.copy()
                cand[j] = np.clip(cand[j] + sign * step[j], LOWER[j], UPPER[j])
                value, _ = ob(cand)
                local.append((value, cand))
            new_score, new_theta = min(local, key=lambda x: x[0])
            if new_score + 1e-9 < score:
                score, theta = new_score, new_theta
                improved = True
                print(f"      eval {ob.n_eval:3d}: {score:6.2f} mm  "
                      f"{PARAM_NAMES[j]}={theta[j]:+.3f}", flush=True)
        sweep += 1
        step *= 0.5
        if not improved and sweep >= 2:
            break


def _summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    arg = np.array([r["argmax"]["chamfer_mm"] for r in rows])
    rerank = np.array([r["reranked"]["chamfer_mm"] for r in rows])
    refined = np.array([r["refined"]["chamfer_mm"] for r in rows])
    return {
        "n": len(rows),
        "argmax_median_mm": float(np.median(arg)),
        "reranked_median_mm": float(np.median(rerank)),
        "refined_median_mm": float(np.median(refined)),
        "rerank_delta_mm": float(np.median(rerank) - np.median(arg)),
        "refine_delta_mm": float(np.median(refined) - np.median(arg)),
        "rerank_wins": int((rerank < arg - 1e-9).sum()),
        "refine_wins": int((refined < arg - 1e-9).sum()),
        "refine_relative_improvement": float(1.0 - np.median(refined) / np.median(arg)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", default=str(REAL_ROOT))
    ap.add_argument("--ckpt", default="checkpoints/v6_full_seed0.pt")
    ap.add_argument("--template", default="data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--stages", nargs="+", default=["mature"],
                    choices=("early", "middle", "mature"))
    ap.add_argument("--include-genotypes", nargs="+", default=None)
    ap.add_argument("--manifest-json", default=None,
                    help="optional explicit list of scan records")
    ap.add_argument("--count-policy", choices=("topk", "wide"), default="topk")
    ap.add_argument("--compact-wide", action="store_true",
                    help="use top-3, six anchors, and one bias-corrected skeleton count")
    ap.add_argument("--skeleton-csv",
                    default="C:/Users/csuser/Documents/maize_voxelization/batch/maize_traits_all_cal.csv")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--max-evals", type=int, default=45,
                    help="fine evaluations for continuous refinement, including baseline")
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_r80_fine_tmp")
    ap.add_argument("--out", default="reports/r80_fine_refine.json")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from .maize_api import get_maize

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = blind_model_from_config(ck.get("config", {})).to(dev)
    model.load_state_dict(ck["state_dict"])
    if ck.get("config", {}).get("drop_twist", False):
        model.twist_prior = MEAN["leafTwist"]
    model.eval()
    print(f"model {a.ckpt} on {dev}", flush=True)

    template = ET.parse(a.template)
    maize = get_maize()()
    angles = pick_angles(a.views)
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    if a.resume and out_path.exists():
        rows = json.loads(out_path.read_text()).get("rows", [])
    done = {r["path"] for r in rows}
    manifest = (json.loads(Path(a.manifest_json).read_text()) if a.manifest_json
                else make_manifest(Path(a.real_root)))
    manifest = [r for r in manifest if r["stage"] in a.stages]
    if a.include_genotypes:
        wanted = set(a.include_genotypes)
        manifest = [r for r in manifest if r["genotype"] in wanted]
    manifest = manifest[:a.n]
    skeleton_counts = {}
    if a.count_policy == "wide" and Path(a.skeleton_csv).exists():
        from .r86_count_proposals import load_skeleton_counts
        skeleton_counts = load_skeleton_counts(a.skeleton_csv)
    print(f"{len(manifest)} scans at stages {a.stages}; top-{a.top_k} counts; "
          f"{a.max_evals} fine refinement evaluations", flush=True)

    for item_i, item in enumerate(manifest):
        if item["path"] in done:
            continue
        started = time.time()
        mesh = to_training_frame(load_mesh(Path(item["path"]) / "plant_mesh.obj"))
        h = float(mesh.vertices[:, 1].max())
        ref = sample_surface(mesh, 150_000, seed=1)
        inp = prepare(mesh, angles, seed=item["seed"])
        if inp is None:
            continue
        p, count_logits, exists = raw_prediction(model, inp, dev)
        count_argmax = int(np.clip(np.argmax(count_logits), 1, MAX_LEAVES))
        if a.count_policy == "wide":
            from .r86_count_proposals import wide_count_hypotheses
            sk_n = skeleton_counts.get(Path(item["path"]).name)
            wide = wide_count_hypotheses(
                count_logits, MAX_LEAVES, sk_n, compact=a.compact_wide)
            hyps = [(n, prob) for n, prob, _ in wide]
            sources = {n: source for n, _, source in wide}
        else:
            hyps = top_count_hypotheses(count_logits, a.top_k)
            if count_argmax not in [n for n, _ in hyps]:
                hyps[-1] = (count_argmax, float(torch.softmax(
                    torch.from_numpy(count_logits), 0)[count_argmax]))
            sources = {n: "logit_topk" for n, _ in hyps}

        print(f"\n[{item_i + 1}/{len(manifest)}] {item['genotype']} "
              f"{item['plant']} h={h:.2f}m argmax={count_argmax}", flush=True)
        scored = []
        for n, prob in hyps:
            leaves, dist = decode_count(p, n, getattr(model, "twist_prior", None))
            ob = FineObjective(ref, maize, template, tmp, f"count_{item_i}_{n}", h,
                               angles, leaves, dist, seed=item["seed"])
            score, metrics = ob(np.zeros(len(PARAM_NAMES)))
            scored.append({"count": n, "probability": prob,
                           "source": sources[n],
                           "chamfer_mm": score, "metrics": metrics,
                           "leaves": leaves, "dist": dist})
            print(f"    count {n:2d} p={prob:.3f}: {score:6.2f} mm", flush=True)

        arg_entry = next((x for x in scored if x["count"] == count_argmax), None)
        if arg_entry is None:
            # This can only happen with malformed logits; keep the comparison valid.
            arg_entry = min(scored, key=lambda x: abs(x["count"] - count_argmax))
        chosen = min(scored, key=lambda x: x["chamfer_mm"])
        print(f"    refining count {chosen['count']} from {chosen['chamfer_mm']:.2f} mm",
              flush=True)
        ob = FineObjective(ref, maize, template, tmp, f"refine_{item_i}", h,
                           angles, chosen["leaves"], chosen["dist"], seed=item["seed"])
        coordinate_search(ob, a.max_evals)
        best_mm, best_theta, best_metrics = ob.best

        def public(x):
            return {"count": int(x["count"]), "probability": float(x["probability"]),
                    "source": x.get("source", "unknown"),
                    "chamfer_mm": float(x["chamfer_mm"]),
                    "completeness_10mm": float(x["metrics"]["completeness_10mm"]),
                    "accuracy_10mm": float(x["metrics"]["accuracy_10mm"])}

        row = {
            "path": item["path"], "plant": item["plant"],
            "genotype": item["genotype"], "stage": item["stage"], "height_m": h,
            "argmax": public(arg_entry),
            "count_hypotheses": [public(x) for x in scored],
            "reranked": public(chosen),
            "refined": {"count": int(chosen["count"]), "chamfer_mm": float(best_mm),
                        "completeness_10mm": float(best_metrics["completeness_10mm"]),
                        "accuracy_10mm": float(best_metrics["accuracy_10mm"]),
                        "theta": {k: float(v) for k, v in zip(PARAM_NAMES, best_theta)},
                        "n_eval": ob.n_eval},
            "exists_count": int((exists > 0).sum()),
            "minutes": (time.time() - started) / 60.0,
        }
        rows.append(row)
        payload = {"config": vars(a), "summary": _summary(rows), "rows": rows}
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"    result {arg_entry['chamfer_mm']:.2f} -> "
              f"{chosen['chamfer_mm']:.2f} -> {best_mm:.2f} mm "
              f"({row['minutes']:.1f} min)", flush=True)

    summary = _summary(rows)
    out_path.write_text(json.dumps({"config": vars(a), "summary": summary,
                                    "rows": rows}, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
