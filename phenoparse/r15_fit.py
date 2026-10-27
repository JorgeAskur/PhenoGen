"""R15: fit a descriptor directly to a real scan, to find the real floor.

R14 measured the model at 57.1 mm on real scans against a 64.6 mm prior, and
expressed that as "~14% of the headroom" using the SYNTHETIC oracle floor
(10.3 mm) as a proxy. That proxy is certainly wrong -- a real maize plant is not
exactly representable by this generator at any parameter setting -- so the real
floor is higher and 14% is an underestimate of unknown size.

This measures the real floor by optimisation: search descriptor space directly
against the same reconstruction error, per plant. Whatever the best achievable
error is, no feed-forward model can beat it.

The objective runs through the generator and a hull carve, so it is not
differentiable and derivative-free search is the only option. That forces a
compact parameterisation: 9 global numbers with canopy profiles, rather than 7
free values per leaf (~100 dimensions, hopeless at ~0.3 s per evaluation).

    So the result is an UPPER BOUND on the floor. A richer parameterisation could
    only do better. Stated that way, it still brackets the question: if the fitted
    floor lands near 57 mm the model is close to the limit; if it lands near 25 mm
    there is real headroom left.

Speed: the search carves at a coarse voxel and scores on subsampled clouds, then
the winner is re-scored at the full 1.96 mm with R14's exact metric, so the
reported number is directly comparable to R14's table.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import BlindLeafModel
from .r14_reconstruct import (canonical, compare, fit_height, predict_leaves,
                              regenerate, to_hull, write_descriptor, yaw)
from .r2_smoke import prepare
from .realdata import load_mesh, sessions, to_training_frame

# L0, Lslope, W0, A0, Aslope, twist, waveAmp, waveFreq, nleaf
LO = np.array([0.08, -0.9,  0.020, 10.0, -0.9, -80.0, 0.000, 2.0,  4.0])
HI = np.array([1.10,  0.9,  0.160, 80.0,  0.9,  80.0, 0.030, 30.0, 20.0])
NAMES = ["L0", "Lslope", "W0", "A0", "Aslope", "twist", "waveAmp",
         "waveFreq", "nleaf"]

COARSE_VOXEL = 0.006      # search resolution; final score uses 1.96 mm


def theta_to_leaves(t: np.ndarray) -> list[dict]:
    t = np.clip(t, LO, HI)
    n = int(round(t[8]))
    out = []
    for i in range(n):
        u = i / max(n - 1, 1)
        out.append({
            "leafLength": float(max(t[0] * (1 + t[1] * u), 0.02)),
            "leafWidth": float(max(t[2], 0.005)),
            "leafAngle": float(t[3] * (1 + t[4] * u)),
            "leafTwist": float(t[5]),
            "leafAzimuthDeg": float((180.0 * i) % 360.0),
            "waveLAmp": float(t[6]), "waveRAmp": float(t[6]),
            "waveLFreq": float(t[7]), "waveRFreq": float(t[7]),
        })
    return out


def leaves_to_theta(leaves: list[dict]) -> np.ndarray:
    """Summarise a per-leaf prediction into the global parameterisation, so the
    search can start from the model's answer instead of from nothing."""
    n = len(leaves)
    L = np.array([x["leafLength"] for x in leaves])
    A = np.array([x["leafAngle"] for x in leaves])
    u = np.linspace(0, 1, n) if n > 1 else np.zeros(1)
    def fit(y):
        if n < 2 or y[0] == 0:
            return float(y.mean()), 0.0
        b = np.polyfit(u, y, 1)
        y0 = b[1] if abs(b[1]) > 1e-9 else y.mean()
        return float(y0), float(np.clip(b[0] / y0, -0.9, 0.9))
    L0, Ls = fit(L)
    A0, As = fit(A)
    return np.clip(np.array([
        L0, Ls, float(np.mean([x["leafWidth"] for x in leaves])), A0, As,
        float(np.mean([x["leafTwist"] for x in leaves])),
        float(np.mean([x["waveLAmp"] for x in leaves])),
        float(np.mean([x["waveLFreq"] for x in leaves])), float(n)]), LO, HI)


class Objective:
    """Reconstruction error of one descriptor against one scan, coarse and fast."""

    def __init__(self, ref, maize, template, tmp: Path, tag: str, target_h: float,
                 angles, d0: float):
        self.ref_full = canonical(ref)
        rng = np.random.default_rng(0)
        k = min(12_000, len(self.ref_full))
        self.ref = self.ref_full[rng.choice(len(self.ref_full), k, replace=False)]
        self.tree = cKDTree(self.ref)
        self.maize, self.template = maize, template
        self.xml = tmp / f"f_{tag}.xml"
        self.obj = tmp / f"f_{tag}.obj"
        self.h, self.angles, self.d0 = target_h, angles, d0
        self.n_eval = 0
        self.best = (np.inf, None)

    def __call__(self, theta: np.ndarray) -> float:
        self.n_eval += 1
        leaves = theta_to_leaves(theta)
        try:
            mesh, _ = fit_height(self.maize, self.template, self.xml, self.obj,
                                 leaves, self.h, self.d0, iters=1)
            if mesh is None or len(mesh.faces) < 10:
                return 1e3
            pts = sample_surface(mesh, 60_000, seed=1)
            lo, hi = pts.min(0), pts.max(0)
            span = np.maximum(hi - lo, 1e-3)
            from .r4_hullcarve import carve, silhouettes
            masks, rad = silhouettes(pts, lo, span)
            gen = carve(masks, lo, span, rad, COARSE_VOXEL)
            if len(gen) < 100:
                return 1e3
            g = canonical(gen)
        except Exception:
            return 1e3
        # Yaw coarsely: the metric must not reward a lucky orientation. Both
        # trees are built ONCE and the clouds are counter-rotated against each
        # other -- rebuilding the generated tree per angle was the dominant cost.
        tg = cKDTree(g)
        best = np.inf
        for a in np.linspace(0, 360, 8, endpoint=False):
            d1 = self.tree.query(yaw(g, a), k=1)[0]
            d2 = tg.query(yaw(self.ref, -a), k=1)[0]
            best = min(best, 0.5 * (np.median(d1) + np.median(d2)))
        if best < self.best[0]:
            self.best = (best, theta.copy())
        return float(best)


def fit_one(ref, maize, template, tmp, tag, target_h, angles, d0,
            start: np.ndarray, restarts: int, maxfev: int, seed: int) -> dict:
    ob = Objective(ref, maize, template, tmp, tag, target_h, angles, d0)
    rng = np.random.default_rng(seed)
    starts = [start]
    for _ in range(restarts):
        starts.append(LO + rng.random(len(LO)) * (HI - LO))
    for s in starts:
        minimize(ob, np.clip(s, LO, HI), method="Nelder-Mead",
                 options={"maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-4,
                          "adaptive": True})
    return {"coarse_mm": 1000 * ob.best[0], "theta": ob.best[1].tolist(),
            "n_eval": ob.n_eval}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", required=True)
    ap.add_argument("--ckpt", default="checkpoints/frozen_seed0.pt")
    ap.add_argument("--template", default="data/ProcMaize_cal/archive/ProcMaize_20000.xml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--maxfev", type=int, default=220)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_fit_tmp")
    ap.add_argument("--out", default="reports/r15_fit.json")
    a = ap.parse_args()

    from .maize_api import get_maize

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = BlindLeafModel(use_attn=False, hard_pool=False).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    template = ET.parse(a.template)
    d0 = float(template.getroot().find("Tiller/leaves/leaf").attrib["distance"])
    maize = get_maize()()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    angles = pick_angles(a.views)

    from collections import defaultdict
    ss = sessions(Path(a.real_root))
    by = defaultdict(list)
    for s in ss:
        by[s.plant].append(s)
    picks = []
    for p in sorted(by):
        picks += sorted(by[p], key=lambda x: x.when)[-2:]
    picks = picks[::max(1, len(picks) // a.n)][:a.n]

    rows = []
    for k, s in enumerate(picks):
        m = to_training_frame(load_mesh(s.path / "plant_mesh.obj"))
        h = float(m.vertices[:, 1].max())
        if h < 0.35:
            continue
        ref = sample_surface(m, 150_000, seed=1)
        inp = prepare(m, angles, seed=k)
        if inp is None:
            continue
        pred = predict_leaves(model, inp, dev)
        start = leaves_to_theta(pred)

        r = fit_one(ref, maize, template, tmp, str(k), h, angles, d0,
                    start, a.restarts, a.maxfev, seed=k)

        # re-score the winner at full resolution, with R14's exact metric, so the
        # number is directly comparable to that table
        leaves = theta_to_leaves(np.array(r["theta"]))
        mesh, _ = fit_height(maize, template, tmp / f"w{k}.xml",
                             tmp / f"w{k}.obj", leaves, h, d0)
        fine = compare(ref, to_hull(mesh, angles, seed=k, full=True))
        # and the model's own descriptor, same plant, same metric
        mesh_m, _ = fit_height(maize, template, tmp / f"m{k}.xml",
                               tmp / f"m{k}.obj", pred, h, d0)
        mod = compare(ref, to_hull(mesh_m, angles, seed=k, full=True))

        rows.append({"plant": s.plant, "genotype": s.genotype, "height_m": h,
                     "fit_mm": fine["chamfer_mm"], "model_mm": mod["chamfer_mm"],
                     "fit_complete": fine["completeness_10mm"],
                     "model_complete": mod["completeness_10mm"],
                     "n_leaf_fit": len(leaves), "n_leaf_model": len(pred),
                     "theta": r["theta"], "n_eval": r["n_eval"]})
        print(f"  {k:2d} {s.genotype:8s} h={h:.2f}  fit {fine['chamfer_mm']:6.1f} mm"
              f"   model {mod['chamfer_mm']:6.1f} mm   "
              f"leaves {len(leaves)}/{len(pred)}  ({r['n_eval']} evals)",
              flush=True)

    if not rows:
        return
    f = np.array([r["fit_mm"] for r in rows])
    mo = np.array([r["model_mm"] for r in rows])
    # The floor is the best descriptor found by ANY means. The model's own
    # descriptor is achievable too, so where the restricted 9-parameter search
    # loses to it, the model's value is the tighter bound.
    fl = np.minimum(f, mo)
    for r, v in zip(rows, fl):
        r["floor_mm"] = float(v)
    print(f"\n{'':22s}{'median':>10s}{'mean':>10s}")
    print(f"{'search only (mm)':22s}{np.median(f):10.1f}{f.mean():10.1f}")
    print(f"{'model (mm)':22s}{np.median(mo):10.1f}{mo.mean():10.1f}")
    print(f"{'floor = min of both':22s}{np.median(fl):10.1f}{fl.mean():10.1f}")
    print(f"{'prior, R14 (mm)':22s}{64.6:10.1f}")
    print(f"\nsearch beat the model on {int((f < mo).sum())}/{len(f)} plants")
    gap = (64.6 - np.median(mo)) / max(64.6 - np.median(fl), 1e-9)
    print(f"\nheadroom closed by the model, against the FITTED floor: {100*gap:.0f}%")
    print(f"  (R14 reported ~14% using the synthetic floor as a proxy)")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"n": len(rows), "fit_mm_median": float(np.median(f)),
         "floor_mm_median": float(np.median(fl)),
         "model_mm_median": float(np.median(mo)),
         "prior_mm_r14": 64.6, "headroom_closed": float(gap),
         "param_names": NAMES, "rows": rows}, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
