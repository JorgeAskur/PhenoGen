"""R16: drop the 9-parameter restriction and see how far the real floor falls.

R15 put the real floor at 43.0 mm median, but by searching only 9 global numbers
with linear canopy profiles. A richer descriptor can only do better, so 43.0 mm
is an upper bound and the "model closes 65% of the headroom" that follows from it
is an optimistic bound rather than a measurement.

This removes the restriction: every leaf gets its own length, angle and azimuth,
plus four shared shape parameters. For a 14-leaf plant that is 46 dimensions
instead of 9.

The question it answers is binary and decides where the project goes next:

    floor drops a lot   -> the model has real headroom left, inference work pays
    floor stays ~43 mm  -> the ceiling is the procedural model's fidelity, and
                           the useful work moves to the generator itself

Method: staged Powell. Optimising 46 dimensions at once wastes most of the budget
on coupled directions, but a leaf's own length barely interacts with a leaf three
nodes up, so blocks (all lengths, then all angles, then all azimuths, then the
shared four) converge far faster. Two rounds of that, then a short joint pass.

Every start is the CURRENT best descriptor for that plant -- R15's fit where the
search won, the model's prediction where it did not -- so the floor can only move
down and the comparison stays honest.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import BlindLeafModel
from .r14_reconstruct import compare, fit_height, predict_leaves, to_hull
from .r15_fit import Objective, theta_to_leaves
from .r2_smoke import prepare
from .realdata import load_mesh, sessions, to_training_frame

# per-leaf: length, angle, azimuth. shared: width, twist, waveAmp, waveFreq.
L_LO, L_HI = 0.03, 1.30
A_LO, A_HI = 5.0, 85.0
SHARED_LO = np.array([0.015, -80.0, 0.000, 2.0])
SHARED_HI = np.array([0.160, 80.0, 0.030, 30.0])


def pack(leaves: list[dict]) -> np.ndarray:
    n = len(leaves)
    v = np.zeros(3 * n + 4)
    v[0:n] = [x["leafLength"] for x in leaves]
    v[n:2 * n] = [x["leafAngle"] for x in leaves]
    v[2 * n:3 * n] = [x["leafAzimuthDeg"] for x in leaves]
    v[3 * n:] = [np.mean([x["leafWidth"] for x in leaves]),
                 np.mean([x["leafTwist"] for x in leaves]),
                 np.mean([x["waveLAmp"] for x in leaves]),
                 np.mean([x["waveLFreq"] for x in leaves])]
    return v


def unpack(v: np.ndarray, n: int) -> list[dict]:
    L = np.clip(v[0:n], L_LO, L_HI)
    A = np.clip(v[n:2 * n], A_LO, A_HI)
    Z = np.mod(v[2 * n:3 * n], 360.0)
    s = np.clip(v[3 * n:], SHARED_LO, SHARED_HI)
    return [{"leafLength": float(L[i]), "leafAngle": float(A[i]),
             "leafAzimuthDeg": float(Z[i]), "leafWidth": float(s[0]),
             "leafTwist": float(s[1]),
             "waveLAmp": float(s[2]), "waveRAmp": float(s[2]),
             "waveLFreq": float(s[3]), "waveRFreq": float(s[3])}
            for i in range(n)]


class LeafObjective(Objective):
    """Same coarse reconstruction error, but parameterised per leaf."""

    def __init__(self, *a, n_leaf: int, **kw):
        super().__init__(*a, **kw)
        self.n_leaf = n_leaf

    def __call__(self, v: np.ndarray) -> float:
        return self._direct(unpack(np.asarray(v, float), self.n_leaf), v)

    def _direct(self, leaves, v):
        """Identical to Objective.__call__ except the leaves come in directly
        rather than through the 9-parameter theta."""
        from scipy.spatial import cKDTree

        from .r14_reconstruct import canonical, yaw
        from .r4_hullcarve import carve, silhouettes
        self.n_eval += 1
        try:
            mesh, _ = fit_height(self.maize, self.template, self.xml, self.obj,
                                 leaves, self.h, self.d0, iters=1)
            if mesh is None or len(mesh.faces) < 10:
                return 1e3
            pts = sample_surface(mesh, 60_000, seed=1)
            lo, hi = pts.min(0), pts.max(0)
            span = np.maximum(hi - lo, 1e-3)
            masks, rad = silhouettes(pts, lo, span)
            gen = carve(masks, lo, span, rad, 0.006)
            if len(gen) < 100:
                return 1e3
            g = canonical(gen)
        except Exception:
            return 1e3
        tg = cKDTree(g)
        best = np.inf
        for a in np.linspace(0, 360, 8, endpoint=False):
            d1 = self.tree.query(yaw(g, a), k=1)[0]
            d2 = tg.query(yaw(self.ref, -a), k=1)[0]
            best = min(best, 0.5 * (np.median(d1) + np.median(d2)))
        if best < self.best[0]:
            self.best = (best, np.asarray(v, float).copy())
        return float(best)


def staged(ob: LeafObjective, v0: np.ndarray, n: int, budget: int) -> np.ndarray:
    """Block coordinate descent: lengths, angles, azimuths, shared; twice."""
    v = v0.copy()
    blocks = [slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n), slice(3 * n, 3 * n + 4)]
    per = max(40, budget // (2 * len(blocks) + 1))
    for _ in range(2):
        for b in blocks:
            def sub(x, b=b, v=v):
                w = v.copy()
                w[b] = x
                return ob(w)
            r = minimize(sub, v[b], method="Powell",
                         options={"maxfev": per, "xtol": 1e-3, "ftol": 1e-4})
            v[b] = r.x
    minimize(ob, v, method="Powell",
             options={"maxfev": per, "xtol": 1e-3, "ftol": 1e-4})
    return ob.best[1] if ob.best[1] is not None else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", required=True)
    ap.add_argument("--prev", default="reports/r15_fit.json")
    ap.add_argument("--ckpt", default="checkpoints/frozen_seed0.pt")
    ap.add_argument("--template", default="data/ProcMaize_cal/archive/ProcMaize_20000.xml")
    ap.add_argument("--budget", type=int, default=1600)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_pl_tmp")
    ap.add_argument("--out", default="reports/r16_perleaf.json")
    a = ap.parse_args()

    from .maize_api import get_maize

    prev = {r["plant"]: r for r in json.loads(Path(a.prev).read_text())["rows"]}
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

    # Reproduce R15's selection exactly (last two scans per plant, then strided)
    # so the before/after comparison is on identical plants.
    from collections import defaultdict
    ss = sessions(Path(a.real_root))
    by = defaultdict(list)
    for s in ss:
        by[s.plant].append(s)
    picks = []
    for p in sorted(by):
        picks += sorted(by[p], key=lambda x: x.when)[-2:]
    picks = picks[::max(1, len(picks) // 10)][:10]

    rows = []
    for k, s in enumerate(picks):
        r0 = prev.get(s.plant)
        if r0 is None:
            continue
        m = to_training_frame(load_mesh(s.path / "plant_mesh.obj"))
        h = float(m.vertices[:, 1].max())
        ref = sample_surface(m, 150_000, seed=1)
        inp = prepare(m, angles, seed=k)
        if inp is None:
            continue

        pred = predict_leaves(model, inp, dev)
        glob = theta_to_leaves(np.array(r0["theta"]))
        # start from whichever descriptor is currently better for this plant
        start = glob if r0["fit_mm"] <= r0["model_mm"] else pred
        n = len(start)
        ob = LeafObjective(ref, maize, template, tmp, str(k), h, angles, d0,
                           n_leaf=n)
        v = staged(ob, pack(start), n, a.budget)

        leaves = unpack(v, n)
        mesh, _ = fit_height(maize, template, tmp / f"o{k}.xml", tmp / f"o{k}.obj",
                             leaves, h, d0)
        fine = compare(ref, to_hull(mesh, angles, seed=k, full=True))
        before = min(r0["fit_mm"], r0["model_mm"])
        rows.append({"plant": s.plant, "genotype": s.genotype, "height_m": h,
                     "n_leaf": n, "before_mm": before,
                     "after_mm": fine["chamfer_mm"],
                     "model_mm": r0["model_mm"],
                     "after_complete": fine["completeness_10mm"],
                     "n_eval": ob.n_eval})
        print(f"  {k:2d} {s.genotype:8s} h={h:.2f} n={n:2d}  "
              f"floor {before:6.1f} -> {fine['chamfer_mm']:6.1f} mm   "
              f"(model {r0['model_mm']:.1f})  {ob.n_eval} evals", flush=True)

    if not rows:
        return
    b = np.array([r["before_mm"] for r in rows])
    af = np.array([r["after_mm"] for r in rows])
    mo = np.array([r["model_mm"] for r in rows])
    floor = np.minimum(b, af)
    PRIOR = 64.6
    print(f"\n{'':26s}{'median':>10s}{'mean':>10s}")
    print(f"{'floor before (R15)':26s}{np.median(b):10.1f}{b.mean():10.1f}")
    print(f"{'floor after (per-leaf)':26s}{np.median(floor):10.1f}{floor.mean():10.1f}")
    print(f"{'model':26s}{np.median(mo):10.1f}{mo.mean():10.1f}")
    print(f"{'prior':26s}{PRIOR:10.1f}")
    g0 = (PRIOR - np.median(mo)) / max(PRIOR - np.median(b), 1e-9)
    g1 = (PRIOR - np.median(mo)) / max(PRIOR - np.median(floor), 1e-9)
    print(f"\nheadroom closed by the model: {100*g0:.0f}% (R15 floor) "
          f"-> {100*g1:.0f}% (per-leaf floor)")
    print(f"generator-irreducible share of the {PRIOR:.1f} mm prior error: "
          f"{100*np.median(floor)/PRIOR:.0f}%")

    Path(a.out).write_text(json.dumps(
        {"n": len(rows), "prior_mm": PRIOR,
         "floor_before_median": float(np.median(b)),
         "floor_after_median": float(np.median(floor)),
         "model_median": float(np.median(mo)),
         "headroom_r15": float(g0), "headroom_perleaf": float(g1),
         "rows": rows}, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
