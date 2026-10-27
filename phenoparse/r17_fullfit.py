"""R17: add leafCurl, droopiness and widthTaper to the per-leaf search.

R16 concluded that 61% of the real-data error is irreducible and called it a
property of the procedural model's geometry engine. That conclusion was drawn
from a search over only 3 per-leaf parameters (length, angle, azimuth) plus 4
shared ones -- but the descriptor has 26 per-leaf attributes, and three of the
unsearched ones control blade shape directly:

    leafCurl      cross-sectional curl of the blade
    droopiness    how far the blade falls away from its insertion angle
    widthTaper    taper exponent along the blade (Maize.cpp:330)

All three are parsed on descriptor load (Descriptor.cpp:274-279), so they are
live parameters, not no-ops. Leaving them fixed at template values meant the
"floor" was a floor over the parameters the MODEL predicts, not over what the
geometry engine can express -- which is what the conclusion actually claimed.

This closes that gap: 6 per-leaf parameters plus 4 shared, up to 112 dimensions.

    floor drops      -> the ceiling was my prediction target being too narrow
    floor holds ~40  -> the geometry-engine conclusion stands

Bounds are set generously wider than the corpus (measured: curl -0.15..0.86,
droopiness -115..-65, widthTaper 2.50..3.20) because the question is what the
engine CAN do, not what its sampler usually does.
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
from .r16_perleaf import A_HI, A_LO, L_HI, L_LO, SHARED_HI, SHARED_LO
from .r2_smoke import prepare
from .realdata import load_mesh, sessions, to_training_frame

EXTRA = ("leafCurl", "droopiness", "widthTaper")
E_LO = np.array([-0.60, -150.0, 1.0])
E_HI = np.array([1.20, -20.0, 6.0])
N_BLOCK = 6          # length, angle, azimuth, curl, droopiness, widthTaper


def pack(leaves: list[dict], defaults: dict) -> np.ndarray:
    n = len(leaves)
    v = np.zeros(N_BLOCK * n + 4)
    v[0:n] = [x["leafLength"] for x in leaves]
    v[n:2 * n] = [x["leafAngle"] for x in leaves]
    v[2 * n:3 * n] = [x["leafAzimuthDeg"] for x in leaves]
    for j, k in enumerate(EXTRA):
        v[(3 + j) * n:(4 + j) * n] = [x.get(k, defaults[k]) for x in leaves]
    v[N_BLOCK * n:] = [np.mean([x["leafWidth"] for x in leaves]),
                       np.mean([x["leafTwist"] for x in leaves]),
                       np.mean([x["waveLAmp"] for x in leaves]),
                       np.mean([x["waveLFreq"] for x in leaves])]
    return v


def unpack(v: np.ndarray, n: int) -> list[dict]:
    L = np.clip(v[0:n], L_LO, L_HI)
    A = np.clip(v[n:2 * n], A_LO, A_HI)
    Z = np.mod(v[2 * n:3 * n], 360.0)
    E = [np.clip(v[(3 + j) * n:(4 + j) * n], E_LO[j], E_HI[j])
         for j in range(len(EXTRA))]
    s = np.clip(v[N_BLOCK * n:], SHARED_LO, SHARED_HI)
    out = []
    for i in range(n):
        d = {"leafLength": float(L[i]), "leafAngle": float(A[i]),
             "leafAzimuthDeg": float(Z[i]), "leafWidth": float(s[0]),
             "leafTwist": float(s[1]),
             "waveLAmp": float(s[2]), "waveRAmp": float(s[2]),
             "waveLFreq": float(s[3]), "waveRFreq": float(s[3])}
        for j, k in enumerate(EXTRA):
            d[k] = float(E[j][i])
        out.append(d)
    return out


class FullObjective(Objective):
    def __init__(self, *a, n_leaf: int, **kw):
        super().__init__(*a, **kw)
        self.n_leaf = n_leaf

    def __call__(self, v: np.ndarray) -> float:
        from scipy.spatial import cKDTree

        from .r14_reconstruct import canonical, yaw
        from .r4_hullcarve import carve, silhouettes
        v = np.asarray(v, float)
        leaves = unpack(v, self.n_leaf)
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
            self.best = (best, v.copy())
        return float(best)


def staged(ob: FullObjective, v0: np.ndarray, n: int, budget: int) -> np.ndarray:
    blocks = [slice(i * n, (i + 1) * n) for i in range(N_BLOCK)]
    blocks.append(slice(N_BLOCK * n, N_BLOCK * n + 4))
    v = v0.copy()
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
    ap.add_argument("--r15", default="reports/r15_fit.json")
    ap.add_argument("--r16", default="reports/r16_perleaf.json")
    ap.add_argument("--ckpt", default="checkpoints/frozen_seed0.pt")
    ap.add_argument("--template", default="data/ProcMaize_cal/archive/ProcMaize_20000.xml")
    ap.add_argument("--budget", type=int, default=2200)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_ff_tmp")
    ap.add_argument("--out", default="reports/r17_fullfit.json")
    a = ap.parse_args()

    from .maize_api import get_maize

    prev = {r["plant"]: r for r in json.loads(Path(a.r15).read_text())["rows"]}
    p16 = {r["plant"]: r for r in json.loads(Path(a.r16).read_text())["rows"]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = BlindLeafModel(use_attn=False, hard_pool=False).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    template = ET.parse(a.template)
    proto = template.getroot().find("Tiller/leaves/leaf").attrib
    defaults = {k: float(proto[k]) for k in EXTRA}
    d0 = float(proto["distance"])
    maize = get_maize()()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    angles = pick_angles(a.views)
    print(f"template defaults: " +
          "  ".join(f"{k}={defaults[k]:.3f}" for k in EXTRA))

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
        start = glob if r0["fit_mm"] <= r0["model_mm"] else pred
        n = len(start)
        ob = FullObjective(ref, maize, template, tmp, str(k), h, angles, d0,
                           n_leaf=n)
        v = staged(ob, pack(start, defaults), n, a.budget)

        leaves = unpack(v, n)
        mesh, _ = fit_height(maize, template, tmp / f"o{k}.xml", tmp / f"o{k}.obj",
                             leaves, h, d0)
        fine = compare(ref, to_hull(mesh, angles, seed=k, full=True))
        prior_floor = min(r0["fit_mm"], r0["model_mm"],
                          p16.get(s.plant, {}).get("after_mm", 1e9))
        rows.append({"plant": s.plant, "genotype": s.genotype, "height_m": h,
                     "n_leaf": n, "floor_before_mm": prior_floor,
                     "full_mm": fine["chamfer_mm"],
                     "model_mm": r0["model_mm"],
                     "complete": fine["completeness_10mm"],
                     "theta": v.tolist(), "n_eval": ob.n_eval})
        print(f"  {k:2d} {s.genotype:8s} h={h:.2f} n={n:2d} dim={N_BLOCK*n+4:3d}  "
              f"floor {prior_floor:6.1f} -> {fine['chamfer_mm']:6.1f} mm   "
              f"(model {r0['model_mm']:.1f})  {ob.n_eval} evals", flush=True)

    if not rows:
        return
    b = np.array([r["floor_before_mm"] for r in rows])
    f = np.array([r["full_mm"] for r in rows])
    mo = np.array([r["model_mm"] for r in rows])
    floor = np.minimum(b, f)
    PRIOR = 64.6
    print(f"\n{'':30s}{'median':>10s}{'mean':>10s}")
    print(f"{'floor, 3 per-leaf (R16)':30s}{np.median(b):10.1f}{b.mean():10.1f}")
    print(f"{'floor, 6 per-leaf (R17)':30s}{np.median(floor):10.1f}{floor.mean():10.1f}")
    print(f"{'model':30s}{np.median(mo):10.1f}{mo.mean():10.1f}")
    print(f"{'prior':30s}{PRIOR:10.1f}")
    print(f"\nthe 3 new parameters improved {int((f < b).sum())}/{len(f)} plants")
    g = (PRIOR - np.median(mo)) / max(PRIOR - np.median(floor), 1e-9)
    print(f"headroom closed by the model: {100*g:.0f}%")
    print(f"generator-irreducible share of {PRIOR:.1f} mm: "
          f"{100*np.median(floor)/PRIOR:.0f}%")

    Path(a.out).write_text(json.dumps(
        {"n": len(rows), "prior_mm": PRIOR,
         "floor_r16_median": float(np.median(b)),
         "floor_r17_median": float(np.median(floor)),
         "model_median": float(np.median(mo)),
         "headroom_closed": float(g), "extra_params": list(EXTRA),
         "rows": rows}, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
