"""R2: run the frozen model on real hull scans and see what comes out.

There is no ground-truth descriptor for a real plant, so this cannot report R^2.
What it CAN do is ask whether the outputs are even physically sane, and it uses
three signals that need no labels:

  1. range      -- do predictions land inside the training distribution, or has
                   the model been pushed off the end of what it ever saw?
  2. growth     -- each plant is scanned ~52 times over a season, so leafLength
                   and leafCount must INCREASE. A model producing noise cannot
                   fake a monotone trend across 52 timepoints.
  3. genotype   -- 20 inbred lines, 4 reps each. If predictions carry real
                   signal, between-genotype variance exceeds within-genotype.

Domain matching matters and is done deliberately: the model was trained on
PARTIAL clouds (surface visible from 3 turntable angles), so the real hull is
put through the identical visibility pass rather than fed as a closed surface.
Skipping that would compare a full 360-degree hull against 3-view training data
and blame the result on the modality.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .g11_multiview import visible_from
from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import AZ_COLS, MAX_LEAVES, blind_model_from_config
from .precompute import MEAN, N_POINTS, PARAMS, SIGMA
from .realdata import load_mesh, sessions, to_training_frame

VOXEL = 0.001
SAMPLES_PER_M2 = 900_000


def prepare(mesh, angles, seed: int, n_points: int = N_POINTS,
            stem_band: float = 0.2, crop_base: float = 0.0) -> np.ndarray | None:
    """Real hull -> the exact tensor precompute.py would have produced."""
    tri = mesh.vertices[mesh.faces]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    if area <= 0:
        return None
    n = int(np.clip(area * SAMPLES_PER_M2, 50_000, 600_000))
    pts = sample_surface(mesh, n, seed=seed)

    # R8 showed a pot-shaped structure at the base is what drives leafWidth
    # +42 mm and collapses segmentation to 0.15. Real scans contain one. Cutting
    # the bottom band is the cheapest possible fix and needs no retraining.
    if crop_base > 0:
        y0 = pts[:, 1].min()
        keep = pts[:, 1] >= y0 + crop_base
        if keep.sum() > n_points // 4:
            pts = pts[keep]

    seen = np.zeros(len(pts), bool)
    for a in angles:
        seen |= visible_from(pts, a)
    pts = pts[seen]
    if len(pts) < n_points // 4:
        return None

    key = np.floor(pts / VOXEL).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    pts = pts[np.sort(idx)]

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pts), n_points, replace=len(pts) < n_points)
    pts = pts[pick]

    # Training centred XZ on the labelled stem. There is no stem label here, so
    # the proxy is the median of the lowest band, which is stem and pot rather
    # than splayed canopy. Whole-cloud median (precompute's unlabelled fallback)
    # is biased by asymmetric leaf spread; --stem-band 1.0 reproduces it.
    y = pts[:, 1]
    lowest = pts[y <= y.min() + stem_band * (y.max() - y.min() + 1e-9)]
    base = lowest if len(lowest) > 20 else pts
    axis = np.median(base[:, [0, 2]], axis=0)
    pts = pts - np.array([axis[0], y.min(), axis[1]], dtype=pts.dtype)
    return pts.astype(np.float32)


@torch.no_grad()
def predict(model, pts: np.ndarray, dev) -> dict:
    o = model(torch.from_numpy(pts).unsqueeze(0).to(dev))
    p = o["param"][0].cpu().numpy()
    keep = o["exists"][0].cpu().numpy() > 0
    n_leaf = int(o["count"][0].argmax().item())
    out = {"n_leaf_head": n_leaf, "n_leaf_exists": int(keep.sum())}
    # score the slots the count head claims are real, in canonical (height) order
    k = max(n_leaf, 1)
    sl = slice(0, min(k, MAX_LEAVES))
    for ci, name in [(0, "leafLength"), (1, "leafWidth"), (2, "leafAngle"),
                     (3, "leafTwist"), (6, "waveLAmp"), (7, "waveLFreq")]:
        v = p[sl, ci] * SIGMA[name] + MEAN[name]
        out[name] = float(np.mean(v))
        out[name + "_sd"] = float(np.std(v))
    az = p[sl][:, AZ_COLS]
    out["leafAzimuthDeg"] = float(np.degrees(np.arctan2(az[:, 0], az[:, 1])).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", default="checkpoints/frozen_seed0.pt")
    ap.add_argument("--per-genotype", type=int, default=10,
                    help="timepoints per genotype, spread across the season")
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--stem-band", type=float, default=0.2)
    ap.add_argument("--crop-base", type=float, default=0.0,
                    help="metres of the plant base to discard (removes the pot)")
    ap.add_argument("--out", default="reports/r2_smoke.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = blind_model_from_config(ck.get("config", {})).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    v = ck.get("val_mean_r2")
    print(f"loaded {a.ckpt}"
          + (f" (val mean R2 {v:.4f})" if isinstance(v, float) else "")
          + (f" trained on {ck['trained_on']}" if "trained_on" in ck else ""))

    angles = pick_angles(a.views)
    ss = sessions(Path(a.root))

    # Every replicate, sampled evenly across its season. Using one plant per
    # genotype would confound genotype with individual 1:1 and make the
    # separability number meaningless -- with 4 reps, between-genotype variance
    # can actually be told apart from between-plant variance.
    by_plant = defaultdict(list)
    for s in ss:
        by_plant[s.plant].append(s)
    picks = []
    for plant in sorted(by_plant):
        chosen = sorted(by_plant[plant], key=lambda s: s.when)
        step = max(1, len(chosen) // a.per_genotype)
        picks += chosen[::step][:a.per_genotype]
    n_g = len({s.genotype for s in picks})
    print(f"{len(picks)} scans: {len(by_plant)} plants across {n_g} genotypes")

    rows = []
    for i, s in enumerate(picks):
        m = to_training_frame(load_mesh(s.path / "plant_mesh.obj"))
        h = float(m.vertices[:, 1].max())
        pts = prepare(m, angles, seed=i, stem_band=a.stem_band,
                      crop_base=a.crop_base)
        if pts is None:
            continue
        r = predict(model, pts, dev)
        r.update({"plant": s.plant, "genotype": s.genotype,
                  "date": s.when.date().isoformat(), "height_m": h,
                  "in_domain": h <= 0.83})
        rows.append(r)
        if i % 25 == 0:
            print(f"  {i}/{len(picks)}  {s.genotype:8s} h={h:.2f}m  "
                  f"len={r['leafLength']:.3f} wid={r['leafWidth']:.4f} "
                  f"n={r['n_leaf_head']}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"ckpt": a.ckpt, "views": a.views, "angles": angles,
         "stem_band": a.stem_band, "crop_base": a.crop_base,
         "rows": rows}, indent=2))
    print(f"\nwrote {a.out}  ({len(rows)} scans)")


if __name__ == "__main__":
    main()
