"""R25: does the v2 model actually place leaves better on real scans?

Two changes are under test, both from R22's displacement decomposition:

  canopy curve   leafLengthScaleCurve top 0.417 -> 0.95, mean leaf length held
                 fixed, so only the SHAPE of the canopy profile moves. Aimed at
                 the radial term (61% of squared displacement, systematically
                 -40 to -57 mm inward).
  insertion      the model now predicts insertionHeight (R^2 0.994 in-domain) and
                 the reconstruction writes PER-LEAF `distance` instead of one
                 value for the whole plant. Aimed at the vertical term (25%, and
                 growing with height, the accumulation signature).

Three conditions, same plants, same metric as R14:

  frozen         the original model, uniform internodes      (50.5 mm reference)
  v2-uniform     v2 model, uniform internodes                isolates the curve
  v2-perleaf     v2 model, predicted per-leaf internodes     adds insertion height

The radius profile is reported alongside, because that is the quantity the curve
change was supposed to move: fitted r90 was 0.59 of real in the top band.
"""
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import AZ_COLS, MAX_LEAVES, blind_model_from_config
from .precompute import MEAN, SIGMA
from .r14_reconstruct import compare, regenerate, to_hull, write_descriptor
from .r21_residual import align, radius
from .r2_smoke import prepare
from .realdata import load_mesh, sessions, to_training_frame

PRED = [(0, "leafLength"), (1, "leafWidth"), (2, "leafAngle"),
        (3, "leafTwist"), (6, "waveLAmp"), (7, "waveLFreq")]


@torch.no_grad()
def predict(model, pts, dev, n_param: int):
    o = model(torch.from_numpy(pts).unsqueeze(0).to(dev))
    p = o["param"][0].cpu().numpy()
    n = int(np.clip(o["count"][0].argmax().item(), 1, MAX_LEAVES))
    leaves, ins = [], []
    for i in range(n):
        d = {nm: float(p[i, ci] * SIGMA[nm] + MEAN[nm]) for ci, nm in PRED}
        if getattr(model, "twist_prior", None) is not None:
            d["leafTwist"] = float(model.twist_prior)
        az = p[i, AZ_COLS]
        d["leafAzimuthDeg"] = float(np.degrees(np.arctan2(az[0], az[1])) % 360.0)
        d["waveRAmp"], d["waveRFreq"] = d["waveLAmp"], d["waveLFreq"]
        d["leafLength"] = max(d["leafLength"], 0.02)
        d["leafWidth"] = max(d["leafWidth"], 0.005)
        leaves.append(d)
        if n_param > 8:
            ins.append(float(p[i, 8] * SIGMA["insertionHeight"]
                             + MEAN["insertionHeight"]))
    return leaves, np.array(ins) if ins else None


def spacings(ins: np.ndarray) -> np.ndarray:
    """Predicted insertion heights -> per-leaf internode spacing.

    Sorted first: the model emits leaves in canonical height order, but nothing
    forces its predictions to be monotone, and a negative internode makes the
    generator place a leaf below its predecessor.
    """
    v = np.sort(np.asarray(ins, float))
    return np.maximum(np.diff(np.concatenate([[0.0], v])), 0.005)


def build(maize, template, xml: Path, obj: Path, leaves, dist, target_h: float,
          iters: int = 2):
    """Regenerate, scaling internodes so total plant height matches the scan."""
    d = np.asarray(dist, float).copy()
    mesh = None
    for _ in range(iters):
        lv = copy.deepcopy(leaves)
        if d.size > 1:
            for e, v in zip(lv, d):
                e["distance"] = float(v)          # overrides the scalar below
        write_descriptor(template, xml, lv, float(d.mean()))
        mesh = regenerate(maize, xml, obj)
        h = float(mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min())
        if h <= 1e-6:
            break
        d *= float(np.clip(target_h / h, 0.4, 2.5))
    return mesh


def r90_profile(ref_c, gen_c):
    H = float(ref_c[:, 1].max())
    rr, rg = radius(ref_c), radius(gen_c)
    out = {}
    for name, lo, hi in [("0-15%", 0, .15), ("15-40%", .15, .40),
                         ("40-70%", .40, .70), ("70-100%", .70, 1.01)]:
        a = (ref_c[:, 1] >= lo * H) & (ref_c[:, 1] < hi * H)
        g = (gen_c[:, 1] >= lo * H) & (gen_c[:, 1] < hi * H)
        if a.sum() > 200 and g.sum() > 200:
            out[name] = [float(np.percentile(rr[a], 90)),
                         float(np.percentile(rg[g], 90))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", required=True)
    ap.add_argument("--v2-ckpt", default="checkpoints/v2_seed0.pt")
    ap.add_argument("--template", default="data/ProcMaize_v2/archive/ProcMaize_20000.xml")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_pe_tmp")
    ap.add_argument("--out", default="reports/r25_place_eval.json")
    ap.add_argument("--twist-policy", choices=("auto", "predicted", "prior"), default="auto")
    ap.add_argument("--twist-prior", type=float, default=MEAN["leafTwist"])
    a = ap.parse_args()

    from .maize_api import get_maize

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.v2_ckpt, map_location=dev, weights_only=False)
    n_param = ck["state_dict"]["out.weight"].shape[0]
    model = blind_model_from_config(ck.get("config", {})).to(dev)
    model.load_state_dict(ck["state_dict"])
    if a.twist_policy == "prior" or (a.twist_policy == "auto" and
                                     ck.get("config", {}).get("drop_twist", False)):
        model.twist_prior = a.twist_prior
    model.eval()
    print(f"v2 model: {a.v2_ckpt}  ({n_param} output params)")

    template = ET.parse(a.template)
    d0 = float(template.getroot().find("Tiller/leaves/leaf").attrib["distance"])
    maize = get_maize()()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    angles = pick_angles(a.views)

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
        leaves, ins = predict(model, inp, dev, n_param)
        row = {"plant": s.plant, "genotype": s.genotype, "height_m": h,
               "n_leaf": len(leaves)}
        for tag, dist in (("v2_uniform", np.array([d0])),
                          ("v2_perleaf", spacings(ins) if ins is not None
                           else np.array([d0]))):
            mesh = build(maize, template, tmp / f"{tag}{k}.xml",
                         tmp / f"{tag}{k}.obj", leaves, dist, h)
            if mesh is None or len(mesh.faces) < 10:
                continue
            gen = to_hull(mesh, angles, seed=k, full=True)
            if len(gen) < 200:
                continue
            r = compare(ref, gen)
            ref_c, gen_c, _ = align(ref, gen)
            row[tag] = {"chamfer_mm": r["chamfer_mm"],
                        "completeness_10mm": r["completeness_10mm"],
                        "r90": r90_profile(ref_c, gen_c)}
        if "v2_uniform" in row:
            rows.append(row)
            u = row["v2_uniform"]["chamfer_mm"]
            pl = row.get("v2_perleaf", {}).get("chamfer_mm", float("nan"))
            print(f"  {k:2d} {s.genotype:8s} h={h:.2f} n={len(leaves):2d}  "
                  f"uniform {u:6.1f}  per-leaf {pl:6.1f} mm", flush=True)

    if not rows:
        return
    print(f"\n{'condition':16s}{'chamfer mm':>13s}{'completeness':>15s}")
    print(f"{'frozen (R14)':16s}{50.5:13.1f}{0.104:15.3f}")
    for tag in ("v2_uniform", "v2_perleaf"):
        v = [r[tag] for r in rows if tag in r]
        if v:
            print(f"{tag:16s}{np.median([x['chamfer_mm'] for x in v]):13.1f}"
                  f"{np.median([x['completeness_10mm'] for x in v]):15.3f}")

    print(f"\nr90 ratio (fitted / real) by height band")
    print(f"{'band':12s}{'v2 uniform':>13s}{'v2 per-leaf':>14s}{'was (R22)':>12s}")
    WAS = {"0-15%": 0.88, "15-40%": 0.71, "40-70%": 0.81, "70-100%": 0.59}
    for b in ("0-15%", "15-40%", "40-70%", "70-100%"):
        cells = []
        for tag in ("v2_uniform", "v2_perleaf"):
            v = [r[tag]["r90"][b] for r in rows if tag in r and b in r[tag]["r90"]]
            cells.append(np.mean([x[1] for x in v]) / np.mean([x[0] for x in v])
                         if v else float("nan"))
        print(f"{b:12s}{cells[0]:13.2f}{cells[1]:14.2f}{WAS[b]:12.2f}")

    Path(a.out).write_text(json.dumps({"n": len(rows), "rows": rows}, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
