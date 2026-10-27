"""R14: analysis-by-synthesis -- does the generator rebuild the plant we scanned?

Every real-data number so far has been indirect: growth monotonicity, genotype
separability, anatomical plausibility. None of them measures what the project is
actually for, which is that a predicted descriptor regenerates the plant. That is
directly measurable and needs no labels:

    scan -> model -> descriptor -> Maize -> mesh -> hull @1.96mm -> compare

Two metrics, both in the scan's own units:
    chamfer   symmetric median point-to-point distance between the hulls
    IoU       occupied-voxel overlap on a shared 1.96 mm grid

Three references make the numbers mean something:
    oracle    the plant's TRUE descriptor, regenerated. This is the FLOOR -- it
              includes the tassel (the C API cannot build one) and any
              regeneration difference, so no model can beat it.
    prior     config means, ignoring the cloud entirely. The ceiling to beat.
    model     the prediction.

Alignment: both hulls are put base-at-zero and stem-centred, then yaw is searched
over a full turn. Azimuth conventions between the model's canonical frame and the
generator's are not guaranteed to agree, and leaving that unresolved would charge
the model for a convention mismatch rather than a modelling error.
"""
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .g12_viewsweep import pick_angles
from .geom import sample_surface
from .model import AZ_COLS, MAX_LEAVES, blind_model_from_config
from .precompute import MEAN, SIGMA, load_ply
from .r4_hullcarve import SAMPLES, carve, silhouettes
from .realdata import load_mesh, sessions, to_training_frame

VOXEL = 0.00196
PRED = [(0, "leafLength"), (1, "leafWidth"), (2, "leafAngle"),
        (3, "leafTwist"), (6, "waveLAmp"), (7, "waveLFreq")]


# ---------------------------------------------------------------- descriptors
def write_descriptor(template: ET.ElementTree, out: Path, leaves: list[dict],
                     distance: float, tassel: bool = False) -> None:
    """Template supplies the 19 parameters the model does not predict."""
    tree = copy.deepcopy(template)
    root = tree.getroot()
    tas = root.find("Tassel")
    if tas is not None:
        # the C API cannot build a tassel; leaving it enabled changes nothing in
        # the mesh but makes the descriptor claim something untrue
        tas.set("enabled", "1" if tassel else "0")
    holder = root.find("Tiller/leaves")
    proto = copy.deepcopy(holder.find("leaf"))
    for e in list(holder):
        holder.remove(e)
    for i, lf in enumerate(leaves):
        e = copy.deepcopy(proto)
        e.set("id", str(i))
        e.set("distance", f"{distance:.8f}")
        for k, v in lf.items():
            # strings are written verbatim: splinePoints and friends are ints and
            # a float rendering ("20.00000000") does not survive QueryIntAttribute
            e.set(k, v if isinstance(v, str) else f"{v:.8f}")
        holder.append(e)
    holder.set("number", str(len(leaves)))
    tree.write(out, encoding="UTF-8", xml_declaration=True)


def regenerate(maize, xml: Path, obj: Path):
    maize.load_xml(str(xml))
    maize.save_obj(str(obj))
    from .geom import load_obj
    return load_obj(obj)


def fit_height(maize, template, xml: Path, obj: Path, leaves, target_h: float,
               d0: float, iters: int = 2) -> tuple:
    """Internode spacing is not predicted, so it is measured from the scan.

    Plant height is directly observable in the cloud -- using it is fitting, not
    cheating -- and without it the reconstruction error would be dominated by a
    height mismatch that says nothing about descriptor quality.
    """
    d = d0
    mesh = None
    for _ in range(iters):
        write_descriptor(template, xml, leaves, d)
        mesh = regenerate(maize, xml, obj)
        h = float(mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min())
        if h <= 1e-6:
            break
        d *= float(np.clip(target_h / h, 0.4, 2.5))
    return mesh, d


# ---------------------------------------------------------------- geometry
def to_hull(mesh, angles, seed: int, full: bool = True) -> np.ndarray:
    """Carve to a hull. `full` keeps the whole hull; otherwise only the surface
    visible from `angles`, matching how the training clouds were captured."""
    pts = sample_surface(mesh, SAMPLES, seed=seed)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-3)
    masks, rad = silhouettes(pts, lo, span)
    out = carve(masks, lo, span, rad, VOXEL)
    if full or len(out) < 200:
        return out
    from .g11_multiview import visible_from
    seen = np.zeros(len(out), bool)
    for a in angles:
        seen |= visible_from(out, a)
    return out[seen] if seen.sum() > 200 else out


def regen_truth(idx: int, cal: Path, tmp: Path):
    """Rebuild a calibrated plant's true mesh, tassel included, via Maize.exe."""
    import shutil
    import subprocess

    from .g2_variance import MAIZE_EXE
    name = "small" if idx < 20000 else "mid" if idx < 40000 else "tall"
    cfg = Path("configs") / f"maize_{name}.xml"
    w = tmp / f"t{idx}"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    subprocess.run([MAIZE_EXE, "--headless", "--config", str(cfg),
                    "--output", str(w / "m"), "--count", "1",
                    "--seed-start", str(idx)], check=True, capture_output=True)
    f = w / f"m_{idx:04d}.obj"
    if not f.exists():
        shutil.rmtree(w, ignore_errors=True)
        return None
    from .geom import load_obj
    m = load_obj(f)
    shutil.rmtree(w, ignore_errors=True)
    return m


def canonical(p: np.ndarray) -> np.ndarray:
    """Base at y=0, XZ centred on the lower-stem median."""
    q = p.copy()
    q[:, 1] -= q[:, 1].min()
    low = q[q[:, 1] <= 0.2 * max(q[:, 1].max(), 1e-6)]
    c = np.median((low if len(low) > 20 else q)[:, [0, 2]], axis=0)
    q[:, 0] -= c[0]
    q[:, 2] -= c[1]
    return q


def yaw(p: np.ndarray, deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    q = p.copy()
    q[:, 0] = p[:, 0] * c + p[:, 2] * s
    q[:, 2] = -p[:, 0] * s + p[:, 2] * c
    return q


def compare(ref: np.ndarray, gen: np.ndarray, steps: int = 24,
            centre: bool = True) -> dict:
    """Symmetric median Chamfer and voxel IoU, minimised over yaw.

    ``centre=False`` skips ``canonical`` so a caller can supply its own frame
    (R308); the default is the locked metric.
    """
    if centre:
        ref = canonical(ref)
        gen = canonical(gen)

    # Two-stage search. Scoring every angle with the full symmetric distance
    # rebuilds a KD-tree of the generated hull 24 times over ~300k points, which
    # took >20 min per real plant. The angle only needs to be RANKED, so the
    # search runs one-directional on a subsample and the full symmetric metric is
    # computed once, at the winner.
    rng = np.random.default_rng(0)
    sub = lambda p, n: p[rng.choice(len(p), n, replace=False)] if len(p) > n else p
    rs, gs = sub(ref, 30_000), sub(gen, 12_000)
    ts = cKDTree(rs)
    scores = [(np.median(ts.query(yaw(gs, a), k=1)[0]), a)
              for a in np.linspace(0, 360, steps, endpoint=False)]
    ang = min(scores)[1]

    g = yaw(gen, ang)
    tr = cKDTree(ref)
    ch = 0.5 * (np.median(tr.query(g, k=1)[0])
                + np.median(cKDTree(g).query(ref, k=1)[0]))
    # Voxel IoU is the wrong metric here and was dropped: both hulls are thin
    # SHELLS, so a sub-voxel misalignment drives overlap to near zero even for a
    # perfect descriptor (the oracle scored 0.015). Completeness/accuracy at a
    # stated tolerance says what IoU was meant to say, and is readable.
    d1, _ = tr.query(g, k=1)                    # generated -> reference
    d2, _ = cKDTree(g).query(ref, k=1)          # reference -> generated
    return {"chamfer_mm": 1000 * float(ch), "yaw_deg": float(ang),
            "completeness_10mm": float((d2 < 0.010).mean()),
            "accuracy_10mm": float((d1 < 0.010).mean()),
            "n_ref": len(ref), "n_gen": len(g)}


# ---------------------------------------------------------------- prediction
@torch.no_grad()
def predict_leaves(model, pts: np.ndarray, dev) -> list[dict]:
    o = model(torch.from_numpy(pts).unsqueeze(0).to(dev))
    p = o["param"][0].cpu().numpy()
    n = int(np.clip(o["count"][0].argmax().item(), 1, MAX_LEAVES))
    out = []
    for i in range(n):
        d = {name: float(p[i, ci] * SIGMA[name] + MEAN[name]) for ci, name in PRED}
        if getattr(model, "twist_prior", None) is not None:
            d["leafTwist"] = float(model.twist_prior)
        az = p[i, AZ_COLS]
        d["leafAzimuthDeg"] = float(np.degrees(np.arctan2(az[0], az[1])) % 360.0)
        d["waveRAmp"] = d["waveLAmp"]
        d["waveRFreq"] = d["waveLFreq"]
        d["leafLength"] = max(d["leafLength"], 0.02)
        d["leafWidth"] = max(d["leafWidth"], 0.005)
        out.append(d)
    return out


# The 7 parameters the model predicts, plus the two right-side wave duplicates.
ORACLE_7 = ("leafLength", "leafWidth", "leafAngle", "leafTwist",
            "leafAzimuthDeg", "waveLAmp", "waveLFreq", "waveRAmp", "waveRFreq")


def oracle_leaves(xml: Path, full: bool = False) -> list[dict]:
    """Ground-truth leaves from a descriptor.

    `full=False` takes ONLY the 9 attributes above and leaves the other 17 at
    template values. That is not a true oracle -- it is "true where the model
    predicts, prior elsewhere" -- and using it as the floor understates what a
    correct descriptor achieves. `full=True` copies every attribute verbatim,
    which is the real floor of this harness.
    """
    root = ET.parse(xml).getroot()
    out = []
    for lf in root.iter("leaf"):
        a = lf.attrib
        if full:
            out.append({k: v for k, v in a.items() if k != "id"})
        else:
            out.append({k: float(a[k]) for k in ORACLE_7})
    return out


def prior_leaves(template: ET.ElementTree, n: int) -> list[dict]:
    """Config means, ignoring the cloud: what a model that never looks achieves."""
    lf = template.getroot().find("Tiller/leaves/leaf").attrib
    base = {k: float(lf[k]) for k in
            ("leafLength", "leafWidth", "leafAngle", "leafTwist",
             "waveLAmp", "waveLFreq", "waveRAmp", "waveRFreq")}
    return [dict(base, leafAzimuthDeg=(180.0 * i) % 360.0) for i in range(n)]


# ---------------------------------------------------------------- driver
def run_one(kind, ref_hull, model_input, target_h, gt_xml, template, maize,
            model, dev, tmp: Path, idx: int, angles) -> dict:
    xml, obj = tmp / f"d_{idx}.xml", tmp / f"d_{idx}.obj"
    if kind in ("oracle", "oracle_full"):
        leaves = oracle_leaves(gt_xml, full=(kind == "oracle_full"))
    elif kind == "prior":
        leaves = prior_leaves(template, 10)
    else:
        leaves = predict_leaves(model, model_input, dev)
    d0 = float(template.getroot().find("Tiller/leaves/leaf").attrib["distance"])
    mesh, _ = fit_height(maize, template, xml, obj, leaves, target_h, d0)
    if mesh is None or len(mesh.faces) < 10:
        return None
    gen = to_hull(mesh, angles, seed=idx, full=True)
    if len(gen) < 200:
        return None
    r = compare(ref_hull, gen)
    r["n_leaf"] = len(leaves)
    xml.unlink(missing_ok=True)
    obj.unlink(missing_ok=True)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "real"], required=True)
    ap.add_argument("--kinds", nargs="+", default=["oracle", "prior", "model"],
                    help="oracle = true values for the 7 predicted params only; "
                         "oracle_full = every attribute copied from ground truth")
    ap.add_argument("--ckpt", default="checkpoints/frozen_seed0.pt")
    ap.add_argument("--cal-dir", default="data/ProcMaize_cal")
    ap.add_argument("--real-root", default=None)
    ap.add_argument("--template", default="data/ProcMaize_cal/archive/ProcMaize_20000.xml")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--tmp", default="_recon_tmp")
    ap.add_argument("--out", default="reports/r14_reconstruct.json")
    a = ap.parse_args()

    from .maize_api import get_maize
    from .r2_smoke import prepare

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    if "model" in a.kinds:
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        model = blind_model_from_config(ck.get("config", {})).to(dev)
        model.load_state_dict(ck["state_dict"])
        if ck.get("config", {}).get("drop_twist", False):
            model.twist_prior = MEAN["leafTwist"]
        model.eval()
        print(f"model: {a.ckpt}")
    template = ET.parse(a.template)
    maize = get_maize()()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    angles = pick_angles(a.views)

    # ---- assemble the evaluation set -----------------------------------
    items = []
    if a.source == "synthetic":
        cal = Path(a.cal_dir)
        for f in sorted((cal / "clouds").glob("ProcMaize_*.ply"))[::7][:a.n]:
            i = int(f.stem.split("_")[1])
            gt = cal / "archive" / f"ProcMaize_{i:04d}.xml"
            if not gt.exists():
                continue
            partial = load_ply(f).astype(np.float64)
            # The shipped cloud is 3-view PARTIAL; the generated hull is full, so
            # comparing them charges every condition for the missing views.
            # Regenerate the true mesh (deterministic from config+seed, with
            # tassel) and carve a full hull as the reference instead.
            gm = regen_truth(i, cal, tmp)
            if gm is None:
                continue
            ref = to_hull(gm, angles, seed=i, full=True)
            items.append({"id": i, "ref": ref, "gt": gt,
                          "h": float(partial[:, 1].max() - partial[:, 1].min()),
                          "inp": canonical(partial[np.random.default_rng(i).choice(
                              len(partial), 8192,
                              replace=len(partial) < 8192)]).astype(np.float32)})
    else:
        ss = sessions(Path(a.real_root))
        from collections import defaultdict
        by = defaultdict(list)
        for s in ss:
            by[s.plant].append(s)
        picks = []
        for p in sorted(by):
            picks += sorted(by[p], key=lambda x: x.when)[-2:]
        for k, s in enumerate(picks[::max(1, len(picks) // a.n)][:a.n]):
            m = to_training_frame(load_mesh(s.path / "plant_mesh.obj"))
            h = float(m.vertices[:, 1].max())
            if h < 0.35:
                continue
            inp = prepare(m, angles, seed=k)
            if inp is None:
                continue
            items.append({"id": k, "ref": sample_surface(m, 150_000, seed=1),
                          "gt": None, "h": h, "inp": inp,
                          "plant": s.plant, "genotype": s.genotype})
    print(f"{len(items)} plants ({a.source})")

    # model input for synthetic comes from the same cloud, prepared identically
    res = {k: [] for k in a.kinds}
    for n, it in enumerate(items):
        inp = it["inp"]
        if inp is None and model is not None:
            from .r2_smoke import N_POINTS
            p = it["ref"].astype(np.float32)
            rng = np.random.default_rng(it["id"])
            sel = rng.choice(len(p), N_POINTS, replace=len(p) < N_POINTS)
            inp = canonical(p[sel]).astype(np.float32)
        for kind in a.kinds:
            if kind.startswith("oracle") and it["gt"] is None:
                continue
            try:
                r = run_one(kind, it["ref"], inp, it["h"], it["gt"], template,
                            maize, model, dev, tmp, it["id"], angles)
            except Exception as e:
                print(f"  {it['id']} {kind}: {type(e).__name__}: {e}")
                continue
            if r:
                r["id"] = it["id"]
                res[kind].append(r)
        if n % 10 == 0:
            print(f"  {n}/{len(items)}", flush=True)

    print(f"\n{'condition':10s}{'n':>5s}{'chamfer mm':>13s}{'complete':>11s}{'accurate':>11s}{'leaves':>8s}")
    summary = {}
    for k in a.kinds:
        v = res[k]
        if not v:
            continue
        ch = np.array([x["chamfer_mm"] for x in v])
        co = np.array([x["completeness_10mm"] for x in v])
        ac = np.array([x["accuracy_10mm"] for x in v])
        nl = np.array([x["n_leaf"] for x in v])
        summary[k] = {"n": len(v), "chamfer_mm_median": float(np.median(ch)),
                      "chamfer_mm_mean": float(ch.mean()),
                      "completeness_10mm": float(np.median(co)),
                      "accuracy_10mm": float(np.median(ac)),
                      "n_leaf_median": float(np.median(nl))}
        print(f"{k:10s}{len(v):5d}{np.median(ch):13.1f}{np.median(co):11.3f}"
              f"{np.median(ac):11.3f}{np.median(nl):8.1f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"source": a.source, "ckpt": a.ckpt, "summary": summary,
         "per_plant": res}, indent=2))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
