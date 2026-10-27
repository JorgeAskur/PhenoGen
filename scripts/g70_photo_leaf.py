"""G70: each real leaf's full side profile at the end of growth, from the photos.

The reconstruction cannot see a hanging blade end (the carved voxels lose it), so the leaves the generator draws are
short and flat, with hang patched on (the user, 2026-10-23: "the drops in the leaves still dont look too real"; chose
option B: learn the leaf shape from the photos, each genotype's look at the end as the reference). The rig's per-leaf
skeleton overlays (optim_skeleton_<view>.png: one colour per leaf, the stem black, pixel-aligned with the photo; 3,679
of 4,171 scans) name each leaf in each of the 10 views; the skeleton stops where the blade turns down, and the photo
shows the rest (g68_photo_tips.tip_below follows it).

Per leaf (colour) and view: the path along its skeleton from the pixel nearest the stem to its free end (geodesic over
the skeleton, small gaps bridged), then down the hanging tip in the photo; in cm relative to where it meets the stem
(x outward, z up; the pot rim's px per cm, perspective ignored). Every view is kept; the main entry is the view with the
longest skeleton path (the most complete trace).

    python scripts/g70_photo_leaf.py [PLANT ...] [--scans 1] [--out reports/g70_photo_leaves.json]
    python scripts/g70_photo_leaf.py --debug SCAN OUT.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation
from skimage.graph import MCP_Geometric

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from facility_growth_gif import RAW  # noqa: E402
from g62_best_view import VIEWS  # noqa: E402
from g68_photo_tips import RIG, RIM, leaves, plant_mask, tip_below  # noqa: E402

PX_PER_CM = 493. / 21.
BRIDGE = 12                                     # px: skeleton gaps bridged when walking along a leaf
STEP_CM = 1.                                    # path resampled every STEP_CM
MIN_CM = 10.                                    # shorter skeleton paths are left out


def resample(p: np.ndarray, step: float) -> np.ndarray:
    d = np.r_[0., np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < step:
        return p
    s = np.arange(0., d[-1], step)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1)


def leaf_path(leaf: np.ndarray, stem: np.ndarray) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Pixel path (row, col) along the leaf's skeleton from the pixel nearest the stem to the farthest along it."""
    ys, xs = np.where(leaf)
    if len(ys) < 50:
        return None
    sy, sx = np.where(stem)
    d = (np.min(np.abs(xs[:, None] - sx[None, ::25]) + np.abs(ys[:, None] - sy[None, ::25]), axis=1)
         if len(sy) else np.abs(xs - np.median(xs)))
    y0, x0 = ys.min() - BRIDGE, xs.min() - BRIDGE
    sub = np.zeros((ys.max() - y0 + BRIDGE + 1, xs.max() - x0 + BRIDGE + 1), bool)
    sub[ys - y0, xs - x0] = True
    walk = binary_dilation(sub, iterations=BRIDGE)
    cost = np.where(walk, 1., np.inf)
    cost[sub] = .5                                       # keep to the drawn line where there is one
    m = MCP_Geometric(cost)
    start = (int(ys[np.argmin(d)] - y0), int(xs[np.argmin(d)] - x0))
    acc, _ = m.find_costs([start])
    acc = np.where(sub & np.isfinite(acc), acc, -1.)
    end = np.unravel_index(int(np.argmax(acc)), acc.shape)
    path = np.array(m.traceback(end), float) + [y0, x0]
    return path, (int(end[0] + y0), int(end[1] + x0))


def scan_leaves(scan: str, view: str) -> list[dict]:
    f_sk, f_ph = RIG / scan / f"optim_skeleton_{view}.png", RAW / scan / f"{view}.png"
    if not (f_sk.exists() and f_ph.exists()):
        return []
    sk = np.asarray(Image.open(f_sk).convert("RGB"))
    ys, xs = np.where(sk.min(2) < 250)
    if len(ys) < 100:
        return []
    H, W = sk.shape[:2]
    y0, y1 = max(0, ys.min() - 50), int(H * RIM)
    x0, x1 = max(0, xs.min() - 400), min(W, xs.max() + 400)
    mask = plant_mask(np.asarray(Image.open(f_ph).convert("RGB")).astype(np.int16))[y0:y1, x0:x1]
    sk = sk[y0:y1, x0:x1]
    stem, lv = leaves(sk)
    code = (sk[..., 0].astype(np.int32) << 16) | (sk[..., 1].astype(np.int32) << 8) | sk[..., 2]
    allsk = binary_dilation(stem | np.any(np.stack(lv), 0), iterations=4) if lv else stem
    sx = np.median(np.where(stem)[1]) if stem.any() else (x1 - x0) / 2
    out = []
    for leaf in lv:
        r = leaf_path(leaf, stem)
        if r is None:
            continue
        path, end = r
        own = binary_dilation(leaf, iterations=4)
        _, tip = tip_below(mask, allsk & ~own, end, own)
        full = np.vstack([path, np.array(tip, float)]) if tip else path
        n_skel = len(path)
        jy, jx = full[0]
        side = 1. if np.mean(full[:, 1]) >= jx else -1.
        p = np.stack([(full[:, 1] - jx) * side, -(full[:, 0] - jy)], 1) / PX_PER_CM       # x outward, z up (cm)
        skel_cm = float(np.sum(np.hypot(*np.diff(p[:n_skel], axis=0).T)))
        if skel_cm < MIN_CM:
            continue
        p = resample(p, STEP_CM)
        out.append({"colour": int(code[leaf][0]), "junction_cm": float((y1 - y0 - jy) / PX_PER_CM),   # above the rim
                    "stem_offset_cm": float((jx - sx) / PX_PER_CM), "skel_cm": skel_cm,
                    "length_cm": float(np.sum(np.hypot(*np.diff(p, axis=0).T))),
                    "reach_cm": float(p[:, 0].max()), "path": np.round(p, 2).tolist(),
                    "px": [[float(v + y0), float(u + x0)] for v, u in full[::10]]})
    return out


def plant_leaves(scan: str) -> list[dict]:
    """Each leaf (colour): every view it is traced in ("views"), and as its main entry the view with the longest
    skeleton path (choosing the view that reached farthest sideways often took a view where the leaf is cut short
    by occlusion: B73-1's ranks 4-5 traced 31 cm against 49-74 cm reconstructed)."""
    by: dict = {}
    for v in VIEWS:
        for r in scan_leaves(scan, v):
            by.setdefault(r["colour"], []).append({**r, "view": v})
    rows = []
    for c, vs in by.items():
        main = max(vs, key=lambda r: r["skel_cm"])
        rows.append({**main, "views": [{k: x[k] for k in ("view", "skel_cm", "length_cm", "reach_cm", "junction_cm", "path")}
                                       for x in vs]})
    rows = sorted(rows, key=lambda r: -float(np.median([x["junction_cm"] for x in r["views"]])))
    for k, r in enumerate(rows):
        r["rank_top"] = k + 1                            # among the coloured (mature) leaves, from the top
    return rows


def debug(scan: str, out: Path) -> None:
    rows = plant_leaves(scan)
    tiles = []
    for v in sorted({r["view"] for r in rows}):
        im = Image.open(RAW / scan / f"{v}.png").convert("RGB")
        dr = ImageDraw.Draw(im)
        for r in rows:
            if r["view"] == v:
                pts = [(u, y) for y, u in r["px"]]
                dr.line(pts, fill=(255, 0, 255), width=14)
                dr.text(pts[-1], f"{r['rank_top']}", fill=(255, 0, 0))
        im.thumbnail((700, 1050))
        tiles.append(np.asarray(im))
    Image.fromarray(np.hstack(tiles)).save(out)
    for r in rows:
        print(r["rank_top"], r["view"], f"junction {r['junction_cm']:.0f} length {r['length_cm']:.0f} (skeleton {r['skel_cm']:.0f}) reach {r['reach_cm']:.0f} cm")


def main() -> None:
    if "--debug" in sys.argv:
        i = sys.argv.index("--debug")
        return debug(sys.argv[i + 1], Path(sys.argv[i + 2]))
    ap = argparse.ArgumentParser()
    ap.add_argument("plants", nargs="*")
    ap.add_argument("--scans", type=int, default=1, help="the last N scans of the generator's window")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "g70_photo_leaves.json")
    a = ap.parse_args()
    from phenoparse import g23_growth_fit as g23
    plants = a.plants or sorted(f.stem.replace("g21_consolidated_", "") for f in (ROOT / "reports").glob("g21_consolidated_85-*.json")
                                if "_v" not in f.stem and not f.stem.endswith("-4"))
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for p in plants:
        if p in out:
            continue
        rep = json.loads((ROOT / "reports" / f"g21_consolidated_{p}.json").read_text())
        names = list(rep["raw"])
        t0 = rep["raw"][names[0]]["day"]
        n = len(g23.plant_scans(p))
        rows = []
        for name in names[:n][-a.scans:]:
            rows += [{"day": rep["raw"][name]["day"] - t0, "scan": name, **r} for r in plant_leaves(name)]
        for r in rows:
            r.pop("px", None)
        out[p] = rows
        a.out.write_text(json.dumps(out))
        print(p, len(rows), "leaves", flush=True)


if __name__ == "__main__":
    main()
