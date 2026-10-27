"""G68: how much of each leaf's hanging tip the rig's skeleton (and so the reconstruction) misses, from the photos.

Laid over the photo it was fitted to (optim_skeleton_<view>.png: each leaf in its own colour, the stem black, the same
pixels as the photo), the skeleton of a hanging leaf stops where the blade turns down (CML247, R227 at day 26: on
nearly every mature leaf; the carved voxels lose the thin vertical tip). Per skeleton leaf, from its free end (the
pixel farthest along the leaf from where it meets the stem), the plant pixels are followed downward in a narrow window
that tracks the blade, until the blade ends or meets another leaf's skeleton: the vertical run is the missing tip
(cm at the pot rim's scale; a hanging tip is seen side-on, so its length is not foreshortened). Best face-on view,
every EVERY-th scan from FROM_DAY, one image at a time (full size; memory).

    python scripts/g68_photo_tips.py [PLANT ...] [--from-day 14] [--every 3] [--out reports/g68_photo_tips.json]
    python scripts/g68_photo_tips.py --debug SCAN VIEW OUT.png
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from facility_growth_gif import RAW  # noqa: E402
from g62_best_view import best  # noqa: E402

RIG = Path(r"C:\Users\csuser\Downloads\20GENOTYPESGIC_voxel&skeletons\20GENOTYPESGIC_voxel&skeletons")
PX_PER_CM = 493. / 21.
RIM = .843
BRIDGE = 30                                # px: gaps in a leaf's skeleton line joined when walking along it
OWN_CLEAR = 80                             # px below the end where the leaf's own skeleton may still be in the window
WINDOW, GAP, MAX_CM = 30, 15, 70.          # half window (px), rows without blade that end it, cap


def plant_mask(a: np.ndarray) -> np.ndarray:
    m = (a.mean(2) < 130) & (a[..., 1] - np.maximum(a[..., 0], a[..., 2]) > 2)
    h, w = m.shape
    m[int(h * RIM):] = False
    m[:, :int(w * .08)] = False                      # wider than g64's .2-.86: hanging tips reach past the pillars
    m[:, int(w * .95):] = False                      # (grey, not green: the green test leaves them out)
    return m


def leaves(sk: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """The stem's pixels and each leaf's pixels (one colour per organ; black = stem)."""
    code = (sk[..., 0].astype(np.int32) << 16) | (sk[..., 1].astype(np.int32) << 8) | sk[..., 2]
    cols, counts = np.unique(code, return_counts=True)
    stem = code == 0
    return stem, [code == c for c, k in zip(cols, counts) if k >= 300 and c not in (0, 0xFFFFFF)]


def free_end(leaf: np.ndarray, stem: np.ndarray) -> tuple[int, int] | None:
    """The leaf pixel farthest along the leaf (breadth-first over its pixels, joined across small gaps) from the
    pixel nearest the stem."""
    ys, xs = np.where(leaf)
    if len(ys) < 50:
        return None
    sy, sx = np.where(stem)
    if len(sy):
        d = np.min(np.abs(xs[:, None] - sx[None, ::25]) + np.abs(ys[:, None] - sy[None, ::25]), axis=1)
    else:
        d = np.abs(xs - np.median(xs))
    y0, x0, y1, x1 = ys.min(), xs.min(), ys.max(), xs.max()
    sub = binary_dilation(leaf[y0:y1 + 1, x0:x1 + 1], iterations=BRIDGE)
    start = (ys[np.argmin(d)] - y0, xs[np.argmin(d)] - x0)
    dist = np.full(sub.shape, -1, np.int32)
    dist[start] = 0
    q = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v, u = y + dy, x + dx
            if 0 <= v < sub.shape[0] and 0 <= u < sub.shape[1] and sub[v, u] and dist[v, u] < 0:
                dist[v, u] = dist[y, x] + 1
                q.append((v, u))
    own = leaf[y0:y1 + 1, x0:x1 + 1]
    dist[~own] = -1
    if (dist >= 0).sum() < .8 * own.sum():           # the skeleton line has a gap wider than the bridge: farthest pixel
        far = np.hypot(ys - ys[np.argmin(d)], xs - xs[np.argmin(d)])
        return int(ys[np.argmax(far)]), int(xs[np.argmax(far)])
    v, u = np.unravel_index(np.argmax(dist), dist.shape)
    return int(v + y0), int(u + x0)


def tip_below(mask: np.ndarray, others: np.ndarray, end: tuple[int, int], own: np.ndarray | None = None) -> tuple[float, list]:
    """Follow the blade down from END: per row, the plant pixels within WINDOW of the last centre; stops after GAP empty
    rows or on another leaf's skeleton. Returns the path length (cm) and the path."""
    y, x = end
    h, w = mask.shape
    path, empty, cx = [], 0, float(x)
    for v in range(y + 1, h):
        lo, hi = int(max(0, cx - WINDOW)), int(min(w, cx + WINDOW + 1))
        if others[v, lo:hi].any():
            break
        if own is not None and v > y + OWN_CLEAR and own[v, lo:hi].any():
            # back onto the leaf's own skeleton: the end was the top of an upright blade, not where a tip hangs off
            return 0., []
        xs = np.where(mask[v, lo:hi])[0]
        if len(xs) == 0:
            empty += 1
            if empty > GAP:
                break
            continue
        empty = 0
        cx = lo + float(np.median(xs))
        path.append((v, cx))
    if len(path) < 2:
        return 0., path
    p = np.array(path)
    length = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))) + (p[0, 0] - y))
    return min(length / PX_PER_CM, MAX_CM), path


def scan_tips(scan: str, view: str, debug: Path | None = None) -> list[dict]:
    f_sk = RIG / scan / f"optim_skeleton_{view}.png"
    f_ph = RAW / scan / f"{view}.png"
    if not (f_sk.exists() and f_ph.exists()):
        return []
    ph = np.asarray(Image.open(f_ph).convert("RGB")).astype(np.int16)
    mask = plant_mask(ph)
    sk = np.asarray(Image.open(f_sk).convert("RGB"))
    # everything below runs on the plant's box: the skeleton's extent, widened, down to the pot rim
    ys, xs = np.where(sk.min(2) < 250)
    if len(ys) < 100:
        return []
    H, W = mask.shape
    y0, y1 = max(0, ys.min() - 50), int(H * RIM)
    x0, x1 = max(0, xs.min() - 400), min(W, xs.max() + 400)
    ph, mask, sk = ph[y0:y1, x0:x1], mask[y0:y1, x0:x1], sk[y0:y1, x0:x1]
    stem, lv = leaves(sk)
    allsk = binary_dilation(stem | np.any(np.stack(lv), 0), iterations=4) if lv else stem
    rows, paths = [], []
    for i, leaf in enumerate(lv):
        end = free_end(leaf, stem)
        if end is None:
            continue
        own = binary_dilation(leaf, iterations=4)
        cm, path = tip_below(mask, allsk & ~own, end, own)
        ys, xs = np.where(leaf)
        rows.append({"leaf": i, "end": [end[0] + int(y0), end[1] + int(x0)], "tip_cm": cm, "skel_px": int(leaf.sum()),
                     "end_drop_cm": float((end[0] - ys.min()) / PX_PER_CM)})
        paths.append((end, path))
    if debug:
        out = ph.astype(np.uint8).copy()
        out[binary_dilation(np.any(np.stack(lv), 0) | stem, iterations=5)] = (255, 0, 255)
        for end, path in paths:
            for v, cx in path:
                out[int(v), max(0, int(cx) - 6):int(cx) + 6] = (255, 140, 0)
            out[end[0] - 15:end[0] + 15, end[1] - 15:end[1] + 15] = (0, 0, 255)
        im = Image.fromarray(out)
        im.thumbnail((900, 900))
        im.save(debug)
    return rows


def main() -> None:
    if "--debug" in sys.argv:
        i = sys.argv.index("--debug")
        rows = scan_tips(sys.argv[i + 1], sys.argv[i + 2], Path(sys.argv[i + 3]))
        print(json.dumps([{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("plants", nargs="*")
    ap.add_argument("--from-day", type=float, default=14.)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "g68_photo_tips.json")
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
        view = best(p, n)[0][0]
        rows = []
        for name in names[:n][::a.every]:
            day = rep["raw"][name]["day"] - t0
            if day >= a.from_day:
                rows += [{"day": day, "scan": name, "view": view, **r} for r in scan_tips(name, view)]
        out[p] = rows
        a.out.write_text(json.dumps(out))
        print(p, len(rows), f"median tip {np.median([r['tip_cm'] for r in rows]) if rows else 0:.1f} cm", flush=True)


if __name__ == "__main__":
    main()
