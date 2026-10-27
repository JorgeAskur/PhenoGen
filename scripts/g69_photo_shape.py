"""G69: how much of a plant hangs and how wavy its leaf edges are, measured the same way on the facility photos and on
meshes (the reconstruction, the generated plant), averaged over the 10 side views.

The user (2026-10-22), on the G68 GIFs: "the drop of the tips happens too suddenly, and sometimes the leaves drop and
go back up for example hp301, and the leaves dont seem to be wavy enough as well". The photo tip tracer
(g68_photo_tips.py) is conservative (it stops on any other leaf's skeleton); these two traits read the whole
silhouette instead, at the same scale on both sides (photo: SCALE-downsampled, px per cm at the pot rim; mesh:
orthographic raster at the same px per cm), each mask closed (3 px), blurred by BLUR and re-thresholded, outer outlines only, so a crisp raster and an
optically soft photo edge are alike:
    vert   share of the outer outline (smoothed along itself over SMOOTH_CM, so edge waves do not count) that runs
           within VERT_DEG of vertical, leaving out a STEM_CM column around the stem: hanging blades
    rough  outline length smoothed over FINE_CM (pixel steps) over that smoothed over SMOOTH_CM, minus 1: edge waves
    spread mean horizontal distance of the plant's pixels from the stem (cm); it grows with the blades' width too (the
           photos' blades read about twice as wide as the reconstruction's), so the hang is fitted on
    vert_out  vert on the outer zone only (beyond OUT_CM from the stem): the hanging tips, without the upright whorl
    low_out   share of the outer zone's pixels in the lower half of the plant's height: outer mass hanging low
    reach  the 90th percentile of that distance (cm): how far the leaves reach out
    area   silhouette area (cm^2)
    height plant height above the pot rim (cm), as g64

    python scripts/g69_photo_shape.py PLANT [PLANT ...] [--from-day 14] [--every 3] [--out reports/g69_photo_shape.json]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from facility_growth_gif import RAW  # noqa: E402
from g62_best_view import VIEWS  # noqa: E402
from g64_silhouettes import read_obj  # noqa: E402

RIM, PX_PER_CM_FULL, SCALE = .843, 493. / 21., 4
PPC = PX_PER_CM_FULL / SCALE                   # 5.9 px per cm on both sides
BLUR = .25                                     # cm: Gaussian sigma before re-thresholding
SMOOTH_CM = 1.5                                # cm: the outline smoothed along itself, edge waves measured against it
FINE_CM = .3                                   # cm: the outline with only pixel steps smoothed away
VERT_DEG, STEM_CM, OUT_CM = 25., 2.5, 10.


def outline(m: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(float) for c in cs if len(c) > 10]


def soften(m: np.ndarray, sigma_cm: float) -> np.ndarray:
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma_cm * PPC) > .5


def along(c: np.ndarray, sigma_cm: float) -> np.ndarray:
    """The closed outline C smoothed along itself (Gaussian over arc length; thin blades are kept)."""
    k = sigma_cm * PPC
    r = int(3 * k) + 1
    w = np.exp(-.5 * (np.arange(-r, r + 1) / k) ** 2)
    w /= w.sum()
    pad = np.vstack([c[-r:], c, c[:r]]) if len(c) > r else np.vstack([c] * (2 * r // max(len(c), 1) + 3))[:len(c) + 2 * r]
    return np.stack([np.convolve(pad[:, i], w, "valid") for i in range(2)], 1)[:len(c)]


def length(c: np.ndarray) -> float:
    return float(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T).sum())


def shape(m: np.ndarray, ground: int) -> dict:
    ys, xs = np.where(m)
    if len(ys) < 200:
        return {}
    # one outer outline: small cracks (between mesh triangles, in the photo mask) closed, holes filled
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = soften(m, BLUR)
    cs = outline(m)
    fine = [along(c, FINE_CM) for c in cs]                 # pixel steps smoothed away
    coarse = [along(c, SMOOTH_CM) for c in cs]             # edge waves smoothed away too
    rough = sum(map(length, fine)) / max(sum(map(length, coarse)), 1e-6) - 1.
    low = ys > ground - 5 * PPC
    stem_x = float(np.median(xs[low])) if low.sum() > 5 else float(np.median(xs))
    vert = tot = 0.
    vo = to = 0.                                            # the outer zone: beyond OUT_CM from the stem
    lo = 0.                                                 # its pixels' height share below the plant's middle
    for c in coarse:
        d = np.roll(c, -1, 0) - np.roll(c, 1, 0)
        seg = np.hypot(d[:, 0], d[:, 1]) / 2
        keep = np.abs(c[:, 0] - stem_x) > STEM_CM * PPC
        ang = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))      # 0 = vertical
        vert += float(np.sum(seg[keep] * (ang[keep] < VERT_DEG)))
        tot += float(np.sum(seg[keep]))
        out = np.abs(c[:, 0] - stem_x) > OUT_CM * PPC
        vo += float(np.sum(seg[out] * (ang[out] < VERT_DEG)))
        to += float(np.sum(seg[out]))
    return {"height": (ground - ys.min()) / PPC, "vert": vert / max(tot, 1e-6), "rough": rough,
            "spread": float(np.mean(np.abs(xs - stem_x))) / PPC, "reach": float(np.percentile(np.abs(xs - stem_x), 90)) / PPC,
            "area": len(ys) / PPC ** 2, "vert_out": vo / max(to, 1e-6),
            "low_out": float(np.mean(ys[np.abs(xs - stem_x) > OUT_CM * PPC] > (ground + ys.min()) / 2)) if (np.abs(xs - stem_x) > OUT_CM * PPC).any() else 0.}


def photo(scan: str) -> dict:
    rows = []
    for v in VIEWS:
        f = RAW / scan / f"{v}.png"
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB")
        W, H = im.size
        a = np.asarray(im.resize((W // SCALE, H // SCALE))).astype(int)
        h, w, _ = a.shape
        m = (a.mean(2) < 130) & (a[..., 1] - np.maximum(a[..., 0], a[..., 2]) > 2)
        ground = int(h * RIM)
        m[ground:] = False
        m[:, :int(w * .2)] = False
        m[:, int(w * .86):] = False
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
        t = shape(m, ground)
        if t:
            rows.append(t)
    return mean(rows)


def mesh(obj: Path, views: int = 10) -> dict:
    v, f = read_obj(obj)
    if not len(f):
        return {}
    rows = []
    size = int((v[:, 1].max() * 100 + 20) * PPC) + 10
    width = int(300 * PPC)
    ground = size - 5
    for k in range(views):
        t = np.radians(360. / views * k)
        x = (v[:, 0] * np.cos(t) + v[:, 2] * np.sin(t)) * 100 * PPC + width / 2
        y = ground - v[:, 1] * 100 * PPC
        m = np.zeros((size, width), np.uint8)
        cv2.fillPoly(m, list(np.stack([x, y], 1)[f].round().astype(np.int32)), 1)
        m[ground:] = 0
        t_ = shape(m.astype(bool), ground)
        if t_:
            rows.append(t_)
    return mean(rows)


def mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plants", nargs="+")
    ap.add_argument("--from-day", type=float, default=14.)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "g69_photo_shape.json")
    a = ap.parse_args()
    from phenoparse import g23_growth_fit as g23
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for p in a.plants:
        if p in out:
            continue
        rep = json.loads((ROOT / "reports" / f"g21_consolidated_{p}.json").read_text())
        names = list(rep["raw"])
        t0 = rep["raw"][names[0]]["day"]
        n = len(g23.plant_scans(p))
        rows = []
        for name in names[:n][::a.every]:
            day = rep["raw"][name]["day"] - t0
            if day >= a.from_day:
                r = photo(name)
                if r:
                    rows.append({"day": day, "scan": name, **r})
        out[p] = rows
        a.out.write_text(json.dumps(out))
        print(p, len(rows), " ".join(f"{k} {np.mean([r[k] for r in rows]):.3f}" for k in ("vert", "rough", "reach", "area")) if rows else "", flush=True)


if __name__ == "__main__":
    main()
