"""G64: how a plant looks from the side, measured the same way on the facility photos, the plant's reconstruction and
the generated plant, day by day.

The user (2026-10-21), on the G63 GIFs: "the plants still do not look good, the leaves look very different, and they
do not seem to grow in the same way as the real plants do". Rendered in the same cabinet, the reconstruction (what
the generator is calibrated to) does not look like the photo either, so the generator needs a target taken from the
photos themselves.

Silhouette traits, averaged over the 10 side views (photos: the 10 cameras; meshes: 10 azimuths 36 deg apart,
orthographic):
    height   top of the plant above the pot rim (cm)
    width    horizontal extent, 2-98% of the plant pixels (cm)
    area     silhouette area (cm^2)
    w_low, w_mid, w_high   width in the lower, middle and upper third of the plant's height (cm)
    a_low, a_mid, a_high   share of the area in each third
    fill     area / (height x width): how much of its box the plant fills (sparse fan vs dense column)
Photos are scaled by the pot rim (21 cm across; 493 px in the 4384 px wide image at the rim's depth): perspective
makes parts nearer the camera larger, so photo and mesh traits are compared on the reconstruction too, which shares
the real plant's geometry.

    python scripts/g64_silhouettes.py PLANT --gen DIR [--every 3] [--out reports/g64_<plant>.json]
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
from phenoparse import g23_growth_fit as g23  # noqa: E402

CONS = ROOT / "data" / "g21_consolidated"
RIM, PX_PER_CM_FULL = .843, 493. / 21.         # pot rim height (share of the frame), px per cm in the full image
SCALE = 4                                      # photo downsampling for speed
PPC = 2.                                       # mesh raster: px per cm


def traits(mask: np.ndarray, ppc: float, ground: int) -> dict:
    ys, xs = np.where(mask)
    if len(ys) < 20:
        return {}
    h = (ground - ys.min()) / ppc
    x0, x1 = np.percentile(xs, [2, 98])
    out = {"height": h, "width": (x1 - x0) / ppc, "area": len(ys) / ppc ** 2}
    edges = ground - np.array([0, 1, 2, 3]) / 3 * (ground - ys.min())
    for name, top, bottom in (("low", edges[1], edges[0]), ("mid", edges[2], edges[1]), ("high", edges[3], edges[2])):
        sel = (ys > top) & (ys <= bottom)
        out[f"a_{name}"] = float(sel.mean())
        out[f"w_{name}"] = float(np.ptp(xs[sel]) / ppc) if sel.sum() > 5 else 0.
    out["fill"] = out["area"] / max(out["height"] * out["width"], 1e-6)
    return out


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
        t = traits(m, PX_PER_CM_FULL / SCALE, ground)
        if t:
            rows.append(t)
    return mean(rows)


def read_obj(f: Path):
    v, faces = [], []
    for line in open(f):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
            faces += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    return np.asarray(v), np.asarray(faces)


def mesh(obj: Path) -> dict:
    v, f = read_obj(obj)
    if not len(f):
        return {}
    rows = []
    hmax = v[:, 1].max() * 100
    size = int((hmax + 20) * PPC) + 10
    width = int(400 * PPC)
    ground = size - 5
    for k in range(10):
        t = np.radians(36 * k)
        x = (v[:, 0] * np.cos(t) + v[:, 2] * np.sin(t)) * 100 * PPC + width / 2
        y = ground - v[:, 1] * 100 * PPC
        m = np.zeros((size, width), np.uint8)
        tri = np.stack([x, y], 1)[f].round().astype(np.int32)
        cv2.fillPoly(m, list(tri), 1)
        m[ground:] = 0
        t_ = traits(m.astype(bool), PPC, ground)
        if t_:
            rows.append(t_)
    return mean(rows)


def mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plant")
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--from-day", type=float, default=0.)
    a = ap.parse_args()
    rep = json.loads((ROOT / "reports" / f"g21_consolidated_{a.plant}.json").read_text())
    days = json.loads((a.gen / "generation.json").read_text())["days"]
    names = list(rep["raw"])[:len(days)]
    out = []
    for k in range(0, len(days), a.every):
        day, name = days[k], names[k]
        if day < a.from_day:
            continue
        row = {"day": day, "scan": name, "photo": photo(name), "recon": mesh(CONS / name / "plant.obj"),
               "gen": mesh(a.gen / f"day_{day:05.1f}" / "plant.obj")}
        out.append(row)
        print(f"day {day:5.1f} " + " | ".join(f"{s} h {row[s].get('height', 0):5.0f} w {row[s].get('width', 0):4.0f} "
                                              f"fill {row[s].get('fill', 0):.2f}" for s in ("photo", "recon", "gen")), flush=True)
    path = a.out or ROOT / "reports" / f"g64_{a.plant}.json"
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
