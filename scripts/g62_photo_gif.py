"""G62: real-vs-generated GIF with the generated plant in the facility's own cabinet.

Left: the real plant's photos from the side view that sees its leaf plane face-on (scripts/g62_best_view.py; the
same view all season). Right: the same cabinet, pot and light, from that view's photo of the plant's first scan with
the seedling painted out, and the generated plant (scripts/growth_gif_blender_photo.py frames, transparent, turned
to face its own leaf plane) composited onto it at the pot (the render's framing matches the facility camera: rim
84% down, 21 cm across; the pot's centre is found from the soil in the plate). The plant's colours are matched to
the real plant's on the same day (mean and spread per channel of the plant pixels): a grade, not a change of shape.

    python scripts/g62_photo_gif.py PLANT FRAMES_DIR GENERATED_DIR [--label "Generated (held out)"] [--width 520]
        [--view auto|0_0_0|...] [--suffix G62]
Writes reports/deck_media/PLANT_real_vs_generated_SUFFIX.gif (and PLANT_generated_growing_SUFFIX.gif).
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from facility_growth_gif import RAW, stamp  # noqa: E402
from g62_best_view import best  # noqa: E402
from generated_growth_gif import INK, MUTED, save  # noqa: E402
from phenoparse import g23_growth_fit as g23  # noqa: E402

RIM = .843                          # the pot rim's height in the frame (share of the height from the top)
RENDER_CENTRE = .5                  # the render's pot centre (share of the width)


def plant_mask(rgb: np.ndarray) -> np.ndarray:
    """Plant pixels of a facility photo: dark and greenish (the cabinet's pillars and stand are neutral or bluish),
    above the pot rim, between the pillars."""
    h, w, _ = rgb.shape
    x = rgb.astype(int)
    m = (x.mean(2) < 130) & (x[..., 1] - np.maximum(x[..., 0], x[..., 2]) > 2)
    m[int(h * (RIM - .005)):] = False
    m[:, :int(w * .22)] = False
    m[:, int(w * .84):] = False
    return m


def plate(scan: Path, view: str, size: tuple) -> tuple[Image.Image, float]:
    """The first scan's photo with the seedling painted out (dark pixels in a box over the pot), and the pot centre
    (share of the width)."""
    im = np.asarray(Image.open(scan / f"{view}.png").convert("RGB").resize(size, Image.LANCZOS))
    h, w, _ = im.shape
    band = im[int(h * (RIM + .004)):int(h * (RIM + .012)), int(w * .3):int(w * .8)].mean(2) < 90   # the soil
    cols = np.where(band.sum(0) > 0)[0]
    centre = (cols.min() + cols.max()) / 2 / w + .3 if len(cols) else .55
    m = np.zeros((h, w), np.uint8)
    y0, y1 = int(h * (RIM - .3)), int(h * (RIM + .004))
    x0, x1 = int(w * (centre - .2)), int(w * (centre + .2))
    m[y0:y1, x0:x1] = im[y0:y1, x0:x1].mean(2) < 150
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    clean = cv2.inpaint(im, m, 7, cv2.INPAINT_TELEA)
    return Image.fromarray(clean), float(centre)


def grade(rgba: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The plant's colours (alpha > 0.5) shifted and scaled per channel to the target pixels' mean and sd."""
    out = rgba.astype(float).copy()
    m = rgba[..., 3] > 127
    if m.sum() < 50 or len(target) < 50:
        return rgba
    src = out[..., :3][m]
    mu_s, sd_s = src.mean(0), src.std(0) + 1e-6
    mu_t, sd_t = target.mean(0), target.std(0)
    out[..., :3] = np.clip((out[..., :3] - mu_s) * (sd_t / sd_s) + mu_t, 0, 255)
    return out.astype(np.uint8)


def main() -> None:
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    plant, frames_dir, gen_dir = a[0], Path(a[1]), Path(a[2])
    label, width, view, suffix = opt("--label", "Generated (held out)"), int(opt("--width", "520")), opt("--view", "auto"), opt("--suffix", "G62")
    genotype = plant.split("-")[2]
    days = json.loads((gen_dir / "generation.json").read_text())["days"]
    scans = g23.plant_scans(plant)[:len(days)]
    rep = json.loads((ROOT / "reports" / f"g21_consolidated_{plant}.json").read_text())
    if view == "auto":
        view = best(plant, len(days))[0][0]
    height = round(width * 1.5)
    bg, centre = plate(RAW / scans[0][1].name, view, (width, height))
    t0 = stamp(scans[0][1].name)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(14, width // 22))
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(11, width // 32))
    tag = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(12, width // 28))
    alone, pairs = [], []
    shift = round((centre - RENDER_CENTRE) * width)
    for k, ((day, scan), f) in enumerate(zip(scans, sorted(frames_dir.glob("f_*.png")))):
        real = Image.open(RAW / scan.name / f"{view}.png").convert("RGB").resize((width, height), Image.LANCZOS)
        r = np.asarray(real)
        target = r[plant_mask(r)].astype(float)
        g = np.asarray(Image.open(f).convert("RGBA").resize((width, height), Image.LANCZOS))
        g = Image.fromarray(grade(g, target))
        comp = bg.copy()
        comp.paste(g, (shift, 0), g)
        date = (t0 + timedelta(days=day)).strftime("%b %d, %Y")
        for im in (comp, real):
            d = ImageDraw.Draw(im)
            d.text((im.width * .24, width * .2), f"{genotype}, day {day:.0f}", font=font, fill=INK)
            d.text((im.width * .24, width * .2 + font.size * 1.3), date, font=small, fill=MUTED)
        alone.append(comp.copy())
        both = Image.new("RGB", (2 * width, height), (255, 255, 255))
        both.paste(real, (0, 0)); both.paste(comp, (width, 0))
        d = ImageDraw.Draw(both)
        d.text((width * .24, width * .2 + font.size * 2.6), "Real (facility camera)", font=tag, fill=(168, 90, 18))
        d.text((width + width * .24, width * .2 + font.size * 2.6), label, font=tag, fill=(168, 90, 18))
        pairs.append(both)
    out = ROOT / "reports" / "deck_media"
    save(alone, out / f"{plant}_generated_growing_{suffix}.gif")
    save(pairs, out / f"{plant}_real_vs_generated_{suffix}.gif")
    print(f"view {view}, pot centre {centre:.3f}, shift {shift} px")


if __name__ == "__main__":
    main()
