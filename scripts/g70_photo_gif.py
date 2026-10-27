"""G70 real-vs-generated GIF with the real plant held still: as scripts/g62_photo_gif.py, but each day's real photo is
taken from the turntable view that sees the plant's leaf plane face-on that day.

The pot is not set down at the same angle each day, so one fixed view showed the real plant turning (the user,
2026-10-24: "why is the real plant rotating"; B73-1's face-on view moves from 0_0_0 to 0_36_0 between days 28 and 31).
The leaf tracker's per-scan yaw (g21 consolidated) drifts too, but does not follow the photos closely enough to steer
by (B73-1: yaw +66 deg over days 22-36 while the face-on view moved ~36; steering by it showed day 27 edge-on). So the
view is read off the photos: per day, each view's plant width (g62_best_view.spread) as a share of that day's widest,
and one path of views through the days maximising the summed share minus JUMP per 36 deg moved (dynamic programming),
which keeps the view steady through small differences and never flips to the opposite (mirrored) side for a few
pixels. The cabinet is the same in every view (the camera is fixed, the turntable turns), so the generated side's
plate is unchanged.

    python scripts/g70_photo_gif.py PLANT FRAMES_DIR GENERATED_DIR [--label ...] [--width 520] [--suffix G70]
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from facility_growth_gif import RAW, stamp  # noqa: E402
from g62_best_view import VIEWS, spread  # noqa: E402
from g62_photo_gif import RENDER_CENTRE, grade, plant_mask, plate  # noqa: E402
from generated_growth_gif import INK, MUTED, save  # noqa: E402
from phenoparse import g23_growth_fit as g23  # noqa: E402

ANGLES = np.array([float(v.split("_")[1]) for v in VIEWS])
JUMP = .3                                       # cost of moving the view 36 deg, in shares of the day's widest width


def path(names: list[str]) -> list[str]:
    """One view per scan: widest leaf plane, steadied (see the module note)."""
    S = np.array([[spread(RAW / n / f"{v}.png") if (RAW / n / f"{v}.png").exists() else 0. for v in VIEWS] for n in names])
    S = S / np.maximum(S.max(1, keepdims=True), 1e-6)
    d = np.abs((ANGLES[:, None] - ANGLES[None, :] + 180.) % 360. - 180.) / 36. * JUMP
    score, back = S[0].copy(), []
    for k in range(1, len(names)):
        t = score[:, None] - d                   # from view i to view j
        back.append(np.argmax(t, 0))
        score = t.max(0) + S[k]
    j = int(np.argmax(score)); out = [j]
    for b in reversed(back):
        j = int(b[j]); out.append(j)
    return [VIEWS[j] for j in reversed(out)]


def main() -> None:
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    plant, frames_dir, gen_dir = a[0], Path(a[1]), Path(a[2])
    label, width, suffix = opt("--label", "Generated (held out)"), int(opt("--width", "520")), opt("--suffix", "G70")
    genotype = plant.split("-")[2]
    days = json.loads((gen_dir / "generation.json").read_text())["days"]
    scans = g23.plant_scans(plant)[:len(days)]
    names = [s.name for _, s in scans]
    views = path(names)
    height = round(width * 1.5)
    bg, centre = plate(RAW / names[0], views[-1], (width, height))
    t0 = stamp(names[0])
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(14, width // 22))
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(11, width // 32))
    tag = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(12, width // 28))
    alone, pairs, used = [], [], []
    shift = round((centre - RENDER_CENTRE) * width)
    for (day, scan), view, f in zip(scans, views, sorted(frames_dir.glob("f_*.png"))):
        used.append(view)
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
    print(f"views {' '.join(dict.fromkeys(used))}, shift {shift} px")


if __name__ == "__main__":
    main()
