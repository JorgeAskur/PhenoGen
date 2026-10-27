"""A GIF of one greenhouse plant growing, from the phenotyping facility's own camera images.

    python scripts/facility_growth_gif.py [PLANT] [--view 0_0_0] [--width 520] [--out reports/deck_media/PLANT_growing.gif]
PLANT is the scan-name part, e.g. 85-480-B73-1. One frame per scan (every scan of the season), the same
side camera each time, labelled with the genotype and the day since the first scan.
"""
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RAW = Path(r"Z:\data\vazque81\MaizeData\2024-lifecycle-schnable-calibrated")


def stamp(name: str) -> datetime:
    _, _, date, time, _ = name.split("_")
    return datetime.strptime(f"{date} {time[:8]}", "%Y-%m-%d %H-%M-%S")


def main() -> None:
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    plant = a[0] if a and not a[0].startswith("--") else "85-480-B73-1"
    view, width = opt("--view", "0_0_0"), int(opt("--width", "520"))
    out = Path(opt("--out", f"reports/deck_media/{plant}_growing.gif"))
    scans = sorted(RAW.glob(f"7-29-24-Zhongjie-Maize_{plant}_*"), key=lambda p: stamp(p.name))
    t0 = stamp(scans[0].name)
    genotype = plant.split("-")[2]
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(14, width // 22))
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(11, width // 32))
    frames = []
    for s in scans:
        f = s / f"{view}.png"
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        day = (stamp(s.name) - t0).total_seconds() / 86400
        d.text((width * .24, width * .2), f"{genotype}, day {day:.0f}", font=font, fill=(22, 33, 29))
        d.text((width * .24, width * .2 + font.size * 1.3), stamp(s.name).strftime("%b %d, %Y"), font=small, fill=(79, 93, 86))
        frames.append(im)
        print(s.name, flush=True)
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
    durations = [140] * (len(pal) - 1) + [1800]
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(f"{len(pal)} frames -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
