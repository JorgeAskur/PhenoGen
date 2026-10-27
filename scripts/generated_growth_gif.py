"""GIFs of a generated plant growing (frames from scripts/growth_gif_blender.py), labelled like the facility GIF
(scripts/facility_growth_gif.py), and side by side with the real plant's own camera images on the same days.

    python scripts/generated_growth_gif.py PLANT FRAMES_DIR GENERATED_DIR [--label "Generated"] [--width 520] [--view 0_0_0]
        e.g. 85-504-B73-2 data/g50_gif/frames/85-504-B73-2 data/g28_interim/v3sd_s0/85-504-B73-2
Writes reports/deck_media/PLANT_generated_growing.gif and PLANT_real_vs_generated.gif. The generated plant grows
from the real plant's first scan; its days are the real plant's scan days before the tassel cut.
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from facility_growth_gif import RAW, stamp  # noqa: E402
from phenoparse import g23_growth_fit as g23  # noqa: E402

INK, MUTED = (22, 33, 29), (79, 93, 86)


def save(frames, out: Path) -> None:
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=[160] * (len(pal) - 1) + [1800], loop=0, optimize=True)
    print(f"{len(pal)} frames -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    plant, frames_dir, gen_dir = a[0], Path(a[1]), Path(a[2])
    label, width, view = opt("--label", "Generated"), int(opt("--width", "520")), opt("--view", "0_0_0")
    genotype = plant.split("-")[2]
    days = json.loads((gen_dir / "generation.json").read_text())["days"]
    scans = g23.plant_scans(plant)[:len(days)]
    t0 = stamp(scans[0][1].name)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(14, width // 22))
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(11, width // 32))
    tag = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(12, width // 28))
    alone, pairs = [], []
    for k, ((day, scan), f) in enumerate(zip(scans, sorted(frames_dir.glob("f_*.png")))):
        g = Image.open(f).convert("RGB")
        g = g.resize((width, round(g.height * width / g.width)), Image.LANCZOS)
        real = Image.open(RAW / scan.name / f"{view}.png").convert("RGB")
        real = real.resize((round(real.width * g.height / real.height), g.height), Image.LANCZOS)
        date = (t0 + timedelta(days=day)).strftime("%b %d, %Y")
        for im, x in ((g, .1), (real, .24)):
            d = ImageDraw.Draw(im)
            d.text((im.width * x, width * .2), f"{genotype}, day {day:.0f}", font=font, fill=INK)
            d.text((im.width * x, width * .2 + font.size * 1.3), date, font=small, fill=MUTED)
        alone.append(g.copy())
        both = Image.new("RGB", (real.width + g.width, g.height), (255, 255, 255))
        both.paste(real, (0, 0)); both.paste(g, (real.width, 0))
        d = ImageDraw.Draw(both)
        d.text((real.width * .24, width * .2 + font.size * 2.6), "Real (facility camera)", font=tag, fill=(168, 90, 18))
        d.text((real.width + g.width * .1, width * .2 + font.size * 2.6), label, font=tag, fill=(168, 90, 18))
        pairs.append(both)
        print(scan.name, flush=True)
    out = ROOT / "reports" / "deck_media"
    save(alone, out / f"{plant}_generated_growing.gif")
    save(pairs, out / f"{plant}_real_vs_generated.gif")


if __name__ == "__main__":
    main()
