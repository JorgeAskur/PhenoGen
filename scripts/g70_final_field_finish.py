"""G70 final field (scripts/g70_final_field.py; run with G47_DATA=data/g70_field): G47's overlay and encode the path-traced field frames (scripts/g47_field_blender.py).

Adds the day counter, each row's genotype at its row end (2-D positions from labels.json) and a caption, as
light text with a soft shadow; encodes data/g47_field/field_growing.mp4 (H.264); writes stills at days
STILLS (field_day_XXX.png) and field_stages.png (the four stills, 2 x 2).

    python scripts/g47_field_finish.py
"""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIELD = (Path(__import__("os").environ["G47_DATA"]) if __import__("os").environ.get("G47_DATA") else
         ROOT / "data" / ("g47_field" if __import__("os").environ.get("G47_FIT", "v3") == "v3"
                          else f"g47_field_{__import__('os').environ['G47_FIT']}"))
RAW, FINAL = FIELD / "blender_frames", FIELD / "final_frames"
FPS = 24
STILLS = (0, 12, 24, 36)
LABELS_UNTIL = 26.        # day by which the row names are gone
FONT = Path("C:/Windows/Fonts")


def font(name, size):
    for f in (name, "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(str(FONT / f), size)
        except OSError:
            continue
    return ImageFont.load_default()


BIG, LABEL, SMALL = font("seguisb.ttf", 54), font("seguisb.ttf", 26), font("segoeui.ttf", 24)


def text(im, xy, s, f, anchor="la"):
    """White text with a soft dark shadow, readable on soil and sky."""
    shadow = Image.new("L", im.size, 0)
    ImageDraw.Draw(shadow).text((xy[0] + 2, xy[1] + 2), s, font=f, fill=200, anchor=anchor)
    shadow = shadow.filter(ImageFilter.GaussianBlur(4))
    im.paste(Image.new("RGB", im.size, (10, 12, 8)), (0, 0), shadow)
    ImageDraw.Draw(im).text(xy, s, font=f, fill=(246, 246, 240), anchor=anchor)


def main() -> None:
    layout = json.loads((FIELD / "layout.json").read_text())
    rows = {p["row"]: p["genotype"] for p in layout["plants"]}
    labels = json.loads((FIELD / "labels.json").read_text())
    FINAL.mkdir(exist_ok=True)
    frames = sorted(RAW.glob("f_*.png"))
    seen_still = set()
    for f in frames:
        k = int(f.stem[2:])
        info = labels[str(k)]
        im = Image.open(f).convert("RGB")
        W, H = im.size
        text(im, (56, 44), f"Day {info['day']:.0f}", BIG)
        fade = min(max((LABELS_UNTIL - info["day"]) / 6., 0.), 1.)    # row names fade as the canopy closes over them
        if fade > 0:
            lab = im.copy()
            for r, x, y in info["rows"]:
                if 0 < x < 1 and 0 < y < 1:
                    text(lab, (x * W - 14, (1 - y) * H), rows[int(r)], LABEL, anchor="rm")
            im = Image.blend(im, lab, fade)
        text(im, (W - 56, 62), "Generated maize field  ·  100 plants, 10 genotypes, one row each", SMALL, anchor="rs")
        im.save(FINAL / f.name)
        d = round(info["day"])
        if d in STILLS and d not in seen_still:
            im.save(FIELD / f"field_day_{d:03d}.png")
            seen_still.add(d)
    clip = FIELD / "field_growing.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(FINAL / "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart",
                    str(clip)], check=True)
    shots = [Image.open(FIELD / f"field_day_{d:03d}.png") for d in STILLS if (FIELD / f"field_day_{d:03d}.png").exists()]
    w, h = shots[0].size
    sheet = Image.new("RGB", (w, h), "white")
    for i, s in enumerate(shots):
        sheet.paste(s.resize((w // 2, h // 2), Image.LANCZOS), ((i % 2) * w // 2, (i // 2) * h // 2))
    sheet.save(FIELD / "field_stages.png")
    print(clip, clip.stat().st_size, len(frames), "frames")


if __name__ == "__main__":
    sys.exit(main())
