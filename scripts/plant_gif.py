"""A growth GIF (and MP4) of one generated plant, without the facility photos.

Remeshes the plant with the render engine (scripts/g69_remesh.py), renders one path-traced frame per day in Blender
(scripts/growth_gif_blender.py: white pot on a dark stand, white backdrop, the facility side camera's framing, the
leaf plane turned towards the camera), and labels each frame with the day.

    python scripts/plant_gif.py PLANT_DIR [--out out/gifs/NAME] [--label TEXT] [--samples 64] [--width 600] [--fps 4]
                                          [--blender PATH]

PLANT_DIR is one plant's day_* folders as the generator writes them (e.g. out/B73_new). Writes OUT.gif, OUT_last.png
and, when ffmpeg is on PATH, OUT.mp4. Intermediate meshes and frames go to OUT_work/ and are reused on a rerun.
"""
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BLENDER = "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe"
INK, MUTED = (22, 33, 29), (91, 103, 98)


def font(size: int, bold: bool = False):
    for name in (f"segoeui{'b' if bold else ''}.ttf", f"DejaVuSans{'-Bold' if bold else ''}.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main() -> None:
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    plant = Path(a[0]).resolve()
    out = Path(opt("--out", f"out/gifs/{plant.name}")).resolve()
    label = opt("--label", plant.name)
    samples, width, fps = int(opt("--samples", "64")), int(opt("--width", "600")), int(opt("--fps", "4"))
    blender = opt("--blender", BLENDER)
    days = sorted(plant.glob("day_*"))
    if not days:
        raise SystemExit(f"no day_* folders in {plant}")
    work = out.parent / f"{out.name}_work"
    meshes, frames = work / "meshes", work / "frames"
    if len(list((meshes / plant.name).glob("day_*/plant.obj"))) < len(days):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "g69_remesh.py"), str(plant.parent), str(meshes), plant.name],
                       check=True, stdin=subprocess.DEVNULL)
    if len(list(frames.glob("f_*.png"))) < len(days):
        frames.mkdir(parents=True, exist_ok=True)
        with open(work / "blender.log", "w") as log:
            subprocess.run([blender, "-b", "--factory-startup", "-P", str(ROOT / "scripts" / "growth_gif_blender.py"),
                            "--", str(meshes / plant.name), str(frames), "--samples", str(samples), "--width", str(width)],
                           check=True, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    shots = sorted(frames.glob("f_*.png"))
    big, small = font(26, True), font(20)
    images = []
    for shot, day in zip(shots, days):
        im = Image.open(shot).convert("RGB")
        canvas = Image.new("RGB", (im.width, im.height + 110), "white")
        canvas.paste(im, (0, 60))
        d = ImageDraw.Draw(canvas)
        d.text((im.width / 2, 30), label, font=big, fill=INK, anchor="mm")
        d.text((16, im.height + 85), f"day {float(day.name[4:]):.0f}", font=small, fill=MUTED, anchor="lm")
        images.append(canvas)
    out.parent.mkdir(parents=True, exist_ok=True)
    images[-1].save(f"{out}_last.png")
    gif = [im.quantize(colors=160, dither=Image.Dither.NONE) for im in images]
    gif[0].save(f"{out}.gif", save_all=True, append_images=gif[1:], duration=[1000 // fps] * (len(gif) - 1) + [2000],
                loop=0, optimize=True)
    if shutil.which("ffmpeg"):
        tmp = work / "mp4"
        tmp.mkdir(exist_ok=True)
        for i, im in enumerate(images + [images[-1]] * (2 * fps)):
            im.save(tmp / f"m_{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "m_%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", f"{out}.mp4"], check=True, stdin=subprocess.DEVNULL)
    print(f"{len(images)} days -> {out}.gif" + (f", {out}.mp4" if shutil.which("ffmpeg") else "") + f", {out}_last.png")


if __name__ == "__main__":
    main()
