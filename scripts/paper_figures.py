"""Paper figures (CVPR 2027 draft): PDF + PNG in reports/paper_figures/.

  fig2_loop     the method loop, drawn as vectors
  fig3_regrow   held-out plants B73-4 and CML247-4: real (facility camera) beside the generated regrowth (final
                generator, seed 0, grown from the first scan only) on four days. Composited exactly as the deck's
                scripts/g70_photo_gif.py does (same face-on view path, plate, grading, pot alignment), without its text,
                from print-size renders (scripts/paper_fig_render.sh).
  fig1_teaser   one held-out plant, real and generated on its last day, beside the field of 100 new plants

    python scripts/paper_figures.py [fig1 fig2 fig3]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports" / "paper_figures"
GEN = ROOT / "data" / "g70_final" / "f4" / "gen_g70"
FRAMES = ROOT / "data" / "paper_fig" / "frames"
FIELD = ROOT / "data" / "g70_field" / "views" / "corner_low_day36.png"    # scripts/g79_field_views.py, no caption
INK, MUTED, ACCENT = "#16211d", "#5b6762", "#a85a12"
PLANTS = ("85-541-B73-4", "85-540-CML247-4")
CROP = (.085, .07, .99, .995)                       # cabinet interior: left, top, right, bottom (shares)


def compose(plant: str, picks: list[int], width: int = 900) -> list[tuple[float, Image.Image, Image.Image]]:
    """(day, real, generated) for the chosen day indices, as g70_photo_gif composes them, without text."""
    from facility_growth_gif import RAW
    from g62_photo_gif import RENDER_CENTRE, grade, plant_mask, plate
    from g70_photo_gif import path
    from phenoparse import g23_growth_fit as g23
    days = json.loads((GEN / f"{plant}_s0" / "generation.json").read_text())["days"]
    scans = g23.plant_scans(plant)[:len(days)]
    names = [s.name for _, s in scans]
    views = path(names)
    height = round(width * 1.5)
    bg, centre = plate(RAW / names[0], views[-1], (width, height))
    shift = round((centre - RENDER_CENTRE) * width)
    frames = sorted((FRAMES / plant).glob("f_*.png"))
    if len(frames) < len(scans):
        raise SystemExit(f"{plant}: {len(frames)} frames for {len(scans)} days; run scripts/paper_fig_render.sh")
    out = []
    for i in picks:
        day, scan = scans[i]
        real = Image.open(RAW / scan.name / f"{views[i]}.png").convert("RGB").resize((width, height), Image.LANCZOS)
        r = np.asarray(real)
        g = np.asarray(Image.open(frames[i]).convert("RGBA").resize((width, height), Image.LANCZOS))
        g = Image.fromarray(grade(g, r[plant_mask(r)].astype(float)))
        comp = bg.copy()
        comp.paste(g, (shift, 0), g)
        box = (round(CROP[0] * width), round(CROP[1] * height), round(CROP[2] * width), round(CROP[3] * height))
        out.append((day, real.crop(box), comp.crop(box)))
    return out


def picks(plant: str) -> list[int]:
    n = len(json.loads((GEN / f"{plant}_s0" / "generation.json").read_text())["days"])
    return [round(f * (n - 1)) for f in (.2, .45, .7, 1.)]


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.02)
    print(f"{name}: {OUT / name}.pdf/.png")


def fig3() -> None:
    plt = style()
    rows = [(p, compose(p, picks(p))) for p in PLANTS]
    aspect = rows[0][1][0][1].height / rows[0][1][0][1].width
    fig = plt.figure(figsize=(6.9, 2 * 6.9 / 8 * aspect + .55))
    gs = fig.add_gridspec(2, 8, wspace=.03, hspace=.16, left=.035, right=1, top=.93, bottom=0)
    for r, (plant, shots) in enumerate(rows):
        genotype = plant.split("-")[2]
        for c, (day, real, gen) in enumerate(shots):
            for k, im in enumerate((real, gen)):
                ax = fig.add_subplot(gs[r, 2 * c + k])
                ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0 or True:
                    ax.set_title(("real" if k == 0 else "generated"), fontsize=6.5,
                                 color=MUTED if k == 0 else ACCENT, pad=1.5)
            x = (gs[r, 2 * c].get_position(fig).x0 + gs[r, 2 * c + 1].get_position(fig).x1) / 2
            y = gs[r, 2 * c].get_position(fig).y1
            fig.text(x, y + .035, f"day {day:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK, weight="bold")
        y0, y1 = gs[r, 0].get_position(fig).y0, gs[r, 0].get_position(fig).y1
        fig.text(.012, (y0 + y1) / 2, f"{genotype} (held out)", rotation=90, ha="center", va="center", fontsize=8,
                 color=INK, weight="bold")
    save(fig, "fig3_regrow")
    plt.close(fig)


def fig1() -> None:
    plt = style()
    plant = PLANTS[0]
    (day, real, gen), = compose(plant, picks(plant)[-1:])
    field = Image.open(FIELD).convert("RGB")
    fw, fh = field.size
    field = field.crop((round(.1 * fw), round(.18 * fh), round(.92 * fw), round(.76 * fh)))   # the field, little sky
    a = real.height / real.width
    fa = field.height / field.width
    w_pair = 2 / a                                                             # widths at unit height
    w_field = 1 / fa
    fig = plt.figure(figsize=(6.9, 6.9 / (w_pair + w_field + .12)))
    total = w_pair + w_field + .12
    lefts = [0, 1 / a / total, (w_pair + .12) / total]
    widths = [1 / a / total, 1 / a / total, w_field / total]
    titles = [f"Real B73, day {day:.0f}", "Generated twin", "100 new plants, 10 genotypes"]
    colors = [INK, ACCENT, ACCENT]
    for im, l, w, t, col in zip((real, gen, field), lefts, widths, titles, colors):
        ax = fig.add_axes([l, 0, w, .9])
        ax.imshow(im, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(t, fontsize=7.5, color=col, weight="bold", pad=3)
    save(fig, "fig1_teaser")
    plt.close(fig)


def fig2() -> None:
    plt = style()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.9, 2.3))
    ax.set_xlim(0, 760); ax.set_ylim(260, 20); ax.axis("off")
    W, H = 160, 54
    boxes = {"scans": (100, 100, "Real scans", "4,165 scans, 80 plants"),
             "recon": (285, 100, "NeuroSymRec", "scan to descriptor"),
             "tracks": (470, 100, "Leaf tracks", "one 4D plant each"),
             "gen": (655, 100, "Generator", "fitted per genotype"),
             "new": (655, 220, "New plants", "exact truth per leaf"),
             "virtual": (470, 220, "Virtual scanner", "carved like the rig")}
    for key, (cx, cy, name, note) in boxes.items():
        main = key == "gen"
        ax.add_patch(FancyBboxPatch((cx - W / 2, cy - H / 2), W, H, boxstyle="round,pad=0,rounding_size=8",
                                    fc="#f3e6d8" if main else "white", ec=ACCENT if main else "#7d8a84",
                                    lw=1.4 if main else .8))
        ax.text(cx, cy - 7, name, ha="center", va="center", fontsize=8.5, weight="bold", color=INK)
        ax.text(cx, cy + 11, note, ha="center", va="center", fontsize=7, color=MUTED)
    arrow = dict(arrowstyle="-|>", mutation_scale=9, lw=.9, color="#5b6762", shrinkA=0, shrinkB=0)
    def link(points, label=None, at=None, **kw):
        xs, ys = zip(*points)
        for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
            ax.plot([x0, x1], [y0, y1], color="#5b6762", lw=.9)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], **arrow))
        if label:
            ax.text(*at, label, fontsize=7, color=MUTED, **kw)
    for a, b in (("scans", "recon"), ("recon", "tracks"), ("tracks", "gen")):
        link([(boxes[a][0] + W / 2, 100), (boxes[b][0] - W / 2, 100)])
    link([(100, 100 - H / 2), (100, 50), (655, 50), (655, 100 - H / 2)], "a real seedling's first scan",
         (377, 44), ha="center")
    link([(655, 100 + H / 2), (655, 220 - H / 2)])
    link([(655 - W / 2, 220), (470 + W / 2, 220)])
    link([(470 - W / 2, 220), (285, 220), (285, 100 + H / 2)], "same measurement", (295, 170), ha="left")
    save(fig, "fig2_loop")
    plt.close(fig)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["fig2", "fig3", "fig1"]
    for name in todo:
        globals()[name]()
