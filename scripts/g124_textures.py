"""G124: the texture set of the 128k tassel dataset (data/g124_tassel_dataset/textures).

Leaf and stem maps are the generated-field / figure textures (data/textures, scripts/g47_textures.py). The tassel map
is new: the C++ model's tassel UVs run around each branch (u) and along one internode segment (v, 0..1 per segment),
so the map is one tile of a branch segment seen unrolled: paired spikelets (green-yellow glumes, overlapping like
shingles along the branch) with pale straw anthers hanging from some, on a thin straw rachis; tileable in u and v.
A normal map is derived from the same height field.

    python scripts/g124_textures.py
"""
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "textures"
OUT = ROOT / "data" / "g124_tassel_dataset" / "textures"
W = H = 512


def tassel(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
    rgb = np.empty((H, W, 3))
    rgb[:] = [.70, .66, .40]                                       # rachis: straw
    height = np.zeros((H, W))
    rows, per_row = 6, 5                                           # spikelet rows along the segment, around it
    for r in range(rows):
        for c in range(per_row):
            for pair in (0, 1):                                    # spikelets come in pairs
                cx = (c + .5 + .18 * (pair - .5) + rng.normal(0, .05)) / per_row
                cy = (r + .5 + .15 * pair + rng.normal(0, .04)) / rows
                a, b = .085 + rng.normal(0, .008), .42 / rows      # half-width (u), half-length (v)
                dx = (xx - cx + .5) % 1 - .5                       # tileable distances
                dy = (yy - cy + .5) % 1 - .5
                e = (dx / a) ** 2 + (dy / b) ** 2
                inside = e < 1
                shade = np.clip(1 - e, 0, 1)
                glume = np.array([.55, .62, .28]) + rng.normal(0, .03, 3)        # green-yellow glume
                glume = np.clip(glume, 0, 1)
                tip = np.clip((dy / b + 1) / 2, 0, 1)[..., None]                  # paler toward the tip
                col = glume * (.75 + .25 * shade[..., None]) * (1 - .25 * tip) + np.array([.80, .75, .50]) * .25 * tip
                rgb[inside] = col[inside]
                height = np.maximum(height, np.sqrt(np.clip(1 - e, 0, 1)) * .8)
                if rng.random() < .55:                                            # an anther hangs below
                    ax, ay = cx + rng.normal(0, .02), cy - b * 1.1
                    ddx = (xx - ax + .5) % 1 - .5
                    ddy = (yy - ay + .5) % 1 - .5
                    ea = (ddx / .028) ** 2 + (ddy / (.30 / rows)) ** 2
                    m = ea < 1
                    anther = np.clip(np.array([.86, .78, .50]) + rng.normal(0, .04, 3), 0, 1)
                    rgb[m] = anther * (.8 + .2 * np.clip(1 - ea[m], 0, 1))[:, None]
                    height = np.maximum(height, np.where(m, np.sqrt(np.clip(1 - ea, 0, 1)) * .5, 0))
    noise = rng.normal(0, .025, (H, W, 1))
    rgb = np.clip(rgb + noise, 0, 1)
    gy, gx = np.gradient(height)
    n = np.dstack([-gx * 12, -gy * 12, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return (rgb * 255).astype(np.uint8), ((n * .5 + .5) * 255).astype(np.uint8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("maize_leaf.png", "maize_leaf_normal.png", "maize_stem_texture.png", "maize_stem_normal.png"):
        shutil.copy(SRC / f, OUT / f)
    rgb, nrm = tassel()
    Image.fromarray(rgb).save(OUT / "maize_tassel.png")
    Image.fromarray(nrm).save(OUT / "maize_tassel_normal.png")
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
