"""Which facility side view sees a plant's leaf plane face-on: per view, the plant's width (2-98% of its pixels,
dark and greenish), median over the plant's last scans before the tassel cut.

    python scripts/g62_best_view.py PLANT [--last N]      -> prints the views by spread, best first
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(r"Z:\data\vazque81\MaizeData\2024-lifecycle-schnable-calibrated")
VIEWS = ("0_0_0", "0_36_0", "0_72_0", "0_90_0", "0_108_0", "0_144_0", "0_216_0", "0_252_0", "0_288_0", "0_324_0")


def spread(f: Path) -> float:
    """The plant's width in one view: 2-98% horizontal extent of its pixels (dark and greenish, so the cabinet's
    pillars and stand are left out; above the pot rim, between the pillars). Fixed 2026-10-21: the first version
    took every dark pixel, the pillars' edges included, and picked near edge-on views for some plants."""
    a = np.asarray(Image.open(f).convert("RGB").reduce(4)).astype(int)
    h, w, _ = a.shape
    m = (a.mean(2) < 130) & (a[..., 1] - np.maximum(a[..., 0], a[..., 2]) > 2)
    m[int(h * .843):] = False
    m[:, :int(w * .2)] = False
    m[:, int(w * .86):] = False
    xs = np.where(m)[1]
    return float(np.ptp(np.percentile(xs, [2, 98]))) if len(xs) > 50 else 0.


def best(plant: str, n_days: int, last: int = 4) -> list[tuple[str, float]]:
    rep = json.loads((ROOT / "reports" / f"g21_consolidated_{plant}.json").read_text())
    names = [x for x in list(rep["raw"])[:n_days] if (RAW / x).exists()][-last:]
    s = {v: float(np.median([spread(RAW / n / f"{v}.png") for n in names if (RAW / n / f"{v}.png").exists()])) for v in VIEWS}
    return sorted(s.items(), key=lambda x: -x[1])


if __name__ == "__main__":
    p = sys.argv[1]
    last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 4
    n = int(sys.argv[sys.argv.index("--days") + 1]) if "--days" in sys.argv else 999
    print(p, [(v, round(x, 1)) for v, x in best(p, n, last)])
