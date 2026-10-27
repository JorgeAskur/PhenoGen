"""The deck's generated field, rebuilt from the G70 final run: a 10 x 10 field, one genotype per row, each plant one of
that genotype's new plants (data/g70_final/baselines/new/ours/<G>_<k>, k = 0..9, scripts/g70_final_baselines.py).

The frozen generator writes a plant on its seedling's scan days only, so each field day shows every plant at its last
scan day at or before that day; after its last day before the tassel a plant is held (layout.json last_day). Spacing,
placement noise and the leaf plane across the row are G47's (scripts/g47_field.py). Meshes come from G69's render copy
of the arc engine (scripts/g69_remesh.py), as in the GIFs.

    python scripts/g70_final_field.py              # data/g70_field/: plants/, textures/, layout.json
Then, with G47_DATA=data/g70_field: scripts/g47_field_blender.py (frames), scripts/g70_final_field_finish.py (overlay, mp4).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g47_field as gf  # noqa: E402

NEW = ROOT / "data" / "g70_final" / "baselines" / "new" / "ours"
OUT = ROOT / "data" / "g70_field"
STAGE = OUT / "remeshed"
GENOTYPES = ["B73", "B104", "CML247", "DK8", "EP1", "F196", "B65", "Mo17", "HP301", "PH207"]
SPAN = 36


def main() -> None:
    rng = np.random.default_rng(70)
    plants = []
    for r, g in enumerate(GENOTYPES):
        for c in range(gf.COLS):
            src = f"{g}_{c:02d}"
            if not any((STAGE / src).glob("day_*/plant.obj")):
                subprocess.run([sys.executable, str(ROOT / "scripts" / "g69_remesh.py"), str(NEW), str(STAGE), src],
                               check=True, stdin=subprocess.DEVNULL)
            have = sorted((float(f.name[4:]), f) for f in (STAGE / src).glob("day_*"))
            last = int(np.floor(have[-1][0] + 1e-9))
            folder = f"r{r}_c{c}_{g}"
            for d in range(min(last, SPAN) + 1):
                day = OUT / "plants" / folder / gf.day_name(d)
                if not (day / "plant.obj").exists():
                    s = max(f for x, f in have if x <= d + 1e-9)
                    shutil.copytree(s, day, dirs_exist_ok=True)
            p = {"row": r, "col": c, "genotype": g, "new_plant": src, "folder": folder, "last_day": min(last, SPAN),
                 "x": c * gf.PLANT_GAP + float(rng.normal(0, gf.JITTER_M)),
                 "z": r * gf.ROW_GAP + float(rng.normal(0, gf.JITTER_M)), "plane_offset_deg": float(rng.normal(0, gf.PLANE_SD))}
            p["leaf_plane_deg"] = gf.leaf_plane(OUT / "plants" / folder / gf.day_name(p["last_day"]) / "plant.obj")
            p["turn_deg"] = 90. + p["plane_offset_deg"] - p["leaf_plane_deg"]
            plants.append(p)
            print(folder, "last day", p["last_day"], flush=True)
    (OUT / "textures").mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "data" / "textures").glob("*.png"):
        shutil.copy(f, OUT / "textures" / f.name)
    (OUT / "layout.json").write_text(json.dumps({
        "rows": len(GENOTYPES), "cols": gf.COLS, "row_gap_m": gf.ROW_GAP, "plant_gap_m": gf.PLANT_GAP, "span_days": SPAN,
        "generator": "G70 as frozen (final run), new plants of scripts/g70_final_baselines.py", "up": "y", "units": "m",
        "growth_stop": "each plant is held at its last day before the tassel (last_day)", "plants": plants}, indent=1))
    print(len(plants), "plants ->", OUT)


if __name__ == "__main__":
    main()
