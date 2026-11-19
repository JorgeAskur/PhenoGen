"""The generator's last step: move a grown plant onto its genotype's mean curves and add the within-genotype spread.

Shrinkage and the parts shared by all genotypes pull the genotypes together, so after a plant is grown:
1. Mean correction (data/genotype_refine/mean_correction.json). For each genotype and trait, the difference between
   the mean curve of its 3 training plants and the mean curve of 20 generated plants, on days 3-36 every 3 days
   (log ratio for top attachment, leaf length and width; difference for leaf angle and droop; leaf count is left to
   the L-system). Droop gets only the genotype's departure from the mean over genotypes. The correction ramps from 0
   on day 0 to its day-9 value, so every plant still starts as its real seedling, and is held after day 36.
2. Within-genotype spread (data/genotype_refine/spread.json). sigma = sqrt(max(0, W_real - W_gen)) per trait, the
   training plants' pooled within-genotype variance beyond the generated plants'. Size traits get one lasting offset
   per plant, ramped from 0 on day 0 to full on day 9, so plants never shrink. Posture traits drift as an
   Ornstein-Uhlenbeck path with a 3-day correlation time. The draws come from the plant folder's name (sha256), so a
   folder name always gives the same plant.

Both steps edit every leaf of every day in plant.xml and plant_seen.xml: leafAngle + angle (never pushed out of
[0, 90]), droopiness - droop (never turned positive), leafWidth x exp(width), leafLength x exp(length), stem spacing
(leaf distance) x exp(top). Then plant.obj is rebuilt from plant.xml. Days, leaf tracks and seeds are unchanged.

Both tables were fitted on the training plants only (replicates 1-3).

    python scripts/genotype_refine.py PLANT_DIR [PLANT_DIR ...] [--genotype G]   # refine grown plants in place
"""
import argparse
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

TABLES = ROOT / "data" / "genotype_refine"
MEAN = TABLES / "mean_correction.json"
SPREAD = TABLES / "spread.json"
DONE = "refined.json"
SIZE, POSTURE = ("top", "length", "width"), ("angle", "droop")
TRAITS = ("angle", "droop", "width", "length", "top")
START = 9.        # both steps ramp from 0 on day 0 to full on day 9
TAU = 3.          # posture drift correlation time, days
EMERGE_DISTANCE = .005   # the whorl marker's distance (phenoparse.g66_leaf_life.EMERGE_DISTANCE)


def genotype_curves(table: dict, genotype: str) -> dict:
    """The genotype's correction curves; 'A-B@t' (blend_genotypes.py) blends A's and B's at share t of B."""
    G = table["genotypes"]
    if genotype in G:
        return G[genotype]
    if "@" in genotype:
        pair, t = genotype.rsplit("@", 1)
        a, b = pair.split("-", 1)
        s = float(t)
        return {k: ((1 - s) * np.array(G[a][k]) + s * np.array(G[b][k])).tolist() for k in G[a]}
    raise SystemExit(f"no mean correction for genotype {genotype}")


def at(grid: list, curve: list, day: float) -> float:
    grid, c = np.array(grid), np.array(curve)
    keep = grid >= START
    return float(np.interp(day, np.concatenate([[0.], grid[keep]]), np.concatenate([[0.], c[keep]])))


def correct_xml(path: Path, cor: dict) -> None:
    """Step 1 on one file."""
    tree = ET.parse(path)
    for l in tree.getroot().iter("leaf"):
        a0 = float(l.get("leafAngle"))
        lo, hi = min(0., a0), max(90., a0)
        l.set("leafAngle", f"{min(hi, max(lo, a0 + cor['angle'])):.6f}")
        d0 = float(l.get("droopiness"))
        l.set("droopiness", f"{min(max(0., d0), d0 - cor['droop']):.6f}")
        l.set("leafWidth", f"{float(l.get('leafWidth')) * np.exp(cor['width']):.6f}")
        l.set("leafLength", f"{float(l.get('leafLength')) * np.exp(cor['length']):.8f}")
        l.set("distance", f"{float(l.get('distance')) * np.exp(cor['top']):.8f}")
    tree.write(path)


def draws(name: str, days: list, spread: dict) -> dict:
    """Step 2's offsets per day {trait: value}: size, one ramped lasting draw; posture, an Ornstein-Uhlenbeck path."""
    seed = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 2 ** 32
    rng = np.random.default_rng([seed, 153])
    tr = spread["traits"]
    z = {k: float(rng.normal()) for k in SIZE}
    ou = {k: 0. for k in POSTURE}
    out, prev = {}, 0.
    for d in days:
        for k in POSTURE:
            rho = math.exp(-(d - prev) / TAU)
            ou[k] = rho * ou[k] + math.sqrt(1 - rho ** 2) * tr[k]["sigma"] * float(rng.normal())
        prev = d
        ramp = min(1., d / START)
        out[d] = {**{k: ramp * tr[k]["sigma"] * z[k] for k in SIZE}, **dict(ou)}
    return out


def spread_xml(path: Path, e: dict, marker: float) -> None:
    """Step 2 on one file; the whorl marker's distance is not a stem spacing and stays."""
    tree = ET.parse(path)
    for l in tree.getroot().iter("leaf"):
        a0 = float(l.get("leafAngle"))
        lo, hi = min(0., a0), max(90., a0)
        l.set("leafAngle", f"{min(hi, max(lo, a0 + e['angle'])):.6f}")
        d0 = float(l.get("droopiness"))
        l.set("droopiness", f"{min(max(0., d0), d0 - e['droop']):.6f}")
        l.set("leafWidth", f"{float(l.get('leafWidth')) * math.exp(e['width']):.6f}")
        l.set("leafLength", f"{float(l.get('leafLength')) * math.exp(e['length']):.8f}")
        dist = float(l.get("distance"))
        if abs(dist - marker) >= 1e-8:
            l.set("distance", f"{dist * math.exp(e['top']):.8f}")
    tree.write(path)


def maize():
    from phenoparse import g69_hang_arc as g69
    from phenoparse.maize_api import get_maize
    return get_maize()(str(g69.DLL))


def refine(plant: Path, genotype: str | None = None, mesh: bool = True, engine=None) -> bool:
    """Refine one grown plant folder in place (day_*/ folders). Returns False if it was already refined."""
    plant = Path(plant)
    if (plant / DONE).exists():
        return False
    if genotype is None:
        genotype = json.loads((plant / "generation.json").read_text())["genotype"]
    table = json.loads(MEAN.read_text())
    curves = genotype_curves(table, genotype)
    spread = json.loads(SPREAD.read_text())
    days = sorted(plant.glob("day_*"))
    e = draws(plant.name, [float(d.name[4:]) for d in days], spread)
    xmls = []
    for day in days:
        d = float(day.name[4:])
        cor = {k: at(table["grid"], curves[k], d) for k in TRAITS}
        marker = float(f"{EMERGE_DISTANCE * math.exp(cor['top']):.8f}")
        for f in ("plant.xml", "plant_seen.xml"):
            if (day / f).exists():
                correct_xml(day / f, cor)
                spread_xml(day / f, e[d], marker)
        xmls.append(day / "plant.xml")
    if mesh:
        from phenoparse import g21_consolidate as g21
        g21.mesh_all(xmls, engine or maize())
    (plant / DONE).write_text(json.dumps({"genotype": genotype, "spread_name": plant.name}, indent=1))
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plants", nargs="+", type=Path)
    ap.add_argument("--genotype", help="default: the plant's generation.json")
    ap.add_argument("--no-mesh", action="store_true", help="leave plant.obj as grown")
    a = ap.parse_args()
    engine = None if a.no_mesh else maize()
    for p in a.plants:
        print(p, "refined" if refine(p, a.genotype, not a.no_mesh, engine) else "already refined", flush=True)


if __name__ == "__main__":
    main()
