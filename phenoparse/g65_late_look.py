"""G65: G64 with the late-season look fixed (the user, 2026-10-21: "early maize looks good, but the later one is the
one that looks really different").

Seen face-on in the same cabinet (scripts/g62_best_view.py fixed the same day: it had picked near edge-on views of
the real plant for some plants), late generated plants (G64) differed from the photos in two ways G64 caused or kept:
1. Older leaves were flattened. G64 moved each leaf's base elevation by the photo - generated difference of the rig
   skeleton pairs, but the skeleton's direction next to the stem is the least reliable part of it (the carved voxels
   merge with the stem there), and the paired sample under-represents leaves hanging close to the stem. The photos
   show the arch (rise, then hang), so G65 moves only the base->tip elevation and the rise (G64's shape targets with
   the base weight 0; the base stays near the leaf's own).
2. The youngest leaves read as a thin bare stem tip: G64 stands them up (photos: base->tip +36-42 deg at rank 1), but
   G51's twist (60-160 deg, by eye) turns an upright blade edge-on. On the photos the top is a bundle of young
   leaves. G65 keeps the top two visible leaves' twist at TOP_TWIST (sign kept).
Everything else is G64 (G60s + G62 + photo shapes + G63 breaks).

usage: as phenoparse.g64_photo_shape (same arguments; MODEL files: G63 breaks, G62 spread, G64 shape).
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g59_leaf_breaks as g59
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62
from phenoparse import g63_break_timing as g63
from phenoparse import g64_photo_shape as g64

WEIGHT = np.array([0., 1., 40.])               # base, chord, rise (G64: 1, 1, 40)
STAY = np.array([.3, .005, .3])                # the base held near the leaf's own through its angle
TOP_TWIST, TOP_RANKS = 15., 2


def apply(written: list[Path], model: dict) -> None:
    old_w, old_s = g64.WEIGHT, g64.STAY
    g64.WEIGHT, g64.STAY = WEIGHT, STAY
    try:
        g64.apply(written, model)
    finally:
        g64.WEIGHT, g64.STAY = old_w, old_s
    for xml in written:
        tree = ET.parse(xml)
        leaves = list(tree.getroot().iter("leaf"))
        vis = [l for l in leaves if float(l.get("leafLength")) >= g24.VISIBLE]
        for l in vis[-TOP_RANKS:]:
            t = float(l.get("leafTwist"))
            l.set("leafTwist", f"{np.sign(t) * min(abs(t), TOP_TWIST) if t else TOP_TWIST:.6f}")
        tree.write(xml)


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, shape: dict, dev: dict | None = None,
             posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    apply(list(written), shape)
    info = g63.apply(list(written), breaks, genotype, seed, plant)
    g21.mesh_all(list(written), get_maize()(str(g59.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g65.json").write_text(json.dumps({"genotype": genotype, "weight": WEIGHT.tolist(), "top_twist": TOP_TWIST}, indent=1))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--breaks", type=Path, required=True)
    ap.add_argument("--spread", type=Path, required=True)
    ap.add_argument("--shape", type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), json.loads(a.breaks.read_text()), json.loads(a.spread.read_text()),
                    json.loads(a.shape.read_text()), dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
