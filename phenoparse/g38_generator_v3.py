"""G38: generator v3 = v2 (G31 plant draws, the frozen G24) with each start leaf held longer and leaf width
within a plant tightened.

The neural baseline's regrowth gain over v2 (interim 0.815 against 0.874) is mostly early in the
season (first third 0.54 against 0.67): it carries each start leaf's own reading forward, while G24
fades a start leaf from its measured angle, droop and droop exponent to its rank's real distribution
within five days, and its width and side bend revert to the mean with the posture model's
correlation time (width 7 days). Keeping more of the plant's *mean* character (G36) made regrowth
worse, so the gain is per leaf. Second, across one day's leaves v2's widths spread 0.72 trait-SD,
real 0.39 (neural 0.43).

- ``hold`` (days): a trusted start leaf fades to its rank's distribution over ``hold`` days instead
  of five, and width and side bend wander with a correlation time of at least ``hold`` days. With
  hold = 5 the fade is G24's and the correlation times are unchanged (width 7.4 d, side bend 29 d).
- ``width_scale``: scales the leaf-level spread of width (the posture model's ``s`` and ``tau``),
  calibrated on the training plants so a day's leaves spread as much as real ones (``calibrate``).

G24 is not edited: the fade enters through ``rank_shape``'s ``weight`` argument, which this module
recomputes from the leaf's age while G24 runs (and restores after); the rest goes through the posture
parameters G24 is handed. hold = 5 and width_scale = 1 reproduce v2 byte for byte.

usage:
    python -m phenoparse.g38_generator_v3 PLANT --genotype G --params FIT --seed S --out DIR --hold H --width-scale W
           [--span D] [--variation F] [--posture F] [--development F]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from . import g23_growth_fit as g23
from . import g24_generator as g24
from . import g31_plant_variation as g31

G24_FADE = 5.                          # days: G24's fade of a start leaf (shape_leaf)
HELD = ("leafWidth", "sideBend")       # traits whose correlation time is at least ``hold``


def settings(tp: dict, hold: float, width_scale: float) -> dict:
    tp = copy.deepcopy(tp)
    for t in HELD:
        tp[t]["ell"] = max(tp[t]["ell"], hold)
    w = tp["leafWidth"]
    w["s"], w["tau"] = w["s"] * width_scale, w["tau"] * width_scale
    return tp


def held_rank_shape(hold: float):
    original = g24.rank_shape

    def rank_shape(trait, p, path, mean, age, ranks, weight, *args, **kw):
        w = np.asarray(weight, float)
        if np.min(w) < 1:                  # a trusted start leaf (G24: clip(days since its first day / 5))
            a = np.asarray(age, float)
            w = np.clip((a - a[0]) / hold, 0, 1)
        return original(trait, p, path, mean, age, ranks, w, *args, **kw)
    return original, rank_shape


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             hold: float, width_scale: float, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    e = g31.effects(variation, seed)
    tp = g24.time_params(posture, genotype=None if "genotype" in g24.ABLATE else genotype)
    params2, dev2, tp2 = g31.apply(e, params, dev, settings(tp, hold, width_scale), genotype)
    original, patched = held_rank_shape(hold)
    g24.rank_shape = patched
    try:
        written = g24.generate(plant, genotype, params2, days, seed, out, tp=tp2, dev=dev2, posture=posture)
    finally:
        g24.rank_shape = original
    (out / "plant_effects.json").write_text(json.dumps({"effects": e, "hold": hold, "width_scale": width_scale,
                                                        "emission_interval_days": params2["emission_interval_days"],
                                                        "genotype": (dev2 or {}).get("genotypes", {}).get(genotype)}, indent=1))
    return written


def width_spread(folders: list[tuple[float, Path]]) -> float:
    """Mean over days of the SD of log leaf width across the day's visible leaves."""
    from . import g27_evaluate as g27
    sds = []
    for _, leaves in g27.sequence(folders):
        w = [np.log(r["leafWidth"]) for r in leaves if r["rank"]]
        if len(w) > 2:
            sds.append(float(np.std(w)))
    return float(np.mean(sds))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True, help="a G23 fit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hold", type=float, required=True)
    ap.add_argument("--width-scale", type=float, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    dev = json.loads(a.development.read_text())
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()), a.hold,
                    a.width_scale, dev=dev, posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
