"""G57: G53 with G46's gradual loss of the start leaves.

Why (2026-10-21, leave-one-out fold 1): generated plants show fewer visible leaves than the real plants as the
season goes on (-0.3 at day 12, -0.8 at day 30, -1.8 at day 36 on the fold's training plants), and their lowest
visible leaf rises from 11 to 24 cm where the real one stays at 12-17 cm. The generator still uses G23's step:
the lowest ``start_drop_share`` of the start leaves are all lost on ``start_drop_day``. G46's ``loss`` part
replaces the step with each genotype's real schedule (each start leaf, from the lowest up, is lost on the day its
training plants last show it, shifted per plant by a draw with the real plant-to-plant spread). Nothing else
changes: G53 (posture by rank and stage, lengths), G52 (height curve), G51 (twist, fold), G50 (alternation), G48.

usage:
    python -m phenoparse.g57_gradual_loss PLANT --genotype G --params FIT --seed S --out DIR --model MODEL
           --loss-model G46_MODEL [--span D] [--variation F] [--posture F] [--development F]
G46_MODEL: ``g46_genotype_calibration estimate`` on the training plants (schedules, loss_shift_sd).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g46_genotype_calibration as g46
from phenoparse import g53_stage_posture as g53


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, loss_model: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    original = g46.generate

    def with_loss(plant_, genotype_, params_, days_, seed_, out_, variation_, model_, parts=(), **kw):
        return original(plant_, genotype_, params_, days_, seed_, out_, variation_, loss_model, ("loss",), **kw)

    g46.generate = with_loss
    try:
        written = g53.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    finally:
        g46.generate = original
    (out / "g57.json").write_text(json.dumps({"loss_schedule": loss_model["schedules"][genotype],
                                              "loss_shift_sd": loss_model["loss_shift_sd"]}, indent=1))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--loss-model", type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()), json.loads(a.loss_model.read_text()),
                    dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
