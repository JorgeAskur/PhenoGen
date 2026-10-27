"""G30: the generator's rare failures, counted against the real plants (benchmark tails).

Averages hide what length and age conditioning fixed, so this counts, on visible leaves:
- curl: tips curling back past vertical above the lowest leaf (angle + droop below -135 deg,
  where real midribs start to curl back > 30 deg);
- straight: droop above -40 deg, for the top two, ranks 3-6 and the leaves below;
- first day: a new leaf's droop on its first visible day (median and 10th percentile);
- flips: a leaf whose droop straightens by 20 deg or more and then droops 20 deg again;
- jitter: the median day-to-day change of a leaf's droop.

Real plants are the merged (consolidated) sequences; their flips and jitter include
reconstruction noise and are reported, not matched.

usage:
    python -m phenoparse.g30_tail_metrics PLANT ... --generated PATTERN [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import g27_evaluate as g27

CURL = -135.
STRAIGHT = -40.
FLIP = 20.


def tracks_of(seq) -> dict[int, list[tuple[float, float, int]]]:
    out: dict[int, list] = {}
    for d, leaves in seq:
        for r in leaves:
            if r["rank"]:
                out.setdefault(r["track"], []).append((d, r["droopiness"], r["rank"]))
    return out


def flipped(x: np.ndarray, size=FLIP) -> bool:
    low = np.minimum.accumulate(x)
    for i in range(len(x)):
        if x[i] - low[i] >= size and x[i] - x[i:].min() >= size:
            return True
    return False


def metrics(seqs: list) -> dict:
    curl, straight, first, flips, jitter = [], {"top 1-2": [], "ranks 3-6": [], "lower": []}, [], [], []
    for seq in seqs:
        for d, leaves in seq:
            vis = [r for r in leaves if r["rank"]]
            if not vis:
                continue
            lowest = min(vis, key=lambda r: r["height"])
            for r in vis:
                if r is not lowest:
                    curl.append(r["leafAngle"] + r["droopiness"] < CURL)
                key = "top 1-2" if r["rank"] <= 2 else "ranks 3-6" if r["rank"] <= 6 else "lower"
                straight[key].append(r["droopiness"] > STRAIGHT)
        d0 = seq[0][0]
        for t, rows in tracks_of(seq).items():
            rows.sort()
            x = np.array([r[1] for r in rows])
            if rows[0][0] > d0:
                first.append(x[0])
            if len(x) >= 5:
                flips.append(flipped(x))
            for (da, a, _), (db, b, _) in zip(rows, rows[1:]):
                if db > da:
                    jitter.append(abs(b - a) / (db - da))
    nan = float("nan")
    return {"curl": float(np.mean(curl)) if curl else nan,
            **{f"straight {k}": float(np.mean(v)) for k, v in straight.items() if v},
            "first-day droop median": float(np.median(first)) if first else nan,
            "first-day droop p10": float(np.percentile(first, 10)) if first else nan,
            "flips": float(np.mean(flips)) if flips else nan, "jitter deg/day": float(np.median(jitter)) if jitter else nan}


def compare(plants: list[str], pattern: str, seeds=(0,)) -> dict:
    real = metrics([g27.sequence(g27.real_folders(p)) for p in plants])
    per_seed = [metrics([g27.sequence(g27.generated_folders(pattern.replace("{seed}", str(s)), p)) for p in plants])
                for s in seeds]
    gen = {k: (float(np.mean([m[k] for m in per_seed])), float(np.std([m[k] for m in per_seed]))) for k in per_seed[0]}
    shares = [k for k in real if k.startswith(("curl", "straight"))]
    gap = float(sum(abs(gen[k][0] - real[k]) for k in shares))
    return {"real": real, "generated": gen, "share_gap": gap, "seeds": list(seeds), "pattern": pattern}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plants", nargs="+")
    ap.add_argument("--generated", required=True, help="generated folders, with {plant} (and {seed})")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    a = ap.parse_args()
    r = compare(a.plants, a.generated, a.seeds)
    for k, v in r["real"].items():
        g, s = r["generated"][k]
        print(f"  {k:24s} real {v:7.2f}   generated {g:7.2f} ± {s:.2f}")
    print(f"  sum of share gaps (curl + straight): {r['share_gap']:.3f}")


if __name__ == "__main__":
    main()
