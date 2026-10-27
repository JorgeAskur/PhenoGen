"""G48: the growth fit (G23) taught the end of vegetative growth, so generated plants stop at a real height.

The growth model is fitted only on scans before each plant's tassel cut (G20, which errs early by up to a
week), so nothing told it when the stem stops: a generated EP1 kept its 13 leaves from day 22 but its top
leaf rose ~10 cm a day to 2.70 m by day 36, while real EP1 top leaves level off at ~1.2-1.5 m about ten days
after the cut. The L-system can stop (total phytomers, organ expansion); the fit had no data saying where.
Two additions, nothing else changed:

- **the leaf-only week**: scans up to EXTRA_DAYS after the cut join the ordinary targets (the tassel shows
  5-10 days after the cut, G20; at the cut every checked plant showed only leaves);
- **the final height**: the plant's top-leaf height once growth has stopped, the median over its frozen
  reconstructions LATE_FROM..LATE_TO days after the cut of the highest leaf (``top_leaf``: a tassel read as a
  leaf sits far above the leaves below it and is dropped; the median ignores the odd miss); the grown plant is held
  to it at LATE_DAYS after the cut (sigma SIGMA_LATE, wider than a scan's: the estimate is rougher), and its
  visible leaves may not exceed the last real count by more than COUNT_SLACK (no new leaves after flowering).

G23 is not edited: ``plant_scans``, ``real_targets`` and ``loss`` are swapped while its own ``fit`` and
``evaluate`` run (as G38 swaps G24's ``rank_shape``). Late targets are repeated ``every`` times so G23's
every-nth thinning keeps each one.

usage:
    python -m phenoparse.g48_flowering_stop final PLANT [PLANT ...]          # final heights, for checking
    python -m phenoparse.g48_flowering_stop fit PLANT [PLANT ...] --genotype G [--evals N] [--every K] [--hybrid]
           [--loss-model G46_MODEL] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

from . import g23_growth_fit as g23
from . import g27_evaluate as g27

EXTRA_DAYS = 4.                 # leaf-only scans after the cut
LATE_FROM, LATE_TO = 7., 30.    # days after the cut whose top leaves give the final height
LATE_DAYS = (10., 17., 24.)     # days after the cut at which the grown plant is held to it
MIN_SEEN = .20                  # m: leaves this long count in a late scan (the reconstruction's own threshold)
TOP_GAP = .25                   # m: a top entry this far above the next leaf is a tassel read as a leaf
SIGMA_LATE = .10                # m
COUNT_SLACK = 2
OUT = Path("data/g48_growth_fit")


def scan_days(plant: str) -> tuple[list[tuple[float, str]], int]:
    """All scans as (day since the first scan, folder name) and the tassel cut (scans before it)."""
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    raw = [(r["day"], n) for n, r in rep["raw"].items()]
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    return raw, cut


def cut_day(plant: str) -> float:
    raw, cut = scan_days(plant)
    return raw[cut - 1][0]


def extended_scans(plant: str) -> list[tuple[float, Path]]:
    """``g23.plant_scans`` with the leaf-only days after the cut."""
    raw, cut = scan_days(plant)
    last = raw[cut - 1][0] + EXTRA_DAYS
    return [(d, g23.CONS / n) for d, n in raw if d <= last + 1e-9]


def final_top(plant: str) -> dict:
    """The top-leaf height once growth has stopped (see the module notes)."""
    raw, cut = scan_days(plant)
    c = raw[cut - 1][0]
    tops = []
    for d, n in raw:
        if c + LATE_FROM <= d <= c + LATE_TO and (g27.RECON / n / "plant.xml").exists():
            t = top_leaf(g27.read(g27.RECON / n))
            if t is not None:
                tops.append(t)
    return {"top": float(np.median(tops)) if tops else float("nan"), "scans": len(tops),
            "iqr": float(np.subtract(*np.percentile(tops, [75, 25]))) if tops else float("nan"), "cut_day": c}


def top_leaf(leaves: list[dict]) -> float | None:
    """The highest real leaf of a late scan. A tassel read as a leaf sits far above the leaves below it
    (EP1-1 after its tassel: 2.0 m over 1.6 m, EP1-2 1.8 m over 1.2 m; real top leaves 5-20 cm apart), so a top
    entry more than TOP_GAP above the next is dropped (up to twice)."""
    h = sorted((r["height"] for r in leaves if r["leafLength"] >= MIN_SEEN), reverse=True)
    for _ in range(2):
        if len(h) > 1 and h[0] - h[1] > TOP_GAP:
            h = h[1:]
    return h[0] if h else None


_ORIGINAL = {"plant_scans": g23.plant_scans, "real_targets": g23.real_targets, "loss": g23.loss}


def targets(plant: str, every: int = 3) -> list[dict]:
    """G23's targets on the extended scans, then the late final-height targets (each ``every`` times)."""
    real = _ORIGINAL["real_targets"](plant)          # runs on the swapped (extended) plant_scans
    f = final_top(plant)
    late = [{"day": f["cut_day"] + d, "top": f["top"], "bottom": 0., "count": real[-1]["count"], "leaves": [],
             "survivors": 0, "late": True} for d in LATE_DAYS] if np.isfinite(f["top"]) else []
    pad = (-len(real)) % every                         # so the first late target falls on a kept index
    filler = real[-pad:] if pad else []
    return real + filler + [t for t in late for _ in range(every)]


def loss(real: list[dict], grown: list[dict], skip=(), sigma=None) -> tuple[float, dict]:
    """G23's loss on the ordinary targets plus the final height and the leaf-count ceiling on the late ones."""
    pairs = list(zip(real, grown))
    total, parts = _ORIGINAL["loss"]([r for r, _ in pairs if not r.get("late")], [g for r, g in pairs if not r.get("late")],
                                     skip, sigma)
    late = [(r, g) for r, g in pairs if r.get("late")]
    if late:
        top = float(np.mean([g23.huber((g["top"] - r["top"]) / SIGMA_LATE) for r, g in late]))
        cnt = float(np.mean([g23.huber(max(g["count"] - r["count"] - COUNT_SLACK, 0) / g23.SIGMA["count"]) for r, g in late]))
        parts = {**parts, "final_top": top, "final_count": cnt}
        total += top + cnt
    return total, parts


@contextlib.contextmanager
def taught(every: int = 3, schedule: list[float] | None = None):
    """G23 with the extended scans and late targets; with ``schedule`` (G46's day of loss of each start leaf,
    lowest first) the start leaves are lost one by one while it fits, instead of G23's one-step drop, so the
    leaf appearance rate is not fitted to make up for leaves the real plants have already lost."""
    from . import g46_genotype_calibration as g46
    dropped = g23.dropped
    g23.plant_scans = extended_scans
    g23.real_targets = lambda plant: targets(plant, every)
    g23.loss = loss
    if schedule is not None:
        g23.dropped = g46.gradual_dropped(schedule, 0.)
    try:
        yield
    finally:
        g23.plant_scans = _ORIGINAL["plant_scans"]
        g23.real_targets = _ORIGINAL["real_targets"]
        g23.loss = _ORIGINAL["loss"]
        g23.dropped = dropped


def fit(plants: list[str], genotype: str, evals=1500, every=3, hybrid=True, log=None, save: Path | None = None,
        schedule: list[float] | None = None) -> dict:
    with taught(every, schedule):
        result = g23.fit(plants, genotype, evals, every, log=log, hybrid=hybrid)
    result["objective"] = "hybrid" if hybrid else "full"
    result["start_leaf_loss"] = schedule                # None: G23's one-step drop (start_drop_share/day)
    if save:                                            # the fit is the slow part: keep it before evaluating
        save.write_text(json.dumps(result, indent=1))
    with taught(1, schedule):                           # every target once (repeats would break increasing times)
        result["evaluation"] = {"fitted": g23.evaluate(plants, genotype, result["parameters"])}
    result["flowering_stop"] = {"extra_days": EXTRA_DAYS, "late_from": LATE_FROM, "late_to": LATE_TO, "late_days": LATE_DAYS,
                                "sigma_late": SIGMA_LATE, "count_slack": COUNT_SLACK,
                                "final_top": {p: final_top(p) for p in plants}}
    return result


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "final":
        for p in sys.argv[2:]:
            f = final_top(p)
            print(f"{p:18s} cut day {f['cut_day']:5.1f}  final top leaf {f['top']:.2f} m (IQR {f['iqr']:.2f}, {f['scans']} scans)")
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fit")
    ap.add_argument("plants", nargs="+")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--evals", type=int, default=1500)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--loss-model", type=Path, help="a G46 model file: fit with its start-leaf loss schedule")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    path = a.out_dir / f"{a.genotype}_{'+'.join(a.plants)}.json"
    schedule = json.loads(a.loss_model.read_text())["schedules"][a.genotype] if a.loss_model else None
    result = fit(a.plants, a.genotype, a.evals, a.every, a.hybrid, log=sys.stdout, save=path.with_suffix(".partial.json"),
                 schedule=schedule)
    path.write_text(json.dumps(result, indent=1))
    path.with_suffix(".partial.json").unlink(missing_ok=True)
    print(path)


if __name__ == "__main__":
    main()
