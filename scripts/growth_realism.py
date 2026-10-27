"""Does a generated plant grow like the real one? (the bar before the paper, set 2026-10-21)

A generated plant should differ from the real plant no more than two real plants of the same genotype differ
from each other, trait by trait and stage by stage through the season.

- Generated vs real: each interim test plant (rep 2, never seen in fitting) against every generated plant grown
  from its first scan (5 seeds), on its own scan days before the tassel cut.
- Yardstick: every pair of real plants of one genotype among the consolidated plants of reps 1-3, never a test
  plant and never rep 4, on their shared scan dates before either's tassel cut.

Traits per day, over the visible leaves (>= 20 cm): top attachment height, leaf count, mean leaf length, mean
droop, mean leaf angle, mean leaf width. Gap = median over a stage's days of |a - b|; stages by day since the
first scan: early 0-12, mid 12-24, late 24+. A trait passes when the generated gap is no larger than the
yardstick's median pair gap.

    python scripts/growth_realism.py [METHOD ...]     # default v3s v3sd v3sx
Writes reports/growth_realism.json and reports/growth_realism.md.
"""
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g4d_interim_benchmark as ib  # noqa: E402
from phenoparse import g23_growth_fit as g23  # noqa: E402

TRAITS = {"top": ("top attachment", "cm"), "count": ("leaf count", ""), "length": ("leaf length", "cm"),
          "droop": ("droop", "°"), "angle": ("leaf angle", "°"), "width": ("leaf width", "cm")}
STAGES = {"early": (0., 12.), "mid": (12., 24.), "late": (24., 99.)}
NAMES = {"v3s": "G48 alone", "v3sd": "G50", "v3sx": "G51", "v3_h5_w0.35": "v3", "neural": "neural", "typical": "typical"}


def traits(xml: Path) -> dict:
    leaves = list(ET.parse(xml).getroot().iter("leaf"))
    h = np.cumsum([float(l.get("distance")) for l in leaves])
    get = lambda k: np.array([float(l.get(k)) for l in leaves])
    vis = get("leafLength") >= .2
    if not vis.any():
        return {k: np.nan for k in TRAITS} | {"count": 0., "top": 0.}
    return {"top": 100 * float(h[vis].max()), "count": float(vis.sum()), "length": 100 * float(get("leafLength")[vis].mean()),
            "droop": float(-get("droopiness")[vis].mean()), "angle": float(get("leafAngle")[vis].mean()),
            "width": 100 * float(get("leafWidth")[vis].mean())}


def stage_gaps(days, a: list[dict], b: list[dict]) -> dict:
    out = {}
    for s, (lo, hi) in STAGES.items():
        idx = [i for i, d in enumerate(days) if lo <= d < hi]
        out[s] = {k: float(np.nanmedian([abs(a[i][k] - b[i][k]) for i in idx])) if idx else np.nan for k in TRAITS}
    return out


def yardstick() -> list[dict]:
    cons = sorted(f.stem.replace("g21_consolidated_", "") for f in (ROOT / "reports").glob("g21_consolidated_85-*.json")
                  if "_v" not in f.stem)
    allowed = [p for p in cons if not p.endswith("-4") and p not in ib.HELD]
    by_g = defaultdict(list)
    for p in allowed:
        by_g[p.split("-")[2]].append(p)
    pairs = []
    for g, ps in by_g.items():
        for p, q in itertools.combinations(sorted(ps), 2):
            sp = {f.name.split("_")[2]: (d, f) for d, f in g23.plant_scans(p)}      # by scan date
            sq = {f.name.split("_")[2]: (d, f) for d, f in g23.plant_scans(q)}
            dates = sorted(set(sp) & set(sq))
            if len(dates) < 5:
                continue
            days = [sp[x][0] for x in dates]
            gaps = stage_gaps(days, [traits(sp[x][1] / "plant.xml") for x in dates], [traits(sq[x][1] / "plant.xml") for x in dates])
            pairs.append({"genotype": g, "pair": [p, q], "days": len(dates), "gaps": gaps})
    return pairs


def generated(method: str) -> list[dict]:
    rows = []
    for held in ib.HELD:
        scans = g23.plant_scans(held)
        first = ib.ROOT / f"{method}_s{ib.SEEDS[0]}" / held
        if not (first / "generation.json").exists():
            continue
        days = json.loads((first / "generation.json").read_text())["days"]
        real = [traits(f / "plant.xml") for _, f in scans[:len(days)]]
        for s in ib.SEEDS:
            gen = [traits(ib.ROOT / f"{method}_s{s}" / held / f"day_{d:05.1f}" / "plant.xml") for d in days]
            rows.append({"plant": held, "seed": s, "gaps": stage_gaps(days, gen, real)})
    return rows


def pooled(rows: list[dict]) -> dict:
    return {s: {k: float(np.nanmedian([r["gaps"][s][k] for r in rows])) for k in TRAITS} for s in STAGES}


def main() -> None:
    methods = sys.argv[1:] or ["v3s", "v3sd", "v3sx"]
    pairs = yardstick()
    ref = pooled(pairs)
    out = {"yardstick": {"pairs": pairs, "median": ref}, "methods": {}}
    lines = ["# Does a generated plant grow like the real one?", "",
             "Bar: a generated plant differs from the real plant no more than two real plants of the same genotype do. "
             "Median gaps over a stage's days, pooled (median) over plants and seeds; **bold** = passes (≤ the real pair gap).", "",
             f"Yardstick: {len(pairs)} real same-genotype pairs ({', '.join(sorted({p['genotype'] for p in pairs}))}), "
             "reps 1-3, no test plant, no rep 4. Generated: the 7 interim test plants x 5 seeds, grown from their first scans.", ""]
    for m in methods:
        rows = generated(m)
        if not rows:
            print(f"{m}: no plants yet")
            continue
        out["methods"][m] = {"rows": rows, "median": pooled(rows)}
    head = "| stage | trait | real pair | " + " | ".join(NAMES.get(m, m) for m in out["methods"]) + " |"
    lines += [head, "|" + "---|" * (3 + len(out["methods"]))]
    passes = {m: 0 for m in out["methods"]}
    for s in STAGES:
        for k, (name, unit) in TRAITS.items():
            cells = []
            for m, v in out["methods"].items():
                x = v["median"][s][k]
                ok = x <= ref[s][k]
                passes[m] += ok
                cells.append(f"**{x:.1f}**" if ok else f"{x:.1f}")
            lines.append(f"| {s} | {name} ({unit}) | {ref[s][k]:.1f} | " + " | ".join(cells) + " |" if unit else
                         f"| {s} | {name} | {ref[s][k]:.1f} | " + " | ".join(cells) + " |")
    n = len(STAGES) * len(TRAITS)
    lines += ["", "Passes: " + ", ".join(f"{NAMES.get(m, m)} {passes[m]}/{n}" for m in passes), "",
              "Caveat: the real pairs start from different plants, while a generated plant starts from the test plant's own "
              "first scan, so the early-stage bar is generous. Leaf counts and traits of the real plants come from "
              "reconstructions and carry their errors."]
    (ROOT / "reports" / "growth_realism.json").write_text(json.dumps(out, indent=1))
    (ROOT / "reports" / "growth_realism.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
