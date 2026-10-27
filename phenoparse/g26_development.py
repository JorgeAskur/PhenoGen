"""G26: leaf development fitted on PhenoFrame leaf tracks, for the hybrid generator.

The collaborator's L-system ties a leaf's growth to its internode in a way that crowds the
visible top leaves (gaps 2/5/12 cm below the top against real 5/11/17), and its fits trade
that against plant height and leaf count. So the generator is a hybrid (the user's choice,
2026-10-16): the L-system says which leaves are visible each day (appearance, count, the start
leaves' drop) and how high the top leaf attaches; this model, fitted on the consolidated
sequences (G21) before the tassel, says where the others attach and how long every leaf is:

- **Spacing.** The gap between consecutive visible leaves by rank from the top and plant stage
  (real: 4-7 cm near the top, 7-10 cm lower in the late season). Heights are built down from
  the top leaf, then each leaf's height is made non-decreasing over time (a leaf only rises).
- **Final length by node position** (0 = lowest leaf of the season, 1 = highest): short at the
  bottom (~29 cm), longest in the middle (63-68 cm), a little shorter at the top (56 cm).
- **Growth after a leaf becomes visible:** first seen at 68% of its final length, 86% at 4 days;
  the top four leaves are still growing in the whorl and are capped at the real lengths for
  their rank from the top (39/45/50/52 cm). A leaf only grows.
- **Genotype scales** for length and spacing (one plant per genotype so far).

usage:
    python -m phenoparse.g26_development            # fit on the complete plants -> reports/g26_development.json
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .g21_consolidate import monotone_heights

OUT = Path("reports/g26_development.json")
PLANTS = ["85-493-B104-1", "85-488-B65-1", "85-480-B73-1", "85-479-DK8-1", "85-485-CML247-1", "85-492-EP1-1", "85-497-F196-1"]
RANKS = 10                            # gaps by rank from the top; lower ranks share rank 10's
STAGES = (5., 15., 30.)               # centres of the stage bins 0-10, 10-20, 20-40 days
POSITIONS = (0., .2, .4, .6, .8, 1.)  # knots of the final-length profile
AGES = (0., 2., 4., 6., 9., 14., 20.)  # knots of the growth curve after first sighting
CAP_QUANTILE = .65                    # the stage cap: a high-ish quantile of the top-rank lengths at that stage (median left late top leaves 2-6 cm short)
LENGTH_SD = .08                       # a leaf's final length around the profile (log scale)
VISIBLE = .20                         # a scan sees a leaf from about this length
YOUNG_RANKS = 4                       # the top leaves are still growing: real 39/45/50/52 cm at ranks 1-4
CAP_RANKS = 6                         # ... and by plant stage: real ranks 1-2 grow from 29 to 46 cm over the
                                      # season, ranks 3-4 from 34 to 62 (a cap by rank alone kept every top
                                      # leaf 38-47 cm all season: too long early, too short late)


def plant_sequence(plant: str):
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    for n in list(rep["raw"])[:cut]:
        f = Path("data/g21_consolidated") / n
        L = list(ET.parse(f / "plant.xml").getroot().iter("leaf"))
        yield (rep["raw"][n]["day"], json.loads((f / "tracks.json").read_text()),
               np.cumsum([float(l.get("distance")) for l in L]), np.array([float(l.get("leafLength")) for l in L]))


def phyllotaxis(plant: str) -> dict:
    """The plant's leaf arrangement, from the consolidated sequence (yaw removed), on scans with
    at least 5 visible leaves:
    - plane_sd_deg: robust SD of the leaves' deviation from a straight plane (DK8-1 15 ... EP1-1 31);
    - side_gap_deg: the angle between the two leaf rows; they are not opposite but lean toward one
      open side (median per plant 149-164 deg);
    - side_sd_deg: robust SD of a leaf's deviation from its own row (11-36);
    - bend_toward: share of leaves whose side bend turns the tip toward the open side (+ side bend
      turns it toward smaller azimuths; B73-1 0.86 ... F196-1 0.47);
    - azimuth_drift_deg: median drift of a leaf from its first direction (mostly about 10);
    - plane_turn_deg: how far the plane turns from the first to the last six scans (0-31; the largest
      single change, used before, was mostly noise of the few-leaf early scans: 16-54)."""
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    wrap = lambda x: (x + 180) % 360 - 180
    axial = lambda d: float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(d))))) / 2)
    dev, drift, first, planes, gaps, within, toward = [], [], {}, [], [], [], []
    for n in list(rep["raw"])[:cut]:
        f = Path("data/g21_consolidated") / n
        tr = json.loads((f / "tracks.json").read_text())
        L = list(ET.parse(f / "plant.xml").getroot().iter("leaf"))
        az = np.array([(float(l.get("leafAzimuthDeg")) - rep["raw"][n]["yaw"]) % 360 for l in L])
        for t, a in zip(tr, az):
            drift.append(abs(wrap(a - first.setdefault(t, a))))
        vis = np.array([float(l.get("leafLength")) >= VISIBLE for l in L])
        if vis.sum() < 5:
            continue
        a, sb = az[vis], np.array([float(l.get("sideBend")) for l in L])[vis]
        phi = axial(a)
        dev += list((a - phi + 90) % 180 - 90)
        planes.append(phi)
        side = np.cos(np.radians(a - phi)) > 0
        if side.sum() < 2 or (~side).sum() < 2:
            continue
        ma, mb = (float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(a[m])))))) for m in (side, ~side))
        gaps.append(abs(wrap(ma - mb)))
        opening = (mb + wrap(ma - mb) / 2) % 360
        for m, c in ((side, ma), (~side, mb)):
            within += list(wrap(a[m] - c))
            toward += list(-np.sign(sb[m]) * np.sign(wrap(opening - c)))
    turn = abs(wrap(2 * (axial(planes[-6:]) - axial(planes[:6])))) / 2
    return {"plane_sd_deg": float(1.4826 * np.median(np.abs(dev))), "side_gap_deg": float(np.median(gaps)),
            "side_sd_deg": float(1.4826 * np.median(np.abs(within))), "bend_toward": float(np.mean(np.array(toward) > 0)),
            "azimuth_drift_deg": float(np.median(drift)), "plane_turn_deg": float(turn)}


def stage_bin(day: float) -> int:
    return 0 if day < 10 else 1 if day < 20 else 2


def fit(plants=PLANTS) -> dict:
    gaps = {(r, b): [] for r in range(1, RANKS + 1) for b in range(3)}
    young = {r: [] for r in range(1, YOUNG_RANKS + 1)}
    young_stage = {(r, b): [] for r in range(1, CAP_RANKS + 1) for b in range(3)}
    gap_by_plant: dict[str, list] = {}
    growth, finals = [], []
    for plant in plants:
        tracks = {}
        seq = list(plant_sequence(plant))
        first = seq[0][0]
        for day, tr, h, ln in seq:
            o = np.argsort(-h)
            for r, a in enumerate(o[:YOUNG_RANKS], 1):
                young[r].append(ln[a])
            for r, a in enumerate(o[:CAP_RANKS], 1):
                young_stage[(r, stage_bin(day))].append(ln[a])
            for r, (a, b) in enumerate(zip(o, o[1:]), 1):
                gaps[(min(r, RANKS), stage_bin(day))].append(h[a] - h[b])
                gap_by_plant.setdefault(plant, []).append((min(r, RANKS), stage_bin(day), h[a] - h[b]))
            for t, hh, ll in zip(tr, h, ln):
                tracks.setdefault(t, []).append((day, hh, ll))
        order = sorted(tracks, key=lambda t: np.median([x[1] for x in tracks[t]]))
        for i, t in enumerate(order):
            v = sorted(tracks[t])
            final = max(x[2] for x in v)
            if len(v) >= 6:
                finals.append((plant, i / max(len(order) - 1, 1), final))
                if v[0][0] > first + 1e-6:
                    growth += [(d - v[0][0], ll / final) for d, _, ll in v]
    table = np.array([[float(np.median(gaps[(r, b)])) if len(gaps[(r, b)]) >= 5 else np.nan for b in range(3)]
                      for r in range(1, RANKS + 1)])
    for r in range(RANKS):                     # fill empty cells from the nearest stage bin of the same rank
        row = table[r]
        if np.isnan(row).any():
            ok = np.flatnonzero(~np.isnan(row))
            table[r] = np.interp(range(3), ok, row[ok]) if len(ok) else np.nanmedian(table, 0)
    G = np.array(growth)
    curve = [float(np.median(G[(G[:, 0] >= a - .5) & (G[:, 0] < a + 1.5), 1])) for a in AGES]
    curve = list(np.maximum.accumulate(curve))
    F = np.array([(x, L) for _, x, L in finals])
    halfwidth = .1
    profile = [float(np.median(F[np.abs(F[:, 0] - x) <= halfwidth + 1e-9, 1])) for x in POSITIONS]
    per_plant: dict[str, list[dict]] = {}
    for plant in plants:
        Fp = np.array([(x, L) for q, x, L in finals if q == plant])
        length_scale = float(np.median(Fp[:, 1] / np.interp(Fp[:, 0], POSITIONS, profile)))
        Gp = gap_by_plant[plant]
        gap_scale = float(np.median([gg / table[r - 1, b] for r, b, gg in Gp if table[r - 1, b] > 0]))
        per_plant.setdefault(plant.split("-")[2], []).append(
            {"length_scale": length_scale, "gap_scale": gap_scale, **phyllotaxis(plant)})
    # a genotype's value is the median over its plants (with replicates, the last plant used to
    # overwrite the others)
    genotypes = {g: {k: float(np.median([r[k] for r in rows])) for k in rows[0]} | {"plants": len(rows)}
                 for g, rows in per_plant.items()}
    # the cap by rank and stage: a high quantile (a cap, not a typical length), never shorter at a later stage
    stage_caps = [list(np.maximum.accumulate([float(np.quantile(young_stage[(r, b)], CAP_QUANTILE)) if young_stage[(r, b)]
                                               else np.nan for b in range(3)])) for r in range(1, CAP_RANKS + 1)]
    return {"plants": plants, "young_length_by_rank_m": [float(np.median(young[r])) for r in range(1, YOUNG_RANKS + 1)],
            "young_length_by_rank_stage_m": stage_caps,
            "gap_table_m": table.tolist(), "gap_ranks": RANKS, "gap_stage_centres_days": list(STAGES),
            "growth_curve_ages_days": list(AGES), "growth_curve_fraction": curve,
            "length_profile_positions": list(POSITIONS), "length_profile_m": profile, "genotypes": genotypes,
            "gap_spread": float(np.median([abs(np.log(gg / table[r - 1, b])) for p in plants for r, b, gg in gap_by_plant[p]
                                           if gg > 0 and table[r - 1, b] > 0]) * 1.4826)}


def gap(model: dict, rank: int, day: float, scale: float = 1.) -> float:
    """Expected gap below the leaf at ``rank`` from the top on ``day`` (interpolated across stages)."""
    row = np.array(model["gap_table_m"][min(rank, model["gap_ranks"]) - 1])
    return scale * float(np.interp(day, model["gap_stage_centres_days"], row))


def final_length(model: dict, position: float, scale: float = 1.) -> float:
    return scale * float(np.interp(position, model["length_profile_positions"], model["length_profile_m"]))


def grown_fraction(model: dict, age: float) -> float:
    """Length as a share of the final one, ``age`` days after the leaf is first visible."""
    curve = np.array(model["growth_curve_fraction"]) / model["growth_curve_fraction"][-1]
    return float(np.interp(age, model["growth_curve_ages_days"], curve))


def develop(model: dict, genotype: str, days: np.ndarray, present: list[list[str]], top: np.ndarray, bottom: np.ndarray,
            node: dict[str, float], start: dict[str, tuple[float, float]], rng) -> tuple[dict, dict]:
    """Heights and lengths of every leaf on every day.

    ``present[k]``: the visible leaves on day k, bottom to top; ``top[k]`` and ``bottom[k]``: the
    top and lowest visible leaves' attachment heights that day (from the L-system, which fits
    both); ``node``: each leaf's node position (0..1); ``start``: the start plant's leaves,
    id -> (height, length) on day 0, kept exactly. The leaves between top and bottom are spaced
    by the real gap pattern (by rank from the top and stage), stretched to the span.
    Returns {leaf: {day index: height}} and {leaf: {day index: length}}."""
    g = model["genotypes"].get(genotype, {"length_scale": 1., "gap_scale": 1.})
    noise = {}                                   # a per-leaf gap factor: plants are not medians
    height: dict[str, dict] = {}
    for k, ids in enumerate(present):
        if not ids:
            continue
        if k == 0 and all(l in start for l in ids):
            for lid in ids:
                height.setdefault(lid, {})[k] = start[lid][0]
            continue
        down = list(reversed(ids))               # top first
        w = np.array([gap(model, r, days[k]) * noise.setdefault(lid, float(np.exp(rng.normal(0, model["gap_spread"] * .5))))
                      for r, lid in enumerate(down[:-1], 1)])
        span = max(top[k] - bottom[k], .01 * len(w))
        h = top[k] - np.r_[0., np.cumsum(w)] * (span / w.sum() if len(w) else 0.)
        for lid, hh in zip(down, h):
            height.setdefault(lid, {})[k] = float(hh)
    for lid, by_day in height.items():          # a leaf only rises
        ks = sorted(by_day)
        for k, v in zip(ks, monotone_heights([by_day[k] for k in ks])):
            by_day[k] = float(max(v, .01))
    for k, ids in enumerate(present):           # keep the order up the stem, at least 1 cm apart
        prev = -1.
        for lid in ids:
            height[lid][k] = max(height[lid][k], prev + .01)
            prev = height[lid][k]
    length: dict[str, dict] = {}
    for lid in height:
        ks = sorted(height[lid])
        seen = days[ks[0]]
        final = final_length(model, node[lid], g["length_scale"]) * float(np.exp(rng.normal(0, LENGTH_SD)))
        if lid in start:          # a start leaf is young: it grows from its day-0 length to the profile's
            final = max(start[lid][1], final)
        for k in ks:
            frac = grown_fraction(model, days[k] - seen)
            rank = len(present[k]) - present[k].index(lid)
            L = final * frac if lid not in start else start[lid][1] + (final - start[lid][1]) * (frac - grown_fraction(model, 0)) / max(1 - grown_fraction(model, 0), 1e-9)
            if "young_length_by_rank_stage_m" in model and rank <= len(model["young_length_by_rank_stage_m"]):
                cap = float(np.interp(days[k], STAGES, model["young_length_by_rank_stage_m"][rank - 1])) * g["length_scale"]
                L = min(L, max(cap, start[lid][1] if lid in start else 0.))   # still growing in the whorl
            elif rank <= YOUNG_RANKS and "young_length_by_rank_m" in model:
                L = min(L, model["young_length_by_rank_m"][rank - 1] * g["length_scale"])
            length.setdefault(lid, {})[k] = float(L)
    for lid, by_day in length.items():            # a leaf only grows
        ks = sorted(by_day)
        for k, v in zip(ks, np.maximum.accumulate([by_day[k] for k in ks])):
            by_day[k] = float(v)
    return height, length


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plants", nargs="*", default=PLANTS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    model = fit(a.plants)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(model, indent=1))
    print("gap table (cm), ranks 1-10 x stages 5/15/30 d:")
    for r, row in enumerate(model["gap_table_m"], 1):
        print(f"  {r:2d}: " + "  ".join(f"{100 * v:5.1f}" for v in row))
    print("growth after first sighting:", np.round(model["growth_curve_fraction"], 2))
    print("final length profile (cm):", np.round(100 * np.array(model["length_profile_m"]), 0))
    print("genotypes:", {g: {k: round(v, 2) for k, v in s.items()} for g, s in model["genotypes"].items()})
    print("gap spread (log, robust SD):", round(model["gap_spread"], 3))


if __name__ == "__main__":
    main()
