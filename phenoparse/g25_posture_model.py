"""G25: the over-time posture model, refit for the generator.

G18 was fitted on the tracker's raw labels. Swaps inflate how much a leaf seems to change,
and that model put none of a leaf's lasting difference into a per-leaf offset (tau = 0),
so generated leaves wandered (B104-1: one leaf went 53 -> 18 -> -8 deg in a month). This refits
the same model (mean curve + per-leaf offset + OU + random walk, Student-t noise) on:
- **repaired identities**: G21's labels (swaps, vanished-leaf and dropped-leaf repairs) on
  the readings each scan actually saw, before the tassel cut;
- **rank from the top** as extra predictors (ranks 1..``TOP``): real young leaves stay upright
  in the whorl, and rank from the top, not age, says where a leaf is in it.

usage:
    python -m phenoparse.g25_posture_model [PLANT ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import g18_time_model as g18
from .g17_leaf_tracker import plant_scans

TOP = 6
OUT = Path("reports/g25_posture_model.json")
PLANTS = ["85-493-B104-1", "85-488-B65-1", "85-480-B73-1", "85-479-DK8-1", "85-485-CML247-1", "85-492-EP1-1", "85-497-F196-1"]
POSE = ("leafWidth", "leafAngle", "droopiness", "droopExponent", "sideBend", "azimuth")


def top_onehot(rank: np.ndarray) -> np.ndarray:
    return np.column_stack([(rank == k).astype(float) for k in range(1, TOP + 1)])


STAGE_KNOT = 20.               # plant stage: days since the plant's first scan, linear with a hinge here


def stage(day: np.ndarray) -> np.ndarray:
    return np.column_stack([day, np.maximum(day - STAGE_KNOT, 0)])


def design(leaf: g18.Leaf) -> np.ndarray:
    """G18's basis, rank from the top (the whorl), the plant's stage (late in the season the real
    plants turn compact, with erect upper leaves) and the leaf's log length on the day: real short
    leaves sit flatter (corr(log length, angle) = +0.44) and droop differently, and without it a
    short generated leaf can take a long leaf's droop and curl into a hook."""
    return np.column_stack([g18.design(leaf), top_onehot(leaf.top_rank), stage(leaf.day), leaf.y["leafLength"]])


def leaves_of(plant: str) -> list[g18.Leaf]:
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    scans = plant_scans(plant)[:cut]
    rows = []
    for sc in scans:
        r = rep["raw"][sc.name]
        order = np.argsort(-sc.height)
        rank = np.empty(len(sc.height), int)
        rank[order] = np.arange(1, len(sc.height) + 1)
        for i, t in enumerate(r["tracks"]):
            if not r["kept"][i]:
                continue
            rows.append({"day": sc.day, "track": int(t), "rank": int(rank[i]), "bottom": int(len(sc.height) - rank[i] + 1),
                         "height": float(sc.height[i]),
                         "azimuth": float((sc.azimuth[i] - r["yaw"]) % 360),
                         **{k: float(sc.traits[k][i]) for k in ("leafLength", "leafWidth", "leafAngle", "droopiness",
                                                               "droopExponent", "sideBend")}})
    top = max(r["height"] for r in rows)
    first_day = min(r["day"] for r in rows)
    by: dict[int, list] = {}
    for r in rows:
        by.setdefault(r["track"], []).append(r)
    out = []
    for t, rs in by.items():
        if len(rs) < g18.MIN_OBS:
            continue
        rs.sort(key=lambda r: r["day"])
        day = np.array([r["day"] for r in rs])
        y = {k: np.asarray(f(np.array([r[k] for r in rs], float)), float) for k, f in g18.TRAITS.items()}
        lf = g18.Leaf(plant, t, day, day - day[0], float(np.median(y["height"])) / top,
                      bool(day[0] <= first_day + 1e-6), y, np.array([r["rank"] for r in rs]))
        lf.bottom = np.array([r["bottom"] for r in rs])
        out.append(lf)
    return out


def along_stem(plants: list[str], trait: str, fit: dict) -> dict:
    """How a leaf's residual (reading minus the mean curve) carries to the leaf above it on the
    same day (lag-1 correlation up the stem), and the spread of plant means against the spread
    of leaves within a plant: real neighbouring leaves look alike, and plants differ."""
    pairs, plant_means, within = [], [], []
    beta = np.array(fit["beta"])
    for plant in plants:
        leaves = consolidated_leaves(plant)     # the same basis as the (consolidated) mean curve
        by_day: dict[float, list] = {}
        means = []
        for lf in leaves:
            r = lf.y[trait] - design(lf) @ beta
            means.append(float(np.mean(r)))
            within += list(r - np.mean(r))
            for d, h, x in zip(lf.day, lf.y["height"], r):
                by_day.setdefault(round(float(d), 3), []).append((h, x))
        plant_means.append(np.mean(means))
        for rows in by_day.values():
            rows.sort()
            pairs += [(a[1], b[1]) for a, b in zip(rows, rows[1:])]
    pairs = np.array(pairs)
    leaf_means_var = float(np.var([m for m in plant_means]))
    return {"rho": float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]), "pairs": len(pairs),
            "plant_sd": float(np.sqrt(leaf_means_var)), "leaf_sd": float(np.std(np.concatenate([pairs[:, 0], pairs[:, 1]])))}


def consolidated_leaves(plant: str) -> list[g18.Leaf]:
    """The same leaves from the consolidated sequence (G21: anchored to the real scan, swaps
    repaired): the best estimate of each leaf's posture, which a generated plant should match."""
    import xml.etree.ElementTree as ET
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    rows = []
    for n in list(rep["raw"])[:cut]:
        f = Path("data/g21_consolidated") / n
        tr = json.loads((f / "tracks.json").read_text())
        L = list(ET.parse(f / "plant.xml").getroot().iter("leaf"))
        h = np.cumsum([float(l.get("distance")) for l in L])
        vis = np.array([float(l.get("leafLength")) >= .2 for l in L])
        order = np.argsort(-np.where(vis, h, -1))
        rank = np.empty(len(L), int)
        rank[order] = np.arange(1, len(L) + 1)
        bottom = np.empty(len(L), int)
        bottom[np.argsort(h)] = np.arange(1, len(L) + 1)
        for t, l, hh, r, b in zip(tr, L, h, rank, bottom):
            rows.append({"day": rep["raw"][n]["day"], "track": int(t), "rank": int(r), "bottom": int(b), "height": float(hh),
                         "azimuth": (float(l.get("leafAzimuthDeg")) - rep["raw"][n]["yaw"]) % 360,
                         **{k: float(l.get(k)) for k in ("leafLength", "leafWidth", "leafAngle", "droopiness",
                                                        "droopExponent", "sideBend")}})
    top = max(r["height"] for r in rows)
    first_day = min(r["day"] for r in rows)
    by: dict[int, list] = {}
    for r in rows:
        by.setdefault(r["track"], []).append(r)
    out = []
    for t, rs in by.items():
        if len(rs) < g18.MIN_OBS:
            continue
        rs.sort(key=lambda r: r["day"])
        day = np.array([r["day"] for r in rs])
        y = {k: np.asarray(f(np.array([r[k] for r in rs], float)), float) for k, f in g18.TRAITS.items()}
        lf = g18.Leaf(plant, t, day, day - day[0], float(np.median(y["height"])) / top,
                      bool(day[0] <= first_day + 1e-6), y, np.array([r["rank"] for r in rs]))
        lf.bottom = np.array([r["bottom"] for r in rs])
        out.append(lf)
    return out


def consolidated_mean(plants: list[str], trait: str) -> list[float]:
    """The mean curve (least squares, same design) fitted on the consolidated sequences."""
    X, Y = [], []
    for plant in plants:
        for lf in consolidated_leaves(plant):
            y = lf.y[trait]
            m = np.isfinite(y)
            X.append(design(lf)[m])
            Y.append(y[m])
    return np.linalg.lstsq(np.vstack(X), np.concatenate(Y), rcond=None)[0].tolist()


RANK_SHAPES = 7                 # residual quantiles for ranks 1..6 from the top, and 7+ together
LENGTH_BW = .15                 # length window (log) of the readings a leaf's value is read from
# a young leaf in the top three ranks (first week) read as drooping past -180 deg, i.e. a 40 cm leaf
# rolled into a loop: the whorl's leaves misfit as one, not a real posture (39 of 1,971 readings;
# 8% of new top leaves' first three days). Old lower leaves that deep hang folded and are kept.
WHORL_RANKS, WHORL_DAYS, WHORL_DROOP = 3, 7., -180.
BOTTOM_KEYS = 4                 # below the top six, readings are told apart by place from the bottom: 1, 2, 3, 4+


def shape_key(top_rank, bottom):
    """The group a reading's value is drawn from: rank from the top for the top six leaves, else
    TOP + place from the bottom (7 = the lowest leaf ... 10 = fourth from the bottom and up). With
    ranks 7+ pooled, the lowest leaves' deep droop (p10 -172 deg) went to leaves in the lower
    middle (generated 4th-5th from the bottom: -123 deg, 17% rolled) while the generated lowest
    leaf drooped too little."""
    t, b = np.asarray(top_rank, int), np.asarray(bottom, int)
    return np.where(t <= TOP, t, TOP + np.minimum(b, BOTTOM_KEYS))
QUANTILES = np.linspace(.02, .98, 25)


def residual_shapes(cons_leaves: list[g18.Leaf], trait: str, fit: dict) -> dict:
    """The real residual distribution (consolidated reading minus the mean curve) by rank from the
    top: not one symmetric spread. At the top it is split between the erect spike (23% of top
    leaves barely droop) and drooping leaves; further down almost no leaf is straight (1-8%)."""
    beta = np.array(fit["beta"])
    by_rank = {r: [] for r in range(1, RANK_SHAPES + 1)}
    values = {r: [] for r in range(1, RANK_SHAPES + 1)}
    by_genotype: dict[str, dict[int, list]] = {}
    table = []
    offsets = genotype_offsets(cons_leaves, trait, fit)
    for lf in cons_leaves:
        r = lf.y[trait] - design(lf) @ beta
        g = offsets.get(lf.plant.split("-")[2], 0.)
        keys = shape_key(lf.top_rank, lf.bottom)
        for rk, x, y, logl, age, key in zip(lf.top_rank, r, lf.y[trait], lf.y["leafLength"], lf.age, keys):
            if np.isfinite(x):
                by_rank[min(int(rk), RANK_SHAPES)].append(float(x))
                values[min(int(rk), RANK_SHAPES)].append(float(y - g))      # the value, genotype removed
                by_genotype.setdefault(lf.plant.split("-")[2], {}).setdefault(min(int(rk), RANK_SHAPES), []).append(float(y))
                if not (trait == "droopiness" and rk <= WHORL_RANKS and age <= WHORL_DAYS and y < WHORL_DROOP):
                    table.append([int(key), round(float(logl), 4), round(float(y - g), 4),
                                  round(float(np.log1p(age)), 4), int(lf.at_start)])
    return {"quantiles": QUANTILES.tolist(),
            "by_rank": {str(r): np.quantile(v, QUANTILES).tolist() for r, v in by_rank.items() if len(v) >= 20},
            "value_by_rank": {str(r): np.quantile(v, QUANTILES).tolist() for r, v in values.items() if len(v) >= 20},
            # each genotype's own median by rank (and how many readings): its top and lower leaves
            # differ from the pool in their own way, which one offset cannot express
            "genotype_rank_median": {g: {str(r): [float(np.median(v)), len(v)] for r, v in d.items()} for g, d in by_genotype.items()},
            "pooled_sd": float(np.std(np.concatenate([v for v in by_rank.values() if v]))),
            # every reading as (shape_key, log length, value less the genotype's offset, log(1 + age), present
            # at the first scan): the generator reads a leaf's value off the readings of its rank, length
            # and age. By rank alone a 70 cm leaf took a 35 cm leaf's upright base and -180 deg droop and
            # curled into a ring, and a new top leaf took the top rank's most drooped readings on its
            # first day (real new leaves: -77 deg, deepening to -117 by 25 days)
            "value_table": table}


def conditional_standing(rank: np.ndarray, logl: np.ndarray, value: np.ndarray, bw=LENGTH_BW) -> np.ndarray:
    """Each reading's standing (0..1) among the readings of its rank and similar length."""
    u = np.empty(len(value))
    for i in range(len(value)):
        m = rank == rank[i]
        w = np.exp(-.5 * ((logl[m] - logl[i]) / bw) ** 2)
        u[i] = (w[value[m] < value[i]].sum() + .5 * w[value[m] == value[i]].sum()) / w.sum()
    return u


def droop_exponent_rho(cons_leaves: list[g18.Leaf], offsets_droop: dict, offsets_exp: dict) -> float:
    """Correlation of droop and droop exponent among leaves of the same rank and length (normal
    scores of their standings): real leaves that droop more bend more evenly (+0.2..0.3), where
    sampling the two apart gave 0 and some hooked tips."""
    from scipy.stats import norm
    rows = []
    for lf in cons_leaves:
        g = lf.plant.split("-")[2]
        for rk, logl, d, e in zip(lf.top_rank, lf.y["leafLength"], lf.y["droopiness"], lf.y["droopExponent"]):
            if np.isfinite(d) and np.isfinite(e):
                rows.append([min(int(rk), RANK_SHAPES), logl, d - offsets_droop.get(g, 0.), e - offsets_exp.get(g, 0.)])
    a = np.array(rows)
    ud = conditional_standing(a[:, 0], a[:, 1], a[:, 2])
    ue = conditional_standing(a[:, 0], a[:, 1], a[:, 3])
    return float(np.corrcoef(norm.ppf(np.clip(ud, .01, .99)), norm.ppf(np.clip(ue, .01, .99)))[0, 1])


def genotype_offsets(leaves: list[g18.Leaf], trait: str, fit: dict) -> dict:
    """Each genotype's mean residual from the pooled mean curve (leaf means averaged per plant,
    then per genotype): real B104-1's lower leaves, for one, stay more upright than the pool."""
    if trait == "azimuth":
        return {}
    series, _ = g18.residuals(leaves, trait, np.array(fit["beta"]), design_fn=design)
    per_plant: dict[str, list] = {}
    for lf, (_, r) in zip(leaves, series):
        if len(r):
            per_plant.setdefault(lf.plant, []).append(float(np.mean(r)))
    per_genotype: dict[str, list] = {}
    for plant, v in per_plant.items():
        per_genotype.setdefault(plant.split("-")[2], []).append(float(np.mean(v)))
    return {g: float(np.mean(v)) for g, v in per_genotype.items()}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plants", nargs="*", default=PLANTS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    plants = a.plants
    leaves = [lf for p in plants for lf in leaves_of(p)]
    cons_leaves = [lf for p in plants for lf in consolidated_leaves(p)]   # offsets on the mean curve's basis
    out = {"plants": plants, "leaves": len(leaves), "top_ranks": TOP,
           "design": "G18 basis (1, age, age hinges at 3/7/14/28/50 d, position, at_start) + one-hot rank from top 1..6"
                     " + plant stage (day since first scan, hinge at 20 d) + log leaf length",
           "traits": {}}
    old = json.loads(Path("reports/g18_time_model.json").read_text())["traits"]
    for trait in POSE:
        fit = g18.fit_trait(leaves, trait, design_fn=design)
        if trait != "azimuth":
            # the mean curve from the consolidated sequences (what a generated plant should look like:
            # the raw readings drooped short leaves ~18 deg less); the day-to-day dynamics from the raw
            fit["beta_raw"] = fit["beta"]
            fit["beta"] = consolidated_mean(plants, trait)
        out["traits"][trait] = {"fit": fit, "genotype_offset": genotype_offsets(cons_leaves, trait, fit)}
        if trait != "azimuth":
            out["traits"][trait]["along_stem"] = along_stem(plants, trait, fit)
            out["traits"][trait]["residual_shape"] = residual_shapes(cons_leaves, trait, fit)
            print("    along the stem:", {k: round(v, 3) for k, v in out["traits"][trait]["along_stem"].items()})
        o = old[trait]["fit"]
        print(f"{trait:14s} tau {o['tau']:.3g} -> {fit['tau']:.3g}   s {o['s']:.3g} -> {fit['s']:.3g}   ell {o['ell']:.3g} -> {fit['ell']:.3g}"
              f"   q {o['q']:.3g} -> {fit['q']:.3g}   sigma {o['sigma']:.3g} -> {fit['sigma']:.3g}", flush=True)
        if fit["beta"]:
            print("    rank-from-top effects 1..6:", np.round(fit["beta"][-TOP:], 2))
            print("    genotype offsets:", {g: round(v, 3) for g, v in out["traits"][trait]["genotype_offset"].items()})
    out["droop_exponent_rho"] = droop_exponent_rho(cons_leaves, out["traits"]["droopiness"]["genotype_offset"],
                                                   out["traits"]["droopExponent"]["genotype_offset"])
    print("droop / droop exponent correlation within rank and length:", round(out["droop_exponent_rho"], 3))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print(a.out)


if __name__ == "__main__":
    main()
