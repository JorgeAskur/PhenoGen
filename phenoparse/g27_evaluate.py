"""G27: real vs generated plants, measured in the same descriptor space.

For each plant, its real sequence (consolidated, G21, before the tassel cut) and a generated
sequence on the same days (G24) are compared on:

- trajectories: visible leaf count, top attachment height and median leaf length per day
  (mean absolute error over days, and on the last day);
- traits: each posture trait's distribution (leaf angle, droop, droop exponent, side bend,
  width, length) by leaf group (top 1-2, top 3-4, top 5-6, the rest) and season third, as a
  1-D Wasserstein distance; scaled by the distance from this plant's real leaves to other
  genotypes' real leaves (below 1: the generated plant is closer to its own real plant than
  real plants of other genotypes are);
- leaf arrangement: the two rows' coherence, the angle between them, spread within a row and
  how often the next leaf up is on the other side;
- stability: median day-to-day change of droop and angle on a leaf (real sequences carry
  reconstruction noise, generated ones do not: reported, not scored);
- genotype: a nearest-neighbour classifier on plant-day summaries (with the day), trained on
  real plants, labels the generated plant-days. Accuracy against chance (1 / genotypes).

With replicates (the 80-plant run), ``--held-out`` plants are scored the same way against
their own real sequence, and the classifier is trained on the training plants only.

Synthetic scans (claim 4): ``--real raw`` compares the real scans' own reconstructions with the
reconstructions of synthetic scans of generated plants (``--generated``), and ``--truth`` adds
the reconstruction's error against the generated ground truth.

usage:
    python -m phenoparse.g27_evaluate                            # the seven approved plants
    python -m phenoparse.g27_evaluate PLANT ... --generated DIR_PATTERN --out reports/g27_x.json
    python -m phenoparse.g27_evaluate PLANT ... --real raw --generated RECON_PATTERN --truth GENERATED_PATTERN
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PLANTS = ["85-493-B104-1", "85-488-B65-1", "85-480-B73-1", "85-479-DK8-1", "85-485-CML247-1", "85-492-EP1-1", "85-497-F196-1"]
GENERATED = "data/g24_generated/{plant}_seed0"
OUT = Path("reports/g27_evaluation.json")
RECON = Path("data/g4d_reconstructions")
VISIBLE = .20
TRAITS = ("leafAngle", "droopiness", "droopExponent", "sideBend", "leafWidth", "leafLength")
GROUPS = {"top 1-2": (1, 2), "top 3-4": (3, 4), "top 5-6": (5, 6), "lower": (7, 99)}
THIRDS = ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))


def real_folders(plant: str) -> list[tuple[float, Path]]:
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    return [(r["day"], Path("data/g21_consolidated") / n) for n, r in list(rep["raw"].items())[:cut]]


def real_raw_folders(plant: str) -> list[tuple[float, Path]]:
    """The real scans' own reconstructions (frozen PhenoFrame, not consolidated), before the tassel cut:
    what a synthetic scan's reconstruction is compared with."""
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    return [(r["day"], RECON / n) for n, r in list(rep["raw"].items())[:cut] if (RECON / n / "plant.xml").exists()]


def generated_folders(pattern: str, plant: str) -> list[tuple[float, Path]]:
    return [(float(f.name[4:]), f) for f in sorted(Path(pattern.format(plant=plant)).glob("day_*"))]


def read(folder: Path) -> list[dict]:
    """The scan's leaves with their rank from the top among visible leaves (0 = not visible)."""
    L = list(ET.parse(folder / "plant.xml").getroot().iter("leaf"))
    tracks = json.loads((folder / "tracks.json").read_text()) if (folder / "tracks.json").exists() else list(range(len(L)))
    h = np.cumsum([float(l.get("distance")) for l in L])
    rows = [{"height": float(hh), "track": int(t), **{k: float(l.get(k)) for k in TRAITS},
             "azimuth": float(l.get("leafAzimuthDeg"))} for l, hh, t in zip(L, h, tracks)]
    vis = sorted((r for r in rows if r["leafLength"] >= VISIBLE), key=lambda r: -r["height"])
    for r in rows:
        r["rank"] = 0
    for k, r in enumerate(vis, 1):
        r["rank"] = k
    return rows


def sequence(folders: list[tuple[float, Path]]) -> list[tuple[float, list[dict]]]:
    d0 = folders[0][0]
    return [(d - d0, read(f)) for d, f in folders]


def summary(leaves: list[dict]) -> dict:
    vis = [r for r in leaves if r["rank"]]
    return {"count": len(vis), "top": max((r["height"] for r in vis), default=0.),
            "length": float(np.median([r["leafLength"] for r in vis])) if vis else 0.}


def nearest(seq, day: float) -> list[dict]:
    return min(seq, key=lambda x: abs(x[0] - day))[1]


def trajectories(real, gen) -> dict:
    """Errors on the generated sequence's days, each against the real scan nearest in day."""
    out = {}
    for k in ("count", "top", "length"):
        a = np.array([summary(nearest(real, d))[k] for d, _ in gen])
        b = np.array([summary(leaves)[k] for _, leaves in gen])
        out[k] = {"mae": float(np.mean(np.abs(a - b))), "last_real": float(a[-1]), "last_generated": float(b[-1])}
    return out


def pooled(seq, trait: str, group: tuple[int, int], third) -> np.ndarray:
    span = max(seq[-1][0], 1e-9)
    return np.array([r[trait] for d, leaves in seq if third[0] <= d / span < third[1]
                     for r in leaves if group[0] <= r["rank"] <= group[1]])


def wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    q = np.linspace(.01, .99, 99)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def traits(real, gen, others: list) -> dict:
    """Per trait: Wasserstein real-generated and real-other genotypes, averaged over groups and thirds."""
    out = {}
    for t in TRAITS:
        d_gen, d_other = [], []
        for g in GROUPS.values():
            for third in THIRDS:
                a = pooled(real, t, g, third)
                w = wasserstein(a, pooled(gen, t, g, third))
                o = [wasserstein(a, pooled(s, t, g, third)) for s in others]
                o = [x for x in o if np.isfinite(x)]
                if np.isfinite(w) and o:
                    d_gen.append(w)
                    d_other.append(float(np.mean(o)))
        out[t] = {"to_generated": float(np.mean(d_gen)), "to_other_genotypes": float(np.mean(d_other)),
                  "ratio": float(np.mean(d_gen) / max(np.mean(d_other), 1e-9))}
    return out


def arrangement(seq) -> dict:
    coh, gap, within, alt = [], [], [], []
    wrap = lambda x: (x + 180) % 360 - 180
    for _, leaves in seq:
        vis = sorted((r for r in leaves if r["rank"]), key=lambda r: r["height"])
        if len(vis) < 5:
            continue
        th = np.radians([r["azimuth"] for r in vis])
        coh.append(abs(np.mean(np.exp(2j * th))))
        phi = np.angle(np.mean(np.exp(2j * th))) / 2
        side = np.cos(th - phi) > 0
        if side.sum() >= 2 and (~side).sum() >= 2:
            ma, mb = np.angle(np.mean(np.exp(1j * th[side]))), np.angle(np.mean(np.exp(1j * th[~side])))
            gap.append(abs(wrap(np.degrees(ma - mb))))
            within += list(np.abs(wrap(np.degrees(np.where(side, th - ma, th - mb)))))
        alt.append(np.mean(side[1:] != side[:-1]))
    return {"coherence": float(np.median(coh)), "side_gap_deg": float(np.median(gap)),
            "within_side_deg": float(1.4826 * np.median(within)), "alternation": float(np.median(alt))}


def stability(seq) -> dict:
    by: dict[int, list] = {}
    for d, leaves in seq:
        for r in leaves:
            by.setdefault(r["track"], []).append((d, r["droopiness"], r["leafAngle"]))
    ch = {"droopiness": [], "leafAngle": []}
    for rows in by.values():
        rows.sort()
        for (d0, a0, b0), (d1, a1, b1) in zip(rows, rows[1:]):
            if d1 > d0:
                ch["droopiness"].append(abs(a1 - a0) / (d1 - d0))
                ch["leafAngle"].append(abs(b1 - b0) / (d1 - d0))
    return {k: float(np.median(v)) for k, v in ch.items() if v}


def features(seq) -> np.ndarray:
    """One row per plant-day: day, count, top, median length and width, and median angle/droop
    of the top 1-3 and of the rest."""
    rows = []
    for d, leaves in seq:
        vis = [r for r in leaves if r["rank"]]
        if len(vis) < 3:
            continue
        top = [r for r in vis if r["rank"] <= 3]
        rest = [r for r in vis if r["rank"] > 3] or top
        s = summary(leaves)
        rows.append([d, s["count"], s["top"], s["length"], np.median([r["leafWidth"] for r in vis]),
                     np.median([r["leafAngle"] for r in top]), np.median([r["droopiness"] for r in top]),
                     np.median([r["leafAngle"] for r in rest]), np.median([r["droopiness"] for r in rest])])
    return np.array(rows)


def classify(train: dict[str, list[np.ndarray]], test: dict[str, list[np.ndarray]], k=5) -> dict:
    """k-nearest-neighbour genotype labels for each test plant-day (standardized features)."""
    X = np.vstack([x for v in train.values() for x in v])
    y = np.concatenate([[g] * len(x) for g, v in train.items() for x in v])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    right, total, per = 0, 0, {}
    for g, v in test.items():
        for x in v:
            for row in (x - mu) / sd:
                near = y[np.argsort(((Z - row) ** 2).sum(1))[:k]]
                labels, counts = np.unique(near, return_counts=True)
                hit = labels[np.argmax(counts)] == g
                right += hit
                total += 1
                per.setdefault(g, []).append(hit)
    return {"accuracy": right / max(total, 1), "chance": 1 / len(train),
            "per_genotype": {g: float(np.mean(v)) for g, v in per.items()}}


def fidelity(truth_pattern: str, recon_pattern: str, plants: list[str]) -> dict:
    """The reconstruction against its synthetic scan's ground truth (the generated descriptor):
    per scan, errors of visible leaf count, top attachment and median length, and the median
    angle and droop of the top three and of the rest."""
    err: dict[str, list] = {}
    for p in plants:
        truth = dict(generated_folders(truth_pattern, p))
        for day, folder in generated_folders(recon_pattern, p):
            if day not in truth:
                continue
            t, r = read(truth[day]), read(folder)
            st, sr = summary(t), summary(r)
            for k in ("count", "top", "length"):
                err.setdefault(k, []).append(sr[k] - st[k])
            for name, lo, hi in (("top3", 1, 3), ("rest", 4, 99)):
                for trait in ("leafAngle", "droopiness"):
                    a = [x[trait] for x in t if lo <= x["rank"] <= hi]
                    b = [x[trait] for x in r if lo <= x["rank"] <= hi]
                    if a and b:
                        err.setdefault(f"{trait}_{name}", []).append(float(np.median(b) - np.median(a)))
    return {k: {"bias": float(np.mean(v)), "mae": float(np.mean(np.abs(v))), "n": len(v)} for k, v in err.items()}


def evaluate(plants: list[str], generated=GENERATED, held_out: list[str] | None = None, real_kind="consolidated") -> dict:
    held_out = held_out or []
    folders = real_folders if real_kind == "consolidated" else real_raw_folders
    real = {p: sequence(folders(p)) for p in plants}
    scored = held_out or plants           # with held-out plants, only they are generated and scored
    gen = {p: sequence(generated_folders(generated, p)) for p in scored}
    genotype = lambda p: p.split("-")[2]
    out = {"plants": {}, "generated": generated, "held_out": held_out, "real": real_kind}
    for p in scored:
        others = [real[q] for q in plants if genotype(q) != genotype(p)]
        out["plants"][p] = {"trajectories": trajectories(real[p], gen[p]), "traits": traits(real[p], gen[p], others),
                            "arrangement": {"real": arrangement(real[p]), "generated": arrangement(gen[p])},
                            "stability": {"real": stability(real[p]), "generated": stability(gen[p])}}
    train_plants = [p for p in plants if p not in held_out]
    train: dict[str, list] = {}
    for p in train_plants:
        train.setdefault(genotype(p), []).append(features(real[p]))
    test: dict[str, list] = {}
    for p in (held_out or plants):
        test.setdefault(genotype(p), []).append(features(gen[p]))
    out["genotype_from_generated"] = classify(train, test)
    if held_out:                       # reference: real held-out plants, same classifier
        out["genotype_from_real_held_out"] = classify(train, {genotype(p): [features(real[p])] for p in held_out})
    ratios = {t: float(np.median([v["traits"][t]["ratio"] for v in out["plants"].values()])) for t in TRAITS}
    out["summary"] = {"trait_ratio_median": ratios,
                      "count_mae": float(np.median([v["trajectories"]["count"]["mae"] for v in out["plants"].values()])),
                      "top_mae_m": float(np.median([v["trajectories"]["top"]["mae"] for v in out["plants"].values()])),
                      "length_mae_m": float(np.median([v["trajectories"]["length"]["mae"] for v in out["plants"].values()]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plants", nargs="*", default=PLANTS)
    ap.add_argument("--generated", default=GENERATED, help="generated sequence folder, with {plant}")
    ap.add_argument("--held-out", nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--real", choices=["consolidated", "raw"], default="consolidated",
                    help="raw: the real scans' own reconstructions (to compare with reconstructed synthetic scans)")
    ap.add_argument("--truth", help="with --generated pointing at reconstructions of synthetic scans: the generated"
                                    " sequences they were carved from, with {plant} (adds the reconstruction's errors)")
    a = ap.parse_args()
    res = evaluate(a.plants, a.generated, a.held_out, a.real)
    if a.truth:
        res["reconstruction_of_generated"] = fidelity(a.truth, a.generated, a.plants)
        print("reconstruction vs ground truth (bias / MAE):",
              {k: f"{v['bias']:+.2f}/{v['mae']:.2f}" for k, v in res["reconstruction_of_generated"].items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    s = res["summary"]
    print(f"trajectories (median over plants): count MAE {s['count_mae']:.2f} leaves, top MAE {100 * s['top_mae_m']:.1f} cm,"
          f" median length MAE {100 * s['length_mae_m']:.1f} cm")
    print("trait distance generated / other genotypes (median over plants; < 1 = closer than other genotypes):")
    print("  " + "  ".join(f"{t} {v:.2f}" for t, v in s["trait_ratio_median"].items()))
    for p, v in res["plants"].items():
        ar, ag = v["arrangement"]["real"], v["arrangement"]["generated"]
        print(f"  {p:18s} rows {ar['side_gap_deg']:.0f}|{ag['side_gap_deg']:.0f} deg, coherence {ar['coherence']:.2f}|{ag['coherence']:.2f},"
              f" droop change/day {v['stability']['real']['droopiness']:.1f}|{v['stability']['generated']['droopiness']:.1f}")
    c = res["genotype_from_generated"]
    print(f"genotype from generated plant-days: {c['accuracy']:.2f} (chance {c['chance']:.2f}) {c['per_genotype']}")
    if "genotype_from_real_held_out" in res:
        c = res["genotype_from_real_held_out"]
        print(f"genotype from real held-out plant-days: {c['accuracy']:.2f}")
    print(a.out)


if __name__ == "__main__":
    main()
