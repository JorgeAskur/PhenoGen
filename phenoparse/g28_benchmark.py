"""G28: the generator benchmark in descriptor space, with the standard generative-model metrics.

A plant-day is its visible leaves (>= 20 cm) from the top down, each with attachment height,
length, width, angle, droop, droop exponent and side bend. Leaf direction is left out: pots
stand at arbitrary rotations. Two plant-days are compared rank by rank, each trait scaled by
its spread over real leaves (robust SD), plus a fixed cost per leaf present in one only.
Two plants (sequences) are compared on ``POINTS`` days spread over their season (by the
fraction of the season before the tassel, each side's nearest scan).

On that distance:
- MMD: mean over real plants of the distance to the closest generated plant (lower is better);
- COV: share of real plants that are the closest real plant of some generated plant (coverage:
  a generator making one kind of plant covers few);
- 1-NNA: leave-one-out 1-nearest-neighbour accuracy telling real from generated (50% = they
  cannot be told apart, 100% = always);
and the reference scale: real plant to a replicate of its genotype (the floor: plants of one
genotype differ that much) and to plants of other genotypes (the ceiling).

usage:
    python -m phenoparse.g28_benchmark --regrow REAL_PLANT:GENERATED_DIR ... --references PLANT ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import g27_evaluate as g27

TRAITS = ("height", "leafLength", "leafWidth", "leafAngle", "droopiness", "droopExponent", "sideBend")
MISSING = 2.                       # cost of a leaf present in one plant-day only (in trait-SD units)
POINTS = 10                        # days compared per pair of plants


def load(folders: list[tuple[float, Path]]) -> list[tuple[float, np.ndarray]]:
    """A sequence as (season fraction, visible leaves x TRAITS, top first)."""
    seq = g27.sequence(folders)
    span = max(seq[-1][0], 1e-9)
    out = []
    for d, leaves in seq:
        vis = sorted((r for r in leaves if r["rank"]), key=lambda r: r["rank"])
        out.append((d / span, np.array([[r[t] for t in TRAITS] for r in vis]).reshape(-1, len(TRAITS))))
    return out


def scales(sequences: list) -> np.ndarray:
    """Each trait's robust spread over every real leaf reading (1.4826 x MAD)."""
    X = np.vstack([leaves for seq in sequences for _, leaves in seq if len(leaves)])
    return 1.4826 * np.median(np.abs(X - np.median(X, 0)), 0) + 1e-9


def day_distance(a: np.ndarray, b: np.ndarray, sc: np.ndarray) -> float:
    k = max(len(a), len(b))
    if k == 0:
        return 0.
    n = min(len(a), len(b))
    matched = np.abs(a[:n] - b[:n]) / sc
    return float((matched.mean(1).sum() + MISSING * (k - n)) / k)


def distance(A, B, sc: np.ndarray, points: int = POINTS) -> float:
    fa, fb = np.array([f for f, _ in A]), np.array([f for f, _ in B])
    return float(np.mean([day_distance(A[int(np.argmin(np.abs(fa - f)))][1], B[int(np.argmin(np.abs(fb - f)))][1], sc)
                          for f in np.linspace(0, 1, points)]))


def population(real: list, generated: list, sc: np.ndarray) -> dict:
    """MMD, COV and 1-NNA between a set of real and a set of generated plants."""
    D_rg = np.array([[distance(r, g, sc) for g in generated] for r in real])
    D_rr = np.array([[distance(r, s, sc) for s in real] for r in real])
    D_gg = np.array([[distance(g, h, sc) for h in generated] for g in generated])
    mmd = float(D_rg.min(1).mean())
    cov = len(set(D_rg.argmin(0))) / len(real)
    # 1-NNA over real and generated together, leave one out
    n, m = len(real), len(generated)
    D = np.block([[D_rr, D_rg], [D_rg.T, D_gg]])
    np.fill_diagonal(D, np.inf)
    labels = np.r_[np.zeros(n), np.ones(m)]
    nna = float(np.mean(labels[np.argmin(D, 1)] == labels))
    return {"mmd": mmd, "cov": cov, "1nna": nna, "real": n, "generated": m}


def regrowth(pairs: list[tuple[str, str]], references: list[str]) -> dict:
    """Each (real plant, generated sequence): the distance to its own real plant, against the
    reference distances from that real plant to a replicate of its genotype and to other genotypes."""
    genotype = lambda p: p.split("-")[2]
    real = {p: load(g27.real_folders(p)) for p in {p for p, _ in pairs} | set(references)}
    sc = scales(list(real.values()))
    rows = []
    for p, gen in pairs:
        G = load(g27.generated_folders(gen, p) if "{plant}" in gen else
                 [(float(f.name[4:]), f) for f in sorted(Path(gen).glob("day_*"))])
        same = [q for q in references if q != p and genotype(q) == genotype(p)]
        other = [q for q in references if genotype(q) != genotype(p)]
        rows.append({"plant": p, "generated": gen, "to_own_real": distance(real[p], G, sc),
                     "replicate_floor": float(np.mean([distance(real[p], real[q], sc) for q in same])) if same else None,
                     "other_genotypes": float(np.mean([distance(real[p], real[q], sc) for q in other])) if other else None})
    return {"scales": dict(zip(TRAITS, sc.tolist())), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regrow", nargs="+", default=[], help="REAL_PLANT:GENERATED_DIR")
    ap.add_argument("--references", nargs="+", default=[], help="real plants for the floor and ceiling")
    ap.add_argument("--out", type=Path, default=Path("reports/g28_benchmark.json"))
    a = ap.parse_args()
    res = regrowth([tuple(x.split(":", 1)) for x in a.regrow], a.references)
    a.out.write_text(json.dumps(res, indent=1))
    for r in res["rows"]:
        f = lambda v: f"{v:.2f}" if v is not None else "-"
        print(f"{r['plant']:18s} to own real {r['to_own_real']:.2f}   replicate floor {f(r['replicate_floor'])}"
              f"   other genotypes {f(r['other_genotypes'])}   ({r['generated']})")


if __name__ == "__main__":
    main()
