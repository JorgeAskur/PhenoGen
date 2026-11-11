"""G80: genotype-level checks on the G70 final split (reps 1-3 of 20 genotypes train, rep 4 held out).

Reads frozen outputs only (no generation, no tuning):
- real: the 80 consolidated plants (g27.real_folders, before the tassel);
- regrowth: each held-out seedling regrown from its first scan, 5 seeds (ours = data/g70_final/f4/gen_g70,
  neural/typical = data/g70_final/baselines/<m>_s<k>);
- new: 20 new plants per genotype per method, started from the training seedlings (data/g70_final/baselines/new).
- ours_v32: the same generator with re-estimated per-plant spreads (G86/G88): new plants data/g86_spread_fit/final,
  regrowth data/g88_v32/regrow.
Generated days read plant_seen.xml where present (what the reconstruction would see), as the benchmark does.

Per plant, six traits (growth_realism.traits) are interpolated onto days 3, 6, ..., 36 (no extrapolation).

1. Ranking: Spearman over genotypes, per trait and day, between a method's genotype means and the held-out real
   plants (rep 4). References: the mean of the 3 real training plants, and one real training plant.
2. Differences: genotype pairs whose real difference is clear on all 4 real plants (|t| > 2); the share a method's
   new plants get the same sign, and the slope of generated vs real difference over those pairs (1 = same size,
   < 1 = genotypes pulled together). The 4 real plants include the 3 training plants, so this one is in-sample.
3. Variance split: share of plant-to-plant variance that lies between genotypes (one-way ANOVA estimator),
   real (4 plants per genotype) vs each method's new plants (20 per genotype).
Intervals: 1,000 bootstrap draws of genotypes.

    python scripts/g80_genotype_level.py        # -> reports/g80_genotype_level.{json,md}
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g70_final as fin  # noqa: E402
import growth_realism as gr  # noqa: E402
from phenoparse import g27_evaluate as g27  # noqa: E402

h = fin.h
R = fin.FOLD
BASE = ROOT / "data" / "g70_final" / "baselines"
CACHE = ROOT / "data" / "g80_genotype_level" / "traits.json"
REPORT = ROOT / "reports" / "g80_genotype_level"
METHODS = ["ours", "ours_v32", "ours_v33", "ours_v34", "neural", "typical"]
# ours = the frozen G70 generator; ours_v32 = the same code with G86's re-estimated per-plant spreads (G88);
# ours_v33 = v3.2 + height_sd 0.134 (G89 fit), new plants with independent seeds per genotype (G90)
# ours_v34 = v3.3 + leaf emission and leaf width recalibrated on the training plants (G92)
REGROW_DIR = {"ours": lambda p, s: h.gen_dir(R) / f"{p}_s{s}",
              "ours_v32": lambda p, s: ROOT / "data" / "g88_v32" / "regrow" / f"{p}_s{s}",
              "ours_v33": lambda p, s: ROOT / "data" / "g90_independent" / "v33" / "regrow" / f"{p}_s{s}",
              "ours_v34": lambda p, s: ROOT / "data" / "g92_final" / "v34" / "regrow" / f"{p}_s{s}",
              "neural": lambda p, s: BASE / f"neural_s{s}" / p, "typical": lambda p, s: BASE / f"typical_s{s}" / p}
NEW_DIR = {"ours": BASE / "new" / "ours", "ours_v32": ROOT / "data" / "g86_spread_fit" / "final",
           "ours_v33": ROOT / "data" / "g90_independent" / "v33" / "new",
           "ours_v34": ROOT / "data" / "g92_final" / "v34" / "new",
           "neural": BASE / "new" / "neural", "typical": BASE / "new" / "typical"}
SEEDS = range(5)
GRID = np.arange(3., 37., 3.)
TRAITS = list(gr.TRAITS)
STAGES = {"early": (0., 12.), "mid": (12., 24.), "late": (24., 99.)}
BOOT = 1000
MIN_G = 10


def xml(folder: Path) -> Path:
    seen = folder / "plant_seen.xml"
    return seen if seen.exists() else folder / "plant.xml"


def read(folders: list[tuple[float, Path]]) -> dict:
    rows = [gr.traits(xml(f)) for _, f in folders]
    return {"days": [d for d, _ in folders], **{k: [r[k] for r in rows] for k in TRAITS}}


def gen_folders(d: Path) -> list[tuple[float, Path]]:
    return [(float(f.name[4:]), f) for f in sorted(d.glob("day_*"))]


def load() -> dict:
    """Real plants and every method's regrowth and new plants, cached; a method is added to the cache once all its
    sequences exist (so v3.2 joins when G88 has finished), and METHODS is cut to the methods present."""
    training, held = fin.split(R)
    out = json.loads(CACHE.read_text()) if CACHE.exists() else {
        "training": training, "held": held, "real": {}, "regrow": {}, "new": {}}
    changed = False
    if not out["real"]:
        for p in sorted(p for ps in training.values() for p in ps) + sorted(held.values()):
            out["real"][p] = read(g27.real_folders(p))
        changed = True
    for m in METHODS:
        if m in out["new"] and out["new"][m]:
            continue
        reg = [[REGROW_DIR[m](p, s) for s in SEEDS] for p in held.values()]
        news = [d for d in sorted(NEW_DIR[m].glob("*_*")) if (d / "generation.json").exists()]
        if not all((d / "generation.json").exists() for ds in reg for d in ds) or len(news) < 20 * len(held):
            continue
        out["regrow"][m] = {p: [read(gen_folders(d)) for d in ds] for p, ds in zip(held.values(), reg)}
        out["new"][m] = {d.name: read(gen_folders(d)) for d in news}
        print(m, len(out["new"][m]), "new plants", flush=True)
        changed = True
    if changed:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(out))
    METHODS[:] = [m for m in METHODS if out["new"].get(m)]
    return out


def grid(seq: dict) -> np.ndarray:
    """Traits on GRID (days x traits); nan outside the plant's own days."""
    d = np.array(seq["days"])
    out = np.full((len(GRID), len(TRAITS)), np.nan)
    for j, k in enumerate(TRAITS):
        v = np.array(seq[k], float)
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            out[:, j] = np.where((GRID >= d[ok].min()) & (GRID <= d[ok].max()), np.interp(GRID, d[ok], v[ok]), np.nan)
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_G:
        return np.nan
    a, b = rankdata(x[ok]), rankdata(y[ok])
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def per_day(fn, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """fn over genotypes (axis 0) for each day x trait: X, Y are genotypes x days x traits."""
    return np.array([[fn(X[:, t, j], Y[:, t, j]) for j in range(X.shape[2])] for t in range(X.shape[1])])


def stage_mean(a: np.ndarray) -> dict:
    """days x traits -> {stage: {trait: mean}, 'all': ...}"""
    out = {}
    for s, (lo, hi) in {**STAGES, "all": (0., 99.)}.items():
        idx = (GRID >= lo) & (GRID < hi)
        with np.errstate(all="ignore"):
            out[s] = {k: float(np.nanmean(a[idx, j])) if np.isfinite(a[idx, j]).any() else np.nan
                      for j, k in enumerate(TRAITS)}
    return out


def boot(stat, n_g: int, seed: int = 0) -> dict:
    """stat(index array) -> days x traits; returns point, 2.5% and 97.5% of the stage means."""
    rng = np.random.default_rng(seed)
    point = stage_mean(stat(np.arange(n_g)))
    draws = [stage_mean(stat(rng.integers(0, n_g, n_g))) for _ in range(BOOT)]
    ci = {s: {k: [float(np.nanpercentile([d[s][k] for d in draws], q)) for q in (2.5, 97.5)] for k in TRAITS}
          for s in point}
    return {"point": point, "ci": ci}


def icc(groups: list[np.ndarray]) -> np.ndarray:
    """One-way ANOVA share of variance between groups, per day x trait. groups: [plants x days x traits]."""
    T, K = groups[0].shape[1:]
    out = np.full((T, K), np.nan)
    for t in range(T):
        for j in range(K):
            gs = [g[:, t, j][np.isfinite(g[:, t, j])] for g in groups]
            gs = [g for g in gs if len(g) >= 2]
            if len(gs) < MIN_G:
                continue
            n = np.array([len(g) for g in gs], float)
            N, a = n.sum(), len(gs)
            grand = np.concatenate(gs).mean()
            msb = sum(len(g) * (g.mean() - grand) ** 2 for g in gs) / (a - 1)
            msw = sum(((g - g.mean()) ** 2).sum() for g in gs) / (N - a)
            n0 = (N - (n ** 2).sum() / N) / (a - 1)
            vb = max(0., (msb - msw) / n0)
            out[t, j] = vb / (vb + msw) if vb + msw > 0 else np.nan
    return out


def main() -> None:
    data = load()
    training, held = data["training"], data["held"]
    G = sorted(held)
    real = {p: grid(s) for p, s in data["real"].items()}
    Y = np.stack([real[held[g]] for g in G])                                  # held-out real, genotypes x days x traits
    Rmean = np.stack([np.nanmean([real[p] for p in training[g]], axis=0) for g in G])
    Rone = [np.stack([real[training[g][k]] for g in G]) for k in range(3)]
    regrow = {m: np.stack([np.nanmean([grid(s) for s in data["regrow"][m][held[g]]], axis=0) for g in G]) for m in METHODS}
    new = {m: {g: np.stack([grid(s) for n, s in data["new"][m].items() if n.rsplit("_", 1)[0] == g]) for g in G}
           for m in METHODS}
    newmean = {m: np.stack([np.nanmean(new[m][g], axis=0) for g in G]) for m in METHODS}
    out = {"genotypes": G, "grid": GRID.tolist(), "traits": TRAITS, "n_new": {m: {g: len(new[m][g]) for g in G} for m in METHODS}}

    # 1. ranking against the held-out real plants
    rank = {"real: mean of 3 training plants": lambda i: per_day(spearman, Rmean[i], Y[i]),
            "real: one training plant": lambda i: np.nanmean([per_day(spearman, Rone[k][i], Y[i]) for k in range(3)], axis=0)}
    for m in METHODS:
        rank[f"{m}: regrowth"] = (lambda X: lambda i: per_day(spearman, X[i], Y[i]))(regrow[m])
        rank[f"{m}: new plants"] = (lambda X: lambda i: per_day(spearman, X[i], Y[i]))(newmean[m])
    out["ranking"] = {name: boot(f, len(G)) for name, f in rank.items()}
    print("ranking done", flush=True)

    # 2. genotype differences, clear on all 4 real plants
    allr = [np.stack([real[p] for p in training[g] + [held[g]]]) for g in G]   # 4 x days x traits each
    mu = np.stack([np.nanmean(a, axis=0) for a in allr])
    se2 = np.stack([np.nanvar(a, axis=0, ddof=1) / np.isfinite(a).sum(axis=0) for a in allr])
    pairs = list(combinations(range(len(G)), 2))

    def diffs(X: np.ndarray, gi: np.ndarray) -> np.ndarray:
        agree, slope = np.full((len(GRID), len(TRAITS)), np.nan), np.full((len(GRID), len(TRAITS)), np.nan)
        ps = [(a, b) for a, b in combinations(gi, 2) if a != b]
        for t in range(len(GRID)):
            for j in range(len(TRAITS)):
                dr = np.array([mu[a, t, j] - mu[b, t, j] for a, b in ps])
                tt = dr / np.sqrt(np.array([se2[a, t, j] + se2[b, t, j] for a, b in ps]))
                dg = np.array([X[a, t, j] - X[b, t, j] for a, b in ps])
                ok = np.isfinite(dr) & np.isfinite(dg) & np.isfinite(tt) & (np.abs(tt) > 2)
                if ok.sum() >= 10:
                    agree[t, j] = float(np.mean(np.sign(dg[ok]) == np.sign(dr[ok])))
                    slope[t, j] = float((dg[ok] * dr[ok]).sum() / (dr[ok] ** 2).sum())
        return np.stack([agree, slope])

    out["differences"] = {}
    for m in METHODS:
        for name, X in ((f"{m}: new plants", newmean[m]), (f"{m}: regrowth", regrow[m])):
            out["differences"][name] = {
                "sign agreement": boot(lambda i: diffs(X, i)[0], len(G), 1),
                "slope": boot(lambda i: diffs(X, i)[1], len(G), 1),
            }
    out["differences"]["real: held-out plant"] = {
        "sign agreement": boot(lambda i: diffs(Y, i)[0], len(G), 1), "slope": boot(lambda i: diffs(Y, i)[1], len(G), 1)}
    out["clear_pairs"] = stage_mean(np.array([[np.nan if not np.isfinite(mu[:, t, j]).all() else float(np.mean(
        [abs(mu[a, t, j] - mu[b, t, j]) / np.sqrt(se2[a, t, j] + se2[b, t, j]) > 2 for a, b in pairs]))
        for j in range(len(TRAITS))] for t in range(len(GRID))]))
    print("differences done", flush=True)

    # 3. variance split
    out["variance_split"] = {"real (4 plants per genotype)": boot(lambda i: icc([allr[k] for k in i]), len(G), 2)}
    for m in METHODS:
        out["variance_split"][f"{m} (20 new per genotype)"] = boot(lambda i, m=m: icc([new[m][G[k]] for k in i]), len(G), 2)
    print("variance split done", flush=True)

    REPORT.with_suffix(".json").write_text(json.dumps(out, indent=1))
    write_md(out)


def write_md(out: dict) -> None:
    f = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.2f}"
    names = {k: gr.TRAITS[k][0] for k in TRAITS}
    L = ["# Genotype-level checks on the G70 final split (G80)", "",
         "Frozen outputs only. Traits per plant on days 3–36 (every 3 days), averaged over the days of each stage "
         "(early < 12, mid 12–24, late ≥ 24). Brackets: 95% bootstrap interval over the 20 genotypes.", ""]

    def table(title: str, blocks: dict, note: str) -> None:
        L.extend([f"## {title}", "", note, "", "| | " + " | ".join(names[k] for k in TRAITS) + " | all traits |",
                  "|---" * (len(TRAITS) + 2) + "|"])
        for name, b in blocks.items():
            for s in ("all",):
                vals = [b["point"][s][k] for k in TRAITS]
                cells = [f"{f(b['point'][s][k])} [{f(b['ci'][s][k][0])}, {f(b['ci'][s][k][1])}]" for k in TRAITS]
                L.append(f"| {name} | " + " | ".join(cells) + f" | {f(float(np.nanmean(vals)))} |")
        L.append("")
        L.extend(["By stage (point values):", "", "| | stage | " + " | ".join(names[k] for k in TRAITS) + " |",
                  "|---|---" + "|---" * len(TRAITS) + "|"])
        for name, b in blocks.items():
            for s in STAGES:
                L.append(f"| {name} | {s} | " + " | ".join(f(b["point"][s][k]) for k in TRAITS) + " |")
        L.append("")

    table("1. Do generated genotypes rank like the held-out real plants?", out["ranking"],
          "Spearman correlation over the 20 genotypes between a method's genotype means and the held-out real plant "
          "(rep 4), per trait and day. A real training plant (or the mean of three) is the reference: rep 4 is one "
          "plant, so even perfect knowledge of the genotype can't reach 1.")
    table("2a. Genotype differences: same sign", {k: v["sign agreement"] for k, v in out["differences"].items()},
          "Pairs of genotypes whose difference is clear on all 4 real plants (|t| > 2): share where the method's "
          "difference has the same sign. In-sample: the 4 real plants include the 3 training plants.")
    table("2b. Genotype differences: size (slope; 1 = same size, < 1 = genotypes pulled together)",
          {k: v["slope"] for k, v in out["differences"].items()}, "Least-squares slope of generated vs real "
          "difference through the origin, over the same clear pairs.")
    L.extend(["Share of genotype pairs with a clear real difference: " + ", ".join(
        f"{names[k]} {f(out['clear_pairs']['all'][k])}" for k in TRAITS) + ".", ""])
    table("3. Variance split: share of plant-to-plant variance between genotypes", out["variance_split"],
          "One-way ANOVA estimate. Real: 4 plants per genotype; methods: 20 new plants per genotype. Higher than real "
          "means genotypes are more separated than real plants are (too little within-genotype spread); lower means "
          "they are blurred together.")
    REPORT.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
