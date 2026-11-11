"""G81: does each genotype's generated spread cover its real plants? Coverage, tails and the band figure.

Reads G80's trait cache (data/g80_genotype_level/traits.json; run scripts/g80_genotype_level.py first). Frozen
outputs only, no tuning. Per genotype and day (days 3-36, every 3), the 20 new plants of a method give a band:
- coverage: share of a real plant's days inside the generated 10-90% band. An exchangeable new draw lands inside
  about 80% of the time; lower = the spread is too narrow or off-centre, higher = too wide;
- tails: share of a real plant's days outside the range of all 20 generated plants (below + above). An exchangeable
  draw falls outside the range of 20 with probability 2/21 = 9.5%.
Held-out real plants (rep 4) are out of sample; training plants (reps 1-3) are reported beside them.
Intervals: 1,000 bootstrap draws of genotypes.

    python scripts/g81_trait_bands.py [--smooth]   # -> reports/g81_trait_bands[_smooth].{json,md}, paper_figures/fig_bands*

--smooth: before interpolation, every plant's series (real and generated alike) is replaced by a running median over
+-SMOOTH_DAYS days, so day-to-day measurement jitter (real reconstructions: 5.2 deg/day) does not count as spread.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g80_genotype_level as g80  # noqa: E402
import paper_figures as pf  # noqa: E402

SMOOTH = "--smooth" in sys.argv
SMOOTH_DAYS = 3.5
REPORT = ROOT / "reports" / ("g81_trait_bands_smooth" if SMOOTH else "g81_trait_bands")
LO, HI = 10, 90
MIN_N = 10
FIG_GENOTYPES = ("B73", "Mo17", "CML247", "HP301")
FIG_TRAITS = ("top", "count", "length", "droop")



def primary() -> str:
    """The method the per-stage and per-genotype tables and the figures show: the newest generator present."""
    return next(m for m in ("ours_v34", "ours_v33", "ours_v32", "ours") if m in g80.METHODS)


def smooth(seq: dict) -> dict:
    if not SMOOTH:
        return seq
    d = np.array(seq["days"])
    out = {"days": seq["days"]}
    for k in g80.TRAITS:
        v = np.array(seq[k], float)
        win = [v[np.abs(d - x) <= SMOOTH_DAYS] for x in d]
        out[k] = [float(np.nanmedian(w)) if np.isfinite(w).any() else np.nan for w in win]
    return out


def grid(seq: dict) -> np.ndarray:
    return g80.grid(smooth(seq))


def bands(new: np.ndarray) -> tuple:
    """new: plants x days x traits -> (lo, hi, min, max, median), nan where fewer than MIN_N plants."""
    n = np.isfinite(new).sum(axis=0)
    with np.errstate(all="ignore"):
        q = [np.nanpercentile(new, p, axis=0) for p in (LO, HI, 0, 100, 50)]
    return tuple(np.where(n >= MIN_N, a, np.nan) for a in q)


def score(real: np.ndarray, b: tuple) -> dict:
    """real: days x traits -> per day x trait indicators (nan where undefined)."""
    lo, hi, mn, mx, _ = b
    ok = np.isfinite(real) & np.isfinite(lo)
    f = lambda c: np.where(ok, c.astype(float), np.nan)
    return {"inside": f((real >= lo) & (real <= hi)), "below": f(real < mn), "above": f(real > mx)}


def summarize(ind: list[dict], idx) -> dict:
    """Mean over the chosen genotypes' plants and days, per trait and stage."""
    out = {}
    for key in ("inside", "below", "above"):
        a = np.stack([ind[i][key] for i in idx])                              # genotypes x days x traits
        out[key] = {}
        for s, (lo, hi) in {**g80.STAGES, "all": (0., 99.)}.items():
            d = (g80.GRID >= lo) & (g80.GRID < hi)
            with np.errstate(all="ignore"):
                out[key][s] = {k: float(np.nanmean(a[:, d, j])) for j, k in enumerate(g80.TRAITS)}
                out[key][s]["all traits"] = float(np.nanmean(a[:, d, :]))
    return out


def boot(ind: list[dict], seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(ind)
    point = summarize(ind, range(n))
    draws = [summarize(ind, rng.integers(0, n, n)) for _ in range(g80.BOOT)]
    ci = {key: {s: {k: [float(np.nanpercentile([d[key][s][k] for d in draws], q)) for q in (2.5, 97.5)]
                    for k in point[key][s]} for s in point[key]} for key in point}
    return {"point": point, "ci": ci}


def main() -> None:
    data = g80.load()
    training, held = data["training"], data["held"]
    G = sorted(held)
    real = {p: grid(s) for p, s in data["real"].items()}
    new = {m: {g: np.stack([grid(s) for n, s in data["new"][m].items() if n.rsplit("_", 1)[0] == g]) for g in G}
           for m in g80.METHODS}
    out = {"band": [LO, HI], "expected_inside": (HI - LO) / 100, "expected_outside_range": 2 / 21}
    for m in g80.METHODS:
        b = {g: bands(new[m][g]) for g in G}
        out[m] = {"held-out plants": boot([score(real[held[g]], b[g]) for g in G]),
                  # one entry per genotype: its 3 training plants' indicators averaged
                  "training plants": boot([{k: np.nanmean([score(real[p], b[g])[k] for p in training[g]], axis=0)
                                            for k in ("inside", "below", "above")} for g in G], 1)}
        out[m]["per genotype (held-out, all traits)"] = {
            g: {k: float(np.nanmean(score(real[held[g]], b[g])[k])) for k in ("inside", "below", "above")} for g in G}
        print(m, json.dumps(out[m]["held-out plants"]["point"]["inside"]["all"]), flush=True)
    REPORT.with_suffix(".json").write_text(json.dumps(out, indent=1))
    write_md(out)
    if not SMOOTH:
        figure(data, real, new, G, held, training)


def write_md(out: dict) -> None:
    f = lambda v: "—" if v is None or not np.isfinite(v) else f"{100 * v:.0f}%"
    names = {k: g80.gr.TRAITS[k][0] for k in g80.TRAITS}
    cols = list(g80.TRAITS) + ["all traits"]
    head = "| | " + " | ".join(names.get(k, k) for k in cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    L = ["# Do the generated spreads cover the real plants? (G81)", "",
         f"Per genotype and day, the 20 new plants of a method give a {LO}–{HI}% band and a full range. Coverage = share "
         f"of a real plant's days inside the band (a new draw from the right distribution: {f(out['expected_inside'])}). "
         f"Outside = share outside the range of all 20 (expected {f(out['expected_outside_range'])}). Held-out = rep 4, "
         "out of sample; training = reps 1–3. Days 3–36 every 3 days; brackets are 95% bootstrap intervals over the 20 "
         "genotypes.", ""]
    for key, title in (("inside", f"Coverage of the {LO}–{HI}% band"), ("below", "Below every generated plant"),
                       ("above", "Above every generated plant")):
        L.extend([f"## {title}", "", head, sep])
        for m in g80.METHODS:
            for who in ("held-out plants", "training plants"):
                b = out[m][who]
                L.append(f"| {m}, {who} | " + " | ".join(
                    f"{f(b['point'][key]['all'][k])} [{f(b['ci'][key]['all'][k][0])}, {f(b['ci'][key]['all'][k][1])}]"
                    for k in cols) + " |")
        L.extend(["", f"By stage, {primary()}, held-out plants:", "", "| stage | " + " | ".join(names.get(k, k) for k in cols) + " |",
                  "|---" * (len(cols) + 1) + "|"])
        for s in g80.STAGES:
            L.append(f"| {s} | " + " | ".join(f(out[primary()]['held-out plants']['point'][key][s][k]) for k in cols) + " |")
        L.append("")
    L.extend([f"## Per genotype, {primary()}, held-out plant (all traits)", "", "| genotype | inside band | below all | above all |",
              "|---|---|---|---|"])
    for g, v in out[primary()]["per genotype (held-out, all traits)"].items():
        L.append(f"| {g} | {f(v['inside'])} | {f(v['below'])} | {f(v['above'])} |")
    REPORT.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def panel(ax, x, bnd, j, reals, held_curve, first_row, first_col, trait, g):
    lo, hi, mn, mx, med = (a[:, j] for a in bnd)
    ax.fill_between(x, mn, mx, color=pf.ACCENT, alpha=.10, lw=0)
    ax.fill_between(x, lo, hi, color=pf.ACCENT, alpha=.28, lw=0)
    ax.plot(x, med, color=pf.ACCENT, lw=1.2)
    for r in reals:
        ax.plot(x, r[:, j], color=pf.MUTED, lw=.7, alpha=.8)
    ax.plot(x, held_curve[:, j], color=pf.INK, lw=1.4, ls=(0, (3, 1.5)))
    ax.tick_params(labelsize=6, length=2, color=pf.MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(pf.MUTED)
        ax.spines[s].set_linewidth(.6)
    if first_row:
        ax.set_title(g, fontsize=8, color=pf.INK, weight="bold", pad=3)
    if first_col:
        name, unit = g80.gr.TRAITS[trait]
        ax.set_ylabel(f"{name} ({unit})" if unit else name, fontsize=7, color=pf.INK)


def figure(data, real, new, G, held, training) -> None:
    plt = pf.style()
    x = g80.GRID
    for name, gs, ts in (("fig_bands", FIG_GENOTYPES, FIG_TRAITS), ("fig_bands_all", tuple(G), tuple(g80.TRAITS))):
        gs = [g for g in gs if g in G]
        fig, axes = plt.subplots(len(ts), len(gs), figsize=(1.75 * len(gs), 1.3 * len(ts)), squeeze=False,
                                 sharex=True)
        for c, g in enumerate(gs):
            bnd = bands(new[primary()][g])
            for r, t in enumerate(ts):
                j = g80.TRAITS.index(t)
                panel(axes[r, c], x, bnd, j, [real[p] for p in training[g]], real[held[g]], r == 0, c == 0, t, g)
                if r == len(ts) - 1:
                    axes[r, c].set_xlabel("day", fontsize=7, color=pf.INK)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [Patch(color=pf.ACCENT, alpha=.28, lw=0, label=f"generated {LO}–{HI}%"),
                   Patch(color=pf.ACCENT, alpha=.10, lw=0, label="generated range (20 plants)"),
                   Line2D([], [], color=pf.ACCENT, lw=1.2, label="generated median"),
                   Line2D([], [], color=pf.MUTED, lw=.7, label="real, training"),
                   Line2D([], [], color=pf.INK, lw=1.4, ls=(0, (3, 1.5)), label="real, held out")]
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.5, frameon=False,
                   bbox_to_anchor=(.5, 1.0 - .02 / len(ts)))
        fig.tight_layout(rect=(0, 0, 1, .97))
        pf.save(fig, name)
        plt.close(fig)


if __name__ == "__main__":
    main()
