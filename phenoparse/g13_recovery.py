"""G13 recovery test: does the config fitter return the config that made the plants?

usage:
    python -m phenoparse.g13_recovery [--truth configs/maize_mid_v4.xml] [--plants 2000]
                                      [--small 80] [--repeats 20]

1. Large sample: sample ``--plants`` plants from the truth config with Maize.exe
   (tassel off), fit, and compare every value in the fit's gauge.
2. Round trip: sample as many plants from the fitted config and compare leaf
   trait means, SDs and the within-plant correlation of leaf angle with the
   truth sample.
3. Real size: ``--repeats`` fits of ``--small`` plants each (the greenhouse has
   80), reporting the median absolute error of each value.
4. Genotypes: 20 genotypes x 4 plants with shifted means; genotype means fitted
   alone and with empirical-Bayes pooling, against the true shifts.

Writes reports/g13_recovery.json and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .g13_config_fit import (LEAF_TRAITS, canopy_t, fit_config, fit_leaf_trait, generate,
                             read_plants, truth_in_gauge, write_config)

TMP = Path("reports/_g13_tmp")
SHIFTED = ("height", "numLeaves", "leafLengthBase", "leafAngleBase", "droopinessBase")


def tassel_off(src: Path, dst: Path, **dist) -> Path:
    tree = ET.parse(src)
    root = tree.getroot()
    root.find("Tassel").set("enabled", "0")
    for key, (mean, sd) in dist.items():
        root.find(key).set("mean", repr(float(mean)))
        root.find(key).set("stdDev", repr(float(sd)))
    tree.write(dst)
    return dst


def compare(fit: dict, truth: dict) -> dict:
    rows = {}
    for key, (m, s) in fit["dist"].items():
        tm, ts = truth["dist"][key]
        rows[f"{key}.mean"] = (tm, m)
        rows[f"{key}.sd"] = (ts, s)
    for tag, knots in fit["curves"].items():
        for name, a, b in zip(("bottom", "top"), truth["curves"][tag][::2], knots[::2]):
            rows[f"{tag}.{name}"] = (a, b)
    for key in ("leafJitterScale", "whorlStart", "whorlCompression", "whorlMinInternodeWeight",
                "tillerAzimuthDeg", "tillerAzimuthNoise"):
        rows[key] = (truth[key], fit[key])
    lt = np.array([[truth["loadings"][k][f] for f in ("vigor", "slenderness", "posture", "texture")]
                   for k in fit["loadings"]])
    lf = np.array([list(fit["loadings"][k].values()) for k in fit["loadings"]])
    rows["loadings.rmse"] = (0., float(np.sqrt(np.mean((lt - lf) ** 2))))
    rows["loadings.max_abs"] = (0., float(np.abs(lt - lf).max()))
    return rows


def leaf_stats(plants) -> dict:
    out = {}
    for key, (attr, _, _) in LEAF_TRAITS.items():
        v = np.concatenate([p.leaves[attr] for p in plants])
        out[key] = (float(np.nanmean(v)), float(np.nanstd(v)))
    # within-plant correlation of leaf angle between leaf pairs, as the PhenoFrame paper measures it
    pairs = [(a, b) for p in plants for i, a in enumerate(p.leaves["leafAngle"])
             for b in p.leaves["leafAngle"][i + 1:]]
    pairs = np.array(pairs)
    out["leafAngle.within_corr"] = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
    out["height"] = (float(np.mean([p.height for p in plants])), float(np.std([p.height for p in plants])))
    out["numLeaves"] = (float(np.mean([p.n for p in plants])), float(np.std([p.n for p in plants])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", type=Path, default=Path("configs/maize_mid_v4.xml"))
    ap.add_argument("--plants", type=int, default=2000)
    ap.add_argument("--small", type=int, default=80)
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    truth_cfg = tassel_off(a.truth, TMP / "truth.xml")
    truth = truth_in_gauge(truth_cfg)
    report = {}

    plants = read_plants(generate(truth_cfg, TMP / "large", a.plants, seed=0))
    fit = fit_config(plants, truth_cfg, rotation="reference")
    report["large"] = compare(fit, truth)
    report["jitter_per_trait"] = fit["jitter_per_trait"]
    fitted_cfg = write_config(fit, truth_cfg, TMP / "fitted.xml", "fitted")
    again = read_plants(generate(fitted_cfg, TMP / "again", a.plants, seed=10 ** 6))
    report["round_trip"] = {"truth": leaf_stats(plants), "fitted": leaf_stats(again)}

    errors: dict[str, list[float]] = {}
    for r in range(a.repeats):
        small = read_plants(generate(truth_cfg, TMP / f"small{r}", a.small, seed=10 ** 5 * (r + 1)))
        for key, (t, f) in compare(fit_config(small, truth_cfg, rotation="reference"), truth).items():
            errors.setdefault(key, []).append(abs(f - t))
    report["real_size"] = {k: float(np.median(v)) for k, v in errors.items()}

    # genotypes: shift the means by N(0, 0.7 sd), keep 0.7 sd inside each genotype
    rng = np.random.default_rng(0)
    shifts, groups = {}, []
    for g in range(20):
        dist = {}
        for key in SHIFTED:
            el = ET.parse(truth_cfg).getroot().find(key)
            mean, sd = float(el.attrib["mean"]), float(el.attrib["stdDev"])
            dist[key] = (mean + rng.normal(0, .7 * sd), .7 * sd)
        cfg = tassel_off(truth_cfg, TMP / f"g{g}.xml", **dist)
        shifts[g] = truth_in_gauge(cfg)["dist"]
        groups += [(g, p) for p in read_plants(generate(cfg, TMP / f"g{g}", 4, seed=7000 + 10 * g))]
    plants_all = [p for _, p in groups]
    label = np.array([g for g, _ in groups])
    geno = {}
    for key in SHIFTED:
        if key in LEAF_TRAITS:
            attr, curve, mult = LEAF_TRAITS[key]
            v = fit_leaf_trait(plants_all, attr, curve is not None, mult).plant_means
        else:
            v = np.array([p.height if key == "height" else p.n for p in plants_all], float)
        alone = np.array([v[label == g].mean() for g in range(20)])
        within = np.mean([v[label == g].var(ddof=1) for g in range(20)])
        between = max(alone.var(ddof=1) - within / 4, 1e-12)
        weight = between / (between + within / 4)
        pooled = v.mean() + weight * (alone - v.mean())
        true = np.array([shifts[g][key][0] for g in range(20)])
        # leaf traits are in the fit's gauge; compare centred values so the gauge cancels
        rm = lambda est: float(np.sqrt(np.mean(((est - est.mean()) - (true - true.mean())) ** 2)))
        geno[key] = {"rmse_alone": rm(alone), "rmse_pooled": rm(pooled), "pool_weight": float(weight),
                     "spread_true": float(true.std())}
    report["genotypes"] = geno

    Path("reports/g13_recovery.json").write_text(json.dumps(report, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    for key, (t, f) in report["large"].items():
        print(f"{key:42s} truth {t:10.4f}  fit {f:10.4f}  real-size err {report['real_size'][key]:.4f}")
    print("jitter per trait:", {k: round(v, 3) for k, v in report["jitter_per_trait"].items()})
    for k in ("truth", "fitted"):
        print(k, {kk: (tuple(round(x, 4) for x in vv) if isinstance(vv, tuple) else round(vv, 3))
                  for kk, vv in report["round_trip"][k].items()})
    print(json.dumps(geno, indent=1))


if __name__ == "__main__":
    main()
