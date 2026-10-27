"""G2: how much of each per-leaf parameter is guessable without the point cloud?

Per-leaf values are built as  curve(canopy position) x latent-driven base + jitter.
The curve and latent parts are predictable from plant-level globals; the jitter is
independent noise that can only be recovered by looking at the geometry. The ratio
between them is the ceiling on how far any point-cloud model can beat a prior, and
it is measurable straight from the sampler before training anything.

Two independent estimates, because each has a weakness:

  (a) Sampler ablation. Regenerate a corpus with leafJitterScale=0 and compare
      per-parameter variance against the real config. Ground truth, but assumes
      zeroing jitter does not perturb the RNG stream, so it is only valid in
      aggregate over many plants -- never paired seed-by-seed.

  (b) Regression on the real corpus. Predict each per-leaf value from plant-level
      globals plus canopy position. 1 - R^2 is the unexplainable share. Uses the
      actual data and needs no regeneration, but a linear fit can understate what
      a flexible prior would capture, so it is an upper bound on jitter.

Agreement between the two is the check that either is trustworthy.

Outputs reports/g2_variance.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .g3_sensitivity import PARAMS

MAIZE_EXE = r"C:/Users/csuser/Documents/ProceduralModelMaize/x64/Release/Maize.exe"
CONFIG = r"C:/Users/csuser/Documents/ProceduralModelMaize/maize_generator_config.xml"


def make_config(src: Path, dst: Path, **overrides: float) -> Path:
    """Copy the generator config, replacing scalar <tag value=...> entries."""
    tree = ET.parse(src)
    root = tree.getroot()
    for tag, val in overrides.items():
        el = root.find(tag)
        if el is None:
            raise KeyError(f"{tag} not in {src}")
        el.set("value", repr(float(val)))
    tree.write(dst)
    return dst


def generate(config: Path, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [MAIZE_EXE, "--headless", "--config", str(config),
         "--output", str(out_dir / "p"), "--count", str(count)],
        check=True, capture_output=True,
    )


def read_leaves(d: Path):
    """Return per-leaf parameters, canopy position, leaf index, and plant globals."""
    vals: dict[str, list[float]] = {p: [] for p in PARAMS}
    tpos: list[float] = []
    index: list[int] = []
    glob: dict[str, list[float]] = {"height": [], "n_leaves": [], "radius": []}

    for xml in sorted(d.glob("p_*.xml")):
        root = ET.parse(xml).getroot()
        tiller = root.find("Tiller")
        if tiller is None:
            continue
        leaves = list(tiller.iter("leaf"))
        if not leaves:
            continue
        height = sum(float(l.attrib["distance"]) for l in leaves)
        radius = float(tiller.attrib.get("radius", 0.0))
        for i, leaf in enumerate(leaves):
            for p in PARAMS:
                vals[p].append(float(leaf.attrib[p]) if p in leaf.attrib else np.nan)
            tpos.append(i / max(len(leaves) - 1, 1))
            index.append(i)
            glob["height"].append(height)
            glob["n_leaves"].append(len(leaves))
            glob["radius"].append(radius)

    return ({p: np.asarray(v) for p, v in vals.items()},
            np.asarray(tpos),
            np.asarray(index),
            {k: np.asarray(v) for k, v in glob.items()})


def prior_r2(y: np.ndarray, t: np.ndarray, idx: np.ndarray,
             glob: dict[str, np.ndarray]) -> float:
    """Out-of-sample R^2 of the prior-only predictor for one parameter.

    This *is* the Task 4 prior baseline: predict each per-leaf value from
    plant-level globals plus the leaf's position in the canopy, never looking at
    the point cloud. 1 - R^2 is the headroom a cloud-reading model can compete
    for.

    A gradient-boosted tree rather than a polynomial. The first version used a
    cubic in canopy position and reported leafAzimuthDeg as 99.9% unpredictable,
    when azimuth is really a near-deterministic 180 deg x leaf-index alternation
    that no low-order polynomial can express. Misspecifying the prior inflates
    the apparent headroom for every parameter with structure in it.

    Scored out-of-sample, so a flexible model cannot inflate R^2 by overfitting.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import train_test_split

    ok = np.isfinite(y)
    if ok.sum() < 200 or np.nanstd(y[ok]) == 0:
        return float("nan")

    X = np.column_stack([
        glob["height"][ok], glob["n_leaves"][ok], glob["radius"][ok],
        idx[ok], t[ok],
    ])
    yy = y[ok]
    Xtr, Xte, ytr, yte = train_test_split(X, yy, test_size=0.3, random_state=0)
    model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(Xtr, ytr)
    resid = yte - model.predict(Xte)
    return float(1.0 - resid.var() / yte.var())


def run(count: int, out_json: Path, tmp: Path) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    cfg_jitter = Path(CONFIG)
    cfg_nojit = make_config(cfg_jitter, tmp / "nojitter.xml", leafJitterScale=0.0)

    print(f"generating {count} plants with jitter ...")
    generate(cfg_jitter, tmp / "with", count)
    print(f"generating {count} plants without jitter ...")
    generate(cfg_nojit, tmp / "without", count)

    v_with, t_with, i_with, g_with = read_leaves(tmp / "with")
    v_without, *_ = read_leaves(tmp / "without")

    rows = []
    for p in PARAMS:
        a, b = v_with[p], v_without[p]
        if not np.isfinite(a).any():
            continue
        var_total = float(np.nanvar(a))
        var_struct = float(np.nanvar(b))
        if var_total == 0:
            rows.append({"param": p, "constant": True})
            continue
        jitter_share = max(0.0, min(1.0, 1.0 - var_struct / var_total))
        r2 = prior_r2(a, t_with, i_with, g_with)
        rows.append({
            "param": p,
            "constant": False,
            "var_total": var_total,
            "var_structural": var_struct,
            "jitter_share_ablation": jitter_share,
            "prior_r2": r2,
            "headroom": 1.0 - r2,
        })

    rows.sort(key=lambda r: r.get("jitter_share_ablation", -1), reverse=True)
    result = {"n_plants": count, "rows": rows}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--out", default="reports/g2_variance.json")
    ap.add_argument("--tmp", default="_g2_tmp")
    a = ap.parse_args()

    r = run(a.count, Path(a.out), Path(a.tmp))
    print(f"\n{'parameter':22s} {'leaf-jitter':>12s} {'prior R2':>10s} {'headroom':>10s}")
    for row in r["rows"]:
        if row.get("constant"):
            print(f"{row['param']:22s} {'CONSTANT':>12s}")
        else:
            print(f"{row['param']:22s} {row['jitter_share_ablation']*100:11.1f}% "
                  f"{row['prior_r2']:10.3f} {row['headroom']*100:9.1f}%")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
