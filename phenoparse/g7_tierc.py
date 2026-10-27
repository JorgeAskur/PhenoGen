"""G7: settle Tier C with features that can actually resolve it.

Tier C -- leafTwist, widthTaper, stemInclinationDeg -- all scored ~0 in G5. None
of those were fair tests:

  leafTwist          measured via out-of-plane roughness, a magnitude, in a frame
                     whose axis sign flipped at random. Torsion has a direction;
                     the frame could not represent one.
  widthTaper         measured from an 8-bin width profile into which the 8-18
                     cycle wave aliased as noise, corrupting the envelope it
                     shapes.
  stemInclinationDeg a STEM parameter, tested against per-leaf blade geometry
                     only. The stem was never looked at.

Here each gets the geometry that carries its signal: a sign-consistent base->tip
blade frame (torsion), a 96-station envelope separated from the wave by low-pass
(taper), and the stem centreline near each leaf's attachment (inclination).

wavePhase is re-tested too, since the frame fix is exactly what it was missing.

Outputs reports/g7_tierc.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .bladeframe import blade_frame, station_profiles, stem_centerline, stem_local_features
from .geom import load_obj_groups, used_vertices

TARGETS = ["leafTwist", "widthTaper", "stemInclinationDeg", "waveLPhase"]
CIRCULAR = {"waveLPhase"}
TWO_PI = 2.0 * np.pi


def unwrap_angle(a: np.ndarray) -> np.ndarray:
    return np.unwrap(np.mod(a, np.pi) * 2.0) / 2.0


def features(local: np.ndarray) -> dict[str, float]:
    width, c1, c2, ang = station_profiles(local)
    n = len(width)
    idx = np.arange(n)
    f: dict[str, float] = {}

    # --- torsion: how the cross-section orientation rotates base -> tip ---
    a = unwrap_angle(ang)
    a = a - a[0]
    f["tw_total"] = float(a[-1])
    f["tw_mean"] = float(a.mean())
    f["tw_slope"] = float(np.polyfit(idx, a, 1)[0])
    f["tw_max"] = float(a[np.argmax(np.abs(a))])
    f["tw_std"] = float(a.std())
    for k in (8, 24, 48, 72, 95):
        f[f"tw_at{k}"] = float(a[k])

    # --- width envelope: low-pass so the wave does not corrupt the taper ---
    spec = np.fft.rfft(width)
    smooth = np.fft.irfft(np.where(np.arange(len(spec)) <= 4, spec, 0), n=n)
    wmax = max(float(smooth.max()), 1e-9)
    env = smooth / wmax
    f["env_max"] = wmax
    f["env_peak_at"] = float(np.argmax(smooth) / n)
    f["env_area"] = float(env.mean())
    for k in (4, 12, 24, 36, 48, 60, 72, 84, 92):
        f[f"env{k}"] = float(env[k])
    # shape exponent proxy: log-log slope of the falling limb past the peak
    p = int(np.argmax(smooth))
    if p < n - 8:
        tt = np.linspace(1e-3, 1.0, n - p)
        vv = np.clip(env[p:], 1e-6, None)
        f["env_logslope"] = float(np.polyfit(np.log(tt), np.log(vv), 1)[0])
    else:
        f["env_logslope"] = 0.0

    # --- residual wave, now measurable in a fixed frame ---
    resid = width - smooth
    rspec = np.fft.rfft(resid * np.hanning(n))
    rmag = np.abs(rspec)
    rmag[:2] = 0.0
    k = int(np.argmax(rmag))
    f["wv_k"] = float(k)
    f["wv_mag"] = float(rmag[k])
    f["wv_phase_s"] = float(np.sin(np.angle(rspec[k])))
    f["wv_phase_c"] = float(np.cos(np.angle(rspec[k])))
    for b in range(2, 20):
        f[f"wv_p{b}s"] = float(np.sin(np.angle(rspec[b])))
        f[f"wv_p{b}c"] = float(np.cos(np.angle(rspec[b])))
        f[f"wv_m{b}"] = float(rmag[b])

    # --- centreline drift in the fixed transverse axes ---
    f["c1_end"] = float(c1[-1] - c1[0])
    f["c2_end"] = float(c2[-1] - c2[0])
    f["c2_max"] = float(c2[np.argmax(np.abs(c2))])
    f["blade_len"] = float(np.ptp(local[:, 0]))
    return f


def build(gen: Path):
    rows, targs = [], {t: [] for t in TARGETS}
    for xml in sorted(gen.glob("p_*.xml")):
        groups = load_obj_groups(xml.with_suffix(".obj"))
        stem = groups.get("stem_0")
        if stem is None:
            continue
        stem_pts = used_vertices(stem)
        stem_xz = np.array([np.median(stem_pts[:, 0]), np.median(stem_pts[:, 2])])
        line = stem_centerline(stem_pts)

        leaves = list(ET.parse(xml).getroot().iter("leaf"))
        for i, leaf in enumerate(leaves):
            g = groups.get(f"leaf_{i}")
            if g is None or len(g.faces) < 8:
                continue
            pts = used_vertices(g)
            if len(pts) < 64:
                continue
            axes, local = blade_frame(pts, stem_xz)
            f = features(local)
            base_world = pts[((pts - pts.mean(axis=0)) @ axes[0]) <= np.percentile(
                (pts - pts.mean(axis=0)) @ axes[0], 5)].mean(axis=0)
            f.update(stem_local_features(line, float(base_world[1])))
            f["idx"] = float(i)
            f["t"] = i / max(len(leaves) - 1, 1)
            f["n_leaves"] = float(len(leaves))
            rows.append(f)
            for tname in TARGETS:
                targs[tname].append(float(leaf.attrib[tname]))
    return rows, targs


def score(y: np.ndarray, X: np.ndarray, circular: bool):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    if circular:
        ang = np.mod(y, TWO_PI)
        Xtr, Xte, atr, ate = train_test_split(X, ang, test_size=0.3, random_state=0)
        pr = [HistGradientBoostingRegressor(max_iter=250, random_state=0)
              .fit(Xtr, c(atr)).predict(Xte) for c in (np.sin, np.cos)]
        pred = np.arctan2(pr[0], pr[1])
        err = np.abs(np.arctan2(np.sin(ate - pred), np.cos(ate - pred)))
        r_res = np.hypot(np.cos(ate - pred).mean(), np.sin(ate - pred).mean())
        r_tot = np.hypot(np.cos(ate).mean(), np.sin(ate).mean())
        return float(1.0 - (1.0 - r_res) / max(1.0 - r_tot, 1e-9)), float(np.degrees(err.mean()))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    m = HistGradientBoostingRegressor(max_iter=250, random_state=0).fit(Xtr, ytr)
    return float(1.0 - (yte - m.predict(Xte)).var() / yte.var()), float("nan")


def run(count: int, out_json: Path, tmp: Path, archive: Path) -> dict:
    from .maize_api import get_maize
    Maize = get_maize()
    tmp.mkdir(parents=True, exist_ok=True)
    gen = tmp / "gen"
    gen.mkdir(exist_ok=True)

    xmls = sorted(archive.glob("ProcMaize_*[0-9].xml"))[:count]
    print(f"rebuilding meshes for {len(xmls)} plants ...")
    m = Maize()
    for i, src in enumerate(xmls):
        m.load_xml(str(src))
        m.save_obj(str(gen / f"p_{i:05d}.obj"))
        shutil.copyfile(src, gen / f"p_{i:05d}.xml")

    print("extracting oriented blade and stem geometry ...")
    rows, targs = build(gen)
    if not rows:
        raise SystemExit("no leaves extracted")
    keys = sorted(rows[0])
    X = np.array([[r[k] for k in keys] for r in rows])
    Xp = np.array([[r[k] for k in ("idx", "t", "n_leaves")] for r in rows])
    print(f"{len(rows)} leaves, {len(keys)} features")

    out = []
    for tname in TARGETS:
        y = np.asarray(targs[tname])
        circ = tname in CIRCULAR
        g_r2, g_err = score(y, X, circ)
        p_r2, p_err = score(y, Xp, circ)
        out.append({"param": tname, "circular": circ,
                    "geometry_r2": g_r2, "prior_r2": p_r2, "gain": g_r2 - p_r2,
                    "geometry_ang_err_deg": g_err, "prior_ang_err_deg": p_err})

    result = {"n_leaves": len(rows), "n_features": len(keys), "rows": out}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--out", default="reports/g7_tierc.json")
    ap.add_argument("--tmp", default="_g7_tmp")
    ap.add_argument("--archive", default="data/ProceduralDataWithTassels")
    a = ap.parse_args()
    r = run(a.count, Path(a.out), Path(a.tmp), Path(a.archive))
    print(f"\n{'parameter':20s} {'geometry R2':>12s} {'prior R2':>10s} {'gain':>8s}  note")
    G5 = {"leafTwist": 0.089, "widthTaper": 0.036,
          "stemInclinationDeg": -0.057, "waveLPhase": 0.012}
    for row in r["rows"]:
        note = f"was {G5[row['param']]:+.3f}"
        if row["circular"]:
            note += f" | {row["geometry_ang_err_deg"]:.1f}deg vs prior {row['prior_ang_err_deg']:.1f}deg"
        print(f"{row['param']:20s} {row['geometry_r2']:12.3f} {row['prior_r2']:10.3f} "
              f"{row['gain']:8.3f}  {note}")
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
