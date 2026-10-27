"""G51: height and leaf shape on top of G50 (v3s + strict distichous arrangement).

Four fixes (the user, 2026-10-20, after the real-vs-generated GIF of B73 plant 2):

1. Height bias. In the hybrid generator the top and lowest visible attachments come from the L-system
   fit; G26 only spaces the leaves between them. A genotype's generated plants sat -36..+20 cm off its
   own training plant on the last pre-tassel day. G51 scales the L-system's height growth after the
   start scan (the start plant is kept exactly): s = exp(offset_genotype + HEIGHT_SD z_plant). The
   offset is calibrated (fixed-point rounds) so the generated plants grow as tall as the training
   plants over their own days. Height is read from attachment heights, never from track counts.
2. Height spread. G31's spacing draw (log_gap) only stretches the leaves between top and bottom, so
   seeds of one plant differed by 0-4 cm; real plants of one genotype differ by about 12% (pooled
   within-genotype SD of log top height 0.118, 20 genotypes, reps 1-3 without the interim test
   plants or rep 4; ``estimate``). z_plant ~ N(0, 1) from its own stream, HEIGHT_SD from ``estimate``.
3. Droop. Generated leaves drooped 8-27 deg less than real ones at the same length, most on the
   longest leaves, and G49's season-mean target was dominated by young leaves. G51 adds a droop offset
   by leaf length (piecewise linear between length classes), calibrated per genotype on the training
   plants' droop in each class.
4. Twist and fold. Every leaf, real reconstruction or generated, had the template's 12 deg twist and
   a flat blade: NeuroSymRec fits neither twist nor fold. G51 draws each leaf a twist (TWIST_DEG,
   either way round) and a midrib fold (FOLD), from its own stream. NOT measured: chosen by eye
   against the facility photos, and to be reported as such. Both move only the blade edges, so every
   measured trait and score is unchanged; they change the look and the surface a synthetic scan sees.

Same seeds and streams as G50 (and so v3s): the new draws use streams of their own.

usage:
    python -m phenoparse.g51_height_shape estimate --out MODEL
    python -m phenoparse.g51_height_shape calibrate --model MODEL --genotype G --training P --params FIT --work DIR
           [--n 8] [--rounds 2] [--variation F] [--g46-model M]
    python -m phenoparse.g51_height_shape PLANT --genotype G --params FIT --seed S --out DIR --model MODEL --g46-model M
           [--span D] [--variation F] [--posture F] [--development F]
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
import zlib
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g26_development as g26
from phenoparse import g31_plant_variation as g31
from phenoparse import g50_distichous as g50

HEIGHT_STREAM, TWIST_STREAM = 5101, 5102
CLASSES = np.array([.3, .5, .7, .9])          # m: centres of the leaf-length classes (20-40, 40-60, 60-80, 80+ cm)
EDGES = np.array([.2, .4, .6, .8, 9.])
MIN_LEAF_DAYS = 5                             # a class is calibrated only with this many real and generated leaf-days
TWIST_DEG = (60., 160.)                       # |twist| base to tip, uniform; sign at random (not measured: by eye)
FOLD = (.15, .35)                             # midrib fold (engine leafCurl, edges lifted), uniform (not measured: by eye)
CAL_SEED = 7100
RECON = Path("data/g4d_reconstructions")
TASSEL = Path("data/g4d_tassel.json")


# ---------------------------------------------------------------- measurement

def leaf_rows(xml: Path):
    leaves = list(ET.parse(xml).getroot().iter("leaf"))
    h = np.cumsum([float(l.get("distance")) for l in leaves])
    ln = np.array([float(l.get("leafLength")) for l in leaves])
    droop = -np.array([float(l.get("droopiness")) for l in leaves])
    vis = ln >= g24.VISIBLE
    return h[vis], ln[vis], droop[vis]


def measure(folders: list[Path]) -> dict:
    """Top visible attachment per day and droop by length class over all days."""
    tops, by_class = [], defaultdict(list)
    for f in folders:
        h, ln, droop = leaf_rows(f / "plant.xml")
        tops.append(float(h.max()) if len(h) else 0.)
        for c, d in zip(np.searchsorted(EDGES, ln, side="right") - 1, droop):
            if 0 <= c < len(CLASSES):
                by_class[int(c)].append(float(d))
    return {"top": tops, "droop": {c: v for c, v in by_class.items()}}


def droop_offset(L, offsets) -> np.ndarray:
    return np.interp(np.asarray(L, float), CLASSES, np.asarray(offsets, float))


# ---------------------------------------------------------------- estimate (height spread)

def estimate(days=(15, 20, 25), exclude=(), only=None) -> dict:
    """Pooled within-genotype SD of log top visible attachment on per-scan reconstructions of reps 1-3
    (never rep 4, never ``exclude``; only ``only`` when given), at a few ages before the tassel; median of up to 3 scans
    near each age."""
    t0 = datetime(2024, 7, 30)
    def day(name):
        d, t = name.split("_")[2], name.split("_")[3][:8]
        return (datetime.strptime(f"{d} {t}", "%Y-%m-%d %H-%M-%S") - t0).total_seconds() / 86400
    tassel = json.loads(TASSEL.read_text())
    plants = defaultdict(list)
    for x in RECON.glob("7-29-24-*/plant.xml"):
        plants[x.parent.name.split("_")[1]].append((day(x.parent.name), x))
    ss = df = 0.
    per_day = {}
    for D in days:
        g = defaultdict(list)
        for p, scans in plants.items():
            if p.endswith("-4") or p in exclude or p not in tassel or (only is not None and p not in only):
                continue
            scans = sorted(scans)[:tassel[p]["scans_before_tassel"]]
            near = sorted((abs(d - D), x) for d, x in scans if abs(d - D) <= 1.6)[:3]
            tops = [leaf_rows(x)[0].max() for _, x in near if len(leaf_rows(x)[0])]
            if tops:
                g[p.split("-")[2]].append(float(np.log(np.median(tops))))
        s = sum(np.var(v, ddof=1) * (len(v) - 1) for v in g.values() if len(v) >= 2)
        d = sum(len(v) - 1 for v in g.values() if len(v) >= 2)
        per_day[D] = {"sd": float(np.sqrt(s / d)) if d else None, "df": d}
        ss, df = ss + s, df + d
    return {"height_sd": float(np.sqrt(ss / df)), "height_df": int(df), "by_day": per_day, "excluded": sorted(exclude),
            "genotypes": {}}


# ---------------------------------------------------------------- generation

def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             g46_model: dict, model: dict, dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    gm = model.get("genotypes", {}).get(genotype, {})
    z = float(np.random.default_rng([seed, HEIGHT_STREAM]).normal())
    scale = float(np.exp(gm.get("log_height", 0.) + model["height_sd"] * z))
    offsets = gm.get("droop", [0.] * len(CLASSES))
    original_develop, original_arrange = g26.develop, g50.arrange

    def develop(model_, genotype_, days_, present, top, bottom, node, start, rng):
        top, bottom = np.asarray(top, float), np.asarray(bottom, float)
        top = top[0] + (top - top[0]) * scale                 # the start plant kept, its growth scaled
        bottom = np.minimum(bottom[0] + (bottom - bottom[0]) * scale, top)
        return original_develop(model_, genotype_, days_, present, top, bottom, node, start, rng)

    def arrange(written, *args, **kwargs):
        info = original_arrange(written, *args, **kwargs)
        for xml in written:
            tree = ET.parse(xml)
            tracks = json.loads((xml.parent / "tracks.json").read_text())
            for l, t in zip(tree.getroot().iter("leaf"), tracks):
                L = float(l.get("leafLength"))
                l.set("droopiness", f"{float(l.get('droopiness')) - float(droop_offset(L, offsets)):.8f}")
                r = np.random.default_rng([seed, TWIST_STREAM, zlib.crc32(str(t).encode())])
                l.set("leafTwist", f"{float(r.choice([-1., 1.]) * r.uniform(*TWIST_DEG)):.8f}")
                l.set("leafCurl", f"{float(r.uniform(*FOLD)):.8f}")
            tree.write(xml)
        return info

    g26.develop, g50.arrange = develop, arrange
    try:
        written = g50.generate(plant, genotype, params, days, seed, out, variation, g46_model, dev=dev, posture=posture)
    finally:
        g26.develop, g50.arrange = original_develop, original_arrange
    (out / "g51.json").write_text(json.dumps({"height_scale": scale, "height_z": z, "log_height": gm.get("log_height", 0.),
                                              "droop_offsets": list(offsets), "twist_deg": TWIST_DEG, "fold": FOLD}, indent=1))
    return written


# ---------------------------------------------------------------- calibration

def gaps(real: dict, gen: list[dict]) -> tuple[float, list[float]]:
    """Height: mean over days with real growth > 5 cm of log(real growth / mean generated growth) since the
    start scan. Droop: real minus generated mean per class (None where either side is too thin)."""
    tr = np.asarray(real["top"]); tg = np.mean([g["top"] for g in gen], axis=0)
    grow_r, grow_g = tr - tr[0], tg - tg[0]
    ok = (grow_r > .05) & (grow_g > .01)
    h = float(np.mean(np.log(grow_r[ok] / grow_g[ok]))) if ok.any() else 0.
    d = []
    for c in range(len(CLASSES)):
        rv = real["droop"].get(c, [])
        gv = [x for g in gen for x in g["droop"].get(c, [])]
        d.append(float(np.mean(rv) - np.mean(gv)) if len(rv) >= MIN_LEAF_DAYS and len(gv) >= MIN_LEAF_DAYS else None)
    return h, d


def fill(d: list) -> list[float]:
    """Classes too thin to calibrate take the nearest calibrated class's value (0 if none)."""
    known = [i for i, x in enumerate(d) if x is not None]
    return [d[i] if d[i] is not None else (d[min(known, key=lambda k: abs(k - i))] if known else 0.) for i in range(len(d))]


def calibrate(model_path: Path, genotype: str, training: list[str], params: Path, work: Path, g46_model: Path,
              n: int = 8, rounds: int = 2, variation: Path = g31.VARIATION) -> dict:
    fit = json.loads(params.read_text())["parameters"]
    var, gm46 = json.loads(variation.read_text()), json.loads(g46_model.read_text())
    dev = json.loads(g24.DEVELOPMENT.read_text())
    real = {p: measure([f for _, f in g23.plant_scans(p)]) for p in training}
    model = json.loads(model_path.read_text())
    entry = model["genotypes"].setdefault(genotype, {"log_height": 0., "droop": [0.] * len(CLASSES), "rounds": []})
    model_path.write_text(json.dumps(model, indent=1))
    for rnd in range(len(entry["rounds"]), rounds):
        model = json.loads(model_path.read_text())
        entry = model["genotypes"][genotype]
        hs, ds = [], []
        for p in training:
            days = [d for d, _ in g23.plant_scans(p)]
            gen = []
            for j in range(n):
                out = work / genotype / f"round{rnd}" / f"{p}_{j:02d}"
                if not (out / "g51.json").exists():
                    generate(p, genotype, fit, days, CAL_SEED + j, out, var, gm46, model, dev=dev)
                gen.append(measure(sorted(out.glob("day_*"))))
            h, d = gaps(real[p], gen)
            hs.append(h); ds.append(d)
        h = float(np.mean(hs))
        d = fill([float(np.mean([x[c] for x in ds if x[c] is not None])) if any(x[c] is not None for x in ds) else None
                  for c in range(len(CLASSES))])
        entry["rounds"].append({"round": rnd, "log_height": entry["log_height"], "droop": entry["droop"],
                                "height_gap": h, "droop_gap": d})
        entry["log_height"] = entry["log_height"] + h
        entry["droop"] = [a + b for a, b in zip(entry["droop"], d)]
        model_path.write_text(json.dumps(model, indent=1))
    return model["genotypes"][genotype]


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "estimate":
        ap = argparse.ArgumentParser(description="G51 height spread")
        ap.add_argument("estimate")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--exclude", nargs="*", default=[])
        a = ap.parse_args()
        m = estimate(exclude=a.exclude)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(m, indent=1))
        print(f"height_sd {m['height_sd']:.3f} (df {m['height_df']})")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G51 calibration")
        ap.add_argument("calibrate")
        ap.add_argument("--model", type=Path, required=True)
        ap.add_argument("--genotype", required=True)
        ap.add_argument("--training", nargs="+", required=True)
        ap.add_argument("--params", type=Path, required=True)
        ap.add_argument("--work", type=Path, required=True)
        ap.add_argument("--g46-model", type=Path, required=True)
        ap.add_argument("--n", type=int, default=8)
        ap.add_argument("--rounds", type=int, default=2)
        ap.add_argument("--variation", type=Path, default=g31.VARIATION)
        a = ap.parse_args()
        c = calibrate(a.model, a.genotype, a.training, a.params, a.work, a.g46_model, a.n, a.rounds, a.variation)
        for r in c["rounds"]:
            print(f"{a.genotype} round {r['round']}: height gap {r['height_gap']:+.3f}  droop gap "
                  + " ".join(f"{x:+.1f}" for x in r["droop_gap"]), flush=True)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="G51 model (height spread, offsets)")
    ap.add_argument("--g46-model", type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.g46_model.read_text()), json.loads(a.model.read_text()),
                    dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
