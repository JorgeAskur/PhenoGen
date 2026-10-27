"""G67: how far each genotype's mature leaves hang, learned from the facility photos' silhouettes.

The user (2026-10-21), on the G66 GIFs: "The drop of the leaves is still not there for the plants that have it, for
example cml247 at day 26 and r227 at day 26". On those plants most mature leaves arc over and hang straight down;
the generated leaves arch out and curl only at the tip. Neither 3-D source shows it: the reconstruction draws
CML247/R227 leaves with base->tip elevation -11..-17 deg (matched or not to the rig skeleton), and the skeleton
misses leaves hanging close to the stem. The photo silhouettes do (scripts/g64_silhouettes.py, 10 views): the
width of the plant's lower third over its height, late season, photo vs generated (G63, fold 1): CML247 0.74 vs
0.44, R227 0.72 vs 0.49, PH207 0.85 vs 0.52, Mo17 0.83 vs 0.54, against B73 0.53 vs 0.52, NC310 0.72 vs 0.70, DK8 0.34
vs 0.39, PHT73 0.38 vs 0.39: hanging leaf tips widen the lower third, and only the genotypes that hang fall short.

What G67 does, after G66's leaf life and before G63's breaks: a mature leaf (maturity m rising from 0 at
MATURE[0] days after it is first drawn to 1 at MATURE[1]) droops h x DROOP_MAX x m more, scaled by its length (up to
1 at FULL_LENGTH), and its fold moves toward mid-leaf (exponent lowered by h x EXP_DROP x m, not below EXP_MIN): it
arcs over and hangs. h per genotype is chosen (grid HS, interpolated) so that the training plants grown with the
same pipeline match their photos' lower-third width over height, days >= FROM_DAY (``calibrate``; the photo traits
from scripts/g67_photo_sil.py). Both sides are measured the same way, so the photos' perspective (they read ~20%
wider than the reconstructions for all genotypes) cancels only to the extent it is common; h is clipped to HS.

usage:
    python -m phenoparse.g67_genotype_hang calibrate --set G:P1+P2:LIFECAL_DIR1+LIFECAL_DIR2 [...] --life G66 --out MODEL
    python -m phenoparse.g67_genotype_hang PLANT ... --breaks --spread --shape --life --hang (as G66, plus --hang)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g59_leaf_breaks as g59
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62
from phenoparse import g63_break_timing as g63
from phenoparse import g65_late_look as g65
from phenoparse import g66_leaf_life as g66

ROOT = Path(__file__).resolve().parents[1]
PHOTO = ROOT / "reports" / "g67_photo_sil.json"
MATURE = (6., 16.)
DROOP_MAX, EXP_DROP, EXP_MIN, FULL_LENGTH = 70., .7, .7, .5
HS = [0., .5, 1., 1.5, 2., 2.5]
FROM_DAY = 18.


def apply(written: list[Path], h: float) -> None:
    if h <= 0:
        return
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    first = {}
    for x in written:
        day = float(x.parent.name[4:])
        for t in json.loads((x.parent / "tracks.json").read_text()):
            first.setdefault(t, day)
    for x in written:
        day = float(x.parent.name[4:])
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            m = float(np.clip((day - first[t] - MATURE[0]) / (MATURE[1] - MATURE[0]), 0., 1.))
            if m <= 0:
                continue
            L = float(l.get("leafLength"))
            dr = -float(l.get("droopiness")) + h * DROOP_MAX * m * min(1., L / FULL_LENGTH)
            ex = max(EXP_MIN, float(l.get("droopExponent")) - h * EXP_DROP * m)
            l.set("droopiness", f"{-min(dr, 300.):.6f}")
            l.set("droopExponent", f"{ex:.6f}")
        tree.write(x)


def feature(rows: list[dict]) -> float:
    v = [r["w_low"] / r["height"] for r in rows if r and r.get("height", 0) > 0]
    return float(np.mean(v)) if v else float("nan")


def calibrate(sets: list[tuple[str, list[str], list[Path]]], life_model: dict) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from g64_silhouettes import mesh
    from phenoparse.maize_api import get_maize
    maize = get_maize()(str(g59.DLL))
    photo = json.loads(PHOTO.read_text())
    out, log = {}, {}
    for g, plants, dirs in sets:
        rows = [r for p in plants for r in photo.get(p, []) if r["day"] >= FROM_DAY]
        target = feature(rows)
        if not np.isfinite(target):
            continue
        res = []
        for h in HS:
            gen_rows = []
            for p, src in zip(plants, dirs):
                want = sorted({r["day"] for r in photo.get(p, []) if r["day"] >= FROM_DAY})
                with tempfile.TemporaryDirectory() as td:
                    dst = Path(td) / src.name
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.obj"))
                    written = sorted(dst.glob("day_*/plant.xml"))
                    g66.apply(written, life_model)
                    apply(written, h)
                    days = np.array([float(x.parent.name[4:]) for x in written])
                    for d in want:
                        x = written[int(np.argmin(abs(days - d)))]
                        maize.load_xml(str(x)); maize.rebuild(); maize.save_obj(str(x.with_name("plant.obj")))
                        gen_rows.append(mesh(x.with_name("plant.obj")))
            res.append(feature(gen_rows))
        res = np.array(res)
        ok = np.isfinite(res)
        # the h whose feature is nearest the photo's (interpolated along the grid; monotone in h in practice)
        hs = np.array(HS)[ok]; r = res[ok]
        order = np.argsort(r)
        h = float(np.interp(target, r[order], hs[order])) if len(r) > 1 else 0.
        out[g] = float(np.clip(h, HS[0], HS[-1]))
        log[g] = {"photo": target, "generated": dict(zip(map(str, HS), res.tolist())), "h": out[g]}
        print(f"{g:7s} photo {target:.2f} | " + " ".join(f"h{hh:g} {v:.2f}" for hh, v in zip(HS, res)) + f" -> h {out[g]:.2f}",
              flush=True)
    return {"h": out, "log": log, "droop_max": DROOP_MAX, "exp_drop": EXP_DROP, "mature": MATURE}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, shape: dict, life_model: dict, hang: dict,
             dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    g65.apply(list(written), shape)
    info_life = g66.apply(list(written), life_model)
    h = hang["h"].get(genotype, 0.)
    apply(list(written), h)
    info = g63.apply(list(written), breaks, genotype, seed, plant)
    g21.mesh_all(list(written), get_maize()(str(g59.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g67.json").write_text(json.dumps({"genotype": genotype, "h": h, **info_life}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G67 genotype hang")
        ap.add_argument("calibrate")
        ap.add_argument("--set", nargs="+", required=True, help="G:P1+P2:DIR1+DIR2")
        ap.add_argument("--life", type=Path, required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        sets = [(s.split(":")[0], s.split(":")[1].split("+"), [Path(x) for x in s.split(":", 2)[2].split("+")]) for s in a.set]
        m = calibrate(sets, json.loads(a.life.read_text()))
        a.out.write_text(json.dumps(m, indent=1))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    for k in ("--breaks", "--spread", "--shape", "--life", "--hang"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    load = lambda p: json.loads(p.read_text())
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, load(a.variation), load(a.model), load(a.breaks),
                    load(a.spread), load(a.shape), load(a.life), load(a.hang), dev=load(a.development), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
