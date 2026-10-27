"""G68: the hanging leaf tips the reconstruction loses, put back per genotype (replaces G67).

The user (2026-10-21), on the G66 GIFs: "The drop of the leaves is still not there for the plants that have it, for
example cml247 at day 26 and r227 at day 26". On those photos a mature leaf rises from the stem, runs out, arcs over
and hangs its tip straight down. Laid over the photo, the rig's skeleton (and so the reconstruction, which matches it:
the tip's fall below the leaf's highest point, longest leaves, CML247 0.28 vs 0.30, R227 0.33 vs 0.32) stops where
the blade turns down: the carved voxels lose the thin vertical tip, on nearly every mature leaf of CML247 and R227
(scripts/g68_photo_tips.py measures it on the photos: R227 day 26, 15-54 cm on the hanging leaves). The generator,
calibrated to the reconstruction, never had those tips. G67 tried more droop instead; the engine turns the blade by
droop x t^exponent to the tip, so it curled leaves past vertical into loops and arced them next to the stem.

What G68 does, after G66's leaf life and before G63's breaks, in the hang engine (procmaize_hang/: the break build
plus two native leaf parameters, hangLimit: the turn stops when the blade heads that many degrees below horizontal,
and hangFrom: past that fraction of the blade it heads hangLimit below horizontal; absent, the meshes are
bit-identical to the break build). Every leaf gets hangLimit HANG_LIMIT (no blade curls back toward the stem). A
mature leaf (k = maturity x min(1, length / FULL), maturity rising from 0 at MATURE[0] days after the leaf is first
drawn to 1 at MATURE[1]) grows its genotype's tip, tip x k: the blade is that much longer, its droop is rescaled so
the reconstructed part keeps its shape (droop / t0^exponent, t0 = old length / new length), and it hangs from t0
(hangFrom). A break (G63) still wins past its own position. On the photos only some leaves hang a tip, and those
tips are long (R227 day 26: 15-54 cm on 5 of 10 leaves; spread evenly, the mean would give every leaf a 6-12 cm
hook), so per genotype, from its training plants' photos (days >= FROM_DAY): the share of skeleton leaves with a
missing tip > HANG_CM, and the lengths of those tips. Each leaf (track) draws once, for its whole life (seeded by
seed, plant, track): it hangs a tip with probability share x k / mean k (mean k over the same plants' generated
leaves >= MIN_LEN, days >= FROM_DAY: older, longer leaves hang more, the expected share stays the photos'), and its
tip length from the genotype's tips (quantile at a second draw), clipped to TIP_MAX; the tip grows in as k.

usage:
    python -m phenoparse.g68_hang_reach calibrate --set G:P1+P2:DIR1+DIR2 [...] --life G66 --out MODEL
    python -m phenoparse.g68_hang_reach PLANT ... --breaks --spread --shape --life --hang (as G67)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62
from phenoparse import g63_break_timing as g63
from phenoparse import g65_late_look as g65
from phenoparse import g66_leaf_life as g66

ROOT = Path(__file__).resolve().parents[1]
DLL = ROOT / "procmaize_hang" / "build" / "maize_c_api.dll"
TIPS = ROOT / "reports" / "g68_photo_tips.json"
MATURE = (6., 16.)
FULL = .5
HANG_LIMIT = 90.
MIN_TIP = .02                                  # m: shorter tips are left off
HANG_CM = 5.                                   # a photo leaf hangs a tip when more than this is missing
MIN_LEN = .2
TIP_MAX = 50.                                  # cm
FROM_DAY = 18.


def maturity(written: list[Path]):
    """(xml, tree, [(leaf element, k)]) per day."""
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    first = {}
    for x in written:
        for t in json.loads((x.parent / "tracks.json").read_text()):
            first.setdefault(t, float(x.parent.name[4:]))
    for x in written:
        day = float(x.parent.name[4:])
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        rows = []
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            m = float(np.clip((day - first[t] - MATURE[0]) / (MATURE[1] - MATURE[0]), 0., 1.))
            rows.append((l, m * min(1., float(l.get("leafLength")) / FULL)))
        yield x, day, tree, rows


def draws(track, seed: int, plant: str) -> tuple[float, float]:
    rng = np.random.default_rng([6801, seed, zlib.crc32(plant.encode()), zlib.crc32(str(track).encode())])
    return float(rng.random()), float(rng.random())


def apply(written: list[Path], model: dict, seed: int = 0, plant: str = "") -> None:
    """MODEL: one genotype's {"share", "tips" (cm), "mean_k"}."""
    share, tips, mean_k = model.get("share", 0.), np.asarray(model.get("tips", []), float), model.get("mean_k", 1.)
    for x, _, tree, rows in maturity(written):
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, (l, k) in zip(tr, rows):
            l.set("hangLimit", f"{HANG_LIMIT:g}")
            u, v = draws(t, seed, plant)
            if not len(tips) or u >= share * k / max(mean_k, 1e-6):
                continue
            extra = min(float(np.quantile(tips, v)), TIP_MAX) / 100. * k
            if extra < MIN_TIP:
                continue
            L0 = float(l.get("leafLength"))
            t0 = L0 / (L0 + extra)
            ex = float(l.get("droopExponent"))
            l.set("leafLength", f"{L0 + extra:.6f}")
            l.set("droopiness", f"{float(l.get('droopiness')) / t0 ** ex:.6f}")
            l.set("hangFrom", f"{t0:.6f}")
        tree.write(x)


def calibrate(sets: list[tuple[str, list[str], list[Path]]], life_model: dict) -> dict:
    tips = json.loads(TIPS.read_text())
    out, log = {}, {}
    for g, plants, dirs in sets:
        photo = [r["tip_cm"] for p in plants for r in tips.get(p, []) if r["day"] >= FROM_DAY]
        if len(photo) < 10:
            continue
        ks = []
        with tempfile.TemporaryDirectory() as td:
            for src in dirs:
                dst = Path(td) / src.name
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.obj"))
                written = sorted(dst.glob("day_*/plant.xml"))
                g66.apply(written, life_model)
                ks += [k for _, day, _, rows in maturity(written) if day >= FROM_DAY
                       for l, k in rows if float(l.get("leafLength")) >= MIN_LEN]
        photo = np.asarray(photo)
        hanging = photo[photo > HANG_CM]
        out[g] = {"share": float(np.mean(photo > HANG_CM)), "tips": sorted(hanging.round(1).tolist()),
                  "mean_k": float(np.mean(ks)) if ks else 1.}
        log[g] = {"photo_leaves": len(photo), "share": out[g]["share"], "tip_median_cm": float(np.median(hanging)) if len(hanging) else 0.,
                  "mean_k": out[g]["mean_k"]}
        print(f"{g:7s} {len(photo)} photo leaves: {100 * out[g]['share']:.0f}% hang a tip, median {log[g]['tip_median_cm']:.1f} cm"
              f" | generated mean k {out[g]['mean_k']:.2f}", flush=True)
    return {"genotype": out, "log": log, "mature": MATURE, "hang_limit": HANG_LIMIT, "full": FULL, "hang_cm": HANG_CM}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, shape: dict, life_model: dict, hang: dict,
             dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    g65.apply(list(written), shape)
    info_life = g66.apply(list(written), life_model)
    gm = hang["genotype"].get(genotype, {})
    apply(list(written), gm, seed, plant)
    info = g63.apply(list(written), breaks, genotype, seed, plant)
    g21.mesh_all(list(written), get_maize()(str(DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g68.json").write_text(json.dumps({"genotype": genotype, "share": gm.get("share", 0.), **info_life}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G68 hanging tips")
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
