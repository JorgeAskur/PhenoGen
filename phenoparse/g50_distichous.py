"""G50: strict distichous leaf arrangement on top of v3s (G48 fits, G46 driver with no parts).

Maize leaves alternate: each leaf points opposite the leaf below it. The generator learned its
arrangement from the reconstructions, which do not alternate cleanly (consecutive real leaves:
median gap 155 deg, 17% on the same side; only about a fifth of those are order swaps of leaves at
nearly the same height), and it copied their 150-160 deg "open side" lean between the two rows and
their day-to-day direction noise (a generated leaf could wander 40 deg over its life). G24 also
picks a new leaf's side from the leaf below it at birth, when its attachment can still sit below
the top start leaf. G50 sets every leaf's direction once the whole sequence is known, just before
meshing (so the ground contact and collision passes see the final directions):

- rows: leaves alternate up the stem (stem order = attachment height on the leaf's last day);
  the plane is local (leaves within WINDOW places), so it still turns slowly up the stem;
- a leaf whose own direction (its circular mean over its life) is on the wrong side is turned by
  180 deg; it keeps its own deviation from its row up to CLIP deg;
- over time a leaf keeps its own small drift, at most DRIFT deg from its direction;
- new leaves are drawn with SCATTER deg of spread and no lean; side bends go either way at random
  (G24's "arrangement" switch).

Everything else is v3s, byte for byte (same seeds, same streams); only leafAzimuthDeg and
sideBend differ.

usage (as g46_genotype_calibration's generate, without --parts; with no parts that is v3 h5 w0.35, byte for byte
the same as phenoparse.g38_generator_v3 --hold 5 --width-scale 0.35, checked 2026-10-20):
    python -m phenoparse.g50_distichous PLANT --genotype G --params FIT --seed S --out DIR [--model M]
           [--span D] [--variation F] [--posture F] [--development F]
"""
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g46_genotype_calibration as g46

SCATTER = 10.          # deg: a new leaf's spread around its row (not measurable on our scans; a typical value)
CLIP = 20.             # deg: furthest a leaf's direction sits from its row
DRIFT = 10.            # deg: furthest a leaf turns from its own direction over its life
WINDOW = 3             # the local plane: leaves within this many places up or down the stem


def wrap(x):
    return (np.asarray(x, float) + 180.) % 360. - 180.


def circ_mean(a) -> float:
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(np.asarray(a, float)))))) % 360.)


def alternate(centres, clip=CLIP, window=WINDOW) -> tuple[list[float], dict]:
    """Leaf directions in stem order -> the same leaves on alternating rows. The local plane comes
    from the doubled angles of nearby leaves; the parity (which row the lowest leaf is on) is the
    one that turns fewer leaves round."""
    a = np.asarray(centres, float)
    n = len(a)
    if n < 2:
        return a.tolist(), {"flipped": 0, "clipped": 0}
    planes = np.array([g24.leaf_plane(a[max(0, i - window):i + window + 1]) for i in range(n)])
    planes = np.degrees(np.unwrap(np.radians(2. * planes))) / 2.   # a plane is mod 180: keep it continuous up the stem
    best = None
    for parity in (0, 1):
        rows = (planes + 180. * ((np.arange(n) + parity) % 2)) % 360.
        miss = int((np.abs(wrap(a - rows)) > 90.).sum())
        if best is None or miss < best[0]:
            best = (miss, rows)
    rows = best[1]
    d = wrap(a - rows)
    flip = np.abs(d) > 90.
    d = np.where(flip, wrap(d + 180.), d)
    clipped = np.abs(d) > clip
    d = np.clip(d, -clip, clip)
    return ((rows + d) % 360.).tolist(), {"flipped": int(flip.sum()), "clipped": int(clipped.sum())}


def arrange(written: list[Path], clip=CLIP, drift=DRIFT, window=WINDOW) -> dict:
    """Rewrite every day's leaf directions (identities from tracks.json) to alternate."""
    days = []
    for xml in written:
        tree = ET.parse(xml)
        leaves = list(tree.getroot().iter("leaf"))
        h = np.cumsum([float(l.get("distance")) for l in leaves])
        days.append((xml, tree, leaves, h, json.loads((xml.parent / "tracks.json").read_text())))
    path, last_h = {}, {}
    for _, _, leaves, h, tracks in days:
        for l, hh, t in zip(leaves, h, tracks):
            path.setdefault(t, []).append(float(l.get("leafAzimuthDeg")))
            last_h[t] = float(hh)
    order = sorted(path, key=lambda t: last_h[t])
    centre = {t: circ_mean(path[t]) for t in order}
    new, info = alternate([centre[t] for t in order], clip, window)
    target = dict(zip(order, new))
    for xml, tree, leaves, _, tracks in days:
        for l, t in zip(leaves, tracks):
            own = float(wrap(float(l.get("leafAzimuthDeg")) - centre[t]))
            l.set("leafAzimuthDeg", f"{(target[t] + np.clip(own, -drift, drift)) % 360.:.8f}")
        tree.write(xml)
    return {**info, "leaves": len(order)}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, dev: dict | None = None, posture: Path = g24.POSTURE, scatter=SCATTER, clip=CLIP,
             drift=DRIFT) -> list[Path]:
    original_generate, original_mesh = g24.generate, g21.mesh_all
    done = {}

    def mesh_all(xmls, *args, **kwargs):
        if not done:                         # G24 meshes every day once, right after writing them
            done.update(arrange(list(xmls), clip, drift))
        return original_mesh(xmls, *args, **kwargs)

    def generate_distichous(plant_, genotype_, params_, days_, seed_, out_, tp=None, dev=None, posture=g24.POSTURE):
        dev = copy.deepcopy(dev) if dev is not None else {"genotypes": {}}
        dev.setdefault("genotypes", {}).setdefault(genotype_, {})["side_sd_deg"] = scatter
        added = "arrangement" not in g24.ABLATE
        g24.ABLATE.add("arrangement")
        g21.mesh_all = mesh_all
        try:
            return original_generate(plant_, genotype_, params_, days_, seed_, out_, tp=tp, dev=dev, posture=posture)
        finally:
            g21.mesh_all = original_mesh
            if added:
                g24.ABLATE.discard("arrangement")

    g24.generate = generate_distichous
    try:
        written = g46.generate(plant, genotype, params, days, seed, out, variation, model, (), dev=dev, posture=posture)
    finally:
        g24.generate = original_generate
    (out / "distichous.json").write_text(json.dumps({"scatter_deg": scatter, "clip_deg": clip, "drift_deg": drift,
                                                     **done}, indent=1))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True, help="a G23/G48 fit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, help="G46 model file (not read with no parts; default: none)")
    ap.add_argument("--span", type=float)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    params = json.loads(a.params.read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, json.loads(a.variation.read_text()),
                    json.loads(a.model.read_text()) if a.model else {}, dev=json.loads(a.development.read_text()), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
