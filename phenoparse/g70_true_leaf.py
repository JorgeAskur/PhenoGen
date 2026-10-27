"""G70: the leaves grow into the shape real leaves of their genotype have at the end, learned from the photos.

The user (2026-10-23) on G69: "the drops in the leaves still dont look too real"; chose option B: learn the leaf shape
from the photos, each genotype's look at the end as the reference. Side by side, G69's leaves left the stem at 25-45
deg, ran out short and flat, and hung their ends as thin vertical strips; the real ones rise at 45-60 deg, are much
longer than reconstructed (R227-1's middle leaves 86-106 cm against 70-79; B73-1's second 92 against 63: the carved
voxels lose the hanging end), arch over away from the stem and hang the outer part in a curve.

Each real leaf at the end of the generator's window (the last 2 scans of every training plant) is traced in the photos
(scripts/g70_photo_leaf.py), fitted with the arc engine's native parameters (phenoparse/g70_leaf_shape.py) and matched
to its reconstructed leaf (scripts/g70_shape_table.py). A SAMPLE is one such leaf: its rank from the top among the
reconstructed leaves, its length over the reconstructed length, and its fitted leafAngle, droopiness, droopExponent,
hangFrom, hangBlend (drawn as one: the five trade off against each other, so they are not averaged).

Generation is G69's (G60 + G62 + life, late droop cap, waves and width, dying leaves, whorl, seen view) with:
- no G68/G69 hanging tips or late hang, and no G63 breaks: the photo shapes carry the arch and the hang (the engine's
  "break" was the stand-in for an arch-then-hang the droop curve could not draw);
- each leaf below the top TOP_FREE seen leaves draws a sample of its genotype at its rank (on its last day; within
  RANK_TOL, else the nearest ranks) and grows into it: length x (1 + (ratio - 1) s), the five parameters from its own
  toward the sample's, s rising from 0 to 1 over GROW days from when it leaves the top TOP_FREE (G69's top_free);
- the seen view (realism, against reconstructions) keeps the leaf as reconstructed: its own length, angle, droop and
  exponent, no hang.

    python -m phenoparse.g70_true_leaf model --fold-shapes reports/g70_shapes.json --plants P1 P2 ... --out g70.json
    python -m phenoparse.g70_true_leaf PLANT --genotype G --params ... --photo g70.json (G69's arguments otherwise)
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62
from phenoparse import g69_hang_arc as g69

KEYS = ("leafAngle", "droopiness", "droopExponent", "hangFrom", "hangBlend")
RANK_TOL = 1
# days to grow into the photo shape after leaving the top TOP_FREE (10 left the top 4-6 leaves of Mo17-1 and HP301-1
# straight spikes at day 36; the real rank-3 leaves already arch over)
GROW = 5.
RATIO = (.9, 1.8)                              # samples with a length ratio outside are tracing failures
MAX_RMS = 1.5                                  # cm: worse fits are left out
# the shortest blend into the hang: fits with less (HP301-2's: .05) hooked the generated ends straight down as thin
# strips (fold-1 test, day 36)
BLEND_MIN = .2
# the photos' hanging blades turn their face to the side (they twist about the midrib as they hang); G69's kept their
# width level and read as thin strips from the side: a photo-shaped leaf twists TWIST deg more base to tip (a draw per
# leaf, either way), growing in with s
# cut traces: where the rig's skeleton stops at the top of the arch and the photo trace of the hanging end fails, a
# hanging leaf reads as level (B73-2's 4th leaf, day 36: traced to the crest, hanging 30 cm beyond); the generated B73,
# R227, CML247, HP301, Mo17 drooped less than any of their real plants (B73-1 tips -0.03 of the length against -0.04 to
# -0.25; the user, 2026-10-23: B73, R227, CML247 "should arch more", HP301, Mo17 "drop more"). In a genotype whose
# leaves below the top FILTER_RANK mostly hang (HANG_SHARE of its samples end END_HANG below the collar or lower), the
# rest of those samples are taken as cut and left out; genotypes with upright leaves (F196, PHT73) keep all
FILTER_RANK, END_HANG, HANG_SHARE = 4, -.1, .5
TWIST = (40., 90.)
TWIST_FULL = .6                                # m: shorter blades twist in proportion (B73-2's short lower leaves corkscrewed)
SEEN = ("leafLength", "leafAngle", "droopiness", "droopExponent")
# margin waves: the user (2026-10-23) "the waviness is still off". Close up (B73-1 day 36) the real blades ripple in a
# crisp zig-zag every ~10 cm all along the arch; G69's waves (amplitude from the reconstruction x A_EYE) were the same
# length but soft. Each edge's amplitude is WAVE_REL x the half-width x the leaf's and side's own factor (G69's
# wave_look), wavelength and phase kept
WAVE_REL = .8
# the user on those: "the waviness looks wierd": close up, short tall waves read as a coiled spring or a cockscomb where a
# leaf drew a short wavelength (HP301-1's upper leaves); the real blades undulate in long smooth turns, face-on to edge-on
# like a ribbon. The wavelength x WAVE_LONG (~15 cm), the two edges in antiphase (the blade rocks about its midrib), the
# amplitude WAVE_REL2 x the half-width, at most WAVE_STEEP x the wavelength
# the user on those: "make them more wavy": x1.5 the amplitude at ~12 cm (shaded side views of CML247-1, day 37: the
# real zig-zag without the crinkle twice the amplitude gave)
WAVE_LONG, WAVE_REL2, WAVE_STEEP = .75, .96, .25
# leaves after the last one the generator draws: G69 added one every 3-5 days to the end, five 34-51 cm leaves fanned at
# Mo17-1's top on day 36 (its reconstructed leaves stop two weeks before); the user: "the whorl still has too many leaves
# at the end". Near flowering the plants add few: at most FUTURE_MAX
FUTURE_MAX = 2


def model(shapes: dict, plants: list[str]) -> dict:
    """SHAPES: scripts/g70_shape_table.py's output; PLANTS: the fold's training plants -> genotype -> samples."""
    out: dict = {}
    for p in plants:
        g = p.split("-")[2]
        for x in shapes.get(p, []):
            r, f = x["recon"], x["fit"]
            if r is None or f["rms"] > MAX_RMS:
                continue
            ratio = f["leafLength"] / (100. * r["leafLength"])
            if not RATIO[0] <= ratio <= RATIO[1]:
                continue
            out.setdefault(g, []).append({"rank": r["rank_top"], "ratio": ratio, **{k: f[k] for k in KEYS},
                                          "plant": p, "day": x["day"], "end": tip_end(f)})
    for g, v in out.items():
        low = [x for x in v if x["rank"] >= FILTER_RANK]
        if low and np.mean([x["end"] <= END_HANG for x in low]) >= HANG_SHARE:
            out[g] = [x for x in v if x["rank"] < FILTER_RANK or x["end"] <= END_HANG]
    return out


def tip_end(f: dict) -> float:
    """The tip's height over the blade length (the collar at 0), as the generator draws the shape."""
    from phenoparse import g70_leaf_shape as S
    C = S.centreline(1., f["leafAngle"], f["droopiness"], f["droopExponent"], f["hangFrom"], max(f["hangBlend"], BLEND_MIN))
    return float(C[-1, 1] / np.sum(np.hypot(*np.diff(C, axis=0).T)))


def pick(samples: list[dict], rank: int, u: float, tol: int = RANK_TOL) -> dict | None:
    if not samples:
        return None
    ranks = np.array([s["rank"] for s in samples])
    near = [s for s, r in zip(samples, ranks) if abs(r - rank) <= tol]
    if not near:
        d = np.abs(ranks - rank)
        near = [s for s, x in zip(samples, d) if x == d.min()]
    return near[int(u * len(near)) % len(near)]


def apply(written: list[Path], samples: list[dict], seed: int, plant: str) -> dict:
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    seen, rank = g69.seen_ranks(written)
    grow = g69.top_free(written, GROW)
    last = {}
    for (day, t), r in rank.items():
        if t not in last or day > last[t][0]:
            last[t] = (day, r)
    draw, twist = {}, {}
    for t, (_, r) in last.items():
        rng = np.random.default_rng([7001, seed, zlib.crc32(plant.encode()), zlib.crc32(str(t).encode())])
        u = float(rng.random())
        draw[t] = pick(samples, r, u)
        twist[t] = float(rng.uniform(*TWIST)) * (1. if rng.random() < .5 else -1.)
    n = 0
    for x in written:
        day = float(x.parent.name[4:])
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            sm = draw.get(t)
            s = grow.get((day, t), 0.)
            if sm is None or s <= 0. or l.get("seenHeld"):
                continue
            for k in SEEN:                                  # the seen view keeps the leaf as reconstructed
                if not l.get(f"seen_{k}"):
                    l.set(f"seen_{k}", l.get(k))
            L = float(l.get("leafLength"))
            l.set("leafLength", f"{L * (1. + (sm['ratio'] - 1.) * s):.6f}")
            own = {"leafAngle": float(l.get("leafAngle")), "droopiness": float(l.get("droopiness")),
                   "droopExponent": float(l.get("droopExponent")), "hangFrom": float(l.get("hangFrom", 1.)),
                   "hangBlend": float(l.get("hangBlend", sm["hangBlend"]))}
            to = {**sm, "hangBlend": max(sm["hangBlend"], BLEND_MIN)}
            for k in KEYS:
                l.set(k, f"{own[k] + (to[k] - own[k]) * s:.6f}")
            l.set("hangLimit", f"{g69.g68.HANG_LIMIT:g}")
            if not l.get("seen_leafTwist"):
                l.set("seen_leafTwist", l.get("leafTwist", "0"))
            # short blades barely hang: the twist scales with the blade's length up to TWIST_FULL
            tw = twist[t] * s * min(1., float(l.get("leafLength")) / TWIST_FULL)
            l.set("leafTwist", f"{float(l.get('seen_leafTwist')) + tw:.6f}")
            for k in ("breakPos", "breakAngle"):
                l.attrib.pop(k, None)
            n += 1
        tree.write(x)
    return {"photo_shaped_leaf_days": n, "photo_samples": len(samples)}


# the top: the user (2026-10-23) "b73 is the one that looks the best now, make sure the others look similar to the
# genotype". The top leaves (the top TOP_FREE and the later leaves the whorl adds) kept the reconstruction's pose, an
# upright Y on every plant - B73's top, not Mo17's, R227's or CML247's (arching over) or HP301's (steep then folded down
# by the stem: its top-3 photo leaves end -0.39 to -0.63 of their length below the collar). After the whorl, each leaf
# not yet photo-shaped draws a sample at its rank on the last day (top first) and grows into it over GROW days from the
# day it is first drawn full (R227-1's top leaves are first full 0-5 days before the end; the photos' young leaves below
# the whorl spike already arch); leaves still in the whorl stay the spike
def top(written: list[Path], samples: list[dict], seed: int, plant: str) -> int:
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    is_em = lambda l: abs(float(l.get("distance")) - g69.g66.EMERGE_DISTANCE) < 1e-9
    first, rank, shaped = {}, {}, set()                # shaped: leaves apply() grows into a sample on some day
    for x in written:
        day = float(x.parent.name[4:])
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, ET.parse(x).getroot().iter("leaf")):
            if not is_em(l):
                first.setdefault(t, day)
            if l.get("seen_leafLength"):
                shaped.add(t)
    last = ET.parse(written[-1])
    tr = json.loads((written[-1].parent / "tracks.json").read_text())
    ys = g69.node_heights(last)
    for k, (y, t) in enumerate(sorted(zip(ys, tr), key=lambda q: -q[0])):
        rank[t] = k + 1
    draw, twist = {}, {}
    for t, r in rank.items():
        rng = np.random.default_rng([7002, seed, zlib.crc32(plant.encode()), zlib.crc32(str(t).encode())])
        # the exact rank (else the nearest): the top differs most by genotype (B73's top samples end level or up,
        # HP301's fold down) and within one rank B73's top drew its third leaf's arch
        draw[t] = pick(samples, r, float(rng.random()), tol=0)
        twist[t] = float(rng.uniform(*TWIST)) * (1. if rng.random() < .5 else -1.)
    n = 0
    for x in written:
        day = float(x.parent.name[4:])
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            sm = draw.get(t)
            # the topmost leaf stays upright (the newest unrolled leaf stands up in every genotype's photos; only one or
            # two photo leaves per genotype sit in the top three, the rig leaves the youngest uncoloured)
            if sm is None or t not in first or t in shaped or rank.get(t) == 1 or is_em(l) or l.get("seenHeld"):
                continue
            s = float(np.clip((day - first[t]) / GROW, 0., 1.))
            if s <= 0.:
                continue
            for k in SEEN:
                l.set(f"seen_{k}", l.get(k))
            l.set("seen_leafTwist", l.get("leafTwist", "0"))
            L = float(l.get("leafLength"))
            l.set("leafLength", f"{L * (1. + (sm['ratio'] - 1.) * s):.6f}")
            own = {"leafAngle": float(l.get("leafAngle")), "droopiness": float(l.get("droopiness")),
                   "droopExponent": float(l.get("droopExponent")), "hangFrom": float(l.get("hangFrom", 1.)),
                   "hangBlend": float(l.get("hangBlend", max(sm["hangBlend"], BLEND_MIN)))}
            to = {**sm, "hangBlend": max(sm["hangBlend"], BLEND_MIN)}
            for k in KEYS:
                l.set(k, f"{own[k] + (to[k] - own[k]) * s:.6f}")
            l.set("hangLimit", f"{g69.g68.HANG_LIMIT:g}")
            tw = twist[t] * s * min(1., float(l.get("leafLength")) / TWIST_FULL)
            l.set("leafTwist", f"{float(l.get('seen_leafTwist')) + tw:.6f}")
            n += 1
        tree.write(x)
    return n


def waves(written: list[Path], seed: int, plant: str) -> int:
    n = 0
    for x in written:
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            if float(l.get("waveLAmp", 0)) <= 0. and float(l.get("waveRAmp", 0)) <= 0.:
                continue
            wl = g69.wave_look(t, seed, plant)
            freq = float(l.get("waveLFreq")) * WAVE_LONG
            lam = 4. * float(l.get("leafLength")) / max(freq, 1e-6)          # m
            for sd in "LR":
                amp = min(WAVE_REL2 * float(l.get("leafWidth")) / 2. * wl[sd]["amp"], WAVE_STEEP * lam)
                l.set(f"wave{sd}Amp", f"{amp / (.9 if sd == 'R' else 1.):.6f}")     # the engine draws the R edge at 0.9
                l.set(f"wave{sd}Freq", f"{freq:.6f}")
            # antiphase (the engine adds 0.37 rad to the R edge)
            l.set("waveRPhase", f"{float(l.get('waveLPhase', 0.)) + np.pi - .37:.6f}")
            n += 1
        tree.write(x)
    return n


def seen_view(written: list[Path]) -> None:
    """G69's seen view, then each photo-shaped leaf back to its reconstructed length, angle, droop and exponent,
    without hang."""
    g69.seen_view(written)
    for x in written:
        f = x.with_name("plant_seen.xml")
        tree = ET.parse(f)
        for l in tree.getroot().iter("leaf"):
            if l.get("seen_leafLength"):
                for k in SEEN + ("leafTwist",):
                    l.set(k, l.get(f"seen_{k}"))
                for k in ("hangFrom", "hangBlend"):
                    l.attrib.pop(k, None)
        tree.write(f)


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model_: dict, breaks: dict, spread: dict, life_model: dict, hang: dict, photo: dict,
             dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model_, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    info_life = g69.life(sorted(written, key=lambda x: float(x.parent.name[4:])), life_model)
    gm = hang["genotype"].get(genotype, {})
    # G69's waves and width only: no hanging tips (share 0), no hang (h 0, late_hang 0)
    gm = {**gm, "share": 0., "h": 0., "late_hang": 0., "a": gm.get("a", g69.A0) * g69.A_EYE, "lam": g69.LAM_EYE,
          "wave_cap": g69.WAVE_CAP}
    n_capped = g69.cap_late(list(written), gm.get("late_droop"))
    g69.apply(list(written), gm, seed, plant)
    info = apply(list(written), photo.get(genotype, []), seed, plant)
    info["wave_leaf_days"] = waves(list(written), seed, plant)
    info = {**info, **g69.fade(list(written)), "late_capped_leaf_days": n_capped, **g69.whorl(list(written), FUTURE_MAX)}
    info["top_shaped_leaf_days"] = top(list(written), photo.get(genotype, []), seed, plant)
    seen_view(list(written))
    g21.mesh_all(list(written), get_maize()(str(g69.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": 0., "breaks": {}, "n_broken": 0}, indent=1))
    (out / "g70.json").write_text(json.dumps({"genotype": genotype, "ws": gm.get("ws", 1.), "a": gm.get("a"), **info_life, **info}, indent=1))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "model":
        ap = argparse.ArgumentParser()
        ap.add_argument("model")
        ap.add_argument("--fold-shapes", type=Path, required=True)
        ap.add_argument("--plants", nargs="+", required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        m = model(json.loads(a.fold_shapes.read_text()), a.plants)
        a.out.write_text(json.dumps(m, indent=1))
        print({g: len(v) for g, v in m.items()})
        return
    ap = argparse.ArgumentParser(description="G70 true leaf")
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    for k in ("--breaks", "--spread", "--shape", "--life", "--hang", "--photo"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    load = lambda p: json.loads(p.read_text())
    params = load(a.params)["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)]
    xmls = generate(a.plant, a.genotype, params, days, a.seed, a.out, load(a.variation), load(a.model), load(a.breaks),
                    load(a.spread), load(a.life), load(a.hang), load(a.photo), dev=load(a.development), posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
