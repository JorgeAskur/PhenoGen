"""G69: leaves bend over into their hang gradually, never lift back up, hang as much as the photos show, and have wavy
edges (replaces G68).

The user (2026-10-22), on the G68 GIFs (after the gaps listed then: too little drop, plants too tall, leaves too narrow
and sparse): "those gaps are part of the problem, but also the drop of the tips happens too suddenly, and sometimes
the leaves drop and go back up for example hp301, and the leaves dont seem to be wavy enough as well". In G68:
- the tip turned straight down at one point along the blade (hangFrom: past it the heading jumps to vertical), and
  over time it appeared at nearly full length from one scan to the next (a leaf's draw switched on at maturity k
  already high: HP301-1 seed 0, one leaf 59 -> 101 cm between two scans);
- a break (G63) set the blade's heading past it to breakAngle below horizontal even where the droop already had it
  heading lower, so the blade went down and then back up (HP301-1, a leaf hanging from day 17 that breaks at day 26);
- the margin waves (engine waveLAmp/waveLFreq, set by G62 from the reconstruction, whose carved surface cannot hold
  them) are 3-12 mm with ~20 cm wavelength, and the engine fades them out over the last 20% of the blade.
Measured on the photos and on meshes the same way (scripts/g69_photo_shape.py, 10 side views): the share of the
outline that runs vertical, away from the stem (hanging blades) is 0.57-0.70 on HP301-1's photos at days 27-33
against 0.36-0.37 generated (B73-1 0.43-0.60 vs 0.42-0.49); the edge roughness is 0.09-0.12 on the photos against
0.07 generated.

Under the tips, the blade's own shape: the reconstruction's leaves bend from near the base (droop exponent, HP301,
days >= 18, leaves >= 20 cm: median 1.07-1.30 on the three plants, 10% under 0.50-0.64: the leaf arches over and
hangs), the generated ones near the tip (HP301-1 seed 0: 1.42 after G60, 1.39 after G62's spread, 1.71 after G65's
late look, 10% under 1.44; G66 then keeps each leaf's life exponent within 1.0-2.4): they run straight out and curl at
the end. G65 moved the shapes toward the photos' silhouette widths, which the lost hanging tips distort, so G69 leaves
G65 out (G60 -> G62 -> G66 -> G69 -> G63) and lets G66's one-exponent-for-life go down to EXPONENT[0].

What G69 does, after G66's leaf life and before G63's breaks, in the arc engine (procmaize_arc/: the hang build plus
four native leaf parameters; absent, the meshes are bit-identical to the hang build):
1. arc: a mature leaf (maturity k, as G68) bends over into the hang along ARC of its blade (hangBlend, smoothstep
   from the droop's heading to straight down), starting h x k of the blade before its reconstructed end (hangFrom, not
   nearer the base than START_MIN): a young leaf does not hang, a mature one arches and hangs the rest of its length,
   with no kink and no jump between scans. Lengthening the tips instead (G68's knob) would hang more only by making
   leaves longer than the reconstructions (whose longest leaves the rig skeleton exceeds by 5-10 cm, not 30-40);
2. no lift: breakNoLift on every leaf (past a break the blade heads breakAngle below horizontal or lower);
3. tips, for life: each leaf (track) draws once whether it grows a missing tip, with probability share x w / mean w
   (w = the track's longest length / FULL, at most 1), and its length (G68's photo tips, quantile at a second draw);
   the tip grows in with k from 0;
4. waves: smooth ruffles (waveSmooth: a sine whose amplitude varies smoothly wave to wave; the engine's own waves add
   per-point noise, a saw edge once they are strong), running out to WAVE_TIP of the blade (waveTipFrom), amplitude x a.
   Each leaf and each side its own (the user, 2026-10-22: "make sure the the waviness to the leaf varies per leaf and
   side, so every leaf looks different"; G24-G68 gave every leaf the same phases and both sides the same amplitude):
   per leaf and side, drawn once for the leaf's life, a phase, a wavelength (WAVE_CM x log-normal leaf and side
   factors, WAVE_SD) and an amplitude factor (log-normal, mean 1); waveLFreq/waveRFreq = 4 L / wavelength, with
   SP_PER_WAVE spline points per wave of the shorter side (within SP);
5. width: every leaf's width x ws: on the photos the blades read wider than the reconstruction's (silhouette area 1.3-2x
   the reconstruction's, fold-1 held-out plants late; the carved voxels thin them), and the user saw the generated leaves
   as narrow;
6. per genotype (``calibrate``, on its training plants grown with G60 + G62 (``train``) + G66 + G69 + G63, against
   their photos, days >= FROM_DAY): h so the vertical outline share beyond 10 cm from the stem (vert_out: the hanging
   tips without the upright whorl; on the fold-1 photos 0.42-0.70 for CML247, R227, HP301 against 0.14-0.36 for T146,
   DK8, PHT73; 0.11-0.51 on the reconstructions) matches the photos' (grid HS, at ws 1), ws so the
   silhouette area does (grid WS), h again at that ws, then a so the edge roughness does (grid AS). The reach (90th
   percentile distance from the stem) and height are reported, not fitted: the photos reach further than both the
   reconstruction and the generated plants (Mo17-1 late 43-50 cm against 25-32), partly perspective (a leaf toward the
   camera reads larger), and steeper leaves (tried: a leaf angle offset) would only shorten the reach further.

usage:
    python -m phenoparse.g69_hang_arc train PLANT --genotype G --params FIT --spread G62 --model M --out DIR [...]
        (a training plant grown with G60 + G62, no breaks, no meshes: what ``calibrate`` grows from)
    python -m phenoparse.g69_hang_arc calibrate --set G:P1+P2:DIR1+DIR2 [...] --life G66 --tips G68 --breaks G63 --out MODEL
    python -m phenoparse.g69_hang_arc PLANT ... --breaks --spread --shape --life --hang (as G68; --hang is this MODEL)
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
import zlib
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
from phenoparse import g66_leaf_life as g66
from phenoparse import g68_hang_reach as g68

ROOT = Path(__file__).resolve().parents[1]
DLL = ROOT / "procmaize_arc" / "build" / "maize_c_api.dll"
SHAPE = ROOT / "reports" / "g69_photo_shape.json"
ARC = .25                                      # m of blade the bend into the hang takes
START_MIN = .15                                # the bend starts no nearer the base than this share of the blade
WAVE_CM, SP_PER_WAVE, SP, WAVE_TIP = 5., 8, (20, 200), .97
WAVE_SD = {"length": (.25, .1), "amp": (.35, .2)}  # log sd: leaf to leaf, side to side
HS = [0., .1, .2, .3, .4, .5, .6]
WS = [1., 1.25, 1.5, 1.75, 2., 2.5]            # leaf width scale
AS = [1., 2., 3., 4., 6., 8.]
A0 = 2.
# by eye, at generation only (the calibration is kept as fitted): the user (2026-10-22) on the fold-1 GIFs: "you
# overdid the waviness". The edge-roughness target counts photo-mask noise as ruffle, so the fitted a (3-5.5) pleated
# the blades (edges 5-11 cm out of plane every 5 cm); shaded side views next to the photos (CML247, R227 day 31) match
# at a x A_EYE, wavelength x LAM_EYE, each side's amplitude at most WAVE_CAP x its wavelength
A_EYE, LAM_EYE, WAVE_CAP = .35, 1.7, .3
# CML247's hang was floored at h .4 by eye; the user: "cml247 tips drop too much now" (the leaves ran out short and fell
# straight down): no floor, the calibrated h
H_EYE: dict = {}
# 7. dying leaves: the user (2026-10-22): "the leaves at the base just disappear without drooping". The generator's
# lowest 1-3 leaves (17-50 cm) vanish together around day 10-15 at the droop they had (the reconstruction loses them
# once they lie against the pot); on the photos those leaves sag over the pot rim and stay hanging. A leaf whose track
# ends before the plant's last day sags over its last SAG days (hangFrom from where it was down to START_MIN, droop
# x up to 1 + SAG_DROOP, angle + up to SAG_ANGLE) and stays, fully sagged, HOLD more days before it goes.
SAG, HOLD, SAG_DROOP, SAG_ANGLE = 5., 12., 1., 20.
# 8. breaks wait for the leaf: the user (2026-10-22): "the ones at the top drop to fast, mostly on the later days of
# development". G63 starts a break whenever a leaf of 20 cm or more draws under its rank's share, so the leaves G66 draws
# emerging (rolled, upright, before the reconstruction would see them) broke within days: 4 of 16 generated breaks
# (CML247-1, B73-1, all top leaves) started 0-4 days BEFORE the leaf is first seen, then deepened to 70-86 deg in about
# 10 days. Real breaks (G55, reps 1-3) start 9.8 days after the leaf is first seen (median; IQR 3.1-16.9). A break
# starts no earlier than BREAK_AGE (the real lower quartile) after the leaf is first seen (first day it is drawn
# full, not emerging, at g59.MIN_LEN or more); its angle ramps from that start. And the break shares (measured by rank
# from the top SEEN leaf) are looked up by rank among seen leaves: G63 counted the emerging shoots too, so the top
# leaves took the shares of ranks 2-4 (late season: rank 1 15-19%, rank 3 27-33% for B73, CML247).
BREAK_AGE = 3.
# Still, two of the top three leaves broke late on B73-1 seed 0 and CML247-1 seed 0 (7 of 18 top-three leaves over
# 3 seeds x 2 plants): the late top-two share (6.7% measured, x 1.46 scale x genotype factor 1.4 = 13-15%) is within
# reach of G55's 4.7% false-call rate, so mostly false calls, and on the photos the top leaves stay upright to the
# end. A break starts only once the leaf is below the top TOP_FREE seen leaves.
TOP_FREE = 2
# 9. the hang waits too: the top leaves late in the season are long (B73-1 0.6-0.7 m), so they drew hanging tips
# (share x min(1, length / FULL)) that grew in with G68's maturity, which counts from the first day the leaf is drawn,
# emerging included (6 days early): B73-1's top leaf droop 140 -> 234 in a week, folded over while the photo's top
# stays an upright spike (removing their breaks changed 0.1% of the frame's pixels). The tip and h's hang grow with
# k x a factor that is 0 while the leaf is among the top TOP_FREE seen leaves and rises to 1 over FREE_DAYS after.
FREE_DAYS = 4.
# 10. late leaves stop drooping: the leaves first seen at LATE_DAY or later keep about the droop they open with on the
# real plants (all fold-1 training reconstructions, by age 0-3 .. 12-18 days: 104, 111, 113, 119, 133), while the
# generated ones kept climbing (B73-1 to 150 against its real 64-93; CML247-1 to 278 against 137-149): the top leaves
# folded over late in the season. Their droop is capped at the genotype's LATE_Q quantile of its training plants'
# reconstructed droop on leaves first seen at LATE_DAY or later (``latecal``; "late_droop" in the model).
# LATE_DAY was 18; with the whorl in place the top still read as an umbrella: late (days >= 24) by rank from the top,
# real droop 109, 104, 103, 111, 124, 131 (ranks 1-6, fold-1 HP301 B73 R227 CML247 Mo17 reconstructions), generated 47,
# 119, 130, 160, 177, 183; the real leaves first seen from day 12 keep as level a droop as those from day 18 (93-119 by
# age), so the cap starts at day 12.
LATE_DAY, LATE_Q = 12., .75
# 11. the whorl: the user (2026-10-22): "the whorl is not there yet". On the photos the top of the plant is a column of
# 2-4 young leaves standing nearly vertical, folded, the oldest outside (about 15-25 cm above the last open leaf on day
# 26, 30-45 cm on day 36); new leaves peel off it and arch out. The generator drew 1-2 (G66's PRE = 6 days of
# emergence, at most 39 cm, narrower and no more folded than open leaves) and none from day ~28: its leaves come
# from the reconstruction, which cannot see a leaf still in the whorl, so it stops making leaves once no more are
# seen. Each leaf now spends WHORL days in the whorl before it is first drawn full (G66's emergence days restyled,
# earlier ones added), its length growing from WHORL_F0 of its first length, upright (WHORL_ANGLE[0] -> G66's UPRIGHT
# at opening), folded (leafCurl WHORL_CURL), edges smooth; and leaves keep coming to the last day at the plant's
# late interval between leaves (median of its last 4, within PHYLLO), each FUTURE_SHRINK x the one before.
WHORL, WHORL_F0, WHORL_ANGLE, WHORL_CURL, WHORL_DROOP = 9., .15, (88., 78.), .35, 8.
# folded fully (leafCurl 1) the whorl read as one thin spike; and G66 opened a leaf to its own angle and droop in 4
# days, flat at once where the photos' leaves just out of the whorl stay steep: a leaf opens over OPEN_DAYS from the
# whorl's last pose (WHORL_ANGLE[1], WHORL_DROOP) to its own (its angle and droop on day OPEN_DAYS)
OPEN_DAYS = 8.
PHYLLO, FUTURE_SHRINK = (2., 5.), .97
# the user (2026-10-22): "the whorl looks good, make sure it remains even at the end of the growth": with each later
# leaf 0.9 x the one before and whorl leaves starting at 0.15 of their length, the whorl shrank to its end (last day:
# B73-1 21 cm, Mo17-1 23 cm) where the photos' is tallest (30-45 cm): later leaves 0.97 x, whorl leaves from 0.3
# (G66's EMERGE_FRACTION)
WHORL_F0 = .3
# the user (2026-10-22): "the whorl has to be a bit denser and the tip drop has to be more pronounced at the end". On
# the day-36 photos the whorl is a column of 3-4 leaves (B73, R227), each blade showing its width, the outer ones
# leaning out; the generated one was 2 thin folded spikes. Each leaf now spends WHORL (was 9) days in the whorl (more at
# once), less folded (WHORL_CURL, was .35), the outer ones leaning out more (WHORL_ANGLE, was 88 -> 78).
WHORL, WHORL_CURL, WHORL_ANGLE = 13., .15, (86., 60.)
# side views (B73-1, R227-1 day 36) still showed two spikes: the whorl leaves alternate at 180 deg, so from the side they
# lie on each other. Each one is turned WHORL_SPREAD off its azimuth (+, +, -, - by order; the turn fades out over its
# opening) and drawn WHORL_WIDTH wider (the photos' whorl blades show their width)
WHORL_SPREAD, WHORL_WIDTH = 30., 1.2
# and late in the season the photos' lower and middle leaves hang their outer third to half (B73, R227, CML247, HP301
# day 36), the generated ones arched level with only the calibrated h (0-.36): below the top TOP_FREE (top_free) h is
# raised to at least LATE_HANG, growing in linearly from LATE_HANG_DAYS[0] to LATE_HANG_DAYS[1] (days from first scan)
LATE_HANG, LATE_HANG_DAYS = .55, (20., 34.)
# with the bend into the hang over ARC (0.25 m: 40% of a 0.6 m blade) the blade reached vertical only at its very tip;
# the photos' bend is short: the arc shrinks by up to LATE_ARC with the same ramp
LATE_ARC = .5
# the user (2026-10-22, on those GIFs): "the whorl is better but now its too dense on the end, it has like four leaves,
# and the leaves tips drop very suddenly and vertically, they dont drop gradually over time, and they dont look that
# much like the scan genotype".
# - the whorl: the later leaves came every 2 days (PHYLLO's floor; the reconstruction first sees the last leaves in
#   quick succession), so 5-6 stood in the whorl at the end: at most WHORL_MAX at once (the oldest, outermost), and the
#   later leaves at least 3 days apart
# - the drop: the engine turns the blade to hangLimit (90: straight down) over hangBlend; with the arc halved every late
#   tip hooked straight down as soon as it hung. Now the late hang's arc is its share (LATE_ARC no longer used):
#   the blade past hangFrom eases over the whole hanging part and reaches vertical only at the tip once the full share
#   hangs; and each leaf's share grows over HANG_GROW days from when it leaves the top TOP_FREE
# - the genotype: the photos' late outer hang (vert_out, days >= LATE_FROM) is a strong, rep-consistent genotype trait
#   (HP301 .65-.71, R227 .53-.58, B73/CML247 .43-.54, Mo17 .32-.42, T234/VA59 .19-.28); one LATE_HANG for all wiped it.
#   "late_hang" per genotype is fitted on the training plants' photos (scripts/g69_hangcal.py), LATE_HANG the fallback
WHORL_MAX, PHYLLO = 3, (3., 5.)
HANG_GROW, LATE_FROM = 10., 28.
# eased over the full share, HP301's (.85) blades reached vertical only at the very tip (photos: the outer half to two
# thirds hangs): the turn completes at LATE_BLEND of the share
LATE_BLEND = .7
# the user (2026-10-23): "the whorl still has too many leaves at the end". On the last day (B73-1) the top held 3 whorl
# leaves and the 2 later leaves still opening at 66-73 deg; and the later leaves opened to the top leaf's FIRST-day pose
# (droop -5 to -7: straight blades), so they stayed upright spikes. At most 2 in the whorl, and the later leaves open to
# the median pose (angle, droop) the plant's last FUTURE_POSE leaves reach OPEN_DAYS after their first day
WHORL_MAX, FUTURE_POSE = 2, 3
MIN_TIP = .005                                 # m
EXPONENT = (.4, 2.4)                           # a leaf's one droop exponent for life (G66: 1.0-2.4)
FROM_DAY = 18.


def exponents(written: list[Path]) -> dict:
    """track -> its exponents over the sequence (before G66)."""
    out = {}
    for x in written:
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, ET.parse(x).getroot().iter("leaf")):
            out.setdefault(t, []).append(float(l.get("droopExponent")))
    return out


def life(written: list[Path], life_model: dict) -> dict:
    """G66's leaf life, with each leaf's one exponent for life its median kept within EXPONENT (G66: 1.0-2.4)."""
    ex = {t: float(np.clip(np.median(v), *EXPONENT)) for t, v in exponents(written).items()}
    info = g66.apply(written, life_model)
    for x in written:
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            if t in ex:                                    # emerging copies keep the same track
                l.set("droopExponent", f"{ex[t]:.6f}")
        tree.write(x)
    return info


def wave_look(track, seed: int, plant: str) -> dict:
    """Each leaf's own ruffle, per side, for its whole life (seeded by seed, plant, track): phase uniform; wavelength
    WAVE_CM x a leaf factor x a side factor; amplitude x a leaf factor x a side factor (log-normal, mean 1)."""
    rng = np.random.default_rng([6902, seed, zlib.crc32(plant.encode()), zlib.crc32(str(track).encode())])
    lam, amp = rng.normal(0., WAVE_SD["length"][0]), rng.normal(0., WAVE_SD["amp"][0])
    out = {}
    for s in ("L", "R"):
        ls = float(np.clip(np.exp(lam + rng.normal(0., WAVE_SD["length"][1])), .5, 2.))
        sa, sb = WAVE_SD["amp"]
        am = float(np.exp(amp + rng.normal(0., sb) - .5 * (sa ** 2 + sb ** 2)))
        out[s] = {"length": ls, "amp": am, "phase": float(rng.uniform(0., 2. * np.pi))}
    return out


def seen_ranks(written: list[Path]) -> tuple[dict, dict]:
    """The leaves as the reconstruction counts them: track -> the first day it is drawn full (not emerging, G66) at
    g59.MIN_LEN or more; and (day, track) -> its rank from the top among the leaves seen by that day."""
    rows, seen = [], {}
    for x in sorted(written, key=lambda x: float(x.parent.name[4:])):
        day = float(x.parent.name[4:])
        tr = json.loads((x.parent / "tracks.json").read_text())
        rows.append((day, tr))
        for t, l in zip(tr, ET.parse(x).getroot().iter("leaf")):
            if abs(float(l.get("distance")) - g66.EMERGE_DISTANCE) > 1e-9 and float(l.get("leafLength")) >= g59.MIN_LEN:
                seen.setdefault(t, day)
    rank = {}
    for day, tr in rows:
        vis = [t for t in tr if t in seen and seen[t] <= day]
        rank.update({(day, t): len(vis) - j for j, t in enumerate(vis)})
    return seen, rank


def top_left(written: list[Path]) -> dict:
    """track -> the first day the leaf is not among the top TOP_FREE seen leaves."""
    seen, rank = seen_ranks(written)
    left = {}
    for (day, t) in sorted(rank, key=lambda q: q[0]):
        if rank[(day, t)] > TOP_FREE:
            left.setdefault(t, day)
    return left


def top_free(written: list[Path], days: float = FREE_DAYS) -> dict:
    """(day, track) -> 0 while the leaf is among the top TOP_FREE seen leaves (or not yet seen), rising to 1 over
    DAYS from the day it first is not."""
    seen, rank = seen_ranks(written)
    out, left = {}, {}
    for (day, t) in sorted(rank, key=lambda q: q[0]):
        if rank[(day, t)] > TOP_FREE:
            left.setdefault(t, day)
    for x in written:
        day = float(x.parent.name[4:])
        for t in json.loads((x.parent / "tracks.json").read_text()):
            out[(day, t)] = float(np.clip((day - left[t]) / days, 0., 1.)) if t in left and day >= left[t] else 0.
    return out


def apply(written: list[Path], gm: dict, seed: int = 0, plant: str = "") -> None:
    """GM: one genotype's {"share", "tips" (cm), "mean_w", "h", "a"}."""
    free, grown = top_free(written), top_free(written, HANG_GROW)
    share, tips = gm.get("share", 0.), np.asarray(gm.get("tips", []), float)
    mean_w, h, a, ws = gm.get("mean_w", 1.), gm.get("h", 0.), gm.get("a", A0), gm.get("ws", 1.)
    lam, cap = gm.get("lam", 1.), gm.get("wave_cap")
    lmax = {}
    for x in written:
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, ET.parse(x).getroot().iter("leaf")):
            lmax[t] = max(lmax.get(t, 0.), float(l.get("leafLength")))
    late_h, (d0, d1) = gm.get("late_hang", 0.), LATE_HANG_DAYS
    for x, day, tree, rows in g68.maturity(written):
        tr = json.loads((x.parent / "tracks.json").read_text())
        ramp = float(np.clip((day - d0) / (d1 - d0), 0., 1.)) if late_h > 0 else 0.
        for t, (l, k) in zip(tr, rows):
            m = k                                          # G68's maturity
            k *= free.get((day, t), 0.)                    # step 9: no hang among the top TOP_FREE seen leaves
            x_late = late_h * ramp * m * grown.get((day, t), 0.)
            l.set("hangLimit", f"{g68.HANG_LIMIT:g}")
            l.set("breakNoLift", "1")
            if ws != 1.:
                l.set("seenWidth", f"{float(l.get('leafWidth')):.6f}")      # step 12: as reconstructed
                l.set("leafWidth", f"{float(l.get('leafWidth')) * ws:.6f}")
            u, v = g68.draws(t, seed, plant)
            L0 = L1 = float(l.get("leafLength"))
            w = min(1., lmax[t] / g68.FULL)
            if len(tips) and u < min(1., share * w / max(mean_w, 1e-6)):
                extra = min(float(np.quantile(tips, v)), g68.TIP_MAX) / 100. * k
                if extra >= MIN_TIP:
                    L1 = L0 + extra
                    l.set("seenLength", f"{L0:.6f}")                         # step 12: the reconstruction loses the tip
                    ex = float(l.get("droopExponent"))
                    l.set("leafLength", f"{L1:.6f}")
                    l.set("droopiness", f"{float(l.get('droopiness')) / (L0 / L1) ** ex:.6f}")
            if L1 > L0 or max(h * k, x_late) > 0:
                # the bend into the hang starts h x k (or the late share) of the blade before the reconstructed end;
                # the late hang eases over its full share (late_h), so the tip turns down gradually as the share grows
                t0 = L0 / L1
                l.set("hangFrom", f"{max(START_MIN, t0 - max(h * k, x_late)):.6f}")
                arc = min(.6, ARC / L1)
                l.set("hangBlend", f"{max(arc, LATE_BLEND * late_h) if x_late > 0 else arc:.6f}")
            L = float(l.get("leafLength"))
            wl = wave_look(t, seed, plant)
            n_max = 0.
            for s in ("L", "R"):
                n_wave = L * 100. / (WAVE_CM * lam * wl[s]["length"])
                n_max = max(n_max, n_wave)
                amp = float(l.get(f'wave{s}Amp')) * a * wl[s]['amp']
                if cap is not None:
                    amp = min(amp, cap * L / n_wave)
                l.set(f"wave{s}Amp", f"{amp:.6f}")
                l.set(f"wave{s}Freq", f"{4. * n_wave:.6f}")
                l.set(f"wave{s}Phase", f"{wl[s]['phase']:.6f}")
            l.set("waveTipFrom", f"{WAVE_TIP:g}")
            l.set("waveSmooth", "1")
            l.set("splinePoints", str(int(np.clip(round(SP_PER_WAVE * n_max) + 1, *SP))))
        tree.write(x)


def late_droop(plants: list[str]) -> float | None:
    """The LATE_Q quantile of the reconstructed droop of PLANTS' leaves first seen LATE_DAY or more after the first scan."""
    v = []
    for p in plants:
        sc = g23.plant_scans(p)
        t0 = sc[0][0]
        for s in g66.tracks_of(sc).values():
            if s[0][0] - t0 >= LATE_DAY:
                v += [dr for _, _, dr in s]
    return float(np.quantile(v, LATE_Q)) if len(v) >= 10 else None


def cap_late(written: list[Path], cap: float | None) -> int:
    """Step 10: the droop of leaves first seen LATE_DAY or later held at CAP at most."""
    if cap is None:
        return 0
    seen, _ = seen_ranks(written)
    t0 = min(float(x.parent.name[4:]) for x in written)
    n = 0
    for x in written:
        tree = ET.parse(x)
        tr = json.loads((x.parent / "tracks.json").read_text())
        for t, l in zip(tr, tree.getroot().iter("leaf")):
            if t in seen and seen[t] - t0 >= LATE_DAY and -float(l.get("droopiness")) > cap:
                l.set("droopiness", f"{-cap:.6f}")
                n += 1
        tree.write(x)
    return n


def node_heights(tree) -> list[float]:
    """Each leaf's node height on the stem (the engine attaches leaf i to control point min(i + 1, last))."""
    ctrl = tree.getroot().find("Tiller").find("stemCtrl")
    n = int(ctrl.get("count"))
    ys = [float(ctrl.get(f"p{k}y")) for k in range(n)]
    m = len(list(tree.getroot().iter("leaf")))
    return [ys[min(i + 1, n - 1)] for i in range(m)]


def fade(written: list[Path]) -> dict:
    """Step 7: a dying leaf sags over its last SAG days and hangs HOLD more days (copies of its last day, inserted
    first: the lowest leaves) before it goes."""
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    days = np.array([float(x.parent.name[4:]) for x in written])
    trees = [ET.parse(x) for x in written]
    tracks = [json.loads((x.parent / "tracks.json").read_text()) for x in written]
    life: dict = {}
    for k, (t, tr) in enumerate(zip(trees, tracks)):
        for tid, l in zip(tr, t.getroot().iter("leaf")):
            life.setdefault(tid, []).append((k, l))

    def sag(l, s: float) -> None:
        L = float(l.get("leafLength"))
        h0 = float(l.get("hangFrom", 1.))
        l.set("hangLimit", f"{g68.HANG_LIMIT:g}")
        l.set("hangFrom", f"{h0 + (START_MIN - h0) * s:.6f}" if h0 > START_MIN else f"{h0:.6f}")
        l.set("hangBlend", f"{max(float(l.get('hangBlend', 0.)), min(.6, ARC / L)) if s > 0 else float(l.get('hangBlend', 0.)):.6f}")
        l.set("droopiness", f"{float(l.get('droopiness')) * (1. + SAG_DROOP * s):.6f}")
        l.set("leafAngle", f"{float(l.get('leafAngle')) - SAG_ANGLE * s:.6f}")       # elevation: lower

    held = 0
    dying = [(tid, s) for tid, s in life.items() if days[s[-1][0]] < days[-1] - .5]
    extra = defaultdict(list)                               # day index -> [(node height, track, leaf)]
    for tid, s in dying:
        last = days[s[-1][0]]
        for k, l in s:
            if days[k] > last - SAG:
                sag(l, float(np.clip((days[k] - (last - SAG)) / SAG, 0., 1.)))
        k_last, proto = s[-1]
        y = node_heights(trees[k_last])[tracks[k_last].index(tid)]
        for k in np.where((days > last) & (days <= last + HOLD))[0]:
            l = copy.deepcopy(proto)
            l.set("seenHeld", "1")                          # the reconstruction no longer sees it (step 12)
            extra[k].append((y, tid, l))
            held += 1
    # the engine attaches leaf i to the stem's control point i + 1: the held leaves go first, at their own nodes, and
    # the stem is rebuilt (g21.restem) so every other leaf keeps its node
    for k, rows in extra.items():
        tiller = trees[k].getroot().find("Tiller")
        leaves = tiller.find("leaves")
        ys = node_heights(trees[k])
        own = [y for y, l in zip(ys, leaves.iter("leaf")) if abs(float(l.get("distance")) - g66.EMERGE_DISTANCE) > 1e-9]
        rows = sorted(rows, key=lambda q: q[0])
        for j, (_, tid, l) in enumerate(rows):
            leaves.insert(j, l)
            tracks[k].insert(j, tid)
        leaves.set("number", str(len(list(leaves.iter("leaf")))))
        g21.restem(tiller, [y for y, _, _ in rows] + own)
    for x, t, tr in zip(written, trees, tracks):
        t.write(x)
        (x.parent / "tracks.json").write_text(json.dumps(tr))
    return {"dying_leaves": len(dying), "held_leaf_days": held}


def leaf_breaks(written: list[Path], breaks: dict, genotype: str, seed: int, plant: str, top_free: int = TOP_FREE,
                lower: float = 0.) -> dict:
    """Step 8: G63's breaks (same draws, same shares, same ramp) with the leaves counted as the reconstruction counts
    them: a leaf is seen from its first day drawn full (not emerging) at g59.MIN_LEN or more; ranks (from the top)
    count seen leaves only (the real shares were measured that way: the top seen leaf is rank 1, not a shoot still in
    the whorl), and a break starts no earlier than BREAK_AGE after the leaf is first seen, below the top TOP_FREE. Returns track -> (onset, b, k)."""
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    seen, _ = seen_ranks(written)
    rows = [(x, float(x.parent.name[4:]), ET.parse(x), json.loads((x.parent / "tracks.json").read_text())) for x in written]
    rng = np.random.default_rng([seed, g63.STREAM, zlib.crc32(plant.encode())])
    draws, peak, onset = {}, {}, {}
    pairs = breaks["pairs"]
    for x, day, tree, tr in rows:
        leaves = list(tree.getroot().iter("leaf"))
        vis = [i for i, t in enumerate(tr) if t in seen and seen[t] <= day]
        rank = {i: len(vis) - j for j, i in enumerate(vis)}
        for i, l in enumerate(leaves):
            t = tr[i]
            if t not in draws:
                b, k = pairs[int(rng.integers(len(pairs)))] if pairs else (1., 0.)
                draws[t] = (float(rng.random()), b, k)
            u, b, k = draws[t]
            if i in rank:
                peak[t] = max(peak.get(t, 0.), g63.target(breaks, genotype, day, rank[i]))
            if t not in onset and t in seen and day >= seen[t] + BREAK_AGE and rank.get(i, 0) > max(top_free, lower * len(vis)) and u < peak.get(t, 0.):
                onset[t] = (day, b, k)
            if t in onset:
                d0, b0, k0 = onset[t]
                l.set("breakPos", f"{b0:.6f}")
                l.set("breakAngle", f"{g63.angle(breaks, k0, day - d0):.6f}")
        tree.write(x)
    return {str(t): v for t, v in onset.items()}


def whorl(written: list[Path], future_max: int | None = None) -> dict:
    """Step 11 (after apply and fade, before the breaks): each new leaf WHORL days in the whorl, and leaves to the end
    (at most FUTURE_MAX after the last drawn one; None: no limit)."""
    written = sorted(written, key=lambda x: float(x.parent.name[4:]))
    days = np.array([float(x.parent.name[4:]) for x in written])
    trees = [ET.parse(x) for x in written]
    tracks = [json.loads((x.parent / "tracks.json").read_text()) for x in written]
    is_em = lambda l: abs(float(l.get("distance")) - g66.EMERGE_DISTANCE) < 1e-9
    first, proto = {}, {}                                   # track -> first day drawn full, that day's leaf
    for k, (t, tr) in enumerate(zip(trees, tracks)):
        for tid, l in zip(tr, t.getroot().iter("leaf")):
            if not is_em(l) and tid not in first:
                first[tid], proto[tid] = days[k], copy.deepcopy(l)
    new = [t for t, d in first.items() if d > days[0] + .5]
    # leaves after the last one the generator draws: at its late interval, to the last day
    order = sorted(new, key=lambda t: first[t])
    future = []
    if len(order) >= 2:
        gap = float(np.clip(np.median(np.diff([first[t] for t in order[-5:]])), *PHYLLO))
        top = order[-1]
        # their size: the median full size (longest drawn) of the plant's last three leaves, not the top leaf's
        # first-day size (B73-1: 0.35 m against 0.5 m grown, a 26 cm whorl at the end)
        full = {kk: float(np.median([max(float(l.get(kk)) for tr, t in zip(tracks, trees)
                                         for tid, l in zip(tr, t.getroot().iter("leaf")) if tid == u and not is_em(l))
                                     for u in order[-3:]])) for kk in ("leafLength", "leafWidth")}
        d, i = first[top] + gap, 1
        while d - WHORL < days[-1] and (future_max is None or i <= future_max):
            tid = f"w{i}"
            l = copy.deepcopy(proto[top])
            for kk in ("leafLength", "leafWidth"):
                l.set(kk, f"{full[kk] * FUTURE_SHRINK ** i:.6f}")
            l.set("leafAzimuthDeg", f"{(float(proto[top].get('leafAzimuthDeg')) + 180. * i) % 360.:.6f}")   # alternating
            first[tid], proto[tid] = d, l
            future.append(tid)
            d, i = d + gap, i + 1
    # opening: from the whorl's last pose to the leaf's own over OPEN_DAYS
    own = {}
    for tid in new:
        k_own = int(np.searchsorted(days, first[tid] + OPEN_DAYS))
        if k_own < len(days):
            for t2, l2 in zip(tracks[k_own], trees[k_own].getroot().iter("leaf")):
                if t2 == tid and not is_em(l2):
                    own[tid] = (float(l2.get("leafAngle")), float(l2.get("droopiness")))
    for k, (t, tr) in enumerate(zip(trees, tracks)):
        for tid, l in zip(tr, t.getroot().iter("leaf")):
            if tid in own and not is_em(l) and first[tid] <= days[k] < first[tid] + OPEN_DAYS:
                s_ = (days[k] - first[tid]) / OPEN_DAYS
                a, dr = own[tid]
                l.set("leafAngle", f"{WHORL_ANGLE[1] + (a - WHORL_ANGLE[1]) * s_:.6f}")
                l.set("droopiness", f"{-WHORL_DROOP + (dr + WHORL_DROOP) * s_:.6f}")
    turn = {tid: WHORL_SPREAD * (1. if j % 4 < 2 else -1.) for j, tid in enumerate(sorted(new + future, key=lambda u: first[u]))}
    az = lambda l, tid, f: l.set("leafAzimuthDeg", f"{(float(l.get('leafAzimuthDeg')) + turn[tid] * f) % 360.:.6f}")
    for k, (t, tr) in enumerate(zip(trees, tracks)):
        for tid, l in zip(tr, t.getroot().iter("leaf")):
            if tid in turn and not is_em(l) and first[tid] <= days[k] < first[tid] + OPEN_DAYS:
                az(l, tid, 1. - (days[k] - first[tid]) / OPEN_DAYS)
    posed = [own[u] for u in order if u in own][-FUTURE_POSE:]
    pose = tuple(float(np.median([q[j] for q in posed])) for j in range(2)) if posed else None
    n = 0
    for k, (t, tr) in enumerate(zip(trees, tracks)):
        leaves = t.getroot().find("Tiller").find("leaves")
        keep = [(tid, l) for tid, l in zip(tr, list(leaves.iter("leaf"))) if not is_em(l)]
        inner = []
        for tid in new + future:
            if first[tid] - WHORL <= days[k] < first[tid]:
                s_ = (days[k] - (first[tid] - WHORL)) / WHORL          # 0 entering the whorl, 1 opening
                l = copy.deepcopy(proto[tid])
                L1 = float(proto[tid].get("leafLength"))
                l.set("leafLength", f"{L1 * (WHORL_F0 + (1. - WHORL_F0) * s_):.6f}")
                l.set("distance", f"{g66.EMERGE_DISTANCE:.6f}")
                l.set("leafAngle", f"{WHORL_ANGLE[0] + (WHORL_ANGLE[1] - WHORL_ANGLE[0]) * s_:.6f}")
                l.set("droopiness", f"{-WHORL_DROOP * s_:.6f}")
                l.set("leafCurl", f"{WHORL_CURL:.6f}")
                l.set("leafWidth", f"{float(proto[tid].get('leafWidth')) * WHORL_WIDTH:.6f}")
                az(l, tid, 1.)
                l.set("leafTwist", f"{g66.EMERGE_TWIST:.6f}")
                l.set("sideBend", "0")
                for kk in ("breakPos", "breakAngle", "hangFrom", "hangBlend"):
                    l.attrib.pop(kk, None)
                for side in "LR":
                    l.set(f"wave{side}Amp", "0")
                inner.append((first[tid], tid, l))
        # later leaves past their opening day: open leaves on a node each above the top, at their internode (the stem
        # grows with them), opening over OPEN_DAYS from the whorl's last pose to the top leaf's
        opened = []
        for tid in future:
            if days[k] >= first[tid]:
                l = copy.deepcopy(proto[tid])
                s_ = min(1., (days[k] - first[tid]) / OPEN_DAYS)
                az(l, tid, 1. - s_)
                a, dr = pose or (float(proto[tid].get("leafAngle")), float(proto[tid].get("droopiness")))
                l.set("leafAngle", f"{WHORL_ANGLE[1] + (a - WHORL_ANGLE[1]) * s_:.6f}")
                l.set("droopiness", f"{-WHORL_DROOP + (dr + WHORL_DROOP) * s_:.6f}")
                for kk in ("breakPos", "breakAngle", "hangFrom", "hangBlend", "seenLength", "seenHeld"):
                    l.attrib.pop(kk, None)
                opened.append((tid, l))
        ys = node_heights(t)
        own = [y for y, l in zip(ys, leaves.iter("leaf")) if not is_em(l)]
        if opened:
            y = max(own or [0.])
            for _, l in opened:
                y += float(l.get("distance"))
                own.append(y)
            g21.restem(t.getroot().find("Tiller"), own)
        keep += opened
        for l in list(leaves.iter("leaf")):
            leaves.remove(l)
        inner = sorted(inner, key=lambda q: q[0])[:WHORL_MAX]                   # the oldest (outermost) WHORL_MAX
        n += len(inner)
        rows = keep + [(tid, l) for _, tid, l in inner]                          # oldest whorl leaf outside
        for _, l in rows:
            leaves.append(l)
        leaves.set("number", str(len(rows)))
        tracks[k] = [tid for tid, _ in rows]
    for x, t, tr in zip(written, trees, tracks):
        t.write(x)
        (x.parent / "tracks.json").write_text(json.dumps(tr))
    return {"whorl_leaf_days": n, "future_leaves": len(future)}


def seen_view(written: list[Path]) -> None:
    """Step 12: plant_seen.xml next to each day's plant.xml: the plant as the reconstruction would read it, for the
    realism bar (whose yardstick is reconstructions): without the whorl leaves and the held dying leaves, leaves at
    their length without the hanging tip and at their reconstructed width. The meshes and GIFs use plant.xml."""
    for x in written:
        tree = ET.parse(x)
        leaves = tree.getroot().find("Tiller").find("leaves")
        for l in list(leaves.iter("leaf")):
            if abs(float(l.get("distance")) - g66.EMERGE_DISTANCE) < 1e-9 or l.get("seenHeld"):
                leaves.remove(l)
                continue
            if l.get("seenLength"):
                # the tip's droop rescale undone (apply: droop / (L0 / L1) ** exponent; later steps only multiply it)
                t0 = float(l.get("seenLength")) / float(l.get("leafLength"))
                l.set("droopiness", f"{float(l.get('droopiness')) * t0 ** float(l.get('droopExponent')):.6f}")
            for k, kk in (("leafLength", "seenLength"), ("leafWidth", "seenWidth")):
                if l.get(kk):
                    l.set(k, l.get(kk))
        leaves.set("number", str(len(list(leaves.iter("leaf")))))
        tree.write(x.with_name("plant_seen.xml"))


def grow(src: Path, td: str, genotype: str, plant: str, gm: dict, breaks: dict) -> list[Path]:
    """SRC: a training plant after G66's life (``lived``)."""
    dst = Path(td) / src.name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.obj"))
    written = sorted(dst.glob("day_*/plant.xml"), key=lambda x: float(x.parent.name[4:]))
    apply(written, gm, 0, plant)
    g63.apply(written, breaks, genotype, 0, plant)
    return written


def features(written: list[Path], want: list[float], maize) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from g69_photo_shape import mesh
    days = np.array([float(x.parent.name[4:]) for x in written])
    rows = []
    for d in want:
        x = written[int(np.argmin(abs(days - d)))]
        maize.load_xml(str(x)); maize.rebuild(); maize.save_obj(str(x.with_name("plant.obj")))
        r = mesh(x.with_name("plant.obj"))
        if r:
            rows.append(r)
    return {k: float(np.mean([r[k] for r in rows])) for k in ("vert_out", "vert", "rough", "reach", "area", "height")} if rows else {}


def pick(grid: list[float], got: list[float], target: float) -> float:
    g, r = np.asarray(grid), np.asarray(got)
    ok = np.isfinite(r)
    g, r = g[ok], r[ok]
    if len(r) < 2:
        return float(g[0]) if len(g) else 1.
    o = np.argsort(r)
    return float(np.interp(target, r[o], g[o]))           # clipped to the grid's ends by interp


def calibrate(sets: list[tuple[str, list[str], list[Path]]], life_model: dict, tips_model: dict, breaks: dict) -> dict:
    from phenoparse.maize_api import get_maize
    maize = get_maize()(str(DLL))
    photo = json.loads(SHAPE.read_text())
    out, log = {}, {}
    keys = ("vert_out", "vert", "rough", "reach", "area", "height")
    for g, plants, dirs in sets:
        rows = [r for p in plants for r in photo.get(p, []) if r["day"] >= FROM_DAY]
        gm0 = tips_model["genotype"].get(g)
        if len(rows) < 3 or gm0 is None:
            continue
        target = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        with tempfile.TemporaryDirectory() as lived_td:
            # each training plant through G66's life once; mean w over its leaves >= MIN_LEN, days >= FROM_DAY
            lived, wl = [], []
            for p, src in zip(plants, dirs):
                dst = Path(lived_td) / src.name
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.obj"))
                written = sorted(dst.glob("day_*/plant.xml"), key=lambda x: float(x.parent.name[4:]))
                life(written, life_model)
                lived.append(dst)
                lmax, seen = {}, []
                for x in written:
                    day = float(x.parent.name[4:])
                    tr = json.loads((x.parent / "tracks.json").read_text())
                    for t, l in zip(tr, ET.parse(x).getroot().iter("leaf")):
                        lmax[t] = max(lmax.get(t, 0.), float(l.get("leafLength")))
                        if day >= FROM_DAY and float(l.get("leafLength")) >= g68.MIN_LEN:
                            seen.append(t)
                wl += [min(1., lmax[t] / g68.FULL) for t in seen]
            gm = {"share": gm0["share"], "tips": gm0["tips"], "mean_w": float(np.mean(wl)) if wl else 1.}

            def run(h: float, a: float, ws: float) -> dict:
                got = []
                with tempfile.TemporaryDirectory() as td:
                    for p, src in zip(plants, lived):
                        want = sorted({r["day"] for r in photo.get(p, []) if r["day"] >= FROM_DAY})
                        f = features(grow(src, td, g, p, {**gm, "h": h, "a": a, "ws": ws}, breaks), want, maize)
                        if f:
                            got.append(f)
                return {k: float(np.mean([f[k] for f in got])) for k in got[0]} if got else {}

            # h on the outer vertical outline (at ws 1), ws on the area, h again at that ws; then a on the edge roughness
            by_h0 = [run(h, A0, 1.) for h in HS]
            h0 = pick(HS, [r.get("vert_out", np.nan) for r in by_h0], target["vert_out"])
            by_w = [run(h0, A0, w) for w in WS]
            ws = pick(WS, [r.get("area", np.nan) for r in by_w], target["area"])
            by_h = [run(h, A0, ws) for h in HS]
            h = pick(HS, [r.get("vert_out", np.nan) for r in by_h], target["vert_out"])
            by_a = [run(h, a, ws) for a in AS]
            a = pick(AS, [r.get("rough", np.nan) for r in by_a], target["rough"])
            fit = run(h, a, ws)
        out[g] = {**gm, "h": h, "ws": ws, "a": a}
        log[g] = {"photo": target, "by_h_ws1": dict(zip(map(str, HS), by_h0)), "by_w": dict(zip(map(str, WS), by_w)),
                  "by_h": dict(zip(map(str, HS), by_h)), "by_a": dict(zip(map(str, AS), by_a)), "h": h, "ws": ws, "a": a,
                  "fit": fit, "unhung": by_h0[0]}
        b = by_h0[0]
        print(f"{g:7s} " + " | ".join(f"{k} photo {target[k]:.3g} h0 {b.get(k, 0):.3g} G69 {fit.get(k, 0):.3g}" for k in keys)
              + f" | h {h:.2f} ws {ws:.2f} a {a:.2f}", flush=True)
    return {"genotype": out, "log": log, "arc": ARC, "start_min": START_MIN, "exponent": EXPONENT, "wave_cm": WAVE_CM,
            "wave_tip": WAVE_TIP, "from_day": FROM_DAY}


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model: dict, breaks: dict, spread: dict, shape: dict, life_model: dict, hang: dict,
             dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    """SHAPE (G64's model) is accepted for the fold script's common arguments and not used (G65 is left out)."""
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    info_life = life(sorted(written, key=lambda x: float(x.parent.name[4:])), life_model)
    gm = hang["genotype"].get(genotype, {})
    gm = {**gm, "a": gm.get("a", A0) * A_EYE, "lam": LAM_EYE, "wave_cap": WAVE_CAP,
          "h": max(gm.get("h", 0.), H_EYE.get(genotype, 0.)), "late_hang": gm.get("late_hang", LATE_HANG)}
    n_capped = cap_late(list(written), gm.get("late_droop"))
    apply(list(written), gm, seed, plant)
    info_fade = {**fade(list(written)), "late_capped_leaf_days": n_capped, **whorl(list(written))}
    info = leaf_breaks(list(written), breaks, genotype, seed, plant)
    seen_view(list(written))
    g21.mesh_all(list(written), get_maize()(str(DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": info, "n_broken": len(info)}, indent=1))
    (out / "g69.json").write_text(json.dumps({"genotype": genotype, "h": gm.get("h", 0.), "ws": gm.get("ws", 1.), "a": gm.get("a", A0), "late_hang": gm["late_hang"], **info_life, **info_fade}, indent=1))
    return written


def train(plant: str, genotype: str, params: dict, seed: int, out: Path, variation: dict, model: dict, spread: dict,
          dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    days = [d for d, _ in g23.plant_scans(plant)]
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    for x in written:
        for f in x.parent.glob("*.obj"):
            f.unlink()
    (out / "g69_train.json").write_text(json.dumps({"plant": plant, "genotype": genotype, "seed": seed}))
    return written


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        ap = argparse.ArgumentParser(description="G69 training plant (G60 + G62)")
        ap.add_argument("train")
        ap.add_argument("plant")
        ap.add_argument("--genotype", required=True)
        for k in ("--params", "--spread", "--model", "--out"):
            ap.add_argument(k, type=Path, required=True)
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--variation", type=Path, default=g31.VARIATION)
        ap.add_argument("--posture", type=Path, default=g24.POSTURE)
        ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
        a = ap.parse_args()
        load = lambda p: json.loads(p.read_text())
        train(a.plant, a.genotype, load(a.params)["parameters"], a.seed, a.out, load(a.variation), load(a.model), load(a.spread),
              dev=load(a.development), posture=a.posture)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        ap = argparse.ArgumentParser(description="G69 hang arc")
        ap.add_argument("calibrate")
        ap.add_argument("--set", nargs="+", required=True, help="G:P1+P2:DIR1+DIR2")
        for k in ("--life", "--tips", "--breaks", "--out"):
            ap.add_argument(k, type=Path, required=True)
        a = ap.parse_args()
        sets = [(s.split(":")[0], s.split(":")[1].split("+"), [Path(x) for x in s.split(":", 2)[2].split("+")]) for s in a.set]
        load = lambda p: json.loads(p.read_text())
        m = calibrate(sets, load(a.life), load(a.tips), load(a.breaks))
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
