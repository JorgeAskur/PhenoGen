"""G17: follow each leaf of a plant through its sequence of reconstructed scans.

Each scan is fitted on its own and lists its leaves by height, so leaf 3 on one
day need not be leaf 3 the next: lower leaves senesce, new ones appear at the
top, and the detector can miss or add one. This links them.

Version 1 (``track_plant``) aligns each scan to the tracks' last sightings with an
order-preserving alignment on each side of the stem, searching a yaw offset per
scan. It suits the synthetic turntable sequences with a random yaw each day.

Version 2 (``track_plant2``, used for the greenhouse scans) keeps a filtered state
per track (attachment height and its rate of rise, azimuth in the plant's frame,
log length), follows the plant's slow turn between scans (B104-1: about 7 degrees
a day), matches by assignment with a gap cost, and chains tracks that a gap
split. ``track_with_noise_estimate`` sets the matching noise from the data.

Tracks are numbered by height at first appearance, so a track's number is its
leaf number from the base among the leaves ever seen.

usage:
    python -m phenoparse.g17_leaf_tracker synthetic        # version 1 on turntable sequences (random yaw)
    python -m phenoparse.g17_leaf_tracker greenhouse       # version 2 on greenhouse-matched sequences
    python -m phenoparse.g17_leaf_tracker plant PLANT_ID   # track one plant's reconstructions (version 2)
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RECON = Path("data/g4d_reconstructions")
TRAITS = ("leafLength", "leafWidth", "leafAngle", "droopiness", "droopExponent", "sideBend")


@dataclass
class Scan:
    name: str
    day: float                    # days since the plant's first scan
    height: np.ndarray            # attachment height of each leaf (m)
    azimuth: np.ndarray           # degrees, in the scan's own frame
    traits: dict[str, np.ndarray] = field(default_factory=dict)


def read_scan(xml: Path, day: float) -> Scan:
    leaves = list(ET.parse(xml).getroot().iter("leaf"))
    get = lambda a: np.array([float(l.attrib.get(a, "nan")) for l in leaves])
    height = np.cumsum(get("distance"))
    traits = {t: get(t) for t in TRAITS}
    mesh = xml.parent / "plant.obj"
    if mesh.exists():
        tips = leaf_tips(mesh, height)
        if len(tips) == len(leaves):
            traits.update(tipX=tips[:, 0], tipY=tips[:, 1], tipZ=tips[:, 2])
    return Scan(xml.parent.name, day, height, get("leafAzimuthDeg"), traits)


def leaf_tips(obj: Path, height) -> np.ndarray:
    """Each leaf's tip relative to its attachment on the stem axis (y up, scan frame): the
    leaf mesh's vertex farthest from the attachment. It sums the leaf's length, angle,
    droop and bend into one vector that tells neighbouring leaves apart."""
    groups, cur, verts = {}, None, []
    for line in open(obj):
        if line.startswith("o "):
            cur = line.split()[1]
            groups[cur] = []
        elif line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
            groups[cur].append(len(verts) - 1)
    verts = np.array(verts)
    out = []
    for i, h in enumerate(height):
        pts = verts[groups.get(f"leaf_{i}", [])]
        if not len(pts):
            out.append([np.nan] * 3)
            continue
        base = np.array([0., h, 0.])
        out.append(pts[np.argmax(np.linalg.norm(pts - base, axis=1))] - base)
    return np.array(out)


def turn(v, deg):
    """Rotate vectors (y up) about the vertical by ``deg``: azimuth atan2(z, x) grows by deg."""
    v = np.asarray(v, float)
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.stack([c * v[..., 0] - s_ * v[..., 2], v[..., 1], s_ * v[..., 0] + c * v[..., 2]], -1)


def scan_tips(scan: Scan):
    if "tipX" not in scan.traits:
        return None
    return np.column_stack([scan.traits["tipX"], scan.traits["tipY"], scan.traits["tipZ"]])


def angdiff(a, b):
    return (np.asarray(a) - np.asarray(b) + 180) % 360 - 180


@dataclass
class Track:
    id: int
    height: float
    azimuth: float                # in the plant's reference frame
    last: int                     # index of the last scan that saw it
    length: float = float("nan")  # leaf length at the last sighting
    misses: int = 0


def length_cost(tl, sl):
    """Leaves only grow: shrinking costs a lot, growth up to ~35% between scans is free."""
    d = np.log(np.asarray(sl)[None] / np.asarray(tl)[:, None])
    c = (np.minimum(d, 0) / .12) ** 2 + (np.maximum(d - .35, 0) / .15) ** 2
    return np.nan_to_num(c, nan=0.)


def align(th, ta, sh, sa, offset, scale, sigma_h, sigma_az, gap, tl=None, sl=None):
    """Order-preserving alignment of tracks (sorted by height) to a scan's leaves (sorted
    by height): leaves never change order along the stem. Gaps are new, lost or missed
    leaves. Returns the matched (track, leaf) index pairs and the total cost."""
    n, m = len(th), len(sh)
    cost = ((sh[None] - scale * th[:, None]) / sigma_h) ** 2 +            (angdiff(sa[None] - offset, ta[:, None]) / sigma_az) ** 2
    if tl is not None and sl is not None:
        cost = cost + length_cost(tl, sl)
    return align_cost(cost, gap)


def align_cost(cost, gap):
    """Order-preserving alignment on a precomputed (tracks x leaves) cost matrix, both
    sorted by height. Returns the matched index pairs and the total cost."""
    n, m = cost.shape
    cost = np.where(cost < 2 * gap, cost, np.inf)
    d = np.zeros((n + 1, m + 1))
    d[:, 0] = np.arange(n + 1) * gap
    d[0, :] = np.arange(m + 1) * gap
    step = np.zeros((n + 1, m + 1), int)          # 0 match, 1 skip track, 2 skip leaf
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (d[i - 1, j - 1] + cost[i - 1, j - 1], d[i - 1, j] + gap, d[i, j - 1] + gap)
            k = int(np.argmin(options))
            d[i, j], step[i, j] = options[k], k
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        k = step[i, j]
        if k == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1], float(d[n, m])


def align_sides(th, ta, sh, sa, offset, scale, sigma_h, sigma_az, gap, ref, tl=None, sl=None):
    """Align each side of the stem on its own: leaves alternate sides, so neighbours that
    noise reorders in height are on opposite sides, while on one side consecutive leaves
    are two nodes apart. ``ref`` is the plane direction in the plant's frame."""
    t_side = np.cos(np.radians(ta - ref)) >= 0
    s_side = np.cos(np.radians(sa - offset - ref)) >= 0
    pairs, total = [], 0.
    for side in (True, False):
        ti, si = np.where(t_side == side)[0], np.where(s_side == side)[0]
        pr, c = align(th[ti], ta[ti], sh[si], sa[si], offset, scale, sigma_h, sigma_az, gap,
                      None if tl is None else tl[ti], None if sl is None else sl[si])
        pairs += [(int(ti[r]), int(si[c_])) for r, c_ in pr]
        total += c
    return pairs, total


def plane(azimuth) -> float:
    """Orientation (mod 180) of the plane the leaves alternate in: doubled-angle mean."""
    return float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(azimuth))))) / 2) % 180


def track_plant(scans: list[Scan], sigma_h_frac=.05, sigma_h_min=.02, sigma_az=25., gap=4.5,
                patience=3, scales=np.arange(.85, 1.36, .05), search_yaw=True):
    """Returns per-scan yaw offsets and, for every scan, the track id of each leaf.

    ``search_yaw=False`` keeps every scan at offset 0. That is right for the greenhouse
    scans: the reconstruction's frame only corrects tilt, and the pot keeps its
    orientation from day to day (B104-1's raw leaf azimuths agree within a few degrees),
    so a free search only adds drift."""
    tracks: list[Track] = []
    offsets, labels = [], []
    next_id = 0
    for s, scan in enumerate(scans):
        plant_h = float(scan.height.max()) if len(scan.height) else .1
        sigma_h = max(sigma_h_min, sigma_h_frac * plant_h)
        live = sorted((t for t in tracks if t.misses < patience), key=lambda t: t.height)
        order = np.argsort(scan.height)
        sh, sa = scan.height[order], scan.azimuth[order]
        sl = scan.traits["leafLength"][order] if "leafLength" in scan.traits else None
        offset, pairs, best_scale = 0., [], 1.
        if s and live and len(sh):
            th = np.array([t.height for t in live])
            ta = np.array([t.azimuth for t in live])
            tl = np.array([t.length for t in live]) if sl is not None else None
            base = plane(sa) - plane(ta) if search_yaw else 0.
            best = None
            for flip in ((0., 180.) if search_yaw else (0.,)):
                for delta in (np.arange(-20, 21, 4.) if search_yaw else (0.,)):
                    o = (base + flip + delta) % 360
                    for scale in scales:
                        pr, c = align_sides(th, ta, sh, sa, o, scale, sigma_h, sigma_az, gap, plane(ta), tl, sl)
                        if best is None or c < best[0]:
                            best = (c, o, scale, pr)
            _, offset, best_scale, pairs = best
        label = np.full(len(sh), -1)
        for r, c in pairs:
            t = live[r]
            t.height, t.azimuth, t.last, t.misses = float(sh[c]), float((sa[c] - offset) % 360), s, 0
            if sl is not None:
                t.length = float(sl[c])
            label[c] = t.id
        matched = {live[r].id for r, _ in pairs}
        for t in live:
            if t.id not in matched:
                t.misses += 1
                t.height *= best_scale        # an unseen leaf's node keeps rising with the plant
        for c in np.where(label < 0)[0]:
            tracks.append(Track(next_id, float(sh[c]), float((sa[c] - offset) % 360), s,
                                float(sl[c]) if sl is not None else float("nan")))
            label[c] = next_id
            next_id += 1
        out = np.empty(len(sh), int)
        out[order] = label
        offsets.append(float(offset))
        labels.append(out)
    # renumber tracks by height at first appearance
    first = {}
    for s, label in enumerate(labels):
        for c, t in enumerate(label):
            first.setdefault(int(t), (s, float(scans[s].height[c])))
    rank = sorted(first, key=lambda t: (first[t][1], first[t][0]))
    rename = {t: k for k, t in enumerate(rank)}
    return offsets, [np.array([rename[int(t)] for t in label]) for label in labels]


# ---------------------------------------------------------------------------------------
# Version 2: smoothed track states, a drifting plant yaw, noise estimated from the data.
#
# The greenhouse plant turns slowly between scans (B104-1: about 4 degrees a day, the same
# for every leaf), and the reconstruction's attachment heights and lengths are noisy, so
# matching to a leaf's last sighting breaks tracks. Each track now keeps a filtered state
# (attachment height and its rate of rise, azimuth in the plant's frame, log length), the
# plant's yaw is followed with its own rate, and tracks that a gap still splits are
# chained afterwards. The noise levels come from the data: track, measure the scatter of
# each track about its neighbours' median, and track again.


@dataclass
class Noise:
    height: float = .03           # m: attachment-height scatter near the base ...
    height_frac: float = .03      # ... plus this fraction of the height
    azimuth: float = 15.          # degrees
    length: float = .2            # log units
    growth: float = .12           # free log-length growth per day (young leaves grow fast)
    tip: float = .1               # m per axis: the leaf tip's scatter (used when scans carry tips)

    def sigma_h(self, h):
        return np.hypot(self.height, self.height_frac * np.asarray(h))


@dataclass
class State:
    id: int
    h: float                      # filtered attachment height (m)
    a: float                      # filtered azimuth in the plant's frame (deg)
    L: float                      # filtered log leaf length
    day: float                    # day of the last sighting
    v: float = 0.                 # rate of rise (m/day)
    misses: int = 0
    tip: np.ndarray | None = None # filtered tip vector in the plant's frame


def robust(z2, nu):
    """Student-t penalty on a squared z-score: quadratic near zero, logarithmic in the tail,
    so one wild reading (a 30-degree azimuth jump, a truncated leaf) does not end a track."""
    return z2 if nu is None else nu * np.log1p(z2 / nu)


def pair_cost(tracks: list[State], sh, sa, sL, yaw, day, noise: Noise, nu=None, st=None):
    """Noise-scaled distance between each track's prediction and each leaf. ``st`` are the
    scan's leaf tips (scan frame); with them, the tip's distance is part of the cost."""
    th = np.array([t.h + t.v * (day - t.day) for t in tracks])
    ta = np.array([t.a for t in tracks])
    tL = np.array([t.L for t in tracks])
    dt = np.array([day - t.day for t in tracks])
    c = robust(((sh[None] - th[:, None]) / noise.sigma_h(th)[:, None]) ** 2, nu)
    c += robust((angdiff(sa[None] - yaw, ta[:, None]) / noise.azimuth) ** 2, nu)
    d = sL[None] - tL[:, None]
    free = np.minimum(noise.growth * dt, .8)[:, None]
    c += np.nan_to_num(robust((np.minimum(d, 0) / noise.length) ** 2 +
                              (np.maximum(d - free, 0) / noise.length) ** 2, nu), nan=0.)
    if st is not None and noise.tip > 0:
        tt = np.array([t.tip if t.tip is not None else np.full(3, np.nan) for t in tracks])
        d2 = (((turn(st, -yaw)[None] - tt[:, None]) / noise.tip) ** 2).sum(-1) / 3   # per axis, mean
        c += np.nan_to_num(robust(d2, nu), nan=0.)
    return c


def hungarian(cost, gap):
    """Assignment with a gap cost for every unmatched track or leaf."""
    from scipy.optimize import linear_sum_assignment
    n, m = cost.shape
    big = np.full((n + m, n + m), 1e9)
    big[:n, :m] = np.where(cost < 2 * gap, cost, 1e9)
    big[:n, m:][np.eye(n, dtype=bool)] = gap
    big[n:, :m][np.eye(m, dtype=bool)] = gap
    big[n:, m:] = 0.
    r, c = linear_sum_assignment(big)
    return [(int(i), int(j)) for i, j in zip(r, c) if i < n and j < m and big[i, j] < 1e9]


def ordered(cost, tracks, sh, sa, yaw, gap):
    """Order-preserving alignment on each side of the stem (as version 1), on ``cost``."""
    ta = np.array([t.a for t in tracks])
    ref = plane(ta)
    t_side = np.cos(np.radians(ta - ref)) >= 0
    s_side = np.cos(np.radians(sa - yaw - ref)) >= 0
    th = np.array([t.h for t in tracks])
    pairs = []
    for side in (True, False):
        ti = np.where(t_side == side)[0]
        si = np.where(s_side == side)[0]
        ti, si = ti[np.argsort(th[ti])], si[np.argsort(sh[si])]
        pr, _ = align_cost(cost[np.ix_(ti, si)], gap)
        pairs += [(int(ti[r]), int(si[c])) for r, c in pr]
    return pairs


def track_plant2(scans: list[Scan], noise: Noise | None = None, gap=9., patience=6,
                 matcher="hungarian", gain=.5, yaw_gain=.5, chain_gap=10, nu=None, rise_gain=.0,
                 use_tips=True):
    """Returns per-scan plant yaws and, for every scan, the track id of each leaf."""
    noise = noise or Noise()
    tracks: list[State] = []
    yaws, labels = [], []
    yaw, rate, prev_day, next_id = 0., 0., None, 0
    rise = 0.                      # plant-level relative rise of attachment heights per day
    for scan in scans:
        sh, sa = scan.height, scan.azimuth
        sl = scan.traits.get("leafLength", np.full(len(sh), np.nan))
        sL = np.log(np.maximum(sl, 1e-3))
        st = scan_tips(scan) if use_tips else None
        if prev_day is not None:
            yaw += rate * (scan.day - prev_day)
        live = [t for t in tracks if t.misses < patience]
        pairs = []
        if live and len(sh):
            for _ in range(2):                 # match, re-estimate the yaw, match again
                cost = pair_cost(live, sh, sa, sL, yaw, scan.day, noise, nu, st)
                pairs = hungarian(cost, gap) if matcher == "hungarian" else \
                    ordered(cost, live, sh, sa, yaw, gap)
                if len(pairs) < 2:
                    break
                r = angdiff(np.array([sa[j] for _, j in pairs]) - yaw, np.array([live[i].a for i, _ in pairs]))
                shift = float(np.median(r))
                yaw += shift
                if prev_day is not None and scan.day > prev_day:
                    rate += yaw_gain * float(np.clip(shift / (scan.day - prev_day), -10, 10))
            if rise_gain and len(pairs) >= 3:
                dts = np.array([scan.day - live[i].day for i, _ in pairs])
                pred = np.array([live[i].h + live[i].v * (scan.day - live[i].day) for i, _ in pairs])
                q = (np.array([sh[j] for _, j in pairs]) - pred) / (np.maximum(pred, .05) * np.maximum(dts, .25))
                rise = float(np.clip(rise + rise_gain * np.median(q), 0, .05))
        label = np.full(len(sh), -1)
        for i, j in pairs:
            t = live[i]
            dt = scan.day - t.day
            pred = t.h + t.v * dt
            innov = sh[j] - pred
            t.h = pred + gain * innov
            if dt > 0:
                t.v = float(np.clip(t.v + .3 * gain * innov / dt, 0, .05))   # nodes rise, never sink
            t.a = float((t.a + gain * angdiff(sa[j] - yaw, t.a)) % 360)
            if np.isfinite(sL[j]):
                t.L = sL[j] if not np.isfinite(t.L) else t.L + gain * (sL[j] - t.L)
            if st is not None and np.isfinite(st[j]).all():
                obs = turn(st[j], -yaw)
                t.tip = obs if t.tip is None else t.tip + gain * (obs - t.tip)
            t.day, t.misses = scan.day, 0
            label[j] = t.id
        matched = {live[i].id for i, _ in pairs}
        for t in live:
            if t.id not in matched:
                t.misses += 1
        for j in np.where(label < 0)[0]:
            tracks.append(State(next_id, float(sh[j]), float((sa[j] - yaw) % 360), float(sL[j]), scan.day,
                                v=rise * float(sh[j]),
                                tip=turn(st[j], -yaw) if st is not None and np.isfinite(st[j]).all() else None))
            label[j] = next_id
            next_id += 1
        yaws.append(float(yaw))
        labels.append(label)
        prev_day = scan.day
    labels = chain(scans, labels, yaws, noise, gap, chain_gap)
    return yaws, renumber(scans, labels)


def chain(scans, labels, yaws, noise: Noise, gap, max_gap):
    """Link a track that ends to one that starts within ``max_gap`` scans, when the second
    continues the first (height, azimuth, length): greedy by cost, one link each way."""
    obs: dict[int, list] = {}
    for s, (scan, lab) in enumerate(zip(scans, labels)):
        L = scan.traits.get("leafLength", np.full(len(lab), np.nan))
        for j, t in enumerate(lab):
            obs.setdefault(int(t), []).append((s, scan.day, scan.height[j],
                                               (scan.azimuth[j] - yaws[s]) % 360, np.log(max(L[j], 1e-3))))
    cmean = lambda deg: np.degrees(np.angle(np.mean(np.exp(1j * np.radians(deg)))))
    cand = []
    for a, a_obs in obs.items():
        for b, b_obs in obs.items():
            if a == b or not 0 < b_obs[0][0] - a_obs[-1][0] <= max_gap:
                continue
            h_a = np.median([o[2] for o in a_obs[-3:]])
            h_b = np.median([o[2] for o in b_obs[:3]])
            az_a, az_b = cmean([o[3] for o in a_obs[-3:]]), cmean([o[3] for o in b_obs[:3]])
            L_a = np.median([o[4] for o in a_obs[-3:]])
            L_b = np.median([o[4] for o in b_obs[:3]])
            dt = b_obs[0][1] - a_obs[-1][1]
            c = ((h_b - h_a) / noise.sigma_h(h_a)) ** 2 / (1 + .1 * dt) + \
                (angdiff(az_b, az_a) / noise.azimuth) ** 2 + (min(L_b - L_a, 0) / noise.length) ** 2
            if c < gap:
                cand.append((c, a, b))
    nxt, prv = {}, {}
    for c, a, b in sorted(cand):
        if a not in nxt and b not in prv:
            nxt[a], prv[b] = b, a
    root = {}
    for t in obs:
        r = t
        while r in prv:
            r = prv[r]
        root[t] = r
    return [np.array([root[int(t)] for t in lab]) for lab in labels]


def renumber(scans, labels):
    """Number tracks by height at first appearance (a track's leaf number from the base)."""
    first = {}
    for s, label in enumerate(labels):
        for c, t in enumerate(label):
            first.setdefault(int(t), (s, float(scans[s].height[c])))
    rank = sorted(first, key=lambda t: (first[t][1], first[t][0]))
    rename = {t: k for k, t in enumerate(rank)}
    return [np.array([rename[int(t)] for t in label]) for label in labels]


def estimate_noise(scans, labels, yaws, min_obs=8, base: Noise | None = None) -> tuple[Noise, dict]:
    """Scatter of each observation about the median of its track's two neighbours on each
    side (tracks seen at least ``min_obs`` times). It includes a little real change between
    scans, so it slightly overstates the measurement noise.

    The scatter is heavy-tailed (on B104-1 about 9% of readings lie beyond three robust
    SDs), so the noise used for matching is the 90th percentile of the absolute residual
    divided by 1.645 (the SD of a normal with the same 90th percentile), not the robust
    core SD: matching with the core SD breaks a track at every wild reading. Both are
    reported."""
    base = base or Noise()
    obs: dict[int, list] = {}
    for s, (scan, lab) in enumerate(zip(scans, labels)):
        L = scan.traits.get("leafLength", np.full(len(lab), np.nan))
        for j, t in enumerate(lab):
            obs.setdefault(int(t), []).append((scan.height[j], (scan.azimuth[j] - yaws[s]) % 360,
                                               np.log(max(L[j], 1e-3))))
    rh, hh, ra, rl, rt = [], [], [], [], []
    tip_obs: dict[int, list] = {}
    for s, (scan, lab) in enumerate(zip(scans, labels)):
        st = scan_tips(scan)
        if st is not None:
            for j, t in enumerate(lab):
                tip_obs.setdefault(int(t), []).append(turn(st[j], -yaws[s]))
    for o in tip_obs.values():
        if len(o) >= min_obs:
            o = np.array(o)
            for k in range(2, len(o) - 2):
                rt.append(o[k] - np.median(np.r_[o[k - 2:k], o[k + 1:k + 3]], 0))
    for o in obs.values():
        if len(o) < min_obs:
            continue
        o = np.array(o)
        for k in range(2, len(o) - 2):
            nb = np.r_[o[k - 2:k], o[k + 1:k + 3]]
            rh.append(o[k, 0] - np.median(nb[:, 0]))
            hh.append(o[k, 0])
            ra.append(angdiff(o[k, 1], np.degrees(np.angle(np.mean(np.exp(1j * np.radians(nb[:, 1])))))))
            rl.append(o[k, 2] - np.median(nb[:, 2]))
    if len(rh) < 20:
        return base, {"residuals": len(rh)}
    mad = lambda x: 1.4826 * float(np.median(np.abs(np.asarray(x) - np.median(x))))
    p90 = lambda x: float(np.quantile(np.abs(np.asarray(x)), .9)) / 1.645
    rh, hh = np.array(rh), np.array(hh)
    # sigma_h(h)^2 = a^2 + (b h)^2, fitted to the robust variance in height bins
    edges = np.quantile(hh, np.linspace(0, 1, 6))
    mids, var = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (hh >= lo) & (hh <= hi)
        if sel.sum() >= 5:
            mids.append(np.median(hh[sel]))
            var.append(p90(rh[sel]) ** 2)
    A = np.column_stack([np.ones(len(mids)), np.square(mids)])
    coef = np.maximum(np.linalg.lstsq(A, np.array(var), rcond=None)[0], [1e-4, 0])
    noise = Noise(height=float(np.sqrt(coef[0])), height_frac=float(np.sqrt(coef[1])),
                  azimuth=max(p90(ra), 3.), length=max(p90(rl), .03), growth=base.growth,
                  tip=max(p90(np.ravel(rt)), .01) if len(rt) >= 20 else base.tip)
    report = {"residuals": len(rh), "height_m": noise.height, "height_frac": noise.height_frac,
              "azimuth_deg": noise.azimuth, "log_length": noise.length, "tip_m": noise.tip,
              "core_sd": {"height_m": mad(rh), "azimuth_deg": mad(ra), "log_length": mad(rl),
                          "tip_m_per_axis": mad(np.ravel(rt)) if len(rt) else None},
              "beyond_3_core_sd": {"height": float(np.mean(np.abs(rh) > 3 * mad(rh))),
                                   "azimuth": float(np.mean(np.abs(ra) > 3 * mad(ra))),
                                   "log_length": float(np.mean(np.abs(rl) > 3 * mad(rl)))},
              "height_sd_by_band": {f"{m:.2f}": float(np.sqrt(v)) for m, v in zip(mids, var)}}
    return noise, report


def track_with_noise_estimate(scans, rounds=2, scale=1.5, floor: Noise | None = None, gap=12., tip_scale=2., **kw):
    """Track, estimate the noise from the tracks, and track again with the matching noise
    set to ``scale`` times the estimate (``rounds`` times). On the greenhouse-matched
    synthetic sequences, matching at the estimate itself fragments tracks and 1.5 times
    it is best (``reports/g16_g17_chains.md``). ``floor`` keeps an estimate from collapsing
    on a short or very clean sequence. Returns the yaws, labels, the matching noise, and
    each round's estimate report (its ``core_sd`` is the repeatability)."""
    noise, reports = Noise(), []
    floor = floor or Noise(height=.01, height_frac=.01, azimuth=5., length=.05, tip=.01)
    for _ in range(rounds):
        yaws, labels = track_plant2(scans, noise, gap=gap, **kw)
        est, rep = estimate_noise(scans, labels, yaws, base=noise)
        reports.append(rep)
        noise = Noise(height=scale * max(est.height, floor.height),
                      height_frac=scale * max(est.height_frac, floor.height_frac),
                      azimuth=scale * max(est.azimuth, floor.azimuth),
                      length=scale * max(est.length, floor.length), growth=noise.growth,
                      tip=tip_scale * scale * max(est.tip, floor.tip))
    yaws, labels = track_plant2(scans, noise, gap=gap, **kw)
    return yaws, labels, noise, reports


def consistency(scans: list[Scan], labels) -> dict:
    """Label-free checks: height order kept within each scan, track lifetimes, azimuth spread."""
    inversions = pairs = 0
    for label, scan in zip(labels, scans):
        order = label[np.argsort(scan.height)]
        pairs += len(order) * (len(order) - 1) // 2
        inversions += sum(int(a > b) for i, a in enumerate(order) for b in order[i + 1:])
    life = {}
    for label in labels:
        for t in label:
            life[int(t)] = life.get(int(t), 0) + 1
    lifetimes = np.array(list(life.values()))
    return {"tracks": len(life), "height_order_inversions": inversions / max(pairs, 1),
            "median_track_scans": float(np.median(lifetimes)),
            "single_scan_tracks": float(np.mean(lifetimes == 1))}


def synthetic_sequence(rng, scans=50, leaves=16, miss=.08, spurious=.04, noise_h=.015, noise_az=8.):
    """A plant growing leaves at the top and losing them at the base, at a random daily yaw."""
    emerge = np.sort(rng.uniform(-10, 38, leaves))
    internode = rng.uniform(.04, .14, leaves)
    final_len = rng.uniform(.3, .9, leaves)
    az = (180 * np.arange(leaves) + rng.normal(0, 12, leaves)) % 360
    out, truth = [], []
    for s in range(scans):
        age = s - emerge
        visible = (age > 0) & (age < 40 + 3 * np.arange(leaves)) & (rng.uniform(size=leaves) > miss)
        # node heights: cumulative internodes, each elongating after its leaf appears (order kept)
        h = .01 + np.cumsum(internode / (1 + np.exp(-(s - emerge - 10) / 4)))
        yaw = rng.uniform(0, 360)
        idx = np.where(visible)[0]
        heights = h[idx] + rng.normal(0, noise_h, len(idx))
        lengths = final_len[idx] / (1 + np.exp(-(s - emerge[idx] - 6) / 3)) * np.exp(rng.normal(0, .05, len(idx)))
        azs = (az[idx] + yaw + rng.normal(0, noise_az, len(idx))) % 360
        ids = list(idx)
        if rng.uniform() < spurious * max(len(idx), 1):
            heights = np.append(heights, rng.uniform(0, max(heights.max() if len(heights) else .2, .1)))
            azs = np.append(azs, rng.uniform(0, 360))
            lengths = np.append(lengths, rng.uniform(.05, .8))
            ids.append(-1)
        order = np.argsort(heights)
        out.append(Scan(f"s{s}", s, heights[order], azs[order], {"leafLength": lengths[order]}))
        truth.append(np.array(ids)[order])
    return out, truth


def greenhouse_sequence(rng, days=None, leaves=20, miss=.1, spurious=.05, outlier=.1,
                        noise_h=(.012, .02), noise_az=6., noise_len=.1, yaw_rate=6., noise_tip=.04):
    """A synthetic sequence matched to the greenhouse scans (B104-1): scans on the real days,
    the whole plant turning about ``yaw_rate`` degrees a day, leaves on two sides with their
    own offsets and a slow random walk in azimuth, nodes rising while their internode
    elongates (mostly done by the time a leaf is seen), lower leaves lost late, measurement
    noise at the level estimated from the real tracks, and a share of wild readings
    (``outlier``: five times the noise). Each leaf also has a tip vector: a reach and a drop
    of its own, scaled with its length, pointing near its azimuth, read with ``noise_tip``
    per axis (B104-1: one leaf's tip moves a median 9.5 cm between scans; same-side
    neighbours differ by a median 27 cm)."""
    days = np.asarray(days if days is not None else np.r_[np.arange(0, 40, 1.), np.arange(40, 76, 2.)])
    plast = rng.uniform(2.5, 3.5)
    emerge = -25 + plast * np.arange(leaves) + rng.normal(0, .5, leaves)
    internode = np.r_[rng.uniform(.02, .06, 4), rng.uniform(.06, .16, leaves - 4)]
    final_len = np.clip(rng.normal(.75, .12, leaves), .3, 1.)
    final_len[:4] *= np.linspace(.3, .7, 4)
    side = 180 * (np.arange(leaves) % 2)
    az0 = (side + rng.normal(0, 25, leaves) + rng.uniform(0, 360)) % 360
    walk = np.cumsum(rng.normal(0, 1., (len(days), leaves)) * np.sqrt(np.diff(days, prepend=days[0]))[:, None], 0)
    lost = emerge + 75 + rng.normal(0, 5, leaves)
    yaw = yaw_rate * days + rng.normal(0, 2, len(days))
    reach = rng.uniform(.5, .7, leaves)
    drop = rng.normal(-.1, .07, leaves)
    tip_dir = rng.normal(0, 8, leaves)
    out, truth = [], []
    for s, day in enumerate(days):
        age = day - emerge
        # a leaf is reconstructed once its collar is out, when its internode has mostly
        # elongated: real tracked leaves barely rise (B104-1: median rise about 0 cm a day)
        visible = (age > 15) & (day < lost) & (rng.uniform(size=leaves) > miss)
        h = .01 + np.cumsum(internode / (1 + np.exp(-(age - 12) / 3)))
        idx = np.where(visible)[0]
        k = len(idx)
        wild = np.where(rng.uniform(size=k) < outlier, 5., 1.)
        heights = h[idx] + rng.normal(0, 1, k) * np.hypot(noise_h[0], noise_h[1] * h[idx]) * wild
        lengths = final_len[idx] / (1 + np.exp(-(age[idx] - 8) / 3)) * np.exp(rng.normal(0, noise_len, k) * wild)
        azs = (az0[idx] + walk[s, idx] + yaw[s] + rng.normal(0, noise_az, k) * wild) % 360
        grown = final_len[idx] / (1 + np.exp(-(age[idx] - 8) / 3))
        ang = np.radians(az0[idx] + walk[s, idx] + tip_dir[idx] + yaw[s])
        tips = np.column_stack([reach[idx] * grown * np.cos(ang), drop[idx] * grown, reach[idx] * grown * np.sin(ang)])
        tips += rng.normal(0, noise_tip, tips.shape) * wild[:, None]
        ids = list(idx)
        for _ in range(rng.poisson(spurious * max(k, 1))):
            heights = np.append(heights, rng.uniform(0, max(heights.max() if len(heights) else .2, .1)))
            azs = np.append(azs, rng.uniform(0, 360))
            lengths = np.append(lengths, rng.uniform(.1, .7))
            tips = np.vstack([tips, rng.normal(0, .3, 3)])
            ids.append(-1)
        order = np.argsort(heights)
        tips = tips[order]
        out.append(Scan(f"s{s}", float(day), heights[order], azs[order],
                        {"leafLength": lengths[order], "tipX": tips[:, 0], "tipY": tips[:, 1], "tipZ": tips[:, 2]}))
        truth.append(np.array(ids, int)[order])
    return out, truth


def identity_accuracy(labels, truth) -> float:
    """Share of real leaf observations whose track is the one its true leaf mostly maps to."""
    votes: dict[int, dict[int, int]] = {}
    for lab, tru in zip(labels, truth):
        for a, b in zip(lab, tru):
            if b >= 0:
                votes.setdefault(int(b), {}).setdefault(int(a), 0)
                votes[int(b)][int(a)] += 1
    best = {b: max(v, key=v.get) for b, v in votes.items()}
    used, correct, total = set(), 0, 0
    for b in sorted(votes, key=lambda b: -max(votes[b].values())):
        t = best[b]
        if t in used:          # one track may stand for one true leaf only
            t = None
        used.add(t)
        correct += votes[b].get(t, 0) if t is not None else 0
        total += sum(votes[b].values())
    return correct / max(total, 1)


def plant_scans(plant: str) -> list[Scan]:
    from datetime import datetime
    dirs = sorted(d for d in RECON.glob(f"*{plant}_*") if (d / "plant.xml").exists())
    when = lambda d: datetime.strptime("_".join(d.name.split("_")[2:4])[:19], "%Y-%m-%d_%H-%M-%S")
    t0 = when(dirs[0])
    return [read_scan(d / "plant.xml", (when(d) - t0).total_seconds() / 86400) for d in dirs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["synthetic", "greenhouse", "plant"])
    ap.add_argument("plant", nargs="?")
    a = ap.parse_args()
    if a.mode in ("synthetic", "greenhouse"):
        rng = np.random.default_rng(0)
        days = [s.day for s in plant_scans("B104-1")] if a.mode == "greenhouse" else None
        accs, checks, truth_inv = [], [], []
        for _ in range(20):
            if a.mode == "synthetic":
                scans, truth = synthetic_sequence(rng)
                labels = track_plant(scans)[1]
            else:
                scans, truth = greenhouse_sequence(rng, days)
                labels = track_with_noise_estimate(scans)[1]
            accs.append(identity_accuracy(labels, truth))
            checks.append(consistency(scans, labels))
            truth_inv.append(consistency(scans, [np.where(t >= 0, t, 10 ** 6 + np.arange(len(t))) for t in truth])
                             ["height_order_inversions"])
        out = {"identity_accuracy": {"median": float(np.median(accs)), "min": float(np.min(accs))},
               "height_order_inversions": float(np.mean([c["height_order_inversions"] for c in checks])),
               "truth_height_order_inversions": float(np.mean(truth_inv)),
               "tracks_median": float(np.median([c["tracks"] for c in checks]))}
        Path(f"reports/g17_{a.mode}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    scans = plant_scans(a.plant)
    yaws, labels, noise, reports = track_with_noise_estimate(scans)
    rows = [{"scan": sc.name, "day": round(sc.day, 3), "yaw": yaw, "track": int(t), "height": float(sc.height[i]),
             "azimuth": float((sc.azimuth[i] - yaw) % 360), **{k: float(sc.traits[k][i]) for k in TRAITS}}
            for sc, yaw, lab in zip(scans, yaws, labels) for i, t in enumerate(lab)]
    out = Path(f"reports/g17_tracks_{a.plant}.json")
    summary = {"consistency": consistency(scans, labels), "matching_noise": vars(noise), "noise_estimate": reports[-1],
               "yaw_deg_per_day": (yaws[-1] - yaws[0]) / max(scans[-1].day - scans[0].day, 1e-9)}
    out.write_text(json.dumps({**summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1), f"\n{len(scans)} scans -> {out}")


if __name__ == "__main__":
    main()
