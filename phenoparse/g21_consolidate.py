"""G21: a consistent 4D plant from per-scan reconstructions.

Each scan is reconstructed on its own (the frozen PhenoFrame method), so across a
sequence leaves flicker in and out, extra leaves appear, and the same leaf jumps or
changes shape from day to day. After tracking (G17), this consolidates a plant's
sequence:

1. **Spurious leaves.** Tracks seen in fewer than ``MIN_SIGHTINGS`` scans, or in under
   ``MIN_COVER`` of the scans between their first and last sighting, are dropped.
2. **Missed leaves.** A kept track lives from its first to its last sighting; a scan in
   between that missed it gets the track's estimate for that day.
3. **Jumps.** Every trait of every kept track is replaced, at every scan of its life, by
   the over-time model's estimate given all of that track's readings, before and after
   (G18: Gaussian conditioning with Student-t noise weights, so a wild reading counts
   little). This is the model's smoother: the measurement noise is removed, the leaf's
   own slow changes are kept. Heights are first made non-decreasing (``monotone_heights``):
   a leaf only rises as the internodes below it elongate.
4. **The real scan decides when a leaf moves** (``anchor``). Held still, the real plant
   barely changes between scans, so each leaf keeps its previous posture unless the scan
   fits its own reading or the smoothed estimate clearly better.
0. **Identities first** (``repair_identities``, in ``run``): before steps 1-4, the leaves each
   scan actually saw are matched by whole shape to every track's last sighting; clear
   swaps, and a vanished leaf's label handed to its neighbour, are relabelled.
5. **Stacked fills** (``drop_stacked_fills``): a filled-in leaf that lands on a leaf the
   scan saw, of another track, is that leaf; the fill is dropped from that scan.

The result is one descriptor per scan, written as ``plant.xml`` (and meshed to
``plant.obj``) under data/g21_consolidated/<scan>/. Traits the reconstruction does not
fit are copied from the track's nearest real reading.

Checks (``evaluate``): how much each trait jumps between consecutive scans, raw against
consolidated; how often leaves appear or vanish; and whether the consolidated plant
still fits the real scan (distances between the rendered mesh and the real hull, raw
against consolidated, in the reconstruction's frame).

usage:
    python -m phenoparse.g21_consolidate PLANT [--no-mesh]
"""
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .g17_leaf_tracker import RECON, angdiff, plant_scans, track_with_noise_estimate
from .g18_time_model import Leaf, condition, design

OUT = Path("data/g21_consolidated")
MIN_SIGHTINGS = 3
MIN_COVER = .3
STRENGTH = .5                  # B104-1: halves the day-to-day jumps for 4 points of hull fit (reports/g21_consolidate.md)
TRAITS = {"height": (lambda v: v, lambda v: v), "leafLength": (np.log, np.exp), "leafWidth": (np.log, np.exp),
          "leafAngle": (lambda v: v, lambda v: v), "droopiness": (lambda v: v, lambda v: v),
          "droopExponent": (lambda v: v, lambda v: v), "sideBend": (lambda v: v, lambda v: v),
          "azimuth": (lambda v: v, lambda v: v)}
POSTURE = ("azimuth", "leafAngle", "droopiness", "droopExponent", "sideBend")
ANCHORED = POSTURE                # what the real scan chooses (anchor); height, length, width stay smoothed
MOVE_COST = .1                 # metres of leaf-to-scan distance one metre of leaf move must buy (anchor)
CLIP = .06                     # a leaf point farther than this from the real scan counts as this far
SWAP_MATCH = .04               # a renamed leaf must lie this close to its new predecessor (mean point distance)
SWAP_GAIN = .04                # and move this much less than under its old label
SWAP_MEMORY = 6                # scans a track's last sighting stays a reference
DROP_REVIVE = 3                # a label unseen this many scans is stale (dropped-leaf rule)
DROP_BASE = .08                # a dropped leaf's base stays this close to where it met the stem
DROP_MARGIN = .03              # and this much closer than the stale track's own last base
STACK = .04                    # a filled-in leaf this close to a seen leaf is that leaf
DROPPED = 100000               # label offset for readings of dropped tracks after relabelling


def load_params(path=Path("reports/g18_time_model.json")) -> dict:
    return {t: v["fit"] for t, v in json.loads(path.read_text())["traits"].items()}


def monotone_heights(y) -> np.ndarray:
    """The non-decreasing sequence closest to ``y`` in absolute error (pool-adjacent-violators
    with block medians): a lone high or low reading is outvoted instead of averaged in."""
    blocks: list[list[float]] = []
    for v in np.asarray(y, float):
        blocks.append([v])
        while len(blocks) > 1 and np.median(blocks[-2]) > np.median(blocks[-1]):
            last = blocks.pop()
            blocks[-1] += last
    return np.concatenate([[np.median(b)] * len(b) for b in blocks])


def smooth_track(day, y, life_days, trait, p, position, at_start):
    """The over-time model's estimate of a trait at each of ``life_days`` given the track's
    readings ``y`` on ``day`` (transformed scale)."""
    ok = np.isfinite(y)
    day, y = day[ok], y[ok]
    if trait == "azimuth":
        centre = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(y)))))
        r = angdiff(y, centre)
        mean, _ = condition(day, r, life_days, p)
        return (centre + mean) % 360
    leaf = Leaf("", 0, day, day - day[0], position, at_start, {})
    life = Leaf("", 0, life_days, life_days - day[0], position, at_start, {})
    beta = np.array(p["beta"])
    r = y - design(leaf) @ beta
    mean, _ = condition(day, r, life_days, p)
    return design(life) @ beta + mean


def consolidate(plant: str, params: dict | None = None, smooth=True, fill=True, strength=STRENGTH, tracked=None,
                monotone=True):
    """``smooth=False`` keeps each reading's own values; ``fill=False`` leaves missed scans empty.
    ``strength`` scales the measurement noise the smoother assumes: below 1 it trusts each
    reading more, keeping more of the scan's own posture. ``tracked`` = (scans, yaws, labels)
    skips the tracker (e.g. labels after ``repair_identities``). ``monotone``: a leaf's
    attachment height only rises (the internodes below it elongate), so its readings are
    first replaced by their robust non-decreasing fit (``monotone_heights``)."""
    params = params or load_params()
    if tracked is None:
        scans = plant_scans(plant)
        yaws, labels, _, _ = track_with_noise_estimate(scans)
    else:
        scans, yaws, labels = tracked
    days = np.array([s.day for s in scans])
    # readings per track
    reads: dict[int, list] = {}
    for s, (scan, lab) in enumerate(zip(scans, labels)):
        for j, t in enumerate(lab):
            reads.setdefault(int(t), []).append((s, j))
    top = max(float(np.max(sc.height)) for sc in scans if len(sc.height))
    first_scan = 0
    kept = {}
    for t, rs in reads.items():
        s_idx = [s for s, _ in rs]
        span = s_idx[-1] - s_idx[0] + 1
        if len(rs) >= MIN_SIGHTINGS and len(set(s_idx)) / span >= MIN_COVER:
            kept[t] = rs
    smoothed: dict[int, dict] = {}
    for t, rs in kept.items():
        s_idx = np.array([s for s, _ in rs])
        day = days[s_idx]
        life = np.arange(s_idx[0], s_idx[-1] + 1) if fill else s_idx
        vals = {}
        heights = np.array([scans[s].height[j] for s, j in rs])
        position = float(np.median(heights)) / top
        at_start = bool(s_idx[0] == first_scan)
        for trait, (fwd, back) in TRAITS.items():
            if trait == "height":
                y = monotone_heights(heights) if monotone else heights
            elif trait == "azimuth":
                y = np.array([(scans[s].azimuth[j] - yaws[s]) % 360 for s, j in rs])
            else:
                y = fwd(np.array([scans[s].traits[trait][j] for s, j in rs], float))
            if smooth:
                p = {**params[trait], "sigma": params[trait]["sigma"] * strength}
                vals[trait] = back(smooth_track(day, y, days[life], trait, p, position, at_start))
            else:                          # each scan's own reading, or the nearest one in time
                near = np.array([int(np.argmin(np.abs(s_idx - s))) for s in life])
                vals[trait] = back(y[near])
        # nearest real reading, for the attributes the fit does not touch
        nearest = {int(s): min(rs, key=lambda r: abs(r[0] - s)) for s in life}
        smoothed[t] = {"life": life, "vals": vals, "nearest": nearest}
    return scans, yaws, labels, kept, smoothed


def pose_at(sm: dict, s: int) -> dict:
    """A smoothed track's values at scan ``s``."""
    k = int(np.flatnonzero(sm["life"] == s)[0])
    return {name: float(arr[k]) for name, arr in sm["vals"].items()}


def write_scan(scan, s, yaw, smoothed, out_dir: Path, scans, poses: dict | None = None) -> Path:
    """Write scan ``s``'s consolidated descriptor: every track alive at ``s``, with its
    smoothed values, or with ``poses[track]`` when given (azimuth in the held frame)."""
    src = RECON / scan.name / "plant.xml"
    tree = ET.parse(src)
    tiller = tree.getroot().find("Tiller")
    leaves_el = tiller.find("leaves")
    originals = {scans[s2].name: list(ET.parse(RECON / scans[s2].name / "plant.xml").getroot().iter("leaf"))
                 for s2 in {smoothed[t]["nearest"][s][0] for t in smoothed if s in smoothed[t]["nearest"]}}
    rows = []
    for t, sm in smoothed.items():
        if s not in sm["nearest"]:
            continue
        s2, j2 = sm["nearest"][s]
        el = copy.deepcopy(originals[scans[s2].name][j2])
        v = poses[t] if poses is not None else pose_at(sm, s)
        rows.append((v["height"], el, v, t))
    rows.sort(key=lambda r: r[0])
    for el in list(leaves_el):
        leaves_el.remove(el)
    prev = 0.
    for i, (h, el, v, _) in enumerate(rows):
        el.set("id", str(i))
        el.set("distance", f"{max(h - prev, 0.):.8f}")
        prev = max(h, prev)
        el.set("leafAzimuthDeg", f"{(v['azimuth'] + yaw) % 360:.8f}")
        for name in ("leafLength", "leafWidth", "leafAngle", "droopiness", "droopExponent", "sideBend"):
            el.set(name, f"{v[name]:.8f}")
        leaves_el.append(el)
    leaves_el.set("number", str(len(rows)))
    restem(tiller, [r[0] for r in rows])
    out_dir.mkdir(parents=True, exist_ok=True)
    tree.write(out_dir / "plant.xml")
    # which track each leaf of the descriptor (and of its mesh, leaf_i) belongs to
    (out_dir / "tracks.json").write_text(json.dumps([int(r[3]) for r in rows]))
    return out_dir / "plant.xml"


def restem(tiller, heights) -> None:
    """Rebuild the stem's control points for a new set of leaves. The engine attaches leaf
    k to the stem spline's control point k+1 (the base is point 0), so a changed leaf count
    moves every leaf above the change unless the spline is rebuilt: one point per node at
    the node's height, with the stem's lean read off the original spline."""
    ctrl = tiller.find("stemCtrl")
    if ctrl is None:
        return
    n = int(ctrl.get("count"))
    pts = np.array([[float(ctrl.get(f"p{k}{c}")) for c in "xyz"] for k in range(n)])
    ys = np.maximum.accumulate(np.r_[pts[0, 1], np.asarray(heights, float)])
    new = np.column_stack([np.interp(ys, pts[:, 1], pts[:, 0]), ys, np.interp(ys, pts[:, 1], pts[:, 2])])
    for key in list(ctrl.attrib):
        del ctrl.attrib[key]
    ctrl.set("count", str(len(new)))
    for k, (x, y, z) in enumerate(new):
        ctrl.set(f"p{k}x", f"{x:.8f}")
        ctrl.set(f"p{k}y", f"{y:.8f}")
        ctrl.set(f"p{k}z", f"{z:.8f}")


def mesh_all(xmls: list[Path], maize=None) -> None:
    from .maize_api import get_maize
    maize = maize or get_maize()()
    for xml in xmls:
        maize.load_xml(str(xml))
        maize.rebuild()
        maize.save_obj(str(xml.with_name("plant.obj")))


def real_hull(name: str, n=40000) -> np.ndarray:
    """The rig's carved mesh of scan ``name``, in the reconstruction's frame, subsampled."""
    from .g19_synthetic_scan import read_obj
    from .r74_real_comparison import REAL_ROOT
    frame = json.loads((RECON / name / "report.json").read_text())["frame"]
    hv, _ = read_obj(Path(REAL_ROOT) / name / "plant_mesh.obj")
    hv = (hv[:, [0, 2, 1]] - np.asarray(frame["origin"])) @ np.asarray(frame["rotation"]).T
    return hv[np.random.default_rng(0).choice(len(hv), min(n, len(hv)), replace=False)]


def leaf_meshes(folder: Path, tracks=None) -> dict[int, np.ndarray]:
    """Each track's leaf vertices in a meshed descriptor; ``tracks`` gives the track of each
    leaf_i (default: the folder's tracks.json)."""
    tracks = json.loads((folder / "tracks.json").read_text()) if tracks is None else tracks
    groups, cur, verts = {}, None, []
    for line in open(folder / "plant.obj"):
        if line.startswith("o "):
            cur = line.split()[1]
            groups[cur] = []
        elif line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
            groups[cur].append(len(verts) - 1)
    verts = np.array(verts)
    return {int(t): verts[groups[f"leaf_{i}"]] for i, t in enumerate(tracks) if groups.get(f"leaf_{i}")}


def leaf_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean nearest-point distance between two leaf meshes' vertices."""
    from scipy.spatial import cKDTree
    return .5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def leaf_base(v: np.ndarray) -> np.ndarray:
    """Where a leaf meets the stem: the top of its part within 2 cm of its point nearest the
    stem axis (for a leaf hanging along the stem, that is its upper end)."""
    r = np.hypot(v[:, 0], v[:, 2])
    near = v[r <= r.min() + .02]
    return near[near[:, 1] >= np.quantile(near[:, 1], .9)].mean(0)


def repair_identities(leaves: list[dict[int, np.ndarray]], match=SWAP_MATCH, gain=SWAP_GAIN,
                      memory=SWAP_MEMORY, revive=DROP_REVIVE, drop_base=DROP_BASE) -> list[dict[int, int]]:
    """Fix identity errors with the leaves' whole shapes. ``leaves[s]`` maps track -> the leaf
    the reconstruction of scan s actually saw (vertices, held frame). Each scan's leaves are
    matched by shape (Hungarian on ``leaf_distance``) to every track's last sighting within
    ``memory`` scans. A leaf is renamed only where it lies within ``match`` of its new track's
    last sighting and at least ``gain`` closer than to its old track's. This undoes swaps,
    and also a tracker that hands a vanished leaf's label to its neighbour (the neighbour's
    track then counted as missed and filled in on top of it). A leaf that drops (B104-1, track 6
    at view scan 20) changes shape completely, so shape cannot follow it; when a leaf comes
    under an old label unseen for ``revive`` scans or more (never a new one: at the top of the
    plant new leaves emerge next to each other), and a track seen one scan
    earlier is missing now with its base within ``drop_base`` of this leaf's, and
    ``DROP_MARGIN`` closer than the stale track's own last base, the leaf is that track. Returns, per scan,
    {old track: new track}; a correction carries forward to later scans."""
    from scipy.optimize import linear_sum_assignment
    perm: dict[int, int] = {}
    maps, last = [], {}
    originals = {t for L in leaves for t in L}
    fresh = max(originals, default=0) + 1
    for s, L in enumerate(leaves):
        cur = {perm.get(t, t): v for t, v in L.items()}
        prev = {t: v for t, (v, s0) in last.items() if s - s0 <= memory}
        if prev and cur:
            P, C = list(prev), list(cur)
            D = np.array([[leaf_distance(prev[p], cur[c]) for c in C] for p in P])
            rows, cols = linear_sum_assignment(np.minimum(D, 2 * match))
            fix = {}
            for r, c in zip(rows, cols):
                p, q = P[r], C[c]
                if p != q and D[r, c] < match:
                    old = D[P.index(q), c] if q in prev else 2 * match
                    if old - D[r, c] > gain:
                        fix[q] = p
            # a leaf that drops loses its shape but not its node: a stale or new label on a leaf
            # whose base sits where a track that has just vanished met the stem is that track
            for q in C:
                if q in fix or q not in last or s - last[q][1] < revive:
                    continue
                present = {fix.get(c, c) for c in C}         # labels after this scan's renames
                gone = [p for p, (v, s0) in last.items() if s0 == s - 1 and p not in present]
                base = leaf_base(cur[q])
                near = sorted((float(np.linalg.norm(base - leaf_base(last[p][0]))), p) for p in gone)
                own = float(np.linalg.norm(base - leaf_base(last[q][0])))
                if near and near[0][0] < drop_base and near[0][0] < own - DROP_MARGIN:
                    fix[q] = near[0][1]
            if fix:
                taken = set(fix.values())
                new = {}
                for t in sorted(originals):          # every track, seen in this scan or not
                    c = perm.get(t, t)
                    if c in fix:
                        new[t] = fix[c]
                    elif c in taken:                 # its label went to another leaf: a new track,
                        new[t], fresh = fresh, fresh + 1   # never a label with someone else's history
                perm.update(new)
                cur = {perm.get(t, t): v for t, v in L.items()}
        maps.append({t: perm.get(t, t) for t in L})
        last.update({t: (v, s) for t, v in cur.items()})
    return maps


def choose(options, previous_centre, move_cost):
    """Pick among (distance to the scan, candidate name, leaf centre) the candidate with the
    least distance plus ``move_cost`` times its move from ``previous_centre``."""
    if not options:
        return "smooth", None
    cost = lambda o: o[0] + (move_cost * float(np.linalg.norm(o[2] - previous_centre)) if previous_centre is not None else 0.)
    _, name, centre = min(options, key=cost)
    return name, centre


def own_reading(sc, j: int, yaw: float) -> dict:
    """Reading ``j`` of scan ``sc`` as track values (azimuth in the held frame)."""
    return {"height": float(sc.height[j]), "azimuth": float((sc.azimuth[j] - yaw) % 360),
            **{k: float(sc.traits[k][j]) for k in POSTURE if k != "azimuth"}}


def anchor(scans, yaws, labels, smoothed, work: Path, move_cost=MOVE_COST, hulls=None, anchored=ANCHORED) -> tuple[dict, dict]:
    """Let the real scan decide when a leaf moves. The real plant, held still, barely changes
    between consecutive scans (B104-1: 0.5 cm in the middle third), so a leaf that jumps is
    mostly an error. Scan by scan, each alive track chooses its posture and attachment height
    (``anchored``) among: the smoothed estimate, its own reading of this scan, and what it had
    one scan earlier. Length and width stay smoothed (a short leaf would fit any scan). The
    choice minimises the leaf's mean distance to this scan's hull (clipped at ``CLIP``) plus
    ``move_cost`` times how far the leaf's centre moves from its previous one (held frame).

    Returns {scan: {track: values}} and how often each candidate was chosen."""
    from scipy.spatial import cKDTree
    from .g17_leaf_tracker import turn
    from .maize_api import get_maize
    maize = get_maize()()
    chosen: dict[int, dict] = {}
    centre: dict[int, np.ndarray] = {}
    counts = {"smooth": 0, "own": 0, "prev": 0}
    for s, sc in enumerate(scans):
        tree = cKDTree(hulls[s] if hulls is not None else real_hull(sc.name))
        alive = [t for t, sm in smoothed.items() if s in sm["nearest"]]
        base = {t: pose_at(smoothed[t], s) for t in alive}
        own_j = {int(t): j for j, t in enumerate(labels[s])}
        cands = {"smooth": base,
                 "own": {t: {**base[t], **{k: v for k, v in own_reading(sc, own_j[t], yaws[s]).items() if k in anchored}}
                         for t in alive if t in own_j},
                 "prev": {t: {**base[t], **{k: chosen[s - 1][t][k] for k in anchored}}
                          for t in alive if s - 1 in chosen and t in chosen[s - 1]}}
        scored = {}
        for name, poses in cands.items():
            if not poses:
                continue
            folder = work / name
            xml = write_scan(sc, s, yaws[s], smoothed, folder, scans, poses={**base, **poses})
            mesh_all([xml], maize)
            for t, v in leaf_meshes(folder).items():
                if t in poses:
                    d = np.minimum(tree.query(v)[0], CLIP).mean()
                    scored.setdefault(t, []).append((d, name, turn(v.mean(0), -yaws[s])))
        chosen[s] = {}
        for t in alive:
            name, c = choose(scored.get(t, []), centre.get(t), move_cost)
            chosen[s][t] = cands[name][t]
            counts[name] += 1
            if c is not None:
                centre[t] = c
    return chosen, counts


def jumps(scans, labels, kept, smoothed) -> dict:
    """Median absolute change of each trait between consecutive scans of one leaf."""
    raw, cons = {t: [] for t in TRAITS}, {t: [] for t in TRAITS}
    for t, rs in kept.items():
        for (s1, j1), (s2, j2) in zip(rs, rs[1:]):
            if s2 != s1 + 1:
                continue
            for trait in TRAITS:
                a, b = (scans[s1].height[j1], scans[s2].height[j2]) if trait == "height" else \
                    (scans[s1].azimuth[j1], scans[s2].azimuth[j2]) if trait == "azimuth" else \
                    (scans[s1].traits[trait][j1], scans[s2].traits[trait][j2])
                raw[trait].append(abs(angdiff(b, a)) if trait == "azimuth" else
                                  abs(np.log(b / a)) if trait in ("leafLength", "leafWidth") else abs(b - a))
        v = smoothed[t]["vals"]
        for trait in TRAITS:
            x = np.log(v[trait]) if trait in ("leafLength", "leafWidth") else v[trait]
            d = np.abs(angdiff(x[1:], x[:-1])) if trait == "azimuth" else np.abs(np.diff(x))
            cons[trait] += list(d)
    return {trait: {"raw": float(np.median(raw[trait])), "consolidated": float(np.median(cons[trait]))}
            for trait in TRAITS}


def flicker(scans, labels, kept, smoothed) -> dict:
    """Leaves per scan and how often a leaf vanishes and comes back."""
    raw_events = 0
    for t, rs in kept.items():
        s_idx = [s for s, _ in rs]
        raw_events += sum(1 for a, b in zip(s_idx, s_idx[1:]) if b > a + 1)
    n_raw = [len(sc.height) for sc in scans]
    n_cons = [sum(1 for sm in smoothed.values() if s in sm["nearest"]) for s in range(len(scans))]
    dropped = sum(len(lab) for lab in labels) - sum(len(rs) for rs in kept.values())
    return {"gaps_in_kept_tracks_raw": raw_events, "gaps_consolidated": 0,
            "readings_dropped_as_spurious": int(dropped), "readings_total": int(sum(n_raw)),
            "leaf_count_change_between_scans": {"raw": float(np.mean(np.abs(np.diff(n_raw)))),
                                                "consolidated": float(np.mean(np.abs(np.diff(n_cons))))}}


def hull_fit(scans, plant_out: Path) -> dict:
    """Distances between the real hull and the rendered mesh, raw against consolidated, in
    the reconstruction's frame: hull to mesh (is the plant covered?) and mesh to hull (does
    the mesh sit on the plant?)."""
    from scipy.spatial import cKDTree
    from .g19_synthetic_scan import read_obj
    from .r74_real_comparison import REAL_ROOT
    rows = []
    rng = np.random.default_rng(0)
    for scan in scans:
        rep = json.loads((RECON / scan.name / "report.json").read_text())["frame"]
        hv, _ = read_obj(Path(REAL_ROOT) / scan.name / "plant_mesh.obj")
        hull = (hv[:, [0, 2, 1]] - np.asarray(rep["origin"])) @ np.asarray(rep["rotation"]).T
        hull = hull[rng.choice(len(hull), min(30000, len(hull)), replace=False)]
        row = {"scan": scan.name}
        for name, obj in (("raw", RECON / scan.name / "plant.obj"), ("consolidated", plant_out / scan.name / "plant.obj")):
            mv, _ = read_obj(obj)
            mv = mv[rng.choice(len(mv), min(30000, len(mv)), replace=False)]
            d_hm = cKDTree(mv).query(hull)[0]
            d_mh = cKDTree(hull).query(mv)[0]
            row[name] = {"hull_to_mesh_mm": 1000 * float(np.median(d_hm)), "hull_covered_3cm": float(np.mean(d_hm < .03)),
                         "mesh_to_hull_mm": 1000 * float(np.median(d_mh)), "mesh_on_hull_3cm": float(np.mean(d_mh < .03))}
        rows.append(row)
    agg = {name: {k: float(np.median([r[name][k] for r in rows])) for k in rows[0][name]} for name in ("raw", "consolidated")}
    return {"median_over_scans": agg, "scans": rows}


def relabel(labels, maps) -> list[np.ndarray]:
    """Apply ``repair_identities``' maps to the tracker's labels. Readings of dropped tracks
    are not in the maps; they move out of the way of the new labels."""
    return [np.array([maps[s][int(t)] if int(t) in maps[s] else int(t) + DROPPED for t in lab]) for s, lab in enumerate(labels)]


def drop_stacked_fills(scans, labels, smoothed, out: Path, near=STACK) -> list[int]:
    """A filled-in leaf (its track missed in that scan) that lands within ``near`` of a leaf
    the scan did see, of another track, is most likely that same leaf: drop the fill from
    that scan. Returns the scans to rewrite."""
    redo = []
    for s, sc in enumerate(scans):
        seen = {int(t) for t in labels[s]}
        L = leaf_meshes(out / sc.name)
        drop = {t for t in L if t not in seen
                and any(u in seen and leaf_distance(L[t], v) < near for u, v in L.items() if u != t)}
        for t in drop:
            sm = smoothed[t]
            keep = sm["life"] != s
            del sm["nearest"][s]
            sm["life"] = sm["life"][keep]
            sm["vals"] = {n: v[keep] for n, v in sm["vals"].items()}
        if drop:
            redo.append(s)
    return redo


def raw_leaves(scans, yaws, labels) -> list[dict[int, np.ndarray]]:
    """What each scan's reconstruction saw: track -> leaf vertices, in the held frame."""
    from .g17_leaf_tracker import turn
    return [{t: turn(v, -yaws[s]) for t, v in leaf_meshes(RECON / sc.name, [int(t) for t in labels[s]]).items()}
            for s, sc in enumerate(scans)]


def run(plant: str, out: Path = OUT, strength=STRENGTH, move_cost=MOVE_COST, work=Path("data/g21_work"), anchored=ANCHORED):
    """Track; repair the tracker's identities by leaf shape on what each scan saw; then drop,
    fill, smooth and anchor to the real scans. Writes and meshes ``out/<scan>``."""
    scans = plant_scans(plant)
    yaws, labels, _, _ = track_with_noise_estimate(scans)
    maps = repair_identities(raw_leaves(scans, yaws, labels))
    renamed = int(sum(a != b for m in maps for a, b in m.items()))
    labels = relabel(labels, maps)
    hulls = [real_hull(sc.name) for sc in scans]
    _, _, _, kept, smoothed = consolidate(plant, strength=strength, tracked=(scans, yaws, labels))
    chosen, counts = anchor(scans, yaws, labels, smoothed, work / plant, move_cost, hulls, anchored)
    xmls = [write_scan(sc, s, yaws[s], smoothed, out / sc.name, scans, poses=chosen[s]) for s, sc in enumerate(scans)]
    mesh_all(xmls)
    redo = drop_stacked_fills(scans, labels, smoothed, out)
    for s in redo:
        write_scan(scans[s], s, yaws[s], smoothed, out / scans[s].name, scans, poses=chosen[s])
    mesh_all([xmls[s] for s in redo])
    final = {t: {**sm, "vals": {n: np.array([chosen[s][t][n] for s in sm["life"]]) for n in TRAITS}}
             for t, sm in smoothed.items()}
    return scans, yaws, labels, kept, final, counts, renamed, xmls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--strength", type=float, default=STRENGTH)
    ap.add_argument("--move-cost", type=float, default=MOVE_COST)
    a = ap.parse_args()
    scans, yaws, labels, kept, final, counts, renamed, xmls = run(a.plant, strength=a.strength, move_cost=a.move_cost)
    report = {"plant": a.plant, "strength": a.strength, "move_cost": a.move_cost,
              "tracks_total": len({int(t) for lab in labels for t in lab}), "tracks_kept": len(kept),
              "posture_chosen": counts, "readings_renamed_by_shape": renamed,
              "jumps": jumps(scans, labels, kept, final), "flicker": flicker(scans, labels, kept, final)}
    # the consolidated tracks, for the 3-D view
    rows = []
    for t, sm in final.items():
        for k, s in enumerate(sm["life"]):
            rows.append({"scan": scans[s].name, "day": round(float(scans[s].day), 3), "yaw": yaws[s], "track": int(t),
                         **{n: float(v[k]) for n, v in sm["vals"].items()}})
    report["hull_fit"] = hull_fit(scans, OUT)
    raw = {sc.name: {"day": float(sc.day), "yaw": yaws[s], "tracks": [int(t) for t in labels[s]],
                     "kept": [int(t) in kept for t in labels[s]]} for s, sc in enumerate(scans)}
    Path(f"reports/g21_consolidated_{a.plant}.json").write_text(json.dumps({**report, "rows": rows, "raw": raw}, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "hull_fit"}, indent=1))
    print(json.dumps(report["hull_fit"]["median_over_scans"], indent=1))


if __name__ == "__main__":
    main()
