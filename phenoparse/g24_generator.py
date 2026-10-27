"""G24: the combined 4D generator. The collaborator's L-system grows the plant; our
over-time model poses its leaves; the result is a PhenoFrame descriptor per day.

Division of labour (reports/g22_growth_model.md):
- **Development** from the L-system (``MaizeGrowthModel``, refit on PhenoFrame by G23):
  when each leaf appears, its attachment height, its length, the stem, aging and drop.
- **Posture** from the over-time model (G25, refit on repaired identities): each leaf's angle,
  droop, droop exponent, sideways bend, width and direction follow its mean curve in age,
  stem position and rank from the top (the whorl), plus a per-leaf offset and a smooth
  deviation over time. A leaf present at the start is conditioned on its reading there; a
  new leaf is a fresh draw. Age counts from when a leaf is long enough to be seen.
- **Phyllotaxis** from the data: maize leaves alternate on two sides of one plane. The plane
  is the start plant's; each new leaf goes opposite the leaf below it, with the real spread
  around the plane (24 deg).
- **Output** in PhenoFrame's descriptor space: one ``plant.xml`` per day, meshed by our
  engine, exactly like a real reconstruction. Leaf attributes the fit does not touch come
  from the start plant's nearest leaf. Directions are in the held frame (no pot turning).

The start (axiom) is a PhenoFrame descriptor: a real plant's first consolidated scan
(forecast mode). Sampling the start from a genotype config is the next step.

usage:
    python -m phenoparse.g24_generator PLANT --genotype G [--params FIT.json] [--seed S] [--out DIR]
"""
from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import g21_consolidate as g21
from . import g23_growth_fit as g23
from . import g25_posture_model as g25
from .g18_time_model import KNOTS, cov

OUT = Path("data/g24_generated")
POSTURE = Path("reports/g25_posture_model.json")
DEVELOPMENT = Path("reports/g26_development.json")
POSE = ("leafWidth", "leafAngle", "droopiness", "droopExponent", "sideBend", "azimuth")
LOG = {"leafWidth"}                  # traits the over-time model works with on a log scale
VISIBLE = .20                        # a scan sees a new leaf from about this length (G23)
FIRST_SEEN = .40                     # real new leaves are first seen at a median 41 cm: their age counts from there
TOP = 6                              # ranks from the top with their own posture (G25)
PLANE_SD = 24.                       # real leaves' spread around their plant's plane (robust SD, deg)
AZIMUTH_DRIFT_REF = 21.              # median drift (deg) the pooled direction model gives a generated leaf
PLANE_TURN = 8.                      # how far the real plane turns over the season (first vs last scans, deg)
SIDE_GAP = 158.                      # the two leaf rows are not opposite: real 149-164 deg apart (median per plant)
BEND_TOWARD = .7                     # share of leaves whose side bend takes the tip toward the rows' open side
STAGE_KNOT = 20.                     # the posture model's plant-stage hinge (G25)
FLOOR = -.01                         # the pot's soil surface (m): leaves rest on it, not through it
TIP_SHARE, TIP_SINK = .25, .04       # the last quarter of a leaf may rest on the soil, down to 4 cm below its line
MAX_LIFT = 20.                       # a leaf reaching the ground is tilted up by at most this much (deg) first
WAVE_AMP = .0122                     # the start leaves' edge-wave amplitude (m), for a mature blade
WAVE_WIDTH = .065                    # a blade this wide carries the full wave
YOUNG_WAVE = .3                      # the top three leaves are still unrolling: flatter edges
STEM_BASE_R, STEM_PER_M, STEM_MAX_R = .010, .006, .019   # stem radius (m) against the top leaf height (m)
STEM_TAPER = .25                     # the top of the stem is 75% of the base radius
DROOP_LENGTH_SCALE = 1.              # (G25's mean now comes from the consolidated sequences; no rescaling)
BLADE_R = .08                        # a leaf point this far from the stem axis belongs to the blade
COLLIDE_MM = 6.                      # blade points of two leaves closer than this: the leaves touch
COLLIDE_TURN = 8.                    # the younger leaf turns this far away (deg), per round
SHAPED = ("droopiness", "leafAngle", "droopExponent")   # traits read off the real readings by rank and length
LENGTH_BW = .15                      # log-length window of those readings (G25)
MIN_NEIGHBOURS = 40                  # effective readings at least; the window widens if fewer
AGE_BW = .35                         # log(1 + age) window of those readings
AGE_CAP = 12.                        # days: older readings count as this old. Few real leaves are followed past
                                     # 25 days (58 readings, p10 -219 deg); read by age, every plant's first new
                                     # leaf deepened into a curl (-160 ... -250) by the end of the season
SETTLE = ("droopiness",)             # traits that only deepen over a leaf's life
SETTLE_SD = 1.5                      # days: smoothing of the settled series
LIFE_STANDING = ("droopiness", "droopExponent")   # one standing in the real readings for the leaf's life
# a real leaf's standing over time: a lasting part (0.3 of the latent spread) + a part wandering over ~5 days,
# the latent spread being 0.8 of the readings' (the rest reconstruction noise). Averaged over ~20 visible days:
# sd = sqrt(0.8 * (0.3 + 0.7 * 0.38)) = 0.67 of the readings' spread
LIFE_SD = .67
SMOOTH_SD = {"droopExponent": 3., "leafAngle": 2.}   # days: how slowly these change on a leaf (B73-1: one
                                     # leaf's angle read 8 -> -31 -> 13 deg over three days without it)
CURL_LIMIT = -135.                   # deg: least angle + droop above the lowest leaf (tip at most ~30 deg past vertical)
WHORL_DROOP = -180.                  # a start leaf read this drooped is a misfit, not a measurement (G25)
EXP_MAX = 2.3                        # the ground check bends a low leaf's tip up to this exponent first (real p90 2.2)
EXP_STEP = .25
RANK_SHRINK = 30.                    # readings at which a genotype's own rank level counts half


def time_params(path=Path("reports/g25_posture_model.json"), genotype: str | None = None) -> dict:
    """Posture model parameters: G25 (repaired identities, rank from the top, plant stage,
    genotype offsets, along-stem correlation) when fitted, else G18. ``offset`` shifts the
    mean curve by the genotype's offset; ``along_stem`` holds rho, plant_sd and leaf_sd."""
    path = path if path.exists() else Path("reports/g18_time_model.json")
    traits = json.loads(path.read_text())["traits"]
    return {t: {**v["fit"], "offset": v.get("genotype_offset", {}).get(genotype, 0.), "along_stem": v.get("along_stem"),
                "genotype_offset": v.get("genotype_offset", {}).get(genotype, 0.), "genotype": genotype,
                "residual_shape": v.get("residual_shape")} for t, v in traits.items()}


def droop_exponent_rho(path=Path("reports/g25_posture_model.json")) -> float:
    """G25's correlation of droop and droop exponent within rank and length (0 if not fitted)."""
    return float(json.loads(path.read_text()).get("droop_exponent_rho", 0.)) if path.exists() else 0.


def basis(age: np.ndarray, position: float, at_start: bool, top_rank: np.ndarray | None = None, day=None,
          length=None, top=TOP) -> np.ndarray:
    """The posture model's mean-curve basis for one leaf: G18's (1, age, age hinges, position,
    at_start), plus one-hot rank from the top when ``top_rank`` is given, plus the plant's
    stage (day since its first scan, hinge at 20 d) when ``day`` is given, and the log leaf
    length on each day when ``length`` is given (G25)."""
    a = age[:, None]
    hinges = np.maximum(a - np.array(KNOTS[1:])[None], 0)
    n = len(age)
    X = np.column_stack([np.ones(n), a, hinges, np.full(n, position), np.full(n, float(at_start))])
    if top_rank is not None:
        X = np.column_stack([X, np.column_stack([(top_rank == k).astype(float) for k in range(1, top + 1)])])
    if day is not None:
        X = np.column_stack([X, day, np.maximum(day - STAGE_KNOT, 0)])
    if length is not None:
        X = np.column_stack([X, np.log(np.maximum(length, 1e-3))])
    return X


def mean_of(trait: str, p: dict, X: np.ndarray) -> np.ndarray:
    if trait == "azimuth":
        return np.zeros(len(X))
    b = np.array(p["beta"], float)
    m = X[:, :len(b)] @ b + p.get("offset", 0.)
    if trait == "droopiness" and X.shape[1] >= len(b) and len(b) == X.shape[1]:
        # generated droop followed length more than twice as strongly as on the real plants
        # (corr -0.57 vs -0.27): short leaves barely drooped and their tips did not fall. Scale the
        # slope, keeping a 50 cm leaf's droop.
        m -= (1 - DROOP_LENGTH_SCALE) * b[-1] * (X[:, -1] - np.log(.5))
    return m


def pose_path(trait: str, p: dict, days: np.ndarray, X: np.ndarray, rng, start_value: float | None = None,
              start_noise: float | None = None) -> np.ndarray:
    """One noise-free trajectory of a trait over ``days`` (transformed scale; azimuth as a
    deviation from the leaf's own direction), with mean ``X @ beta`` (+ offset). With
    ``start_value`` the path is conditioned on that value at ``days[0]``, observed with variance
    ``start_noise`` (default: the readings' noise, sigma^2)."""
    mean = mean_of(trait, p, X)
    c = cov(days, p["tau"], p["s"], p["ell"], 0., p.get("q", 0.), start=days[0]) + 1e-10 * np.eye(len(days))
    if start_value is None:
        return mean + rng.multivariate_normal(np.zeros(len(days)), c)
    r0 = start_value - mean[0]
    k = c[:, :1]
    obs = c[:1, :1] + (p["sigma"] ** 2 if start_noise is None else start_noise)
    m = (k @ np.linalg.solve(obs, [[r0]])).ravel()
    v = c - k @ np.linalg.solve(obs, k.T)
    return mean + m + rng.multivariate_normal(np.zeros(len(days)), v + 1e-10 * np.eye(len(days)))


def stem_radius(top_height: float) -> float:
    """Stem radius from the plant's size: ~1 cm young, up to 1.9 cm (3.7 cm across) when tall;
    the real scan shows the stem with its sheaths 4.5-5.5 cm across, less ~1 cm carving excess."""
    return float(min(STEM_MAX_R, STEM_BASE_R + STEM_PER_M * top_height))


_TABLES: dict[int, dict] = {}
# ablations for the benchmark (empty = the approved generator): "genotype" (no genotype in the
# posture and development models), "length" / "age" (values read by rank without that), "arrangement"
# (rows opposite, side bends at random), "temporal" (a standing per day, no settling)
ABLATE: set[str] = set()


def table_value(sh: dict, rank: int, logl: float, u: float, age: float | None = None, at_start: bool | None = None,
                bw=LENGTH_BW, age_bw=AGE_BW, min_n=MIN_NEIGHBOURS) -> float:
    """The real value at standing ``u`` among the readings of one rank, weighted by how close
    their log length is and, when the table has it, their age (log(1 + days since first seen),
    among leaves alike in being present at the first scan). The windows widen where few
    readings are alike."""
    t = _TABLES.get(id(sh))
    if t is None:
        a = np.array(sh["value_table"], float)
        t = _TABLES[id(sh)] = {int(k): a[a[:, 0] == k][np.argsort(a[a[:, 0] == k, 2])] for k in np.unique(a[:, 0])}
    rows = t.get(rank)
    if rows is None:
        rows = t[min(t, key=lambda k: abs(k - rank))]
    use_age = age is not None and rows.shape[1] >= 5 and "age" not in ABLATE
    if "length" in ABLATE:
        bw = 1e3
    if use_age and at_start is not None:
        alike = rows[rows[:, 4] == float(at_start)]
        rows = alike if len(alike) >= min_n else rows

    def weights(scale):
        w = np.exp(-.5 * ((rows[:, 1] - logl) / (bw * scale)) ** 2)
        if use_age:
            cap = np.log1p(AGE_CAP)
            w = w * np.exp(-.5 * ((np.minimum(rows[:, 3], cap) - min(np.log1p(max(age, 0.)), cap)) / (age_bw * scale)) ** 2)
        return w
    scale = 1.
    w = weights(scale)
    while w.sum() ** 2 / max((w ** 2).sum(), 1e-12) < min_n and scale < 15:
        scale *= 1.5
        w = weights(scale)
    cdf = (np.cumsum(w) - .5 * w) / w.sum()
    return float(np.interp(u, cdf, rows[:, 2]))


def settle(values: np.ndarray, t: np.ndarray, sd=SETTLE_SD, pin_first=False) -> np.ndarray:
    """A leaf's droop only deepens: the closest non-increasing series (pool adjacent violators),
    then smoothed over days (sd). Real sequences straighten and re-droop by 20+ deg on half the
    leaves, mostly reconstruction noise; a synthetic scan's reconstruction adds its own.
    ``pin_first`` keeps the first day's value (a start leaf's measured reading)."""
    blocks = []
    for i, x in enumerate(np.asarray(values, float)):
        blocks.append([x, 1e6 if pin_first and i == 0 else 1., 1])     # mean, weight, count
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    mono = np.concatenate([np.full(c, m) for m, _, c in blocks])
    if len(mono) < 3:
        return mono
    k = np.exp(-.5 * ((t[:, None] - t[None, :]) / sd) ** 2)
    out = (k @ mono) / k.sum(1)
    if pin_first:
        out[0] = mono[0]
    return np.minimum.accumulate(out)


def rank_shape(trait: str, p: dict, path: np.ndarray, mean: np.ndarray, age: np.ndarray, ranks, weight,
               u: np.ndarray | None = None, length: np.ndarray | None = None, at_start: bool | None = None,
               bottom: np.ndarray | None = None) -> np.ndarray:
    """Give a leaf's residual the real distribution for its rank from the top (G25): it keeps its
    smooth path and its standing (a quantile of the model's spread), read off the real residuals
    at its current rank. Real top leaves split between the erect spike and drooping ones; lower
    leaves are tightly drooped. Ranks are smoothed over neighbouring days so a new leaf above
    does not make the posture jump. ``weight`` (per day, 0..1) fades the mapping in."""
    sh = p.get("residual_shape")
    if not sh:
        return path
    from scipy.stats import norm
    q = np.array(sh["quantiles"])
    direct = "value_by_rank" in sh             # the real value distribution by rank (genotype removed)
    by = {int(k): np.array(v) for k, v in sh["value_by_rank" if direct else "by_rank"].items()}
    if u is None:
        sd = np.sqrt(p["tau"] ** 2 + p["s"] ** 2 + p.get("q", 0.) ** 2 * np.maximum(age, 0.))
        u = norm.cdf((path - mean) / np.maximum(sd, 1e-9))
    u = np.clip(u, q[0], q[-1])
    table = direct and length is not None and bool(sh.get("value_table"))
    if table and bottom is not None:     # the top six by rank, lower leaves by place from the bottom (G25)
        ranks = g25.shape_key(ranks, bottom)
        span = (1, g25.TOP + g25.BOTTOM_KEYS)
    else:
        span = (min(by), max(by))
    r = np.convolve(np.pad(np.asarray(ranks, float), 1, mode="edge"), np.ones(3) / 3, mode="valid")
    lo = np.clip(np.floor(r).astype(int), *span)
    hi = np.clip(lo + 1, *span)
    f = np.clip(r - np.floor(r), 0, 1)
    if table:
        # read off the real readings of the same rank and similar length
        logl = np.log(np.maximum(np.asarray(length, float), 1e-3))
        ages = np.asarray(age, float) if np.ndim(age) else np.full(len(u), float(age))
        mapped = np.array([(1 - fi) * table_value(sh, a, li, ui, ag, at_start) + fi * table_value(sh, b, li, ui, ag, at_start)
                           for ui, a, b, fi, li, ag in zip(u, lo, hi, f, logl, ages)])
    else:
        mapped = np.array([(1 - fi) * np.interp(ui, q, by[a]) + fi * np.interp(ui, q, by[b]) for ui, a, b, fi in zip(u, lo, hi, f)])
    if direct:
        # the genotype's own level at each rank (shrunk to the pool by its number of readings), in
        # place of its single offset; this plant's own offset (from its start leaves) on top
        gm = (sh.get("genotype_rank_median") or {}).get(p.get("genotype") or "", {})
        plant_off = p.get("offset", 0.) - p.get("genotype_offset", 0.)
        def level(r):
            r = min(int(r), max(by))          # the genotype's levels are by rank, 7+ together
            if str(r) not in gm:
                return p.get("genotype_offset", 0.)
            med, n = gm[str(r)]
            return n / (n + RANK_SHRINK) * (med - float(np.interp(.5, q, by[r])))
        shift = np.array([(1 - fi) * level(a) + fi * level(b) for a, b, fi in zip(lo, hi, f)])
        value = mapped + shift + plant_off
        if trait in SMOOTH_SD and len(value) > 2:
            t = np.asarray(age, float)
            k = np.exp(-.5 * ((t[:, None] - t[None, :]) / SMOOTH_SD[trait]) ** 2)
            value = (k @ value) / k.sum(1)
        if trait in SETTLE and len(value) > 1 and "temporal" not in ABLATE:
            if np.min(weight) < 1:           # a start leaf: from its measured reading, then only deeper
                return settle((1 - weight) * path[0] + weight * value, np.asarray(age, float), pin_first=True)
            value = settle(value, np.asarray(age, float))
        return (1 - weight) * path + weight * value
    return mean + (1 - weight) * (path - mean) + weight * mapped


def resolve_collisions(xml: Path, near=COLLIDE_MM / 1000, turn=COLLIDE_TURN, rounds=6) -> int:
    """Real leaves do not pass through each other. After meshing, a pair of leaves with blade
    points (away from the stem) closer than ``near`` gets the younger (higher) leaf turned
    ``turn`` deg away from the other, and the plant is meshed again. Returns turns made."""
    from scipy.spatial import cKDTree
    turned = 0
    for _ in range(rounds):
        leaves = g21.leaf_meshes(xml.parent)
        tracks = json.loads((xml.parent / "tracks.json").read_text())
        tree = ET.parse(xml)
        els = list(tree.getroot().iter("leaf"))
        h = np.cumsum([float(e.get("distance")) for e in els])
        by_track = {t: (els[i], h[i]) for i, t in enumerate(tracks)}
        far = {t: v[np.hypot(v[:, 0], v[:, 2]) > BLADE_R] for t, v in leaves.items()}
        ids = [t for t in far if len(far[t]) > 5]
        trees = {t: cKDTree(far[t]) for t in ids}
        moved = set()
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                if a in moved or b in moved:
                    continue
                if (trees[a].query(far[b])[0] < near).sum() >= 3:
                    young, old = (a, b) if by_track[a][1] > by_track[b][1] else (b, a)
                    ey, eo = by_track[young][0], by_track[old][0]
                    d = (float(ey.get("leafAzimuthDeg")) - float(eo.get("leafAzimuthDeg")) + 180) % 360 - 180
                    ey.set("leafAzimuthDeg", f"{(float(ey.get('leafAzimuthDeg')) + (turn if d >= 0 else -turn)) % 360:.8f}")
                    moved.add(young)
        if not moved:
            break
        tree.write(xml)
        g21.mesh_all([xml])
        turned += len(moved)
    return turned


def leaf_plane(azimuths_deg) -> float:
    """The plant's leaf plane (degrees, mod 180): maize leaves alternate on two sides of it."""
    a = np.radians(np.asarray(azimuths_deg, float))
    return float(np.degrees(np.angle(np.mean(np.exp(2j * a))) / 2) % 180)


def open_side(azimuths_deg, plane: float, rng) -> int:
    """+1 or -1: toward which side of the plane (plane + 90 or plane - 90 deg) the two leaf rows
    lean, from the start leaves when they lie on both sides (else at random)."""
    a = np.asarray(azimuths_deg, float)
    sides = np.array([side_of(x, plane) for x in a], int)
    if (sides == 0).any() and (sides == 1).any():
        m0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(a[sides == 0])))))
        m1 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(a[sides == 1])))))
        d = (m1 - 180 - m0 + 180) % 360 - 180          # rows leaning toward plane + 90: d < 0
        if abs(d) > 4:
            return -int(np.sign(d))
    return 1 if rng.random() < .5 else -1


def side_of(azimuth: float, plane: float) -> int:
    """0 or 1: which side of the plane a direction points to."""
    return int(np.round(((azimuth - plane) % 360) / 180)) % 2


def grow(plant: str, genotype: str, params: dict, days: list[float]) -> tuple[list[dict], dict]:
    """L-system frames (the calibration adapter's compact form) at ``days``, from the plant's
    first consolidated scan, tassel off."""
    path, doc, _ = g23.base_descriptor(plant, genotype)
    ev = g23.Evaluator({plant: path})
    frames = ev.grow({plant: (g23.patch(doc, params), days)})[plant]
    ev.close()
    return frames, doc


def node_index(lid: str) -> int:
    """A leaf's node along the axis: the start plant's leaves are t0:leaf:<rank>, the L-system's
    new ones grown:a0:p<phytomer>:leaf (phytomers continue the start plant's ranks)."""
    part = lid.split(":")
    return int(part[2]) if part[0] == "t0" else int(part[2].lstrip("p"))


def hybrid_development(life: dict, days: np.ndarray, genotype: str, start_leaves, dev: dict, rng) -> dict:
    """The hybrid (G26): the L-system decides which leaves are visible each day (>= VISIBLE; the
    start leaves always), the top and lowest visible attachments; G26 places the leaves between
    by the real spacing, and gives every leaf its real-like length (profile by node position,
    growth after it becomes visible). Returns ``life`` restricted to visible days, with heights
    and lengths replaced."""
    from . import g26_development as g26
    visible = {lid: [j for j, L in enumerate(e["L"]) if e["observed"] or L >= VISIBLE] for lid, e in life.items()}
    present, top, bottom = [], [], []
    for k in range(len(days)):
        ids = sorted((life[lid]["h"][life[lid]["k"].index(k)], lid) for lid, js in visible.items()
                     if any(life[lid]["k"][j] == k for j in js))
        present.append([lid for _, lid in ids])
        top.append(ids[-1][0] if ids else 0.)
        bottom.append(ids[0][0] if ids else 0.)
    # node position as G26 measures it: order among the leaves seen during the generated days
    seen = sorted((lid for lid, js in visible.items() if js), key=node_index)
    node = {lid: i / max(len(seen) - 1, 1) for i, lid in enumerate(seen)}
    start_h = np.cumsum([float(el.get("distance")) for el in start_leaves])
    start = {f"t0:leaf:{r}": (float(start_h[r]), float(el.get("leafLength"))) for r, el in enumerate(start_leaves)}
    height, length = g26.develop(dev, genotype, days, present, np.array(top), np.array(bottom), node,
                                 {l: v for l, v in start.items() if l in life}, rng)
    out = {}
    for lid, e in life.items():
        ks = sorted(height.get(lid, {}))
        if not ks:
            continue
        js = [e["k"].index(k) for k in ks]
        out[lid] = {**e, "k": ks, "h": [height[lid][k] for k in ks], "L": [length[lid][k] for k in ks],
                    "dir": [e["dir"][j] for j in js]}
    return out


def below_ground(v: np.ndarray, floor=FLOOR, tip=TIP_SHARE, sink=TIP_SINK) -> bool:
    """Whether a leaf's blade (points beyond BLADE_R from the stem axis) goes into the ground. The
    engine meshes a leaf row by row from base to tip, so the vertex order runs along the leaf; its
    last ``tip`` share may rest on the soil down to ``sink`` below ``floor``, as real tips do (5-10%
    of real blades of the droopier plants dip below the soil line, by up to 3-8 cm)."""
    blade = np.hypot(v[:, 0], v[:, 2]) > BLADE_R
    at_tip = np.arange(len(v)) >= (1 - tip) * len(v)
    return bool((blade & ~at_tip & (v[:, 1] < floor)).any() or (blade & (v[:, 1] < floor - sink)).any())


def rest_on_ground(xml: Path, floor=FLOOR, step=.85, rounds=10, carry: dict | None = None) -> int:
    """A leaf cannot droop through the ground. After meshing, any leaf whose blade dips below
    ``floor`` first has its bend moved toward the tip (droop exponent up to EXP_MAX), then is
    tilted up 4 deg at a time (up to MAX_LIFT), then has its droop scaled by ``step``, and the
    plant is meshed again, until every leaf rests on or above the ground. ``carry`` (track ->
    (tilt, droop, exponent), updated) holds what the leaves resting on the ground had on the day
    before: such a leaf keeps that tilt, droops no deeper and bends no nearer its base, so it does
    not hang folded one day and lie on the soil the next. Returns how many leaves were lifted."""
    carry = {} if carry is None else carry
    lifted, lifted_by = set(), {}
    tracks = json.loads((xml.parent / "tracks.json").read_text())
    if any(t in carry for t in tracks):
        tree = ET.parse(xml)
        for t, el in zip(tracks, tree.getroot().iter("leaf")):
            if t in carry:
                tilt, droop, exponent = carry[t]
                el.set("leafAngle", f"{float(el.get('leafAngle')) + tilt:.8f}")
                el.set("droopiness", f"{max(float(el.get('droopiness')), droop):.8f}")
                el.set("droopExponent", f"{max(float(el.get('droopExponent')), exponent):.8f}")
                lifted_by[t] = tilt
        tree.write(xml)
        g21.mesh_all([xml])
    for _ in range(rounds):
        leaves = g21.leaf_meshes(xml.parent)
        # the blade away from the stem (the sheath at a low leaf's base wraps just below it, as in real meshes)
        low = {t for t, v in leaves.items() if below_ground(v, floor)}
        if not low:
            break
        tree = ET.parse(xml)
        for t, el in zip(tracks, tree.getroot().iter("leaf")):
            if t in low:
                # lift the whole leaf first (keeps its curve), then straighten: cutting droop alone
                # turned CML247's long drooping leaves straight (58 leaf-days)
                lift = lifted_by.get(t, 0.)
                if float(el.get("droopExponent")) < EXP_MAX:
                    # bend toward the tip first: a leaf bent at its base folds into the soil, where the
                    # same droop toward the tip arches over it (real bottom leaves: flat base, deep droop)
                    el.set("droopExponent", f"{min(float(el.get('droopExponent')) + EXP_STEP, EXP_MAX):.8f}")
                elif lift < MAX_LIFT:
                    el.set("leafAngle", f"{float(el.get('leafAngle')) + 4:.8f}")
                    lifted_by[t] = lift + 4
                else:
                    el.set("droopiness", f"{float(el.get('droopiness')) * step:.8f}")
        tree.write(xml)
        g21.mesh_all([xml])
        lifted |= low
    final = {t: (float(el.get("droopiness")), float(el.get("droopExponent")))
             for t, el in zip(tracks, ET.parse(xml).getroot().iter("leaf"))}
    for t in lifted | (set(carry) & set(tracks)):
        carry[t] = (lifted_by.get(t, 0.), *final[t])
    return len(lifted)


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path,
             tp: dict | None = None, dev: dict | None = None, posture: Path = POSTURE) -> list[Path]:
    """``posture``: the G25 model file (``tp`` defaults to its parameters for the genotype)."""
    tp = tp or time_params(posture, genotype=None if "genotype" in ABLATE else genotype)
    rng = np.random.default_rng(seed)
    frames, doc = grow(plant, genotype, params, days)
    first = g23.plant_scans(plant)[0][1]
    start_xml = ET.parse(first / "plant.xml")
    start_leaves = list(start_xml.getroot().iter("leaf"))
    days = np.asarray(days, float)
    # every leaf the L-system ever shows, by id: when it is present, where and how long
    life: dict[str, dict] = {}
    n_start = sum(o["kind"] == "leaf" for o in doc["axiom"]["organs"])
    for k, f in enumerate(frames):
        for lf in f["leaves"]:
            if g23.dropped(lf, f["day"], params, n_start):      # the start plant's first leaves are lost early
                continue
            e = life.setdefault(lf["id"], {"k": [], "h": [], "L": [], "dir": [], "observed": lf["observed"],
                                           "birth": lf["birth_gdd"] / 10.})
            c = np.array(lf["curve"])
            v = c[min(3, len(c) - 1)] - c[0]
            e["k"].append(k)
            e["h"].append(lf["attachment"][1])
            e["L"].append(lf["length"])
            e["dir"].append(float(np.degrees(np.arctan2(v[2], v[0])) % 360))
    if dev is not None:
        life = hybrid_development(life, days, genotype, start_leaves, dev, rng)
    top = max(max(e["h"]) for e in life.values())
    # rank from the top among the leaves a scan would see (>= VISIBLE); smaller ones are in the whorl (rank 1)
    for k in range(len(frames)):
        vis = sorted((e["h"][e["k"].index(k)], lid) for lid, e in life.items()
                     if k in e["k"] and e["L"][e["k"].index(k)] >= VISIBLE)
        rank = {lid: r for r, (_, lid) in enumerate(reversed(vis), 1)}
        for lid, e in life.items():
            if k in e["k"]:
                e.setdefault("rank", []).append(rank.get(lid, 1))
        present = sorted((e["h"][e["k"].index(k)], lid) for lid, e in life.items() if k in e["k"])
        for b, (_, lid) in enumerate(present, 1):
            life[lid].setdefault("bottom", []).append(b)
    # phyllotaxis: the start plant's plane; each new leaf on the side opposite the leaf below it,
    # spread around its side's direction as much as on the genotype's real plant. The two rows are
    # not opposite: both lean toward one open side (real 149-164 deg apart), and most leaves' side
    # bend takes the tip further toward it. The plane itself turns only a little over the season.
    geno = {} if "genotype" in ABLATE else (dev or {}).get("genotypes", {}).get(genotype, {})
    plane_sd = geno.get("side_sd_deg", geno.get("plane_sd_deg", PLANE_SD))
    lean = (180. - geno.get("side_gap_deg", SIDE_GAP)) / 2 if "arrangement" not in ABLATE else 0.
    toward = geno.get("bend_toward", BEND_TOWARD) if "arrangement" not in ABLATE else .5
    if "azimuth_drift_deg" in geno:          # and a leaf's direction drifts as much as on that plant
        f = float(np.clip(geno["azimuth_drift_deg"] / AZIMUTH_DRIFT_REF, .3, 1.))   # never more than pooled
        tp["azimuth"] = {**tp["azimuth"], "s": tp["azimuth"]["s"] * f, "q": tp["azimuth"].get("q", 0.) * f}
    plane = leaf_plane([float(el.get("leafAzimuthDeg")) for el in start_leaves])
    placed = [(float(np.cumsum([float(el.get("distance")) for el in start_leaves])[i]), float(el.get("leafAzimuthDeg")))
              for i, el in enumerate(start_leaves)]
    # a start leaf too short to measure reliably (< VISIBLE on day 0) keeps no measured direction:
    # it is placed on the plane like a new leaf (F196-1: one at 164 deg, 60 deg off, all season)
    unsure = {f"t0:leaf:{r}" for r, el in enumerate(start_leaves) if float(el.get("leafLength")) < VISIBLE}
    placed = [(h, a) for (h, a), r in zip(placed, range(len(placed))) if f"t0:leaf:{r}" not in unsure]
    if len(placed) >= 2:                     # the plane from the reliably measured start leaves only
        plane = leaf_plane([a for _, a in placed])
    opening = open_side([a for _, a in placed], plane, rng)
    new_leaves = sorted((l for l in life if not life[l]["observed"] or l in unsure),
                        key=lambda l: (life[l]["birth"] if not life[l]["observed"] else -1, life[l]["h"][0]))
    plane_step = geno.get("plane_turn_deg", PLANE_TURN) / np.sqrt(max(len(new_leaves), 1))   # a random walk
    for lid in new_leaves:
        e = life[lid]
        below = [a for h, a in placed if h <= e["h"][0] + 1e-9]
        side = 1 - side_of(below[-1] if below else plane, plane) if below else 0
        plane = (plane + rng.normal(0, plane_step)) % 180     # the plane turns slowly over the season
        to_open = opening if side == 0 else -opening           # which way round this row leans
        e["centre"] = (plane + 180 * side + to_open * lean + rng.normal(0, plane_sd)) % 360
        # + side bend turns the tip toward smaller azimuths
        e["bend_sign"] = -to_open if rng.random() < toward else to_open
        placed = sorted(placed + [(e["h"][0], e["centre"])])
    # posture per leaf over its life. Age counts from the length at which real leaves are first
    # seen. The plant's own character: the start leaves' mean residual, shrunk by how much real
    # plants differ against how much leaves differ within a plant. Neighbours alike: a new leaf
    # starts correlated (G25 rho) with the leaf below it on its first day.
    for lid, e in life.items():
        idx = np.array(e["k"])
        d = days[idx]
        # the age clock starts when the leaf is first visible, as on the real tracks (first sighting);
        # with G26's lengths a top leaf stays under 40 cm, so a length threshold left it at age 0
        seen = d[0] if dev is not None else next((days[k] for k, L in zip(e["k"], e["L"]) if L >= FIRST_SEEN), d[-1])
        e["age"] = np.maximum(d - (0. if e["observed"] else seen), 0.)
        e["X"] = basis(e["age"], float(np.median(e["h"])) / top, e["observed"], np.array(e["rank"]), d, np.array(e["L"]))
    start_reading = {}
    for lid, e in life.items():
        rank = int(lid.split(":")[-1]) if e["observed"] else None
        if rank is not None and rank < len(start_leaves) and e["k"][0] == 0:
            el = start_leaves[rank]
            start_reading[lid] = {t: (np.log(float(el.get(t))) if t in LOG else float(el.get(t))) for t in POSE if t != "azimuth"}
    for trait in POSE:
        p, a = tp[trait], tp[trait].get("along_stem")
        if trait == "azimuth" or not a or not start_reading:
            continue
        # only the start leaves measured reliably (>= VISIBLE): tiny ones misled the plant's style
        r = [start_reading[l][trait] - mean_of(trait, p, life[l]["X"][:1])[0] for l in start_reading if l not in unsure]
        if not r:
            continue
        n, w2, b2 = len(r), a["leaf_sd"] ** 2, a["plant_sd"] ** 2
        tp[trait] = {**p, "offset": p.get("offset", 0.) + n * b2 / (n * b2 + w2) * float(np.mean(r))}
    order = [l for l in life if life[l]["observed"]] + sorted((l for l in life if not life[l]["observed"]),
                                                              key=lambda l: life[l]["birth"])
    for lid in order:
        e = life[lid]
        d = days[np.array(e["k"])]
        e["pose"], e["resid"] = {}, {}
        k0 = e["k"][0]
        below = [(life[o]["h"][life[o]["k"].index(k0)], o) for o in life
                 if o != lid and "resid" in life[o] and k0 in life[o]["k"] and life[o]["h"][life[o]["k"].index(k0)] <= e["h"][0]]
        below = max(below)[1] if below else None
        for trait in POSE:
            p = tp[trait]
            mean = mean_of(trait, p, e["X"])
            if lid in start_reading and trait != "azimuth" and not (lid in unsure and trait in SHAPED):
                # (a start leaf too short to measure keeps no measured shape either: B65-1's and DK8-1's
                # seedling leaves, read nearly flat, became the plant's straightest and stayed straight)
                path = pose_path(trait, p, d, e["X"], rng, start_reading[lid][trait])
            elif lid in start_reading and lid not in unsure:
                path = pose_path(trait, p, d, e["X"], rng, 0.)
            elif trait != "azimuth" and below is not None and p.get("along_stem") and not (
                    trait == "sideBend" and "bend_sign" in e):     # (sideBend's -0.2 is the rows' alternation)
                rho = p["along_stem"]["rho"]
                stat = p["tau"] ** 2 + p["s"] ** 2
                rb = life[below]["resid"][trait][life[below]["k"].index(k0)]
                r0 = rho * rb + rng.normal(0, np.sqrt(max(1 - rho ** 2, 0) * stat))
                path = pose_path(trait, p, d, e["X"], rng, mean[0] + r0, start_noise=1e-8)
            else:
                path = pose_path(trait, p, d, e["X"], rng)
            if trait == "sideBend" and "bend_sign" in e and lid not in start_reading and np.sign(np.median(path)) != e["bend_sign"]:
                path = -path                 # the bend goes the way its row leans (or, less often, back)
            e["resid"][trait] = path - mean
            if trait in SHAPED:          # mapped below, once every leaf's standing in the plant is known
                sd = np.sqrt(p["tau"] ** 2 + p["s"] ** 2 + p.get("q", 0.) ** 2 * np.maximum(e["age"], 0.))
                e.setdefault("z", {})[trait] = (path - mean) / np.maximum(sd, 1e-9)
                e.setdefault("mean", {})[trait] = mean
            if trait == "azimuth":
                centre = (float(start_leaves[int(lid.split(":")[-1])].get("leafAzimuthDeg"))
                          if lid in start_reading and lid not in unsure else e["centre"])
                path = (centre + path) % 360
            elif trait in LOG:
                path = np.exp(path)
            e["pose"][trait] = path
    # the real per-rank distribution of droop and angle (G25). A leaf's standing is its rank among all
    # of this plant's leaf-days, so the plant's set of standings is even: the start leaves' large
    # residuals (young leaves droop ~50 deg less than the model's mean) no longer push every leaf
    # of the plant toward less droop. The plant's level comes from its genotype and its own offset.
    # Read off the real readings of the same rank and length. The droop exponent's standing leans
    # on the droop's as in real leaves (G25: +0.16 within rank and length).
    from scipy.stats import norm
    rho = droop_exponent_rho(posture)
    def shape_leaf(lid, e, trait, u, d):
        e.setdefault("u", {})[trait] = u
        if trait == "droopExponent" and "droopiness" in e["u"]:
            u = norm.cdf(rho * norm.ppf(e["u"]["droopiness"]) + np.sqrt(1 - rho ** 2) * norm.ppf(u))
        # a start leaf fades from its measured reading only when that reading is trustworthy: not too
        # short to measure (F196-1's 17 cm seedling leaf, read at -270 deg, stayed looped all season)
        # and not the whorl misfit G25 leaves out (droop past -180 deg)
        trusted = lid in start_reading and lid not in unsure and not (
            trait == "droopiness" and start_reading[lid]["droopiness"] < WHORL_DROOP)
        w = np.clip((d - d[0]) / 5., 0, 1) if trusted else np.ones(len(d))
        e["pose"][trait] = rank_shape(trait, tp[trait], e["pose"][trait], e["mean"][trait], e["age"], e["rank"], w, u,
                                      length=np.array(e["L"]), at_start=bool(e["observed"]), bottom=np.array(e["bottom"]))

    for trait in SHAPED:
        allz = np.concatenate([e["z"][trait] for e in life.values() if "z" in e])
        srt = np.sort(allz)
        z_life: dict[str, float] = {}
        for lid, e in life.items():
            if "z" not in e:
                continue
            d = days[np.array(e["k"])]
            u = (np.searchsorted(srt, e["z"][trait], side="left") + .5) / len(srt)
            if trait in LIFE_STANDING and "temporal" not in ABLATE:
                z_life[lid] = float(np.mean(norm.ppf(np.clip(u, .01, .99))))
            else:
                shape_leaf(lid, e, trait, u, d)
        # one standing for the leaf's life, so its droop follows the real deepening with age and never
        # flickers (day to day the exponent went 1.45 -> 0.44 -> 0.30). Its spread is that of a real leaf's
        # standing averaged over its visible life, not of single readings, which add wander over ~5 days
        # and reconstruction noise (corr 0.75 / 0.41 / 0.31 one, seven and fourteen scans apart): with the
        # full spread a leaf drawn deep stayed rolled up all season. The leaf's rank among the plant's
        # leaves, as a normal score, times LIFE_SD.
        order = sorted(z_life, key=z_life.get)
        for i, lid in enumerate(order):
            e = life[lid]
            d = days[np.array(e["k"])]
            shape_leaf(lid, e, trait, np.full(len(d), norm.cdf(LIFE_SD * norm.ppf((i + .5) / len(order)))), d)
    # above the lowest leaf, a tip does not curl back past vertical: angle + droop >= CURL_LIMIT (real
    # tips curl back > 30 deg once below about -135; real leaves do so on the lowest leaf, 13% of readings,
    # but rarely above it; generated, the droopiest genotypes' lower-middle leaves rolled up for weeks)
    for e in life.values():
        if "pose" in e:
            above = np.array(e["bottom"]) > 1
            floor_ = CURL_LIMIT - e["pose"]["leafAngle"]
            e["pose"]["droopiness"] = np.where(above, np.maximum(e["pose"]["droopiness"], floor_), e["pose"]["droopiness"])
    # one descriptor per day; generated leaves are numbered in order of appearance
    ids = {lid: i for i, lid in enumerate(sorted(life, key=lambda l: (life[l]["k"][0], life[l]["h"][0])))}
    written = []
    for k, f in enumerate(frames):
        rows = []
        for lid, e in life.items():
            if k not in e["k"]:
                continue
            j = e["k"].index(k)
            values = {"height": e["h"][j], "leafLength": e["L"][j], **{t: float(e["pose"][t][j]) for t in POSE}}
            near = min(start_leaves, key=lambda el: abs(float(el.get("leafLength")) - values["leafLength"]))
            rows.append((values["height"], copy.deepcopy(near), values, ids[lid]))
        rows.sort(key=lambda r: r[0])
        tree = copy.deepcopy(start_xml)
        tiller = tree.getroot().find("Tiller")
        leaves_el = tiller.find("leaves")
        for el in list(leaves_el):
            leaves_el.remove(el)
        prev = 0.
        for i, (h, el, v, _) in enumerate(rows):
            el.set("id", str(i))
            el.set("distance", f"{max(h - prev, 0.):.8f}")
            prev = max(h, prev)
            el.set("leafAzimuthDeg", f"{v['azimuth'] % 360:.8f}")
            for name in ("leafLength", "leafWidth", "leafAngle", "droopiness", "droopExponent", "sideBend"):
                el.set(name, f"{v[name]:.8f}")
            # edge waviness: a fixed ~1.2 cm on every leaf looks far too wavy on a narrow young leaf;
            # it scales with the blade's width, and the youngest leaves (still unrolling) are flatter
            rank = len(rows) - i
            wave = WAVE_AMP * min(max(v["leafWidth"] / WAVE_WIDTH, .2), 1.) * (YOUNG_WAVE if rank <= 3 else 1.)
            for side in "LR":
                el.set(f"wave{side}Amp", f"{wave:.8f}")
            leaves_el.append(el)
        leaves_el.set("number", str(len(rows)))
        g21.restem(tiller, [r[0] for r in rows])
        # the stem thickens as the plant grows (PhenoFrame does not fit it; the start plant's stem
        # stayed 2.4 cm at the base and 0.8 cm at the top all season)
        radius = stem_radius(max((r[0] for r in rows), default=0.))
        tiller.set("radius", f"{radius:.8f}")
        tiller.set("stemShrink", f"{STEM_TAPER * radius:.8f}")
        folder = out / f"day_{days[k]:05.1f}"
        folder.mkdir(parents=True, exist_ok=True)
        tree.write(folder / "plant.xml")
        (folder / "tracks.json").write_text(json.dumps([r[3] for r in rows]))   # leaf_i -> generated leaf
        written.append(folder / "plant.xml")
    g21.mesh_all(written)
    resting: dict = {}
    for xml in written:
        rest_on_ground(xml, carry=resting)
        resolve_collisions(xml)
    (out / "generation.json").write_text(json.dumps({"plant": plant, "genotype": genotype, "seed": seed,
                                                     "days": days.tolist(), "params": params}, indent=1))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, help="a G23 fit (default: the delivered profile)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lsystem-only", action="store_true", help="heights and lengths from the L-system (no G26)")
    ap.add_argument("--ablate", nargs="*", default=[], choices=["genotype", "length", "age", "arrangement", "temporal"])
    ap.add_argument("--span", type=float, help="grow over this many days, one descriptor a day (default: the plant's own scan days)")
    ap.add_argument("--posture", type=Path, default=POSTURE, help="G25 model")
    ap.add_argument("--development", type=Path, default=DEVELOPMENT, help="G26 model")
    a = ap.parse_args()
    ABLATE.update(a.ablate)
    params = json.loads(a.params.read_text())["parameters"] if a.params else \
        json.loads((g23.PROFILES / f"{a.genotype}.profile.json").read_text())["parameters"]
    days = [d for d, _ in g23.plant_scans(a.plant)] if a.span is None else [float(d) for d in range(int(a.span) + 1)]
    out = a.out or OUT / f"{a.plant}_seed{a.seed}"
    dev = json.loads(a.development.read_text()) if a.development.exists() and not a.lsystem_only else None
    xmls = generate(a.plant, a.genotype, params, days, a.seed, out, dev=dev, posture=a.posture)
    print(f"{len(xmls)} days -> {out}")


if __name__ == "__main__":
    main()
