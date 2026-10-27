"""G70: the arc engine's leaf centreline in its own plane, and its native parameters fitted to a leaf's side profile
from the photos (scripts/g70_photo_leaf.py).

The centreline, transcribed from procmaize_arc/Maize.cpp (generateLeafSplines, computeDroppedLeafDirection): the
blade is SP - 1 equal segments; segment i heads toward the elevation
    e(t) = leafAngle + droopiness * t ** droopExponent             (t = i / (SP - 1); degrees above horizontal)
held at -hangLimit at the lowest, eased past hangFrom to -hangLimit over hangBlend of the blade (smoothstep), and a
break past breakPos heads -breakAngle (never lifting the blade with breakNoLift); each segment's direction is the
normalised mean of the one before and that target (the first takes its target at once). x = outward, z = up, from
where the blade leaves the collar (the sheath's few mm are left out).
"""
import numpy as np
from scipy.optimize import least_squares

SP = 60
HANG_LIMIT = 90.
# fitted: leafAngle, droopiness, droopExponent, hangFrom, hangBlend, and the length as a share of the profile's path
# length (a traced pixel path is lengthened by its jitter)
LO = np.array([-10., -400., .4, .15, .05, .8])
HI = np.array([90., 0., 3., 1., .85, 1.1])
SCALE = np.array([10., 50., .5, .2, .2, .05])
STARTS = [(50., -120., 1.5, 1., .3), (60., -60., 1., .5, .3), (40., -200., 2., .7, .2), (70., -30., 1., .3, .5),
          (30., -100., .8, .6, .4),
          (55., -150., 1.2, 1., .3), (45., -90., 2., .55, .35), (80., -60., .6, .5, .5), (20., -40., 1., .8, .2)]


def heading(t: np.ndarray, angle: float, droop: float, ex: float, hang_from: float = 1., hang_blend: float = 0.,
            hang_limit: float = HANG_LIMIT, break_pos: float = 1., break_angle: float = 0., no_lift: bool = True) -> np.ndarray:
    e = angle + droop * np.power(t, ex)
    lo = -hang_limit
    if hang_limit:
        e = np.maximum(e, lo)
        past = t >= hang_from
        if hang_blend > 0:
            s = np.clip((t - hang_from) / hang_blend, 0., 1.)
            s = s * s * (3. - 2. * s)
            e = np.where(past, e + (lo - e) * s, e)
        else:
            e = np.where(past, lo, e)
    if break_angle and break_pos < 1.:
        b = np.minimum(-break_angle, e) if no_lift else np.full_like(e, -break_angle)
        e = np.where(t >= break_pos, b, e)
    return e


def centreline(length: float, angle: float, droop: float, ex: float, hang_from: float = 1., hang_blend: float = 0.,
               sp: int = SP, **kw) -> np.ndarray:
    """(sp, 2) points: x outward, z up (units of LENGTH)."""
    t = np.arange(1, sp) / (sp - 1)
    e = np.radians(heading(t, angle, droop, ex, hang_from, hang_blend, **kw))
    target = np.stack([np.cos(e), np.sin(e)], 1)
    d = np.empty_like(target)
    d[0] = target[0]
    for i in range(1, len(t)):
        v = .5 * (d[i - 1] + target[i])
        d[i] = v / (np.linalg.norm(v) + 1e-12)
    seg = length / (sp - 1)
    return np.vstack([[0., 0.], np.cumsum(d * seg, 0)])


def by_arc(p: np.ndarray, n: int) -> np.ndarray:
    d = np.r_[0., np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.linspace(0., d[-1], n)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1)


def fit(profile: np.ndarray, n: int = 40) -> dict:
    """Native parameters whose centreline (and length) best matches PROFILE ((k, 2), x outward,
    z up, from the stem) point for point at equal arc fractions. Returns the parameters, the length and the rms
    error (profile units)."""
    target = by_arc(np.asarray(profile, float), n)
    length = float(np.sum(np.hypot(*np.diff(profile, axis=0).T)))

    def res(q: np.ndarray) -> np.ndarray:
        return (by_arc(centreline(length * q[5], *q[:5]), n) - target).ravel()

    best = None
    for q0 in STARTS:
        r = least_squares(res, np.clip(list(q0) + [.95], LO, HI), bounds=(LO, HI), x_scale=SCALE, diff_step=1e-4)
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    return {"leafLength": length * float(q[5]), "leafAngle": float(q[0]), "droopiness": float(q[1]), "droopExponent": float(q[2]),
            "hangFrom": float(q[3]), "hangBlend": float(q[4]), "rms": float(np.sqrt(np.mean(best.fun ** 2)))}
