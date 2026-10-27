"""G18: the chain over time -- how a tracked leaf's traits move from scan to scan.

Each trait of a tracked leaf is modelled as

    y(t) = mu(age, position) + u + z(t) + w(t) + e

- ``mu`` is a mean curve shared by all leaves: a linear spline in the leaf's age (days
  since its track was first seen), plus its relative position on the stem, plus a
  flag for leaves already present at the first scan (whose age is unknown).
- ``u ~ N(0, tau^2)`` is the leaf's own lasting level (a long leaf stays long).
- ``z`` is an Ornstein-Uhlenbeck process, the continuous-time AR(1) and so a Markov
  chain over time: z(t + d) = rho(d) z(t) + fresh noise, with rho(d) = exp(-d / ell)
  and stationary SD ``s``. It is the over-time counterpart of the along-stem chain (G16).
- ``w`` is a random walk started when the leaf is first seen (variance q^2 per day), for
  traits that drift rather than return to a level (a leaf turning, say). Its fitted q is
  zero when a trait does not drift.
- ``e ~ N(0, sigma^2)`` is the reconstruction's measurement noise. It is fitted, not
  fixed, so it can be checked against the tracker's repeatability estimate (G17).

One leaf's readings are jointly Gaussian with covariance
tau^2 + s^2 exp(-|dt| / ell) + q^2 min(age, age') + sigma^2 [same scan], so the fit is exact maximum
likelihood per track, and forecasting or sampling a leaf's future given its past is
Gaussian conditioning. The reconstruction's noise is heavy-tailed (G17: about 10% of
readings beyond three robust SDs), so the measurement noise is Student-t (``NU`` degrees of
freedom), fitted by EM: each reading gets a weight from how far it sits from what the
leaf's other readings imply. Readings beyond ``OUTLIER`` robust SDs from their track's
running median (mostly tracking slips) are set aside first; their share is reported.

Azimuth is handled on its own: each track is centred on its circular mean, so only
z and e are fitted (the leaf's level is its direction).

Evaluation: leave one plant out. Parameters are fitted on the other plants; on the
held-out plant each long track's first 60% (by time) is the history, and its later
readings are forecast. Baselines: the last reading carried forward, the mean of the
history, and the mean curve alone. Errors are reported by forecast horizon, and the
model's predictive intervals are checked for coverage (a generator must be calibrated,
not only close on average).

usage:
    python -m phenoparse.g18_time_model            # all plants whose sequences are complete
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .g17_leaf_tracker import RECON, angdiff, plant_scans, track_with_noise_estimate

TRAITS = {                     # name -> transform of the descriptor value
    "height": lambda v: v,
    "leafLength": np.log,
    "leafWidth": np.log,
    "leafAngle": lambda v: v,
    "droopiness": lambda v: v,
    "droopExponent": lambda v: v,
    "sideBend": lambda v: v,
    "azimuth": lambda v: v,
}
UNITS = {"height": "m", "leafLength": "log", "leafWidth": "log", "leafAngle": "deg", "droopiness": "deg",
         "droopExponent": "", "sideBend": "deg", "azimuth": "deg"}
KNOTS = (0., 3., 7., 14., 28., 50.)
OUTLIER = 4.
MIN_OBS = 6
NU = 4.                        # degrees of freedom of the Student-t measurement noise


@dataclass
class Leaf:
    plant: str
    track: int
    day: np.ndarray            # scan days
    age: np.ndarray            # days since first seen
    position: float            # median attachment height / the plant's tallest attachment
    at_start: bool             # present at the plant's first scan
    y: dict                    # trait -> transformed readings
    top_rank: np.ndarray | None = None   # rank from the top on each reading's day (1 = topmost), if known


def complete_plants() -> list[str]:
    from .r74_real_comparison import REAL_ROOT
    from .realdata import sessions
    by_plant: dict[str, list] = {}
    for s in sessions(REAL_ROOT):
        by_plant.setdefault(s.plant, []).append((RECON / s.path.name / "plant.xml").exists())
    return sorted(p for p, done in by_plant.items() if all(done))


def track_rows(plant: str) -> list[dict]:
    """Tracker rows for a plant: cached in reports/g17_tracks_<plant>.json."""
    path = Path(f"reports/g17_tracks_{plant}.json")
    if path.exists():
        return json.loads(path.read_text())["rows"]
    from .g17_leaf_tracker import TRAITS as LEAF_TRAITS, consistency
    scans = plant_scans(plant)
    yaws, labels, noise, reports = track_with_noise_estimate(scans)
    rows = [{"scan": sc.name, "day": round(sc.day, 3), "yaw": yaw, "track": int(t), "height": float(sc.height[i]),
             "azimuth": float((sc.azimuth[i] - yaw) % 360), **{k: float(sc.traits[k][i]) for k in LEAF_TRAITS}}
            for sc, yaw, lab in zip(scans, yaws, labels) for i, t in enumerate(lab)]
    path.write_text(json.dumps({"consistency": consistency(scans, labels), "matching_noise": vars(noise),
                                "noise_estimate": reports[-1],
                                "yaw_deg_per_day": (yaws[-1] - yaws[0]) / max(scans[-1].day - scans[0].day, 1e-9),
                                "rows": rows}, indent=1))
    return rows


def leaves_of(plant: str) -> list[Leaf]:
    rows = track_rows(plant)
    top = max(r["height"] for r in rows)
    first_day = min(r["day"] for r in rows)
    by_track: dict[int, list] = {}
    for r in rows:
        by_track.setdefault(r["track"], []).append(r)
    out = []
    for t, rs in by_track.items():
        if len(rs) < MIN_OBS:
            continue
        rs.sort(key=lambda r: r["day"])
        day = np.array([r["day"] for r in rs])
        y = {k: np.asarray(f(np.array([r[k] for r in rs], float)), float) for k, f in TRAITS.items()}
        out.append(Leaf(plant, t, day, day - day[0], float(np.median(y["height"])) / top,
                        bool(day[0] <= first_day + 1e-6), y))
    return out


def design(leaf: Leaf) -> np.ndarray:
    """Mean-curve basis: linear spline in age (hinges at the knots), position, at-start flag."""
    a = leaf.age[:, None]
    hinges = np.maximum(a - np.array(KNOTS[1:])[None], 0)
    n = len(leaf.age)
    return np.column_stack([np.ones(n), a, hinges, np.full(n, leaf.position), np.full(n, float(leaf.at_start))])


def keep_mask(leaf: Leaf, trait: str) -> np.ndarray:
    """Set aside readings far from the track's running median (window of 5)."""
    y = leaf.y[trait]
    if trait == "azimuth":
        y = centred_azimuth(leaf)
    med = np.array([np.median(y[max(0, k - 2):k + 3]) for k in range(len(y))])
    r = y - med
    sd = 1.4826 * np.median(np.abs(r)) + 1e-9
    return np.abs(r) <= OUTLIER * sd


def centred_azimuth(leaf: Leaf) -> np.ndarray:
    a = leaf.y["azimuth"]
    centre = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(a)))))
    return angdiff(a, centre)


def residuals(leaves: list[Leaf], trait: str, beta=None, design_fn=None):
    """(day, residual) per leaf after the mean curve (fitted by least squares if not given)."""
    if trait == "azimuth":
        out = []
        for lf in leaves:
            m = keep_mask(lf, trait)
            out.append((lf.day[m], centred_azimuth(lf)[m]))
        return out, None
    X, Y, parts = [], [], []
    for lf in leaves:
        m = keep_mask(lf, trait) & np.isfinite(lf.y[trait])
        X.append((design_fn or design)(lf)[m])
        Y.append(lf.y[trait][m])
        parts.append(m)
    if beta is None:
        beta = np.linalg.lstsq(np.vstack(X), np.concatenate(Y), rcond=None)[0]
    out = [(lf.day[m], y - x @ beta) for lf, m, x, y in zip(leaves, parts, X, Y)]
    return out, beta


def cov(day, tau, s, ell, sigma, q=0., start=None, w=None):
    """Covariance of one leaf's readings. ``start`` is the day the random walk starts; ``w``
    are the readings' noise weights (Student-t noise: a wild reading gets a small weight)."""
    d = np.abs(day[:, None] - day[None])
    age = day - (day[0] if start is None else start)
    noise = sigma ** 2 / (np.ones(len(day)) if w is None else w)
    return tau ** 2 + s ** 2 * np.exp(-d / ell) + q ** 2 * np.minimum(age[:, None], age[None]) + np.diag(noise)


def unpack(theta, with_tau):
    tau = float(np.exp(theta[0])) if with_tau else 0.
    s, ell, sigma, q = (float(x) for x in np.exp(theta[1:]))
    return {"tau": tau, "s": s, "ell": ell, "sigma": sigma, "q": q}


def negloglik(theta, series, with_tau, weights):
    p = unpack(theta, with_tau)
    total = 0.
    for (day, r), w in zip(series, weights):
        if len(r) < 2:
            continue
        c = cov(day, p["tau"], p["s"], p["ell"], p["sigma"], p["q"], w=w)
        try:
            L = np.linalg.cholesky(c)
        except np.linalg.LinAlgError:
            return 1e12
        z = np.linalg.solve(L, r)
        total += .5 * (z @ z) + np.log(np.diag(L)).sum() + .5 * len(r) * np.log(2 * np.pi)
    return total


def noise_weights(day, r, p: dict, nu, w=None, start=None):
    """E-step of Student-t noise: each reading's weight from its expected squared noise given
    the leaf's other readings."""
    signal = cov(day, p["tau"], p["s"], p["ell"], 0., p["q"], start=start)
    total = cov(day, p["tau"], p["s"], p["ell"], p["sigma"], p["q"], start=start, w=w)
    k = np.linalg.solve(total, signal).T                    # signal @ total^-1
    e = r - k @ r
    post_var = np.diag(signal - k @ signal)
    return (nu + 1) / (nu + (e ** 2 + post_var) / p["sigma"] ** 2)


def fit_trait(leaves: list[Leaf], trait: str, nu: float | None = NU, rounds=4, design_fn=None) -> dict:
    """Maximum likelihood with Gaussian noise (``nu=None``) or Student-t noise with ``nu``
    degrees of freedom, fitted by EM: alternate the readings' weights and the parameters."""
    series, beta = residuals(leaves, trait, design_fn=design_fn)
    allr = np.concatenate([r for _, r in series])
    v = float(np.var(allr)) + 1e-12
    with_tau = trait != "azimuth"
    weights = [None] * len(series)
    best = None
    for _ in range(rounds if nu else 1):
        if best is not None:
            starts = [best.x]
        else:
            starts = [np.log([np.sqrt(v / 3), np.sqrt(v / 3), ell0, np.sqrt(v / 3), q0 * np.sqrt(v)])
                      for ell0, q0 in ((2., 1e-3), (10., 1e-3), (40., 1e-3), (10., .1))]
        best = None
        for x0 in starts:
            res = minimize(negloglik, x0, args=(series, with_tau, weights), method="Nelder-Mead",
                           options={"maxiter": 6000, "xatol": 1e-4, "fatol": 1e-6})
            if best is None or res.fun < best.fun:
                best = res
        if nu:
            p = unpack(best.x, with_tau)
            weights = [noise_weights(day, r, p, nu, w) for (day, r), w in zip(series, weights)]
    p = unpack(best.x, with_tau)
    p["ell"] = float(min(p["ell"], 1e4))
    n_kept = sum(len(r) for _, r in series)
    n_all = sum(np.isfinite(lf.y[trait]).sum() for lf in leaves)
    wall = np.concatenate(weights) if nu else np.ones(1)
    return {"beta": None if beta is None else beta.tolist(), **p, "nu": nu, "rho_1day": float(np.exp(-1 / p["ell"])),
            "loglik": float(-best.fun), "set_aside": 1 - n_kept / max(n_all, 1),
            "downweighted": float(np.mean(wall < .5)), "leaves": len(leaves), "readings": int(n_kept)}


def history_weights(day_h, r_h, p: dict, rounds=4):
    w = None
    if p.get("nu"):
        for _ in range(rounds):
            w = noise_weights(day_h, r_h, p, p["nu"], w)
    return w


def condition(day_h, r_h, day_f, p: dict):
    """Mean and covariance of the noise-free future given the history's readings (Gaussian
    conditioning, with the history weighted by the Student-t E-step)."""
    w = history_weights(day_h, r_h, p)
    full = np.concatenate([day_h, day_f])
    c = cov(full, p["tau"], p["s"], p["ell"], 0., p.get("q", 0.), start=day_h[0])
    n = len(day_h)
    obs = c[:n, :n] + np.diag(p["sigma"] ** 2 / (np.ones(n) if w is None else w))
    k = c[n:, :n]
    return k @ np.linalg.solve(obs, r_h), c[n:, n:] - k @ np.linalg.solve(obs, k.T)


def forecast(day_h, r_h, day_f, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Forecast mean of the future residuals and the SD of the noise-free trait."""
    mean, var = condition(day_h, r_h, day_f, p)
    return mean, np.sqrt(np.maximum(np.diag(var), 1e-12))


def sample_future(day_h, r_h, day_f, p: dict, rng) -> np.ndarray:
    """One draw of the leaf's future (noise-free trait, residual scale) given its past readings:
    the generator's over-time step."""
    mean, var = condition(day_h, r_h, day_f, p)
    return rng.multivariate_normal(mean, var + 1e-12 * np.eye(len(day_f)))


def interval_rank(err, sd_signal, p: dict, draws=4000, seed=0):
    """Where each forecast error falls in the predictive distribution of a reading (signal
    plus Gaussian or Student-t noise): the share of predictive draws closer to zero."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(p["nu"], draws) if p.get("nu") else rng.standard_normal(draws)
    sig = rng.standard_normal(draws)
    return np.array([np.mean(np.abs(sd * sig + p["sigma"] * noise) < abs(e)) for e, sd in zip(err, sd_signal)])


def evaluate(by_plant: dict[str, list[Leaf]], trait: str, history=.6, min_obs=10, nu: float | None = NU) -> dict:
    """Leave one plant out; forecast each long track's later readings from its first 60%."""
    err = {"model": [], "last": [], "history_mean": [], "mean_curve": []}
    horizon, z = [], []
    for held in by_plant:
        train = [lf for p, ls in by_plant.items() if p != held for lf in ls]
        p = fit_trait(train, trait, nu)
        beta = None if p["beta"] is None else np.array(p["beta"])
        for lf in by_plant[held]:
            m = keep_mask(lf, trait) & np.isfinite(lf.y[trait])
            if m.sum() < min_obs:
                continue
            day = lf.day[m]
            cut = day[0] + history * (day[-1] - day[0])
            h, f = day <= cut, day > cut
            y = lf.y[trait][m]
            if trait == "azimuth":         # centre on the history only, so the future does not leak in
                a = y[h]
                y = angdiff(y, np.degrees(np.angle(np.mean(np.exp(1j * np.radians(a))))))
            mu = np.zeros(len(day)) if beta is None else design(lf)[m] @ beta
            if h.sum() < 3 or f.sum() < 1:
                continue
            r = y - mu
            mean, sd = forecast(day[h], r[h], day[f], p)
            pred = mu[f] + mean
            err["model"] += list(y[f] - pred)
            z += list(interval_rank(y[f] - pred, sd, p))
            horizon += list(day[f] - day[h][-1])
            err["last"] += list(y[f] - y[h][-1])
            err["history_mean"] += list(y[f] - y[h].mean())
            err["mean_curve"] += list(y[f] - mu[f])
    horizon, z = np.array(horizon), np.array(z)
    bins = {"1-3 days": (0, 3), "3-10 days": (3, 10), "10+ days": (10, 1e9)}
    out = {}
    for k, v in err.items():
        v = np.array(v)
        out[k] = {"rmse": float(np.sqrt(np.mean(v ** 2))), "median_abs": float(np.median(np.abs(v))), "n": len(v),
                  "by_horizon": {b: float(np.median(np.abs(v[(horizon > lo) & (horizon <= hi)])))
                                 for b, (lo, hi) in bins.items() if ((horizon > lo) & (horizon <= hi)).any()}}
    out["coverage"] = {"80%": float(np.mean(z <= .8)), "95%": float(np.mean(z <= .95))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plants", nargs="*")
    a = ap.parse_args()
    plants = a.plants or complete_plants()
    by_plant = {p: leaves_of(p) for p in plants}
    allleaves = [lf for ls in by_plant.values() for lf in ls]
    out = {"plants": plants, "leaves": {p: len(ls) for p, ls in by_plant.items()}, "traits": {}}
    for trait in TRAITS:
        fit = fit_trait(allleaves, trait)
        out["traits"][trait] = {"fit": fit, "forecast": evaluate(by_plant, trait),
                                "forecast_gaussian_noise": evaluate(by_plant, trait, nu=None)}
        f, e = fit, out["traits"][trait]["forecast"]
        print(f"{trait:14s} tau={f['tau']:.3g} s={f['s']:.3g} ell={f['ell']:.3g}d q={f['q']:.3g} "
              f"sigma={f['sigma']:.3g} aside={f['set_aside']:.0%} | cover80 {e['coverage']['80%']:.2f} "
              f"cover95 {e['coverage']['95%']:.2f}", flush=True)
        g = out["traits"][trait]["forecast_gaussian_noise"]
        print(f"    gaussian-noise coverage: 80% {g['coverage']['80%']:.2f}, 95% {g['coverage']['95%']:.2f}")
        for name, k, src in (("model, t noise", "model", e), ("model, gaussian", "model", g), ("last", "last", e),
                             ("history mean", "history_mean", e), ("mean curve", "mean_curve", e)):
            print(f"    {name:16s} " + " ".join(f"{b}: {v:.3g}" for b, v in src[k]["by_horizon"].items()), flush=True)
    Path("reports/g18_time_model.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
