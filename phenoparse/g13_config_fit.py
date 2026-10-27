"""G13: fit the stochastic sampler's config to a set of PhenoFrame descriptors.

The sampler (``ProceduralModelMaize/MaizeGenerator.cpp``) draws each plant as

    z ~ N(0, I_4)                                       (vigor, slenderness, posture, texture)
    plant trait k = mean_k + sd_k * (c lambda_k . z + sqrt(1 - |c lambda_k|^2) eps_k)
    leaf i base   = plant trait k + N(0, (sd_k * leafJitterScale)^2)
    leaf i value  = base * scaleCurve_k(t_i)   or   base + offsetCurve_k(t_i),   t_i = i / (n - 1)

with each curve piecewise linear through (0, bottom), (0.5, middle), (1, top).
Internode lengths are height * w_i / sum(w) with the whorl weights, and leaf
azimuths are tillerAzimuthDeg * i + U(-1, 1) * tillerAzimuthNoise.

This module inverts that. Curves are fitted in a fixed gauge (scale curves
middle = 1, offset curves middle = 0), so ``mean`` is the mid-canopy value of
the trait. Plant-level variance is corrected for the leaf jitter averaged into
each plant mean, and the loadings come from a four-factor model of the
corrected plant-level correlations, rotated (orthogonal Procrustes) onto a
reference config's loadings so the factor names keep their meaning.
Correlation strength is folded into the loadings (written as 1).

The sampler has one jitter scale for every trait, so the within-plant
correlation of every leaf trait is 1 / (1 + j^2). The fit reports the jitter
each trait wants (``jitter_per_trait``) and writes their median.

usage:
    python -m phenoparse.g13_config_fit fit DESCRIPTOR_DIR BASE_CONFIG OUT_CONFIG [--name G]
    python -m phenoparse.g13_recovery   # the recovery test
"""
from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

MAIZE_EXE = Path("C:/Users/csuser/Documents/ProceduralModelMaize/x64/Release/Maize.exe")
FACTORS = ("vigor", "slenderness", "posture", "texture")

# config trait -> (descriptor leaf attribute, curve tag or None, multiplicative?)
LEAF_TRAITS = {
    "leafLengthBase": ("leafLength", "leafLengthScaleCurve", True),
    "leafWidthBase": ("leafWidth", "leafWidthScaleCurve", True),
    "widthTaper": ("widthTaper", "widthTaperScaleCurve", True),
    "leafAngleBase": ("leafAngle", "leafAngleOffsetCurve", False),
    "leafTwist": ("leafTwist", "leafTwistOffsetCurve", False),
    "leafCurl": ("leafCurl", "leafCurlOffsetCurve", False),
    "droopinessBase": ("droopiness", "droopinessOffsetCurve", False),
    "stemInclination": ("stemInclinationDeg", "stemInclinationOffsetCurve", False),
    "waveAmp": ("waveLAmp", "waveAmpScaleCurve", True),
    "waveFreq": ("waveLFreq", "waveFreqScaleCurve", True),
    "wavePhaseShift": ("waveLPhase", None, False),
    # G14 extensions, fitted when the descriptors carry them (PhenoFrame reconstructions do)
    "droopExponent": ("droopExponent", "droopExponentOffsetCurve", False),
    "sideBend": ("sideBend", "sideBendOffsetCurve", False),
}
PLANT_TRAITS = ("stemRadius", "numLeaves", "height")
# what the frozen reconstruction fits; every other descriptor value is a template constant
# (checked on its first outputs, 2026-10-14): twist, curl, taper, waves and stem radius are not measured
MEASURED = ("leafLengthBase", "leafWidthBase", "leafAngleBase", "droopinessBase",
            "droopExponent", "sideBend")
# the loadings matrix rows the fit estimates (tasselDroop is left as the reference has it)
LOADED = (*PLANT_TRAITS, *LEAF_TRAITS)


@dataclass
class Plant:
    radius: float
    distances: np.ndarray
    azimuths: np.ndarray
    leaves: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.distances)

    @property
    def height(self) -> float:
        return float(self.distances.sum())


def read_plant(path: Path) -> Plant | None:
    tiller = ET.parse(path).getroot().find("Tiller")
    if tiller is None:
        return None
    leaves = list(tiller.iter("leaf"))
    if len(leaves) < 3:
        return None
    attr = lambda name: np.array([float(l.attrib.get(name, "nan")) for l in leaves])
    return Plant(float(tiller.attrib["radius"]), attr("distance"), attr("leafAzimuthDeg"),
                 {a: attr(a) for a, _, _ in LEAF_TRAITS.values()})


def read_plants(paths) -> list[Plant]:
    return [p for p in (read_plant(Path(x)) for x in paths) if p is not None]


def hat(t: np.ndarray) -> np.ndarray:
    """Piecewise-linear basis of the sampler's Curve3 at knots 0, 0.5, 1 (rows: leaves)."""
    t = np.clip(t, 0, 1)
    lo = t <= .5
    b = np.zeros((len(t), 3))
    u = np.where(lo, t * 2, (t - .5) * 2)
    b[lo, 0], b[lo, 1] = 1 - u[lo], u[lo]
    b[~lo, 1], b[~lo, 2] = 1 - u[~lo], u[~lo]
    return b


def canopy_t(n: int) -> np.ndarray:
    return np.arange(n) / max(n - 1, 1)


@dataclass
class TraitFit:
    mean: float
    sd: float
    curve: tuple[float, float, float] | None
    within_sd: float
    plant_means: np.ndarray       # per plant, in the gauge, before jitter correction
    rho: float = 0.               # lag-1 correlation of leaf jitter up the stem (G16)
    mean_noise: float = 0.        # average variance the jitter adds to a plant's mean


def ar1_corr(n: int, rho: float) -> np.ndarray:
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :])


def fit_ar1(bases: list[np.ndarray], init: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Maximum likelihood of plant bases under  base_i = B + e_i,  B ~ N(mu, tau^2),
    e an AR(1) chain up the stem with stationary SD sigma and lag-1 correlation rho.
    Plants are grouped by leaf count so each likelihood term needs one Cholesky."""
    from scipy.optimize import minimize
    groups: dict[int, list[np.ndarray]] = {}
    for b in bases:
        b = b[np.isfinite(b)]
        if len(b) >= 2:
            groups.setdefault(len(b), []).append(b)
    stacks = {n: np.array(v) for n, v in groups.items()}
    mu0, tau0, sigma0 = init

    def nll(theta):
        mu, tau, sigma, rho = theta[0], np.exp(theta[1]), np.exp(theta[2]), np.tanh(theta[3])
        total = 0.
        for n, x in stacks.items():
            cov = tau ** 2 + sigma ** 2 * ar1_corr(n, rho)
            chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n))
            z = np.linalg.solve(chol, (x - mu).T)
            total += .5 * (z ** 2).sum() + len(x) * (np.log(np.diag(chol)).sum() + .5 * n * np.log(2 * np.pi))
        return total
    x0 = np.array([mu0, np.log(max(tau0, 1e-6)), np.log(max(sigma0, 1e-6)), 0.])
    r = minimize(nll, x0, method="L-BFGS-B")
    return float(r.x[0]), float(np.exp(r.x[1])), float(np.exp(r.x[2])), float(np.tanh(r.x[3]))


def fit_leaf_trait(plants: list[Plant], attr: str, curve: bool, mult: bool,
                   iters: int = 30, ar1: bool = True) -> TraitFit:
    """Alternate plant bases and curve knots; gauge: middle knot 1 (scale) or 0 (offset).

    With ``ar1`` the plant mean, plant SD, leaf jitter and its lag-1 correlation up the
    stem are then refitted jointly by maximum likelihood (moment estimates read a
    correlated chain as extra variation between plants)."""
    ys = [p.leaves[attr] for p in plants]
    ts = [canopy_t(p.n) for p in plants]
    knots = np.array([1., 1., 1.]) if mult else np.zeros(3)
    for _ in range(iters if curve else 1):
        shape = [hat(t) @ knots for t in ts]
        bases = [(y / s if mult else y - s) for y, s in zip(ys, shape)]
        means = np.array([np.nanmean(b) for b in bases])
        if not curve:
            break
        # least squares for the knots with the plant bases fixed
        rows = np.concatenate([hat(t) * (m if mult else 1) for t, m in zip(ts, means)])
        target = np.concatenate([y - (0 if mult else m) for y, m in zip(ys, means)])
        ok = np.isfinite(target)
        if mult:
            new, *_ = np.linalg.lstsq(rows[ok], target[ok], rcond=None)
            new = new / new[1]
        else:
            free = rows[ok][:, [0, 2]]
            sol, *_ = np.linalg.lstsq(free, target[ok], rcond=None)
            new = np.array([sol[0], 0., sol[1]])
        if np.allclose(new, knots, atol=1e-7):
            knots = new
            break
        knots = new
    shape = [hat(t) @ knots for t in ts]
    bases = [(y / s if mult else y - s) for y, s in zip(ys, shape)]
    means = np.array([np.nanmean(b) for b in bases])
    resid = np.concatenate([b - m for b, m in zip(bases, means)])
    dof = sum(np.isfinite(b).sum() - 1 for b in bases)
    within = float(np.sqrt(np.nansum(resid ** 2) / max(dof, 1)))
    inv_n = np.mean([1 / np.isfinite(b).sum() for b in bases])
    between = max(np.var(means, ddof=1) - within ** 2 * inv_n, 1e-12)
    mean, sd, rho = float(means.mean()), float(np.sqrt(between)), 0.
    if ar1:
        mean, sd, within, rho = fit_ar1(bases, (mean, sd, within))
    counts = [int(np.isfinite(b).sum()) for b in bases]
    noise = float(np.mean([within ** 2 * ar1_corr(n, rho).sum() / n ** 2 for n in counts if n]))
    return TraitFit(mean, sd, tuple(map(float, knots)) if curve else None, within, means, rho, noise)


def fit_whorl(plants: list[Plant]) -> dict[str, float]:
    """whorlStart, whorlCompression, whorlMinInternodeWeight from internode fractions."""
    def loss(x):
        start, comp, low = x
        err = 0.
        for p in plants:
            t = canopy_t(p.n)
            w = np.ones(p.n)
            top = t > start
            w[top] = 1 - comp * (t[top] - start) / max(1 - start, .01)
            w = np.maximum(low, w)
            err += np.sum((w / w.sum() - p.distances / p.height) ** 2)
        return err
    best = None
    for x0 in ([.5, 1., .3], [.3, .5, .5], [.7, 2., .2]):
        r = minimize(loss, x0, method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    start, comp, low = best.x
    return {"whorlStart": float(np.clip(start, 0, .95)), "whorlCompression": float(max(comp, 0)),
            "whorlMinInternodeWeight": float(np.clip(low, 0, 1))}


def fit_azimuth(plants: list[Plant]) -> dict[str, float]:
    """Mean step between successive leaves, and the uniform noise half-width."""
    steps = np.concatenate([np.diff(p.azimuths) for p in plants])
    mean = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(steps))))) % 360)
    dev = (steps - mean + 180) % 360 - 180
    # step deviation = a (U2 - U1): variance 2 a^2 / 3
    return {"tillerAzimuthDeg": mean, "tillerAzimuthNoise": float(np.sqrt(1.5 * np.var(dev)))}


def factor_loadings(corr: np.ndarray, k: int = 4, iters: int = 200) -> np.ndarray:
    """Principal-axis factoring of a correlation matrix, communalities iterated."""
    h = 1 - 1 / np.diag(np.linalg.pinv(corr))
    h = np.clip(h, .05, .995)
    for _ in range(iters):
        r = corr.copy()
        np.fill_diagonal(r, h)
        vals, vecs = np.linalg.eigh(r)
        top = np.argsort(vals)[::-1][:k]
        lam = vecs[:, top] * np.sqrt(np.clip(vals[top], 0, None))
        new = np.clip((lam ** 2).sum(1), 0, .995)
        if np.max(np.abs(new - h)) < 1e-6:
            break
        h = new
    return lam


def varimax(lam: np.ndarray, iters: int = 500, tol: float = 1e-8) -> np.ndarray:
    """Kaiser varimax rotation, then factors ordered by variance explained, each made
    positive on its largest loading."""
    p, k = lam.shape
    if k < 2:
        rot = lam
    else:
        r = np.eye(k)
        last = 0.
        for _ in range(iters):
            l = lam @ r
            u, s, vt = np.linalg.svd(lam.T @ (l ** 3 - l @ np.diag((l ** 2).sum(0)) / p))
            r = u @ vt
            if s.sum() < last * (1 + tol):
                break
            last = s.sum()
        rot = lam @ r
    rot = rot[:, np.argsort(-(rot ** 2).sum(0))]
    signs = np.sign(rot[np.abs(rot).argmax(0), np.arange(rot.shape[1])])
    return rot * np.where(signs == 0, 1, signs)


def procrustes(lam: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Orthogonal rotation of ``lam`` closest to ``ref`` (keeps the reference's factor names)."""
    u, _, vt = np.linalg.svd(lam.T @ ref)
    return lam @ (u @ vt)


def read_reference_loadings(config: Path) -> tuple[np.ndarray, float]:
    root = ET.parse(config).getroot()
    rows = {r.attrib["key"]: [float(r.attrib[f]) for f in FACTORS]
            for r in root.find("traitLoadingsMatrix")}
    c = float(root.find("traitCorrelationStrength").attrib["value"])
    return np.array([rows.get(k, [0.] * 4) for k in LOADED]), c


def effective_loadings(raw: np.ndarray, c: float) -> np.ndarray:
    """Loadings as the sampler applies them: scaled by c, rows renormalised above 1."""
    lam = raw * c
    norm = np.linalg.norm(lam, axis=1, keepdims=True)
    return lam / np.maximum(norm, 1)


def fit_config(plants: list[Plant], reference: Path, traits=None, n_factors: int = 4,
               rotation: str = "varimax") -> dict:
    """Every config value the descriptors determine; ``traits`` limits the leaf traits fitted.

    ``rotation="varimax"`` lets the data name the factors (written into the four factor
    slots in order of variance explained, unused slots zero); ``"reference"`` rotates them
    onto the reference config's loadings, for recovery tests against a known config.
    Plant traits with no variance (a template constant) are left out of the factor model."""
    if traits is None:   # every leaf trait the descriptors carry
        traits = [k for k, (a, _, _) in LEAF_TRAITS.items()
                  if any(np.isfinite(p.leaves[a]).any() for p in plants)]
    traits = list(traits)
    out: dict = {"n_plants": len(plants), "dist": {}, "curves": {}, "jitter_per_trait": {},
                 "rotation": rotation, "n_factors": n_factors}
    plant_cols, plant_noise = {}, {}
    for key in traits:
        attr, curve, mult = LEAF_TRAITS[key]
        f = fit_leaf_trait(plants, attr, curve is not None, mult)
        out["dist"][key] = (f.mean, f.sd)
        if curve:
            out["curves"][curve] = f.curve
        out["jitter_per_trait"][key] = f.within_sd / f.sd
        out.setdefault("rho_per_trait", {})[key] = f.rho
        plant_cols[key] = f.plant_means
        plant_noise[key] = f.mean_noise
    n = np.array([p.n for p in plants], float)
    # rounding to an integer leaf count adds 1/12 of variance
    out["dist"]["numLeaves"] = (float(n.mean()), float(np.sqrt(max(n.var(ddof=1) - 1 / 12, 1e-6))))
    plant_cols["numLeaves"], plant_noise["numLeaves"] = n, 1 / 12
    for key, vals in (("height", [p.height for p in plants]), ("stemRadius", [p.radius for p in plants])):
        v = np.array(vals)
        out["dist"][key] = (float(v.mean()), float(v.std(ddof=1)))
        plant_cols[key], plant_noise[key] = v, 0.
    j = float(np.median(list(out["jitter_per_trait"].values()))) if traits else None
    out["leafJitterScale"] = j
    keys = [k for k in LOADED if k in plant_cols and np.std(plant_cols[k]) > 1e-9]
    x = np.column_stack([plant_cols[k] for k in keys])
    cov = np.cov(x, rowvar=False)
    cov[np.diag_indices_from(cov)] -= [plant_noise[k] for k in keys]
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(sd, sd)
    np.fill_diagonal(corr, 1)
    if n_factors == 0:
        lam = np.zeros((len(keys), 4))
    elif rotation == "reference":
        ref_raw, c = read_reference_loadings(reference)
        ref = effective_loadings(ref_raw, c)[[LOADED.index(k) for k in keys]]
        lam = procrustes(np.pad(factor_loadings(corr, n_factors), ((0, 0), (0, 4 - n_factors))), ref)
    else:
        lam = np.pad(varimax(factor_loadings(corr, n_factors)), ((0, 0), (0, 4 - n_factors)))
    out["loadings"] = {k: dict(zip(FACTORS, map(float, row))) for k, row in zip(keys, lam)}
    out.update(fit_whorl(plants))
    out.update(fit_azimuth(plants))
    return out


def write_config(fit: dict, reference: Path, out: Path, name: str | None = None) -> Path:
    """The reference config with every fitted value replaced; tassel off, strength 1."""
    tree = ET.parse(reference)
    root = tree.getroot()
    if name:
        root.set("phenotypeId", name)
    def element(tag):
        el = root.find(tag)
        return el if el is not None else ET.SubElement(root, tag)
    for key, (mean, sd) in fit["dist"].items():
        element(key).set("mean", repr(mean))
        element(key).set("stdDev", repr(sd))
        if key in fit["jitter_per_trait"]:   # G14 per-trait jitter; Maize.exe ignores it
            element(key).set("jitter", repr(float(fit["jitter_per_trait"][key])))
        if key in fit.get("rho_per_trait", {}):   # G16 along-stem chain; Maize.exe ignores it
            element(key).set("rho", repr(float(fit["rho_per_trait"][key])))
    for tag, (b, m, t) in fit["curves"].items():
        el = element(tag)
        el.set("bottom", repr(b)), el.set("middle", repr(m)), el.set("top", repr(t))
    scalars = {k: fit[k] for k in ("whorlStart", "whorlCompression", "whorlMinInternodeWeight",
                                   "tillerAzimuthDeg", "tillerAzimuthNoise")}
    if fit.get("leafJitterScale") is not None:
        scalars["leafJitterScale"] = fit["leafJitterScale"]
    scalars["traitCorrelationStrength"] = 1.
    for key, value in scalars.items():
        root.find(key).set("value", repr(float(value)))
    matrix = root.find("traitLoadingsMatrix")
    for key in fit["loadings"]:
        if not any(r.attrib["key"] == key for r in matrix):
            ET.SubElement(matrix, "parameter", key=key)
    for row in matrix:
        if row.attrib["key"] in fit["loadings"]:
            for f in FACTORS:
                row.set(f, repr(fit["loadings"][row.attrib["key"]][f]))
        elif fit.get("rotation", "reference") != "reference":
            # data-driven factors do not mean what the reference's did: unfitted traits go independent
            for f in FACTORS:
                row.set(f, "0.0")
        else:   # rows not fitted keep their applied strength
            c = float(ET.parse(reference).getroot().find("traitCorrelationStrength").attrib["value"])
            for f in FACTORS:
                row.set(f, repr(float(row.attrib[f]) * c))
    tassel = root.find("Tassel")
    if tassel is not None:
        tassel.set("enabled", "0")
    tree.write(out)
    return out


def generate(config: Path, out_dir: Path, count: int, seed: int = 0) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(MAIZE_EXE), "--headless", "--config", str(config), "--output",
                    str(out_dir / "p"), "--count", str(count), "--seed-start", str(seed)],
                   check=True, capture_output=True)
    return sorted(out_dir.glob("p_*.xml"))


def truth_in_gauge(config: Path) -> dict:
    """A config's own values, re-expressed in the fit's gauge (curve middle 1 or 0)."""
    root = ET.parse(config).getroot()
    out = {"dist": {}, "curves": {}}
    for key in (*PLANT_TRAITS, *LEAF_TRAITS):
        el = root.find(key)
        if el is None:
            continue
        mean, sd = float(el.attrib["mean"]), float(el.attrib["stdDev"])
        if key in LEAF_TRAITS and LEAF_TRAITS[key][1]:
            _, tag, mult = LEAF_TRAITS[key]
            c = root.find(tag)
            b, m, t = (float(c.attrib[x]) for x in ("bottom", "middle", "top"))
            if mult:
                out["curves"][tag] = (b / m, 1., t / m)
                mean, sd = mean * m, sd * m
            else:
                out["curves"][tag] = (b - m, 0., t - m)
                mean = mean + m
        out["dist"][key] = (mean, sd)
    for key in ("leafJitterScale", "whorlStart", "whorlCompression", "whorlMinInternodeWeight",
                "tillerAzimuthDeg", "tillerAzimuthNoise"):
        out[key] = float(root.find(key).attrib["value"])
    raw, c = read_reference_loadings(config)
    lam = effective_loadings(raw, c)
    out["loadings"] = {k: dict(zip(FACTORS, map(float, row))) for k, row in zip(LOADED, lam)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("descriptors", type=Path)
    f.add_argument("reference", type=Path)
    f.add_argument("out", type=Path)
    f.add_argument("--name")
    a = ap.parse_args()
    plants = read_plants(sorted(a.descriptors.rglob("*.xml")))
    fit = fit_config(plants, a.reference)
    write_config(fit, a.reference, a.out, a.name)
    print(json.dumps({k: v for k, v in fit.items() if k != "loadings"}, indent=1))


if __name__ == "__main__":
    main()
