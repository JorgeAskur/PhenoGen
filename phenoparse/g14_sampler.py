"""G14: the stochastic sampler in Python, with the generator's extensions.

A port of ``MaizeGenerator::computeTraits`` (ProceduralModelMaize). Read a
config XML and draw descriptors in the same XML format Maize.exe writes; the
engine (``maize_api``) builds meshes from them. Draws are distributionally
identical to Maize.exe, not seed-identical: numpy's generator replaces
std::mt19937. The leaf-azimuth hash is ported exactly, so azimuth noise for a
given seed matches.

Extensions (all optional; a config without them samples exactly as Maize.exe):

* **Per-trait jitter.** A ``jitter`` attribute on a trait element, e.g.
  ``<leafAngleBase mean=".." stdDev=".." jitter="1.7"/>``, replaces
  ``leafJitterScale`` for that trait, so each leaf trait has its own
  within-plant correlation.
* **droopExponent and sideBend.** ``<droopExponent mean sd [jitter]/>`` and
  ``<sideBend .../>``, with optional ``droopExponentOffsetCurve`` and
  ``sideBendOffsetCurve`` and loadings rows, are sampled like the other offset
  traits and written as the leaf attributes PhenoParse's engine build reads.
* **Along-stem chain (G16).** A ``rho`` attribute makes a trait's leaf jitter an
  AR(1) chain up the stem: each leaf's deviation is rho times the one below plus
  fresh noise, with the same stationary spread, so neighbouring leaves are alike
  and distant ones less so.
* **Conditioning.** ``sample(seed, latent=...)`` fixes the four latent
  factors; ``sample(seed, given={"height": 1.8, "numLeaves": 12})`` fixes
  plant-level traits and draws the factors from their Gaussian posterior, so the
  remaining traits follow the correlations the loadings imply.

usage:
    python -m phenoparse.g14_sampler sample CONFIG OUT_DIR --count N [--seed S] [--mesh]
    python -m phenoparse.g14_sampler validate [--config configs/maize_mid_v4.xml] [--count 2000]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FACTORS = ("vigor", "slenderness", "posture", "texture")
PLANT_KEYS = ("stemRadius", "numLeaves", "height", "tasselDroop")
# config trait -> (leaf attribute, curve tag or None, multiplicative?, lower clamp)
LEAF_KEYS = {
    "leafLengthBase": ("leafLength", "leafLengthScaleCurve", True, .1),
    "leafWidthBase": ("leafWidth", "leafWidthScaleCurve", True, .01),
    "widthTaper": ("widthTaper", "widthTaperScaleCurve", True, .1),
    "leafAngleBase": ("leafAngle", "leafAngleOffsetCurve", False, None),
    "leafTwist": ("leafTwist", "leafTwistOffsetCurve", False, None),
    "leafCurl": ("leafCurl", "leafCurlOffsetCurve", False, None),
    "droopinessBase": ("droopiness", "droopinessOffsetCurve", False, None),
    "stemInclination": ("stemInclinationDeg", "stemInclinationOffsetCurve", False, None),
    "waveAmp": ("waveLAmp", "waveAmpScaleCurve", True, None),
    "waveFreq": ("waveLFreq", "waveFreqScaleCurve", True, None),
    "wavePhaseShift": ("waveLPhase", None, False, None),
    # extensions: PhenoParse's engine build reads these leaf attributes
    "droopExponent": ("droopExponent", "droopExponentOffsetCurve", False, None),
    "sideBend": ("sideBend", "sideBendOffsetCurve", False, None),
}
VISUAL = ("leafSurfaceNoiseAmp", "leafSurfaceNoiseFreq", "midribTipTaperStart",
          "midribTextureStrength", "midribWidth", "liguleWrapLengthScale",
          "liguleUnfoldSharpness", "sheathOuterScale")
VISUAL_ATTR = {"leafSurfaceNoiseAmp": "surfaceNoiseAmp", "leafSurfaceNoiseFreq": "surfaceNoiseFreq"}


def hash_to_float_minus1_1(seed: int) -> float:
    """Maize.cpp's integer hash, in 32-bit unsigned arithmetic."""
    m = 0xFFFFFFFF
    seed &= m
    seed = (seed ^ 61) ^ (seed >> 16)
    seed = (seed + (seed << 3)) & m
    seed = seed ^ (seed >> 4)
    seed = (seed * 0x27D4EB2D) & m
    seed = seed ^ (seed >> 15)
    return np.float32(seed & 0xFFFFFF) / np.float32(0xFFFFFF // 2) - np.float32(1)


def curve(knots, t: float) -> float:
    b, m, top = knots
    t = min(max(t, 0.), 1.)
    if t <= .5:
        return b * (1 - 2 * t) + m * 2 * t
    u = (t - .5) * 2
    return m * (1 - u) + top * u


@dataclass
class Trait:
    mean: float
    sd: float
    loadings: np.ndarray          # as applied: c * lambda, rows renormalised above 1
    jitter: float | None = None   # per-trait jitter (extension)
    rho: float = 0.               # lag-1 correlation of that jitter up the stem (G16 extension)


class Config:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.root = ET.parse(path).getroot()
        r = self.root
        c = min(max(self.scalar("traitCorrelationStrength", 0.), 0.), 1.)
        rows = {row.attrib["key"]: np.array([float(row.attrib.get(f, 0)) for f in FACTORS])
                for row in (r.find("traitLoadingsMatrix") if r.find("traitLoadingsMatrix") is not None else [])}
        self.traits: dict[str, Trait] = {}
        for key in (*PLANT_KEYS, *LEAF_KEYS):
            el = r.find(key)
            if el is None:
                continue
            lam = rows.get(key, np.zeros(4)) * c
            norm = np.linalg.norm(lam)
            if norm > 1:
                lam = lam / norm
            jit = el.attrib.get("jitter")
            self.traits[key] = Trait(float(el.attrib["mean"]), float(el.attrib["stdDev"]), lam,
                                     None if jit is None else float(jit),
                                     float(el.attrib.get("rho", 0.)))
        self.curves = {}
        for _, tag, _, _ in LEAF_KEYS.values():
            el = r.find(tag) if tag else None
            if el is not None:
                self.curves[tag] = tuple(float(el.attrib[k]) for k in ("bottom", "middle", "top"))
        self.species = r.attrib.get("speciesName", "Maize")
        self.phenotype = r.attrib.get("phenotypeId", "")

    def scalar(self, key: str, default: float | None = None) -> float:
        el = self.root.find(key)
        if el is None:
            if default is None:
                raise KeyError(key)
            return default
        return float(el.attrib["value"])

    def jitter(self, key: str) -> float:
        own = self.traits[key].jitter
        return self.scalar("leafJitterScale") if own is None else own


def latent_posterior(cfg: Config, given: dict[str, float]):
    """Mean and covariance of the four factors given standardised plant-level traits."""
    lam = np.array([cfg.traits[k].loadings for k in given])
    s = np.array([(v - cfg.traits[k].mean) / cfg.traits[k].sd for k, v in given.items()])
    d = np.clip(1 - (lam ** 2).sum(1), 1e-6, None)
    cov = np.linalg.inv(np.eye(4) + lam.T @ (lam / d[:, None]))
    return cov @ lam.T @ (s / d), cov


def sample(cfg: Config, seed: int, latent=None, given: dict[str, float] | None = None) -> dict:
    """One plant as a descriptor dict (MaizeGenerator::computeTraits)."""
    rng = np.random.default_rng(seed)
    given = given or {}
    if latent is not None:
        z = np.asarray(latent, float)
    elif given:
        mean, cov = latent_posterior(cfg, given)
        z = rng.multivariate_normal(mean, cov)
    else:
        z = rng.normal(size=4)

    def plant_value(key: str) -> float:
        t = cfg.traits[key]
        if key in given:
            return float(given[key])
        if t.sd <= 1e-4:
            return t.mean
        resid = math.sqrt(max(0., 1 - float(t.loadings @ t.loadings)))
        return t.mean + t.sd * (float(t.loadings @ z) + resid * rng.normal())

    radius = max(.005, plant_value("stemRadius"))
    n = max(3, int(round(plant_value("numLeaves"))))
    height = max(.1, plant_value("height"))
    base = {k: plant_value(k) for k in LEAF_KEYS if k in cfg.traits}

    start = min(max(cfg.scalar("whorlStart"), 0.), .95)
    span = max(.01, 1 - start)
    w = np.ones(n)
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.
        if t > start:
            w[i] = 1 - cfg.scalar("whorlCompression") * (t - start) / span
        w[i] = max(cfg.scalar("whorlMinInternodeWeight"), w[i])
    # leaf jitter per trait: independent, or an AR(1) chain up the stem (G16)
    jitters = {}
    for key in base:
        sd, j, rho = cfg.traits[key].sd, cfg.jitter(key), cfg.traits[key].rho
        if sd <= 1e-4 or j <= 0:
            jitters[key] = np.zeros(n)
            continue
        e = rng.normal(0, sd * j, n)
        for i in range(1, n):
            e[i] = rho * e[i - 1] + math.sqrt(1 - rho ** 2) * e[i]
        jitters[key] = e
    leaves = []
    for i in range(n):
        t = i / (n - 1)
        leaf = {"id": i, "distance": height * w[i] / w.sum(),
                "leafAzimuthDeg": (cfg.scalar("tillerAzimuthDeg") * i
                                   + hash_to_float_minus1_1(seed + i) * cfg.scalar("tillerAzimuthNoise")) % 360}
        for key, value in base.items():
            attr, tag, mult, low = LEAF_KEYS[key]
            value = value + jitters[key][i]
            if tag in cfg.curves:
                shape = curve(cfg.curves[tag], t)
                value = value * shape if mult else value + shape
            if low is not None:
                value = max(low, value)
            leaf[attr] = value
        leaves.append(leaf)
    return {"seed": seed, "latent": z.tolist(), "radius": radius, "height": height,
            "stemShrink": max(cfg.scalar("stemShrinkMin"), radius * cfg.scalar("stemShrinkFactor")),
            "leaves": leaves}


def write_xml(cfg: Config, plant: dict, path: Path) -> Path:
    """The descriptor in Maize.exe's format (tassel off; no tassel is modelled)."""
    root = ET.Element("plant", species=cfg.species, phenotypeId=cfg.phenotype)
    tassel = cfg.root.find("Tassel")
    if tassel is not None:
        ET.SubElement(root, "Tassel", {**tassel.attrib, "enabled": "0", "seed": str(plant["seed"])})
    tiller = ET.SubElement(root, "Tiller", type="main", radius=repr(plant["radius"]), alpha="0",
                           stemShrink=repr(plant["stemShrink"]))
    leaves = ET.SubElement(tiller, "leaves", number=str(len(plant["leaves"])))
    visual = {VISUAL_ATTR.get(k, k): repr(cfg.scalar(k)) for k in VISUAL}
    spline = str(max(4, int(cfg.scalar("splinePointsDefault", 40))))
    for leaf in plant["leaves"]:
        attrs = {k: (str(v) if k == "id" else repr(float(v))) for k, v in leaf.items()}
        if "waveLAmp" in leaf:
            attrs.update(waveRAmp=attrs["waveLAmp"], waveRFreq=attrs["waveLFreq"])
        if "waveLPhase" in leaf:
            attrs["waveRPhase"] = repr(float(leaf["waveLPhase"]) + 1.57)
        ET.SubElement(leaves, "leaf", {**attrs, "splinePoints": spline, **visual})
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)
    return path


def mesh(xml: Path, obj: Path) -> Path:
    """Build the mesh with PhenoParse's engine build (reads droopExponent and sideBend)."""
    from .maize_api import get_maize
    maize = get_maize()()
    maize.load_xml(str(xml))
    maize.rebuild()
    maize.save_obj(str(obj))
    return obj


def validate(config: Path, count: int) -> dict:
    """Maize.exe against this port on the same config: leaf statistics and azimuth hash."""
    from .g13_config_fit import generate, read_plant, read_plants
    from .g13_recovery import leaf_stats, tassel_off
    tmp = Path("reports/_g14_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    cfg_path = tassel_off(config, tmp / "config.xml")
    exe = read_plants(generate(cfg_path, tmp / "exe", count, seed=0))
    cfg = Config(cfg_path)
    (tmp / "port").mkdir()
    port = read_plants([write_xml(cfg, sample(cfg, s), tmp / "port" / f"p_{s:04d}.xml")
                        for s in range(count)])
    # Maize.exe plant s: azimuth noise of leaf i is hash(s + i) * noise, so it must match exactly
    plant = read_plant(tmp / "exe" / "p_0003.xml")
    expect = [(180 * i + hash_to_float_minus1_1(3 + i) * cfg.scalar("tillerAzimuthNoise")) % 360
              for i in range(plant.n)]
    out = {"exe": leaf_stats(exe), "port": leaf_stats(port),
           "azimuth_hash_max_err": float(np.max(np.abs(np.array(expect) - plant.azimuths)))}
    out["mesh_triangles"] = mesh(tmp / "port" / "p_0000.xml", tmp / "port0.obj").stat().st_size
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("config", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--count", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--mesh", action="store_true")
    v = sub.add_parser("validate")
    v.add_argument("--config", type=Path, default=Path("configs/maize_mid_v4.xml"))
    v.add_argument("--count", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "sample":
        cfg = Config(a.config)
        a.out.mkdir(parents=True, exist_ok=True)
        for k in range(a.count):
            xml = write_xml(cfg, sample(cfg, a.seed + k), a.out / f"p_{a.seed + k:04d}.xml")
            if a.mesh:
                mesh(xml, xml.with_suffix(".obj"))
        return
    result = validate(a.config, a.count)
    Path("reports/g14_validate.json").write_text(json.dumps(result, indent=1))
    for key in result["exe"]:
        print(f"{key:24s} Maize.exe {result['exe'][key]}  port {result['port'][key]}")
    print("azimuth hash max error (deg):", result["azimuth_hash_max_err"])
    print("port mesh bytes:", result["mesh_triangles"])


if __name__ == "__main__":
    main()
