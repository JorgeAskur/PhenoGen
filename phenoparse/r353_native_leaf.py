"""R353: native ProcMaize leaves, with no spline overrides.

The user decided (2026-10-01) that reconstruction uses only the generator's
own leaf parameters, and then that the generator gains two (PhenoParse's
build in ``procmaize/``, which renders original descriptors unchanged).
With ``useCtrlOverrides=0``, ProcMaize builds a leaf's midrib
(Maize.cpp ``generateLeafSplines``):
- the leaf leaves the stem ``leafAngle`` degrees above horizontal;
- step i of ``splinePoints - 1`` heads halfway from the previous heading
  toward the start heading turned down by ``droopiness * t^droopExponent``
  degrees (t = i / (splinePoints - 1); the original exponent is 2) and
  sideways by ``sideBend * t`` degrees (originally 0);
- two extra controls sit on the first segment;
- the controls are evaluated as an open-uniform cubic B-spline.

This module mirrors the midrib in NumPy and torch, starts each leaf's native
parameters from the curve the learned model predicts, and holds their prior
learned from traced real leaves.

usage:
    python -m phenoparse.r353_native_leaf --build-prior
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

SPLINE_POINTS = 40
NATIVE = "native"
PRIOR = Path("data/r353_native_prior.json")
ANGLE_RANGE = (-10., 100.)
DROOP_RANGE = (-360., 60.)
EXPONENT_RANGE = (.5, 6.)
SIDE_RANGE = (-150., 150.)
DEFAULT_EXPONENT, DEFAULT_SIDE = 2., 0.


@lru_cache(maxsize=32)
def _basis(n_control: int, samples: int) -> np.ndarray:
    """Open-uniform cubic B-spline basis, as Maize.cpp ``deBoor`` evaluates."""
    knot = np.r_[np.zeros(4), np.linspace(0., 1., n_control - 2)[1:-1], np.ones(4)]
    return BSpline(knot, np.eye(n_control), 3)(np.linspace(0., 1., samples)).astype(np.float32)


def is_native(leaf: dict) -> bool:
    return leaf.get("leafModel") == NATIVE


def leaf_shape(leaf: dict) -> tuple[float, float]:
    """A native leaf's (droopExponent, sideBend), with the generator's defaults."""
    return (float(leaf.get("droopExponent", DEFAULT_EXPONENT)),
            float(leaf.get("sideBend", DEFAULT_SIDE)))


def native_controls(length: float, angle_deg: float, droop_deg: float,
                    stem_radius: float = .012, points: int = SPLINE_POINTS,
                    exponent: float = DEFAULT_EXPONENT, side_deg: float = DEFAULT_SIDE) -> np.ndarray:
    """The engine's local midrib controls, (lateral, radial, up), points + 2 rows."""
    angle = math.radians(angle_deg)
    segment = length / (points - 1)

    def dropped(t: float) -> np.ndarray:
        r = math.radians(droop_deg * (t * t if exponent == 2. else t ** exponent))
        y, z = math.cos(angle), math.sin(angle)
        d = np.array([0., y * math.cos(r) - z * math.sin(r), y * math.sin(r) + z * math.cos(r)])
        if side_deg:
            s = math.radians(side_deg * t)
            d = np.array([d[0] * math.cos(s) + d[1] * math.sin(s),
                          -d[0] * math.sin(s) + d[1] * math.cos(s), d[2]])
        return d

    start = np.array([0., stem_radius, 0.])
    heading = dropped(1. / (points - 1))
    first = start + heading * segment
    out = [start, start + (first - start) / 3, start + 2 * (first - start) / 3, first]
    position = first
    for i in range(2, points):
        heading = heading + .5 * (dropped(i / (points - 1)) - heading)
        heading /= max(np.linalg.norm(heading), 1e-12)
        position = position + heading * segment
        out.append(position)
    return np.asarray(out)


def native_centerline(length: float, angle_deg: float, droop_deg: float,
                      stem_radius: float = .012, samples: int = 24,
                      exponent: float = DEFAULT_EXPONENT, side_deg: float = DEFAULT_SIDE) -> np.ndarray:
    controls = native_controls(length, angle_deg, droop_deg, stem_radius,
                               exponent=exponent, side_deg=side_deg)
    return _basis(len(controls), samples) @ controls


def native_center_torch(length: torch.Tensor, elevation: torch.Tensor, droop: torch.Tensor,
                        stem_radius: float = .012, along: int = 24,
                        points: int = SPLINE_POINTS, exponent: torch.Tensor | None = None,
                        side: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable ``native_centerline`` for many leaves: (n, along, 3).

    ``elevation`` is in radians; ``droop`` and ``side`` are in degrees.
    """
    controls = native_controls_torch(length, elevation, droop, stem_radius, points, exponent, side)
    basis = torch.as_tensor(_basis(points + 2, along), device=length.device, dtype=length.dtype)
    return torch.einsum("pc,ncd->npd", basis, controls)


def native_controls_torch(length: torch.Tensor, elevation: torch.Tensor, droop: torch.Tensor,
                          stem_radius: float = .012, points: int = SPLINE_POINTS,
                          exponent: torch.Tensor | None = None,
                          side: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable ``native_controls`` for many leaves: (n, points + 2, 3)."""
    zero = torch.zeros_like(length)
    exponent = zero + DEFAULT_EXPONENT if exponent is None else exponent
    segment = length / (points - 1)
    y, z = elevation.cos(), elevation.sin()

    def dropped(t: float) -> torch.Tensor:
        r = torch.deg2rad(droop * torch.exp(exponent * math.log(t)))
        dy, dz = y * r.cos() - z * r.sin(), y * r.sin() + z * r.cos()
        if side is None:
            return torch.stack([zero, dy, dz], -1)
        s = torch.deg2rad(side * t)
        return torch.stack([dy * s.sin(), dy * s.cos(), dz], -1)

    start = torch.stack([zero, zero + stem_radius, zero], -1)
    heading = dropped(1. / (points - 1))
    first = start + heading * segment[:, None]
    out = [start, start + (first - start) / 3, start + 2 * (first - start) / 3, first]
    position = first
    for i in range(2, points):
        heading = heading + .5 * (dropped(i / (points - 1)) - heading)
        heading = heading * torch.rsqrt(heading.square().sum(-1, keepdim=True) + 1e-12)
        position = position + heading * segment[:, None]
        out.append(position)
    return torch.stack(out, 1)


def native_base_elevation(length: torch.Tensor, elevation: torch.Tensor, droop: torch.Tensor,
                          stem_radius: float = .012, exponent: torch.Tensor | None = None,
                          side: torch.Tensor | None = None) -> torch.Tensor:
    """Elevation of the chord from the base to the 1/3 point, as R315 measures it."""
    center = native_center_torch(length, elevation, droop, stem_radius, along=4,
                                 exponent=exponent, side=side)
    step = center[:, 1] - center[:, 0]
    return torch.atan2(step[:, 2], torch.sqrt(step[:, 0].square() + step[:, 1].square() + 1e-12))


def load_prior(path: Path = PRIOR) -> dict:
    data = json.loads(Path(path).read_text())
    return {key: (float(data[f"{key}_mean"]), float(data[f"{key}_sd"]))
            for key in ("droop", "log_exponent", "side")}


def native_penalty(droop: torch.Tensor, exponent: torch.Tensor, side: torch.Tensor,
                   prior: dict) -> torch.Tensor:
    """Soft pull inside three SD of real leaves, per parameter, like R313's shape prior."""
    def outside(value, key):
        mean, sd = prior[key]
        return torch.relu((value - mean).abs() / sd - 3.).square().mean()
    return .002 * (outside(droop, "droop") + outside(exponent.log(), "log_exponent")
                   + outside(side, "side"))


def _resample(curve: np.ndarray, n: int = 24) -> np.ndarray:
    step = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(step)]
    at = np.linspace(0., arc[-1], n)
    return np.column_stack([np.interp(at, arc, curve[:, k]) for k in range(3)])


def fit_native(target: np.ndarray, length: float, stem_radius: float = .012,
               angle0: float = 30.) -> dict:
    """Native leaf parameters closest to a local (lateral, radial, up) curve."""
    goal = _resample(target)
    lo = (ANGLE_RANGE[0], DROOP_RANGE[0], EXPONENT_RANGE[0], SIDE_RANGE[0])
    hi = (ANGLE_RANGE[1], DROOP_RANGE[1], EXPONENT_RANGE[1], SIDE_RANGE[1])
    a0 = float(np.clip(angle0, lo[0] + 1, hi[0] - 1))
    best = None
    for x0 in ((a0, -60., 2., 0.), (a0, -150., 2., 0.), (min(a0 + 25, 95.), -200., 3., 0.)):
        result = least_squares(
            lambda x: (_resample(native_centerline(length, x[0], x[1], stem_radius,
                                                   exponent=x[2], side_deg=x[3])) - goal).ravel(),
            x0, bounds=(lo, hi))
        if best is None or result.cost < best.cost:
            best = result
    angle, droop, exponent, side = (float(v) for v in best.x)
    return {"leafAngle": angle, "droopiness": droop, "droopExponent": exponent, "sideBend": side}


def to_native(leaves: list[dict], curves: np.ndarray, stem_radius: float = .012
              ) -> tuple[list[dict], np.ndarray]:
    """Give every non-native leaf the native parameters closest to its curve.

    Leaves already native are kept. The returned curves are zeros: native
    leaves ignore them, and every caller still carries the array.
    """
    from .r301_leaf_shape_audit import program_centerline
    out = []
    curves = np.asarray(curves, float).reshape(len(leaves), 9)
    for leaf, curve in zip(leaves, curves):
        leaf = dict(leaf)
        if not is_native(leaf):
            center = program_centerline(leaf, curve, stem_radius)   # (lateral, up, radial)
            leaf.update(fit_native(center[:, [0, 2, 1]], float(leaf["leafLength"]),
                                   stem_radius, float(leaf["leafAngle"])))
            leaf["splinePoints"] = SPLINE_POINTS
            leaf["leafModel"] = NATIVE
        out.append(leaf)
    return out, np.zeros((len(out), 9))


def build_prior() -> dict:
    """Native parameters of the traced real leaves (R151's 800 local scans)."""
    from .r140_skeleton_targets import parse_procedural_skeleton
    cache = np.load("data/r151_curve_state_targets.npz", allow_pickle=True)
    fits = []
    for path in cache["path"]:
        file = Path(str(path)) / "skeleton_procedural.txt"
        try:
            targets = parse_procedural_skeleton(file)
        except (OSError, ValueError):
            continue
        for leaf in targets.leaves:
            if leaf.length < .05:
                continue
            phi = math.radians(leaf.azimuth_deg)
            p = leaf.points - leaf.points[0]
            radial = np.array([math.cos(phi), 0., math.sin(phi)])
            lateral = np.array([math.sin(phi), 0., -math.cos(phi)])
            local = np.column_stack([p @ lateral, p @ radial, p[:, 1]])
            fits.append(fit_native(local, float(leaf.length), 0., leaf.elevation_deg))
    values = {key: np.asarray([f[name] for f in fits]) for key, name in
              (("angle", "leafAngle"), ("droop", "droopiness"),
               ("exponent", "droopExponent"), ("side", "sideBend"))}
    values["log_exponent"] = np.log(values["exponent"])
    payload = {"source": "R151 traced leaves of the local carved scans (development data)",
               "leaves": len(fits)}
    for key, value in values.items():
        payload[f"{key}_mean"] = float(value.mean())
        payload[f"{key}_sd"] = float(value.std(ddof=1))
        payload[f"{key}_percentiles"] = {str(q): float(np.percentile(value, q))
                                         for q in (1, 10, 50, 90, 99)}
    PRIOR.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build-prior", action="store_true")
    args = parser.parse_args()
    if args.build_prior:
        print(json.dumps(build_prior(), indent=2))


if __name__ == "__main__":
    main()
