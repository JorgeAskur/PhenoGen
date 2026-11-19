"""Biologically constrained distichous projection for leaf azimuths."""
from __future__ import annotations

import copy

import numpy as np


def circular_delta_deg(target, source):
    """Shortest signed rotation from source to target, in degrees."""
    return (np.asarray(target) - np.asarray(source) + 180.0) % 360.0 - 180.0


def directional_concentration(azimuth_deg) -> float:
    azimuth = np.deg2rad(np.asarray(azimuth_deg, float))
    return float(np.abs(np.exp(1j * azimuth).mean())) if len(azimuth) else 0.0


def fit_distichous_phase(azimuth_deg) -> float:
    """Robust grid fit of phase after removing the 180-degree alternation."""
    azimuth = np.asarray(azimuth_deg, float)
    residual = (azimuth - 180.0 * np.arange(len(azimuth))) % 360.0
    phases = np.arange(360.0)
    error = np.abs(circular_delta_deg(residual[:, None], phases[None, :]))
    # Median resists a few badly predicted leaf slots. Mean breaks wide ties.
    objective = np.median(error, axis=0) + 1e-3 * np.mean(error, axis=0)
    return float(phases[int(np.argmin(objective))])


def regularize_azimuths(leaves: list[dict], strength: float) -> tuple[list[dict], dict]:
    out = copy.deepcopy(leaves)
    before = np.asarray([leaf["leafAzimuthDeg"] for leaf in out], float)
    phase = fit_distichous_phase(before)
    target = (phase + 180.0 * np.arange(len(out))) % 360.0
    after = (before + float(strength) * circular_delta_deg(target, before)) % 360.0
    for leaf, value in zip(out, after):
        leaf["leafAzimuthDeg"] = float(value)
    return out, {"strength": float(strength), "phase_deg": phase,
                 "concentration_before": directional_concentration(before),
                 "concentration_after": directional_concentration(after),
                 "azimuth_before": before.tolist(), "azimuth_after": after.tolist()}
