"""Continuous analysis-by-synthesis fitting of a procedural leaf program.

The native generator is not differentiable.  We therefore optimise a compact,
differentiable ribbon approximation of its stem and leaf splines, then render a
few points along the path to the optimum with the exact generator.  Only an
exact input-view improvement is accepted; held-out views are never consulted.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import BSpline

from .r353_native_leaf import (DROOP_RANGE, EXPONENT_RANGE, SIDE_RANGE, is_native,
                               leaf_shape, native_base_elevation, native_center_torch,
                               native_penalty)


@dataclass
class RefinedProgram:
    leaves: list[dict]
    spacing: np.ndarray
    curves: np.ndarray
    proxy_initial: float
    proxy_final: float
    steps: int
    corrections: dict
    # Full per-step proxy loss.  Recorded only; no existing caller reads it.
    history: tuple[float, ...] = ()


def _physical_arrays(leaves: list[dict], spacing: np.ndarray,
                     curves: np.ndarray, device: torch.device):
    azimuth = [math.radians(float(leaf["leafAzimuthDeg"])) for leaf in leaves]
    return {
        "length": torch.tensor([float(x["leafLength"]) for x in leaves],
                               device=device),
        "width": torch.tensor([float(x["leafWidth"]) for x in leaves],
                              device=device),
        "elevation": torch.tensor(
            [math.radians(float(x["leafAngle"])) for x in leaves], device=device),
        "azimuth": torch.tensor(azimuth, device=device),
        "attachment": torch.tensor(np.cumsum(spacing), device=device,
                                   dtype=torch.float32),
        "curves": torch.tensor(curves, device=device, dtype=torch.float32).reshape(-1, 3, 3),
        "taper": torch.tensor([float(x.get("widthTaper", 3.0)) for x in leaves],
                              device=device),
        # R353: native leaves carry droopiness, droop exponent and sideways
        # bend, and ignore their curves.
        **_native_arrays(leaves, device),
    }


def _native_arrays(leaves: list[dict], device: torch.device) -> dict:
    if not (leaves and all(is_native(x) for x in leaves)):
        return {"droop": None, "exponent": None, "side": None}
    shape = np.asarray([leaf_shape(x) for x in leaves], dtype=np.float32)
    return {"droop": torch.tensor([float(x["droopiness"]) for x in leaves], device=device),
            "exponent": torch.as_tensor(shape[:, 0], device=device),
            "side": torch.as_tensor(shape[:, 1], device=device)}


def native_of(base: dict) -> dict:
    """The native shape tensors of ``base`` as ``ribbon_points`` keywords (R353)."""
    if base["droop"] is None:
        return {}
    return {"droop": base["droop"], "exponent": base["exponent"], "side": base["side"]}


def ribbon_points(length: torch.Tensor, width: torch.Tensor,
                  elevation: torch.Tensor, azimuth: torch.Tensor,
                  attachment: torch.Tensor, curves: torch.Tensor,
                  taper: torch.Tensor, height: float,
                  stem_radius: float = .012, along: int = 24,
                  across: int = 5, spline_proxy: str = "linear",
                  droop: torch.Tensor | None = None,
                  exponent: torch.Tensor | None = None,
                  side: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable world-space ribbon points matching native spline axes.

    R353: with ``droop`` (degrees), the centreline is ProcMaize's native
    midrib from length, elevation, droopiness, droop exponent and sideways
    bend (degrees), and ``curves`` is ignored. The width axis turns with the
    sideways bend, as in PhenoParse's ProcMaize build.
    """
    device, dtype = length.device, length.dtype
    n = len(length)
    fractions = torch.linspace(0.0, 1.0, along, device=device, dtype=dtype)
    knots = torch.tensor([0.0, 1/3, 2/3, 1.0], device=device, dtype=dtype)
    anchors = torch.zeros(n, 4, 3, device=device, dtype=dtype)
    anchors[:, 0, 1] = stem_radius
    anchors[:, 1:, 0] = length[:, None] * curves[..., 2]
    anchors[:, 1:, 1] = stem_radius + length[:, None] * (
        knots[1:][None] * elevation.cos()[:, None] + curves[..., 0])
    anchors[:, 1:, 2] = length[:, None] * (
        knots[1:][None] * elevation.sin()[:, None] + curves[..., 1])
    if droop is not None:
        center = native_center_torch(length, elevation, droop, stem_radius, along,
                                     exponent=exponent, side=side)
    elif spline_proxy == "linear":
        center = F.interpolate(anchors.transpose(1, 2), size=along,
                               mode="linear", align_corners=True).transpose(1, 2)
    elif spline_proxy == "bspline":
        # The native descriptor stores eight interpolated controls, not four
        # anchors.  Test the corresponding clamped cubic B-spline as a proxy.
        controls = F.interpolate(anchors.transpose(1, 2), size=8,
                                 mode="linear", align_corners=True).transpose(1, 2)
        knot = np.r_[np.zeros(4), np.linspace(0., 1., 6)[1:-1], np.ones(4)]
        basis_np = BSpline(knot, np.eye(8), 3)(
            np.linspace(0., 1., along))
        basis = torch.as_tensor(basis_np, device=device, dtype=dtype)
        center = torch.einsum("pc,ncd->npd", basis, controls)
    else:
        raise ValueError(f"unknown spline proxy: {spline_proxy}")
    span = torch.linspace(-1.0, 1.0, across, device=device, dtype=dtype)
    half_width = .5 * width[:, None] * torch.clamp(
        1.0 - fractions[None] ** taper[:, None], min=0.0)
    local = center[:, :, None, :].expand(-1, -1, across, -1).clone()
    if side is not None:
        yaw = torch.deg2rad(side[:, None] * fractions[None])
        offset = half_width[:, :, None] * span[None, None]
        local[..., 0] += offset * yaw.cos()[:, :, None]
        local[..., 1] -= offset * yaw.sin()[:, :, None]
    else:
        local[..., 0] += half_width[:, :, None] * span[None, None]
    radial = torch.stack([azimuth.cos(), torch.zeros_like(azimuth),
                          azimuth.sin()], dim=-1)
    lateral = torch.stack([azimuth.sin(), torch.zeros_like(azimuth),
                           -azimuth.cos()], dim=-1)
    world = (local[..., 1, None] * radial[:, None, None]
             + local[..., 0, None] * lateral[:, None, None])
    world[..., 1] += local[..., 2] + attachment[:, None, None]
    leaf_points = world.reshape(-1, 3)

    stem_y = torch.linspace(0.0, float(height), 48, device=device, dtype=dtype)
    stem_angle = torch.linspace(0.0, 2.0 * math.pi, 8, device=device, dtype=dtype)[:-1]
    sx = stem_radius * stem_angle.cos()[None].expand(len(stem_y), -1)
    sz = stem_radius * stem_angle.sin()[None].expand(len(stem_y), -1)
    sy = stem_y[:, None].expand_as(sx)
    stem = torch.stack([sx, sy, sz], dim=-1).reshape(-1, 3)
    return torch.cat([stem, leaf_points], dim=0)


def _nearest_mean(source: torch.Tensor, target: torch.Tensor,
                  cap: float = .08, chunk: int = 512) -> torch.Tensor:
    values = []
    for start in range(0, len(source), chunk):
        distance = torch.cdist(source[start:start + chunk], target).amin(-1)
        values.append(distance.clamp(max=cap))
    return torch.cat(values).mean()


def proxy_chamfer(model: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
    # Observation-to-model carries more weight because the input views omit
    # self-occluded generated surfaces.
    return .35 * _nearest_mean(model, observation) + .65 * _nearest_mean(
        observation, model)


def continuous_refine(leaves: list[dict], spacing: np.ndarray,
                      curves: np.ndarray, observation: np.ndarray,
                      height: float, device: torch.device,
                      steps: int = 100, learning_rate: float = .035,
                      stem_radius: float = .012, seed: int = 169,
                      spline_proxy: str = "linear",
                      shape_basis=None, shape_mean=None,
                      fit_width: bool = False, schedule: str = "joint",
                      architecture_fraction: float = 1 / 3,
                      curve_limit: float = .8, curve_step: float = .25,
                      shape_prior=None, base_angle_target=None,
                      base_angle_weight: float = 0., bend_weight: float = 0.,
                      native_prior=None, droop_step: float = 60.,
                      exponent_step: float = .4, side_step: float = 40.,
                      blade_skeletons: dict | None = None, blade_weight: float = 0.
                      ) -> RefinedProgram:
    """Optimise every leaf's attachment, direction, length, and spline.

    R312 options, off by default: ``fit_width`` also fits each blade's width;
    ``schedule="staged"`` first moves only the architecture (attachment
    heights and azimuths) for ``architecture_fraction`` of the steps, then
    only the per-leaf parameters with the architecture held.

    R313: ``curve_limit`` and ``curve_step`` bound the shape residuals and
    their change per call.  ``shape_prior`` = (mean, modes, sigma) softly keeps
    the shape inside three standard deviations of real leaves along the
    real-leaf modes, so a wider bound admits real droop, not new bends.

    R316: ``bend_weight`` > 0 adds ``bend_penalty`` against upward and
    sideways-reversing bends.

    R353: when every leaf is native, droopiness, droop exponent and sideways
    bend replace the curves. Per call they move at most ``droop_step`` degrees,
    a factor exp(``exponent_step``) and ``side_step`` degrees, softly inside
    three SD of ``native_prior``.

    R372: ``blade_weight`` > 0 pulls each leaf matched to a detected leaf's
    skeleton (``blade_skeletons``) onto it where the blade is visible.
    """
    torch.manual_seed(seed)
    base = _physical_arrays(leaves, spacing, curves, device)
    native = base["droop"] is not None
    if shape_basis is not None and shape_mean is not None:
        # R305: start from the incoming shape projected onto the
        # real-leaf subspace, dropping bends outside it.
        rows = torch.as_tensor(shape_basis, device=device, dtype=torch.float32)
        mean = torch.as_tensor(shape_mean, device=device, dtype=torch.float32)
        flat = base["curves"].reshape(-1, 9) - mean
        base["curves"] = (mean + (flat @ rows.T) @ rows).reshape(-1, 3, 3)
    n = len(leaves)
    attach_delta = torch.zeros(n, device=device, requires_grad=True)
    azimuth_delta = torch.zeros(n, device=device, requires_grad=True)
    length_log = torch.zeros(n, device=device, requires_grad=True)
    elevation_delta = torch.zeros(n, device=device, requires_grad=True)
    if shape_basis is None:
        curve_delta = torch.zeros(n, 3, 3, device=device, requires_grad=True)
        curve_offset = lambda: curve_delta
    else:
        # R302: move shape only along real-leaf directions.
        basis = torch.as_tensor(shape_basis, device=device, dtype=torch.float32)
        curve_delta = torch.zeros(n, len(basis), device=device,
                                  requires_grad=True)
        curve_offset = lambda: (curve_delta @ basis).reshape(n, 3, 3)
    native_delta = torch.zeros(n, 3, device=device, requires_grad=True)
    parameters = [attach_delta, azimuth_delta, length_log, elevation_delta,
                  native_delta if native else curve_delta]
    shape = native_shape(base, native_delta, droop_step, exponent_step, side_step)
    width_log = torch.zeros(n, device=device, requires_grad=True) if fit_width else None
    if fit_width:
        parameters.append(width_log)
    width = ((lambda: base["width"] * width_log.clamp(-.3, .3).exp()) if fit_width
             else (lambda: base["width"]))
    architecture = [attach_delta, azimuth_delta]
    leaf_parameters = [p for p in parameters if all(p is not q for q in architecture)]
    architecture_steps = int(round(architecture_fraction * steps)) if schedule == "staged" else 0
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    obs = torch.as_tensor(observation, device=device, dtype=torch.float32)
    if len(obs) > 4096:
        generator = torch.Generator(device=device).manual_seed(seed)
        index = torch.randperm(len(obs), generator=generator, device=device)[:4096]
        obs = obs[index]

    def values():
        length = (base["length"] * length_log.clamp(-.25, .25).exp()).clamp(.04, 1.4)
        elevation = (base["elevation"] + elevation_delta.clamp(-.35, .35))
        azimuth = base["azimuth"] + azimuth_delta.clamp(-.7, .7)
        attachment = (base["attachment"] + attach_delta.clamp(-.12, .12)).clamp(0, height)
        curve = (base["curves"] + curve_offset().clamp(-curve_step, curve_step)
                 ).clamp(-curve_limit, curve_limit)
        return length, elevation, azimuth, attachment, curve

    blade = None
    if blade_weight > 0 and blade_skeletons:
        from .r372_blade_targets import blade_targets
        blade = blade_targets(base, blade_skeletons, height, stem_radius, spline_proxy)
    history = []
    for step in range(steps):
        length, elevation, azimuth, attachment, curve = values()
        rendered = ribbon_points(length, width(), elevation, azimuth,
                                 attachment, curve, base["taper"], height,
                                 stem_radius, spline_proxy=spline_proxy, **shape())
        data_loss = proxy_chamfer(rendered, obs)
        if blade is not None:
            from .r195_balanced_leaf_refine import leaf_ribbons
            from .r372_blade_targets import blade_loss
            data_loss = data_loss + blade_weight * blade_loss(leaf_ribbons(
                length, width(), elevation, azimuth, attachment, curve, base["taper"],
                height, stem_radius, spline_proxy, **shape()), blade)
        prior = (.002 * (attach_delta / .05).square().mean()
                 + .001 * (azimuth_delta / .35).square().mean()
                 + .001 * (length_log / .15).square().mean()
                 + .001 * (elevation_delta / .18).square().mean()
                 + (.0005 * (native_delta / .12).square().mean() if native
                    else .0005 * (curve_offset() / .12).square().mean()))
        if fit_width:
            prior = prior + .001 * (width_log / .15).square().mean()
        if native and native_prior is not None:
            prior = prior + native_penalty(**shape(), prior=native_prior)
        if shape_prior is not None and not native:
            prior = prior + _realistic_shape_penalty(curve, shape_prior)
        if base_angle_target is not None:
            prior = prior + base_angle_penalty(elevation, curve, base_angle_target,
                                               base_angle_weight, length=length,
                                               stem_radius=stem_radius, **shape())
        if bend_weight > 0 and not native:
            prior = prior + bend_penalty(elevation, curve, bend_weight)
        order = torch.relu(attachment[:-1] + .004 - attachment[1:]).mean()
        loss = data_loss + prior + .05 * order
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if architecture_steps:
            # Adam skips parameters without a gradient, momentum included.
            for p in (leaf_parameters if step < architecture_steps else architecture):
                p.grad = None
        torch.nn.utils.clip_grad_norm_(parameters, 1.0); optimizer.step()
        history.append(float(data_loss.detach()))

    length, elevation, azimuth, attachment, curve = values()
    output_leaves = copy.deepcopy(leaves)
    for index, leaf in enumerate(output_leaves):
        leaf["leafLength"] = float(length[index].detach().cpu())
        leaf["leafAngle"] = float(torch.rad2deg(elevation[index]).detach().cpu())
        leaf["leafAzimuthDeg"] = float(
            torch.rad2deg(azimuth[index]).detach().cpu() % 360.0)
        if fit_width:
            leaf["leafWidth"] = float(width()[index].detach().cpu())
        if native:
            store_native(leaf, shape(), index)
    attach_np = attachment.detach().cpu().numpy()
    attach_np = np.maximum.accumulate(attach_np + np.arange(n) * .002)
    output_spacing = np.maximum(np.diff(np.concatenate([[0.0], attach_np])), .005)
    output_curves = curve.detach().cpu().numpy().reshape(n, 9)
    corrections = {
        "attachment_abs_mean_m": float(attach_delta.detach().abs().mean().cpu()),
        "azimuth_abs_mean_deg": float(torch.rad2deg(
            azimuth_delta.detach().abs()).mean().cpu()),
        "length_scale_abs_mean": float((length_log.detach().exp() - 1).abs().mean().cpu()),
        "elevation_abs_mean_deg": float(torch.rad2deg(
            elevation_delta.detach().abs()).mean().cpu()),
        "curve_abs_mean": float(curve_offset().detach().abs().mean().cpu())}
    if native:
        corrections.update(native_corrections(base, shape()))
    if fit_width:
        corrections["width_scale_abs_mean"] = float(
            (width_log.detach().clamp(-.3, .3).exp() - 1).abs().mean().cpu())
    return RefinedProgram(output_leaves, output_spacing, output_curves,
                          history[0], history[-1], steps, corrections,
                          tuple(history))


def native_shape(base: dict, delta: torch.Tensor, droop_step: float,
                 exponent_step: float, side_step: float):
    """A function giving native leaves' shape keywords (R353); {} for override leaves.

    ``delta`` columns move droopiness and the sideways bend in units of 100
    degrees and the droop exponent in log units, each within its step.
    """
    if base["droop"] is None:
        return lambda: {}

    def values() -> dict:
        droop = (base["droop"] + (100. * delta[:, 0]).clamp(-droop_step, droop_step)
                 ).clamp(*DROOP_RANGE)
        exponent = (base["exponent"] * delta[:, 1].clamp(-exponent_step, exponent_step).exp()
                    ).clamp(*EXPONENT_RANGE)
        side = (base["side"] + (100. * delta[:, 2]).clamp(-side_step, side_step)).clamp(*SIDE_RANGE)
        return {"droop": droop, "exponent": exponent, "side": side}
    return values


def store_native(leaf: dict, shape: dict, index: int) -> None:
    """Write a fitted native leaf's shape into its descriptor dict (R353)."""
    leaf["droopiness"] = float(shape["droop"][index].detach().cpu())
    leaf["droopExponent"] = float(shape["exponent"][index].detach().cpu())
    leaf["sideBend"] = float(shape["side"][index].detach().cpu())


def native_corrections(base: dict, shape: dict) -> dict:
    return {"droop_abs_mean_deg": float((shape["droop"] - base["droop"]).detach().abs().mean().cpu()),
            "exponent_abs_mean": float((shape["exponent"] - base["exponent"]).detach().abs().mean().cpu()),
            "side_abs_mean_deg": float((shape["side"] - base["side"]).detach().abs().mean().cpu())}


def base_elevation(elevation: torch.Tensor, curve: torch.Tensor) -> torch.Tensor:
    """Elevation of the proxy centreline from the base to the 1/3 knot (R315).

    This is the chord the leaf-angle metric measures, and it depends on both
    the angle parameter and the first shape residual.
    """
    radial = elevation.cos() / 3 + curve[:, 0, 0]
    vertical = elevation.sin() / 3 + curve[:, 0, 1]
    return torch.atan2(vertical, radial)


def base_angle_penalty(elevation: torch.Tensor, curve: torch.Tensor,
                       target, weight: float, length=None, droop=None,
                       stem_radius: float = .012, exponent=None, side=None) -> torch.Tensor:
    """Smooth-L1 pull of each leaf's base chord toward a measured angle (R315).

    ``target`` holds radians, NaN where no measurement exists. With ``droop``
    (R353), the chord is the native midrib's.
    """
    target = torch.as_tensor(np.asarray(target, dtype=np.float32), device=elevation.device)
    mask = torch.isfinite(target)
    if weight <= 0 or not bool(mask.any()):
        return elevation.new_zeros(())
    chord = (base_elevation(elevation, curve) if droop is None
             else native_base_elevation(length, elevation, droop, stem_radius,
                                        exponent=exponent, side=side))
    error = chord[mask] - target[mask]
    return weight * F.smooth_l1_loss(error, torch.zeros_like(error), beta=.05)


def leaf_turns(elevation: torch.Tensor, curve: torch.Tensor):
    """Signed turns of each leaf's anchor polygon at the 1/3 and 2/3 knots (R316).

    The anchors, in leaf lengths, are the base and the straight chord at the
    leaf's elevation plus each knot's (radial, up, lateral) offset, as the
    native spline override builds them.  As in the S-shape test
    (``r301_leaf_shape_audit.leaf_shape``), the polygon is seen in the frame
    of its base-to-tip horizontal direction.  Returns ``(profile, plan,
    gate)``: turns in the reach-height plane, positive when the leaf bends
    upward; turns in the reach-sideways plane; and, per knot, a weight in
    [0, 1] that fades a sideways turn out when either of its segments has
    less than a tenth of the leaf length horizontally, since a hanging tip has
    no sideways heading.
    """
    fraction = elevation.new_tensor([1 / 3, 2 / 3, 1.])
    zero = elevation.new_zeros(len(elevation), 1)
    radial = torch.cat([zero, fraction * elevation.cos()[:, None] + curve[:, :, 0]], 1)
    up = torch.cat([zero, fraction * elevation.sin()[:, None] + curve[:, :, 1]], 1)
    lateral = torch.cat([zero, curve[:, :, 2]], 1)
    norm = torch.sqrt(radial[:, -1:].square() + lateral[:, -1:].square() + 1e-8)
    out_r, out_l = radial[:, -1:] / norm, lateral[:, -1:] / norm
    reach = radial * out_r + lateral * out_l
    side = lateral * out_r - radial * out_l
    dx, dy, dz = reach.diff(dim=1), up.diff(dim=1), side.diff(dim=1)

    def turn(ax, ay):
        cross = ax[:, :-1] * ay[:, 1:] - ay[:, :-1] * ax[:, 1:]
        dot = ax[:, :-1] * ax[:, 1:] + ay[:, :-1] * ay[:, 1:]
        return torch.atan2(cross, dot + 1e-9)

    horizontal = torch.sqrt(dx.square() + dz.square() + 1e-12)
    gate = (torch.minimum(horizontal[:, :-1], horizontal[:, 1:]) / .1).clamp(0., 1.)
    return turn(dx, dy), turn(dx, dz), gate


def bend_penalty(elevation: torch.Tensor, curve: torch.Tensor, weight: float,
                 upward: float = math.radians(10.), reversal: float = math.radians(10.),
                 sideways: float = math.radians(30.)) -> torch.Tensor:
    """Penalty for bends real leaves do not make (R316).

    Measured on 337 real leaves of training-genotype plants, at the 1/3 and
    2/3 points in the base-to-tip frame: 1.8% of turns bend upward by more than
    10 degrees; 0.9% of leaves turn one way and back sideways by more than 10
    degrees; and 4.2% of sideways turns exceed 30 degrees.  Fitted leaves broke
    all three: a base pulled downward and a blade pulled back up to the scan
    make an S.
    """
    profile, plan, gate = leaf_turns(elevation, curve)
    rising = torch.relu(profile - upward).square().sum(dim=1)
    back = (torch.minimum(torch.relu(plan[:, 0]), torch.relu(-plan[:, 1]))
            + torch.minimum(torch.relu(-plan[:, 0]), torch.relu(plan[:, 1])))
    back = torch.relu(back - reversal).square() * gate.min(dim=1).values
    swing = (torch.relu(plan.abs() - sideways).square() * gate).sum(dim=1)
    return weight * (rising + back + swing).mean()


def _realistic_shape_penalty(curve: torch.Tensor, shape_prior) -> torch.Tensor:
    """Penalty for shape coordinates beyond 3 SD of real leaves (R313)."""
    mean, modes, sigma = (torch.as_tensor(np.asarray(x), device=curve.device,
                                          dtype=torch.float32) for x in shape_prior)
    coefficient = (curve.reshape(len(curve), 9) - mean) @ modes.T
    return .002 * torch.relu(coefficient.abs() / sigma - 3.).square().mean()


def blend_program(leaves: list[dict], spacing: np.ndarray, curves: np.ndarray,
                  refined: RefinedProgram, strength: float
                  ) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Interpolate along the fitted path for exact-render line search."""
    out = copy.deepcopy(leaves)
    for index, leaf in enumerate(out):
        other = refined.leaves[index]
        # R312: width moves only when the refinement fitted it.
        keys = ("leafLength", "leafAngle") + (
            ("leafWidth",) if "width_scale_abs_mean" in refined.corrections else ())
        if is_native(leaf) and is_native(other):
            keys += ("droopiness", "droopExponent", "sideBend")
            for key, default in zip(("droopExponent", "sideBend"), leaf_shape({})):
                leaf.setdefault(key, default)
                other = {**other, key: other.get(key, default)}
        for key in keys:
            leaf[key] = ((1.0 - strength) * float(leaf[key])
                         + strength * float(other[key]))
        source = float(leaf["leafAzimuthDeg"])
        delta = (float(other["leafAzimuthDeg"]) - source + 180.0) % 360.0 - 180.0
        leaf["leafAzimuthDeg"] = (source + strength * delta) % 360.0
    source_attachment = np.cumsum(spacing)
    target_attachment = np.cumsum(refined.spacing)
    attachment = ((1.0 - strength) * source_attachment
                  + strength * target_attachment)
    attachment = np.maximum.accumulate(attachment + np.arange(len(out)) * .002)
    out_spacing = np.maximum(np.diff(np.concatenate([[0.0], attachment])), .005)
    out_curves = ((1.0 - strength) * np.asarray(curves)
                  + strength * refined.curves)
    return out, out_spacing, out_curves
