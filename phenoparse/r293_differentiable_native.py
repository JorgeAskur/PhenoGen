"""Differentiable approximation of ProcMaize's native spline-override blade.

This follows Maize.cpp's eight-control open-uniform cubic splines, control-point
twist, blade frame, cross-blade interpolation, and collar unfolding. Discrete
mesh resolution and surface noise are deliberately omitted. The output remains
an approximation; exact ProcMaize renders decide whether to accept a fit.
"""
from __future__ import annotations

import copy
import math
from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import BSpline

from .r169_continuous_refine import RefinedProgram, _physical_arrays, proxy_chamfer


@lru_cache(maxsize=32)
def _basis(n_control: int, samples: int) -> np.ndarray:
    degree = min(3, n_control - 1)
    knot = np.r_[np.zeros(degree + 1),
                 np.linspace(0., 1., n_control - degree + 1)[1:-1],
                 np.ones(degree + 1)]
    return BSpline(knot, np.eye(n_control), degree)(
        np.linspace(0., 1., samples)).astype(np.float32)


def _unit(vector: torch.Tensor) -> torch.Tensor:
    # Not ``norm().clamp_min()``: the gradient of ``norm`` at the origin is
    # 0/0, which propagates NaN into the descriptor.
    square = (vector * vector).sum(dim=-1, keepdim=True)
    return vector * torch.rsqrt(square + 1e-12)


def _smoothstep(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(0., 1.)
    return value * value * (3. - 2. * value)


def native_surface_points(length: torch.Tensor, width: torch.Tensor,
                          elevation: torch.Tensor, azimuth: torch.Tensor,
                          spacing: torch.Tensor, curves: torch.Tensor,
                          taper: torch.Tensor, height: float,
                          stem_radius: float = .012,
                          twist: torch.Tensor | None = None,
                          stem_inclination: torch.Tensor | None = None,
                          along: int = 24, across: int = 5,
                          include_stem: bool = True,
                          droop: torch.Tensor | None = None,
                          exponent: torch.Tensor | None = None,
                          side: torch.Tensor | None = None) -> torch.Tensor:
    """Sample native-style blade surfaces in world coordinates with gradients.

    ``spacing`` is descriptor internode distance, unlike the cumulative
    attachment argument of the older ribbon proxy. Angles are in radians.
    R353: with ``droop`` (degrees) the midrib is the generator's own native
    leaf, without overrides, with its droop exponent and sideways bend
    (degrees), and ``curves`` is ignored.
    """
    n, device, dtype = len(length), length.device, length.dtype
    if not n:
        return length.new_zeros((0, 3))
    twist = torch.zeros_like(length) if twist is None else twist
    stem_inclination = (torch.zeros_like(length) if stem_inclination is None
                        else stem_inclination)
    stem_direction = torch.cumsum(stem_inclination, dim=0)
    increments = torch.stack((stem_direction.sin(), stem_direction.cos(),
                              torch.zeros_like(stem_direction)), dim=-1) * spacing[:, None]
    stem_controls = torch.cat((length.new_zeros((1, 3)),
                               increments.cumsum(0)), dim=0)
    stem_basis = torch.as_tensor(_basis(n + 1, 48), device=device, dtype=dtype)
    stem_center = stem_basis @ stem_controls
    # Native StemSampler uses a symmetric de Boor difference at cumulative
    # arc fractions. For the common upright descriptors this is exactly +Y.
    cumulative = spacing.cumsum(0)
    t_leaf = (cumulative / cumulative[-1].clamp_min(1e-6)).detach()
    dt = 1. / max(2, n + 1)
    stem_knots = np.r_[np.zeros(4),
                       np.linspace(0., 1., n - 1)[1:-1] if n >= 4 else [],
                       np.ones(4)] if n >= 3 else None
    if stem_knots is not None and len(stem_knots) == n + 5:
        # Evaluate the same open-uniform stem spline at t +/- dt.
        basis_np = BSpline(stem_knots, np.eye(n + 1), 3)(
            torch.stack(((t_leaf - dt).clamp(0., 1.),
                         (t_leaf + dt).clamp(0., 1.)), -1).cpu().numpy())
        basis = torch.as_tensor(basis_np, device=device, dtype=dtype)
        tangent = _unit((basis[:, 1] - basis[:, 0]) @ stem_controls)
    else:
        tangent = _unit(increments)
    rhat = torch.stack((azimuth.cos(), torch.zeros_like(azimuth),
                        azimuth.sin()), -1)
    lateral = _unit(torch.cross(tangent, rhat, dim=-1))
    radial = _unit(torch.cross(lateral, tangent, dim=-1))

    if droop is not None:
        from .r353_native_leaf import native_controls_torch
        center_ctrl = native_controls_torch(length, elevation, droop, stem_radius,
                                            exponent=exponent, side=side)
        control_fraction = torch.linspace(0., 1., center_ctrl.shape[1], device=device, dtype=dtype)
    else:
        control_fraction = torch.linspace(0., 1., 8, device=device, dtype=dtype)
        anchor_fraction = torch.tensor([0., 1/3, 2/3, 1.], device=device, dtype=dtype)
        anchors = length.new_zeros((n, 4, 3))
        anchors[:, 0, 1] = stem_radius
        anchors[:, 1:, 0] = length[:, None] * curves[..., 2]
        anchors[:, 1:, 1] = stem_radius + length[:, None] * (
            anchor_fraction[1:] * elevation.cos()[:, None] + curves[..., 0])
        anchors[:, 1:, 2] = length[:, None] * (
            anchor_fraction[1:] * elevation.sin()[:, None] + curves[..., 1])
        index = torch.searchsorted(anchor_fraction, control_fraction.contiguous(), right=True)
        index = index.clamp(1, 3)
        lo, hi = anchor_fraction[index - 1], anchor_fraction[index]
        mix = ((control_fraction - lo) / (hi - lo)).view(1, 8, 1)
        center_ctrl = anchors[:, index - 1] * (1. - mix) + anchors[:, index] * mix
    half_width = .5 * width[:, None] * (1. - control_fraction[None] ** taper[:, None]).clamp_min(0.)
    edge_x = torch.stack((-half_width, half_width), 1)
    angle = twist[:, None, None] * control_fraction[None, None, :]
    edge = center_ctrl[:, None].expand(-1, 2, -1, -1).clone()
    edge[..., 0] = center_ctrl[:, None, :, 0] + edge_x * angle.cos()
    edge[..., 2] = center_ctrl[:, None, :, 2] + edge_x * angle.sin()
    basis = torch.as_tensor(_basis(center_ctrl.shape[1], along), device=device, dtype=dtype)
    center = torch.einsum('pc,ncd->npd', basis, center_ctrl)
    left = torch.einsum('pc,ncd->npd', basis, edge[:, 0])
    right = torch.einsum('pc,ncd->npd', basis, edge[:, 1])

    def world(local: torch.Tensor) -> torch.Tensor:
        return (stem_controls[1:, None, :] + local[..., 0, None] * lateral[:, None]
                + local[..., 1, None] * radial[:, None]
                + local[..., 2, None] * tangent[:, None])

    center_world, left_world, right_world = world(center), world(left), world(right)
    u = torch.linspace(0., 1., across, device=device, dtype=dtype)
    left_mix = (2. * u).clamp(0., 1.)
    right_mix = (2. * u - 1.).clamp(0., 1.)
    p = torch.where((u < .5)[None, None, :, None],
                    left_world[:, :, None] * (1. - left_mix[None, None, :, None])
                    + center_world[:, :, None] * left_mix[None, None, :, None],
                    center_world[:, :, None] * (1. - right_mix[None, None, :, None])
                    + right_world[:, :, None] * right_mix[None, None, :, None])

    # Follow the native shape and sheath blend (Maize.cpp buildBladeGeometry).
    collar_radius = stem_radius * 1.5
    blend_length = torch.maximum(length.new_full((n,), 2. * collar_radius),
                                 length / max(along - 1, 1) * 6.)
    first_step = (center_world[:, :1] - stem_controls[1:, None]).norm(dim=-1)
    later_steps = (center_world[:, 1:] - center_world[:, :-1]).norm(dim=-1)
    arc = torch.cat((first_step, later_steps), 1).cumsum(1)
    shape_blend = 1. - (1. - (arc / blend_length[:, None]).clamp(0., 1.)).square()
    normal = _unit((1. - shape_blend[..., None]) * radial[:, None]
                   + shape_blend[..., None] * tangent[:, None])
    curve_amount = ((u - .5) * 2.).square()
    displacement = (2. * stem_radius * (1. - curve_amount)[None, None, :]
                    * (1. - shape_blend[..., None])
                    + .02 * width[:, None, None] * curve_amount[None, None, :]
                    * shape_blend[..., None])
    p = p + normal[:, :, None] * displacement[..., None]

    s = torch.linspace(0., 1., along, device=device, dtype=dtype)
    sheath_center = stem_controls[1:] - tangent * torch.maximum(
        length.new_full((n,), collar_radius * 1.5), length * .04)[:, None]
    binormal = _unit(torch.cross(tangent, radial, dim=-1))
    circle_angle = (u - .5) * 2. * math.pi
    grow = _smoothstep(s / .08)
    circle_radius = stem_radius + (collar_radius - stem_radius) * grow
    cylinder = (sheath_center[:, None, None]
                + (radial[:, None, None] * circle_angle.cos()[None, None, :, None]
                   + binormal[:, None, None] * circle_angle.sin()[None, None, :, None])
                * circle_radius[None, :, None, None])
    # ``arc`` starts at zero on the stem surface and x**0.2 has an infinite
    # derivative there, so the base is held away from zero.
    unfold = _smoothstep(s / .22)[None, :] * (
        arc / max(.001, collar_radius * .5)).clamp(1e-6, 1.).pow(.2)
    p = cylinder * (1. - unfold[:, :, None, None]) + p * unfold[:, :, None, None]
    leaf_points = p.reshape(-1, 3)
    if not include_stem:
        return leaf_points
    theta = torch.linspace(0., 2. * math.pi, 8, device=device, dtype=dtype)[:-1]
    stem = stem_center[:, None] + stem_radius * torch.stack((
        theta.cos(), torch.zeros_like(theta), theta.sin()), -1)[None]
    return torch.cat((stem.reshape(-1, 3), leaf_points), 0)


def native_continuous_refine(leaves: list[dict], spacing: np.ndarray,
                             curves: np.ndarray, observation: np.ndarray,
                             height: float, device: torch.device,
                             steps: int = 80, learning_rate: float = .035,
                             stem_radius: float = .012, seed: int = 293
                             ) -> RefinedProgram:
    """Same bounded fit as R169, with native-style surface gradients."""
    torch.manual_seed(seed)
    base = _physical_arrays(leaves, spacing, curves, device)
    twist = torch.deg2rad(torch.tensor([float(x.get('leafTwist', 0.)) for x in leaves],
                                       device=device, dtype=torch.float32))
    inclination = torch.deg2rad(torch.tensor([
        float(x.get('stemInclinationDeg', 0.)) for x in leaves],
        device=device, dtype=torch.float32))
    n = len(leaves)
    attach_delta = torch.zeros(n, device=device, requires_grad=True)
    azimuth_delta = torch.zeros(n, device=device, requires_grad=True)
    length_log = torch.zeros(n, device=device, requires_grad=True)
    elevation_delta = torch.zeros(n, device=device, requires_grad=True)
    curve_delta = torch.zeros(n, 3, 3, device=device, requires_grad=True)
    parameters = [attach_delta, azimuth_delta, length_log, elevation_delta, curve_delta]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    obs = torch.as_tensor(observation, dtype=torch.float32, device=device)
    if len(obs) > 4096:
        generator = torch.Generator(device=device).manual_seed(seed)
        obs = obs[torch.randperm(len(obs), generator=generator, device=device)[:4096]]

    def values():
        length = (base['length'] * length_log.clamp(-.25, .25).exp()).clamp(.04, 1.4)
        elevation = base['elevation'] + elevation_delta.clamp(-.35, .35)
        azimuth = base['azimuth'] + azimuth_delta.clamp(-.7, .7)
        attachment = (base['attachment'] + attach_delta.clamp(-.12, .12)).clamp(0., height)
        curve = (base['curves'] + curve_delta.clamp(-.25, .25)).clamp(-.8, .8)
        return length, elevation, azimuth, attachment, curve

    history, nonfinite = [], 0
    for _ in range(steps):
        length, elevation, azimuth, attachment, curve = values()
        distances = torch.diff(torch.cat((attachment.new_zeros(1), attachment)))
        rendered = native_surface_points(length, base['width'], elevation, azimuth,
                                         distances, curve, base['taper'], height,
                                         stem_radius, twist, inclination)
        data_loss = proxy_chamfer(rendered, obs)
        if not torch.isfinite(data_loss):
            nonfinite += 1
            break
        prior = (.002 * (attach_delta / .05).square().mean()
                 + .001 * (azimuth_delta / .35).square().mean()
                 + .001 * (length_log / .15).square().mean()
                 + .001 * (elevation_delta / .18).square().mean()
                 + .0005 * (curve_delta / .12).square().mean())
        order = torch.relu(attachment[:-1] + .004 - attachment[1:]).mean()
        loss = data_loss + prior + .05 * order
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in parameters
                   if p.grad is not None):
            nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            break
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        with torch.no_grad():
            for parameter in parameters:
                torch.nan_to_num_(parameter, nan=0., posinf=0., neginf=0.)
        history.append(float(data_loss.detach()))

    if not history:  # the very first step was already non-finite
        with torch.no_grad():
            for parameter in parameters:
                parameter.zero_()
        history = [float('nan')]
    length, elevation, azimuth, attachment, curve = values()
    output_leaves = copy.deepcopy(leaves)
    safe = lambda value, fallback: (float(value) if np.isfinite(float(value))
                                    else float(fallback))
    for index, leaf in enumerate(output_leaves):
        leaf['leafLength'] = safe(length[index].detach().cpu(),
                                  base['length'][index].cpu())
        leaf['leafAngle'] = safe(torch.rad2deg(elevation[index]).detach().cpu(),
                                 np.degrees(float(base['elevation'][index].cpu())))
        leaf['leafAzimuthDeg'] = safe(
            torch.rad2deg(azimuth[index]).detach().cpu() % 360.,
            np.degrees(float(base['azimuth'][index].cpu())) % 360.)
    attach_np = np.nan_to_num(attachment.detach().cpu().numpy(),
                              nan=0., posinf=float(height), neginf=0.)
    attach_np = np.maximum.accumulate(attach_np + np.arange(n) * .002)
    output_spacing = np.maximum(np.diff(np.r_[0., attach_np]), .005)
    output_curves = np.nan_to_num(
        curve.detach().cpu().numpy().reshape(n, 9), nan=0.).clip(-.8, .8)
    corrections = {
        'nonfinite_steps': nonfinite,
        'attachment_abs_mean_m': float(attach_delta.detach().abs().mean().cpu()),
        'azimuth_abs_mean_deg': float(torch.rad2deg(azimuth_delta.detach().abs()).mean().cpu()),
        'length_scale_abs_mean': float((length_log.detach().exp() - 1).abs().mean().cpu()),
        'elevation_abs_mean_deg': float(torch.rad2deg(elevation_delta.detach().abs()).mean().cpu()),
        'curve_abs_mean': float(curve_delta.detach().abs().mean().cpu())}
    return RefinedProgram(output_leaves, output_spacing, output_curves,
                          history[0], history[-1], steps, corrections,
                          tuple(history))
