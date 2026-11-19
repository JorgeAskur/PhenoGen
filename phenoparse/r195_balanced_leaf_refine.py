"""Second-stage refinement with fixed local point-to-leaf correspondence."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .r14_reconstruct import canonical, yaw
from .r169_continuous_refine import (RefinedProgram, _nearest_mean,
                                     _physical_arrays, _realistic_shape_penalty,
                                     base_angle_penalty, bend_penalty, native_corrections,
                                     native_of, native_shape, proxy_chamfer, ribbon_points,
                                     store_native)
from .r353_native_leaf import native_penalty
from .r218_view_free_space import ViewFreeSpace, view_free_space_loss


STEM_POINTS = 48 * 7
LEAF_POINTS = 24 * 5


def leaf_ribbons(length, width, elevation, azimuth, attachment, curves,
                 taper, height, stem_radius=.012,
                 spline_proxy: str = "linear", **native) -> torch.Tensor:
    rendered = ribbon_points(length, width, elevation, azimuth, attachment,
                             curves, taper, height, stem_radius,
                             spline_proxy=spline_proxy, **native)
    return rendered[STEM_POINTS:].reshape(len(length), LEAF_POINTS, 3)


def whorl_leaf_indices(attachments: np.ndarray, height: float,
                       minimum: int = 2, maximum: int = 5,
                       span_fraction: float = .12) -> np.ndarray:
    """Return the terminal attachment group treated as the plant whorl."""
    values = np.asarray(attachments, dtype=float)
    if len(values) < minimum:
        return np.arange(len(values), dtype=np.int64)
    span = max(.06, span_fraction * float(height))
    selected = np.flatnonzero(values >= values.max() - span)
    if len(selected) < minimum:
        selected = np.arange(len(values) - minimum, len(values))
    if len(selected) > maximum:
        selected = selected[-maximum:]
    return selected.astype(np.int64)


def to_frame(points: np.ndarray, frame: str) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if frame == "canonical":
        return canonical(points)
    if frame == "given":
        return points
    raise ValueError(f"unknown observation frame {frame!r}")


@torch.no_grad()
def assign_observations(base: dict[str, torch.Tensor], observation: np.ndarray,
                        height: float, yaw_deg: float, device: torch.device,
                        seed: int, dustbin_m: float = .10,
                        max_points: int = 4096,
                        points_per_leaf: int = 256,
                        spline_proxy: str = "linear",
                        frame: str = "canonical",
                        instance_owner: np.ndarray | None = None,
                        instance_match_m: float = .08,
                        matches: dict | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Assign each foliage point to one leaf or the distance dustbin.

    ``frame="given"`` (R308) keeps the observation where it was supplied, with
    the stem base at the origin as the count stage fits it, instead of
    re-centring on the leaf-biased ``canonical`` median.

    R360: with ``instance_owner`` (per observation row, the detected leaf
    instance it belongs to, or -1), leaves and instances are matched one to
    one by the median distance from the instance's points to the leaf
    (Hungarian, accepted under ``instance_match_m``). A matched leaf's points
    are its instance's points, tip included; two leaves can never share one.
    Unmatched leaves keep the nearest-leaf assignment over the points that
    belong to no instance. ``matches``, when given, receives {leaf: instance}.
    """
    transformed = yaw(to_frame(observation, frame), -yaw_deg)
    radial = np.linalg.norm(transformed[:, [0, 2]], axis=1)
    keep = (radial > .03) & (transformed[:, 1] > .025 * height)
    transformed = transformed[keep]
    point_instance = (np.asarray(instance_owner)[keep] if instance_owner is not None
                      else np.full(len(transformed), -1))
    rng = np.random.default_rng(seed)
    if len(transformed) > max_points:
        pick = rng.choice(len(transformed), max_points, replace=False)
        transformed, point_instance = transformed[pick], point_instance[pick]
    obs = torch.as_tensor(transformed, dtype=torch.float32, device=device)
    model = leaf_ribbons(base["length"], base["width"], base["elevation"],
                         base["azimuth"], base["attachment"], base["curves"],
                         base["taper"], height, spline_proxy=spline_proxy,
                         **native_of(base))
    distance = torch.cdist(obs, model.reshape(-1, 3)).reshape(len(obs), len(model), -1)
    distance = distance.amin(-1)
    leaf_instance = (match_instances(distance, point_instance, instance_match_m)
                     if instance_owner is not None else {})
    if matches is not None:
        matches.update(leaf_instance)
    point_instance_t = torch.as_tensor(point_instance, device=device)
    free = point_instance_t < 0
    if leaf_instance:
        # matched leaves take no free points; unmatched ones share the points
        # no instance claims
        blocked = torch.zeros(len(model), dtype=torch.bool, device=device)
        blocked[list(leaf_instance)] = True
        distance = distance.masked_fill(blocked[None], float("inf"))
    best_distance, owner = distance.min(-1)
    groups = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for leaf_index in range(len(model)):
        if leaf_index in leaf_instance:
            mask = point_instance_t == leaf_instance[leaf_index]
        else:
            mask = (owner == leaf_index) & (best_distance <= dustbin_m)
            if instance_owner is not None:
                mask = mask & free
        index = torch.nonzero(mask, as_tuple=False).flatten()
        if len(index) > points_per_leaf:
            order = torch.randperm(len(index), generator=generator, device=device)
            index = index[order[:points_per_leaf]]
        groups.append(obs[index])
    return obs, groups


def match_instances(distance: torch.Tensor, point_instance: np.ndarray,
                    threshold: float) -> dict[int, int]:
    """One-to-one leaf-instance matches by median point-to-leaf distance (R360).

    ``distance`` is (points, leaves). Returns {leaf index: instance id}.
    """
    from scipy.optimize import linear_sum_assignment
    ids = [int(k) for k in np.unique(point_instance[point_instance >= 0])]
    if not ids:
        return {}
    d = distance.detach().cpu().numpy()
    cost = np.stack([np.median(d[point_instance == k], axis=0) for k in ids])  # (instances, leaves)
    rows, cols = linear_sum_assignment(np.minimum(cost, 2 * threshold))
    return {int(c): ids[r] for r, c in zip(rows, cols) if cost[r, c] < threshold}


@torch.no_grad()
def partial_centerline_targets(base: dict[str, torch.Tensor],
                               groups: list[torch.Tensor], height: float,
                               stem_radius: float = .012,
                               min_bin_points: int = 5,
                               min_bins: int = 3,
                               spline_proxy: str = "linear"
                               ) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Estimate centerline anchors only where an assigned leaf is observed."""
    ribbons = leaf_ribbons(base["length"], base["width"], base["elevation"],
                           base["azimuth"], base["attachment"], base["curves"],
                           base["taper"], height, stem_radius, spline_proxy,
                           **native_of(base))
    centerlines = ribbons.reshape(len(ribbons), 24, 5, 3).mean(2)
    targets: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for leaf_index, group in enumerate(groups):
        if len(group) < min_bin_points * min_bins:
            targets.append(None)
            continue
        owner = torch.cdist(group, centerlines[leaf_index]).argmin(-1)
        indices, points = [], []
        for along_index in range(1, 24):
            selected = group[owner == along_index]
            if len(selected) >= min_bin_points:
                indices.append(along_index)
                points.append(selected.median(0).values)
        if len(indices) < min_bins:
            targets.append(None)
        else:
            targets.append((torch.as_tensor(indices, device=group.device,
                                             dtype=torch.long),
                            torch.stack(points)))
    return targets


def balanced_continuous_refine(leaves: list[dict], spacing: np.ndarray,
                               curves: np.ndarray, observation: np.ndarray,
                               height: float, device: torch.device,
                               yaw_deg: float = 0., steps: int = 80,
                               learning_rate: float = .025,
                               stem_radius: float = .012,
                               balanced_weight: float = 1.,
                               min_support: int = 16,
                               whorl_soft: bool = False,
                               whorl_temperature_m: float = .018,
                               whorl_dustbin_m: float = .10,
                               whorl_span_fraction: float = .12,
                               whorl_shared_weight: float = .0015,
                               whorl_separation_weight: float = .001,
                               trajectory_weight: float = 0.,
                               trajectory_min_bin_points: int = 5,
                               trajectory_view_observations: list[np.ndarray] | None = None,
                               anchor_targets: list[tuple[torch.Tensor,
                                                          torch.Tensor,
                                                          float] | None] | None = None,
                               anchor_weight: float = 0.,
                               view_consistency: ViewFreeSpace | None = None,
                               view_weight: float = 0.,
                               seed: int = 195,
                               spline_proxy: str = "linear",
                               shape_basis=None,
                               shape_mean=None,
                               observation_frame: str = "canonical",
                               fit_width: bool = False, schedule: str = "joint",
                               architecture_fraction: float = 1 / 3,
                               curve_limit: float = .8, curve_step: float = .16,
                               shape_prior=None, base_angle_target=None,
                               base_angle_weight: float = 0.,
                               bend_weight: float = 0.,
                               native_prior=None, droop_step: float = 40.,
                               exponent_step: float = .3, side_step: float = 30.,
                               observation_owner: np.ndarray | None = None,
                               instance_match_m: float = .08,
                               blade_skeletons: dict | None = None,
                               blade_weight: float = 0.) -> RefinedProgram:
    """Refine a program while weighting every supported leaf equally.

    ``fit_width`` and ``schedule="staged"`` are the R312 options described in
    ``r169_continuous_refine.continuous_refine``; both are off by default.
    R353: native leaves fit droopiness, droop exponent and sideways bend
    instead of curves, as there. R360: ``observation_owner`` gives each
    observation row its detected leaf instance (or -1); see
    ``assign_observations``. Whorl leaves matched to an instance then fit their
    instance's points instead of the whorl's soft assignment.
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
    instance_matches: dict[int, int] = {}
    all_obs, groups = assign_observations(base, observation, height, yaw_deg,
                                          device, seed, spline_proxy=spline_proxy,
                                          frame=observation_frame,
                                          instance_owner=observation_owner,
                                          instance_match_m=instance_match_m,
                                          matches=instance_matches)
    blade = None
    if blade_weight > 0 and blade_skeletons:
        # R372: each leaf follows its detected leaf's skeleton where visible
        from .r372_blade_targets import blade_targets
        blade = blade_targets(base, blade_skeletons, height, stem_radius, spline_proxy,
                              matches=instance_matches or None)
    trajectory_targets = (partial_centerline_targets(
        base, groups, height, stem_radius,
        min_bin_points=trajectory_min_bin_points,
        spline_proxy=spline_proxy)
        if trajectory_weight > 0 else [None] * len(groups))
    if trajectory_weight > 0 and trajectory_view_observations is not None:
        trees = []
        for view in trajectory_view_observations:
            transformed = yaw(to_frame(view, observation_frame), -yaw_deg)
            trees.append(cKDTree(transformed))
        filtered = []
        for group, target in zip(groups, trajectory_targets):
            if target is None or len(trees) < 2:
                filtered.append(None)
                continue
            indices, positions = target
            xyz = positions.detach().cpu().numpy()
            support = np.stack([tree.query(xyz, k=1)[0] <= .03 for tree in trees])
            keep = support.sum(0) >= 2
            if int(keep.sum()) < 3:
                filtered.append(None)
                continue
            confidence = min(1., len(group) / 128.) * float(
                support[:, keep].mean())
            mask = torch.as_tensor(keep, device=indices.device)
            filtered.append((indices[mask], positions[mask], confidence))
        trajectory_targets = filtered
    if anchor_targets is None:
        anchor_targets = [None] * len(groups)
    if len(anchor_targets) != len(groups):
        raise ValueError("anchor target count must match the leaf count")
    if view_weight > 0 and view_consistency is None:
        raise ValueError("view_consistency is required when view_weight > 0")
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

    def values():
        length = (base["length"] * length_log.clamp(-.18, .18).exp()).clamp(.04, 1.4)
        elevation = base["elevation"] + elevation_delta.clamp(-.26, .26)
        azimuth = base["azimuth"] + azimuth_delta.clamp(-.5, .5)
        attachment = (base["attachment"] + attach_delta.clamp(-.08, .08)).clamp(0, height)
        curve = (base["curves"] + curve_offset().clamp(-curve_step, curve_step)
                 ).clamp(-curve_limit, curve_limit)
        return length, elevation, azimuth, attachment, curve

    history = []
    whorl = (whorl_leaf_indices(base["attachment"].detach().cpu().numpy(), height,
                                span_fraction=whorl_span_fraction)
             if whorl_soft else np.zeros(0, dtype=np.int64))
    # R360: a whorl leaf matched to a detected instance fits that instance
    whorl = np.asarray([i for i in whorl if int(i) not in instance_matches], dtype=np.int64)
    whorl_set = set(int(index) for index in whorl)
    supported = [index for index, group in enumerate(groups)
                 if len(group) >= min_support and index not in whorl_set]
    whorl_groups = [groups[int(index)] for index in whorl if len(groups[int(index)])]
    whorl_obs = (torch.cat(whorl_groups, dim=0) if whorl_groups
                 else all_obs.new_zeros((0, 3)))
    initial_view_loss = None
    for step in range(steps):
        length, elevation, azimuth, attachment, curve = values()
        ribbons = leaf_ribbons(length, width(), elevation, azimuth,
                               attachment, curve, base["taper"], height,
                               stem_radius, spline_proxy, **shape())
        rendered = ribbon_points(length, width(), elevation, azimuth,
                                 attachment, curve, base["taper"], height,
                                 stem_radius, spline_proxy=spline_proxy, **shape())
        if initial_view_loss is None and view_consistency is not None:
            with torch.no_grad():
                initial_view_loss = float(view_free_space_loss(
                    rendered, view_consistency, yaw_deg)[0].cpu())
        global_loss = proxy_chamfer(rendered, all_obs)
        local_terms = []
        trajectory_terms = []
        for leaf_index in supported:
            local_terms.append(.35 * _nearest_mean(ribbons[leaf_index], groups[leaf_index])
                               + .65 * _nearest_mean(groups[leaf_index], ribbons[leaf_index]))
            target = trajectory_targets[leaf_index]
            if target is not None:
                indices, target_points = target[:2]
                confidence = float(target[2]) if len(target) == 3 else 1.
                centerline = ribbons[leaf_index].reshape(24, 5, 3).mean(1)
                trajectory_terms.append(confidence * F.smooth_l1_loss(
                    centerline[indices], target_points, beta=.02))
        anchor_terms = []
        if anchor_weight > 0:
            for leaf_index, target in enumerate(anchor_targets):
                if target is None:
                    continue
                indices, target_points, confidence = target
                centerline = ribbons[leaf_index].reshape(24, 5, 3).mean(1)
                anchor_terms.append(float(confidence) * F.smooth_l1_loss(
                    centerline[indices], target_points, beta=.02))
        whorl_loss = global_loss.new_zeros(())
        whorl_regularizer = global_loss.new_zeros(())
        if len(whorl) and len(whorl_obs) >= min_support:
            whorl_index = torch.as_tensor(whorl, device=device, dtype=torch.long)
            whorl_ribbons = ribbons[whorl_index]
            distance = torch.cdist(
                whorl_obs, whorl_ribbons.reshape(-1, 3)).reshape(
                    len(whorl_obs), len(whorl), LEAF_POINTS).amin(-1)
            dustbin = distance.new_full((len(distance), 1), whorl_dustbin_m)
            probability = torch.softmax(
                -torch.cat([distance, dustbin], dim=1) / whorl_temperature_m, dim=1)
            leaf_probability = probability[:, :-1]
            per_leaf = ((leaf_probability * distance).sum(0)
                        / leaf_probability.sum(0).clamp(min=1e-6))
            reverse = torch.stack([
                _nearest_mean(whorl_ribbons[index], whorl_obs)
                for index in range(len(whorl))])
            whorl_loss = .65 * per_leaf.mean() + .35 * reverse.mean()
            mass = leaf_probability.sum(0)
            normalized_mass = mass / mass.sum().clamp(min=1e-6)
            capacity = .004 * ((normalized_mass - 1. / len(whorl)) ** 2).mean()
            whorl_attachment = attachment[whorl_index]
            shared = ((whorl_attachment - whorl_attachment.mean()) / .04).square().mean()
            whorl_azimuth = azimuth[whorl_index]
            if len(whorl) > 1:
                difference = whorl_azimuth[:, None] - whorl_azimuth[None, :]
                upper = torch.triu(torch.ones_like(difference, dtype=torch.bool), diagonal=1)
                separation = torch.relu(
                    torch.cos(difference[upper]) - np.cos(np.deg2rad(20.))).mean()
            else:
                separation = global_loss.new_zeros(())
            whorl_regularizer = (capacity + whorl_shared_weight * shared
                                 + whorl_separation_weight * separation)
        if local_terms:
            weighted_local = torch.stack(local_terms).sum()
        else:
            weighted_local = global_loss.new_zeros(())
        local_denominator = len(local_terms)
        if len(whorl) and len(whorl_obs) >= min_support:
            weighted_local = weighted_local + len(whorl) * whorl_loss
            local_denominator += len(whorl)
        local_loss = weighted_local / max(local_denominator, 1)
        trajectory_loss = (torch.stack(trajectory_terms).mean()
                           if trajectory_terms else global_loss.new_zeros(()))
        anchor_loss = (torch.stack(anchor_terms).mean()
                       if anchor_terms else global_loss.new_zeros(()))
        view_loss = (view_free_space_loss(rendered, view_consistency, yaw_deg)[0]
                     if view_weight > 0 else global_loss.new_zeros(()))
        prior = (.0025 * (attach_delta / .04).square().mean()
                 + .0015 * (azimuth_delta / .3).square().mean()
                 + .001 * (length_log / .12).square().mean()
                 + .001 * (elevation_delta / .15).square().mean()
                 + (.0007 * (native_delta / .1).square().mean() if native
                    else .0007 * (curve_offset() / .1).square().mean()))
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
        if blade is not None:
            from .r372_blade_targets import blade_loss
            global_loss = global_loss + blade_weight * blade_loss(ribbons, blade)
        loss = (global_loss + balanced_weight * local_loss
                + trajectory_weight * trajectory_loss + anchor_weight * anchor_loss
                + view_weight * view_loss
                + prior + .06 * order
                + whorl_regularizer)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if architecture_steps:
            for p in (leaf_parameters if step < architecture_steps else architecture):
                p.grad = None
        torch.nn.utils.clip_grad_norm_(parameters, 1.); optimizer.step()
        history.append(float((global_loss + balanced_weight * local_loss).detach()))

    length, elevation, azimuth, attachment, curve = values()
    if view_consistency is not None:
        with torch.no_grad():
            final_rendered = ribbon_points(
                length, width(), elevation, azimuth, attachment,
                curve, base["taper"], height, stem_radius,
                spline_proxy=spline_proxy, **shape())
            final_view_loss = float(view_free_space_loss(
                final_rendered, view_consistency, yaw_deg)[0].cpu())
    else:
        final_view_loss = 0.
    output_leaves = copy.deepcopy(leaves)
    for index, leaf in enumerate(output_leaves):
        leaf["leafLength"] = float(length[index].detach().cpu())
        leaf["leafAngle"] = float(torch.rad2deg(elevation[index]).detach().cpu())
        leaf["leafAzimuthDeg"] = float(torch.rad2deg(azimuth[index]).detach().cpu() % 360.)
        if fit_width:
            leaf["leafWidth"] = float(width()[index].detach().cpu())
        if native:
            store_native(leaf, shape(), index)
    attach_np = attachment.detach().cpu().numpy()
    attach_np = np.maximum.accumulate(attach_np + np.arange(n) * .002)
    output_spacing = np.maximum(np.diff(np.concatenate([[0.], attach_np])), .005)
    output_curves = curve.detach().cpu().numpy().reshape(n, 9)
    support = [len(group) for group in groups]
    corrections = {
        "supported_leaves": len(supported) + (len(whorl) if len(whorl_obs) >= min_support else 0),
        "support_points": support,
        "trajectory_supported_leaves": int(sum(
            target is not None for target in trajectory_targets)),
        "trajectory_weight": float(trajectory_weight),
        "anchor_supported_leaves": int(sum(x is not None for x in anchor_targets)),
        "anchor_weight": float(anchor_weight),
        "view_weight": float(view_weight),
        "view_loss_initial_m": initial_view_loss,
        "view_loss_final_m": final_view_loss,
        "dustbin_points": int(len(all_obs) - sum(support)),
        "instance_matched_leaves": len(instance_matches),
        "whorl_soft": bool(whorl_soft), "whorl_indices": whorl.tolist(),
        "whorl_points": int(len(whorl_obs)),
        "attachment_abs_mean_m": float(attach_delta.detach().abs().mean().cpu()),
        "azimuth_abs_mean_deg": float(torch.rad2deg(azimuth_delta.detach().abs()).mean().cpu()),
        "length_scale_abs_mean": float((length_log.detach().exp() - 1).abs().mean().cpu()),
        "elevation_abs_mean_deg": float(torch.rad2deg(elevation_delta.detach().abs()).mean().cpu()),
        "curve_abs_mean": float(curve_offset().detach().abs().mean().cpu())}
    if native:
        corrections.update(native_corrections(base, shape()))
    if fit_width:
        corrections["width_scale_abs_mean"] = float(
            (width_log.detach().clamp(-.3, .3).exp() - 1).abs().mean().cpu())
    return RefinedProgram(output_leaves, output_spacing, output_curves,
                          history[0], history[-1], steps, corrections)
