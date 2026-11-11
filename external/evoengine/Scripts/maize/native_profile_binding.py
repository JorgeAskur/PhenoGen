"""Apply the fitted shared profile; forward growth remains in the native C++ model.

Binding formulas are retained from the v2/v3 fitters. Only NumPy is required.
"""


import copy
import numpy as np


RATE = 10.0
TOLERANCE_M = 0.001


BASE_NAMES = ['emission_interval_days', 'organ_expansion_days', 'internode_length_m', 'future_leaf_length_m', 'observed_stem_duration_days', 'observed_stem_factor', 'observed_leaf_duration_days', 'lower_leaf_residual_factor', 'upper_leaf_residual_factor', 'leaf_curve_power', 'internode_curve_power', 'apex_phase_fraction', 'future_morphology_strength', 'insertion_angle_multiplier', 'total_phytomers']


TRAIT_EXTRA = ['leaf_expansion_days', 'lower_future_leaf_scale', 'upper_future_leaf_scale', 'observed_shape_strength', 'observed_shape_days', 'angle_curve_power', 'bending_development_power', 'bending_multiplier', 'gravity_compliance', 'emergence_angle_degrees', 'phyllotaxis_degrees', 'flag_leaf_length_scale', 'bending_along_power']


REFINEMENT_EXTRA = ['lower_plastochron_scale', 'upper_plastochron_scale', 'axiom_phase_blend', 'azimuth_offset_degrees', 'leaf_pose_duration_scale', 'leaf_lifespan_days', 'senescence_duration_days', 'senescence_droop_degrees', 'leaf_abscission_delay_days']


TRAIT_NAMES = BASE_NAMES + TRAIT_EXTRA
NAMES = TRAIT_NAMES + REFINEMENT_EXTRA


def arc(curve):
    return float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())


def merge(base, patch):
    result = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def resample_curve(q, n=25):
    q = np.array(q, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, q[:, k]) for k in range(3)])


def describe(curve):
    q = resample_curve(curve)
    r = q - q[0]
    segments = np.diff(q, axis=0)
    length = float(np.linalg.norm(segments, axis=1).sum())
    tangent = q[3] - q[0]
    horizontal = np.linalg.norm(tangent[[0, 2]])
    direction = tangent.copy()
    direction[1] = 0
    if np.linalg.norm(direction) < 1e-08:
        direction = r[-1] * np.array([1, 0, 1])
    direction /= max(np.linalg.norm(direction), 1e-12)
    side = np.array([-direction[2], 0, direction[0]])
    local = np.column_stack([r @ direction, r[:, 1], r @ side]) / max(length, 1e-09)
    unit = segments / np.maximum(np.linalg.norm(segments, axis=1)[:, None], 1e-12)
    turn = np.degrees(np.arccos(np.clip(np.sum(unit[1:] * unit[:-1], axis=1), -1, 1))).sum()
    return dict(curve=q, relative=r, shape=local, length=length, attachment_height=float(q[0, 1]), tip_height=float(q[-1, 1]), inclination=float(np.degrees(np.arctan2(tangent[1], horizontal))), azimuth=float(np.degrees(np.arctan2(direction[2], direction[0])) % 360), sag=float(q[:, 1].max() - q[-1, 1]), straightness=float(np.linalg.norm(r[-1]) / max(length, 1e-09)), turning=float(turn))


def patch_for(doc, x):
    p = dict(zip(BASE_NAMES, map(float, x)))
    dev = doc['development']
    axis = copy.deepcopy(dev['axes'][0])
    n = axis['next_rank']
    axis['remaining_phytomers'] = max(0, int(round(p['total_phytomers'])) - n)
    axis['apex_age_gdd'] = p['apex_phase_fraction'] * p['emission_interval_days'] * RATE
    state = {}
    for o in doc['axiom']['organs']:
        if o['kind'] == 'stem':
            factor = p['observed_stem_factor']
            duration = p['observed_stem_duration_days']
        else:
            rank = o['rank'] / max(n - 1, 1)
            factor = (1 - rank) * p['lower_leaf_residual_factor'] + rank * p['upper_leaf_residual_factor']
            duration = p['observed_leaf_duration_days'] * (0.7 + 0.6 * rank)
        state[o['id']] = dict(mature=False, age_since_maturity_days=0.0, remaining_maturation_gdd=duration * RATE, remaining_length_factor=factor, remaining_width_factor=1.0)
    curves = {}
    for name, power in [('leaf_blade_growth_curve', p['leaf_curve_power']), ('internode_elongation_curve', p['internode_curve_power'])]:
        entry = copy.deepcopy(doc['morphology']['parameters'][name])
        for point in entry['mean']['curve']['values_']:
            point[1] = float(np.clip(point[1], 0, 1) ** power)
        curves[name] = entry
    angle = copy.deepcopy(doc['morphology']['parameters']['leaf_insertion_angle'])
    angle['mean']['max_value'] *= p['insertion_angle_multiplier']
    curves['leaf_insertion_angle'] = angle
    return dict(development=dict(name='Genotype-shared native growth fit; empirical, conditional clock', calibrated=True, plastochron_gdd=p['emission_interval_days'] * RATE, organ_maturation_gdd=p['organ_expansion_days'] * RATE, internode_length_m=p['internode_length_m'], future_leaf_length_scale=p['future_leaf_length_m'] / doc['calibration_source']['template_arc_length_m'], future_leaf_width_scale=1.0, axes=[axis], observed_organs=state), morphology=dict(adaptation=dict(future_strength=p['future_morphology_strength']), parameters=curves))


def trait_patch(doc, values):
    p = dict(zip(TRAIT_NAMES, map(float, values)))
    result = patch_for(doc, values[:len(BASE_NAMES)])
    result['development'].update(leaf_maturation_gdd=p['leaf_expansion_days'] * RATE, future_leaf_length_profile=[[0.0, p['lower_future_leaf_scale']], [0.5, 1.0], [1.0, p['upper_future_leaf_scale']]], phyllotaxis_degrees=p['phyllotaxis_degrees'])
    result['morphology']['adaptation'].update(initial_strength=0.0, displacement_scale_m=0.0, observed_development_strength=p['observed_shape_strength'], observed_development_gdd=p['observed_shape_days'] * RATE, emergence_angle_degrees=p['emergence_angle_degrees'])
    curves = result['morphology']['parameters']
    for name, power in [('leaf_angle_development_curve', p['angle_curve_power']), ('leaf_bending_development_curve', p['bending_development_power']), ('bending_along_leaf', p['bending_along_power'])]:
        entry = copy.deepcopy(doc['morphology']['parameters'][name])
        for point in entry['mean']['curve']['values_']:
            point[1] = float(np.clip(point[1], 0, 1) ** power)
        curves[name] = entry
    bend = copy.deepcopy(doc['morphology']['parameters']['leaf_bending'])
    for key in ['min_value', 'max_value']:
        bend['mean'][key] *= p['bending_multiplier']
    curves['leaf_bending'] = bend
    curves['leaf_gravity_droop_compliance'] = dict(mean=p['gravity_compliance'], deviation=0.0)
    curves['flag_leaf_length_scale'] = dict(mean=p['flag_leaf_length_scale'], deviation=0.0)
    return result


def trait_bind(profile, base):
    if len(base['development']['axes']) != 1:
        raise ValueError('Only single-axis reconstructions were calibrated.')
    base = copy.deepcopy(base)
    axis = base['development']['axes'][0]
    template = next((o for o in base['axiom']['organs'] if o['id'] == axis['leaf_template_id']))
    base.setdefault('calibration_source', {})['template_arc_length_m'] = arc(np.array(template['centerline']))
    result = merge(base, trait_patch(base, [profile['parameters'][n] for n in TRAIT_NAMES]))
    result['environment'] = dict(name='10 assumed GDD/day; elapsed-time convention, not weather', temperature_c=18.0, water=1.0, light=1.0, nitrogen=1.0)
    result['name'] = profile['genotype'] + ' shared native leaf-development fit | ' + base['axiom'].get('phenotype_id', 'axiom')
    result['calibration'] = dict(genotype=profile['genotype'], shared_across_plants=True, parameters=profile['parameters'], physiology_calibrated=False, assumed_gdd_per_day=RATE, identity='Leaf rank matching is provisional; source IDs restart at each scan', unfitted=['width', 'stem radius', 'area', 'tassel', 'senescence', 'environment response'], native_extension='Optional separate leaf duration, future size by rank, and observed shape development')
    assert result['axiom'] == base['axiom'] and result['source_xml'] == base['source_xml']
    return result


def initial_phase(doc):
    axis = doc['development']['axes'][0]
    leaves = sorted([o for o in doc['axiom']['organs'] if o['kind'] == 'leaf'], key=lambda o: o['rank'])
    vector = 0j
    for leaf in leaves:
        t = describe(leaf['centerline'])
        q = t['curve']
        v = q[3] - q[0]
        horizontal = np.linalg.norm(v[[0, 2]]) / max(np.linalg.norm(v), 1e-12)
        vector += min(t['length'], 0.3) * horizontal * np.exp(1j * np.radians(t['azimuth'] - 180 * leaf['rank']))
    template = next((o for o in leaves if o['id'] == axis['leaf_template_id']))
    template_base = describe(template['centerline'])['azimuth']
    chord = np.degrees(np.arctan2(template['axis'][2], template['axis'][0]))
    return float(np.degrees(np.angle(vector)) + 180 * axis['next_rank'] - (template_base - chord)) if abs(vector) > 1e-09 else axis['initial_azimuth_degrees']


def refinement_patch(doc, x):
    p = dict(zip(NAMES, map(float, x)))
    result = trait_patch(doc, x[:len(TRAIT_NAMES)])
    dev = result['development']
    axis = dev['axes'][0]
    if not np.allclose(axis['axis'], [0, 1, 0], atol=1e-05):
        raise ValueError('Calibrated phase binding requires an upright axis')
    dev.update(plastochron_profile=[[0.0, p['lower_plastochron_scale']], [0.5, 1.0], [1.0, p['upper_plastochron_scale']]], leaf_pose_duration_scale=p['leaf_pose_duration_scale'], leaf_lifespan_days=p['leaf_lifespan_days'], senescence_duration_days=p['senescence_duration_days'], senescence_droop_degrees=p['senescence_droop_degrees'], leaf_abscission_delay_days=p['leaf_abscission_delay_days'])
    fraction = axis['next_rank'] / max(1, axis['next_rank'] + axis['remaining_phytomers'] - 1)
    factor = float(np.interp(fraction, [0, 0.5, 1], [p['lower_plastochron_scale'], 1, p['upper_plastochron_scale']]))
    axis['apex_age_gdd'] *= factor
    if p['axiom_phase_blend'] or p['azimuth_offset_degrees']:
        phase = doc['development']['axes'][0]['initial_azimuth_degrees']
        delta = (initial_phase(doc) - phase + 180) % 360 - 180
        axis['initial_azimuth_degrees'] = phase + p['axiom_phase_blend'] * delta + p['azimuth_offset_degrees']
    return result


def refinement_bind(profile, doc):
    result = trait_bind(profile, doc)
    source = doc
    if 'template_arc_length_m' not in doc.get('calibration_source', {}):
        source = copy.deepcopy(doc)
        source.setdefault('calibration_source', {})['template_arc_length_m'] = result['calibration_source']['template_arc_length_m']
    result = merge(result, refinement_patch(source, [profile['parameters'][n] for n in NAMES]))
    result['calibration'].update(native_extension='Optional rank-dependent emission, separate pose duration and leaf abscission delay', retention_interpretation='Empirical visible-leaf persistence; disappearance alone does not identify biological death', phase_binding='Genotype-shared blend/offset of directions inferred only from the initial axiom', protected_fit_tolerance_m=TOLERANCE_M, unfitted=['width', 'stem radius', 'area', 'tassel', 'environment response'], aging_interpretation='Aging/retention fit uses geometry and counts; physiological senescence and death are not independently measured')
    assert result['axiom'] == doc['axiom'] and result['source_xml'] == doc['source_xml']
    return result


def bind(profile, base):
    if profile.get("objective_version", 2) >= 3:
        return refinement_bind(profile, base)
    return trait_bind(profile, base)
