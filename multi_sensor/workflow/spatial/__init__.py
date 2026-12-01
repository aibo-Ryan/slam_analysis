"""Reusable raw-bag spatial calibration, with no installation-specific paths.

The stages are checkerboard camera bundle adjustment, independent multi-scan
lidar holes plus marker-corner bundle adjustment, graph composition, and held-out
image/plane checks. Ground supplies a reference posture, not a fixed robot height.
"""
import copy
from pathlib import Path

import numpy as np
import yaml

from . import image_holes, planes, surround, targets, report
from .common import angle_degrees, apply, digest, graph_poses, read, save


def defaults():
    return {
        'surround_clock': 'record', 'pair_tolerance_s': .045, 'pair_interval_s': .95,
        'checker_scale': .6, 'holdout_every': 5, 'workers': 6,
        'checker_classic_fallback': True,
        'surround_anchor_camera': None, 'identity_consensus': 'training',
        'checker_min_complete_pairs': 5, 'surround_max_nfev': 100,
        'surround_bundle_robust_scale_px': 1.5, 'surround_cross_validation': True,
        'target_image_window_s': .5, 'target_window_half_s': 1.,
        'target_roi_margin_m': [.65, .9, .75], 'target_plane_seed': 31,
        'target_min_roi_points': 120, 'target_plane_subsample': 6000,
        'target_plane_iterations': 400, 'target_plane_hint_min_dot': .85,
        'target_plane_threshold_m': .009, 'target_plane_refine_threshold_m': .012,
        'target_surface_threshold_m': .015, 'target_voxel_m': .002,
        'target_disk_search_half_m': .18, 'target_disk_grid_samples': 181,
        'target_boundary_outer_m': .19, 'target_boundary_sectors': 48,
        'target_boundary_min_sectors': 18, 'target_empty_disk_min_m': .06,
        'target_fit_radius_range_m': [.07, .17], 'target_circle_center_shift_m': .05,
        'target_circle_robust_scale_m': .005,
        'target_orientation_hint_max_error_deg': 90., 'target_center_sigma_m': .01,
        'target_marker_sigma_px': .7, 'target_bundle_robust_scale': 2.,
        'target_max_nfev': 160, 'target_min_bags': 3, 'target_cross_validation': True,
        'image_circle_robust_scale_m': .001, 'image_hole_search_radius_m': .18,
        'image_hole_radius_range_m': [.075, .175], 'image_hole_center_gate_m': .065,
        'image_hole_min_coverage': .65, 'image_hole_max_boundary_rms_m': .004,
        'plane_seed': 71, 'ground_hint_min_dot': .9, 'ground_plane_threshold_m': .012,
        'common_plane_fraction': .5, 'common_plane_rois': [], 'shared_plane_patches': [],
        'graph_loop_max_rotation_deg': 2., 'graph_loop_max_translation_m': .05,
    }


def settings(project):
    options = defaults()
    options.update(copy.deepcopy(project.get('options', {}).get('spatial', {})))
    if options['surround_clock'] not in ['record', 'header']:
        raise ValueError('surround_clock must be record or header')
    if options['identity_consensus'] not in ['training', 'all']:
        raise ValueError('identity_consensus must be training or all')
    if options['workers'] < 1 or options['holdout_every'] < 2 or options['pair_interval_s'] <= 0:
        raise ValueError('Invalid spatial sampling/worker options')
    return options


def evidence_directory(run_dir):
    return Path(run_dir)/'reports/calibration/evidence'


def extract(project, run_dir, progress=print, cancel_check=lambda: None):
    """Read source bags and generate fresh image, cloud and plane observations."""
    options = settings(project)
    evidence = evidence_directory(run_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    parameters = evidence/'parameters'
    parameters.mkdir(exist_ok=True)
    (parameters/'target_board.yaml').write_text(yaml.safe_dump(project['boards']['target'], sort_keys=False))
    save(parameters/'spatial_options.json', options)
    save(parameters/'sensor_inputs.json', project['sensors'])
    cameras = surround.extract(project, evidence, options, progress, cancel_check)
    target = targets.extract(project, evidence, options, progress, cancel_check)
    ground = planes.extract(project, evidence, options, progress, cancel_check, target['scenes'])
    image_holes.extract(project, evidence, options, progress, cancel_check)
    return {'surround': cameras, 'target_scenes': len(target['scenes']),
            'target_failures': target['failures'], 'valid_ground_planes': ground['valid_planes']}


def solve(project, run_dir, progress=print, cancel_check=lambda: None):
    """Fit only freshly extracted observations; output a relative sensor graph."""
    options, evidence = settings(project), evidence_directory(run_dir)
    cameras = surround.solve(project, evidence, options, progress, cancel_check)
    lidar = targets.solve(project, evidence, options, progress, cancel_check)
    edges = cameras['edges'] + lidar['edges']
    reference = project['base']['reference_sensor']
    poses = graph_poses(reference, edges)
    required = {name for name, sensor in project['sensors'].items()
                if sensor.get('enabled', True) and sensor['kind'] in ['lidar', 'camera']}
    if not required.issubset(poses):
        raise ValueError('Spatial calibration graph is disconnected: ' + ', '.join(sorted(required-set(poses))))
    loops = []
    for edge in edges:
        target, source = edge['target'], edge['source']
        predicted = np.linalg.inv(poses[target]) @ poses[source]
        observed = np.array(edge['T_target_source'])
        error = {'edge': edge['id'], 'rotation_deg': angle_degrees(predicted[:3, :3] @ observed[:3, :3].T),
                 'translation_m': float(np.linalg.norm(predicted[:3, 3]-observed[:3, 3]))}
        loops.append(error)
        if error['rotation_deg'] > options['graph_loop_max_rotation_deg'] or error['translation_m'] > options['graph_loop_max_translation_m']:
            raise ValueError('Independent fitted edges disagree around graph loop: ' + edge['id'])
    ground_summary = read(evidence/'planes/ground_summary.json')
    ground = ground_summary['reference']
    ground_sensor = ground['sensor']
    T = poses[ground_sensor]
    normal = T[:3, :3] @ np.array(ground['normal'])
    offset = ground['offset'] - float(normal @ T[:3, 3])
    result = {'reference_sensor': reference, 'T_reference_sensor': {name: T.tolist() for name, T in poses.items()},
              'ground': {'normal_reference': normal.tolist(), 'offset_reference_m': offset,
                         'origin_reference_m': apply(T, np.array(ground['origin'])[None])[0].tolist(),
                         'sensor': ground_sensor, 'bag': ground['bag'], 'fraction': ground['fraction'],
                         'record_stamp': ground['record_stamp'], 'fit_rms_m': ground['fit_rms_m'],
                         'evaluation_rms_m': ground['evaluation_rms_m'],
                         'definition': 'floor normal pointing away from the floor toward the configured lidar origin'},
              'metrics': {'surround': cameras.get('result', {}), 'targets': lidar['solutions'], 'graph_edge_consistency': loops},
              'edges': edges,
              'method': 'staged fixed-intrinsics camera bundle then lidar-camera target bundles; no joint global six-sensor fit',
              'input_cloud_policy': 'Use configured per-topic input coordinates exactly; no implicit driver transform',
              'status': 'engineering_candidate', 'absolute_accuracy_independently_accepted': False}
    if ground_summary.get('selection') == 'automatic_front_lidar':
        source = ground_summary['axis_source']
        forward = T[:3,:3] @ ground_summary['forward_axis_input'] if source == 'project_axes' else poses[source][:3,2]
        result['ground'].update(selection='automatic_front_lidar', forward_axis_reference=forward.tolist(),
                                forward_source=source)
    save(evidence/'relative_graph_solution.json', result)
    return result


def validate(project, run_dir, spatial_result=None, progress=print, cancel_check=lambda: None):
    options, evidence = settings(project), evidence_directory(run_dir)
    if spatial_result is None:
        spatial_result = read(evidence/'relative_graph_solution.json')
    poses = {name: np.array(T) for name, T in spatial_result['T_reference_sensor'].items()}
    direct = image_holes.evaluate(project, evidence, options, progress, cancel_check)
    plane_result = planes.evaluate(project, evidence, poses, options, progress, cancel_check)
    return {'direct_image_holes': direct['summary'], 'planes': plane_result,
            'independent_recording_validation': False,
            'limits': 'Held-out recordings/frames, direct image holes and unused scene planes assess different errors. They do not constitute surveyed absolute ground truth.'}


def run(project, run_dir, progress=print, cancel_check=lambda: None):
    """Complete raw-bag stage used by both the CLI worker and UI."""
    run_dir = Path(run_dir)
    cancel_check()
    progress('Extracting fresh raw-bag spatial observations')
    extraction = extract(project, run_dir, progress, cancel_check)
    progress('Solving camera and lidar target transforms')
    result = solve(project, run_dir, progress, cancel_check)
    result['validation'] = validate(project, run_dir, result, progress, cancel_check)
    result['extraction'] = extraction
    manifest = run_dir/'manifest.json'
    if manifest.exists():
        inputs = read(manifest).get('inputs', {})
    else:
        bags = {row['bag'] for records in project['data'].values() for row in records}
        if not project['base']['ground'].get('auto'):
            bags.add(project['base']['ground']['bag'])
        inputs = {}
        for path in sorted(bags):
            cancel_check()
            inputs[path] = {'sha256': digest(path), 'bytes': Path(path).stat().st_size}
    save(evidence_directory(run_dir)/'input_sha256.json', inputs)
    cancel_check()
    save(run_dir/'spatial_result.json', result)
    report.render(project, run_dir, result, cancel_check)
    from .verification import write_sources
    write_sources(project, run_dir)
    progress('Spatial calibration complete: ' + str(run_dir/'spatial_result.json'))
    return {'status': result['status'], 'sensors': sorted(result['T_reference_sensor']),
            'target_scenes': extraction['target_scenes'], 'output': str(run_dir/'spatial_result.json')}


def verify(project, run_dir):
    from .verification import verify as replay
    return replay(project, run_dir)
