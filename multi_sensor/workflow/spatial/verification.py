"""Lightweight replay of measured residuals and source-packet checksums."""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import surround, targets
from .common import Geometry, digest, read, save


def snapshot(project):
    from . import settings
    return {'sensors': project['sensors'], 'boards': project['boards'],
            'surround': project['data']['surround'], 'targets': project['data']['targets'],
            'ground': project['base']['ground'], 'options': settings(project)}


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_sources(project, run_dir):
    run_dir = Path(run_dir)
    evidence = run_dir/'reports/calibration/evidence'
    files = sorted(path for path in evidence.rglob('*') if path.is_file())
    files.append(run_dir/'spatial_result.json')
    value = {'parameter_snapshot': snapshot(project), 'parameter_sha256': object_digest(snapshot(project)),
             'evidence_sha256': {str(path.relative_to(run_dir)): digest(path) for path in files},
             'algorithm_source_sha256': {path.name: digest(path) for path in sorted(Path(__file__).parent.glob('*.py'))},
             'raw_bag_extraction': True, 'solver_input_is_observations': True,
             'reference_bundle_used_for_fitting': False}
    save(run_dir/'reports/calibration/source_manifest.json', value)
    return value


def verify(project, run_dir):
    """Recompute target and checkerboard residuals without refitting any pose.

    Source checksums cover the numerical result and all retained observations.
    Original multi-GB bags are not rehashed here: their run-time SHA256 is retained
    in the input manifest; this entry point remains practical for UI verification.
    """
    from . import settings
    run_dir = Path(run_dir)
    evidence = run_dir/'reports/calibration/evidence'
    provenance = read(run_dir/'reports/calibration/source_manifest.json')
    if object_digest(snapshot(project)) != provenance['parameter_sha256']:
        raise ValueError('Spatial project inputs/options changed after extraction')
    for relative, expected in provenance['evidence_sha256'].items():
        if digest(run_dir/relative) != expected:
            raise ValueError('Spatial evidence or numerical result changed: ' + relative)
    for name, expected in provenance['algorithm_source_sha256'].items():
        if digest(Path(__file__).parent/name) != expected:
            raise ValueError('Spatial algorithm source changed: ' + name)
    result = read(run_dir/'spatial_result.json')
    geometry, options = Geometry(project), settings(project)
    scenes = read(evidence/'target_observations.json')['scenes']
    captures = {row['id']: row for row in project['data']['targets']}
    for scene in scenes:
        capture = captures[scene['capture_id']]
        if (scene['bag_path'], scene['lidar'], scene['primary']) != (capture['bag'], capture['lidar'], capture['camera']):
            raise ValueError('Target observation source differs from configured capture')
    replayed_targets = {}
    for key, solution in result['metrics']['targets'].items():
        camera, lidar = solution['camera'], solution['lidar']
        selected = [scene for scene in scenes if scene['lidar'] == lidar and scene['primary'] == camera]
        measured = targets.metrics(np.array(solution['T_camera_input'][camera]), selected, camera, geometry)[camera]
        stored = solution['training'][camera]
        for metric in ['rms_3d_mm', 'circle_reprojection_rms_px', 'circle_reprojection_p95_px']:
            np.testing.assert_allclose(measured[metric], stored[metric], atol=1e-7, rtol=1e-8)
        replayed_targets[key] = {metric: measured[metric] for metric in ['rms_3d_mm', 'circle_reprojection_rms_px']}
    replayed_cameras = {}
    camera_solution = result['metrics']['surround']
    if project['data']['surround']:
        objects = surround.board_objects(project)
        raw = surround.load_observations(project, evidence, geometry)
        observations = surround.identity_consensus(raw, options)
        cameras = {name: np.array(value['T_camera_anchor']) for name, value in camera_solution['cameras'].items()}
        for label, chosen in [('training_transfer_validation', [row for row in observations if not row['holdout']]),
                              ('holdout_transfer_validation', [row for row in observations if row['holdout']])]:
            recomputed = surround.evaluate(geometry, objects, cameras, chosen)
            for bag, values in recomputed.items():
                stored = camera_solution[label][bag]
                assert values['frames'] == stored['frames']
                for metric in ['bidirectional_transfer_rms_px', 'median_px', 'p95_px']:
                    np.testing.assert_allclose(values[metric], stored[metric], atol=1e-7, rtol=1e-8)
            replayed_cameras[label] = recomputed
    output = {'status': 'passed', 'source_packet_checksums_verified': True,
              'measured_residuals_recomputed': True, 'optimizer_run_during_verification': False,
              'target_residuals': replayed_targets, 'surround_residuals': replayed_cameras,
              'raw_input_sha256_rechecked': False,
              'scope': 'Replays retained measured image/cloud observations and verifies source/result hashes. Does not claim independent absolute accuracy or rehash every original bag.'}
    save(run_dir/'reports/calibration/verification.json', output)
    return output
