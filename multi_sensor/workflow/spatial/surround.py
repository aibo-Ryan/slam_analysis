"""Raw common-view chessboards and fixed-intrinsics camera graph adjustment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .common import (Geometry, angle_degrees, apply, decode_image, header_stamp,
                     read, save, transform)


def matrix(value):
    return transform(cv2.Rodrigues(value[:3])[0], value[3:])


def vector(T):
    return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]


def board_objects(project):
    board = project['boards']['checkerboard']
    objects = np.zeros((board['cols']*board['rows'], 3))
    objects[:, :2] = np.mgrid[0:board['cols'], 0:board['rows']].T.reshape(-1, 2)*board['square_size_m']
    return objects


def detect(job):
    metadata, payload, compressed, pattern, scale, expected, classic_fallback = job
    cv2.setNumThreads(1)
    if compressed:
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        image = payload
    if image is None or tuple(image.shape[1::-1]) != tuple(expected):
        raise ValueError('Chessboard image dimensions differ from camera intrinsics')
    small = cv2.resize(image, None, fx=scale, fy=scale)
    found, corners = cv2.findChessboardCornersSB(small, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        corners = corners / scale
    elif classic_fallback:
        found, corners = cv2.findChessboardCorners(image, pattern,
                            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        cv2.cornerSubPix(image, corners, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 30, .001))
        metadata['corners'] = corners.reshape(-1, 2).tolist()
    metadata.update(found=bool(found), shape=list(image.shape))
    return metadata


def extract(project, evidence, options, progress, cancel_check):
    import rosbag
    geometry = Geometry(project)
    board = project['boards']['checkerboard']
    output = Path(evidence)/'surround'
    output.mkdir(parents=True, exist_ok=True)
    pairs, jobs, synchronization = [], [], {}
    for capture in project['data'].get('surround', []):
        cancel_check()
        a, b = capture['cameras']
        topics = {a: project['sensors'][a]['topic'], b: project['sensors'][b]['topic']}
        arrays = {a: [], b: []}
        with rosbag.Bag(capture['bag']) as bag:
            for topic, message, record in bag.read_messages(topics=list(topics.values())):
                cancel_check()
                camera = a if topic == topics[a] else b
                if hasattr(message, 'format'):
                    payload, compressed = bytes(message.data), True
                else:
                    payload = cv2.cvtColor(decode_image(message), cv2.COLOR_BGR2GRAY)
                    compressed = False
                arrays[camera].append((record.to_sec(), header_stamp(message), payload, compressed))
        source, target = arrays[a], arrays[b]
        if not source or not target:
            raise ValueError('Missing common-view camera topic in ' + capture['bag'])
        clock = 0 if options['surround_clock'] == 'record' else 1
        target_times = np.array([entry[clock] for entry in target], float)
        if not np.isfinite(target_times).all():
            raise ValueError('Selected camera time source is missing')
        last, matches = -np.inf, []
        for entry in source:
            if entry[clock] - last < options['pair_interval_s']:
                continue
            paired = target[int(np.argmin(abs(target_times-entry[clock])))]
            delta = abs(paired[clock]-entry[clock])
            if delta > options['pair_tolerance_s']:
                continue
            last = entry[clock]
            identity = '%s_%03d' % (capture['id'], len(matches))
            pair = {'id': identity, 'capture_id': capture['id'], 'bag': Path(capture['bag']).name,
                    'bag_path': capture['bag'], 'ids': [a, b], 'record_dt_s': abs(paired[0]-entry[0]),
                    'header_dt_s': None if paired[1] is None or entry[1] is None else paired[1]-entry[1],
                    'holdout': len(matches) % options['holdout_every'] == 0}
            matches.append(pair)
            for camera, value in [(a, entry), (b, paired)]:
                metadata = {'pair': identity, 'capture_id': capture['id'], 'bag': Path(capture['bag']).name,
                            'cam': camera, 'record_stamp': value[0], 'header_stamp': value[1]}
                jobs.append((metadata, value[2], value[3], (board['cols'], board['rows']),
                             options['checker_scale'], geometry.cameras[camera][2], options['checker_classic_fallback']))
        if not matches:
            raise ValueError('No paired images using %s time in %s' % (options['surround_clock'], capture['bag']))
        pairs.extend(matches)
        synchronization[capture['id']] = {'selected_pairs': len(matches), 'clock': options['surround_clock'],
            'max_record_dt_s': max(pair['record_dt_s'] for pair in matches),
            'median_header_delta_s': float(np.median([pair['header_dt_s'] for pair in matches if pair['header_dt_s'] is not None]))}
        progress('paired %s: %d images using %s time' % (capture['id'], len(matches), options['surround_clock']))
    save(output/'paired_frames.json', pairs)
    save(output/'sync_audit.json', synchronization)
    measured = []
    pool = ThreadPoolExecutor(max_workers=options['workers'])
    futures = [pool.submit(detect, job) for job in jobs]
    try:
        for index, future in enumerate(futures):
            cancel_check()
            row = future.result()
            measured.append(row)
            if index % 40 == 0:
                progress('checkerboard corners %d/%d' % (index+1, len(jobs)))
    except BaseException:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=False)
        raise
    else:
        pool.shutdown(wait=True)
    with (output/'corners.jsonl').open('w') as stream:
        import json
        for row in measured:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    return {'pairs': len(pairs), 'complete_boards': sum(row['found'] for row in measured), 'synchronization': synchronization}


def load_observations(project, evidence, geometry):
    import json
    directory = Path(evidence)/'surround'
    pairs = read(directory/'paired_frames.json')
    measured = {(row['pair'], row['cam']): row for row in
                [json.loads(line) for line in (directory/'corners.jsonl').read_text().splitlines()]}
    objects = board_objects(project)
    observations = []
    for pair in pairs:
        a, b = pair['ids']
        first, second = measured[(pair['id'], a)], measured[(pair['id'], b)]
        if not first['found'] or not second['found']:
            continue
        source, target = np.array(first['corners']), np.array(second['corners'])
        pose = geometry.pnp(a, objects, source)
        candidates = [(pixels, geometry.pnp(b, objects, pixels) @ np.linalg.inv(pose))
                      for pixels in [target, target[::-1].copy()]]
        observations.append(dict(pair, source_corners=source, target_candidates=candidates, source_pose=pose))
    return observations


def identity_consensus(observations, options, held_bag=None):
    result = []
    for capture in sorted({row['capture_id'] for row in observations}):
        rows = [row for row in observations if row['capture_id'] == capture]
        if held_bag is not None and rows[0]['bag_path'] == held_bag:
            continue
        training = rows if options['identity_consensus'] == 'all' else [row for row in rows if not row['holdout']]
        if len(training) < options['checker_min_complete_pairs']:
            raise ValueError('%s: fewer than %d usable chessboard pairs for identity consensus' %
                             (capture, options['checker_min_complete_pairs']))
        rotations = [T[:3, :3] for row in training for _, T in row['target_candidates']]
        rotation = min(rotations, key=lambda R: np.median([
            min(Rotation.from_matrix(T[:3, :3] @ R.T).magnitude() for _, T in row['target_candidates']) for row in training]))
        for row in rows:
            pixels, relative = min(row['target_candidates'], key=lambda item:
                                   Rotation.from_matrix(item[1][:3, :3] @ rotation.T).magnitude())
            result.append(dict(row, corners=[row['source_corners'], pixels], pair_T=relative))
    return result


def initialize(project, geometry, objects, observations, anchor):
    edges = {}
    for capture in project['data'].get('surround', []):
        rows = [row for row in observations if row['capture_id'] == capture['id']]
        if not rows:
            continue
        a, b = capture['cameras']
        Ka, Da, size, ma = geometry.cameras[a]
        Kb, Db, _, mb = geometry.cameras[b]
        if ma not in ['fisheye', 'equidistant'] and mb not in ['fisheye', 'equidistant']:
            flags = cv2.CALIB_FIX_INTRINSIC
            if len(Da) >= 8 or len(Db) >= 8:
                flags |= cv2.CALIB_RATIONAL_MODEL
            fitted = cv2.stereoCalibrate([objects.astype(np.float32)]*len(rows),
                      [row['corners'][0].astype(np.float32) for row in rows],
                      [row['corners'][1].astype(np.float32) for row in rows],
                      Ka.copy(), Da.copy(), Kb.copy(), Db.copy(), size, flags=flags,
                      criteria=(cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS, 120, 1e-9))
            relative = transform(fitted[5], fitted[6])
        else:
            # Mixed or fisheye models already have model-aware PnP candidates.
            rotations = Rotation.from_matrix(np.array([row['pair_T'][:3, :3] for row in rows]))
            relative = transform(rotations.mean().as_matrix(), np.median([row['pair_T'][:3, 3] for row in rows], axis=0))
        edges[(a, b)], edges[(b, a)] = relative, np.linalg.inv(relative)
    cameras = {anchor: np.eye(4)}
    for _ in range(len(geometry.cameras)):
        for (a, b), T in edges.items():
            if a in cameras and b not in cameras:
                cameras[b] = T @ cameras[a]
    required = {camera for row in observations for camera in row['ids']}
    if not required.issubset(cameras):
        raise ValueError('Disconnected common-view camera graph')
    return cameras


def bundle(geometry, objects, observations, initial, anchor, options, cancel_check):
    ids = sorted(name for name in initial if name != anchor)
    index = {name: position for position, name in enumerate(ids)}
    count = 6*len(ids)
    x0 = np.r_[np.concatenate([vector(initial[name]) for name in ids]),
                np.concatenate([vector(np.linalg.inv(initial[row['ids'][0]]) @ row['source_pose']) for row in observations])]
    point_count = len(objects)
    rows_per_observation = 4*point_count
    sparsity = lil_matrix((len(observations)*rows_per_observation, len(x0)), dtype=int)
    for k, row in enumerate(observations):
        for side, camera in enumerate(row['ids']):
            rows = slice(k*rows_per_observation+side*point_count*2, k*rows_per_observation+(side+1)*point_count*2)
            if camera != anchor:
                sparsity[rows, index[camera]*6:index[camera]*6+6] = 1
            sparsity[rows, count+k*6:count+(k+1)*6] = 1
    def unpack(value):
        result = {name: matrix(value[position*6:position*6+6]) for name, position in index.items()}
        result[anchor] = np.eye(4)
        return result
    def residual(value):
        cancel_check()
        cameras = unpack(value)
        result = []
        for k, row in enumerate(observations):
            board = matrix(value[count+k*6:count+(k+1)*6])
            for camera, corners in zip(row['ids'], row['corners']):
                result.extend((geometry.project(camera, apply(cameras[camera] @ board, objects))-corners).ravel())
        return np.asarray(result)
    optimized = least_squares(residual, x0, jac_sparsity=sparsity.tocsr(), x_scale='jac',
                  ftol=1e-8, xtol=1e-8, gtol=1e-7, max_nfev=options['surround_max_nfev'],
                  loss='soft_l1', f_scale=options['surround_bundle_robust_scale_px'])
    if not optimized.success:
        raise ValueError('Surround optimizer failed: ' + optimized.message)
    error = residual(optimized.x).reshape(-1, 2)
    return unpack(optimized.x), {'optimizer_success': bool(optimized.success), 'message': optimized.message,
            'nfev': optimized.nfev, 'training_point_rms_px': float(np.sqrt(np.mean(np.sum(error**2, axis=1))))}


def orient_from_solution(observations, cameras):
    result = []
    for row in observations:
        a, b = row['ids']
        expected = cameras[b] @ np.linalg.inv(cameras[a])
        pixels, relative = min(row['target_candidates'], key=lambda item:
                               Rotation.from_matrix(item[1][:3, :3] @ expected[:3, :3].T).magnitude())
        result.append(dict(row, corners=[row['source_corners'], pixels], pair_T=relative))
    return result


def evaluate(geometry, objects, cameras, observations):
    grouped = {}
    for row in observations:
        a, b = row['ids']
        relative = cameras[b] @ np.linalg.inv(cameras[a])
        errors = []
        errors.extend(np.linalg.norm(geometry.project(b, apply(relative @ geometry.pnp(a, objects, row['corners'][0]), objects))-row['corners'][1], axis=1))
        errors.extend(np.linalg.norm(geometry.project(a, apply(np.linalg.inv(relative) @ geometry.pnp(b, objects, row['corners'][1]), objects))-row['corners'][0], axis=1))
        grouped.setdefault(row['bag'], []).append(np.asarray(errors))
    return {bag: {'frames': len(errors), 'bidirectional_transfer_rms_px': float(np.sqrt(np.mean(np.concatenate(errors)**2))),
                  'median_px': float(np.median(np.concatenate(errors))), 'p95_px': float(np.percentile(np.concatenate(errors), 95))}
            for bag, errors in grouped.items()}


def solve(project, evidence, options, progress, cancel_check):
    if not project['data'].get('surround'):
        return {'edges': [], 'result': {'status': 'not_requested'}}
    geometry, objects = Geometry(project), board_objects(project)
    raw = load_observations(project, evidence, geometry)
    observations = identity_consensus(raw, options)
    training = [row for row in observations if not row['holdout']]
    testing = [row for row in observations if row['holdout']]
    available = {camera for row in observations for camera in row['ids']}
    anchor = options['surround_anchor_camera'] or project['data']['surround'][0]['cameras'][0]
    if anchor not in available:
        raise ValueError('Surround anchor camera has no common-view observations')
    cameras, optimization = bundle(geometry, objects, training,
                                  initialize(project, geometry, objects, training, anchor), anchor, options, cancel_check)
    result = {'method': 'fixed-intrinsics checkerboard graph bundle adjustment', 'reference_camera': anchor,
              'training_frames': len(training), 'holdout_frames': len(testing),
              'sync_method': options['surround_clock'], 'identity_consensus': options['identity_consensus'],
              'identity_validation_limit': ('All images participate only in discrete board indexing; held-out measurements are not completely isolated' if options['identity_consensus'] == 'all' else 'Board indexing consensus uses training images; holdout corners do not estimate shared transforms'),
              'training_transfer_validation': evaluate(geometry, objects, cameras, training),
              'holdout_transfer_validation': evaluate(geometry, objects, cameras, testing),
              'cameras': {name: {'T_camera_anchor': T.tolist(), 'T_anchor_camera': np.linalg.inv(T).tolist(),
                          'K': geometry.cameras[name][0].tolist(), 'D': geometry.cameras[name][1].tolist(),
                          'image_size': list(geometry.cameras[name][2]), 'camera_model': geometry.cameras[name][3]}
                          for name, T in cameras.items()}, **optimization}
    folds = []
    if options['surround_cross_validation']:
        for bag in sorted({row['bag_path'] for row in observations}):
            cancel_check()
            prepared = identity_consensus(raw, options, held_bag=bag)
            train = [row for row in prepared if not row['holdout']]
            try:
                initial = initialize(project, geometry, objects, train, anchor)
            except ValueError:
                folds.append({'held_out_bag': Path(bag).name, 'status': 'disconnected_remaining_graph'})
                continue
            fitted, meta = bundle(geometry, objects, train, initial, anchor, options, cancel_check)
            test = orient_from_solution([row for row in raw if row['bag_path'] == bag], fitted)
            folds.append({'held_out_bag': Path(bag).name, 'training_frames': len(train),
                          'validation': evaluate(geometry, objects, fitted, test), 'optimization': meta,
                          'T_camera_anchor': {name: T.tolist() for name, T in fitted.items()}})
            progress('surround leave-bag-out ' + Path(bag).name)
    save(Path(evidence)/'surround/surround_camera_calibration.json', result)
    save(Path(evidence)/'surround/leave_one_bag_out.json', folds)
    edges = [{'id': 'checker:'+name, 'target': name, 'source': anchor, 'T_target_source': T.tolist(),
              'method': 'fixed-intrinsics checkerboard bundle'} for name, T in cameras.items() if name != anchor]
    return {'result': result, 'edges': edges}
