"""Raw static target extraction and robust lidar-camera bundle fitting.

The multi-scan empty-disk algorithm is the original November implementation,
with data paths, sensor identities, mounting hints and numerical gates passed
explicitly. Camera poses only define a broad search area. Measured hole centers
are never constrained to a rectangular template during feature extraction.
"""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .common import (PERMUTATIONS, Geometry, angle_degrees, apply, cloud_points,
                     crop, decode_image, header_stamp, matrix, read, rigid, save,
                     transform, vector)
from .planes import plane
from .board_search import locate_board


def detect_markers(image, camera, geometry):
    K, D, size, model = geometry.cameras[camera]
    if tuple(image.shape[1::-1]) != size:
        raise ValueError('Image size differs from intrinsics: ' + camera)
    board = geometry.board
    dictionary_name = board.get('aruco_dictionary', 'DICT_6X6_250')
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    parameters = (cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, 'DetectorParameters')
                  else cv2.aruco.DetectorParameters_create())
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
    required = set(board.get('marker_ids', [1, 2, 3, 4]))
    if ids is None or not required.issubset(set(ids.ravel())):
        return None
    selected = [(int(identity), corner) for identity, corner in zip(ids.ravel(), corners)
                if int(identity) in required]
    ids = [identity for identity, _ in selected]
    objects = geometry.board_objects(ids)
    pixels = np.concatenate([corner for _, corner in selected]).reshape(-1, 2).astype(float)
    T = geometry.pnp(camera, objects, pixels)
    error = np.linalg.norm(geometry.project(camera, apply(T, objects)) - pixels, axis=1)
    return {'ids': ids, 'object_points': objects.tolist(), 'image_points': pixels.tolist(),
            'T_camera_board': T.tolist(), 'marker_rms_px': float(np.sqrt(np.mean(error**2)))}


def extract_holes(arrays, camera_board, rotation_hint, camera_origin_hint, bounds,
                  geometry, options, rng, cancel_check):
    arrays = [crop(points, bounds) for points in arrays]
    points = np.concatenate(arrays)
    if len(points) < options['target_min_roi_points']:
        raise ValueError('Insufficient points in target search ROI: %d' % len(points))
    sub = points[rng.choice(len(points), min(options['target_plane_subsample'], len(points)), False)]
    prior_normal = rotation_hint.T @ camera_board[:3, 2]
    best = np.zeros(len(sub), bool)
    for iteration in range(options['target_plane_iterations']):
        if iteration % 50 == 0:
            cancel_check()
        sample = sub[rng.choice(len(sub), 3, False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        normal /= max(np.linalg.norm(normal), 1e-10)
        if abs(normal @ prior_normal) < options['target_plane_hint_min_dot']:
            continue
        mask = np.abs((sub - sample[0]) @ normal) < options['target_plane_threshold_m']
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < 30:
        raise ValueError('Target plane not found in search ROI')
    fitted = sub[best]
    origin = fitted.mean(0)
    _, _, vh = np.linalg.svd(fitted - origin, full_matrices=False)
    normal = vh[-1]
    for _ in range(3):
        fitted = points[np.abs((points-origin) @ normal) < options['target_plane_refine_threshold_m']]
        origin = fitted.mean(0)
        _, _, vh = np.linalg.svd(fitted-origin, full_matrices=False)
        normal = vh[-1]
    u = rotation_hint.T @ camera_board[:3, 0]
    u -= normal * (normal @ u)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    if v @ (rotation_hint.T @ camera_board[:3, 1]) < 0:
        v = -v
    surface = points[np.abs((points-origin) @ normal) < options['target_surface_threshold_m']]
    xy = np.c_[(surface-origin) @ u, (surface-origin) @ v]
    voxel = options['target_voxel_m']
    xy = np.unique(np.round(xy / voxel).astype(int), axis=0) * voxel
    tree = cKDTree(xy)
    predicted = apply(transform(rotation_hint.T, camera_origin_hint),
                      apply(camera_board, geometry.hole_objects()))
    seeds = np.c_[(predicted-origin) @ u, (predicted-origin) @ v]
    radius = options['target_disk_search_half_m']
    offset = np.stack(np.meshgrid(np.linspace(-radius, radius, options['target_disk_grid_samples']),
                                 np.linspace(-radius, radius, options['target_disk_grid_samples'])), axis=-1).reshape(-1, 2)
    centers, diagnostics, boundaries = [], [], []
    for seed in seeds:
        cancel_check()
        grid = seed + offset
        distance = tree.query(grid)[0]
        center, empty_radius = grid[distance.argmax()], float(distance.max())
        nearby = xy[np.linalg.norm(xy-center, axis=1) < options['target_boundary_outer_m']]
        angle = np.arctan2(nearby[:, 1]-center[1], nearby[:, 0]-center[0])
        boundary = []
        sectors = options['target_boundary_sectors']
        for low in np.linspace(-np.pi, np.pi, sectors+1)[:-1]:
            sector = nearby[(angle >= low) & (angle < low + 2*np.pi/sectors)]
            if len(sector):
                boundary.append(sector[np.argmin(np.linalg.norm(sector-center, axis=1))])
        boundary = np.asarray(boundary)
        if len(boundary) < options['target_boundary_min_sectors'] or empty_radius < options['target_empty_disk_min_m']:
            raise ValueError('Insufficient circular boundary: sectors=%d, empty radius=%.4f' % (len(boundary), empty_radius))
        radius_min, radius_max = options['target_fit_radius_range_m']
        shift = options['target_circle_center_shift_m']
        fit = least_squares(lambda value: np.linalg.norm(boundary-value[:2], axis=1)-value[2],
                            np.r_[center, np.clip(empty_radius, radius_min+.01, radius_max-.01)],
                            bounds=(np.r_[center-shift, radius_min], np.r_[center+shift, radius_max]),
                            loss='soft_l1', f_scale=options['target_circle_robust_scale_m'])
        centers.append(origin + fit.x[0]*u + fit.x[1]*v)
        boundaries.append((origin + boundary[:, 0, None]*u + boundary[:, 1, None]*v).tolist())
        diagnostics.append({'radius_m': float(fit.x[2]), 'rms_m': float(np.sqrt(np.mean(fit.fun**2))),
                            'angular_sectors': len(boundary), 'empty_disk_radius_m': empty_radius})
    centers = np.array(centers)
    distances = np.sort(np.linalg.norm(centers[:, None]-centers[None, :], axis=2)[np.triu_indices(4, 1)])
    nominal = geometry.hole_objects()
    expected = np.sort(np.linalg.norm(nominal[:, None]-nominal[None, :], axis=2)[np.triu_indices(4, 1)])
    return {'method': 'stationary multi-scan plane / independent empty disks / circle boundary fit',
            'centers_input': centers.tolist(), 'circles': diagnostics, 'boundary_points_input': boundaries,
            'plane_origin': origin.tolist(), 'plane_normal': normal.tolist(), 'scans': len(arrays),
            'surface_points': len(xy), 'pairwise_distances_m': distances.tolist(),
            'max_spacing_deviation_m': float(np.max(np.abs(distances-expected))),
            'spacing_used_as_fit_constraint': False}


def first_target_pair(bag, topics, requested, window):
    import rospy
    first = {}
    for topic, message, record in bag.read_messages(topics=topics,
            start_time=rospy.Time.from_sec(requested), end_time=rospy.Time.from_sec(requested+window)):
        first.setdefault(topic, (message, record.to_sec()))
        if len(first) == len(topics):
            break
    return first


def normals_rotation(camera_normals, lidar_normals):
    """Find a proper rotation from two or more directions with enough spread."""
    camera_spread = np.linalg.svd(camera_normals, compute_uv=False)
    if len(camera_spread) < 2 or camera_spread[1] < .07 * camera_spread[0]:
        raise ValueError('相机识别到的板面朝向太接近，请将标定板转到不同角度再采集。')
    lidar_spread = np.linalg.svd(lidar_normals, compute_uv=False)
    if len(lidar_spread) < 2 or lidar_spread[1] < .07 * lidar_spread[0]:
        raise ValueError('相机看到了不同板角，但点云 ROI 拟合到的平面方向太接近。'
                         '请先确认 ROI 框住每个包里的靶板，并排除地面或墙面。')
    rotation, _ = Rotation.align_vectors(camera_normals, lidar_normals)
    matched = rotation.apply(lidar_normals)
    errors = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', matched, camera_normals), -1, 1)))
    if errors.max() > 12:
        raise ValueError('各板位的板面方向匹配不一致，请收紧 ROI 并检查靶板观测。')
    return rotation.as_matrix(), errors


def prepare_station_capture(project, row, geometry, options, cancel_check):
    """Derive a search box from a stationary sample in this recording."""
    import rosbag
    import rospy
    lidar, camera = row['lidar'], row['camera']
    lt, ct = [project['sensors'][name]['topic'] for name in (lidar, camera)]
    origin = np.array(project['sensors'][lidar]['native_origin_in_input_m'])
    label = row.get('station_label', row['id'])+'（'+Path(row['bag']).name+'）'
    reason = '没有同时读到相机和雷达。请核对所选包，录制时同时开启两路传感器。'
    with rosbag.Bag(row['bag']) as bag:
        start, end = bag.get_start_time(), bag.get_end_time()
        for fraction in sorted(row.get('fractions', [.2,.5,.8]), key=lambda f: abs(f-.5)):
            cancel_check()
            stamp = start+(end-start)*fraction
            pair = first_target_pair(bag, [ct, lt], stamp, options['target_image_window_s'])
            if len(pair) != 2:
                continue
            observation = detect_markers(decode_image(pair[ct][0]), camera, geometry)
            if observation is None:
                reason = '看不全四个二维码。请将板移到相机画面中央，露出四角，停稳后重录这一包。'
                continue
            pose = np.asarray(observation['T_camera_board'])
            scans = [cloud_points(msg) for _,msg,_ in bag.read_messages(topics=[lt],
                     start_time=rospy.Time.from_sec(stamp), end_time=rospy.Time.from_sec(stamp+.5))]
            if scans:
                bounds = locate_board(np.concatenate(scans), origin, np.linalg.norm(pose[:3,3]),
                                      geometry, options, cancel_check)
                if bounds:
                    return bounds
            reason = '雷达未能唯一识别四个圆孔。请将板放在约 2 米处，使四孔无遮挡、板后留空，保持静止后重录这一包。'
    raise ValueError(label+'：'+reason)


def estimate_target_rotations(project, captures, geometry, options, progress, cancel_check):
    import rosbag

    groups = defaultdict(list)
    for capture in captures:
        groups[capture['lidar'], capture['camera']].append(capture)
    hints, evidence = {}, {}
    for (lidar, camera), rows in groups.items():
        if all(row.get('rotation_hint_camera_lidar') is not None for row in rows):
            continue
        lidar_topic = project['sensors'][lidar]['topic']
        camera_topic = project['sensors'][camera]['topic']
        lidar_origin = np.asarray(project['sensors'][lidar]['native_origin_in_input_m'])
        observations = []
        seen = set()
        connection = f'{lidar} → {camera}'
        for row in rows:
            if not row.get('roi') or row['bag'] in seen:
                continue
            cancel_check()
            with rosbag.Bag(row['bag']) as bag:
                start, end = bag.get_start_time(), bag.get_end_time()
                for fraction in sorted(row.get('fractions', [.2,.5,.8]), key=lambda f: abs(f-.5)):
                    cancel_check()
                    pair = first_target_pair(bag, [lidar_topic, camera_topic], start+(end-start)*fraction,
                                             options['target_image_window_s'])
                    if len(pair) != 2:
                        continue
                    detect = detect_markers(decode_image(pair[camera_topic][0]), camera, geometry)
                    if detect is None:
                        continue
                    points = crop(cloud_points(pair[lidar_topic][0]), row['roi'])
                    fitted, _ = plane(points, None, threshold=options['target_plane_refine_threshold_m'],
                                      seed=options['target_plane_seed'])
                    if fitted['status'] != 'ok' or fitted['evaluation_inlier_fraction'] < .35:
                        continue
                    board = np.asarray(detect['T_camera_board'])
                    camera_normal = board[:3, 2]
                    if camera_normal @ board[:3, 3] > 0:
                        camera_normal = -camera_normal
                    lidar_normal = np.asarray(fitted['normal'])
                    if lidar_normal @ (np.asarray(fitted['origin'])-lidar_origin) > 0:
                        lidar_normal = -lidar_normal
                    observations.append(dict(id=row['id'], bag=row['bag'], fraction=fraction,
                                             lidar_normal=lidar_normal.tolist(), camera_normal=camera_normal.tolist()))
                    seen.add(row['bag'])
                    break
        station = {row['id']: row for row in rows if row.get('station_pose')}
        if station:
            angles = {}
            for obs in observations:
                row = station.get(obs['id'])
                if row:
                    normal = np.array(obs['camera_normal'])
                    angles[row['station_pose']] = np.arctan2(normal[0], -normal[2])
            for row in station.values():
                if row['station_pose'] not in angles:
                    raise ValueError(row['station_label']+'（'+Path(row['bag']).name+'）：靶板观测不足，请避开遮挡并稳住板后重录。')
            if set(angles) != {'left', 'center', 'right'}:
                raise ValueError(connection+' 需要分别登记正对、向左转、向右转三个包。')
            deltas = {k: np.degrees(np.angle(np.exp(1j*(angles[k]-angles['center'])))) for k in ('left','right')}
            for row in station.values():
                angle = deltas.get(row['station_pose'])
                if angle is not None and abs(angle) < 10:
                    raise ValueError(row['station_label']+'（'+Path(row['bag']).name+'）：与正对姿态太接近。请将板绕竖直方向转约 30°，停稳后重录。')
            if deltas['left']*deltas['right'] >= 0:
                files = '、'.join(Path(row['bag']).name for row in station.values())
                raise ValueError(connection+'（'+files+'）：左右姿态位于正对姿态的同一侧。请核对三个包，左转和右转应朝相反方向。')
        if len(observations) < 2:
            raise ValueError(f'{connection} 自动估计朝向需要至少两个可辨识的板面。请检查相机图像和靶板点云 ROI。')
        try:
            rotation, errors = normals_rotation(np.asarray([d['camera_normal'] for d in observations]),
                                                np.asarray([d['lidar_normal'] for d in observations]))
        except ValueError as error:
            if station:
                names = '、'.join(Path(row['bag']).name for row in station.values())
                raise ValueError(f'{connection}（{names}）：三份录制的板面方向无法配对。请核对所选相机和包，'
                                 '保持机器人静止，以正对为起点分别向两侧转板约 30°。') from error
            raise ValueError(f'{connection} 自动估计朝向失败。{error}') from error
        hints[lidar, camera] = rotation
        evidence[lidar+'__'+camera] = dict(rotation_camera_lidar=rotation.tolist(),
                                          observations=observations, normal_residual_deg=errors.tolist())
        progress(f'{connection} 自动估计朝向完成，匹配 {len(observations)} 个板面，最大残差 {errors.max():.2f}°')
    return hints, evidence


def extract(project, evidence, options, progress, cancel_check):
    import rosbag
    import rospy
    geometry = Geometry(project)
    rng = np.random.default_rng(options['target_plane_seed'])
    scenes, failures = [], []
    captures = sorted(project['data'].get('targets', []), key=lambda row: (Path(row['bag']).name, row['id']))
    captures = [dict(row) for row in captures]
    for row in captures:
        if row.get('station_pose') or (not row.get('roi') and
                (row.get('camera_origin_hint_input_m') is None or row.get('rotation_hint_camera_lidar') is None)):
            row.pop('camera_origin_hint_input_m', None)
            row.pop('rotation_hint_camera_lidar', None)
            row['roi'] = prepare_station_capture(project, row, geometry, options, cancel_check)
            progress(Path(row['bag']).name+' 已从四孔点云定位靶板')
    automatic, orientation_evidence = estimate_target_rotations(project, captures, geometry, options, progress, cancel_check)
    if orientation_evidence:
        save(Path(evidence)/'target_orientation.json', orientation_evidence)
    for capture in captures:
        lidar, camera = capture['lidar'], capture['camera']
        lidar_topic, camera_topic = project['sensors'][lidar]['topic'], project['sensors'][camera]['topic']
        with rosbag.Bag(capture['bag']) as bag:
            start, end = bag.get_start_time(), bag.get_end_time()
            for index, fraction in enumerate(capture.get('fractions', [.2, .5, .8])):
                cancel_check()
                sid = '%s_sample%d' % (capture['id'], index)
                directory = Path(evidence) / 'scenes' / sid
                directory.mkdir(parents=True, exist_ok=True)
                requested = start + (end-start)*fraction
                first = first_target_pair(bag, [lidar_topic, camera_topic], requested, options['target_image_window_s'])
                if len(first) != 2:
                    failures.append({'scene': sid, 'reason': 'missing image or cloud in extraction window'})
                    continue
                image_message, image_record = first[camera_topic]
                image = decode_image(image_message)
                observation = detect_markers(image, camera, geometry)
                if observation is None:
                    failures.append({'scene': sid, 'reason': 'required ArUco markers not all detected'})
                    continue
                cloud_message, record = first[lidar_topic]
                board = np.array(observation['T_camera_board'])
                supplied = capture.get('rotation_hint_camera_lidar')
                rotation_hint = automatic[lidar, camera] if supplied is None else np.array(supplied, float)
                hint = capture.get('camera_origin_hint_input_m')
                bounds = capture.get('roi')
                if hint is None:
                    if not bounds or 'min' not in bounds or 'max' not in bounds:
                        raise ValueError('Target requires explicit ROI or camera_origin_hint_input_m: ' + capture['id'])
                    hint = (np.array(bounds['min'])+np.array(bounds['max']))/2 - rotation_hint.T @ board[:3, 3]
                hint = np.asarray(hint, float)
                approximate = rotation_hint.T @ board[:3, 3] + hint
                if not bounds or 'min' not in bounds:
                    margin = np.asarray(options['target_roi_margin_m'])
                    bounds = {'min': (approximate-margin).tolist(), 'max': (approximate+margin).tolist()}
                arrays = [cloud_points(message) for _, message, _ in bag.read_messages(topics=[lidar_topic],
                          start_time=rospy.Time.from_sec(record-options['target_window_half_s']),
                          end_time=rospy.Time.from_sec(record+options['target_window_half_s']))]
                try:
                    holes = extract_holes(arrays, board, rotation_hint, hint, bounds, geometry, options, rng, cancel_check)
                except ValueError as error:
                    failures.append({'scene': sid, 'reason': str(error)})
                    progress('target %s failed: %s' % (sid, error))
                    continue
                observation['header_stamp'] = header_stamp(image_message)
                cv2.imwrite(str(directory / (camera+'_raw.jpg')), image)
                scene = {'id': sid, 'capture_id': capture['id'], 'bag': Path(capture['bag']).name,
                         'bag_path': capture['bag'], 'fraction': fraction, 'group': lidar,
                         'lidar': lidar, 'primary': camera, 'lidar_topic': lidar_topic,
                         'source_frame_id': cloud_message.header.frame_id, 'record_stamp': record,
                         'lidar_header_stamp': header_stamp(cloud_message), 'observations': {camera: observation},
                         'image_record_stamps': {camera: image_record}, 'image_file': str((directory/(camera+'_raw.jpg')).relative_to(evidence)),
                         'roi_center_input': approximate.tolist(), 'roi': bounds,
                         'rotation_hint_camera_lidar': rotation_hint.tolist(), 'camera_origin_hint_input_m': hint.tolist(),
                         'orientation_source': 'board_normals' if supplied is None else 'project',
                         'hint_role': 'broad feature search only; not a transform-fit residual', 'lidar_holes': holes}
                scenes.append(scene)
                progress('target %s: %d scans, marker %.3f px, spacing %.1f mm' %
                         (sid, holes['scans'], observation['marker_rms_px'], holes['max_spacing_deviation_m']*1000))
                save(Path(evidence)/'target_observations.json', {'coordinate_semantics': 'XYZ exactly as published in the configured input topics', 'scenes': scenes, 'failures': failures})
    observed = {scene['capture_id'] for scene in scenes}
    for row in captures:
        if row.get('station_pose') and row['id'] not in observed:
            raise ValueError(row['station_label']+'（'+Path(row['bag']).name+'）：未取得完整四孔观测。请检查遮挡，保持机器人和板静止后重录。')
    result = {'coordinate_semantics': 'XYZ exactly as published in the configured input topics', 'scenes': scenes, 'failures': failures}
    save(Path(evidence)/'target_observations.json', result)
    return result


def initialize(samples, camera, geometry, prior, options, cancel_check):
    data = [(scene, np.array(scene['lidar_holes']['centers_input']),
             apply(np.array(scene['observations'][camera]['T_camera_board']), geometry.hole_objects()))
            for scene in samples]
    candidates = []
    for _, lidar, objects in data:
        cancel_check()
        for permutation in PERMUTATIONS:
            T = rigid(lidar[list(permutation)], objects)
            for _ in range(5):
                orders = [min(PERMUTATIONS, key=lambda order: np.sum((apply(T, L[list(order)])-C)**2))
                          for _, L, C in data]
                T = rigid(np.vstack([L[list(order)] for (_, L, _), order in zip(data, orders)]),
                          np.vstack([C for _, _, C in data]))
            residual = np.concatenate([apply(T, L[list(order)])-C for (_, L, C), order in zip(data, orders)])
            if angle_degrees(T[:3, :3] @ prior.T) < options['target_orientation_hint_max_error_deg']:
                candidates.append((np.mean(residual**2), T, orders))
    if not candidates:
        raise ValueError('No target correspondence satisfies coarse mounting orientation: ' + camera)
    _, T, orders = min(candidates, key=lambda value: value[0])
    return T, [{'scene': scene, 'L': L[list(order)], 'permutation': list(order)}
               for (scene, L, _), order in zip(data, orders)]


def fit(samples, camera, geometry, options, cancel_check):
    if len({sample['bag_path'] for sample in samples}) < 2:
        raise ValueError('At least two different target recordings are needed for ' + camera)
    T, data = initialize(samples, camera, geometry, np.array(samples[0]['rotation_hint_camera_lidar']), options, cancel_check)
    boards = [np.linalg.inv(T) @ np.array(row['scene']['observations'][camera]['T_camera_board']) for row in data]
    x0 = np.r_[vector(T), np.concatenate([vector(board) for board in boards])]
    def residual(value):
        cancel_check()
        T = matrix(value[:6])
        result = []
        for index, row in enumerate(data):
            board = matrix(value[6+index*6:12+index*6])
            observed = row['scene']['observations'][camera]
            result.extend(((apply(board, geometry.hole_objects())-row['L']) / options['target_center_sigma_m']).ravel())
            result.extend(((geometry.project(camera, apply(T @ board, observed['object_points']))-observed['image_points']) /
                           options['target_marker_sigma_px']).ravel())
        return np.asarray(result)
    optimized = least_squares(residual, x0, loss='soft_l1', f_scale=options['target_bundle_robust_scale'],
                              x_scale='jac', max_nfev=options['target_max_nfev'], ftol=1e-9, xtol=1e-9, gtol=1e-8)
    if not optimized.success:
        raise ValueError('Target optimizer failed: ' + optimized.message)
    return matrix(optimized.x[:6]), {'success': bool(optimized.success), 'cost': float(optimized.cost),
            'nfev': optimized.nfev, 'boards_input': {row['scene']['id']: matrix(optimized.x[6+i*6:12+i*6]).tolist() for i, row in enumerate(data)},
            'weighting': {'centers_sigma_m': options['target_center_sigma_m'], 'marker_sigma_px': options['target_marker_sigma_px'],
                          'loss': 'soft_l1', 'f_scale': options['target_bundle_robust_scale']}}


def metrics(T, samples, camera, geometry):
    errors3, errors_px, per_scene = [], [], []
    for scene in samples:
        L = np.array(scene['lidar_holes']['centers_input'])
        objects = apply(np.array(scene['observations'][camera]['T_camera_board']), geometry.hole_objects())
        order = min(PERMUTATIONS, key=lambda order: np.sum((apply(T, L[list(order)])-objects)**2))
        predicted = apply(T, L[list(order)])
        error3 = np.linalg.norm(predicted-objects, axis=1)
        pixel = np.linalg.norm(geometry.project(camera, predicted)-geometry.project(camera, objects), axis=1)
        errors3.extend(error3); errors_px.extend(pixel)
        per_scene.append({'id': scene['id'], 'rms_3d_mm': float(np.sqrt(np.mean(error3**2))*1000),
                          'circle_reprojection_rms_px': float(np.sqrt(np.mean(pixel**2)))})
    return {camera: {'circle_count': len(errors3), 'rms_3d_mm': float(np.sqrt(np.mean(np.square(errors3)))*1000),
                     'circle_reprojection_rms_px': float(np.sqrt(np.mean(np.square(errors_px)))),
                     'circle_reprojection_p95_px': float(np.percentile(errors_px, 95)), 'per_scene': per_scene,
                     'circle_pixel_reference': 'hole pixels inferred from ArUco PnP; direct image holes are validated separately'}}


def solve(project, evidence, options, progress, cancel_check):
    geometry = Geometry(project)
    scenes = read(Path(evidence)/'target_observations.json')['scenes']
    groups = sorted({(scene['lidar'], scene['primary']) for scene in scenes})
    result, edges = {}, []
    for lidar, camera in groups:
        samples = [scene for scene in scenes if (scene['lidar'], scene['primary']) == (lidar, camera)]
        bags = sorted({scene['bag_path'] for scene in samples})
        if len(bags) < options['target_min_bags']:
            raise ValueError('%s→%s: need %d distinct target bags, found %d' % (lidar, camera, options['target_min_bags'], len(bags)))
        T, optimization = fit(samples, camera, geometry, options, cancel_check)
        row = {'lidar': lidar, 'camera': camera, 'T_camera_input': {camera: T.tolist()},
               'optimizer': optimization, 'training': metrics(T, samples, camera, geometry), 'leave_one_bag_out': []}
        if options['target_cross_validation'] and len(bags) >= 3:
            for held in bags:
                cancel_check()
                training = [scene for scene in samples if scene['bag_path'] != held]
                testing = [scene for scene in samples if scene['bag_path'] == held]
                fold_T, _ = fit(training, camera, geometry, options, cancel_check)
                row['leave_one_bag_out'].append({'held_out_bag': Path(held).name,
                    'T_camera_input': {camera: fold_T.tolist()}, 'metrics': metrics(fold_T, testing, camera, geometry),
                    'change_from_full_solution': {camera: {'rotation_deg': angle_degrees(fold_T[:3, :3] @ T[:3, :3].T),
                     'camera_center_change_mm': float(np.linalg.norm(np.linalg.inv(fold_T)[:3, 3]-np.linalg.inv(T)[:3, 3])*1000)}}})
        key = lidar + '__' + camera
        result[key] = row
        edges.append({'id': 'target:'+key, 'target': camera, 'source': lidar, 'T_target_source': T.tolist(),
                      'method': 'multi-scan independent holes + raw ArUco corner bundle'})
        progress('solved target %s: %.2f mm' % (key, row['training'][camera]['rms_3d_mm']))
    save(Path(evidence)/'lidar_camera_solution.json', result)
    return {'solutions': result, 'edges': edges}
