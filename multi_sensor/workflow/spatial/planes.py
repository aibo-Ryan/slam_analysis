"""Independent raw-cloud ground/common-plane evidence and fixed-transform checks."""
from pathlib import Path
import numpy as np
from ..schema import automatic_ground_camera
from .common import cloud_points, crop, read, save

def plane(points,axis,min_dot=.9,threshold=.018,seed=71):
 x=np.asarray(points);rng=np.random.default_rng(seed)
 if len(x)<120:return {'status':'insufficient_roi_points','roi_points':len(x)},None
 # Disjoint, deterministic point split: fit points identify the plane; evaluation
 # residuals use the other points. This is spatial validation, not independent truth.
 fit=x[::2]; test=x[1::2];sub=fit[rng.choice(len(fit),min(12000,len(fit)),False)];best=np.zeros(len(sub),bool)
 axis=None if axis is None else np.asarray(axis,float)
 for _ in range(650):
  p=sub[rng.choice(len(sub),3,False)];n=np.cross(p[1]-p[0],p[2]-p[0]);norm=np.linalg.norm(n)
  if norm<1e-8:continue
  n/=norm
  if axis is not None and abs(n@axis)<min_dot:continue
  mask=np.abs((sub-p[0])@n)<threshold
  if mask.sum()>best.sum():best=mask
 if best.sum()<80:return {'status':'plane_not_found','roi_points':len(x)},None
 p=sub[best];o=p.mean(0);_,_,vh=np.linalg.svd(p-o,full_matrices=False);n=vh[-1]
 for _ in range(3):
  mask=np.abs((fit-o)@n)<threshold;p=fit[mask]
  if len(p)<80:return {'status':'plane_not_found','roi_points':len(x)},None
  o=p.mean(0);_,_,vh=np.linalg.svd(p-o,full_matrices=False);n=vh[-1]
 if (axis is not None and n@axis<0) or (axis is None and n@o>0):n=-n
 d=-float(n@o);dist=test@n+d;inlier=np.abs(dist)<threshold;ev=test[inlier]
 if not len(ev):return {'status':'no_evaluation_inliers','roi_points':len(x)},None
 return {'status':'ok','roi_points':len(x),'fit_inliers':len(p),'evaluation_inliers':len(ev),'normal':n.tolist(),'offset':d,'origin':o.tolist(),'fit_rms_m':float(np.sqrt(np.mean((p@n+d)**2))),'evaluation_rms_m':float(np.sqrt(np.mean(dist[inlier]**2))),'evaluation_p95_abs_m':float(np.quantile(abs(dist[inlier]),.95)),'evaluation_inlier_fraction':float(inlier.mean()),'bbox_01_99':np.quantile(np.r_[p,ev],[.01,.99],axis=0).tolist(),'threshold_m':threshold},ev

def roi(x,lo,hi):return x[np.all((x>lo)&(x<hi),axis=1)]

def compare(a,b,T):
 # Plane b in rear frame transformed into front stream coordinate frame.
 R=T[:3,:3];t=T[:3,3];na=np.array(a['normal']);nb=R@np.array(b['normal']);db=b['offset']-float(nb@t)
 if nb@na<0:nb=-nb;db=-db
 return {'normal_angle_deg':float(np.degrees(np.arccos(np.clip(na@nb,-1,1)))),'plane_offset_difference_m':float(db-a['offset'])}


def first_cloud(bag, topic, record):
    import rospy
    messages = bag.read_messages(topics=[topic], start_time=rospy.Time.from_sec(record))
    try:
        _, message, stamp = next(messages)
    except StopIteration:
        raise ValueError('Missing point cloud topic/window: ' + topic)
    return message, stamp.to_sec()


def ground_axes(project, target_scenes):
    base = project['base']
    if base['ground'].get('axis') is not None:
        up = np.array(base['ground']['axis'], float)
        return up / np.linalg.norm(up), np.array(base['forward_axis'], float), 'project_axes'
    camera = automatic_ground_camera(project)
    rotations = [np.array(scene['rotation_hint_camera_lidar']) for scene in target_scenes
                 if scene['lidar'] == base['reference_sensor'] and scene['primary'] == camera]
    if not rotations:
        raise ValueError('无法估计前雷达的地面搜索方向：请检查前雷达与前相机的雷视联合包和靶标提取结果。')
    # Optical coordinates are +X right, +Y down, +Z forward.
    return -rotations[0][1], rotations[0][2], camera


def automatic_ground_plane(points, origin, up, forward, options):
    forward = forward - (forward @ up)*up
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError('前向轴与朝上方向平行，无法搜索前雷达地面。')
    forward /= np.linalg.norm(forward)
    axes = np.stack([forward, np.cross(up, forward), up])
    lower, upper = [.65, -4., -1.8], [6., 4., -.10]
    search = (points-origin) @ axes.T
    points = points[np.all((search >= lower) & (search <= upper), axis=1)]
    fitted, evaluation = plane(points, up, min_dot=options['ground_hint_min_dot'],
                              threshold=options['ground_plane_threshold_m'], seed=options['plane_seed'])
    fitted.update(search_min_m=lower, search_max_m=upper, search_axes_in_input=axes.tolist(),
                  search_origin_in_input_m=origin.tolist())
    if evaluation is None:
        return fitted
    normal = np.array(fitted['normal'])
    distance = float(normal @ origin + fitted['offset'])
    horizontal = (evaluation-origin) @ axes[:2].T
    extent = np.diff(np.quantile(horizontal, [.05, .95], axis=0), axis=0)[0]
    cells = len(np.unique(np.floor(horizontal / .35).astype(int), axis=0))
    fitted.update(lidar_height_above_plane_m=distance, ground_span_m=extent.tolist(),
                  covered_cells=cells)
    if (normal @ up < options['ground_hint_min_dot'] or distance < .10 or
            len(evaluation) < 80 or cells < 8 or np.any(extent < [.8, .65])):
        fitted['status'] = 'insufficient_ground_support'
    return fitted


def extract(project, evidence, options, progress, cancel_check, target_scenes=()):
    import rosbag
    output = Path(evidence)/'planes'
    output.mkdir(parents=True, exist_ok=True)
    ground_config = project['base']['ground']
    automatic = ground_config.get('auto', False)
    ground_sensor = project['base']['reference_sensor'] if automatic else ground_config['lidar']
    ground_topic = project['sensors'][ground_sensor]['topic']
    lidar_origin = np.array(project['sensors'][ground_sensor]['native_origin_in_input_m'])
    captures = {row['bag']: row.get('fractions', [.2, .5, .8]) for row in project['data'].get('targets', [])}
    if automatic:
        up, forward, axis_source = ground_axes(project, target_scenes)
        ground_captures = {}
        for row in project['data']['targets']:
            if row['lidar'] == ground_sensor:
                ground_captures.setdefault(row['bag'], set()).update(row.get('fractions', [.2, .5, .8]))
        progress('从前雷达 %s 的 %d 个雷视联合 bag 自动提取地面' % (ground_sensor, len(ground_captures)))
    else:
        fractions = captures.get(ground_config['bag'], [])
        captures[ground_config['bag']] = sorted(set(fractions + [ground_config['fraction']]))
        ground_captures = captures
    lidar_ids = sorted(name for name, sensor in project['sensors'].items()
                       if sensor['kind'] == 'lidar' and sensor.get('enabled', True))
    ground, common = [], []
    for path in sorted(captures, key=lambda path: (Path(path).name, path)):
        fractions = ground_captures.get(path, [])
        if not fractions and not options['common_plane_rois']:
            continue
        cancel_check()
        with rosbag.Bag(path) as bag:
            start, end = bag.get_start_time(), bag.get_end_time()
            available = bag.get_type_and_topic_info().topics
            for fraction in sorted(fractions):
                cancel_check()
                if ground_topic not in available:
                    continue
                try:
                    message, record = first_cloud(bag, ground_topic, start+fraction*(end-start))
                except ValueError:
                    if not automatic:
                        raise
                    progress('ground %s %.2f: 该取样位置之后没有前雷达点云' % (Path(path).name, fraction))
                    continue
                points = cloud_points(message)
                if automatic:
                    fitted = automatic_ground_plane(points, lidar_origin, up, forward, options)
                else:
                    fitted, _ = plane(crop(points, ground_config['roi']), ground_config.get('axis'),
                                      min_dot=options['ground_hint_min_dot'],
                                      threshold=options['ground_plane_threshold_m'], seed=options['plane_seed'])
                    fitted.update(roi_min=ground_config['roi']['min'], roi_max=ground_config['roi']['max'])
                if fitted['status'] == 'ok' and np.dot(fitted['normal'], np.array(fitted['origin'])-lidar_origin) > 0:
                    fitted['normal'] = (-np.array(fitted['normal'])).tolist()
                    fitted['offset'] *= -1
                fitted.update(bag=Path(path).name, bag_path=path, fraction=fraction,
                              record_stamp=record, topic=ground_topic, sensor=ground_sensor,
                              source_frame_id=message.header.frame_id,
                              normal_direction='toward the configured physical lidar origin, away from the fitted floor')
                ground.append(fitted)
                progress('ground %s %.2f: %s' % (Path(path).name, fraction, fitted['status']))
            if not options['common_plane_rois']:
                continue
            fraction = options['common_plane_fraction']
            scene = {'bag': Path(path).name, 'bag_path': path, 'fraction': fraction, 'planes': {}}
            for sensor in lidar_ids:
                topic = project['sensors'][sensor]['topic']
                if topic not in available:
                    continue
                message, record = first_cloud(bag, topic, start+fraction*(end-start))
                points = cloud_points(message)
                fitted_planes = {}
                for setting in options['common_plane_rois']:
                    cancel_check()
                    label = setting['name']
                    local = setting.get('rois_by_sensor', {}).get(sensor, setting)
                    bounds = local.get('roi', local)
                    fitted, evaluation = plane(crop(points, bounds), local.get('axis', setting.get('axis')),
                                              min_dot=setting.get('min_dot', .94),
                                              threshold=setting.get('threshold_m', .02), seed=options['plane_seed'])
                    fitted.update(record_stamp=record, topic=topic, sensor=sensor,
                                  roi_min=bounds['min'], roi_max=bounds['max'])
                    if evaluation is not None:
                        filename = '%s_%s_%s.npz' % (Path(path).stem, sensor, label)
                        np.savez_compressed(output/filename, points=evaluation)
                        fitted['evaluation_points_file'] = filename
                    fitted_planes[label] = fitted
                scene['planes'][sensor] = fitted_planes
            common.append(scene)
    save(output/'ground_planes.json', ground)
    save(output/'common_planes.json', common)
    valid = [row for row in ground if row['status'] == 'ok']
    if automatic:
        reference = max(valid, key=lambda row: (row['covered_cells'], row['evaluation_inliers'],
                                                -row['evaluation_rms_m']), default=None)
        if reference is None:
            raise ValueError('前雷达联合 bag 未检测到足够宽的地面点云。请补录机器人静止站立、前方地面无遮挡的雷视联合包。')
    else:
        reference = next((row for row in valid if row['bag_path'] == ground_config['bag'] and
                          row['fraction'] == ground_config['fraction']), None)
    if reference is None:
        raise ValueError('Reference posture ground plane not found; choose a clear ground ROI')
    normal = np.array(reference['normal'])
    difference = np.degrees(np.arccos(np.clip(np.array([row['normal'] for row in valid]) @ normal, -1, 1)))
    summary = {'method': 'point-only RANSAC/SVD; alternating disjoint fit/evaluation points',
               'selection': 'automatic_front_lidar' if automatic else 'configured_sample',
               'sensor': ground_sensor, 'reference': reference, 'valid_planes': len(valid),
               'total_ground_samples': len(ground),
               'cross_recording_normal_difference_to_reference_deg': {'median': float(np.median(difference)), 'max': float(difference.max())},
               'ground_offset_range_m': [min(row['offset'] for row in valid), max(row['offset'] for row in valid)],
               'interpretation': 'Ground defines axes for one reference posture. Cross-bag differences include posture and floor variation; no constant height is assumed.'}
    if automatic:
        summary.update(axis_source=axis_source, forward_axis_input=forward.tolist())
        progress('自动选定地面：%s %.2f，验证 RMS %.1f mm' %
                 (reference['bag'], reference['fraction'], reference['evaluation_rms_m']*1000))
    save(output/'ground_summary.json', summary)
    return summary


def evaluate(project, evidence, poses, options, progress, cancel_check):
    output = Path(evidence)/'planes'
    result = []
    scenes = read(output/'common_planes.json')
    for scene in scenes:
        sensors = sorted(scene['planes'])
        for i, first in enumerate(sensors):
            for second in sensors[i+1:]:
                T = np.linalg.inv(poses[first]) @ poses[second]
                row = {'bag': scene['bag'], 'target_sensor': first, 'source_sensor': second,
                       'T_target_source': T.tolist(), 'planes': {}}
                for name, a in scene['planes'][first].items():
                    b = scene['planes'][second].get(name)
                    if not b or a['status'] != 'ok' or b['status'] != 'ok':
                        continue
                    cancel_check()
                    points = np.load(output/b['evaluation_points_file'])['points']
                    normal, offset = np.array(a['normal']), a['offset']
                    error = (points @ T[:3, :3].T + T[:3, 3]) @ normal + offset
                    row['planes'][name] = {'calibrated': compare(a, b, T),
                        'source_points_to_target_plane_calibrated_rms_m': float(np.sqrt(np.mean(error**2))), 'points': len(points)}
                    if project['sensors'][first]['input_coordinates'] == project['sensors'][second]['input_coordinates'] == 'driver_transformed':
                        identity = points @ normal + offset
                        row['planes'][name].update(identity=compare(a, b, np.eye(4)),
                            source_points_to_target_plane_identity_rms_m=float(np.sqrt(np.mean(identity**2))))
                result.append(row)
    save(output/'fixed_transform_validation.json', {'fitting_during_evaluation': False, 'results': result})
    # Optional same-support patches: independently remeasure each plane after
    # bringing both point sets into the target frame; never fit a sensor pose.
    patches = []
    for setting in options['shared_plane_patches']:
        label = setting['plane']
        first, second = setting['sensors']
        T = np.linalg.inv(poses[first]) @ poses[second]
        for scene in scenes:
            fitted, coordinates = {}, {}
            for sensor in [first, second]:
                info = scene['planes'].get(sensor, {}).get(label, {})
                if info.get('status') != 'ok':
                    break
                points = np.load(output/info['evaluation_points_file'])['points']
                # For baseline driver-transformed data the configured patch is
                # identical in both recorded frames, matching the old check.
                bounds = setting.get('rois_by_sensor', {}).get(sensor, setting['roi'])
                points = crop(points, bounds)
                fitted[sensor], coordinates[sensor] = plane(points, setting.get('axis'),
                    min_dot=setting.get('min_dot', .94), threshold=setting.get('threshold_m', .018), seed=options['plane_seed'])
            if len(fitted) != 2 or any(row['status'] != 'ok' for row in fitted.values()):
                continue
            a, b = fitted[first], fitted[second]
            points = coordinates[second]
            normal, offset = np.array(a['normal']), a['offset']
            patches.append({'bag': scene['bag'], 'target_sensor': first, 'source_sensor': second,
                'target_plane': a, 'source_plane': b, 'calibrated': compare(a, b, T),
                'calibrated_rms_m': float(np.sqrt(np.mean(((points@T[:3, :3].T+T[:3, 3])@normal+offset)**2)))})
    save(output/'shared_patch_validation.json', {'fitting_during_evaluation': False, 'results': patches})
    return {'common_plane_records': len(result), 'fixed_transform_validation': result, 'shared_patch_validation': patches}
