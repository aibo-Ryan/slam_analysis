"""Compose the solved graph into the configured base and export consistent forms."""
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .common import enabled_sensors, read, write


def se3(value):
    t = np.asarray(value, float)
    if t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1], atol=1e-10):
        raise ValueError('求解器输出了无效的齐次变换')
    if np.max(abs(t[:3,:3].T @ t[:3,:3] - np.eye(3))) > 1e-7 or abs(np.linalg.det(t[:3,:3])-1) > 1e-7:
        raise ValueError('求解器输出的旋转不满足SO(3)')
    return t


def base_transform(project, spatial):
    relative = {name: se3(t) for name,t in spatial['T_reference_sensor'].items()}
    if spatial['reference_sensor'] != project['base']['reference_sensor']:
        raise ValueError('空间解与项目的参考传感器不一致')
    normal = np.asarray(spatial['ground']['normal_reference'], float)
    normal /= np.linalg.norm(normal)
    forward = np.array(spatial['ground'].get('forward_axis_reference', project['base']['forward_axis']), float)
    forward -= normal * np.dot(forward, normal)
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError('配置的前向轴与地面法向平行，无法定义机身X轴')
    forward /= np.linalg.norm(forward)
    rotation = np.stack([forward, np.cross(normal, forward), normal])
    origin = project['base']['origin']
    if origin['mode'] == 'explicit':
        translation = np.array(origin['explicit_translation_m'], float)
    elif origin['anchor_sensors']:
        anchors = np.mean([relative[n][:3,3] for n in origin['anchor_sensors']], axis=0)
        translation = np.array(origin['anchor_mean_m']) - rotation @ anchors
    else:
        front_origin = project['sensors'][spatial['reference_sensor']]['native_origin_in_input_m']
        translation = -rotation @ np.array(front_origin)
    transform = np.eye(4)
    transform[:3,:3], transform[:3,3] = rotation, translation
    mechanical = np.eye(4)
    if origin['mode'] == 'lidar_x_midpoint':
        centers = []
        for name in origin['midpoint_lidars']:
            point = np.r_[project['sensors'][name]['native_origin_in_input_m'], 1.]
            centers.append((transform @ relative[name] @ point)[:3])
        mechanical[0,3] = -np.mean(centers,axis=0)[0]
        transform = mechanical @ transform
    return transform, mechanical, relative


def _sensor(project, name, pose, reference):
    source = project['sensors'][name]
    pose = se3(pose)
    r = Rotation.from_matrix(pose[:3,:3])
    item = {'kind': source['kind'], 'frame_id':source['frame_id'], 'topic':source['topic'],
            'T_base_sensor':pose.tolist(), 'T_sensor_base':np.linalg.inv(pose).tolist(),
            'T_reference_sensor':reference.tolist(), 'translation_m':pose[:3,3].tolist(),
            'quaternion_xyzw':r.as_quat().tolist(), 'rpy_xyz_deg':r.as_euler('xyz',degrees=True).tolist()}
    if project['base']['reference_sensor'] == 'front_lidar':
        item['T_frontInput_sensor'] = reference.tolist()
    if source['kind'] == 'camera':
        item.update({k:source[k] for k in ['K','D','image_size','camera_model']})
        item['coordinate_state'] = 'optical x right, y down, z forward'
        item['source'] = 'fixed-intrinsic chessboard/target reprojection optimization'
    elif source['kind'] == 'lidar':
        item['coordinate_state'] = source['input_coordinates'] + ' per-topic input XYZ'
        item['native_origin_in_input_m'] = source['native_origin_in_input_m']
        item['source'] = 'multi-frame lidar hole observations and camera target corners'
    else:
        item['coordinate_state'] = 'published IMU message axes'
    return item


def write_config(project, run_dir, spatial, imu_solution=None, *, calibration_only=False):
    run_dir = Path(run_dir)
    transform, mechanical, relative = base_transform(project, spatial)
    cfg = {'schema_version':2, 'installation_id':project['robot_id'], 'robot_id':project['robot_id'],
           'status':'engineering candidate; see retained validation evidence and source-dependent limitations',
           'transform_convention':'p_target = T_target_source @ p_source; homogeneous column vectors; translation meters',
           'base_frame':project['base']['frame_id'], 'reference_sensor':project['base']['reference_sensor'],
           'base_axes':'x configured forward projected on reference floor, y left by right-hand rule, z floor normal',
           'base_origin_mode':project['base']['origin']['mode'],
           'base_definition':project['base'], 'T_base_reference':transform.tolist(),
           'T_base_mechanical_reference':mechanical.tolist(),
           'mechanical_axes_assumption':'Nominal plate axes identified with reference-standing base axes; no independently surveyed plate tilt correction',
           'time_policy':'Spatial TF does not change timestamps; effective offsets are recording-session candidates in the time report',
           'input_cloud_policy':'Use each configured per-topic input XYZ coordinate convention; do not apply it to a differently transformed or fused cloud',
           'excluded_sensors':[n for n,s in project['sensors'].items() if not s.get('enabled',True)],
           'sensors':{}}
    if cfg['reference_sensor'] == 'front_lidar':
        cfg['T_base_frontInput'] = transform.tolist()
    for name, pose in relative.items():
        cfg['sensors'][name] = _sensor(project, name, transform @ pose, pose)
    cfg['nominal_lidar_origins']={}
    for name, source in enabled_sensors(project,'lidar').items():
        point=np.r_[source['native_origin_in_input_m'],1.]
        cfg['nominal_lidar_origins'][name]=(transform@relative[name]@point)[:3].tolist()
    if spatial['ground'].get('selection') == 'automatic_front_lidar':
        cfg['ground_reference'] = spatial['ground']
        cfg['base_axes'] = 'x forward projected on automatically extracted front lidar ground, y left, z ground normal'
    if project['base']['origin']['mode']=='lidar_x_midpoint':
        anchor = 'the mechanical anchor' if project['base']['origin']['anchor_sensors'] else 'the front lidar hardware origin'
        cfg['base_origin_limits'] = 'X is the longitudinal midpoint of the two lidar hardware origins. Y/Z are defined by ' + anchor + '.'
    if imu_solution is not None:
        imus = enabled_sensors(project,'imu')
        if len(imus) != 1:
            raise ValueError('IMU结果需要唯一的IMU传感器')
        name = next(iter(imus))
        pose = se3(imu_solution['T_base_imu'])
        item = _sensor(project, name, pose, np.linalg.inv(transform) @ pose)
        item.update(source='joint dynamic rotation; '+project['imu']['translation_mode']+' translation',
                    translation_dynamically_identified=bool(imu_solution.get('translation_dynamically_identified',False)),
                    measurement_policy='Rotate angular velocity and acceleration vectors with R; acceleration at the base origin additionally needs angular-acceleration and centripetal lever-arm compensation',
                    calibration_status=imu_solution.get('status','engineering_candidate'))
        cfg['sensors'][name] = item
    expected = set(enabled_sensors(project)) - (set(enabled_sensors(project,'imu')) if imu_solution is None else set())
    if set(cfg['sensors']) != expected:
        raise ValueError('空间解缺少启用的传感器：'+', '.join(sorted(expected-set(cfg['sensors']))))
    if project['base'].get('align_to_imu') and imu_solution is not None:
        cfg['solver_reference'] = copy.deepcopy(cfg)
        cfg['solver_reference']['base_frame'] = 'solver_reference'
        change = np.linalg.inv(se3(imu_solution['T_base_imu']))
        cfg['T_base_solver'] = change.tolist()
        cfg['base_axes'] = 'Origin and axes coincide exactly with the published IMU measurement frame'
        cfg['base_origin_mode'] = 'imu'
        cfg['base_origin_limits'] = 'IMU measurement center and message axes; floor and mechanical anchors only define the intermediate solver reference'
        cfg['T_base_reference'] = (change @ transform).tolist()
        cfg['T_base_mechanical_reference'] = (change @ mechanical).tolist()
        if 'T_base_frontInput' in cfg:
            cfg['T_base_frontInput'] = cfg['T_base_reference']
        for name, item in cfg['sensors'].items():
            pose = change @ np.asarray(item['T_base_sensor'])
            if item['kind'] == 'imu':
                pose = np.eye(4)
            item.update(T_base_sensor=pose.tolist(),T_sensor_base=np.linalg.inv(pose).tolist(),
                        translation_m=pose[:3,3].tolist(),
                        quaternion_xyzw=Rotation.from_matrix(pose[:3,:3]).as_quat().tolist(),
                        rpy_xyz_deg=Rotation.from_matrix(pose[:3,:3]).as_euler('xyz',degrees=True).tolist())
        cfg['nominal_lidar_origins'] = {n:(change @ np.r_[v,1])[:3].tolist() for n,v in cfg['nominal_lidar_origins'].items()}
    folder = run_dir / 'config'
    write(folder/'calibration.json',cfg)
    write(folder/'calibration.yaml',cfg)
    if calibration_only:
        return cfg
    poses = {name:np.array(item['T_base_sensor']) for name,item in cfg['sensors'].items()}
    write(folder/'all_pairwise_extrinsics.json', {a+'<-'+b:(np.linalg.inv(A)@B).tolist() for a,A in poses.items() for b,B in poses.items()})
    write(folder/'reference_extrinsics.json', {'frame':project['sensors'][cfg['reference_sensor']]['frame_id'],
          'T_reference_sensor':{n:d['T_reference_sensor'] for n,d in cfg['sensors'].items()}})
    root = ET.Element('launch')
    root.append(ET.Comment('Offline export. Input point-cloud frames follow the project; no time compensation.'))
    for index, (name, item) in enumerate(cfg['sensors'].items()):
        args = ' '.join(format(float(v), '.17g') for v in item['translation_m']+item['quaternion_xyzw'])
        ET.SubElement(root,'node',pkg='tf2_ros',type='static_transform_publisher',name='calib_'+str(index)+'_'+name.replace('-','_').replace('.','_'),
                      args=args+' '+cfg['base_frame']+' '+item['frame_id'])
        if item['kind'] == 'camera':
            model = 'equidistant' if item['camera_model'] == 'fisheye' else item['camera_model']
            info = {'image_width':item['image_size'][0], 'image_height':item['image_size'][1], 'camera_name':name,
                    'distortion_model':model,'camera_matrix':{'rows':3,'cols':3,'data':np.array(item['K']).ravel().tolist()},
                    'distortion_coefficients':{'rows':1,'cols':len(item['D']),'data':item['D']},
                    'rectification_matrix':{'rows':3,'cols':3,'data':np.eye(3).ravel().tolist()},
                    'projection_matrix':{'rows':3,'cols':4,'data':np.column_stack([item['K'],np.zeros(3)]).ravel().tolist()}}
            write(folder/(name+'_camera_info.yaml'),info)
    (folder/'sensor_static_tf.launch').write_text(ET.tostring(root,encoding='unicode')+'\n')
    return cfg


def verify_config(run_dir, *, calibration_only=False):
    folder = Path(run_dir)/'config'
    cfg = read(folder/'calibration.json')
    if read(folder/'calibration.yaml') != cfg:
        raise ValueError('JSON与YAML配置不同')
    poses = {n:se3(s['T_base_sensor']) for n,s in cfg['sensors'].items()}
    if cfg.get('base_origin_mode') == 'imu':
        change = se3(cfg['T_base_solver'])
        original = cfg['solver_reference']
        for name, pose in poses.items():
            if not np.allclose(pose,change @ se3(original['sensors'][name]['T_base_sensor']),atol=1e-10,rtol=0):
                raise ValueError('IMU基座换算不一致：'+name)
            if cfg['sensors'][name]['kind']=='imu' and not np.array_equal(pose,np.eye(4)):
                raise ValueError('IMU与base_link未完全重合')
    max_error = 0.
    for name, pose in poses.items():
        s = cfg['sensors'][name]
        max_error = max(max_error,float(np.max(abs(np.linalg.inv(pose)-s['T_sensor_base']))))
        max_error = max(max_error,float(np.max(abs(Rotation.from_quat(s['quaternion_xyzw']).as_matrix()-pose[:3,:3]))))
        max_error = max(max_error,float(np.max(abs(Rotation.from_euler('xyz',s['rpy_xyz_deg'],degrees=True).as_matrix()-pose[:3,:3]))))
        if not np.allclose(pose[:3,3],s['translation_m'],rtol=0,atol=1e-12):
            raise ValueError(name+'平移与矩阵不一致')
    directed_pairs = 0
    if not calibration_only:
        directed_pairs, extra_error = _verify_auxiliary_configs(folder, cfg, poses)
        max_error = max(max_error, extra_error)
    if max_error > 1e-10:
        raise ValueError('空间矩阵之间不一致：'+str(max_error))
    return {'status':'passed','sensors':len(poses),'directed_pairs':directed_pairs,'maximum_algebraic_error':max_error,
            'absolute_accuracy_verified':False}


def _verify_auxiliary_configs(folder, cfg, poses):
    pairs = read(folder/'all_pairwise_extrinsics.json')
    if len(pairs) != len(poses)**2:
        raise ValueError('两两外参数量不完整')
    max_error = 0.
    for name, pose in poses.items():
        for other, t in poses.items():
            max_error = max(max_error,float(np.max(abs(np.linalg.inv(pose)@t-pairs[name+'<-'+other]))))
        s = cfg['sensors'][name]
        if s['kind'] == 'camera':
            info = read(folder/(name+'_camera_info.yaml'))
            expected_model = 'equidistant' if s['camera_model']=='fisheye' else s['camera_model']
            if (info['distortion_model'] != expected_model or
                    [info['image_width'],info['image_height']] != s['image_size'] or
                    not np.allclose(info['camera_matrix']['data'],np.asarray(s['K']).reshape(-1),atol=1e-12,rtol=0) or
                    not np.allclose(info['distortion_coefficients']['data'],s['D'],atol=1e-12,rtol=0)):
                raise ValueError(name+' camera_info与主配置不同')
    nodes = ET.parse(folder/'sensor_static_tf.launch').getroot().findall('node')
    frames = {s['frame_id']:s for s in cfg['sensors'].values()}
    if len(nodes) != len(poses) or {n.get('args').split()[-1] for n in nodes} != set(frames):
        raise ValueError('静态TF的传感器集合错误')
    for node in nodes:
        args = node.get('args').split(); s=frames[args[-1]]
        if args[-2] != cfg['base_frame'] or not np.allclose([float(v) for v in args[:7]],s['translation_m']+s['quaternion_xyzw'],atol=1e-12,rtol=0):
            raise ValueError('静态TF数值不一致')
    return len(pairs), max_error


def compare_reference(project, run_dir):
    source = project['verification'].get('reference_bundle')
    if not source:
        return {'status':'not_requested'}
    path = Path(source)
    if path.is_dir():
        path = path/('config/calibration.json' if (path/'config/calibration.json').exists() else 'calibration.json')
    reference, current = read(path), read(Path(run_dir)/'config/calibration.json')
    if set(reference['sensors']) != set(current['sensors']):
        raise ValueError('参考结果与新结果的传感器集合不同，不能自动宣称精度相同')
    rows = {}
    for name, item in current['sensors'].items():
        a,b = np.array(item['T_base_sensor']),np.array(reference['sensors'][name]['T_base_sensor'])
        rows[name] = {'rotation_difference_deg':float(np.degrees(Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude())),
                      'translation_difference_m':float(np.linalg.norm(a[:3,3]-b[:3,3]))}
    cfg = project['verification']
    passed = all(v['rotation_difference_deg'] <= cfg['rotation_tolerance_deg'] and v['translation_difference_m'] <= cfg['translation_tolerance_m'] for v in rows.values())
    report = {'status':'passed' if passed else 'different','reference':str(path),'sensors':rows,
              'maximum_rotation_difference_deg':max(v['rotation_difference_deg'] for v in rows.values()),
              'maximum_translation_difference_m':max(v['translation_difference_m'] for v in rows.values()),
              'thresholds':{k:cfg[k] for k in ['rotation_tolerance_deg','translation_tolerance_m']},
              'scope':'Regression comparison only; reference output is never an input to the solvers and is not absolute ground truth'}
    write(Path(run_dir)/'reports/reference_comparison.json',report)
    if not passed and cfg.get('require_reference_match'):
        raise ValueError('重新求解结果与参考结果超过配置容差，请查看reference_comparison.json')
    return report
