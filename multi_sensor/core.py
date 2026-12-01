"""Project bookkeeping, rigid transform graph, audits and offline exports.

This module assembles solver outputs. It does not fit sensor extrinsics or
claim that algebraic consistency alone establishes calibration accuracy.
"""
import copy
import hashlib
import html
import json
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

CONVENTION = 'p_target = T_target_source @ p_source; homogeneous column vectors; meters'


def read(path):
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('文件顶层必须是字典: '+str(path))
    return data


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    """Atomic replacement of one project file; output bundles use directory rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
            if path.suffix == '.json' else yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    fd, name = tempfile.mkstemp(prefix='.'+path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def matrix(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('外参必须是有限的4×4齐次矩阵')
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError('齐次矩阵末行必须为[0,0,0,1]')
    R = T[:3, :3]
    if not np.allclose(R.T@R, np.eye(3), atol=1e-6, rtol=0) or abs(np.linalg.det(R)-1) > 1e-6:
        raise ValueError('旋转必须满足RᵀR=I、det(R)=+1；不自动修正缩放或镜像')
    return T


def error(A, B):
    return {'rotation_deg': float(np.degrees(Rotation.from_matrix(A[:3, :3].T@B[:3, :3]).magnitude())),
            'translation_m': float(np.linalg.norm(A[:3, 3]-B[:3, 3]))}


def new_project(directory, robot_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', robot_id):
        raise ValueError('设备ID使用字母、数字、下划线、点或短横线，最长80字符')
    path = Path(directory).resolve()/'project.yaml'
    if path.exists():
        raise ValueError('项目已存在，请打开已有项目或使用新的目录')
    sensors = {}
    inventory = [('front_lidar', 'lidar', '/front_up/rslidar_points', 'front_lidar'),
        ('rear_lidar', 'lidar', '/back_down/rslidar_points', 'rear_lidar'),
        ('left', 'camera', '/s36/left/image/compressed', 's36_left_optical'),
        ('right', 'camera', '/s36/right/image/compressed', 's36_right_optical')]
    inventory += [('cam%d'%i, 'camera', '/cam%d/image/compressed'%i,
                   'surround_cam%d_optical'%i) for i in range(4)]
    inventory += [('imu', 'imu', '/imu/data', 'imu_link')]
    for name, kind, topic, frame in inventory:
        sensors[name] = {'kind': kind, 'topic': topic, 'frame_id': frame,
                         'serial': '', 'required': True}
        if kind == 'camera':
            sensors[name].update(camera_model='', K=None, D=None, image_size=None)
    p = {'schema_version': 1, 'robot_id': robot_id, 'created_at': datetime.now().isoformat(),
         'units': 'm', 'transform_convention': CONVENTION,
         'base': {'frame_id': 'wuba_base', 'definition': '',
                  'reference_posture': '', 'axes': 'x forward, y left, z up in reference posture'},
         'sensors': sensors, 'edges': [], 'datasets': [],
         'cloud': {'topic': '/robot/lidar', 'frame_id': 'wuba_base', 'coordinates': 'base',
                   'point_time_field': 'timestamp', 'point_time_semantics': 'absolute_seconds',
                   'time_order_verified': False},
         'imu_calibration': {'method': 'pending', 'translation_source': 'pending',
             'motion': 'walking_variable_height', 'height_prior': None,
             'origin_approximation': '', 'time_offsets': []},
         'validation': {'status': 'pending', 'report': None,
                        'rotation_repeatability_deg': None, 'translation_repeatability_m': None},
         'thresholds': {'rotation_deg': .5, 'translation_m': .01},
         'history': []}
    write(path, p)
    return path


def load_project(path):
    p = read(path)
    if p.get('schema_version') != 1 or not p.get('robot_id') or not isinstance(p.get('sensors'), dict):
        raise ValueError('不是schema_version=1的多传感器项目')
    return p


def resolve_graph(p):
    nodes = {'base'} | set(p['sensors'])
    adjacency = {n: [] for n in nodes}
    ids = set()
    for e in p['edges']:
        if e.get('id') in ids or not e.get('id'):
            raise ValueError('外参边id缺失或重复')
        ids.add(e['id'])
        a, b = e['target'], e['source']
        if a not in nodes or b not in nodes or a == b:
            raise ValueError('外参边节点无效: '+e['id'])
        if e.get('units', 'm') != 'm':
            raise ValueError('外参边单位必须为m: '+e['id'])
        T = matrix(e['T_target_source'])
        adjacency[a].append((b, T))
        adjacency[b].append((a, np.linalg.inv(T)))
    poses = {'base': np.eye(4)}
    queue = deque(['base'])
    while queue:
        n = queue.popleft()
        for neighbor, T in adjacency[n]:
            if neighbor not in poses:
                poses[neighbor] = poses[n]@T
                queue.append(neighbor)
    loops = []
    for e in p['edges']:
        a, b = e['target'], e['source']
        if a in poses and b in poses:
            loops.append(dict(edge=e['id'], **error(poses[a]@matrix(e['T_target_source']), poses[b])))
    return poses, loops


def add_edge(path, edge_id, target, source, transform, method, evidence=None):
    p = load_project(path)
    e = {'id': edge_id, 'target': target, 'source': source, 'units': 'm',
         'T_target_source': matrix(transform).tolist(), 'method': method,
         'evidence': str(Path(evidence).resolve()) if evidence else None}
    if evidence:
        e['evidence_sha256'] = digest(evidence)
    previous = [old for old in p['edges'] if old['id'] == edge_id]
    p['edges'] = [old for old in p['edges'] if old['id'] != edge_id]+[e]
    resolve_graph(p)
    p['validation']['status'] = 'pending'
    p['history'].append({'operation': 'set_edge', 'at': datetime.now().isoformat(),
                         'id': edge_id, 'previous': previous, 'current': e})
    write(path, p)


def import_calibration(path, source, source_robot_id, base_equivalent=False):
    p, c = load_project(path), read(source)
    if source_robot_id != p['robot_id'] or c.get('robot_id', source_robot_id) != p['robot_id']:
        raise ValueError('结果的设备ID与项目不一致；不能把另一只狗的外参导入为本机结果')
    if 'sensors' not in c:
        raise ValueError('需要含sensors/T_base_sensor的完整结果；单条结果请用添加外参边')
    if c.get('base_frame') != p['base']['frame_id'] and not base_equivalent:
        raise ValueError('基座名称不同；确认原点与轴完全相同后使用--base-equivalent，不能仅凭名称猜测')
    if base_equivalent:
        p['base']['definition'] = c.get('base_origin_status', p['base']['definition'])
        p['base']['reference_posture'] = p['base']['reference_posture'] or '源结果定义的参考姿态，需核对本机'
    for name, sensor in c['sensors'].items():
        if name not in p['sensors']:
            raise ValueError('源结果包含未登记传感器: '+name)
        matrix(sensor['T_base_sensor'])
        if 'T_sensor_base' in sensor:
            if not np.allclose(matrix(sensor['T_sensor_base'])@matrix(sensor['T_base_sensor']), np.eye(4), atol=1e-6):
                raise ValueError('源结果正反外参不互逆: '+name)
        for key in ['frame_id', 'topic', 'K', 'D', 'camera_model', 'image_size']:
            if key in sensor:
                p['sensors'][name][key] = copy.deepcopy(sensor[key])
        p['edges'] = [e for e in p['edges'] if e['id'] != 'import:'+name]
        p['edges'].append({'id': 'import:'+name, 'target': 'base', 'source': name,
            'units': 'm', 'T_target_source': sensor['T_base_sensor'],
            'method': sensor.get('source', 'imported result; not independently validated'),
            'evidence': str(Path(source).resolve()), 'evidence_sha256': digest(source)})
    if 'imu' in c['sensors']:
        imu = c['sensors']['imu']
        p['imu_calibration']['translation_source'] = imu.get('translation_source', 'unreviewed import')
        p['imu_calibration']['method'] = 'unreviewed_import'
        p['imu_calibration']['origin_approximation'] = imu.get('origin_approximation', '')
    p['validation']['status'] = 'pending'
    p['history'].append({'operation': 'import', 'source': str(Path(source).resolve()),
        'sha256': digest(source), 'source_robot_id': source_robot_id,
        'embedded_robot_id': c.get('robot_id'), 'base_equivalence_asserted': base_equivalent})
    resolve_graph(p)
    write(path, p)


def register_data(path, source, role):
    p = load_project(path)
    if role not in ('calibration', 'validation', 'diagnostic'):
        raise ValueError('数据用途必须为calibration/validation/diagnostic')
    source = Path(source).resolve()
    h = digest(source)
    for d in p['datasets']:
        if d['sha256'] == h and d['role'] != role and {d['role'], role} == {'calibration', 'validation'}:
            raise ValueError('同一内容的数据不能同时参与标定和独立验证，即使文件已重命名')
    item = {'path': str(source), 'sha256': h, 'size_bytes': source.stat().st_size, 'role': role}
    p['datasets'] = [d for d in p['datasets'] if d['path'] != str(source)]+[item]
    p['validation']['status'] = 'pending'
    write(path, p)


def import_intrinsics(path, source, sensor_name):
    p, c = load_project(path), read(source)
    if sensor_name not in p['sensors'] or p['sensors'][sensor_name]['kind'] != 'camera':
        raise ValueError('请选择已登记的相机')
    K = np.asarray(c['camera_matrix']['data'] if 'camera_matrix' in c else c['K'], float).reshape(3, 3)
    D = np.asarray(c['distortion_coefficients']['data'] if 'distortion_coefficients' in c else c['D'], float).reshape(-1)
    model = c.get('distortion_model', c.get('camera_model', ''))
    size = c.get('image_size', [c.get('image_width'), c.get('image_height')])
    if not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0 or any(v is None or v <= 0 for v in size):
        raise ValueError('相机内参或分辨率无效')
    p['sensors'][sensor_name].update(K=K.tolist(), D=D.tolist(), camera_model=model, image_size=list(size),
                                   intrinsics_source=str(Path(source).resolve()), intrinsics_sha256=digest(source))
    p['validation']['status'] = 'pending'
    write(path, p)


def import_ring(path, source, source_robot_id):
    p, c = load_project(path), read(source)
    if source_robot_id != p['robot_id'] or c.get('robot_id', source_robot_id) != p['robot_id']:
        raise ValueError('环视结果设备ID与项目不一致')
    if c.get('label_frame', {}).get('name') != 'cam0':
        raise ValueError('只接受Tab9以cam0为锚点的环视相对外参；不推断它到基座的连接')
    for name in ['cam0', 'cam1', 'cam2', 'cam3']:
        if name not in p['sensors']:
            raise ValueError('项目缺少相机: '+name)
        T = matrix(c['frames'][name]['T_label_from_frame'])
        inv = c['frames'][name].get('T_frame_from_label')
        if inv is not None and not np.allclose(matrix(inv)@T, np.eye(4), atol=1e-6):
            raise ValueError('环视正反外参不互逆: '+name)
        cam = c['cameras'][name]
        p['sensors'][name].update(K=np.asarray(cam['K']).reshape(3, 3).tolist(), D=np.asarray(cam['D']).ravel().tolist(),
            camera_model=cam.get('distortion_model', cam.get('camera_model', '')),
            image_size=cam.get('image_size', [cam.get('image_width'), cam.get('image_height')]))
        if name != 'cam0':
            edge_id = 'ring:'+name
            p['edges'] = [e for e in p['edges'] if e['id'] != edge_id]+[{
                'id': edge_id, 'target': 'cam0', 'source': name, 'units': 'm',
                'T_target_source': T.tolist(), 'method': 'Tab9 ring bundle adjustment',
                'evidence': str(Path(source).resolve()), 'evidence_sha256': digest(source)}]
    p['validation']['status'] = 'pending'
    resolve_graph(p)
    write(path, p)


def audit(path, verify_files=False):
    p = load_project(path)
    errors, warnings = [], []
    poses, loops = {}, []
    if p.get('units') != 'm' or p.get('transform_convention') != CONVENTION:
        errors.append('单位/方向约定不匹配，必须显式使用m和T_target_source')
    if not p['base'].get('definition') or not p['base'].get('reference_posture'):
        errors.append('尚未定义本机基座原点和参考姿态')
    frames = [p['base']['frame_id']]+[s['frame_id'] for s in p['sensors'].values()]
    if len(set(frames)) != len(frames) or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_/]*', f) for f in frames):
        errors.append('输出TF的frame_id必须唯一且为有效名称；原始rslidar共名须按话题区分')
    if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', n) or n == 'base' for n in p['sensors']):
        errors.append('传感器键需使用字母、数字、下划线，且不能使用保留节点base')
    if len({s['topic'] for s in p['sensors'].values()}) != len(p['sensors']):
        errors.append('不同物理传感器不能共享同一个输入话题')
    try:
        poses, loops = resolve_graph(p)
        for name, s in p['sensors'].items():
            if s.get('required', True) and name not in poses:
                errors.append('传感器未连接到基座: '+name)
            if not s.get('serial'):
                warnings.append('未登记序列号: '+name)
            if not str(s.get('topic', '')).startswith('/'):
                errors.append('话题必须是绝对名称: '+name)
            if s['kind'] == 'camera':
                try:
                    K, D = np.asarray(s.get('K'), float), np.asarray(s.get('D'), float)
                    model = s.get('camera_model')
                    count = {'fisheye': (4,), 'equidistant': (4,), 'plumb_bob': (4, 5),
                             'rational_polynomial': (8, 12, 14)}.get(model, ())
                    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
                        or D.ndim != 1 or len(D) not in count or not np.isfinite(D).all()
                        or len(s['image_size']) != 2 or min(s['image_size']) <= 0):
                        raise ValueError()
                except (ValueError, TypeError, KeyError):
                    errors.append('缺少有效内参、畸变模型或分辨率: '+name)
        for d in loops:
            if d['rotation_deg'] > p['thresholds']['rotation_deg'] or d['translation_m'] > p['thresholds']['translation_m']:
                errors.append('外参闭环不一致: '+d['edge'])
    except (ValueError, KeyError, TypeError) as ex:
        errors.append(str(ex))
    imu = p['imu_calibration']
    if imu['method'] not in ('pending', 'unreviewed_import', 'mechanical_assisted', 'gril_fixed_height', 'li_init', 'motion_batch'):
        errors.append('未知IMU方法，请明确使用的模型及其适用条件')
    if imu['method'] == 'gril_fixed_height':
        h = imu.get('height_prior') or {}
        if not (h.get('independent_measurement') is True and h.get('applicable_to_motion') is True
                and isinstance(h.get('value_m'), (float, int)) and 0 < h['value_m'] < 5):
            errors.append('GRIL恒高模型需独立高度测量且适用于该段运动；静止高度不能套用于变高行走')
    if imu['method'] in ('pending', 'unreviewed_import'):
        warnings.append('IMU方法/平移来源尚未审核，不能标为六自由度标定通过')
    if 'mechanical' in str(imu.get('translation_source', '')).lower() or imu['method'] == 'mechanical_assisted':
        warnings.append('IMU平移使用机械测量，不代表由运动独立标定；原点近似和测量误差需随结果交付')
    if p['cloud']['coordinates'] == 'base' and p['cloud']['frame_id'] != p['base']['frame_id']:
        errors.append('融合点云frame与项目基座不一致，需先明确原点/轴或显式转换')
    if not p['cloud'].get('time_order_verified'):
        warnings.append('尚未核对融合点云逐点时间顺序；配置导出不会修复拼接乱序或时钟偏差')
    hashes = {}
    for d in p['datasets']:
        hashes.setdefault(d['sha256'], set()).add(d['role'])
        if verify_files and (not Path(d['path']).is_file() or digest(d['path']) != d['sha256']):
            errors.append('数据缺失或哈希改变: '+d['path'])
    if any({'calibration', 'validation'} <= roles for roles in hashes.values()):
        errors.append('标定与验证数据内容重叠')
    roles = {d['role'] for d in p['datasets']}
    independent = {'calibration', 'validation'} <= roles
    if not independent:
        warnings.append('尚未登记互相独立的标定和验证数据')
    if verify_files:
        for e in p['edges']:
            if e.get('evidence') and (not Path(e['evidence']).is_file() or digest(e['evidence']) != e.get('evidence_sha256')):
                errors.append('外参原始结果缺失或被修改: '+e['id'])
        for n, s in p['sensors'].items():
            if s.get('intrinsics_source') and (not Path(s['intrinsics_source']).is_file()
                    or digest(s['intrinsics_source']) != s.get('intrinsics_sha256')):
                errors.append('相机内参原始结果缺失或被修改: '+n)
    v = p['validation']
    report_ok = False
    if v.get('report') and Path(v['report']).is_file():
        report_ok = bool(v.get('report_sha256') and digest(v['report']) == v['report_sha256'])
    metrics_ok = all(isinstance(v.get(k), (int, float)) and np.isfinite(v[k]) and 0 <= v[k] <= p['thresholds'][t]
                     for k, t in [('rotation_repeatability_deg', 'rotation_deg'), ('translation_repeatability_m', 'translation_m')])
    ready = bool(not errors and not any(not s.get('serial') for s in p['sensors'].values()) and independent
        and v['status'] == 'passed' and report_ok and metrics_ok and verify_files
        and imu['method'] not in ('pending', 'unreviewed_import')
        and imu.get('translation_source') not in (None, '', 'pending'))
    if not ready:
        warnings.append('当前只能导出候选；矩阵自洽不能代替独立实测验收')
    return {'robot_id': p['robot_id'], 'errors': errors, 'warnings': warnings,
            'connected_sensors': [n for n in p['sensors'] if n in poses],
            'loop_residuals': loops, 'ready_for_release': ready,
            'input_hashes_verified': verify_files,
            'scope': 'engineering consistency checks; no absolute metrology accuracy claim'}


def _bundle(p, poses, a):
    c = {'robot_id': p['robot_id'], 'schema_version': 1, 'transform_convention': CONVENTION,
         'base_frame': p['base']['frame_id'], 'base_axes': p['base']['axes'],
         'base_origin_status': p['base']['definition'], 'reference_posture': p['base']['reference_posture'],
         'status': 'reviewed engineering calibration' if a['ready_for_release'] else 'experimental candidate; not released',
         'imu_included': 'imu' in poses, 'imu_calibration': p['imu_calibration'], 'sensors': {}}
    for n, s in p['sensors'].items():
        if n not in poses:
            continue
        T = poses[n]
        c['sensors'][n] = dict(copy.deepcopy(s), T_base_sensor=T.tolist(),
            T_sensor_base=np.linalg.inv(T).tolist(), translation_m=T[:3, 3].tolist(),
            quaternion_xyzw=Rotation.from_matrix(T[:3, :3]).as_quat().tolist(),
            rpy_xyz_deg=Rotation.from_matrix(T[:3, :3]).as_euler('xyz', degrees=True).tolist())
    # Compatibility with the existing TF and independent ring/target viewers.
    c['label_frame'] = {'name': p['base']['frame_id'], 'axes': p['base']['axes']}
    c['frames'] = {p['base']['frame_id']: {'T_label_from_frame': np.eye(4).tolist(), 'T_frame_from_label': np.eye(4).tolist()}}
    c['cameras'] = {}
    for n, s in c['sensors'].items():
        c['frames'][s['frame_id']] = {'T_label_from_frame': s['T_base_sensor'], 'T_frame_from_label': s['T_sensor_base']}
        if s['kind'] == 'camera':
            c['cameras'][n] = {'frame': s['frame_id'], 'K': s['K'], 'D': s['D'], 'image_size': s['image_size'],
                                 'distortion_model': 'equidistant' if s['camera_model'] == 'fisheye' else s['camera_model']}
    return c


def super_lio_config(p, poses, cloud_mode):
    if 'imu' not in poses:
        raise ValueError('缺少IMU外参，不能导出Super-LIO')
    B = poses['imu']
    if cloud_mode == 'fused_base':
        if p['cloud']['coordinates'] != 'base' or p['cloud']['frame_id'] != p['base']['frame_id']:
            raise ValueError('融合点云尚未确认在项目基座坐标中')
        T = np.linalg.inv(B)
        topic = p['cloud']['topic']
    else:
        if cloud_mode not in ('front_lidar', 'rear_lidar') or cloud_mode not in poses:
            raise ValueError('不支持的原始点云坐标或缺少该雷达外参')
        T = np.linalg.inv(B)@poses[cloud_mode]
        topic = p['sensors'][cloud_mode]['topic']
    if p['cloud']['point_time_semantics'] != 'absolute_seconds' or p['cloud']['point_time_field'] != 'timestamp':
        raise ValueError('当前Super-LIO类型2要求timestamp=float64绝对秒；其他格式需先适配代码')
    # ROSWrapper M3(pointer) uses Eigen's column-major constructor.
    ext = np.r_[T[:3, 3], T[:3, :3].ravel(order='F')].tolist()
    robo = np.r_[B[:3, 3], Rotation.from_matrix(B[:3, :3]).as_euler('xyz', degrees=True)].tolist()
    return {'lio': {
        'map': {'save_map': False, 'if_filter': False, 'save_map_dir': 'map', 'map_name': 'airy.pcd', 'ds_size': .3, 'save_interval': 500},
        'ros': {'lidar_topic': topic, 'imu_topic': p['sensors']['imu']['topic']},
        'sensor': {'lidar_type': 2, 'blind': .35, 'maxrange': 30., 'filter_rate': 3,
            'enable_downsample': True, 'voxel_fliter_size': .3, 'gravity_norm': 9.8,
            'imu_type': 1, 'imu_na': .1, 'imu_ng': .1, 'imu_nba': .0001, 'imu_nbg': .0001},
        'extrinsic': {'lidar_imu': ext, 'odom_robo': robo},
        'hash_map': {'hash_capacity': 2000000, 'vox_resolution': .3},
        'kf': {'kf_type': 0, 'kf_max_iterations': 4, 'kf_align_gravity': True, 'kf_quit_eps': .001},
        'output': {'robot': False, 'plan_env_world': False, 'plan_env_body': False, 'ml_map': False, 'planner': False, 'map': True, 'dense': True, 'pub_step': 1},
        'eva': {'timer': True}}}


def export_bundle(path, destination, cloud_mode='fused_base'):
    p = load_project(path)
    a = audit(path, verify_files=True)
    if a['errors']:
        raise ValueError('导出前需修正:\n'+'\n'.join(a['errors']))
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('输出目录已存在；使用新目录保留版本，不覆盖历史结果')
    poses, _ = resolve_graph(p)
    c = _bundle(p, poses, a)
    # Validate downstream export before creating any final output directory.
    sl = super_lio_config(p, poses, cloud_mode)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.calib-', dir=str(destination.parent)))
    try:
        write(tmp/'calibration.yaml', c)
        write(tmp/'calibration.json', c)
        P = {n: poses[n] for n in c['sensors']}
        write(tmp/'all_pairwise_extrinsics.json', {a+'<-'+b: (np.linalg.inv(A)@B).tolist() for a, A in P.items() for b, B in P.items()})
        launch = ET.Element('launch')
        for n, s in c['sensors'].items():
            vals = s['translation_m']+s['quaternion_xyzw']
            ET.SubElement(launch, 'node', {'pkg': 'tf2_ros', 'type': 'static_transform_publisher',
                'name': 'calib_'+n, 'args': ' '.join('%.16g'%v for v in vals)+' '+p['base']['frame_id']+' '+s['frame_id']})
        ET.ElementTree(launch).write(tmp/'sensor_static_tf.launch', encoding='unicode')
        for n, s in c['sensors'].items():
            if s['kind'] == 'camera':
                model = 'equidistant' if s['camera_model'] == 'fisheye' else s['camera_model']
                write(tmp/(n+'_camera_info.yaml'), {'image_width': s['image_size'][0], 'image_height': s['image_size'][1],
                    'camera_name': n, 'distortion_model': model,
                    'camera_matrix': {'rows': 3, 'cols': 3, 'data': np.asarray(s['K']).ravel().tolist()},
                    'distortion_coefficients': {'rows': 1, 'cols': len(s['D']), 'data': s['D']},
                    'rectification_matrix': {'rows': 3, 'cols': 3, 'data': np.eye(3).ravel().tolist()},
                    'projection_matrix': {'rows': 3, 'cols': 4, 'data': np.c_[s['K'], np.zeros(3)].ravel().tolist()}})
        write(tmp/'airy.yaml', sl)
        with (tmp/'airy.yaml').open('r+', encoding='utf-8') as f:
            body = f.read(); f.seek(0)
            f.write('# '+c['status']+'\n# Robot: '+p['robot_id']+'; input coordinates: '+cloud_mode+
                '\n# lidar_imu: T_imu_input, rotation COLUMN-MAJOR for the inspected Super-LIO loader.\n'
                '# Static TF does not correct clock offsets. Noise values are starting settings, not calibrated noise.\n'+body)
        write(tmp/'project_snapshot.yaml', p)
        write(tmp/'audit.json', a)
        write(tmp/'time_offsets.yaml', {'definition': 't_imu_raw = t_lidar + offset_s; corrected IMU stamp = raw - offset_s',
            'recording_specific': True, 'records': p['imu_calibration'].get('time_offsets', [])})
        (tmp/'README.md').write_text('# '+p['robot_id']+' 标定导出\n\n状态：'+c['status']+
            '\n\n本目录为离线交付，不会安装到ROS工作空间，不会启动TF。方向：'+CONVENTION+
            '\n\n点云输入：'+cloud_mode+'。Super-LIO旋转按列存储。时间偏移须按录制单独校正。'
            '\n\n相机camera_info为原始相机内参，projection_matrix为单目K|0，未生成双目校正或基线投影。'
            '\n\nIMU平移来源：'+str(p['imu_calibration']['translation_source'])+
            '\n\n警告：\n'+''.join('- '+w+'\n' for w in a['warnings']), encoding='utf-8')
        (tmp/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>标定审计</title>'
            '<style>body{max-width:1100px;margin:30px auto;font:16px/1.6 sans-serif}pre{white-space:pre-wrap}</style><h1>'+
            html.escape(p['robot_id'])+'</h1><pre>'+html.escape(json.dumps(a, ensure_ascii=False, indent=2))+'</pre>', encoding='utf-8')
        (tmp/'checksums.sha256').write_text(''.join(digest(f)+'  '+f.name+'\n' for f in sorted(tmp.iterdir()) if f.is_file()), encoding='utf-8')
        os.rename(tmp, destination)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return {'output': str(destination), 'sensors': len(c['sensors']), 'pairs': len(P)**2,
            'ready_for_release': a['ready_for_release']}
