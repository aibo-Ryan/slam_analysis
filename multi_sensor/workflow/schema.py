"""One editable project contains every dataset, sensor, board and mounting input."""
import copy
import re
from pathlib import Path

import numpy as np

from .common import read, write, enabled_sensors


def new_project(robot_id='new_rig'):
    return {
        'schema_version': 2, 'robot_id': robot_id, 'output_dir': 'runs',
        'installation_continuity': {'user_confirmed': False},
        'sensors': {}, 'data': {'surround': [], 'targets': [], 'dynamic': []},
        'boards': {
            'checkerboard': {'cols': 11, 'rows': 8, 'square_size_m': .04},
            'target': {'marker_size': .16, 'delta_width_qr_center': .55,
                       'delta_height_qr_center': .35, 'delta_width_circles': .5,
                       'delta_height_circles': .4, 'circle_radius': .12,
                       'marker_ids': [1, 2, 3, 4], 'aruco_dictionary': 'DICT_6X6_250'}},
        'base': {'align_to_imu': False, 'frame_id': 'base_link', 'reference_sensor': '', 'forward_axis': [1., 0., 0.],
                 'ground': {'bag': '', 'lidar': '', 'fraction': .5,
                            'roi': {'min': [.65, -1.5, -1.5], 'max': [4., 1.5, -.05]}},
                 'origin': {'mode': 'anchor_mean', 'anchor_sensors': [],
                            'anchor_mean_m': [0., 0., 0.], 'midpoint_lidars': [],
                            'explicit_translation_m': [0., 0., 0.]}},
        'imu': {'enabled': False, 'translation_mode': 'mechanical',
                'measurement_center_reference_m': None, 'measurement_center_confirmed': False},
        'options': {'spatial': {}, 'dynamic': {}, 'imu': {}},
        'verification': {'reference_bundle': '', 'rotation_tolerance_deg': .05,
                         'translation_tolerance_m': .002, 'require_reference_match': False}}


def merge(base, values):
    result = copy.deepcopy(base)
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _absolute(value, directory):
    if not value:
        return ''
    path = Path(value).expanduser()
    return str((directory / path).resolve() if not path.is_absolute() else path.resolve())


def _named_directional_sensor(sensors, pattern):
    matches = []
    for name, sensor in sensors.items():
        aliases = (name, sensor.get('topic', ''), sensor.get('frame_id', ''))
        if any(re.search(pattern, str(alias).lower()) for alias in aliases):
            matches.append(name)
    return matches[0] if len(matches) == 1 else ''


def named_front_sensor(sensors):
    return _named_directional_sensor(sensors, r'(?<![a-z0-9])front(?![a-z0-9])|前')


def named_rear_sensor(sensors):
    return _named_directional_sensor(sensors, r'(?<![a-z0-9])(?:rear|back)(?![a-z0-9])|后')


def automatic_ground_lidar(project):
    lidars = enabled_sensors(project, 'lidar')
    selected = project['base']['ground'].get('lidar')
    if selected:
        return selected if selected in lidars else ''
    if len(lidars) == 1:
        return next(iter(lidars))
    return named_front_sensor(lidars)


def front_lidar_cameras(project):
    lidar = automatic_ground_lidar(project)
    cameras = {row.get('camera') for row in project['data']['targets'] if row.get('lidar') == lidar}
    return {name: sensor for name, sensor in enabled_sensors(project, 'camera').items() if name in cameras}


def automatic_ground_camera(project):
    cameras = front_lidar_cameras(project)
    selected = project['base']['ground'].get('front_camera')
    if selected:
        return selected if selected in cameras else ''
    if len(cameras) == 1:
        return next(iter(cameras))
    return named_front_sensor(cameras)


def normalize_project(project, directory=None):
    if not isinstance(project, dict) or project.get('schema_version') != 2:
        raise ValueError('请打开 schema_version: 2 的联合标定项目；旧导入项目仍可使用旧CLI。')
    p = merge(new_project(), project)
    if directory is not None:
        directory = Path(directory)
        p['output_dir'] = _absolute(p['output_dir'], directory)
        for group in ['surround', 'targets', 'dynamic']:
            for record in p['data'][group]:
                record['bag'] = _absolute(record.get('bag', ''), directory)
        p['base']['ground']['bag'] = _absolute(p['base']['ground'].get('bag', ''), directory)
        p['verification']['reference_bundle'] = _absolute(p['verification'].get('reference_bundle', ''), directory)
        for sensor in p['sensors'].values():
            if sensor.get('intrinsics_path'):
                sensor['intrinsics_path'] = _absolute(sensor['intrinsics_path'], directory)
                if sensor.get('enabled', True) and sensor.get('kind') == 'camera':
                    sensor.update(load_intrinsics_file(sensor['intrinsics_path']))
    for sensor in p['sensors'].values():
        sensor.setdefault('enabled', True)
        if sensor.get('camera_model') == 'equidistant':
            sensor['camera_model'] = 'fisheye'
        if sensor.get('kind') == 'lidar' and sensor.get('input_coordinates') == 'native':
            sensor['native_origin_in_input_m'] = [0., 0., 0.]
    if p['base']['ground'].get('auto'):
        for key in ['bag', 'fraction', 'roi']:
            p['base']['ground'].pop(key, None)
        p['base']['reference_sensor'] = automatic_ground_lidar(p)
    return p


def load_project(path, resolve=False):
    path = Path(path).expanduser().resolve()
    return normalize_project(read(path), path.parent if resolve else None)


def save_project(path, project):
    p = normalize_project(project)
    write(path, p)


def load_intrinsics_file(path):
    """ROS camera_info, compact YAML/JSON, and vendor fx/fy/k1... text."""
    path = Path(path).expanduser()
    if path.suffix.lower() == '.txt':
        values = {}
        for line in path.read_text().splitlines():
            match = re.match(r'^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*([-+\d.eE]+)\s*$', line)
            if match:
                values[match[1]] = float(match[2])
        try:
            model = 'rational_polynomial' if any(k in values for k in ['k4','k5','k6']) else 'plumb_bob'
            names = ['k1','k2','p1','p2','k3'] + (['k4','k5','k6'] if model == 'rational_polynomial' else [])
            result = {'K': [[values['fx'], 0., values['cx']], [0., values['fy'], values['cy']], [0.,0.,1.]],
                      'D': [values.get(k, 0.) for k in names], 'camera_model': model,
                      'image_size': [int(values['imageWidth']), int(values['imageHeight'])]}
        except KeyError as exc:
            raise ValueError('厂家内参TXT缺少字段：' + str(exc))
    else:
        data = read(path)
        if 'camera_matrix' in data:
            result = {'K': np.array(data['camera_matrix']['data']).reshape(3,3).tolist(),
                      'D': data['distortion_coefficients']['data'], 'camera_model': data['distortion_model'],
                      'image_size': [data['image_width'], data['image_height']]}
        else:
            result = {k: data[k] for k in ['K', 'D', 'image_size', 'camera_model']}
    result['camera_model'] = {'equidistant':'fisheye','pinhole':'plumb_bob','rational':'rational_polynomial'}.get(result['camera_model'], result['camera_model'])
    errors = _camera_errors(result)
    if errors:
        raise ValueError(str(path) + '：' + '；'.join(errors))
    return result


def _vector(value, length=3):
    try:
        a = np.array(value, float)
        return a.shape == (length,) and np.isfinite(a).all()
    except (TypeError, ValueError):
        return False


def _roi(value):
    if not isinstance(value, dict) or not _vector(value.get('min')) or not _vector(value.get('max')):
        return False
    return bool(np.all(np.asarray(value['min'], float) < np.asarray(value['max'], float)))


def _rotation(value):
    try:
        matrix = np.asarray(value, float)
        return (matrix.shape == (3,3) and np.isfinite(matrix).all()
                and np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5, rtol=0)
                and abs(np.linalg.det(matrix)-1) < 1e-5)
    except (TypeError, ValueError):
        return False


def _positive(value):
    try:
        return bool(np.isfinite(float(value)) and float(value) > 0)
    except (TypeError, ValueError, OverflowError):
        return False


def _camera_errors(sensor):
    errors = []
    try:
        k = np.array(sensor['K'], float)
        d = np.array(sensor['D'], float).ravel()
        size = sensor['image_size']
        model = sensor['camera_model']
        if k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0 or not np.allclose(k[2], [0,0,1]):
            errors.append('K必须为有效3×3相机矩阵')
        if len(size) != 2 or min(size) <= 0:
            errors.append('必须填写图像宽高')
        if model not in ['plumb_bob','rational_polynomial','fisheye','equidistant']:
            errors.append('相机模型不支持')
        if not np.isfinite(d).all() or (model in ['fisheye','equidistant'] and len(d) != 4) or (model not in ['fisheye','equidistant'] and len(d) not in [0,4,5,8,12,14]):
            errors.append('畸变系数数量或数值不匹配')
    except (KeyError, TypeError, ValueError, IndexError):
        errors.append('请导入内参或填写K、D、image_size、camera_model')
    return errors


def validate_project(project, check_files=True):
    errors, warnings = [], []
    try:
        p = normalize_project(project)
        sensors = enabled_sensors(p)
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', p['robot_id']):
            errors.append('设备ID须为1–80个字母、数字、下划线、点或短横线')
        if not p.get('output_dir'):
            errors.append('请选择输出目录')
        if not sensors:
            errors.append('至少启用一个传感器')
        seen_frames, seen_topics = set(), set()
        for name, sensor in sensors.items():
            if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name):
                errors.append(name+'：传感器ID格式无效')
            if sensor.get('kind') not in ['camera','lidar','imu']:
                errors.append(name+'：类型须为camera/lidar/imu')
            frame, topic = sensor.get('frame_id',''), sensor.get('topic','')
            if not frame or any(c.isspace() for c in frame) or frame in seen_frames or frame == p['base']['frame_id']:
                errors.append(name+'：输出frame必须唯一且不同于基座')
            if not topic.startswith('/') or topic in seen_topics:
                errors.append(name+'：话题必须是唯一绝对名称')
            seen_frames.add(frame); seen_topics.add(topic)
            if sensor['kind'] == 'camera':
                if check_files and sensor.get('intrinsics_path') and not Path(sensor['intrinsics_path']).is_file():
                    errors.append(name+'：内参文件不存在')
                errors.extend(name+'：'+e for e in _camera_errors(sensor))
            if sensor['kind'] == 'lidar':
                if sensor.get('input_coordinates') not in ['native','driver_transformed']:
                    errors.append(name+'：必须明确输入XYZ是原生还是驱动已变换坐标')
                if not _vector(sensor.get('native_origin_in_input_m')):
                    errors.append(name+'：请填写名义雷达原点在输入坐标中的位置；原生XYZ应为[0,0,0]')
        if len(enabled_sensors(p,'imu')) > 1:
            errors.append('当前工作流每项目支持一个参考IMU；多IMU请分项目处理')
        adjacency = {name:set() for name,s in sensors.items() if s['kind'] != 'imu'}
        ids = set()
        for group in ['surround','targets','dynamic']:
            for i, row in enumerate(p['data'][group]):
                tag = row.get('id', '')
                if not re.fullmatch(r'[A-Za-z0-9_.-]+', tag) or tag in ids:
                    errors.append('采集记录ID缺失、重复或格式无效：'+tag)
                ids.add(tag)
                if not row.get('bag') or (check_files and not Path(row['bag']).is_file()):
                    errors.append(tag+'：bag路径不存在或为空')
                nodes = row.get('cameras',[]) if group == 'surround' else [row.get('lidar'),row.get('camera')] if group == 'targets' else []
                if group != 'dynamic':
                    if len(nodes) != 2 or len(set(nodes)) != 2 or any(n not in adjacency for n in nodes):
                        errors.append(tag+'：应绑定两个不同且启用的空间传感器')
                    else:
                        kinds = [sensors[n]['kind'] for n in nodes]
                        if kinds != (['camera','camera'] if group == 'surround' else ['lidar','camera']):
                            errors.append(tag+'：采集用途与传感器类型不匹配')
                        adjacency[nodes[0]].add(nodes[1]); adjacency[nodes[1]].add(nodes[0])
                if group == 'targets':
                    fractions = row.get('fractions', [.2,.5,.8])
                    if not fractions or any(not 0 <= float(f) <= 1 for f in fractions):
                        errors.append(tag+'：取样比例须位于0–1')
                    if row.get('camera_origin_hint_input_m') is not None and not _vector(row['camera_origin_hint_input_m']):
                        errors.append(tag+'：相机粗略位置须为3维米数值')
                    rotation_hint = row.get('rotation_hint_camera_lidar')
                    if rotation_hint is not None and not _rotation(rotation_hint):
                        errors.append(tag+'：rotation_hint_camera_lidar 必须为有限3×3旋转矩阵（正交且det=+1）')
                    bounds = row.get('roi')
                    if bounds and not _roi(bounds):
                        errors.append(tag+'：目标ROI的min/max必须是有限3维米数值且逐轴min<max')
        reference = p['base']['reference_sensor']
        if reference not in adjacency:
            errors.append('基座参考传感器必须是启用的空间传感器')
        else:
            connected, todo = {reference}, [reference]
            while todo:
                node = todo.pop()
                for neighbor in adjacency[node] - connected:
                    connected.add(neighbor); todo.append(neighbor)
            if connected != set(adjacency):
                errors.append('空间采集图不连通，缺少连接：'+', '.join(sorted(set(adjacency)-connected)))
        ground = p['base']['ground']
        if ground.get('auto'):
            lidar = automatic_ground_lidar(p)
            if not lidar:
                errors.append('无法识别前雷达，请在「传感器」页选择前雷达')
            elif not any(row.get('lidar') == lidar for row in p['data']['targets']):
                errors.append('自动提取地面需要登记前雷达的雷视联合 bag：'+lidar)
            elif ground.get('axis') is None and not automatic_ground_camera(p):
                errors.append('无法识别前相机，请在「传感器」页选择与前雷达联合采集的前相机')
            if ground.get('axis') is not None and (not _vector(ground['axis']) or np.linalg.norm(ground['axis']) < 1e-9):
                errors.append('地面朝上提示须为非零3维向量')
        else:
            if ground.get('lidar') not in enabled_sensors(p,'lidar'):
                errors.append('地面参考必须使用启用的雷达')
            if not ground.get('bag') or (check_files and not Path(ground['bag']).is_file()):
                errors.append('请选择参考站姿的地面bag')
            try:
                fraction = float(ground.get('fraction'))
                if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                    errors.append('地面取样比例须为0–1的有限数值')
            except (TypeError, ValueError, OverflowError):
                errors.append('地面取样比例须为0–1的有限数值')
            if not _roi(ground.get('roi')):
                errors.append('地面ROI的min/max必须是有限3维米数值且逐轴min<max')
        if not _vector(p['base']['forward_axis']) or np.linalg.norm(p['base']['forward_axis']) < 1e-9:
            errors.append('前向轴必须是非零3维向量')
        origin = p['base']['origin']; mode = origin['mode']
        if mode not in ['lidar_x_midpoint','anchor_mean','explicit']:
            errors.append('基座原点模式无效')
        if mode in ['lidar_x_midpoint','anchor_mean']:
            use_lidar_anchor = ground.get('auto') and mode == 'lidar_x_midpoint' and not origin['anchor_sensors']
            if (not use_lidar_anchor and not origin['anchor_sensors']) or any(n not in adjacency for n in origin['anchor_sensors']):
                errors.append('请选择有效的机械锚定传感器')
            if not _vector(origin['anchor_mean_m']):
                errors.append('机械锚定均值必须为3维米数值')
        if mode == 'lidar_x_midpoint' and (len(origin['midpoint_lidars']) != 2 or len(set(origin['midpoint_lidars'])) != 2 or any(n not in enabled_sensors(p,'lidar') for n in origin['midpoint_lidars'])):
            errors.append('纵向中点需要两台不同且启用的雷达。多于两台雷达时，请在「传感器」页确认前后雷达')
        if mode == 'explicit' and not _vector(origin['explicit_translation_m']):
            errors.append('显式基座平移必须为3维米数值')
        board = p['boards']['checkerboard']
        if (any(isinstance(board[k], bool) or not isinstance(board[k], int) or board[k] < 2 for k in ['cols','rows'])
                or not _positive(board['square_size_m'])):
            errors.append('棋盘内角点和格长无效')
        target = p['boards']['target']
        if any(not _positive(target[k]) for k in ['marker_size','delta_width_qr_center','delta_height_qr_center','delta_width_circles','delta_height_circles','circle_radius']):
            errors.append('圆孔/二维码板的所有尺寸必须为正数')
        marker_ids = target.get('marker_ids')
        marker_ids_valid = (isinstance(marker_ids, list) and len(marker_ids) == 4
                            and all(isinstance(i,int) and not isinstance(i,bool) and i >= 0 for i in marker_ids)
                            and len(set(marker_ids)) == 4)
        if not marker_ids_valid:
            errors.append('圆孔板需填写四个不同的非负整数marker_ids，顺序对应左上、右上、左下、右下')
        try:
            import cv2
            name = target.get('aruco_dictionary')
            if not isinstance(name,str) or not name.startswith('DICT_'):
                raise ValueError('字典名称须为DICT_*')
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,name))
            if marker_ids_valid and max(marker_ids) >= len(dictionary.bytesList):
                errors.append('marker_ids超出所选ArUco字典范围')
        except (AttributeError, TypeError, ValueError) as exc:
            errors.append('ArUco字典无效或当前OpenCV缺少aruco：'+str(exc))
        except ImportError:
            errors.append('目标板检测需要安装包含aruco的OpenCV')
        if p['base'].get('align_to_imu') and not p['imu']['enabled']:
            errors.append('基座与IMU重合需要启用IMU外参标定')
        if p['imu']['enabled']:
            if len(enabled_sensors(p,'imu')) != 1 or not p['data']['dynamic']:
                errors.append('IMU标定需要一个启用的IMU及动态bag')
            if not p['installation_continuity'].get('user_confirmed'):
                errors.append('请确认所选静态与动态数据之间的安装保持一致')
            if p['imu']['translation_mode'] == 'mechanical':
                if not p['imu']['measurement_center_confirmed'] or not _vector(p['imu']['measurement_center_reference_m']):
                    errors.append('机械平移需要填写并确认IMU测量中心在机械参考系的位置')
            elif p['imu']['translation_mode'] != 'dynamic':
                errors.append('IMU平移方法仅支持mechanical或dynamic')
        if p['data']['dynamic'] and not enabled_sensors(p,'imu'):
            errors.append('动态时间验证需要一个参考IMU话题')
        if enabled_sensors(p,'imu') and not p['imu']['enabled']:
            warnings.append('IMU仅用于动态时移参考，尚未请求导出IMU空间外参')
        warnings.append('交付默认是工程候选；求解成功和内部一致性不等同于独立精度验收。')
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        errors.append('配置结构或数值无效：'+str(exc))
    return {'errors': errors, 'warnings': warnings, 'valid': not errors}


def input_files(project):
    files = {row['bag'] for rows in project['data'].values() for row in rows if row.get('bag')}
    if not project['base']['ground'].get('auto') and project['base']['ground'].get('bag'):
        files.add(project['base']['ground']['bag'])
    for sensor in project['sensors'].values():
        if sensor.get('enabled', True) and sensor.get('intrinsics_path'):
            files.add(sensor['intrinsics_path'])
    return sorted(files)
