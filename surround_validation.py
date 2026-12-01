#!/usr/bin/env python3
"""Fixed-calibration ground-grid / circular-target validation, without GUI dependencies."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def matrix4(value):
    a = np.asarray(value, float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=2e-3)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=2e-3)):
        raise ValueError('外参必须是有限的 4×4 刚体变换（米）')
    return a


class Calibration:
    def __init__(self, path):
        self.path = Path(path)
        self.data = yaml.safe_load(self.path.read_text(encoding='utf-8'))
        self.cameras = self.data.get('cameras', {})
        self.frames = {}
        for name, value in self.data.get('frames', {}).items():
            value = dict(value)
            if 'T_frame_from_base_link' in value:
                value['T_frame_from_label'] = value['T_frame_from_base_link']
            if 'T_base_link_from_frame' in value:
                value['T_label_from_frame'] = value['T_base_link_from_frame']
            if 'T_frame_from_label' in value:
                self.frames[name] = matrix4(value['T_frame_from_label'])
            elif 'T_label_from_frame' in value:
                self.frames[name] = np.linalg.inv(matrix4(value['T_label_from_frame']))
            if 'T_frame_from_label' in value and 'T_label_from_frame' in value:
                if not np.allclose(self.frames[name] @ matrix4(value['T_label_from_frame']), np.eye(4), atol=2e-3):
                    raise ValueError(name + ' 的正反外参不互逆')
        for i in range(4):
            name = 'cam%d' % i
            frame = self.cameras.get(name, {}).get('frame', name)
            if name not in self.cameras or frame not in self.frames:
                raise ValueError('标定文件缺少 ' + name + ' 的内参或 frames 外参；支持交付包 calibration.yaml 和 Tab9 输出')
        for name, c in self.cameras.items():
            c['K'] = np.asarray(c['K'], float).reshape(3, 3)
            c['D'] = np.asarray(c.get('D', []), float).reshape(-1)
            c['frame'] = c.get('frame', name)
            c['image_size'] = c.get('image_size', [c.get('image_width'), c.get('image_height')])
            if (c['frame'] not in self.frames or not np.isfinite(c['K']).all()
                    or not np.isfinite(c['D']).all() or min(c['K'][0, 0], c['K'][1, 1]) <= 0
                    or any(v is None or int(v) <= 0 for v in c['image_size'])):
                raise ValueError(name + ' 的内参、图像尺寸或 frame 无效')
            model = c.get('distortion_model', 'rational_polynomial')
            if model not in ('rational_polynomial', 'plumb_bob', 'equidistant'):
                raise ValueError('不支持的畸变模型：' + model)
            if (model == 'equidistant' and len(c['D']) != 4) or (model != 'equidistant' and len(c['D']) not in (0, 4, 5, 8, 12, 14)):
                raise ValueError(name + ' 的畸变系数数量无效')

    def transform(self, source, target):
        source = self.cameras.get(source, {}).get('frame', source)
        target = self.cameras.get(target, {}).get('frame', target)
        return self.frames[target] @ np.linalg.inv(self.frames[source])

    def points(self, xyz, source, target):
        T = self.transform(source, target)
        return np.asarray(xyz) @ T[:3, :3].T + T[:3, 3]

    def undistort(self, uv, camera):
        c = self.cameras[camera]
        points = np.asarray(uv, float).reshape(-1, 1, 2)
        if c.get('distortion_model') == 'equidistant':
            return cv2.fisheye.undistortPoints(points, c['K'], c['D']).reshape(-1, 2)
        return cv2.undistortPointsIter(points, c['K'], c['D'], None, None,
                                       (3, 100, 1e-12)).reshape(-1, 2)

    def project_camera(self, xyz, camera):
        c = self.cameras[camera]
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        uv = np.full((len(xyz), 2), np.nan)
        valid = np.isfinite(xyz).all(1) & (xyz[:, 2] > 1e-6)
        if valid.any():
            if c.get('distortion_model') == 'equidistant':
                q = cv2.fisheye.projectPoints(xyz[valid].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c['K'], c['D'])[0]
            else:
                q = cv2.projectPoints(xyz[valid], np.zeros(3), np.zeros(3), c['K'], c['D'])[0]
            uv[valid] = q.reshape(-1, 2)
        w, h = c['image_size']
        valid &= np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv, valid

    def project(self, xyz, source, camera):
        return self.project_camera(self.points(xyz, source, self.cameras[camera]['frame']), camera)

    def pnp(self, obj, uv, camera):
        ok, r, t = cv2.solvePnP(np.asarray(obj, float), self.undistort(uv, camera), np.eye(3), None)
        if not ok or t[2, 0] <= 0:
            raise ValueError('棋盘/板位姿估计失败')
        # Refine in original pixels with the exact model, including all distortion terms.
        def residual(x):
            xyz = np.asarray(obj) @ cv2.Rodrigues(x[:3])[0].T + x[3:]
            return (self.project_camera(xyz, camera)[0] - uv).ravel()
        fit = least_squares(residual, np.r_[r.ravel(), t.ravel()], max_nfev=100)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(fit.x[:3])[0]
        T[:3, 3] = fit.x[3:]
        return T, float(np.sqrt(np.mean(np.sum(residual(fit.x).reshape(-1, 2) ** 2, axis=1))))


def decode(message):
    from ring_calibration import decode_image
    return decode_image(message)


def cloud_points(message):
    fields = {f.name: f for f in message.fields}
    if any(k not in fields or fields[k].datatype != 7 for k in ('x', 'y', 'z')):
        raise ValueError('PointCloud2 需要 float32 的 x/y/z 字段')
    order = '>' if message.is_bigendian else '<'
    dt = np.dtype({'names': ['x', 'y', 'z'], 'formats': [order + 'f4'] * 3,
                   'offsets': [fields[k].offset for k in ('x', 'y', 'z')], 'itemsize': message.point_step})
    # Respect padded organized rows rather than treating row padding as points.
    a = np.ndarray((message.height, message.width), dtype=dt, buffer=message.data,
                   strides=(message.row_step, message.point_step))
    return np.stack([a[k].ravel() for k in ('x', 'y', 'z')], axis=1).astype(float)


def fit_plane(points, threshold=.009):
    a = np.asarray(points)
    a = a[np.isfinite(a).all(1)]
    if len(a) < 50:
        raise ValueError('板附近有效雷达点不足 50 个')
    rng = np.random.default_rng(12)
    s = a[rng.choice(len(a), min(5000, len(a)), False)]
    best = np.zeros(len(s), bool)
    for _ in range(300):
        q = s[rng.choice(len(s), 3, False)]
        n = np.cross(q[1] - q[0], q[2] - q[0])
        n /= max(np.linalg.norm(n), 1e-12)
        mask = abs((s - q[0]) @ n) < threshold
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < 30:
        raise ValueError('未找到可靠板平面')
    origin = s[best].mean(0)
    _, _, v = np.linalg.svd(s[best] - origin, full_matrices=False)
    return origin, v[-1]


def fit_ground(image, name, calib, square, patterns):
    """Reject sheared false checker grids by metric reprojection, not homography alone."""
    h, w = image.shape[:2]
    y0 = int(h * .586)
    for scale in (.6, .7, .8):
        small = cv2.resize(image[y0:], None, fx=scale, fy=scale)
        for cols, rows in patterns:
            ok, corners = cv2.findChessboardCornersSB(small, (cols, rows),
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
            if not ok:
                continue
            uv = (corners.reshape(-1, 2) / scale + [0, y0]).astype(np.float32).reshape(-1, 1, 2)
            cv2.cornerSubPix(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), uv, (5, 5), (-1, -1), (3, 50, .001))
            uv = uv.reshape(-1, 2).astype(float)
            obj = np.c_[np.indices((rows, cols))[::-1].reshape(2, -1).T, np.zeros(cols * rows)] * square
            keep = (uv[:, 0] > 20) & (uv[:, 0] < w - 20) & (uv[:, 1] < h - 36)
            uv, obj = uv[keep], obj[keep]
            if len(uv) < 12:
                continue
            _, mask = cv2.findHomography(obj[:, :2], calib.undistort(uv, name), cv2.RANSAC, .004,
                                        maxIters=5000, confidence=.999)
            if mask is None or mask.sum() < 12:
                continue
            mask = mask.ravel().astype(bool)
            try:
                T, rms = calib.pnp(obj[mask], uv[mask], name)
            except (ValueError, cv2.error):
                continue
            if rms > 2.5:
                continue
            n = T[:3, 2]
            if n @ T[:3, 3] < 0:
                n = -n
            height = float(n @ T[:3, 3])
            tr = calib.transform(calib.cameras[name]['frame'], 'cam3')
            normal = tr[:3, :3] @ n
            preview = image.copy()
            for p in uv[mask]:
                cv2.circle(preview, tuple(np.rint(p).astype(int)), 6, (0, 255, 0), 2)
            return dict(camera=name, inliers=int(mask.sum()), detected=len(uv), rms_px=rms,
                        normal_cam3=normal.tolist(), height_m=height,
                        plane_offset_cam3_m=float(normal @ tr[:3, 3] + height),
                        corners=uv[mask].tolist(), pose_camera=T.tolist(), pattern=[cols, rows]), preview
    raise ValueError(name + ' 未找到可通过平面几何检查的地面棋盘（至少 12 点，RMS≤2.5 px）')


def board_pose(image, camera, calib, cfg):
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250),
                                     cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(image)
    markers = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    if any(i not in markers for i in (1, 2, 3, 4)):
        raise ValueError('未同时检测到圆孔板 1–4 号 ArUco')
    obj = []
    for i in (1, 2, 3, 4):
        x = (-1 if i in (1, 3) else 1) * cfg['marker_span_x'] / 2
        y = (-1 if i in (1, 2) else 1) * cfg['marker_span_y'] / 2
        h = cfg['marker_size'] / 2
        obj.extend([[x-h, y-h, 0], [x+h, y-h, 0], [x+h, y+h, 0], [x-h, y+h, 0]])
    return calib.pnp(np.array(obj), np.concatenate([markers[i] for i in (1, 2, 3, 4)]), camera)


def lidar_holes(points, expected):
    """Fit plane and empty-disc boundaries; no rigid alignment is optimized."""
    a = points[np.isfinite(points).all(1)]
    center = expected.mean(0)
    a = a[np.linalg.norm(a - center, axis=1) < 1.15]
    origin, normal = fit_plane(a)
    u = expected[1] - expected[0]
    u -= normal * (normal @ u)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    surface = a[abs((a-origin) @ normal) < .04]
    xy = np.c_[(surface-origin) @ u, (surface-origin) @ v]
    tree = cKDTree(xy)
    offset = np.stack(np.meshgrid(np.linspace(-.16, .16, 181), np.linspace(-.16, .16, 181)), axis=-1).reshape(-1, 2)
    centers, radii, errors = [], [], []
    for e in expected:
        seed = np.array([(e-origin) @ u, (e-origin) @ v])
        grid = seed + offset
        distance = tree.query(grid)[0]
        ix = int(np.argmax(distance))
        c, radius = grid[ix], float(distance[ix])
        if np.any(abs(c-seed) > .158) or not .035 < radius < .25:
            raise ValueError('圆孔搜索到边界或半径异常，请核对板尺寸/点云坐标配置')
        q = xy[np.linalg.norm(xy-c, axis=1) < radius+.035]
        angles = np.arctan2(q[:, 1]-c[1], q[:, 0]-c[0])
        boundary = []
        for low in np.linspace(-np.pi, np.pi, 25)[:-1]:
            sector = q[(angles >= low) & (angles < low+np.pi/12)]
            if len(sector):
                boundary.append(sector[np.argmin(np.linalg.norm(sector-c, axis=1))])
        if len(boundary) < 12:
            raise ValueError('圆孔边界有效扇区不足 12 个')
        q = np.array(boundary)
        fit = least_squares(lambda x: np.linalg.norm(q-x[:2], axis=1)-x[2],
                            np.r_[c, radius], loss='soft_l1', f_scale=.004)
        if not .035 < fit.x[2] < .25:
            raise ValueError('圆孔边界拟合半径异常')
        centers.append(origin+fit.x[0]*u+fit.x[1]*v)
        radii.append(float(fit.x[2]))
        errors.append(float(np.sqrt(np.mean(fit.fun**2))))
    centers = np.array(centers)
    if min(np.linalg.norm(centers[i]-centers[j]) for i in range(4) for j in range(i)) < .15:
        raise ValueError('检测到重复圆孔，未纳入统计')
    return centers, dict(radii_m=radii, edge_rms_m=errors, plane_origin=origin.tolist(), plane_normal=normal.tolist())


def image_holes(image, seeds):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1).astype(np.float32)
    directions = np.c_[np.cos(np.linspace(0, 2*np.pi, 180, endpoint=False)),
                        np.sin(np.linspace(0, 2*np.pi, 180, endpoint=False))]
    ellipses = []
    # Same representative setup as the recorded validation; scale search by image width.
    scale = image.shape[1] / 1920
    radii = np.linspace(35*scale, 85*scale, 151)
    for seed in seeds:
        q = seed + directions[:, None, :] * radii[None, :, None]
        vals = cv2.remap(gray, q[:, :, 0].astype(np.float32), q[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
        grad = vals[:, 4:] - vals[:, :-4]
        ix = grad.argmax(1)+2
        keep = grad.max(1) > 20
        if keep.sum() < 60:
            raise ValueError('图像圆孔轮廓不足，省略椭圆中心对照')
        ellipse = cv2.fitEllipse(q[np.arange(len(q)), ix][keep].astype(np.float32))
        if np.linalg.norm(np.array(ellipse[0])-seed) > 25*scale:
            raise ValueError('图像椭圆中心偏离初始区域，省略椭圆中心对照')
        ellipses.append(ellipse)
    return np.array([e[0] for e in ellipses]), ellipses


def render_bev(images, calib, normal, distance, directory):
    size, ppm = 1000, 200.
    yy, xx = np.indices((size, size))
    # Axes are defined directly from cam3 optical axes projected onto the ground.
    forward = np.array([0., 0, 1.])
    forward -= normal*(normal @ forward)
    forward /= np.linalg.norm(forward)
    right = np.cross(normal, forward)
    origin = normal*distance
    xyz = origin + ((size/2-yy)/ppm)[..., None]*forward + ((xx-size/2)/ppm)[..., None]*right
    xyz = xyz.reshape(-1, 3)
    warps, weights = {}, {}
    for name, image in images.items():
        uv, valid = calib.project(xyz, 'cam3', name)
        w, h = calib.cameras[name]['image_size']
        # Use the full original image; project() already checks bounds and positive depth.
        mx = np.nan_to_num(uv[:, 0], nan=-1).astype(np.float32).reshape(size, size)
        my = np.nan_to_num(uv[:, 1], nan=-1).astype(np.float32).reshape(size, size)
        warp = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
        weight = valid.reshape(size, size) * np.maximum(.001, np.maximum(0, 1-abs(mx-w/2)/(w/2))**2)
        warps[name], weights[name] = warp, weight
    total = sum(weights.values())
    blend = (sum(warps[n]*weights[n][..., None] for n in warps)/np.maximum(total[..., None], 1e-9)).astype(np.uint8)
    cv2.putText(blend, 'FRONT (cam3)', (35, 35), 0, .8, (0, 255, 255), 2)
    cv2.arrowedLine(blend, (80, 125), (80, 55), (0, 255, 255), 3)
    cv2.line(blend, (50, 940), (250, 940), (0, 255, 255), 3)
    cv2.putText(blend, '1 m', (115, 930), 0, .7, (0, 255, 255), 2)
    cv2.imwrite(str(directory/'surround_bev.jpg'), blend)
    panels = []
    for name in ('cam3', 'cam0', 'cam1', 'cam2'):
        panel = warps[name].copy()
        panel[weights[name] <= .001] = 0
        cv2.putText(panel, name, (30, 45), 0, 1, (0, 255, 255), 2)
        panels.append(cv2.resize(panel, (600, 600)))
    cv2.imwrite(str(directory/'surround_bev_individual.jpg'), np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))


def run(config, log=print):
    import rosbag
    calib = Calibration(config['calibration'])
    out = Path(config['output'])
    # UI supplies a new session directory. Never overwrite a completed result or inputs.
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise ValueError('输出目录已有结果，请选择新的运行目录')
    before = hashlib.sha256(Path(config['calibration']).read_bytes()).hexdigest()
    lidar_enabled = bool(config.get('lidar_enabled', True))
    source = config['lidar_frame']
    camera = config.get('board_camera', 'cam3')
    if camera not in calib.cameras:
        raise ValueError('标定文件缺少前板相机 ' + camera)
    if lidar_enabled and source not in calib.frames:
        raise ValueError('标定文件没有所选雷达坐标配置 ' + source + '；仅 Tab9 相对外参时可关闭雷视验证')
    topics = config['camera_topics']
    if len(topics) != 4 or len(set(topics)) != 4 or any(not t for t in topics):
        raise ValueError('需要四个互不相同的环视图像话题')
    window = config.get('accumulation_s', .2)
    limit = int(config.get('samples', 10))
    with rosbag.Bag(config['bag']) as bag:
        info = bag.get_type_and_topic_info().topics
        needed = topics + ([config['lidar_topic']] if lidar_enabled else [])
        missing = [t for t in needed if t not in info]
        if missing:
            raise ValueError('bag 缺少话题：' + ', '.join(missing))
        start, end = bag.get_start_time(), bag.get_end_time()
        targets = np.linspace(start+min(.5, (end-start)/4), end-min(.5, (end-start)/4), limit)
        # Keep only nearest compressed image messages, and local cloud windows.
        slots = [{name: None for name in ('cam0', 'cam1', 'cam2', 'cam3')} for _ in targets]
        clouds = []
        log('读取 bag，时长 %.2f s，%d 个静态采样窗口' % (end-start, limit))
        for topic, msg, record in bag.read_messages(topics=needed):
            record = record.to_sec()
            if topic in topics:
                name = 'cam%d' % topics.index(topic)
                for k, target in enumerate(targets):
                    old = slots[k][name]
                    if old is None or abs(record-target) < abs(old[0]-target):
                        slots[k][name] = (record, msg.header.stamp.to_sec(), msg)
            elif np.min(abs(targets-record)) <= window+.3:
                clouds.append((record, msg.header.stamp.to_sec(), cloud_points(msg)))
    result = dict(schema='surround_static_validation_v1', config=config,
                  calibration_sha256=before, duration_s=end-start, ground=[], board=[], errors=[], timing=[], previews=[])
    representative = slots[len(slots)//2]
    images = {}
    for name, entry in representative.items():
        if entry is None:
            raise ValueError(name + ' 无图像')
        image = decode(entry[2])
        if list(image.shape[1::-1]) != list(calib.cameras[name]['image_size']):
            raise ValueError(name + ' 图像尺寸与标定原图尺寸不一致，不能直接验证')
        images[name] = image
        cv2.imwrite(str(out/(name+'.jpg')), image)
    ground_spread = max(x[1] for x in representative.values())-min(x[1] for x in representative.values())
    if ground_spread*1000 > config.get('camera_tolerance_ms', 5):
        result['errors'].append('代表帧四相机 header 不同步，已跳过地面平面比较')
    else:
        for name, image in images.items():
            log('检测 ' + name + ' 地面棋盘…')
            try:
                metric, preview = fit_ground(image, name, calib, config['square_m'], config['patterns'])
                result['ground'].append(metric)
                filename = 'ground_grid_'+name+'.jpg'
                cv2.imwrite(str(out/filename), preview)
                result['previews'].append(filename)
                log('%s: %d/%d 角点，RMS %.3f px，高度 %.1f mm' % (name, metric['inliers'], metric['detected'], metric['rms_px'], metric['height_m']*1000))
            except ValueError as exc:
                result['errors'].append(str(exc))
                log(str(exc))
    if result['ground']:
        normals = np.array([g['normal_cam3'] for g in result['ground']])
        normal = normals.mean(0)
        normal /= np.linalg.norm(normal)
        if normal[1] < 0:
            raise ValueError('地面法向与 cam3 光学坐标不一致，请核对标定坐标定义')
        distance = float(np.mean([g['plane_offset_cam3_m'] for g in result['ground']]))
        angles = [float(np.degrees(np.arccos(np.clip(a@b, -1, 1)))) for a, b in itertools.combinations(normals, 2)]
        result['ground_summary'] = dict(cameras=len(normals), normal_cam3=normal.tolist(), plane_offset_m=distance,
            max_pair_angle_deg=max(angles) if angles else None,
            plane_offset_range_m=float(np.ptp([g['plane_offset_cam3_m'] for g in result['ground']])))
        render_bev(images, calib, normal, distance, out)
        result['previews'] = ['surround_bev.jpg', 'surround_bev_individual.jpg'] + result['previews']
    if lidar_enabled and clouds and 'ground_summary' in result:
        try:
            stamp = representative[camera][1]
            cl = min(clouds, key=lambda x: abs(x[1]-stamp))
            if abs(cl[1]-stamp)*1000 > config.get('lidar_tolerance_ms', 100):
                raise ValueError('地面雷视 header 时间差超限')
            points_cam3 = calib.points(cl[2], source, 'cam3')
            roi = (np.isfinite(points_cam3).all(1) & (abs(points_cam3[:, 0]) < 2)
                   & (points_cam3[:, 2] > .1) & (points_cam3[:, 2] < 3)
                   & (points_cam3[:, 1] > .005) & (points_cam3[:, 1] < .5))
            origin_l, normal_l = fit_plane(points_cam3[roi], .008)
            if normal_l[1] < 0:
                normal_l = -normal_l
            angle = float(np.degrees(np.arccos(np.clip(normal_l@normal, -1, 1))))
            if angle > 15:
                raise ValueError('雷达候选地面与棋盘法向夹角 >15°，省略比较')
            result['lidar_ground_check'] = dict(normal_cam3=normal_l.tolist(),
                plane_offset_m=float(normal_l@origin_l), checker_plane_offset_m=distance,
                offset_difference_m=float(normal_l@origin_l-distance), angle_deg=angle)
            log('雷达/棋盘地面平面偏置差 %.1f mm' % (result['lidar_ground_check']['offset_difference_m']*1000))
        except ValueError as exc:
            result['errors'].append('地面雷视比较：'+str(exc))
    hole = np.array([[-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0]], float)
    hole[:, 0] *= config['hole_span_x']/2
    hole[:, 1] *= config['hole_span_y']/2
    for k, slot in enumerate(slots):
        stamps = [v[1] for v in slot.values() if v is not None]
        result['timing'].append(dict(offset_s=float(targets[k]-start), camera_spread_ms=float(np.ptp(stamps)*1000)))
        if not lidar_enabled:
            continue
        entry = slot[camera]
        log('前雷视板窗口 %d/%d…' % (k+1, len(slots)))
        try:
            if entry is None or not clouds:
                raise ValueError('没有可配对的相机/雷达消息')
            cl = min(clouds, key=lambda x: abs(x[1]-entry[1]))
            dt = cl[1]-entry[1]
            result['timing'][-1]['lidar_header_minus_camera_ms'] = dt*1000
            if abs(dt)*1000 > config.get('lidar_tolerance_ms', 100):
                raise ValueError('雷视 header 时间差超限；不能用 record 时间隐式替代同步')
            image = decode(entry[2])
            if list(image.shape[1::-1]) != list(calib.cameras[camera]['image_size']):
                raise ValueError('前板图像尺寸与标定不符')
            T, rms = board_pose(image, camera, calib, config)
            if rms > 3:
                raise ValueError('ArUco 板拟合 RMS 超过 3 px，请核对板尺寸/码布局')
            expected_camera = hole@T[:3, :3].T + T[:3, 3]
            expected = calib.points(expected_camera, calib.cameras[camera]['frame'], source)
            near = [c[2] for c in clouds if abs(c[1]-cl[1]) <= window+.001]
            points = np.concatenate(near)
            centers, diag = lidar_holes(points, expected)
            uv, valid = calib.project(centers, source, camera)
            euv = calib.project_camera(expected_camera, camera)[0]
            if not valid.all():
                raise ValueError('雷达孔中心投影在图像外')
            metric = dict(offset_s=float(targets[k]-start), marker_rms_px=rms,
                errors_px=np.linalg.norm(uv-euv, axis=1).tolist(),
                errors_m=np.linalg.norm(centers-expected, axis=1).tolist(),
                centers_lidar=centers.tolist(), expected_lidar=expected.tolist(), diag=diag)
            Tc = calib.transform(source, calib.cameras[camera]['frame'])
            pn = Tc[:3, :3]@np.array(diag['plane_normal'])
            po = calib.points(np.array(diag['plane_origin'])[None], source, calib.cameras[camera]['frame'])[0]
            metric['plane_angle_deg'] = float(np.degrees(np.arccos(np.clip(abs(pn@T[:3, 2]), 0, 1))))
            metric['center_to_plane_m'] = float(abs((T[:3, 3]-po)@pn))
            try:
                observed, ellipses = image_holes(image, euv)
                metric['ellipse_errors_px'] = np.linalg.norm(uv-observed, axis=1).tolist()
                metric['image_ellipse_centers'] = observed.tolist()
            except ValueError as exc:
                observed, ellipses = euv, []
                metric['ellipse_note'] = str(exc)
            result['board'].append(metric)
            if len(result['board']) == 1 or k == len(slots)//2:
                local = (calib.points(cl[2], source, calib.cameras[camera]['frame'])-T[:3, 3])@T[:3, :3]
                board_mask = (abs(local[:, 0]) < config['marker_span_x']/2+.13) & (abs(local[:, 1]) < config['marker_span_y']/2+.13) & (abs(local[:, 2]) < .07)
                alluv, mask = calib.project(cl[2], source, camera)
                for p in alluv[mask & board_mask]:
                    cv2.circle(image, tuple(np.rint(p).astype(int)), 2, (255, 180, 0), -1)
                for ellipse in ellipses:
                    cv2.ellipse(image, ellipse, (0, 255, 255), 2)
                for a, b in zip(uv, observed):
                    a, b = tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int))
                    cv2.circle(image, a, 10, (0, 0, 255), 2)
                    cv2.drawMarker(image, b, (0, 255, 0), cv2.MARKER_CROSS, 25, 2)
                    cv2.line(image, a, b, (0, 255, 255), 2)
                filename = 'front_board_overlay.jpg'
                cv2.putText(image, 'Fixed extrinsics: cyan LiDAR, red LiDAR centers, green image reference', (20, image.shape[0]-35), 0, .7, (0, 255, 255), 2)
                cv2.imwrite(str(out/filename), image)
                if filename not in result['previews']:
                    result['previews'].append(filename)
            log('窗口 %d: %.2f px / %.1f mm' % (k+1, np.sqrt(np.mean(np.array(metric['errors_px'])**2)), np.sqrt(np.mean(np.array(metric['errors_m'])**2))*1000))
        except (ValueError, cv2.error) as exc:
            text = '窗口 %d：%s' % (k+1, exc)
            log(text)
            result['errors'].append(text)
    if result['board']:
        result['board_summary'] = dict(windows=len(result['board']),
            rms_px=float(np.sqrt(np.mean([np.square(b['errors_px']) for b in result['board']]))),
            rms_m=float(np.sqrt(np.mean([np.square(b['errors_m']) for b in result['board']]))))
        ellipse = [b['ellipse_errors_px'] for b in result['board'] if 'ellipse_errors_px' in b]
        if ellipse:
            result['board_summary']['ellipse_rms_px'] = float(np.sqrt(np.mean(np.square(ellipse))))
    result['status'] = ('complete' if len(result['ground']) == 4 and (not lidar_enabled or result['board']) else 'partial')
    if not result['ground'] and not result['board']:
        result['status'] = 'no_observations'
    assert before == hashlib.sha256(Path(config['calibration']).read_bytes()).hexdigest()
    write_report(out, result)
    (out/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    log('验证结束（%s），结果：%s' % (result['status'], out))
    return result


def write_report(out, result):
    import html
    cfg = result['config']
    lines = ['# 环视地面与前雷视标定板验证', '', '输入 bag：`%s`' % cfg['bag'],
             '固定标定：`%s`' % cfg['calibration'], '',
             '**本工具只测量残差，不修改标定或发布 TF；完成计算不等于标定通过。**', '',
             '地面每格 %.1f mm；圆孔板尺寸%s。' % (cfg['square_m']*1000, '已确认' if cfg.get('board_confirmed') else '沿用假设，板位姿及三维结果为条件结果'), '']
    if 'ground_summary' in result:
        s = result['ground_summary']
        lines += ['## 环视地面', '', '有效相机 %d/4；最大法向夹角 %s；平面偏置极差 %.2f mm。' %
                  (s['cameras'], ('%.3f°' % s['max_pair_angle_deg']) if s['max_pair_angle_deg'] is not None else '不可计算', s['plane_offset_range_m']*1000), '',
                  '|相机|内点/检测|本地拟合 RMS px|相机到地面 mm|cam3 下平面偏置 mm|', '|---|---:|---:|---:|---:|']
        for g in result['ground']:
            lines.append('|%s|%d/%d|%.3f|%.1f|%.1f|' % (g['camera'], g['inliers'], g['detected'], g['rms_px'], g['height_m']*1000, g['plane_offset_cam3_m']*1000))
        lines += ['', '以上为各相机本地棋盘拟合，固定相机间外参后比较法向和高度。布面起伏包含在残差中。没有跨相机同名角点验收，不能据此完整判断平移/偏航精度。俯视图使用棋盘米制地面，黑区不补图，离地物体会拉伸。', '']
    if 'lidar_ground_check' in result:
        ground = result['lidar_ground_check']
        lines += ['## 雷视地面交叉检查', '',
            '雷达投影地面偏置 %.1f mm；棋盘地面偏置 %.1f mm；差值 %.1f mm；法向夹角 %.2f°。' %
            (ground['plane_offset_m']*1000, ground['checker_plane_offset_m']*1000,
             ground['offset_difference_m']*1000, ground['angle_deg']),
            '这是同一 cam3 原点处的平面偏置比较；地面搜索限于原点前方 0.1–3 m、高度候选 5–500 mm 的区域，未检测到可靠平面时省略。', '']
    if 'board_summary' in result:
        s = result['board_summary']
        lines += ['## 前雷视板', '', '有效窗口 %d/%d；板几何圆心投影 RMS **%.2f px**；三维圆心 RMS **%.1f mm**（依赖板尺寸）。' %
                  (s['windows'], cfg['samples'], s['rms_px'], s['rms_m']*1000)]
        if 'ellipse_rms_px' in s:
            lines += ['直接图像椭圆中心对照 RMS **%.2f px**。' % s['ellipse_rms_px']]
        lines += ['', '雷达发布坐标选择：`%s`。不可重复施加安装变换；frame_id 名称不能证明坐标含义。' % cfg['lidar_frame'],
                  '图中青色为雷达点、红圈为雷达孔中心投影；绿十字优先为图像椭圆中心（黄色轮廓），轮廓提取失败时为板几何预测中心，详情见 result.json。', '',
                  '固定外参后拟合板平面与空圆边界，未用板重新优化雷视刚体变换。DICT_6X6_250，1/2/3/4 对应左上/右上/左下/右下。图像椭圆搜索沿用本次近距离板的像素尺度，其他距离可能不可用。',
                  '十个窗口不等于十个独立姿态；静态点云按 header 时间累计 ±%.3f s。扫描起始时间接近相机 header 不代表曝光/逐点同步。稀疏扫描、混合回波及板尺寸都影响误差。' % cfg['accumulation_s'], '']
    lines += ['## 观测与限制', '', '代表帧地面拟合；雷视按多个静态窗口采样。没有预设验收阈值，结果应结合精度需求解读。']
    lines += ['- '+e for e in result['errors']]
    lines += ['', '详细角点、位姿、窗口误差与时间差见 result.json；配置与输入标定 SHA-256 已保存。', '']
    text = '\n'.join(lines)
    (out/'验证报告.md').write_text(text, encoding='utf-8')
    try:
        import markdown
        body = markdown.markdown(text, extensions=['tables'])
    except ImportError:
        body = '<pre>'+html.escape(text)+'</pre>'
    figures = ''.join('<figure><a href="%s"><img src="%s"></a><figcaption>%s</figcaption></figure>' %
                      (html.escape(f, quote=True), html.escape(f, quote=True), html.escape(f)) for f in result['previews'])
    (out/'验证报告.html').write_text('<!doctype html><meta charset="utf-8"><title>环视/雷视验证</title><style>body{max-width:1100px;margin:30px auto;padding:20px;font:16px/1.7 sans-serif}img{max-width:100%}pre{white-space:pre-wrap}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}</style>'+body+figures, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='JSON config written by the validation tab')
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding='utf-8')), lambda text: print(text, flush=True))


if __name__ == '__main__':
    main()
