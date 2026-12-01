#!/usr/bin/env python3
"""Timestamp-synchronized, fixed-intrinsics surround camera bundle adjustment."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from intrinsic_calib.camera_intrinsics import BoardSpec, detect_corners_ex

PAIRS = ((0, 1), (1, 2), (2, 3), (3, 0))
CACHE_VERSION = 2
MIN_TRAIN = 12
MIN_VALIDATION = 3


class CalibrationCancelled(Exception):
    pass


@dataclass
class RingCalibrationConfig:
    captures: list
    intrinsics_dir: str
    cache_dir: str
    output_path: str
    topics: tuple = tuple('/cam%d/image/compressed' % i for i in range(4))
    board: BoardSpec = field(default_factory=lambda: BoardSpec(cols=11, rows=8, square_mm=40.0))
    interval: float = 2.0
    tolerance_ms: float = 5.0
    force: bool = False


def atomic_write(path, text, before_replace=None):
    """Replace a complete file only after serialization and flushing succeed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if before_replace is not None:
            before_replace()
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def decode_image(msg):
    data = np.frombuffer(msg.data, np.uint8) if isinstance(msg.data, (bytes, bytearray, memoryview)) else np.asarray(msg.data, np.uint8)
    if hasattr(msg, 'format'):
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('压缩图像解码失败')
        return image
    encoding = str(msg.encoding).lower()
    channels = {'mono8': 1, '8uc1': 1, 'rgb8': 3, 'bgr8': 3, '8uc3': 3,
                'rgba8': 4, 'bgra8': 4, '8uc4': 4}.get(encoding)
    if channels is None:
        raise ValueError('不支持的图像编码：%s' % encoding)
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    if h <= 0 or w <= 0 or step < w * channels or data.size < h * step:
        raise ValueError('图像尺寸或 step 无效')
    image = data[:h * step].reshape(h, step)[:, :w * channels].reshape(h, w, channels)
    if channels == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if encoding == 'rgb8':
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR if encoding == 'rgba8' else cv2.COLOR_BGRA2BGR)
    return image


def read_intrinsics(path):
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('%s 不是相机内参 YAML' % path.name)
    model = str(data.get('distortion_model', data.get('camera_model', data.get('model', 'plumb_bob')))).lower()
    models = {'pinhole': 'plumb_bob', 'rational': 'rational_polynomial', 'fisheye': 'equidistant'}
    model = models.get(model, model)
    if model not in ('plumb_bob', 'rational_polynomial', 'equidistant'):
        raise ValueError('%s：不支持的畸变模型 %s' % (path.name, model))
    if 'camera_matrix' in data:
        K = np.asarray(data['camera_matrix']['data'], float).reshape(3, 3)
        D = np.asarray(data.get('distortion_coefficients', {}).get('data', []), float)
    elif 'K' in data:
        K = np.asarray(data['K'], float).reshape(3, 3)
        D = np.asarray(data.get('D', data.get('dist', [])), float)
    else:
        K = np.array([[data['fx'], 0, data['cx']], [0, data['fy'], data['cy']], [0, 0, 1]], float)
        names = (('k1', 'k2', 'k3', 'k4') if model == 'equidistant' else
                 ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6') if model == 'rational_polynomial' else
                 ('k1', 'k2', 'p1', 'p2', 'k3'))
        D = np.asarray(data.get('D', data.get('dist', [data.get(n, 0) for n in names])), float)
    D = D.reshape(-1)
    size = data.get('image_size', [data.get('image_width', 0), data.get('image_height', 0)])
    width, height = int(size[0]), int(size[1])
    if (not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or min(width, height) <= 0):
        raise ValueError('%s：K/D 或图像尺寸无效，请使用 Tab7 导出的内参' % path.name)
    if (model == 'equidistant' and len(D) != 4) or (model != 'equidistant' and len(D) not in (0, 4, 5, 8, 12, 14)):
        raise ValueError('%s：畸变系数数量与模型不符' % path.name)
    return dict(K=K, D=D, distortion_model=model, source=str(path.resolve()),
                image_width=width, image_height=height)


def load_intrinsics(directory):
    cameras = {}
    for i in range(4):
        names = ['cam%d_%s' % (i, suffix) for suffix in
                 ('camera_info.yaml', 'camera_info.yml', 'ost.yaml', 'ost.yml', 'intrinsics.yaml', 'intrinsics.yml')]
        names += ['cam%d.yaml' % i, 'cam%d.yml' % i]
        path = next((Path(directory) / name for name in names if (Path(directory) / name).is_file()), None)
        if path is None:
            raise ValueError('内参目录缺少 cam%d_camera_info.yaml 或 cam%d_ost.yaml' % (i, i))
        cameras[i] = read_intrinsics(path)
    return cameras


def match_timestamps(source, target, tolerance_ns):
    """Nearest candidate first, one-to-one matching; returned in source time order."""
    source, target = np.asarray(source, np.int64), np.asarray(target, np.int64)
    for values in (source, target):
        if len(values) == 0 or np.any(values <= 0) or np.any(np.diff(values) <= 0):
            raise ValueError('相机 header.stamp 缺失、重复或不递增，不能进行同步标定')
    candidates = []
    for i, stamp in enumerate(source):
        lo = np.searchsorted(target, stamp - tolerance_ns, side='left')
        hi = np.searchsorted(target, stamp + tolerance_ns, side='right')
        candidates.extend((abs(int(stamp) - int(target[j])), i, j) for j in range(lo, hi))
    used_a, used_b, matches = set(), set(), []
    for delta, i, j in sorted(candidates):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append((i, j, delta))
    return sorted(matches)


def pose_vector(T):
    return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]


def pose_matrix(vector):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(vector[:3], float))[0]
    T[:3, 3] = vector[3:6]
    return T


def project_points(obj, T, camera):
    if camera['distortion_model'] == 'equidistant':
        uv, _ = cv2.fisheye.projectPoints(np.asarray(obj, float).reshape(-1, 1, 3),
                                         cv2.Rodrigues(T[:3, :3])[0], T[:3, 3],
                                         camera['K'], camera['D'])
    else:
        uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], camera['K'], camera['D'])
    return uv.reshape(-1, 2)


def solve_board(obj, uv, camera):
    points = np.asarray(uv, float).reshape(-1, 2)
    K, D = camera['K'], camera['D']
    if camera['distortion_model'] == 'equidistant':
        points = cv2.fisheye.undistortPoints(points.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        K, D = np.eye(3), None
    ok, rv, tv = cv2.solvePnP(obj, points, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('棋盘 PnP 未收敛')
    T = pose_matrix(np.r_[rv.ravel(), tv.ravel()])
    depth = (obj @ T[:3, :3].T + T[:3, 3])[:, 2]
    if np.any(depth <= 0):
        raise ValueError('棋盘位姿位于相机后方')
    rms = float(np.sqrt(np.mean(np.sum((project_points(obj, T, camera) - uv) ** 2, axis=1))))
    return T, rms


def transform_error(a, b):
    delta = a[:3, :3] @ b[:3, :3].T
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
            float(np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1)))))


def consensus(observations):
    candidates = [(i, j, T) for i, ob in enumerate(observations) for j, T in enumerate(ob['relative_candidates'])]
    rotations = np.asarray([T[:3, :3] for _, _, T in candidates])
    translations = np.asarray([T[:3, 3] for _, _, T in candidates])
    best = []
    for _, _, reference in candidates:
        dt = np.linalg.norm(translations - reference[:3, 3], axis=1)
        dR = reference[:3, :3] @ np.transpose(rotations, (0, 2, 1))
        dr = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        ids = np.where((dt < .10) & (dr < 5))[0]
        by_frame = {}
        for k in sorted(ids, key=lambda k: dt[k] / .10 + dr[k] / 5):
            by_frame.setdefault(candidates[k][0], k)
        ids = list(by_frame.values())
        if len(ids) > len(best):
            best = ids
    if not best:
        raise ValueError('没有一致的相机相对位姿')
    u, _, vt = np.linalg.svd(np.mean(rotations[best], axis=0))
    fix = np.diag([1., 1., np.linalg.det(u @ vt)])
    estimate = np.eye(4)
    estimate[:3, :3] = u @ fix @ vt
    estimate[:3, 3] = np.median(translations[best], axis=0)
    retained = []
    for k in best:
        i, orientation, _ = candidates[k]
        ob = dict(observations[i])
        ob['target_uv'] = ob['raw_target_uv'][::-1].copy() if orientation else ob['raw_target_uv'].copy()
        ob['orientation_reversed'] = bool(orientation)
        retained.append(ob)
    return estimate, sorted(retained, key=lambda ob: ob['stamp_ns'])


class RingCalibration:
    def __init__(self, config, log=None, progress=None, cancelled=None):
        self.config = config
        self.log = log or (lambda text: None)
        self.progress = progress or (lambda percent, text: None)
        self.cancelled = cancelled or (lambda: False)
        self.cache_hits = 0

    def check_cancel(self):
        if self.cancelled():
            raise CalibrationCancelled('已取消标定')

    def validate(self):
        cfg = self.config
        if [(int(c['source']), int(c['target'])) for c in cfg.captures] != list(PAIRS):
            raise ValueError('请依次绑定 cam0→cam1、cam1→cam2、cam2→cam3、cam3→cam0 四组 bag')
        for capture in cfg.captures:
            if not Path(capture['bag']).is_file():
                raise ValueError('缺少 cam%d→cam%d 的 bag：%s' % (capture['source'], capture['target'], capture['bag']))
        if len(cfg.topics) != 4 or any(not t for t in cfg.topics) or len(set(cfg.topics)) != 4:
            raise ValueError('四路相机话题不能为空或重复')
        if cfg.interval <= 0 or cfg.tolerance_ms <= 0 or min(cfg.board.cols, cfg.board.rows) < 2 or cfg.board.square_mm <= 0:
            raise ValueError('抽帧间隔、同步容差和棋盘规格必须有效')
        if cfg.board.pattern != 'chessboard':
            raise ValueError('环视标定当前使用棋盘格')
        if not cfg.output_path or Path(cfg.output_path).is_dir():
            raise ValueError('请设置外参输出 YAML 文件')
        protected = [Path(c['bag']).resolve() for c in cfg.captures]
        self.cameras = load_intrinsics(cfg.intrinsics_dir)
        protected += [Path(c['source']).resolve() for c in self.cameras.values()]
        if Path(cfg.output_path).resolve() in protected:
            raise ValueError('外参输出不能覆盖 bag 或相机内参')
        self.obj = cfg.board.object_points().astype(np.float64)
        signature = dict(version=CACHE_VERSION, topics=list(cfg.topics), interval=cfg.interval,
                         tolerance_ms=cfg.tolerance_ms, board=[cfg.board.cols, cfg.board.rows, cfg.board.square_mm],
                         intrinsics=[hashlib.sha256(Path(c['source']).read_bytes()).hexdigest() for c in self.cameras.values()],
                         captures=[])
        for c in cfg.captures:
            p = Path(c['bag']).resolve()
            st = p.stat()
            signature['captures'].append([c['source'], c['target'], str(p), st.st_size, st.st_mtime_ns])
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
        self.cache = Path(cfg.cache_dir) / '.ring_cache' / digest
        self.signature = signature
        self.cache.mkdir(parents=True, exist_ok=True)

    def extract_pair(self, capture, pair_index):
        import rosbag
        self.check_cancel()
        a, b = capture['source'], capture['target']
        directory = self.cache / ('cam%d_cam%d' % (a, b))
        directory.mkdir(parents=True, exist_ok=True)
        manifest_path = directory / 'observations.json'
        if manifest_path.is_file() and not self.config.force:
            try:
                cached = json.loads(manifest_path.read_text())
                if cached['signature'] == self.signature and all(
                        (directory / ob[key]).is_file() for ob in cached['observations'] for key in ('source_image', 'target_image')):
                    self.cache_hits += 1
                    self.log('复用缓存 cam%d→cam%d：%d 对图像' % (a, b, len(cached['observations'])))
                    self.progress((pair_index + 1) * 15, '复用缓存 cam%d→cam%d' % (a, b))
                    return self.restore_observations(cached, directory)
            except (ValueError, KeyError, OSError):
                pass
        topics = [self.config.topics[i] for i in (a, b)]
        stamps = {t: [] for t in topics}
        self.log('读取 %s · cam%d→cam%d' % (Path(capture['bag']).name, a, b))
        with rosbag.Bag(capture['bag']) as bag:
            available = bag.get_type_and_topic_info().topics
            for t in topics:
                if t not in available:
                    raise ValueError('%s 缺少话题 %s' % (Path(capture['bag']).name, t))
            for topic, msg, _ in bag.read_messages(topics=topics):
                self.check_cancel()
                if not hasattr(msg, 'header'):
                    raise ValueError('%s 没有 header.stamp' % topic)
                stamps[topic].append(msg.header.stamp.to_nsec())
            matches = match_timestamps(stamps[topics[0]], stamps[topics[1]], int(self.config.tolerance_ms * 1e6))
            selected, last = [], None
            for i, j, dt in matches:
                stamp = (stamps[topics[0]][i] + stamps[topics[1]][j]) // 2
                if last is None or stamp - last >= int(self.config.interval * 1e9):
                    selected.append((i, j, dt, stamp))
                    last = stamp
            if len(selected) < MIN_TRAIN + MIN_VALIDATION:
                raise ValueError('cam%d→cam%d 仅有 %d 对同步采样图像，至少需要 15 对；请检查时间戳、话题或降低抽帧间隔' % (a, b, len(selected)))
            wanted = {topics[0]: {row[0]: n for n, row in enumerate(selected)},
                      topics[1]: {row[1]: n for n, row in enumerate(selected)}}
            observations = [dict(stamp_ns=row[3], source_stamp_ns=stamps[topics[0]][row[0]],
                                 target_stamp_ns=stamps[topics[1]][row[1]], delta_ns=row[2]) for row in selected]
            indexes = {t: 0 for t in topics}
            topic_camera = dict(zip(topics, (a, b)))
            for topic, msg, _ in bag.read_messages(topics=topics):
                self.check_cancel()
                index = indexes[topic]
                indexes[topic] += 1
                if index not in wanted[topic]:
                    continue
                n = wanted[topic][index]
                camera = topic_camera[topic]
                image = decode_image(msg)
                expected = self.cameras[camera]
                if (image.shape[1], image.shape[0]) != (expected['image_width'], expected['image_height']):
                    raise ValueError('cam%d 图像为 %d×%d，内参为 %d×%d' % (camera, image.shape[1], image.shape[0], expected['image_width'], expected['image_height']))
                key = 'source' if camera == a else 'target'
                filename = '%04d_cam%d.png' % (n, camera)
                if not cv2.imwrite(str(directory / filename), image):
                    raise IOError('无法保存缓存图像：%s' % filename)
                self.check_cancel()
                uv, _, _ = detect_corners_ex(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), self.config.board)
                observations[n][key + '_image'] = filename
                observations[n][key + '_uv'] = None if uv is None else np.asarray(uv).reshape(-1, 2).tolist()
                self.progress(int((pair_index + (n + 1) / len(selected)) * 15), '角点检测 cam%d→cam%d %d/%d' % (a, b, n + 1, len(selected)))
        sync = dict(source_messages=len(stamps[topics[0]]), target_messages=len(stamps[topics[1]]),
                    synchronized_pairs=len(matches), sampled_pairs=len(selected),
                    unmatched_source=len(stamps[topics[0]]) - len(matches),
                    unmatched_target=len(stamps[topics[1]]) - len(matches),
                    max_delta_ms=max(row[2] for row in matches) / 1e6)
        cached = dict(signature=self.signature, observations=observations, synchronization=sync)
        self.check_cancel()
        atomic_write(manifest_path, json.dumps(cached, ensure_ascii=False))
        return self.restore_observations(cached, directory)

    @staticmethod
    def restore_observations(cached, directory):
        observations = []
        for entry in cached['observations']:
            ob = dict(entry)
            for key in ('source', 'target'):
                ob[key + '_image'] = str(directory / ob[key + '_image'])
                if ob[key + '_uv'] is not None:
                    ob[key + '_uv'] = np.asarray(ob[key + '_uv'], float)
            observations.append(ob)
        return observations, cached['synchronization']

    def prepare_pair(self, capture, observations, sync):
        a, b = capture['source'], capture['target']
        valid = []
        for index, entry in enumerate(observations):
            self.check_cancel()
            if entry['source_uv'] is None or entry['target_uv'] is None:
                continue
            ob = dict(entry, source=a, target=b, pair=(a, b), observation_id=index)
            try:
                source_pose, erra = solve_board(self.obj, ob['source_uv'], self.cameras[a])
                target_poses = [solve_board(self.obj, uv, self.cameras[b]) for uv in
                                (ob['target_uv'], ob['target_uv'][::-1].copy())]
            except (ValueError, cv2.error):
                continue
            if max(erra, *(err for _, err in target_poses)) > 5.0:
                continue
            ob['source_pose'] = source_pose
            ob['raw_target_uv'] = ob.pop('target_uv')
            ob['relative_candidates'] = [T @ np.linalg.inv(source_pose) for T, _ in target_poses]
            valid.append(ob)
        if len(valid) < MIN_TRAIN + MIN_VALIDATION:
            raise ValueError('cam%d→cam%d 有效共视图像仅 %d/%d 对，至少需要 15 对；请检查棋盘规格、清晰度及内参' % (a, b, len(valid), len(observations)))
        # Split before estimating any shared camera transform. Validation never
        # participates in consensus, outlier thresholds, or bundle adjustment.
        holdout = set(np.linspace(0, len(valid) - 1, max(MIN_VALIDATION, len(valid) // 5), dtype=int).tolist())
        training = [ob for i, ob in enumerate(valid) if i not in holdout]
        validation = [ob for i, ob in enumerate(valid) if i in holdout]
        estimate, retained = consensus(training)
        if len(retained) < MIN_TRAIN:
            raise ValueError('cam%d→cam%d 一致的训练图像只有 %d 对，至少需要 12 对；请增加不同姿态的共视图像' % (a, b, len(retained)))
        self.log('cam%d→cam%d：同步 %d，采样 %d，有效 %d，训练 %d，验证 %d' %
                 (a, b, sync['synchronized_pairs'], len(observations), len(valid), len(retained), len(validation)))
        return dict(source=a, target=b, bag=capture['bag'], synchronization=sync,
                    detected=len(valid), sampled=len(observations), training=retained,
                    validation=validation, initial_relative=estimate)

    def optimize(self, cameras, observations, initial_boards=None):
        count = len(observations)
        boards = initial_boards if initial_boards is not None else [np.linalg.inv(cameras[ob['source']]) @ ob['source_pose'] for ob in observations]
        x0 = np.r_[np.concatenate([pose_vector(cameras[i]) for i in range(1, 4)]),
                    np.concatenate([pose_vector(T) for T in boards])]
        block = len(self.obj) * 4
        sparsity = lil_matrix((count * block, len(x0)), dtype=int)
        for j, ob in enumerate(observations):
            for side, camera in enumerate((ob['source'], ob['target'])):
                rows = slice(j * block + side * block // 2, j * block + (side + 1) * block // 2)
                if camera:
                    sparsity[rows, (camera - 1) * 6:camera * 6] = 1
                sparsity[rows, 18 + j * 6:24 + j * 6] = 1
        calls = [0]

        def residual(x):
            self.check_cancel()
            C = [np.eye(4)] + [pose_matrix(x[(i - 1) * 6:i * 6]) for i in range(1, 4)]
            values = []
            for j, ob in enumerate(observations):
                B = pose_matrix(x[18 + j * 6:24 + j * 6])
                for key, camera in (('source_uv', ob['source']), ('target_uv', ob['target'])):
                    T = C[camera] @ B
                    uv = project_points(self.obj, T, self.cameras[camera])
                    values.append((uv - ob[key]).ravel())
            calls[0] += 1
            if calls[0] % 100 == 0:
                self.progress(70, '四路外参联合优化（%d）' % calls[0])
            return np.concatenate(values)

        result = least_squares(residual, x0, jac_sparsity=sparsity.tocsr(), method='trf',
                               loss='soft_l1', f_scale=1.0, x_scale='jac',
                               ftol=1e-7, xtol=1e-8, gtol=1e-6, max_nfev=200,
                               tr_options={'atol': 1e-8, 'btol': 1e-8})
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError('外参联合优化未收敛：%s' % result.message)
        C = [np.eye(4)] + [pose_matrix(result.x[(i - 1) * 6:i * 6]) for i in range(1, 4)]
        B = [pose_matrix(result.x[18 + j * 6:24 + j * 6]) for j in range(count)]
        errors = result.fun.reshape(count, -1, 2)
        rms = np.sqrt(np.mean(np.sum(errors ** 2, axis=2), axis=1))
        for j, ob in enumerate(observations):
            for camera in (ob['source'], ob['target']):
                T = C[camera] @ B[j]
                if np.any((self.obj @ T[:3, :3].T + T[:3, 3])[:, 2] <= 0):
                    raise ValueError('优化产生相机后方的棋盘位姿，请检查数据')
        return C, B, rms, dict(cost=float(result.cost), evaluations=int(result.nfev), message=result.message)

    def validate_pair(self, group, cameras, make_images=False):
        a, b = group['source'], group['target']
        relative = cameras[b] @ np.linalg.inv(cameras[a])
        errors, previews = [], []
        for index, ob in enumerate(group['validation']):
            self.check_cancel()
            prediction = project_points(self.obj, relative @ ob['source_pose'], self.cameras[b])
            alternatives = [ob['raw_target_uv'], ob['raw_target_uv'][::-1].copy()]
            uv = min(alternatives, key=lambda uv: np.sum((prediction - uv) ** 2))
            distances = np.linalg.norm(prediction - uv, axis=1)
            errors.extend(distances.tolist())
            if make_images:
                image = cv2.imread(ob['target_image'])
                if image is None:
                    raise IOError('无法读取验证图像：%s' % ob['target_image'])
                for measured, projected in zip(uv, prediction):
                    if not np.isfinite(projected).all() or np.max(np.abs(projected)) > 1e6:
                        raise ValueError('验证重投影无效')
                    p, q = tuple(np.rint(measured).astype(int)), tuple(np.rint(projected).astype(int))
                    cv2.line(image, p, q, (0, 255, 255), 1)
                    cv2.circle(image, p, 4, (0, 220, 0), 1)
                    cv2.drawMarker(image, q, (0, 0, 255), cv2.MARKER_CROSS, 8, 1)
                rms = float(np.sqrt(np.mean(distances ** 2)))
                cv2.putText(image, 'cam%d -> cam%d | held-out %d | RMS %.3f px | green: detected / red: projected' %
                            (a, b, index + 1, rms), (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
                path = self.report_dir / ('cam%d_cam%d_validation_%02d.jpg' % (a, b, index + 1))
                if not cv2.imwrite(str(path), image):
                    raise IOError('无法保存校验图：%s' % path)
                previews.append(dict(path=str(path), source=a, target=b, frame=index + 1, rmse_px=rms,
                                     source_stamp_ns=ob['source_stamp_ns'], target_stamp_ns=ob['target_stamp_ns']))
        return dict(rmse_px=float(np.sqrt(np.mean(np.square(errors)))),
                    p95_px=float(np.percentile(errors, 95)), frames=len(group['validation']), corners=len(errors)), previews

    def run(self):
        self.check_cancel()
        self.validate()
        self.progress(0, '检查输入完成')
        groups = []
        for i, capture in enumerate(self.config.captures):
            obs, sync = self.extract_pair(capture, i)
            groups.append(self.prepare_pair(capture, obs, sync))
        initial = [np.eye(4)]
        for group in groups[:3]:
            initial.append(group['initial_relative'] @ initial[-1])
        closure = transform_error(groups[3]['initial_relative'], np.linalg.inv(initial[3]))
        baseline = [self.validate_pair(group, initial)[0] for group in groups]
        training = [ob for group in groups for ob in group['training']]
        self.progress(65, '四路外参联合优化')
        C, B, rms, optimization = self.optimize(initial, training)
        median = float(np.median(rms))
        threshold = max(2.0, median + 3 * 1.4826 * float(np.median(np.abs(rms - median))))
        keep = rms <= threshold
        if not np.all(keep):
            for pair in PAIRS:
                count = sum(bool(ok) for ob, ok in zip(training, keep) if ob['pair'] == pair)
                if count < MIN_TRAIN:
                    raise ValueError('cam%d→cam%d 剔除异常观测后只剩 %d 对训练图像，至少需要 12 对' % (*pair, count))
            self.log('剔除 %d 对重投影异常图像后重新优化' % int(np.sum(~keep)))
            training = [ob for ob, ok in zip(training, keep) if ok]
            B = [board for board, ok in zip(B, keep) if ok]
            C, B, rms, optimization = self.optimize(C, training, B)
        self.check_cancel()
        # Reports have unique directories; a failed/cancelled rerun cannot
        # damage the images referenced by an existing published YAML.
        self.report_dir = Path(tempfile.mkdtemp(prefix='validation_', dir=str(self.cache)))
        self.progress(90, '独立图像验证')
        pairwise, summaries, previews = {}, [], []
        for i, group in enumerate(groups):
            a, b = group['source'], group['target']
            ids = [j for j, ob in enumerate(training) if ob['pair'] == (a, b)]
            validation, images = self.validate_pair(group, C, True)
            previews.extend(images)
            relative = C[b] @ np.linalg.inv(C[a])
            entry = dict(source='cam%d' % a, target='cam%d' % b, bag=str(Path(group['bag']).resolve()),
                         T_target_from_source=relative.tolist(),
                         T_target_from_source_initial=group['initial_relative'].tolist(),
                         paired_images=group['sampled'], detected_board_poses=group['detected'],
                         consensus_poses=len(ids), training_frames=len(ids), validation=validation,
                         training_rmse_px=float(np.sqrt(np.mean(rms[ids] ** 2))),
                         initial_validation=baseline[i], synchronization=group['synchronization'])
            pairwise['cam%d__to__cam%d' % (a, b)] = entry
            summaries.append(entry)
        all_rmse = [entry['validation']['rmse_px'] for entry in summaries]
        self.log('验证集 RMS（像素）：' + ', '.join('cam%d→cam%d %.3f' % (a, b, error) for (a, b), error in zip(PAIRS, all_rmse)))
        output = dict(package_version='ring_camera_extrinsics_v2', status='RING_CAMERA_RELATIVE_EXTRINSICS_ESTIMATED',
                      units=dict(translation='m', coordinates='homogeneous column vectors'),
                      transform_convention='p_target = T_target_from_source @ p_source',
                      label_frame=dict(name='cam0', axes='x right, y down, z forward'),
                      cameras={}, frames={})
        for i, camera in self.cameras.items():
            output['cameras']['cam%d' % i] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                                            for key, value in camera.items()}
            T = np.linalg.inv(C[i])
            output['frames']['cam%d' % i] = dict(T_label_from_frame=T.tolist(), T_frame_from_label=C[i].tolist())
        output['ring_camera_extrinsics'] = dict(
            method='fixed-intrinsics robust joint reprojection bundle adjustment',
            anchor_frame='cam0', board=dict(pattern='chessboard', inner_corners=[self.config.board.cols, self.config.board.rows],
                                          square_size_m=self.config.board.square_mm / 1000),
            synchronization=dict(clock='header.stamp', tolerance_ms=self.config.tolerance_ms, interval_s=self.config.interval),
            estimated_pairs=pairwise, initial_independent_cycle_closure=dict(translation_error_m=closure[0], rotation_error_deg=closure[1]),
            validation_method='held-out frames; board pose from source camera only; target camera reprojection',
            training_rmse_px=float(np.sqrt(np.mean(rms ** 2))), optimization=optimization,
            previews=previews, cache_directory=str(self.cache), cache_hits=self.cache_hits)
        self.check_cancel()
        serialized = yaml.safe_dump(output, allow_unicode=True, sort_keys=False)
        self.check_cancel()
        atomic_write(self.config.output_path, serialized, self.check_cancel)
        self.progress(100, '标定完成')
        return dict(output=output, output_path=self.config.output_path, summaries=summaries,
                    previews=previews, cache_hits=self.cache_hits)
