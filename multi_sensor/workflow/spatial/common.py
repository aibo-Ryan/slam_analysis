"""Shared raw-message and geometry primitives for spatial calibration.

All transforms use p_target = T_target_source @ p_source and meters. Input
point coordinates are used exactly as published; driver transforms are never
silently applied a second time.
"""
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

PERMUTATIONS = list(itertools.permutations(range(4)))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).ravel()
    return result


def apply(T, points):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def vector(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def matrix(value):
    return transform(Rotation.from_rotvec(value[:3]).as_matrix(), value[3:])


def rigid(source, target):
    a, b = np.asarray(source), np.asarray(target)
    ca, cb = a.mean(0), b.mean(0)
    u, _, vh = np.linalg.svd((a - ca).T @ (b - cb))
    rotation = vh.T @ u.T
    if np.linalg.det(rotation) < 0:
        vh[-1] *= -1
        rotation = vh.T @ u.T
    return transform(rotation, cb - rotation @ ca)


def angle_degrees(rotation):
    return float(np.degrees(Rotation.from_matrix(rotation).magnitude()))


def decode_image(message):
    # The existing tested decoder handles compressed images, padded raw rows,
    # mono/RGB/BGR/RGBA and BGRA without requiring cv_bridge.
    from ring_calibration import decode_image as decode
    return decode(message)


def cloud_points(message):
    fields = {field.name: field for field in message.fields}
    types = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
    if any(name not in fields for name in ['x', 'y', 'z']):
        raise ValueError('PointCloud2 requires x/y/z fields')
    endian = '>' if message.is_bigendian else '<'
    dtype = np.dtype({'names': ['x', 'y', 'z'],
                      'formats': [endian + types[fields[name].datatype] for name in ['x', 'y', 'z']],
                      'offsets': [fields[name].offset for name in ['x', 'y', 'z']],
                      'itemsize': message.point_step})
    points = np.ndarray((message.height, message.width), dtype=dtype, buffer=message.data,
                        strides=(message.row_step, message.point_step))
    xyz = np.column_stack([points[name].ravel() for name in ['x', 'y', 'z']]).astype(float)
    return xyz[np.isfinite(xyz).all(1)]


def header_stamp(message):
    return message.header.stamp.to_sec() if hasattr(message, 'header') else None


def crop(points, bounds):
    return points[np.all((points > np.asarray(bounds['min'])) &
                         (points < np.asarray(bounds['max'])), axis=1)]


class Geometry:
    apply = staticmethod(apply)

    def __init__(self, project):
        self.cameras = {}
        for name, sensor in project['sensors'].items():
            if sensor.get('enabled', True) and sensor['kind'] == 'camera':
                K = np.asarray(sensor['K'], float).reshape(3, 3)
                D = np.asarray(sensor.get('D', []), float).ravel()
                size = tuple(map(int, sensor['image_size']))
                model = sensor.get('camera_model', 'plumb_bob')
                if not np.isfinite(K).all() or not np.isfinite(D).all() or min(size) <= 0:
                    raise ValueError('Invalid intrinsics for ' + name)
                if model not in ['pinhole', 'plumb_bob', 'rational_polynomial', 'fisheye', 'equidistant']:
                    raise ValueError('Unsupported camera model: ' + model)
                self.cameras[name] = (K, D, size, model)
        self.INTR = self.cameras
        self.board = project['boards']['target']

    def project(self, camera, points):
        K, D, _, model = self.cameras[camera]
        points = np.asarray(points, float).reshape(-1, 1, 3)
        if not len(points):
            return np.empty((0, 2))
        if model in ['fisheye', 'equidistant']:
            return cv2.fisheye.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        return cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)

    def pnp(self, camera, objects, pixels):
        K, D, _, model = self.cameras[camera]
        pixels = np.asarray(pixels, float)
        if model in ['fisheye', 'equidistant']:
            pixels = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
            D = None
        ok, r, t = cv2.solvePnP(np.asarray(objects, float), pixels, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError('Board PnP failed for ' + camera)
        T = transform(cv2.Rodrigues(r)[0], t)
        if np.min(apply(T, objects)[:, 2]) <= 0:
            raise ValueError('Board PnP is behind camera ' + camera)
        return T

    def hole_objects(self):
        w, h = self.board['delta_width_circles'] / 2, self.board['delta_height_circles'] / 2
        return np.array([[-w, -h, 0], [w, -h, 0], [-w, h, 0], [w, h, 0]], float)

    def board_objects(self, ids):
        marker_ids = self.board.get('marker_ids', [1, 2, 3, 4])
        centers = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        positions = dict(zip(marker_ids, centers))
        objects = []
        for identity in ids:
            x, y = positions[identity]
            x *= self.board['delta_width_qr_center']
            y *= self.board['delta_height_qr_center']
            h = self.board['marker_size'] / 2
            objects.extend([[x-h, y-h, 0], [x+h, y-h, 0], [x+h, y+h, 0], [x-h, y+h, 0]])
        return np.asarray(objects, float)


def graph_poses(reference, edges):
    adjacency = {}
    for edge in edges:
        target, source, T = edge['target'], edge['source'], np.array(edge['T_target_source'])
        adjacency.setdefault(target, []).append((source, T))
        adjacency.setdefault(source, []).append((target, np.linalg.inv(T)))
    poses, queue = {reference: np.eye(4)}, [reference]
    while queue:
        name = queue.pop(0)
        for neighbor, T in adjacency.get(name, []):
            if neighbor not in poses:
                poses[neighbor] = poses[name] @ T
                queue.append(neighbor)
    return poses
