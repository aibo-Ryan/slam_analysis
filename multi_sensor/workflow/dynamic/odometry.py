"""LiDAR-only local-map odometry, with scan-time motion compensation."""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation, Slerp

from .common import read_json, save_json, transform


OPTIONS = {}
PROGRESS = print
CANCEL = lambda: None

def cloud(points, voxel=None, normals=False):
    voxel = OPTIONS.get("icp_voxel_m", .18) if voxel is None else voxel
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pc = pc.voxel_down_sample(voxel)
    if normals:
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=25))
    return pc


def deskew_twist(xyz, dt, twist, velocity):
    return Rotation.from_rotvec(dt[:, None] * twist).apply(xyz) + dt[:, None] * velocity


def deskew_trajectory(xyz, dt, mid, times, matrices):
    """Compensate with a continuous pose interpolant; never change timestamp semantics."""
    query = mid + dt
    if query.min() < times[0] or query.max() > times[-1]:
        return xyz  # First/last scans lack bracketing poses; excluded from solver later.
    rotations = Rotation.from_matrix(matrices[:, :3, :3])
    interp = Slerp(times, rotations)
    rmid = interp([mid])[0]
    rp = interp(query)
    p = np.column_stack([np.interp(query, times, matrices[:, k, 3]) for k in range(3)])
    pmid = np.array([np.interp(mid, times, matrices[:, k, 3]) for k in range(3)])
    return rmid.inv().apply(rp.apply(xyz) + p - pmid)


def run_odometry(cache, sensor, output, prior=None, limit=None):
    cache, output = Path(cache), Path(output)
    frames = read_json(cache / (sensor + '.json'))
    if limit:
        frames = frames[:limit]
    previous = np.load(prior) if prior else None
    matrices, scores, valid, timings = [], [], [], []
    keyframes = deque(maxlen=int(OPTIONS.get("icp_map_keyframes", 7)))
    T = np.eye(4)
    delta = np.eye(4)
    last_period = .1
    map_pc = None
    start = time.monotonic()
    for i, frame in enumerate(frames):
        CANCEL()
        data = np.load(cache / sensor / frame['file'])
        xyz, dt = data['xyz'].astype(np.float64), data['dt']
        if previous is not None:
            xyz = deskew_trajectory(xyz, dt, frame['time'], previous['time'], previous['T'])
        elif i > 1:
            xyz = deskew_twist(xyz, dt, Rotation.from_matrix(delta[:3, :3]).as_rotvec() / last_period,
                               delta[:3, 3] / last_period)
        source = cloud(xyz)
        if i == 0:
            fitness, rmse, ok = 1.0, 0.0, True
        else:
            gap = frame['time'] - frames[i-1]['time']
            prediction = transform(Rotation.from_rotvec(Rotation.from_matrix(delta[:3,:3]).as_rotvec()*gap/last_period).as_matrix(),delta[:3,3]*gap/last_period)
            guess = T @ prediction
            result = None
            # A robust point-to-plane objective handles non-spinning AIRY scan geometry.
            for distance, iterations in [(0.7, 20), (0.3, 20), (0.15, 15)]:
                result = o3d.pipelines.registration.registration_icp(
                    source, map_pc, distance, guess,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(
                        o3d.pipelines.registration.HuberLoss(0.08)),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iterations))
                guess = result.transformation
            fitness, rmse = result.fitness, result.inlier_rmse
            d = np.linalg.inv(T) @ guess
            gap = frame['time'] - frames[i-1]['time']
            ok = (fitness > 0.35 and rmse < 0.13 and np.linalg.norm(d[:3, 3]) < 2.5 * gap + 0.12
                  and Rotation.from_matrix(d[:3, :3]).magnitude() < 2.5 * gap + 0.10)
            if ok:
                delta, T = d, guess
                last_period = gap
            else:
                # Keep the time series intact but mark prediction-only poses invalid.
                T = T @ prediction
        matrices.append(T.copy())
        scores.append([fitness, rmse])
        valid.append(ok)
        timings.append(frame['time'])
        if ok:
            points = np.asarray(source.points) @ T[:3, :3].T + T[:3, 3]
            keyframes.append(points)
            map_pc = cloud(np.vstack(keyframes), normals=True)
        if i % 50 == 0 or i == len(frames)-1:
            PROGRESS('%s %d/%d fitness=%.3f rmse=%.3f elapsed=%.1fs' % (sensor,i+1,len(frames),fitness,rmse,time.monotonic()-start))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, time=timings, T=matrices, scores=scores, valid=valid)
    save_json(output.with_suffix('.json'), {'sensor': sensor, 'frames': len(frames),
              'invalid_frames': np.flatnonzero(~np.asarray(valid)).tolist(),
              'fitness_p5_p50': np.percentile(np.asarray(scores)[:,0], [5,50]).tolist(),
              'rmse_p50_p95_m': np.percentile(np.asarray(scores)[1:,1], [50,95]).tolist(),
              'elapsed_s': time.monotonic()-start, 'deskew': 'trajectory' if prior else 'previous constant twist',
              'open3d': o3d.__version__, 'prior': str(prior) if prior else None})


