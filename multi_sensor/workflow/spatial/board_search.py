"""Locate the four-hole target in raw lidar axes using its measured geometry."""
from itertools import combinations
import cv2
import numpy as np
from scipy.spatial.distance import pdist
from .planes import plane


def hole_patterns(surface, normal, geometry):
    origin = surface.mean(axis=0)
    u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    xy = (surface-origin) @ np.stack([u, v]).T
    radius = geometry.board['circle_radius']
    cell = max(.01, radius/8)
    low = xy.min(axis=0)
    indices = np.rint((xy-low)/cell).astype(int)+4
    raster = np.zeros(tuple(indices.max(axis=0)+5), np.uint8)
    raster[tuple(indices.T)] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    filled = cv2.morphologyEx(raster, cv2.MORPH_CLOSE, kernel)
    _, _, stats, centers = cv2.connectedComponentsWithStats(1-filled)
    circles = []
    for (_, _, width, height, area), center in zip(stats[1:], centers[1:]):
        if (.4*np.pi*radius**2 < area*cell**2 < 2.5*np.pi*radius**2
                and max(width,height)*cell < 4*radius):
            circles.append(low+(center[::-1]-4)*cell)
    expected = np.sort(pdist(geometry.hole_objects()))
    for i, first in enumerate(circles):
        neighbors = [pt for pt in circles[i+1:] if np.linalg.norm(pt-first) < expected[-1]+.06]
        for triple in combinations(neighbors, 3):
            group = np.array([first, *triple])
            error = np.max(np.abs(np.sort(pdist(group))-expected))
            if error < .045:
                center = group.mean(axis=0)
                yield origin+u*center[0]+v*center[1]


def locate_board(points, lidar_origin, camera_distance, geometry, options, cancel_check):
    # The station places the board near 2 m. Camera range provides a further
    # cue while allowing for camera/lidar separation and the board's width.
    distance = np.linalg.norm(points-lidar_origin, axis=1)
    raw = points[(distance > .5) & (distance < 4.5) & (abs(distance-camera_distance) < 1.3)]
    _, keep = np.unique(np.floor(raw/.035).astype(int), axis=0, return_index=True)
    sample = raw[keep]
    candidates = []
    for _ in range(12):
        cancel_check()
        fit, _ = plane(sample, None, threshold=.018, seed=options['target_plane_seed'])
        if fit['status'] != 'ok':
            break
        normal = np.array(fit['normal'])
        offset = fit['offset']
        sample = sample[np.abs(sample@normal+offset) > .035]
        surface = raw[np.abs(raw@normal+offset) < .022]
        for center in hole_patterns(surface, normal, geometry):
            if any(np.linalg.norm(center-other[0]) < .12 for other in candidates):
                continue
            candidates.append((center, normal))
    if len(candidates) != 1:
        return None
    center, normal = candidates[0]
    board = geometry.board
    outer = np.hypot(board['delta_width_qr_center']+board['marker_size']/2,
                     board['delta_height_qr_center']+board['marker_size']/2)+.10
    margin = outer*np.sqrt(np.maximum(0, 1-normal**2))+.12*np.abs(normal)
    return {'min': (center-margin).tolist(), 'max': (center+margin).tolist()}
