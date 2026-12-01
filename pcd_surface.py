"""Extract planar triangle meshes supported by points in a PCD map."""

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree


_INLIER_DISTANCE = 0.04
_GRID_SIZE = 0.12
_MAX_EDGE = 0.35


def _plane_inliers(points, weights, rng):
    ids = rng.choice(len(points), min(5000, len(points)), replace=False)
    sample = points[ids]
    triples = sample[rng.integers(len(sample), size=(360, 3))]
    origins, first, second = triples.transpose(1, 0, 2)
    normals = np.cross(first - origins, second - origins)
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-6
    normals = normals[usable] / lengths[usable, None]
    offsets = np.einsum("ij,ij->i", normals, origins[usable])
    if len(normals) == 0:
        return np.zeros(len(points), dtype=bool)

    distances = np.abs(np.einsum("ij,kj->ik", sample, normals) - offsets)
    hits = distances <= _INLIER_DISTANCE
    adjacent = (distances <= 2 * _INLIER_DISTANCE) & ~hits
    scores = (hits - 0.55 * adjacent) * weights[ids, None]
    best = scores.sum(axis=0).argmax()
    normal, offset = normals[best], offsets[best]
    return np.abs(np.einsum("ij,j->i", points, normal) - offset) <= _INLIER_DISTANCE


def _plane_basis(points):
    origin = points.mean(axis=0)
    centered = points - origin
    _, axes = np.linalg.eigh(centered.T @ centered)
    return origin, axes[:, 1:], axes[:, 0]


def _mesh_patch(points, origin, basis):
    uv = (points - origin) @ basis
    _, ids = np.unique(np.floor(uv / _GRID_SIZE), axis=0, return_index=True)
    uv = uv[ids]
    if len(uv) < 3:
        return None
    try:
        triangles = Delaunay(uv).simplices
    except QhullError:
        return None
    corners = uv[triangles]
    edges = corners - np.roll(corners, 1, axis=1)
    small = np.max(np.einsum("ijk,ijk->ij", edges, edges), axis=1) <= _MAX_EDGE ** 2
    triangles = triangles[small]
    twice_area = np.abs(np.cross(edges[small, 0], edges[small, 1]))
    if twice_area.sum() < 0.5:
        return None
    used, remapped = np.unique(triangles, return_inverse=True)
    return origin + uv[used] @ basis.T, remapped.reshape(-1, 3)


def planar_mesh(xyz, trajectory, cancelled):
    """Fit dominant planes once and triangulate only between nearby inliers."""
    if len(xyz) < 100 or cancelled():
        return None
    rng = np.random.default_rng(34)
    ids = rng.choice(len(xyz), min(50000, len(xyz)), replace=False)
    points = np.asarray(xyz[ids], dtype=np.float64)
    path = trajectory[np.linspace(0, len(trajectory) - 1, min(5000, len(trajectory)), dtype=int)]
    distance, _ = cKDTree(path).query(points)
    # Favor the surfaces the playback camera is most likely to pass.
    weights = np.where(distance <= 4.0, 4.0, 1.0)
    reference, reference_weights = points, weights
    vertices, triangles, colors = [], [], []
    start = 0
    for _ in range(14):
        if cancelled() or len(points) < 100:
            break
        inliers = _plane_inliers(points, weights, rng)
        if np.count_nonzero(inliers) < 100:
            break
        origin, basis, normal = _plane_basis(points[inliers])
        inliers = np.abs(np.einsum("ij,j->i", points - origin, normal)) <= _INLIER_DISTANCE
        # A plane needs a concentration of points above the surrounding slab.
        # Measure the surroundings on the original sample, before removing fitted planes.
        distance = np.abs(np.einsum("ij,j->i", reference - origin, normal))
        adjacent = (distance > _INLIER_DISTANCE) & (distance <= 2 * _INLIER_DISTANCE)
        if weights[inliers].sum() < 1.12 * reference_weights[adjacent].sum():
            continue
        patch = _mesh_patch(points[inliers], origin, basis)
        points, weights = points[~inliers], weights[~inliers]
        if patch is None:
            continue
        verts, tris = patch
        vertices.append(verts)
        triangles.append(tris + start)
        color = (109, 139, 164) if abs(normal[2]) < 0.8 else (123, 136, 134)
        colors.append(np.repeat(np.array([color], dtype=np.uint8), len(tris), axis=0))
        start += len(verts)

    if not vertices or cancelled():
        return None
    return (np.concatenate(vertices).astype(np.float32), np.concatenate(triangles),
            np.concatenate(colors))
