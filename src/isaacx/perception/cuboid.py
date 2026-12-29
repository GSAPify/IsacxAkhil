"""Recover a cuboid frame from two or more visible planar faces.

The input is segmented optical-axis depth in metres. Axes are ordered by
decreasing side length. A box is invariant to flips of any two axes.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .backproject import Intrinsics

Matrix = NDArray[np.float64]


def _plane(points: Matrix, rng: np.random.Generator) -> tuple[Matrix, NDArray[np.bool_]]:
    """Consensus plane followed by orthogonal least-squares refinement."""
    if len(points) < 60:
        raise ValueError("insufficient face support")
    a, b, c = points[rng.integers(len(points), size=(3, 128))]
    normals = np.cross(b - a, c - a)
    valid = np.linalg.norm(normals, axis=1) > 1e-5
    if not valid.any():
        raise ValueError("degenerate point cloud")
    normals = normals[valid]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = (a[valid] * normals).sum(axis=1)
    probe = points[:: max(1, len(points) // 800)]
    votes = np.abs(probe @ normals.T - offsets) < 0.0009
    best = int(votes.sum(axis=0).argmax())
    normal, offset = normals[best], offsets[best]
    for _ in range(3):
        mask = np.abs(points @ normal - offset) < 0.0009
        face = points[mask]
        if len(face) < 60:
            raise ValueError("insufficient plane inliers")
        normal = np.linalg.eigh(np.cov(face.T))[1][:, 0]
        offset = face.mean(axis=0) @ normal
    return normal, mask


def estimate_cuboid(depth_m: ArrayLike, k: Intrinsics) -> tuple[Matrix, Matrix]:
    """Return centre XYZ and a right-handed object-to-camera rotation."""
    depth = np.asarray(depth_m, dtype=float)
    if depth.ndim != 2 or not np.isfinite([k.fx, k.fy, k.cx, k.cy]).all() or min(k.fx, k.fy) <= 0:
        raise ValueError("invalid depth or intrinsics")
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    if len(rows) < 120:
        raise ValueError("insufficient valid pixels")
    if (
        rows.min() == 0
        or cols.min() == 0
        or rows.max() == depth.shape[0] - 1
        or cols.max() == depth.shape[1] - 1
    ):
        raise ValueError("clipped silhouette")
    z = depth[rows, cols]
    xyz = np.column_stack(
        ((cols + 0.5 - k.cx) * z / k.fx, (rows + 0.5 - k.cy) * z / k.fy, z)
    ).astype(np.float64)
    rng = np.random.default_rng(0)
    first, mask = _plane(xyz, rng)
    second, _ = _plane(xyz[~mask], rng)
    if abs(first @ second) > 0.08:
        raise ValueError("expected perpendicular faces")
    third = np.cross(first, second)
    third /= np.linalg.norm(third)
    basis = np.column_stack((first, np.cross(third, first), third))
    local = xyz @ basis
    lo, hi = np.quantile(local, [0.001, 0.999], axis=0)
    sizes = hi - lo
    order = np.argsort(-sizes)
    if sizes.min() < 0.005 or np.min(np.abs(np.diff(sizes[order]))) < 0.004:
        raise ValueError("ambiguous dimensions")
    if np.quantile(np.minimum(abs(local - lo), abs(local - hi)).min(axis=1), 0.95) > 0.002:
        raise ValueError("surface residual too large")
    rotation = basis[:, order]
    rotation[:, 2] *= np.sign(np.linalg.det(rotation))
    return basis @ ((hi + lo) / 2), rotation


def angular_error_deg(rotation: Matrix, reference: Matrix) -> float:
    """Smallest geodesic error under the four proper box symmetries."""
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    trace = np.max(signs @ np.diag(reference.T @ rotation))
    return float(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))
