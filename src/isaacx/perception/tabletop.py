"""Fit one upright rectangular box in an overhead optical-axis depth image.

No object pose or segmentation labels are inputs. Assumes an isolated box on
a known horizontal support plane and camera x aligned with world x.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .backproject import Intrinsics


@dataclass(frozen=True)
class BoxPose:
    center_m: tuple[float, float, float]
    yaw_rad: float  # long axis modulo pi
    size_m: tuple[float, float, float]
    pixels: int


def estimate_box(
    depth_m: ArrayLike,
    k: Intrinsics,
    camera_m: tuple[float, float, float],
    table_z: float,
    *,
    height_range: tuple[float, float] = (0.015, 0.30),
) -> BoxPose:
    depth = np.asarray(depth_m, dtype=float)
    x, y, z = camera_m
    low, high = height_range
    if depth.ndim != 2 or not np.isfinite([x, y, z, table_z, k.fx, k.fy, k.cx, k.cy]).all():
        raise ValueError("invalid image or calibration")
    if min(k.fx, k.fy) <= 0 or not 0 < low < high < z - table_z:
        raise ValueError("invalid focal length or height range")
    heights = z - table_z - depth
    mask = (heights >= low) & (heights <= high)
    if mask.sum() < 40:
        raise ValueError("no object above table")
    # Remove the visible side walls and isolated depth spikes.
    height = float(np.median(heights[mask]))
    rows, cols = np.nonzero(mask & (np.abs(heights - height) < 0.003))
    if len(rows) < 40:
        raise ValueError("no stable top surface")
    if (
        rows.min() == 0
        or cols.min() == 0
        or rows.max() == depth.shape[0] - 1
        or cols.max() == depth.shape[1] - 1
    ):
        raise ValueError("object clipped by image edge")
    d = z - table_z - height
    points = np.column_stack(
        (
            (cols + 0.5 - k.cx) * d / k.fx + x,
            y - (rows + 0.5 - k.cy) * d / k.fy,
        )
    )
    values, vectors = np.linalg.eigh(np.cov(points.T))
    if values[0] <= 0 or values[1] < 1.2 * values[0]:
        raise ValueError("ambiguous long axis")
    axis = vectors[:, 1]
    yaw = math.atan2(axis[1], axis[0]) % math.pi
    basis = vectors[:, ::-1]
    uv = points @ basis
    lower, upper = np.quantile(uv, [0.005, 0.995], axis=0)
    length, width = (upper - lower) / 0.99
    area = len(rows) * d**2 / (k.fx * k.fy)
    if not 0.80 <= area / (length * width) <= 1.10:
        raise ValueError("expected a single filled rectangle")
    cx, cy = basis @ ((lower + upper) / 2)
    return BoxPose(
        (float(cx), float(cy), table_z + height / 2),
        yaw,
        (float(length), float(width), height),
        len(rows),
    )
