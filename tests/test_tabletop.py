import math

import numpy as np
import pytest

from isaacx.perception.backproject import intrinsics_from_fov
from isaacx.perception.tabletop import estimate_box

K = intrinsics_from_fov(640, 480, 60)
CAMERA = (0.5, 0.0, 1.5)


@pytest.mark.parametrize("angle", [-1.4, -0.42, 0, 0.81, 1.57])
def test_noisy_pose(angle: float):
    v, u = np.indices((480, 640))
    x = (u + 0.5 - K.cx) / K.fx - 0.07
    y = (K.cy - v - 0.5) / K.fy + 0.04
    c, s = math.cos(angle), math.sin(angle)
    mask = (abs(c * x + s * y) < 0.071) & (abs(-s * x + c * y) < 0.035)
    depth = np.where(mask, 1.0, 1.1) + np.random.default_rng(7).normal(0, 0.0004, u.shape)
    depth[::19, ::5] = np.nan
    pose = estimate_box(depth, K, CAMERA, 0.4)
    np.testing.assert_allclose(pose.center_m, [0.57, -0.04, 0.45], atol=0.0015)
    np.testing.assert_allclose(pose.size_m, [0.142, 0.07, 0.1], atol=0.003)
    assert abs(math.remainder(pose.yaw_rad - angle, math.pi)) < 0.02


def test_rejects_bad_frames():
    depth = np.full((480, 640), 1.1)
    for patch in [None, (0, 40, 30, 120), (80, 120, 80, 120)]:
        frame = depth.copy()
        if patch:
            a, b, c, d = patch
            frame[a:b, c:d] = 1.0
        with pytest.raises(ValueError):
            estimate_box(frame, K, CAMERA, 0.4)
    depth[20:60, 30:100] = depth[20:60, 170:240] = 1.0
    with pytest.raises(ValueError, match="rectangle"):
        estimate_box(depth, K, CAMERA, 0.4)
