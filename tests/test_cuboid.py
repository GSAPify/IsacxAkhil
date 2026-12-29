import math

import numpy as np
import pytest

from isaacx.perception.backproject import intrinsics_from_fov
from isaacx.perception.cuboid import angular_error_deg, estimate_cuboid


def test_orientation_symmetry():
    assert angular_error_deg(np.diag([-1.0, 1.0, -1.0]), np.eye(3)) == 0
    a = math.radians(14)
    c, s = math.cos(a), math.sin(a)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    assert angular_error_deg(rotation, np.eye(3)) == pytest.approx(14)


def test_one_face_is_underconstrained():
    depth = np.zeros((240, 320))
    depth[80:160, 100:220] = 0.6
    with pytest.raises(ValueError, match="support"):
        estimate_cuboid(depth, intrinsics_from_fov(320, 240, 52))


def test_clipped_and_empty():
    k = intrinsics_from_fov(320, 240, 52)
    for value in (np.nan, 0.0, 0.6):
        with pytest.raises(ValueError):
            estimate_cuboid(np.full((240, 320), value), k)
