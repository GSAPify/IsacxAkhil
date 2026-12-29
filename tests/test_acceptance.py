import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from isaacx.perception.acceptance import GOAL, SETTLE_STEPS, evaluate


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    meta = dict(
        camera_resolution_wh_px=[640, 480],
        camera_position_xyz_m=[0.45, -0.2, 0.7],
        camera_lookat_xyz_m=[0.45, -0.2, 0],
        table_z_m=0,
        intrinsics=dict(fx=650, fy=650, cx=320, cy=240),
    )
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    depth = np.full((480, 640), 700, dtype=np.uint16)
    depth[218:262, 288:352] = 650
    Image.fromarray(depth).save(tmp_path / "depth.png")
    Image.new("RGB", (640, 480)).save(tmp_path / "rgb.png")
    return tmp_path


@pytest.mark.parametrize(
    "case", ["ok", "drift", "no_lift", "miss", "timeout", "bad_pose", "elevated"]
)
def test_trajectory(capture: Path, case: str):
    points = np.array([[0.45, -0.2, 0.025], [0.45, -0.2, 0.16]] + [GOAL] * (1 + SETTLE_STEPS))
    if case == "drift":
        points[-4, 0] += 0.01
    if case == "no_lift":
        points[1, 2] = 0.04
    if case == "miss":
        points[2:, 1] += 0.05
    if case == "bad_pose":
        points[0, 1] += 0.02
    if case == "elevated":
        points[2:, 2] = 0.15
    trace = dict(steps=2, controller_done=case != "timeout", parcel_xyz_m=points.tolist())
    (capture / "trajectory.json").write_text(json.dumps(trace))
    (capture / "metrics.json").write_text('{"success": true}')
    assert evaluate(capture)["success"] is (case == "ok")


def test_truncated_trace(capture: Path):
    (capture / "trajectory.json").write_text('{"steps": 2, "parcel_xyz_m":[]}')
    with pytest.raises(ValueError, match="trajectory"):
        evaluate(capture)
