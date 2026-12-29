import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from isaacx.perception.replay import replay


def test_capture_contract(tmp_path: Path):
    meta: dict[str, object] = dict(
        camera_resolution_wh_px=[320, 240],
        camera_position_xyz_m=[0.5, 0, 1.5],
        camera_lookat_xyz_m=[0.5, 0, 0.4],
        camera_horizontal_fov_deg=60,
        object_position_xyz_m=[100, 200, 300],
    )
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    pixels = np.full((240, 320), 1100, dtype=np.uint16)
    pixels[110:130, 140:180] = 1000
    Image.fromarray(pixels).save(tmp_path / "depth.png")
    pose = replay(tmp_path, 0.4)
    np.testing.assert_allclose(pose.center_m, [0.5, 0, 0.45])
    meta.update(table_z_m=0.4, intrinsics=dict(fx=300, fy=300, cx=160, cy=120))
    path.write_text(json.dumps(meta))
    assert replay(tmp_path).size_m[0] == pytest.approx(40 / 300, abs=1 / 300)
    meta.update(camera_lookat_xyz_m=[0, 0, 0])
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="overhead"):
        replay(tmp_path)
