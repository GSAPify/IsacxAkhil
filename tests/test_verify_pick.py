import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

verify = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_pick.py"))[
    "verify_placement"
]


def frame(folder: Path, y: float, offset: int = 0, width: int = 64):
    folder.mkdir(exist_ok=True)
    meta = dict(
        camera_resolution_wh_px=[640, 480],
        camera_position_xyz_m=[0.45, y, 0.7],
        camera_lookat_xyz_m=[0.45, y, 0],
        table_z_m=0,
        intrinsics=dict(fx=650, fy=650, cx=320, cy=240),
    )
    (folder / "metadata.json").write_text(json.dumps(meta))
    depth = np.full((480, 640), 700, dtype=np.uint16)
    x = 320 + offset - width // 2
    depth[218:262, x : x + width] = 650
    Image.fromarray(depth).save(folder / "depth.png")


@pytest.mark.parametrize(
    ("offset", "width", "expected"), [(2, 64, True), (40, 64, False), (0, 84, False), (0, 0, False)]
)
def test_verify_without_simulator(tmp_path: Path, offset: int, width: int, expected: bool):
    frame(tmp_path, -0.2)
    frame(tmp_path / "goal", 0.2, offset, width)
    (tmp_path / "metrics.json").write_text('{"success":true}')
    assert verify(tmp_path)["passed"] is expected
