"""Replay an overhead Isaac capture without Kit or simulator pose labels."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .backproject import Intrinsics, intrinsics_from_fov
from .tabletop import BoxPose, estimate_box


def replay(folder: Path, table_z: float | None = None) -> BoxPose:
    from PIL import Image

    meta = json.loads((folder / "metadata.json").read_text())
    with Image.open(folder / "depth.png") as image:
        if image.mode not in ("I;16", "I;16B", "I", "I;16L"):
            raise ValueError("expected uint16 optical depth in millimetres")
        depth = np.asarray(image, dtype=float) / 1000
    w, h = meta["camera_resolution_wh_px"]
    if depth.shape != (h, w):
        raise ValueError("depth resolution differs from calibration")
    x, y, z = meta["camera_position_xyz_m"]
    tx, ty, tz = meta["camera_lookat_xyz_m"]
    if not np.allclose([x, y], [tx, ty]) or z <= tz:
        raise ValueError("only overhead cameras are supported")
    if table_z is None:
        table_z = float(meta["table_z_m"])
    if "intrinsics" in meta:
        k = Intrinsics(**meta["intrinsics"])
    else:
        k = intrinsics_from_fov(w, h, meta["camera_horizontal_fov_deg"])
    return estimate_box(
        depth, k, (x, y, z), table_z, height_range=tuple(meta.get("height_range_m", [0.015, 0.30]))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--table-z", type=float)
    args = parser.parse_args()
    print(json.dumps(asdict(replay(args.folder, args.table_z)), indent=2))
