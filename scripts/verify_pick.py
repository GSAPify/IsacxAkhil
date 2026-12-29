"""Verify a placement from recorded camera evidence without reading simulation labels."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from isaacx.perception.backproject import Intrinsics
from isaacx.perception.replay import replay


def warp_fit(folder, pose):
    from warp_depth import render

    meta = json.loads((folder / "metadata.json").read_text())
    k = Intrinsics(**meta["intrinsics"])
    camera = np.array(meta["camera_position_xyz_m"])
    # Overhead camera: world +Y points up the image and +Z toward the camera.
    basis = np.diag([1.0, -1.0, -1.0])
    center = basis @ (np.array(pose.center_m) - camera)
    c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
    rotation = basis @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    width, height = meta["camera_resolution_wh_px"]
    predicted = render(
        center[None], rotation[None], np.asarray(pose.size_m), width, height, k, "cpu"
    )[0]
    with Image.open(folder / "depth.png") as image:
        depth = np.asarray(image, dtype=float) / 1000
    low, high = meta["height_range_m"]
    z = camera[2] - meta["table_z_m"] - depth
    observed = (z >= low) & (z <= high)
    # Compare only the top surface: side walls extend below the height cut.
    top = 2 * (pose.center_m[2] - meta["table_z_m"])
    observed &= np.abs(z - top) < 0.003
    expected = (predicted > 0) & (abs(camera[2] - predicted - meta["table_z_m"] - top) < 0.003)
    common = observed & expected
    if not common.any():
        raise ValueError("No depth overlap")
    iou = float(common.sum() / (observed | expected).sum())
    mae = float(np.mean(abs(depth[common] - predicted[common])) * 1000)
    diff = np.zeros((height, width, 3), dtype=np.uint8)
    diff[observed] = (255, 160, 60)
    diff[expected] = (120, 100, 250)
    diff[common] = (67, 220, 187)
    Image.fromarray(diff).save(folder / "fit.png")
    return dict(top_iou=iou, depth_mae_mm=mae, passed=iou >= 0.95 and mae < 2)


def verify_placement(folder, warp_check=False):
    try:
        pickup = replay(folder)
        placed = replay(folder / "goal")
        target = json.loads((folder / "goal" / "metadata.json").read_text())["camera_lookat_xyz_m"]
        miss = float(np.linalg.norm(np.array(placed.center_m[:2]) - target[:2]) * 1000)
        delta = float(np.max(np.abs(np.array(pickup.size_m) - placed.size_m)) * 1000)
        fits = {}
        if warp_check:
            fits = {"pickup": warp_fit(folder, pickup), "goal": warp_fit(folder / "goal", placed)}
        return dict(
            goal_pose=asdict(placed),
            visual_miss_mm=miss,
            size_change_mm=delta,
            warp=fits,
            passed=miss < 25 and delta < 4 and all(f["passed"] for f in fits.values()),
        )
    except ValueError as error:
        return dict(passed=False, reason=str(error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--warp-check", action="store_true")
    args = parser.parse_args()
    result = verify_placement(args.folder, args.warp_check)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
