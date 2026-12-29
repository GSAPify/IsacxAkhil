"""Isaac Sim 5.1 standalone acceptance run. Requires the full RTX camera stack."""

import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "multi_gpu": False})


def main():
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.robot.manipulators.examples.franka.controllers import PickPlaceController
    from isaacsim.sensors.camera import Camera
    from PIL import Image

    from isaacx.perception.acceptance import GOAL, MAX_STEPS, SETTLE_STEPS, evaluate
    from isaacx.perception.backproject import Intrinsics
    from isaacx.perception.replay import replay

    out = Path(os.getenv("ISAACX_OUTPUT", "runs/isaac")) / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    out.mkdir(parents=True)
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    robot = world.scene.add(Franka(prim_path="/World/Panda", name="panda"))
    box = world.scene.add(
        DynamicCuboid(
            prim_path="/World/Parcel",
            name="parcel",
            position=np.array([0.47, -0.21, 0.035]),
            size=1.0,
            scale=np.array([0.064, 0.043, 0.05]),
            mass=0.065,
            color=np.array([1.0, 0.35, 0.05]),
        )
    )
    camera_xyz = np.array([0.45, -0.20, 0.70])
    camera = Camera(prim_path="/World/Overhead", resolution=(640, 480), position=camera_xyz)
    world.reset()
    robot.gripper.set_joint_positions(robot.gripper.joint_opened_positions)
    camera.initialize()
    # USD identity looks down -Z with +Y up. Choose a narrow field to exclude the arm.
    camera.set_world_pose(
        position=camera_xyz, orientation=np.array([1.0, 0.0, 0.0, 0.0]), camera_axes="usd"
    )
    camera.set_focal_length(45.0)
    camera.set_clipping_range(0.02, 5.0)
    camera.add_distance_to_image_plane_to_frame()
    for _ in range(120):
        world.step(render=True)
    depth = np.asarray(camera.get_depth(), dtype=float).squeeze()
    if depth.shape != (480, 640) or not np.any(np.isfinite(depth) & (depth > 0)):
        raise RuntimeError("missing or invalid RTX depth frame")
    matrix = np.asarray(camera.get_intrinsics_matrix(), dtype=float)
    k = Intrinsics(matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2])
    meta = dict(
        camera_position_xyz_m=camera_xyz.tolist(),
        camera_resolution_wh_px=[640, 480],
        camera_lookat_xyz_m=[0.45, -0.20, 0],
        intrinsics=asdict(k),
        table_z_m=0,
        height_range_m=[0.03, 0.075],
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    valid = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
    Image.fromarray(np.clip(np.rint(valid * 1000), 0, 65535).astype(np.uint16)).save(
        out / "depth.png"
    )
    Image.fromarray(np.asarray(camera.get_rgba(), dtype=np.uint8)).save(out / "rgb.png")
    print(f"Capture: {out}", flush=True)
    pose = replay(out)
    pickup = np.array(pose.center_m)
    if np.linalg.norm(pickup[:2] - camera_xyz[:2]) > 0.10 or not 0.018 < pickup[2] < 0.032:
        raise ValueError("estimated pose outside pickup area")
    # Fixed wrist orientation for an axis-aligned test parcel.
    target = np.array(GOAL)
    controller = PickPlaceController(name="pick", gripper=robot.gripper, robot_articulation=robot)
    controller.reset()
    positions = [box.get_world_pose()[0].tolist()]
    for _step in range(MAX_STEPS):
        action = controller.forward(
            picking_position=pickup.copy(),
            placing_position=target.copy(),
            current_joint_positions=robot.get_joint_positions(),
        )
        robot.apply_action(action)
        world.step(render=False)
        positions.append(box.get_world_pose()[0].tolist())
        if controller.is_done():
            break
    done = bool(controller.is_done())
    for _ in range(SETTLE_STEPS):
        world.step(render=False)
        positions.append(box.get_world_pose()[0].tolist())
    trace = dict(controller_done=done, steps=_step + 1, parcel_xyz_m=positions)
    (out / "trajectory.json").write_text(json.dumps(trace, allow_nan=False))
    metrics = evaluate(out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)
    if not metrics["success"]:
        raise RuntimeError("Isaac pick and place failed acceptance criteria")


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
