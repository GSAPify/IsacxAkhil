"""Isaac Sim 5.1 standalone acceptance run. Requires the full RTX camera stack."""

import json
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

    from isaacx.perception.backproject import Intrinsics
    from isaacx.perception.replay import replay

    out = Path("runs/isaac") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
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
    target = np.array([0.45, 0.20, 0.025])
    controller = PickPlaceController(name="pick", gripper=robot.gripper, robot_articulation=robot)
    controller.reset()
    initial = box.get_world_pose()[0].copy()
    peak = 0.0
    for _step in range(5000):
        action = controller.forward(
            picking_position=pickup.copy(),
            placing_position=target.copy(),
            current_joint_positions=robot.get_joint_positions(),
        )
        robot.apply_action(action)
        world.step(render=False)
        peak = max(peak, float(box.get_world_pose()[0][2]))
        if controller.is_done():
            break
    for _ in range(120):
        world.step(render=False)
    final = box.get_world_pose()[0]
    miss = float(np.linalg.norm(final[:2] - target[:2]))
    error = float(np.linalg.norm(pickup - initial))
    success = bool(
        controller.is_done()
        and error < 0.01
        and peak > 0.12
        and miss < 0.025
        and abs(final[2] - 0.025) < 0.005
    )
    metrics = dict(
        estimated=asdict(pose),
        steps=_step + 1,
        peak_z_m=peak,
        pose_error_m=error,
        placement_error_m=miss,
        final_xyz_m=final.tolist(),
        success=success,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)
    if not success:
        raise RuntimeError("Isaac pick and place failed acceptance criteria")


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
