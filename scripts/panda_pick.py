"""Perception-driven pick-and-place with a free box and contact-only grasp."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from verify_pick import verify_placement

from isaacx.perception.backproject import intrinsics_from_fov
from isaacx.perception.replay import replay

CAMERA = (0.46, -0.16, 0.72)
GOAL = np.array([0.46, 0.18])
HOME = [0, -0.25, 0, -1.95, 0, 1.70, 0.7854, 0.04, 0.04]
WIDTH, HEIGHT = 640, 480


def scene(folder: Path, angle: float, offset: float, extra: str = ""):
    xml = ET.parse(folder / "panda.xml").getroot()
    xml.find("compiler").set("meshdir", str((folder / "assets").resolve()))
    xml.remove(xml.find("keyframe"))
    for body in xml.iter("body"):
        body.set("gravcomp", "1")
    world = xml.find("worldbody")
    for elem in ET.fromstring(f"""
    <extra>
      {extra}
      <light pos=".2 -.4 1.5" dir="0 0 -1" directional="true"/>
      <geom type="plane" size="0 0 .1" rgba=".13 .18 .26 1"/>
      <geom type="box" pos="{GOAL[0]} {GOAL[1]} 0" size=".085 .075 .0002"
            rgba=".12 .68 .52 1" contype="0" conaffinity="0"/>
      <body name="parcel" pos="{0.46 + offset} -.16 .026" euler="0 0 {angle}">
        <freejoint/>
        <geom type="box" size=".038 .021 .025" mass=".065" friction="1.4 .02 .001"
              rgba="1 .34 .07 1" condim="4" solref=".005 1"/>
      </body>
      <camera name="depth" pos="{" ".join(map(str, CAMERA))}" fovy="22"/>
      <camera name="goal" pos="{GOAL[0]} {GOAL[1]} {CAMERA[2]}" fovy="22"/>
      <camera name="view" pos="1.54 -.9 1.34" xyaxes=".59 .81 0 -.4536 .3304 .8285"/>
    </extra>"""):
        world.append(elem)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def solve(model, scratch, joints, xyz, angle):
    """Damped least squares for the hand, with joint limits."""
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
    hand = scratch.body("hand")
    jac = np.zeros((6, model.nv))
    scratch.qpos[:7] = joints
    for _ in range(100):
        mj.mj_forward(model, scratch)
        current = hand.xmat.reshape(3, 3)
        error = np.r_[xyz - hand.xpos, np.cross(current.T, rotation.T).sum(axis=0) / 2]
        if np.linalg.norm(error) < 0.0002 and np.trace(rotation.T @ current) > 2.99:
            return scratch.qpos[:7].copy()
        mj.mj_jacBody(model, scratch, jac[:3], jac[3:], hand.id)
        j = jac[:, :7]
        dq = j.T @ np.linalg.solve(j @ j.T + 0.0004 * np.eye(6), error)
        scratch.qpos[:7] = np.clip(
            scratch.qpos[:7] + np.clip(dq, -0.12, 0.12), *model.jnt_range[:7].T
        )
    raise RuntimeError(f"unreachable hand pose {xyz}")


def evidence_frame(out, verification):
    """Show the two camera observations, with a separate sensor-based verdict."""
    frame = Image.new("RGB", (WIDTH, HEIGHT), "#101928")
    draw = ImageDraw.Draw(frame)
    draw.text((24, 22), "PANDA   /   CAMERA VERIFICATION", font_size=19, fill="#7bffdd")
    for x, label, folder in [(24, "01   PICKUP", out), (328, "02   PLACEMENT", out / "goal")]:
        draw.text((x, 80), label, font_size=15, fill="#bacce5")
        with Image.open(folder / "rgb.png") as img:
            frame.paste(img.resize((288, 216)), (x, 108))
    if "visual_miss_mm" in verification:
        draw.text(
            (24, 348),
            f"Goal error   {verification['visual_miss_mm']:.2f} mm",
            font_size=28,
            fill="white",
        )
        if verification["warp"]:
            overlap = verification["warp"]["goal"]["top_iou"]
            draw.text(
                (24, 400),
                f"NVIDIA Warp CPU   /   Goal surface IoU   {overlap:.2%}",
                font_size=16,
                fill="#bacce5",
            )
    verdict = "PASS" if verification["passed"] else "FAIL"
    draw.text(
        (520, 348), verdict, font_size=26, fill="#7bffdd" if verification["passed"] else "#ff9164"
    )
    return frame


def capture(renderer, data, name, folder, camera):
    """Control and verify from the same quantized observation saved for replay."""
    folder.mkdir(exist_ok=True)
    renderer.update_scene(data, camera=name)
    Image.fromarray(renderer.render()).save(folder / "rgb.png")
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    Image.fromarray(np.rint(depth * 1000).astype(np.uint16)).save(folder / "depth.png")
    k = intrinsics_from_fov(
        WIDTH, HEIGHT, math.degrees(2 * math.atan(WIDTH / HEIGHT * math.tan(math.radians(11))))
    )
    meta = dict(
        intrinsics=asdict(k),
        camera_resolution_wh_px=[WIDTH, HEIGHT],
        camera_position_xyz_m=list(camera),
        camera_lookat_xyz_m=[*camera[:2], 0],
        table_z_m=0,
        height_range_m=[0.03, 0.075],
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))


def run(folder, out, angle, offset, video, warp_check=False):
    out.mkdir(parents=True, exist_ok=True)
    model = scene(folder, math.radians(angle), offset)
    data = mj.MjData(model)
    data.qpos[:9] = HOME
    data.ctrl[:7] = HOME[:7]
    data.ctrl[7] = 255
    mj.mj_step(model, data, nstep=200)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        capture(renderer, data, "depth", out, CAMERA)
        pose = replay(out)
        print(pose, flush=True)
        x, y, h = pose.center_m
        yaw = math.remainder(pose.yaw_rad, math.pi)
        grasp = h + 0.103
        stages = [
            ("Approach", [x, y, 0.30], 255, 1.1),
            ("Descend", [x, y, grasp], 255, 0.85),
            ("Grip", [x, y, grasp], 0, 0.45),
            ("Lift", [x, y, 0.30], 0, 0.9),
            ("Transfer", [*GOAL, 0.30], 0, 1.5),
            ("Lower", [*GOAL, grasp + 0.005], 0, 0.9),
            ("Release", [*GOAL, grasp + 0.005], 255, 0.4),
            ("Retract", [*GOAL, 0.32], 255, 0.8),
            ("Park", None, 255, 1.2),
        ]
        # The simulator pose is only read for evaluation.
        initial = data.body("parcel").xpos.copy()
        scratch = mj.MjData(model)
        checkpoints = {}
        writer = None
        if video:
            import imageio_ffmpeg

            writer = imageio_ffmpeg.write_frames(str(out / "pick.mp4"), (WIDTH, HEIGHT), fps=25)
            writer.send(None)
        try:
            for index, (name, target, grip, seconds) in enumerate(stages):
                start = data.ctrl[:7].copy()
                end = (
                    np.array(HOME[:7])
                    if target is None
                    else solve(model, scratch, start, target, yaw)
                )
                steps = round(seconds / model.opt.timestep)
                for i in range(steps):
                    t = min(1, (i + 1) / (steps * 0.82))
                    data.ctrl[:7] = start + (end - start) * t * t * (3 - 2 * t)
                    data.ctrl[7] = grip
                    mj.mj_step(model, data)
                    if writer and i % 20 == 0:
                        renderer.update_scene(data, camera="view")
                        frame = Image.fromarray(renderer.render())
                        draw = ImageDraw.Draw(frame)
                        draw.rectangle((0, 0, 640, 48), fill="#101928")
                        draw.text(
                            (20, 14),
                            f"PANDA   /   {index + 1:02}   {name.upper()}",
                            font_size=18,
                            fill="#7bffdd",
                        )
                        draw.text((421, 16), "MuJoCo  /  depth control", font_size=15)
                        writer.send(frame.tobytes())
                checkpoints[name] = data.body("parcel").xpos.copy().tolist()
                print(name, checkpoints[name], flush=True)
            capture(renderer, data, "goal", out / "goal", (*GOAL, CAMERA[2]))
            verification = verify_placement(out, warp_check)
            if writer:
                verdict = evidence_frame(out, verification).tobytes()
                for _ in range(75):
                    writer.send(verdict)
        finally:
            if writer:
                writer.close()
        final = data.body("parcel").xpos
        miss = float(np.linalg.norm(final[:2] - GOAL))
        passed = checkpoints["Lift"][2] > 0.12 and miss < 0.025 and abs(final[2] - 0.025) < 0.004
        result = dict(
            pose=asdict(pose),
            stages=checkpoints,
            position_error_mm=float(np.linalg.norm(initial - pose.center_m) * 1000),
            yaw_error_deg=abs(math.degrees(math.remainder(yaw - math.radians(angle), math.pi))),
            placement_error_mm=miss * 1000,
            verification=verification,
            success=bool(passed and verification["passed"]),
        )
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
        if not result["success"]:
            raise SystemExit("Failed lift or placement acceptance test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panda", type=Path, help="Menagerie franka_emika_panda directory")
    parser.add_argument("--out", type=Path, default=Path("runs/panda"))
    parser.add_argument("--angle", type=float, default=18)
    parser.add_argument("--offset", type=float, default=0.018)
    parser.add_argument(
        "--warp-check",
        action="store_true",
        help="Check both depth captures with NVIDIA Warp on CPU",
    )
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    run(args.panda, args.out, args.angle, args.offset, args.video, args.warp_check)
