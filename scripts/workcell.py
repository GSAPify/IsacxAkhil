"""Three-parcel scene with a fixed barrier and simulated contact checks."""

import argparse
import copy
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from panda_pick import CAMERA, GOAL, HEIGHT, HOME, WIDTH, scene, solve
from PIL import Image
from verify_pick import warp_fit

from isaacx.perception.backproject import intrinsics_from_fov
from isaacx.perception.tabletop import estimate_box
from isaacx.workcell import HEIGHTS, Policy, Tracker

K = intrinsics_from_fov(
    WIDTH, HEIGHT, math.degrees(2 * math.atan(WIDTH / HEIGHT * math.tan(math.radians(17))))
)
NAMES = ("left", "parcel", "right")
ROOT = Path(__file__).resolve().parents[1]


def setup(folder, barrier, angle):
    xml = f"""
    <camera name="scan" pos=".46 -.16 .72" fovy="34"/>
    <geom name="wall" type="box" pos=".515 .024 {barrier / 2}" size=".057 .012 {barrier / 2}"
          rgba=".95 .28 .32 1"/>
    """
    for name, x, color in [("left", 0.33, ".25 .55 1"), ("right", 0.59, ".73 .3 .97")]:
        xml += f"""<body name="{name}" pos="{x} -.16 .026" euler="0 0 -.21">
        <freejoint/><geom type="box" size=".038 .021 .025" mass=".065" rgba="{color} 1"/></body>"""
    model = scene(folder, angle, 0.0, xml)
    data = mj.MjData(model)
    data.qpos[:9] = HOME
    data.ctrl[:7] = HOME[:7]
    data.ctrl[7] = 255
    mj.mj_step(model, data, nstep=200)
    return model, data


def trial(model, initial, pose, height, record=None):
    data = copy.copy(initial)
    scratch = mj.MjData(model)
    x, y, h = pose.center_m
    yaw = math.remainder(pose.yaw_rad, math.pi)
    stages = [
        ("Approach", [x, y, 0.30], 255, 1.1),
        ("Descend", [x, y, h + 0.103], 255, 0.85),
        ("Grip", [x, y, h + 0.103], 0, 0.45),
        ("Lift", [x, y, height], 0, 0.9),
        ("Transfer", [*GOAL, height], 0, 1.5),
        ("Lower", [*GOAL, h + 0.108], 0, 0.9),
        ("Release", [*GOAL, h + 0.108], 255, 0.4),
        ("Retract", [*GOAL, 0.32], 255, 0.8),
        ("Park", None, 255, 1.2),
    ]
    wall = model.geom("wall").id
    neighbors = {model.body(n).id for n in ("left", "right")}
    box = model.body("parcel").id
    lifted = 0.0
    for name, target, grip, duration in stages:
        start = data.ctrl[:7].copy()
        try:
            end = (
                np.array(HOME[:7]) if target is None else solve(model, scratch, start, target, yaw)
            )
        except RuntimeError:
            return dict(success=False, reason="joint limit", stage=name)
        steps = round(duration / model.opt.timestep)
        for i in range(steps):
            t = min(1, (i + 1) / (steps * 0.82))
            data.ctrl[:7] = start + (end - start) * t * t * (3 - 2 * t)
            data.ctrl[7] = grip
            mj.mj_step(model, data)
            for a, b in data.contact.geom:
                if wall in (a, b):
                    return dict(success=False, reason="barrier contact", stage=name)
                ba, bb = model.geom_bodyid[a], model.geom_bodyid[b]
                if ba and bb and box not in (ba, bb) and not (ba in neighbors or bb in neighbors):
                    return dict(success=False, reason="robot self contact", stage=name)
                if ba and bb and (ba in neighbors or bb in neighbors):
                    return dict(success=False, reason="neighbor contact", stage=name)
            if record and i % 20 == 0:
                record(data, name)
        if name == "Lift":
            lifted = float(data.xpos[box, 2])
    final = data.xpos[box].copy()
    miss = float(np.linalg.norm(final[:2] - GOAL))
    ok = lifted > 0.08 and miss < 0.025 and abs(final[2] - 0.025) < 0.004
    return dict(
        success=bool(ok),
        reason="clear" if ok else "failed grasp",
        lift_m=lifted,
        miss_mm=miss * 1000,
    )


def scan(model, initial, folder, seed):
    """Scripted feeder sequence before the actuator is enabled."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    frames = []
    labels = []
    data = copy.copy(initial)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for i in range(24):
            truth = {}
            for j, n in enumerate(NAMES):
                start = model.jnt_qposadr[model.body(n).jntadr[0]]
                phase = 1 - i / 23
                data.qpos[start] = initial.qpos[start] + phase * 0.012 * math.sin(j + i / 5)
                data.qpos[start + 1] = initial.qpos[start + 1] + phase * (j - 1) * 0.058
                truth[n] = data.qpos[start : start + 3].tolist()
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera="scan")
            Image.fromarray(renderer.render()).save(folder / f"{i:02}.jpg", quality=90)
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
            frame = np.rint(depth * 1000 + rng.normal(0, 0.25, depth.shape)).astype("<u2")
            frame[rng.random(frame.shape) < 0.003] = 0
            if i == 10:
                # Deliberate short depth dropout across the centre of the conveyor.
                frame[:, 240:400] = 0
            Image.fromarray(frame).save(folder / f"{i:02}.png")
            frames.append(frame)
            labels.append(truth)
    (folder / "labels.json").write_text(
        json.dumps(dict(seed=seed, camera=CAMERA, k=vars(K), positions=labels), indent=2)
    )
    return frames, labels


def detect(frames):
    binary = ROOT / "rust/target/release/depth-components"
    proc = subprocess.run(
        [str(binary), str(WIDTH), str(HEIGHT), "645", "690"],
        input=np.stack(frames).tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    tracker = Tracker()
    tracks = []
    for frame, line in zip(frames, proc.stdout.splitlines(), strict=True):
        objects = []
        for x0, y0, x1, y1, count in json.loads(line):
            if count < 300 or not (25 < x1 - x0 < 130 and 25 < y1 - y0 < 130):
                continue
            masked = np.zeros_like(frame)
            masked[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
            try:
                pose = estimate_box(masked * 0.001, K, CAMERA, 0, height_range=(0.03, 0.075))
            except ValueError:
                continue
            # Reject partial barrier fragments and non-parcel shapes.
            if not all(
                abs(actual - nominal) < 0.009
                for actual, nominal in zip(pose.size_m, (0.076, 0.042, 0.05), strict=True)
            ):
                continue
            objects.append(dict(box=[x0, y0, x1, y1], pose=pose))
        ids = tracker.update([o["pose"].center_m[:2] for o in objects])
        for o, key in zip(objects, ids, strict=True):
            o["id"] = key
        tracks.append(objects)
    return tracks


def train(folder, seed):
    policy = Policy(seed)
    episodes = []
    for state, b in enumerate([0.06, 0.135, 0.20]):
        model, data = setup(folder, b, 0.22)
        # Training uses known initial pose to isolate transfer learning from detection.
        from isaacx.perception.tabletop import BoxPose

        pose = BoxPose((0.46, -0.16, 0.025), 0.22, (0.076, 0.042, 0.05), 0)
        for _ in range(6):
            a = policy.explore(state)
            result = trial(model, data, pose, HEIGHTS[a])
            reward = policy.learn(state, a, result["success"])
            episodes.append(dict(state=state, height=HEIGHTS[a], reward=reward, **result))
    return policy, episodes


def score_tracks(tracks, truth):
    previous = {}
    matches = switches = 0
    for observed, labels in zip(tracks, truth, strict=True):
        used = set()
        for obj in observed:
            gaps = {n: math.dist(pos, obj["pose"].center_m) for n, pos in labels.items()}
            name = min(gaps, key=gaps.get)
            if gaps[name] > 0.005 or name in used:
                continue
            used.add(name)
            matches += 1
            switches += int(name in previous and previous[name] != obj["id"])
            previous[name] = obj["id"]
    return dict(
        matches=matches,
        expected=len(truth) * 3,
        switches=switches,
        false_positives=sum(map(len, tracks)) - matches,
    )


def evaluate(folder, out, policy, state, barrier, angle, seed):
    out.mkdir(parents=True, exist_ok=True)
    model, data = setup(folder, barrier, angle)
    frames, truth = scan(model, data, out / "dataset", seed)
    tracks = detect(frames)
    quality = score_tracks(tracks, truth)
    target_id = min(tracks[0], key=lambda o: abs(o["pose"].center_m[0] - 0.46))["id"]
    target = next(o for o in tracks[-1] if o["id"] == target_id)
    pose = target["pose"]
    if not 0.015 < pose.size_m[1] < 0.075:
        raise RuntimeError("target outside jaw aperture")
    # Preserve only the selected depth region for the independent Warp check.
    x0, y0, x1, y1 = target["box"]
    mask = np.zeros_like(frames[-1])
    mask[y0:y1, x0:x1] = frames[-1][y0:y1, x0:x1]
    Image.fromarray(mask).save(out / "depth.png")
    meta = dict(
        camera_position_xyz_m=CAMERA,
        table_z_m=0,
        height_range_m=[0.03, 0.075],
        camera_lookat_xyz_m=[*CAMERA[:2], 0],
        camera_resolution_wh_px=[WIDTH, HEIGHT],
        intrinsics=vars(K),
    )
    (out / "metadata.json").write_text(json.dumps(meta))
    fit = warp_fit(out, pose)
    if not fit["passed"]:
        raise RuntimeError("pose reprojection check failed")
    # Preflight each candidate in a private physics copy before executing the chosen one.
    plans = [trial(model, data, pose, h) for h in HEIGHTS]
    order = policy.rank(int(barrier > 0.10) + int(barrier > 0.17))
    chosen = next((a for a in order if plans[a]["success"]), None)
    if chosen is None:
        raise RuntimeError(f"No feasible path: {plans}")
    motion = []
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:

        def record(sim, stage):
            if len(motion) % 2 == 0:
                renderer.update_scene(sim, camera="view")
                Image.fromarray(renderer.render()).save(
                    out / f"{len(motion) // 2:03}.jpg", quality=84
                )
            motion.append(dict(stage=stage, xyz=sim.body("parcel").xpos.tolist()))

        result = trial(model, data, pose, HEIGHTS[chosen], record)
    report = dict(
        target=target_id,
        tracking=quality,
        warp=fit,
        plans=plans,
        chosen=chosen,
        greedy=order[0],
        barrier=barrier,
        motion=motion[::2],
        result=result,
        tracks=[
            [dict(id=o["id"], box=o["box"], pose=asdict(o["pose"])) for o in row] for row in tracks
        ],
    )
    (out / "trial.json").write_text(json.dumps(report))
    print(state, quality, plans, chosen, result, flush=True)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panda", type=Path, default=ROOT / "runs/models/franka_emika_panda")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/workcell")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    policy, episodes = train(args.panda, args.seed)
    print(policy.q, flush=True)
    results = []
    for state, (barrier, angle) in enumerate([(0.07, -0.31), (0.145, 0.32), (0.195, -0.17)]):
        results.append(
            evaluate(
                args.panda, args.out / str(state), policy, state, barrier, angle, args.seed + state
            )
        )
    summary = dict(
        q=policy.q,
        episodes=episodes,
        heights=HEIGHTS,
        fixed=sum(r["plans"][0]["success"] for r in results),
        greedy=sum(r["plans"][r["greedy"]]["success"] for r in results),
        executed=sum(r["result"]["success"] for r in results),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    if summary["executed"] != 3 or any(
        r["tracking"]["switches"]
        or r["tracking"]["matches"] < 71
        or r["tracking"]["false_positives"]
        for r in results
    ):
        raise SystemExit("Acceptance test failed")


if __name__ == "__main__":
    main()
