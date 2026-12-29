"""Recompute the Franka acceptance result from saved sensor and physics evidence."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .replay import replay

GOAL = (0.45, 0.20, 0.025)
SETTLE_STEPS = 120
MAX_STEPS = 5000


def evaluate(folder: Path) -> dict[str, object]:
    from PIL import Image

    with Image.open(folder / "rgb.png") as rgb:
        if rgb.size != (640, 480) or rgb.mode not in {"RGB", "RGBA"}:
            raise ValueError("unexpected camera format")
        rgb.load()
    pose = replay(folder)
    trace = json.loads((folder / "trajectory.json").read_text())
    steps = trace["steps"]
    positions = np.asarray(trace["parcel_xyz_m"], dtype=float)
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError("invalid controller step count")
    if positions.shape != (steps + SETTLE_STEPS + 1, 3) or not np.isfinite(positions).all():
        raise ValueError("incomplete or non-finite parcel trajectory")
    initial = positions[0]
    final = positions[-1]
    # Require an actual lift followed by a settled placement, not a transient crossing.
    peak = float(positions[: steps + 1, 2].max())
    drift = float(np.max(np.linalg.norm(positions[-30:] - final, axis=1)))
    error = float(np.linalg.norm(initial - pose.center_m))
    miss = float(np.linalg.norm(final[:2] - GOAL[:2]))
    done = trace["controller_done"] is True
    checks = dict(
        controller_done=done,
        pose=error < 0.01,
        lift=peak > 0.12,
        placement=miss < 0.025,
        rest_height=abs(final[2] - GOAL[2]) < 0.005,
        settled=drift < 0.002,
    )
    return dict(
        estimated=asdict(pose),
        steps=steps,
        peak_z_m=peak,
        pose_error_m=error,
        placement_error_m=miss,
        settling_drift_m=drift,
        final_xyz_m=final.tolist(),
        checks=checks,
        success=all(checks.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = evaluate(parser.parse_args().folder)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["success"] else 1)
