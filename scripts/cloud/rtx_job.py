"""Launch a bounded Isaac Sim job on a Linux Docker host. Does not rent or stop a VM."""

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "nvcr.io/nvidia/isaac-sim:5.1.0"
FILES = (
    "scripts/cloud/inside_isaac.sh",
    "scripts/sim/panda_depth_pick.py",
    "src/isaacx/__init__.py",
    "src/isaacx/perception/__init__.py",
    "src/isaacx/perception/backproject.py",
    "src/isaacx/perception/tabletop.py",
    "src/isaacx/perception/replay.py",
    "src/isaacx/perception/acceptance.py",
)


def stage(folder: Path):
    # Never expose the checkout, SSH keys, cloud credentials or existing runs to Kit.
    for rel in FILES:
        dest = folder / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / rel).read_bytes())
        dest.chmod(0o644)
    for item in [folder, *folder.rglob("*")]:
        if item.is_dir():
            item.chmod(0o755)


def execute(out: Path, seconds: int):
    if os.getenv("ACCEPT_EULA") != "Y":
        raise SystemExit("Review the NVIDIA EULA and explicitly set ACCEPT_EULA=Y first")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Run this on an x86-64 Linux RTX host")
    if seconds < 60 or seconds > 3600:
        raise SystemExit("Choose a timeout between 60 and 3600 seconds")
    out.mkdir(parents=True, exist_ok=False)
    name = "isaacx-" + uuid.uuid4().hex
    deadline = time.monotonic() + seconds
    with tempfile.TemporaryDirectory() as tmp, (out / "docker.log").open("w") as log:

        def run(*args):
            subprocess.run(
                list(args),
                check=True,
                timeout=max(0.1, deadline - time.monotonic()),
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        stage(Path(tmp))
        run("nvidia-smi", "-L")
        run("docker", "pull", IMAGE)
        run("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE)
        run(
            "docker",
            "create",
            "--name",
            name,
            "--gpus",
            "all",
            "--mount",
            f"type=bind,src={tmp},dst=/job,readonly",
            "--env",
            "ACCEPT_EULA=Y",
            "--env",
            "NVIDIA_DRIVER_CAPABILITIES=all",
            "--env",
            "ISAACX_OUTPUT=/tmp/evidence",
            "--entrypoint",
            "bash",
            IMAGE,
            "/job/scripts/cloud/inside_isaac.sh",
        )
        try:
            run("docker", "start", "-a", name)
        finally:
            # A client timeout can leave the container running. Stop it before copying.
            try:
                subprocess.run(
                    ["docker", "stop", "-t", "5", name],
                    timeout=20,
                    check=False,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                subprocess.run(
                    ["docker", "cp", name + ":/tmp/evidence/.", str(out)],
                    check=True,
                    timeout=45,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            finally:
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    check=True,
                    timeout=20,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
    captures = list(out.glob("*/metrics.json"))
    if len(captures) != 1 or not (out / "replay.log").is_file():
        raise RuntimeError(f"Incomplete job. Inspect {out}/docker.log")
    evidence = captures[0].parent
    for filename in ("depth.png", "rgb.png", "metadata.json", "trajectory.json"):
        if not (evidence / filename).is_file():
            raise RuntimeError(f"Missing {filename}")
    if json.loads(captures[0].read_text()).get("success") is not True:
        raise RuntimeError("Placement did not pass")
    if '"success": true' not in (out / "replay.log").read_text():
        raise RuntimeError("Offline verification failed")
    print(f"Capture ready: {captures[0].parent}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    options = parser.parse_args()
    execute(options.out.resolve(), options.timeout)
