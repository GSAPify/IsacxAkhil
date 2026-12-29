"""Exercise the host-side Docker lifecycle without ever launching a real container."""

import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

job = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/cloud/rtx_job.py"))


def test_license_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ACCEPT_EULA", raising=False)
    with pytest.raises(SystemExit, match="EULA"), patch("subprocess.run") as call:
        job["execute"](tmp_path / "out", 60)
    call.assert_not_called()


@pytest.mark.parametrize("case", ["pass", "timeout", "failed", "empty"])
def test_container_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str):
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    out = tmp_path / "new"
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv[:2])
        if argv[:2] == ["docker", "create"]:
            mount = argv[argv.index("--mount") + 1]
            assert mount.endswith("dst=/job,readonly")
            stage = Path(mount.split("src=")[1].split(",dst=")[0])
            assert (stage / "scripts/sim/panda_depth_pick.py").exists()
            assert not (stage / ".git").exists()
            assert not (stage / ".venv").exists()
        if argv[:2] == ["docker", "start"] and case == "timeout":
            raise subprocess.TimeoutExpired(argv, 60)
        if argv[:2] == ["docker", "cp"] and case != "empty":
            capture = out / "frame"
            capture.mkdir()
            for file in ("depth.png", "rgb.png", "metadata.json", "trajectory.json"):
                (capture / file).touch()
            (capture / "metrics.json").write_text('{"success":true}')
            (out / "replay.log").write_text('{"success": true}' if case == "pass" else "failed")

    with (
        patch("platform.system", return_value="Linux"),
        patch("platform.machine", return_value="x86_64"),
        patch("subprocess.run", side_effect=fake),
    ):
        if case == "pass":
            job["execute"](out, 60)
        else:
            with pytest.raises(subprocess.TimeoutExpired if case == "timeout" else RuntimeError):
                job["execute"](out, 60)
    assert calls[-3:] == [["docker", "stop"], ["docker", "cp"], ["docker", "rm"]]


@pytest.mark.skipif(sys.platform == "win32", reason="Linux container entrypoint")
@pytest.mark.parametrize("compatible,passed", [(False, False), (True, False), (True, True)])
def test_container_entrypoint(tmp_path: Path, compatible: bool, passed: bool):
    """Use shell stand-ins for Kit. A missing renderer or failed replay must fail the job."""
    import os

    def tool(name: str, source: str):
        script = tmp_path / name
        script.write_text("#!/bin/bash\nset -eu\n" + source)
        script.chmod(0o755)

    tool("nvidia-smi", "echo mock")
    tool(
        "isaac-sim.compatibility_check.sh",
        "echo 'System checking result: PASSED'" if compatible else "echo 'not compatible'",
    )
    tool(
        "python.sh",
        """case "$1" in
        -c) exit 0;;
        -m) exit "$REPLAY_STATUS";;
        *) mkdir "$ISAACX_OUTPUT/frame"; touch "$ISAACX_OUTPUT/frame/metrics.json";;
    esac
    """,
    )
    out = tmp_path / "result"
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        ACCEPT_EULA="Y",
        ISAAC_SIM_ROOT=str(tmp_path),
        ISAACX_OUTPUT=str(out),
        REPLAY_STATUS="0" if passed else "1",
    )
    result = subprocess.run(
        ["bash", str(job["ROOT"] / "scripts/cloud/inside_isaac.sh")], env=env, check=False
    )
    assert (result.returncode == 0) == passed
    assert (out / "frame").exists() == compatible
