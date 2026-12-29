"""Test Brev transfer boundaries without credentials, a VM or cloud spending."""

import os
import runpy
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

CLOUD = Path(__file__).resolve().parents[1] / "scripts/cloud"
with patch.object(sys, "path", [str(CLOUD), *sys.path]):
    job = runpy.run_path(str(CLOUD / "brev_trial.py"))


def test_no_shell_expressions(tmp_path: Path):
    with patch.dict(os.environ, ACCEPT_EULA="Y"), patch("subprocess.run") as run:
        with pytest.raises(SystemExit):
            job["trial"]("vm; exit", tmp_path / "out", 60)
        run.assert_not_called()


@pytest.mark.parametrize("fail", [True, False])
def test_transfer(tmp_path: Path, fail: bool):
    out = tmp_path / "run"
    commands = []

    def call(args, **kwargs):
        commands.append(args[1])
        if args[1] == "copy" and args[2].endswith(".tar.gz"):
            with tarfile.open(args[2]) as archive:
                assert set(archive.getnames()) == {*job["FILES"], "scripts/cloud/rtx_job.py"}
        elif args[1] == "exec" and "rtx_job.py" in args[3] and fail:
            raise subprocess.CalledProcessError(1, args)
        elif args[1] == "copy":
            frame = Path(args[3]) / "frame"
            frame.mkdir(parents=True)
            (frame / "metrics.json").write_text("{}")
        elif args[1] == "-m":
            assert args[2] == "isaacx.perception.acceptance"
            return subprocess.CompletedProcess(args, 0, stdout='{"success": true}')

    with patch.dict(os.environ, ACCEPT_EULA="Y"), patch("subprocess.run", side_effect=call):
        if fail:
            with pytest.raises(subprocess.CalledProcessError):
                job["trial"]("vm-01", out, 60)
        else:
            job["trial"]("vm-01", out, 60)
    assert commands == ["exec", "copy", "exec", "copy"] + ([] if fail else ["-m"])
