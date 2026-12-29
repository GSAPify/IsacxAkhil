import tomllib
from pathlib import Path

import pytest

from isaacx.kit import write_experience

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/isaac/hello_world_headless.kit"


def test_machine_independent_paths(tmp_path: Path):
    package = tmp_path / "Isaac Sim – developer's install"
    for name in ("exts", "apps", "extscache"):
        (package / name).mkdir(parents=True)
    experience = write_experience(TEMPLATE, package, tmp_path / "test.kit")
    with experience.open("rb") as stream:
        settings = tomllib.load(stream)
    assert settings["settings"]["app"]["exts"]["folders"]["++"] == [
        (package.resolve() / name).as_posix() for name in ("exts", "extscache", "apps")
    ]
    assert "omni.physx" in settings["dependencies"]


def test_missing_package(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="extensions"):
        write_experience(TEMPLATE, tmp_path, tmp_path / "test.kit")
