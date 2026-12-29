"""Build the minimal physics experience for a pip-installed Isaac Sim."""

import json
import tomllib
from pathlib import Path


def write_experience(template: Path, package: Path, destination: Path) -> Path:
    """Resolve extension paths before Kit initializes, with no machine-specific prefix."""
    root = package.resolve()
    if not (root / "exts").is_dir():
        raise FileNotFoundError(f"No Isaac extensions at {root / 'exts'}")
    folders = [
        str((root / name).as_posix())
        for name in ("exts", "extscache", "extsDeprecated", "apps")
        if (root / name).is_dir()
    ]
    text = template.read_text(encoding="utf-8")
    if text.count("# ISAAC_EXTENSION_FOLDERS") != 1:
        raise ValueError("invalid Kit template")
    text = text.replace(
        "# ISAAC_EXTENSION_FOLDERS", "'++' = " + json.dumps(folders, ensure_ascii=False)
    )
    tomllib.loads(text)
    destination.write_text(text, encoding="utf-8")
    return destination
