"""Run on an existing personal Brev VM and verify the returned capture locally."""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from rtx_job import FILES, ROOT


def trial(instance: str, out: Path, seconds: int) -> None:
    if os.environ.get("ACCEPT_EULA") != "Y":
        raise SystemExit("Set ACCEPT_EULA=Y only after reviewing NVIDIA's license")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", instance):
        raise SystemExit("Expected one Brev VM name")
    if not 60 <= seconds <= 3600:
        raise SystemExit("Timeout must be between 60 and 3600 seconds")
    out.mkdir(parents=True, exist_ok=False)
    remote = "/tmp/isaacx-" + uuid.uuid4().hex
    print(f"Using {instance}:{remote}", flush=True)
    cli = os.environ.get("BREV_CLI", "brev")

    def brev(*args: str, timeout: int = 120):
        subprocess.run([cli, *args], check=True, timeout=timeout)

    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "source.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for name in (*FILES, "scripts/cloud/rtx_job.py"):
                bundle.add(ROOT / name, arcname=name, recursive=False)
        brev("exec", instance, f"mkdir -m 700 {remote}")
        brev("copy", str(archive), f"{instance}:{remote}/source.tar.gz")
    try:
        brev(
            "exec",
            instance,
            f"cd {remote} && tar -xzf source.tar.gz && "
            f"ACCEPT_EULA=Y python3 scripts/cloud/rtx_job.py --out results --timeout {seconds}",
            timeout=seconds + 180,
        )
    finally:
        # Preserve partial logs on failure. Leave the remote copy for recovery.
        brev("copy", f"{instance}:{remote}/results", str(out / "results"))
    captures = list((out / "results").glob("*/metrics.json"))
    if len(captures) != 1:
        raise RuntimeError("Expected exactly one downloaded trial")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, "-m", "isaacx.perception.acceptance", str(captures[0].parent)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=False,
        timeout=60,
    )
    (out / "local-verification.json").write_text(result.stdout, encoding="utf-8")
    result.check_returncode()
    local = json.loads(result.stdout)
    if local["success"] is not True:
        raise RuntimeError("Local replay failed")
    print(result.stdout)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instance")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--timeout", type=int, default=1800)
    args = cli.parse_args()
    trial(args.instance, args.out.resolve(), args.timeout)
