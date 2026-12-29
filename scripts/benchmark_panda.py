"""Run the ten-case Panda regression matrix and preserve each trial's evidence."""

import argparse
import csv
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panda", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    failed = 0
    fields = ["position_error_mm", "yaw_error_deg", "placement_error_mm"]
    with (args.out / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["angle_deg", "offset_m", *fields, "success"])
        for angle, offset in product(range(-40, 41, 20), (-0.025, 0.025)):
            trial = args.out / f"{angle}_{offset}"
            metrics = trial / "metrics.json"
            metrics.unlink(missing_ok=True)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("panda_pick.py")),
                    str(args.panda),
                    "--angle",
                    str(angle),
                    "--offset",
                    str(offset),
                    "--out",
                    str(trial),
                ],
                check=False,
            )
            data = json.loads(metrics.read_text()) if metrics.exists() else {}
            passed = proc.returncode == 0 and data.get("success") is True
            writer.writerow([angle, offset, *(data.get(k) for k in fields), passed])
            failed += int(not passed)
            stream.flush()
    print(f"{10 - failed}/10 trials passed")
    sys.exit(int(failed > 0))
