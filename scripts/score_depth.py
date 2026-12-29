"""Evaluate quantized Warp frames, counting rejected estimates as misses."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from isaacx.perception.backproject import Intrinsics
from isaacx.perception.cuboid import angular_error_deg, estimate_cuboid


def score(folder: Path):
    with np.load(folder / "labels.npz") as labels:
        k = Intrinsics(*labels["intrinsics"])
        centers, rotations = labels["centers"], labels["rotations"]
    records = []
    for i, (truth, reference) in enumerate(zip(centers, rotations, strict=True)):
        with Image.open(folder / f"{i:05}.png") as image:
            depth = np.asarray(image, dtype=float) / 1000
        try:
            center, rotation = estimate_cuboid(depth, k)
        except ValueError as exc:
            records.append(dict(frame=i, passed=False, rejected=str(exc)))
            continue
        mm = float(np.linalg.norm(center - truth) * 1000)
        deg = angular_error_deg(rotation, reference)
        records.append(
            dict(
                frame=i,
                passed=mm < 5 and deg < 5,
                error_mm=mm,
                error_deg=deg,
                center=center.tolist(),
                rotation=rotation.tolist(),
            )
        )
    summary = dict(
        frames=len(records),
        passed=sum(r["passed"] for r in records),
        rejected=sum("rejected" in r for r in records),
    )
    (folder / "scores.json").write_text(json.dumps(dict(summary=summary, frames=records), indent=2))
    print(summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    summary = score(args.folder)
    if not summary["frames"] or summary["passed"] < 0.9 * summary["frames"]:
        raise SystemExit("under 90% within 5 mm and 5 degrees")
