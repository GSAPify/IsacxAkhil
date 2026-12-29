"""Pack the recorded trials into an offline, self-contained browser replay."""

import argparse
import base64
import json
from pathlib import Path


def export(folder: Path, destination: Path):
    summary = json.loads((folder / "summary.json").read_text())
    trials = []
    for i in range(len(summary["q"])):
        root = folder / str(i)
        trial = json.loads((root / "trial.json").read_text())
        paths = [root / "dataset" / f"{j:02}.jpg" for j in range(len(trial["tracks"]))]
        paths.extend(root / f"{j:03}.jpg" for j in range(len(trial["motion"])))
        trial["images"] = [base64.b64encode(p.read_bytes()).decode("ascii") for p in paths]
        trials.append(trial)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(dict(summary=summary, trials=trials), allow_nan=False).replace(
        "<", "\\u003c"
    )
    destination.write_text(template.replace("__WORKCELL_DATA__", payload), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    export(args.folder, args.destination)
