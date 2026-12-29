import json
import runpy
from pathlib import Path

import pytest

export = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "workcell_report.py")
)["export"]


def test_archive_matches_replay_sequence(tmp_path: Path):
    (tmp_path / "summary.json").write_text(json.dumps({"q": {"0": [0.5]}}))
    trial = tmp_path / "0"
    (trial / "dataset").mkdir(parents=True)
    (trial / "trial.json").write_text(
        json.dumps({"tracks": [[]], "motion": [{"stage": "</script>"}]})
    )
    (trial / "dataset" / "00.jpg").write_bytes(b"scan")
    out = tmp_path / "viewer.html"
    with pytest.raises(FileNotFoundError):
        export(tmp_path, out)
    (trial / "000.jpg").write_bytes(b"motion")
    export(tmp_path, out)
    html = out.read_text(encoding="utf-8")
    payload = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    assert payload["trials"][0]["images"] == ["c2Nhbg==", "bW90aW9u"]
    assert payload["trials"][0]["motion"][0]["stage"] == "</script>"
