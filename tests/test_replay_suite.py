"""Batch playback must keep different client assets and histories isolated."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.replay import suite
from tools.replay_patrol import main


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return path


def _manifest(root):
    private = root / "local private root"
    private.mkdir()
    case = {"id": "洞穴", "directory": private.name, "samples_root": ".", "limit": 10}
    other = {"id": "tail", "directory": ".", "published_only": True}
    return _write(root / "cases.json", {"format": 1, "cases": [case, other]})


def _report(**fields):
    report = dict(format=1, kind="pixels", profile="mscw_classic", execute=False, mode="patrol",
                  frames=1, stop=None, source="tail", cadence="saved",
                  performance={"decision_work_ms": {"n": 1, "p95": 12}},
                  recording_id="a"*64, calibration_id="b"*64,
                  rows=[{"frame": 5, "action": "pause", "hp": 40}])
    return dict(report, **fields)


def test_batch_isolated_processes_no_overwrite_and_strict_difference(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path)
    calls = []
    overrides = {}

    def fake(command, **kwargs):
        assert command[:4] == [sys.executable, "-m", "tools.replay_patrol", "pixels"]
        assert not kwargs.get("shell") and kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["check"] and kwargs["cwd"] == Path(__file__).resolve().parents[1]
        assert command[-2] == "--out"
        calls.append(command[4:-2])
        if "--published-only" in command:
            _write(Path(command[-1]), _report(cadence="published", **overrides))
        else:
            _write(Path(command[-1]), _report())

    monkeypatch.setattr(suite.subprocess, "run", fake)
    create = ["suite", str(manifest), "--out"]
    baseline = tmp_path / "baseline"
    assert main([*create, str(baseline)]) == 0
    assert calls == [[str((tmp_path / "local private root").resolve()), "--samples-root",
                      str(tmp_path.resolve()), "--limit", "10"], [str(tmp_path.resolve()), "--published-only"]]
    assert "local private root" not in (baseline / "suite.json").read_text("utf8")
    assert main([*create, str(baseline)]) == 2
    assert len(calls) == 2
    compare = ["--baseline", str(baseline)]
    overrides["performance"] = {"decision_work_ms": {"n": 1, "p95": 90}}
    assert main([*create, str(tmp_path / "run"), *compare]) == 0
    overrides["rows"] = [{"frame": 5, "action": "wait", "hp": 40}]
    changed = tmp_path / "changed"
    assert main([*create, str(changed), *compare]) == 1
    index = json.loads((changed / "suite.json").read_bytes())
    assert index["changed"] == 1 and index["failed"] == 0
    assert index["cases"][1]["comparison"]["first_changes"] == [5]
    overrides["recording_id"] = "c"*64
    assert main([*create, str(tmp_path / "different_input"), *compare]) == 2
    count = len(calls)
    (baseline / "case-tail.json").write_text("{}", "utf8")
    assert main([*create, str(tmp_path / "modified"), *compare]) == 2
    assert len(calls) == count


def test_failed_case_keeps_remaining_diagnostics_and_prevents_partial_baseline(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path)

    def fake(args, target):
        if "--limit" in args:
            raise subprocess.CalledProcessError(2, "private path")
        _write(target, _report(cadence="published"))

    monkeypatch.setattr(suite, "_recompute", fake)
    out = tmp_path / "incomplete"
    assert main(["suite", str(manifest), "--out", str(out)]) == 2
    index = json.loads((out / "suite.json").read_bytes())
    assert index["failed"] == 1 and [t["status"] for t in index["cases"]] == ["failed", "recorded"]
    assert "private" not in json.dumps(index)
    with pytest.raises(ValueError, match="Incomplete"):
        suite.run_suite(manifest, tmp_path / "other", baseline=out)


@pytest.mark.parametrize("bad", [
    {"id": "Tail"}, {"id": "../bad"}, {"limit": True}, {"limit": 0},
    {"published_only": "no"}, {"args": ["--execute"]}, {"samples_root": []},
    {"directory": "cases.json"}, {"directory": "missing"},
])
def test_validation_precedes_any_child_or_output(tmp_path, bad, monkeypatch):
    manifest = _manifest(tmp_path)
    fields = json.loads(manifest.read_bytes())
    fields["cases"][0].update(bad)
    _write(manifest, fields)
    monkeypatch.setattr(suite, "_recompute", lambda *_: pytest.fail("Unexpected child"))
    output = tmp_path / "unused"
    assert main(["suite", str(manifest), "--out", str(output)]) == 2
    assert not output.exists()
