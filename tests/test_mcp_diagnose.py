"""On-demand diagnostics read fake snapshots and fixed log markers only."""
import asyncio
import json
import os
import time

import pytest

from src.telemetry import storage
from tools.mapleap_diagnose import collect, export, log_report


def _write(root, text):
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "msap.log").write_text(text, encoding="utf-8")


def test_log_signals_exclude_private_fields_and_keep_time(tmp_path):
    assert log_report(tmp_path) == {"state": "absent"}
    _write(tmp_path, """2026-12-27 22:21:20,213 [INFO] MSAP v0.28.6 on win32
2026-12-27 22:21:21,230 [INFO] 角色 private-test-value
2026-12-27 22:21:22,240 [INFO] 窗口尺寸为 1111×1024，需要 1100×990。
2026-12-27 22:21:23,004 [INFO] 未能核对角色。private-test-value
2026-12-27 22:21:24,009 [INFO] 巡航已停机 · 请检查终端记录（stale_result）
2026-12-27 22:21:25,004 [ERROR] TypeError: private-test-value
  File "G:/private-test-value/src/gui/patrol_window.py", line 75, in private-test-value
  File "G:/private-test-value/identity_name.py", line 99
""")
    data = log_report(tmp_path)
    assert data["version"] == "0.28.6"
    signals = data["signals"]
    assert signals[1]["sizes"] == [[1111, 1024], [1100, 990]]
    assert signals[2]["signals"] == ["identity_unmatched"]
    assert signals[3]["reason"] == "stale_result"
    assert signals[4]["exception"] == "TypeError"
    assert signals[-1]["source"] == "patrol_window.py"
    assert signals[-1]["time"] == "2026-12-27 22:21:25"
    assert "private-test-value" not in str(data) and "identity_name" not in str(data)


def test_no_log_symlink(tmp_path):
    root = tmp_path / "test"
    (root / "logs").mkdir(parents=True)
    _write(tmp_path, "MSAP v1.2.3 on win32")
    try:
        (root / "logs" / "msap.log").symlink_to(tmp_path / "logs/msap.log")
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable")
    assert log_report(root) == {"state": "unsupported"}


def _mcp():
    if not hasattr(pytest.importorskip("mcp"), "Client"):
        pytest.skip("Needs the standalone observer environment")


def test_empty_telemetry_does_not_hide_preflight(tmp_path):
    _mcp()
    _write(tmp_path, "2026-12-27 22:21:20,213 [INFO] 没有读到唯一的国服黄点和地图标题，请检查小地图。")
    data = asyncio.run(collect(tmp_path / "missing", tmp_path))
    assert data["selection"] == {"status": "idle"}
    assert data["runs"] == []
    assert data["log"]["signals"][-1]["signals"] == ["marker_missing"]
    assert not (tmp_path / "missing").exists()


def test_export_keeps_three_runs_and_explicit_terminal_evidence(tmp_path):
    _mcp()
    path = tmp_path / "v1"
    path.mkdir()
    for i in range(1, 6):
        stamp = time.time() - i * 30
        uid = str(i) * 32
        blob = dict(schema=1, run_id=uid, console_id=uid, segment_id=1, version="0.28.6",
                    profile="classic_cn", mode="classic", execute=False, state="stopped", seq=2,
                    reason="stale_result", written_at=stamp, private="private-test-value",
                    events=[dict(seq=1, kind="running", message="private-test-value"),
                            dict(seq=2, kind="stopped", frame=15, reason="stale_result",
                                 timing=dict(check_age_ms=380, private=988))])
        storage.write(path, blob)
        for p in path.glob(uid + "*.json"):
            os.utime(p, (stamp, stamp))
    before = {p: p.stat().st_mtime_ns for p in path.iterdir()}
    report = asyncio.run(collect(path, tmp_path))
    assert [r["status"]["run_id"] for r in report["runs"]] == [str(i)*32 for i in range(1, 4)]
    event = report["runs"][0]["explanation"]["event"]
    assert event["frame"] == 15 and event["timing"] == {"check_age_ms": 380}
    raw = export(report, tmp_path).read_text(encoding="utf8")
    assert "private-test-value" not in raw and json.loads(raw) == report
    assert before == {p: p.stat().st_mtime_ns for p in path.iterdir()}
