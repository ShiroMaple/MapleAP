"""Desktop preflight diagnostics. Only a stub process and an isolated observation directory."""
import json
import time

import pytest

from src.gui.patrol_transport import PatrolTransport
from src.gui.qt_compat import QtCore
from src.telemetry import startup, storage
from src.telemetry.model import RunModel
from src.telemetry.reader import Monitor
from src.telemetry.schema import TOKENS
from tests.test_patrol_transport import _FakeProcess


@pytest.fixture
def attempt(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "1")
    tx = PatrolTransport()
    tx.observation_profile = "classic_cn"
    monkeypatch.setattr(tx, "_create_process", lambda: _FakeProcess(tx))
    created = []
    publish = startup.publish

    def observe(**kw):
        thread = publish(**kw)
        if thread is not None:
            created.append(thread)
        return thread

    monkeypatch.setattr(startup, "publish", observe)

    def read():
        for thread in created:
            thread.join(5)
            assert not thread.is_alive()
        return Monitor(tmp_path).get_status()

    return tx, read


def _finish(tx, code=1, packet=None):
    proc = tx._process
    if packet:
        proc.stdout_queue.extend(json.dumps(packet, ensure_ascii=False).encode() + b"\n")
    proc.finished.emit(code, QtCore.QProcess.ExitStatus.NormalExit)
    assert not tx.busy


def test_classified_failed_entry_and_worker_are_ordered_and_private(attempt, tmp_path):
    assert not {t for pair in startup._CODES.values() for t in pair} - TOKENS
    tx, read = attempt
    tx.entry_failure("manual", True, "未读到国服职业或角色名，private-test-value", ("starting", "startup_error"))
    first = read()
    assert first["status"] == "stopped" and first["mode"] == "manual" and first["execute"] is True
    assert first["reason"] == "startup_failed" and first["terminal"]["phase"] == "nameplate"
    assert first["terminal"]["status"] == "player_missing"
    assert not first["readings_current"] and not any(first[k] for k in ("decision", "execution", "sample", "hp"))
    tx.start(["--classic-patrol", "--read-only", "--identity", "private-test-value"])
    _finish(tx, packet={"kind": "error", "message": "没有读到唯一的国服黄点和地图标题，请检查小地图。private-test-value"})
    current = read()
    assert current["segment_id"] > first["segment_id"] and current["console_id"] == first["console_id"]
    assert not current["execute"] and current["mode"] == "patrol"
    assert current["reason"] == "startup_failed" and current["terminal"]["phase"] == "minimap"
    detail = Monitor(tmp_path).explain_event(current["run_id"], current["seq"])
    assert detail["event"]["status"] == "marker_missing"
    assert all("private-test-value" not in p.read_text(encoding="utf-8") for p in tmp_path.glob("*.json"))


@pytest.mark.parametrize("case", ["cancel", "annotate", "edit", "runtime", "disabled", "success", "no_profile"])
def test_no_false_launch_record(attempt, monkeypatch, case):
    tx, read = attempt
    args = ["--classic-patrol", "--execute"]
    if case in ("annotate", "edit"):
        args.append("--annotate-only" if case == "annotate" else "--edit")
    if case == "no_profile":
        tx.observation_profile = ""
    if case == "disabled":
        monkeypatch.setenv("MAPLEAP_TELEMETRY", "0")
    tx.start(args)
    if case == "cancel":
        assert tx.request("global_stop")
    if case == "runtime":
        tx._process.stdout_queue.extend(b'{"kind":"classic_ready"}\n')
    _finish(tx, 0 if case == "success" else 1, {"kind": "error", "message": "test"})
    assert read() == {"status": "idle"}


def test_worker_snapshot_wins_even_when_stdout_only_has_error(attempt, tmp_path):
    tx, read = attempt
    tx.observation_profile = "mscw_classic"
    tx.start(["--manual-assist", "--execute"])
    model = RunModel(run_id="e"*32, console_id=tx._console_id, segment_id=tx._session_id,
                     profile=tx.observation_profile, mode="manual", execute=True, started=0)
    model.stop("health_low", 1, dict(status="health_low", hp=7))
    storage.write(tmp_path, model.snapshot(1, time.time()))
    _finish(tx, packet={"kind": "error", "message": "other error"})
    assert read()["reason"] == "health_low"
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_failed_process_start_and_bad_observer_path_are_nonfatal(attempt, tmp_path, monkeypatch):
    tx, read = attempt
    tx.observation_profile = "mscw_modern"
    tx.start(["--read-only", "--stationary"])
    tx._process.errorOccurred.emit(QtCore.QProcess.ProcessError.FailedToStart)
    state = read()
    assert not tx.busy and state["terminal"]["status"] == "worker_error" and state["mode"] == "stationary"
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", "not-an-absolute-path")
    tx.start(["--read-only", "--stationary"])
    _finish(tx)
    assert read()["run_id"] == state["run_id"]
