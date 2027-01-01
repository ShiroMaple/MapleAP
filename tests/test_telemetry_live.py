"""All tests are offline, including simulations of a failed observer and actuator."""
import asyncio
import json
from threading import Event
from time import monotonic, sleep, time
from unittest.mock import Mock

import pytest

from src.telemetry import storage
from src.telemetry.model import EVENT_LIMIT, RunModel
from src.telemetry.reader import Monitor
from src.telemetry.runtime import Observation, observe_run


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.delenv("MAPLEAP_TELEMETRY", raising=False)
    return Monitor()


def simulate(**fields):
    return RunModel(run_id="a" * 32, console_id="c" * 32, segment_id=1,
                    started=0., profile="mscw_classic", mode="patrol", **fields)


def eventually(predicate, seconds=3):
    cutoff = monotonic() + seconds
    while not predicate():
        if monotonic() > cutoff:
            pytest.fail("No observation available")
        sleep(.01)


def test_live_before_close_and_frozen_receipts(local, tmp_path, monkeypatch):
    monkeypatch.setenv("MAPLEAP_CONSOLE_ID", "b"*32)
    monkeypatch.setenv("MAPLEAP_SEGMENT_ID", "2")
    with observe_run(profile="mscw_classic", mode="patrol", execute=True) as writer:
        writer.event("running")
        writer.capture()
        row = dict(frame=105, time=monotonic()-.281, hp=49.1, action="pause", supply="potion_hp",
                   reason="late_scan", decision_ms=281., position=[100, 200], sent="superseded",
                   timing={"wait_ms": 100.68, "backend": "PrintWindow"}, character="private-123")
        writer.decision(row)
        row["sent"] = "supply_discarded"
        writer.execution(row)
        row["sent"] = "potion_hp"
        row["position"][1] = 999
        row["timing"]["wait_ms"] = 0
        eventually(lambda: bool(local.get_status().get("execution")))
        status = local.get_status()
        assert status["status"] == "running" and status["run_id"] == writer.run_id
        assert status["console_id"] == "b"*32 and status["segment_id"] == 2
        assert status["decision"]["position"] == [100, 200]
        assert status["execution"]["sent"] == "supply_discarded" and "sent" not in status["decision"]
        summary = local.get_metrics(window_sec=10)["window"]
        assert summary["decisions"] == summary["captures"] == summary["hp_discarded"] == 1
        assert summary["stages"]["wait_ms"]["p95"] == 100.68
        assert summary["hp_sent"] == 0
        events = asyncio.run(local.wait_events(writer.run_id, timeout_sec=0))
        assert [e["kind"] for e in events["events"]][-2:] == ["late_scan", "supply_discarded"]
        assert local.explain_event(writer.run_id, events["next_seq"])["event"]["hp"] == 49.1
        assert asyncio.run(local.wait_events(writer.run_id, events["next_seq"], .01))["timed_out"]
        writer.finish("stale_result", stop_timing={"frame": 338, "timing": {"check_age_ms": 359}})
        writer.event("running")
        writer.capture()
    status = local.get_status()
    assert status["status"] == "stopped" and status["reason"] == "stale_result"
    assert not status["readings_current"]
    terminal = local.explain_event(writer.run_id, status["seq"])["event"]
    assert terminal["frame"] == 338 and "hp" not in terminal and "action" not in terminal
    assert terminal["timing"]["check_age_ms"] == 359
    assert local.get_metrics()["total"]["decisions"] == 1
    assert "private-123" not in next(tmp_path.glob("*.json")).read_text("utf8")


def test_alert_while_waiting_independent_consumers(local):
    async def run():
        with observe_run(profile="mscw_modern", mode="manual", execute=False) as writer:
            writer.event("running")
            writer.sample(dict(frame=1, hp=65))
            writer.event("manual", focused=False)
            await asyncio.to_thread(eventually, lambda: local.get_status().get("focused") is False)
            assert not local.get_status()["readings_current"]
            after = local.get_status()["seq"]
            waits = [asyncio.create_task(local.wait_events(writer.run_id, after, 3)) for _ in range(2)]
            await asyncio.sleep(.02)
            writer.event("macro_feedback", status="safety", reason="health_low")
            batches = await asyncio.gather(*waits)
            assert batches[0] == batches[1]
            assert batches[0]["events"][0]["reason"] == "health_low"
            writer.finish("health")
    asyncio.run(run())


def test_broken_writer_or_overload_cannot_hold_up_stop(local, monkeypatch):
    entered, release = Event(), Event()
    original = storage.write

    def stuck(*args):
        entered.set()
        assert release.wait(5)
        original(*args)

    monkeypatch.setattr(storage, "write", stuck)
    with Observation(profile="classic_cn", mode="classic", execute=False, capacity=2) as writer:
        assert entered.wait(2)
        for _ in range(30):
            writer.capture()
        writer.finish("global_stop")
        assert writer.dropped >= 28
        release.set()
    eventually(lambda: local.get_status()["status"] == "stopped")
    assert local.get_status()["reason"] == "global_stop"
    assert local.get_metrics()["dropped"] == writer.dropped
    monkeypatch.setattr(storage, "write", Mock(side_effect=PermissionError))
    with observe_run(profile="mscw_classic", mode="patrol", execute=False) as broken:
        broken.event("running")
        broken.finish("deadline")
    assert not broken._thread.is_alive() and broken.retries > 0
    assert local.get_status(broken.run_id)["status"] == "not_found"


def test_disconnect_freshness_ambiguous_and_reconnect(tmp_path):
    now = [time()]
    reader = Monitor(tmp_path, clock=lambda: now[0])
    assert reader.get_status()["status"] == "idle"
    m = simulate(execute=False)
    m.accept("running", 1.)
    m.accept("execution", 2., {"sent": "attack", "frame": 5})
    m.accept("decision", 1.99, {"sent": "superseded", "frame": 5, "hp": 50.})
    data = m.snapshot(2., now[0])
    storage.write(tmp_path, data)
    assert reader.get_status()["readings_current"]
    assert reader.get_metrics()["window"]["dry_attack"] == 1
    assert reader.get_metrics()["window"]["attack_sent"] == 0
    storage.write(tmp_path, dict(data, run_id="b"*32))
    assert reader.get_status()["status"] == "select_run"
    now[0] += 3
    stale = reader.get_status("a"*32)
    assert stale["status"] == "stale" and not stale["readings_current"]
    now[0] += 10
    report = asyncio.run(reader.wait_events("a"*32, stale["seq"], timeout_sec=30))
    assert report["status"] == "disconnected" and report["events"] == []
    storage.write(tmp_path, m.snapshot(2., now[0]))
    assert reader.get_status()["run_id"] == "a"*32
    assert reader.get_status()["status"] == "running"


@pytest.mark.parametrize("stopped", [True, False])
@pytest.mark.parametrize("late_flush", [True, False])
def test_handoff_never_resurrects_the_previous_active_segment(tmp_path, stopped, late_flush):
    now = time()
    monitor = Monitor(tmp_path, clock=lambda: now)
    first = simulate(execute=True)
    first.accept("running", 1.)
    first.accept("decision", 1.5, {"hp": 85., "frame": 1})
    previous = first.snapshot(1.51, now-.3)
    second = RunModel(run_id="b"*32, console_id=previous["console_id"], segment_id=4,
                      started=0., profile="mscw_classic", mode="manual", execute=True)
    second.accept("running", 1.)
    if stopped:
        second.accept("stopped", 1.1, {"reason": "finished"})
    current = second.snapshot(1.1, now)
    for record in ([current, previous] if late_flush else [previous, current]):
        storage.write(tmp_path, record)
    status = monitor.get_status()
    assert status["run_id"] == current["run_id"] and status["segment_id"] == 4
    assert status["status"] == ("stopped" if stopped else "running")
    assert not status["readings_current"] and status["hp"] is None
    assert monitor.get_metrics()["run_id"] == current["run_id"]
    assert monitor.get_status(previous["run_id"])["hp"] == 85.
    idle = Monitor(tmp_path, clock=lambda: now+90)
    assert idle.get_status()["run_id"] == current["run_id"]
    assert idle.get_status()["status"] == ("stopped" if stopped else "disconnected")
    storage.write(tmp_path, dict(previous, run_id="d"*32, console_id="e"*32))
    cross = monitor.get_status()
    if stopped:
        assert cross["run_id"] == "d"*32
    else:
        assert cross["status"] == "select_run"
        assert {r["run_id"] for r in cross["runs"]} == {"d"*32, "b"*32}


def test_stopping_freezes_capture_and_execution_windows_during_archiving():
    m = simulate(execute=True)
    m.accept("running", 1., {"hp_pct": 50})
    m.accept("capture", 9.)
    m.accept("decision", 9.1, {"frame": 1, "time": 9., "hp": 42, "supply": "potion_hp"})
    m.accept("execution", 9.2, {"frame": 1, "sent": "potion_hp", "press_time": 9.18})
    m.accept("stopping", 10., {"reason": "global_stop"})
    before = m.snapshot(10., time())
    m.accept("capture", 11.)
    m.accept("decision", 11.2, {"time": 11., "frame": 2, "hp": 60})
    m.accept("execution", 11.3, {"frame": 2, "sent": "attack"})
    m.accept("running", 12.)
    m.stop("global_stop", 26.)
    after = m.snapshot(40., time())
    assert before["metrics"] == after["metrics"]
    assert before["total"] == after["total"]
    assert after["total"]["coverage_sec"] == 9.
    assert after["last"]["decision"]["frame"] == 1
    assert after["state"] == "stopped" and after["elapsed_sec"] == 40.
    window = after["metrics"]["10"]
    assert window["hp_sent"] == window["effectiveness"]["hp"]["sent"] == 1


def test_retention_and_multiple_readers(local, tmp_path):
    m = simulate(execute=False)
    for tick in range(EVENT_LIMIT + 5):
        m.accept("await_fresh", tick, dict(frame=tick))
    storage.write(tmp_path, m.snapshot(100., time()))
    batch = asyncio.run(local.wait_events("a"*32, 0, 0, limit=3))
    assert batch["gap"] == 6 and batch["more"]
    assert batch["next_seq"] == 9 and len(batch["events"]) == 3
    assert local.explain_event("a"*32, 1)["status"] == "event_expired"
    assert asyncio.run(local.wait_events("a"*32, 999, 0))["status"] == "invalid_cursor"


def test_no_paths_text_or_foreign_fields_survive(local, tmp_path):
    secret = "SecretCharacterSelected"
    model = simulate(execute=False)
    model.accept("decision", 1., dict(frame=1, hp=float("nan"), reason=secret, action=secret,
                                      position=[False, secret], target_species=secret, stock=secret,
                                      timing={secret: 12, "wait_ms": 45}))
    snapshot = model.snapshot(1., time())
    assert secret not in json.dumps(snapshot)
    snapshot["last"]["decision"]["reason"] = secret
    snapshot["version"] = secret
    snapshot["events"][0]["kind"] = secret
    snapshot["metrics"]["10"]["stages"][secret] = {secret: secret}
    storage.write(tmp_path, snapshot)
    for obj in (local.get_status(), local.get_metrics(window_sec=10), local.explain_event("a"*32, 1)):
        assert secret not in json.dumps(obj)
    assert local.get_status("../private") == {"status": "not_found"}
    assert local.get_status("c"*32) == {"status": "not_found"}
    assert local.get_metrics(window_sec=4) == {"status": "invalid_window"}
    (tmp_path / ("f"*32 + ".json")).write_bytes(b"{" * 10000)
    assert local.get_status("f"*32) == {"status": "not_found"}


def test_telemetry_off_writes_nothing(local, monkeypatch):
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "0")
    with observe_run(profile="mscw_classic", mode="patrol", execute=False) as writer:
        writer.event("running")
        writer.capture()
    assert writer.run_id is None and local.get_status()["status"] == "idle"


def test_slow_reader_holds_a_consistent_copy_and_never_locks_out_stop(local, tmp_path):
    m = simulate(execute=False)
    storage.write(tmp_path, m.snapshot(0., time()))
    with (tmp_path / ("a"*32 + ".json")).open("rb") as first:
        m.accept("running", .2)
        storage.write(tmp_path, m.snapshot(.25, time()))
        assert local.get_status()["status"] == "running"
        for frame in range(1, 5):
            at = .25 + frame * .1
            m.accept("decision", at, {"frame": frame, "hp": 92. - frame})
            storage.write(tmp_path, m.snapshot(at, time()))
            assert local.get_status()["hp"] == 92. - frame
        m.stop("health", 1.)
        storage.write(tmp_path, m.snapshot(1., time()))
        assert local.get_status()["reason"] == "health"
        assert json.loads(first.read())["state"] == "starting"


def test_tied_slot_timestamps_and_locked_files(local, tmp_path, monkeypatch):
    m = simulate(execute=False)
    first = tmp_path / ("a"*32 + ".json")
    original = storage.os.replace
    locked = set()

    def replace(source, target):
        if target in locked:
            raise PermissionError
        original(source, target)

    monkeypatch.setattr(storage.os, "replace", replace)
    monkeypatch.setattr(storage, "_timestamp", lambda path: 7 if path.exists() else -1)
    storage.write(tmp_path, m.snapshot(.1, time()))
    m.accept("running", .2)
    for at in (.25, .5, .75):
        storage.write(tmp_path, m.snapshot(at, time()))
        assert local.get_status()["elapsed_sec"] == at
    locked.add(first)
    for at in (1., 1.25, 1.5):
        storage.write(tmp_path, m.snapshot(at, time()))
        assert local.get_status()["elapsed_sec"] == at
    locked.add(tmp_path / ("a"*32 + ".b.json"))
    with pytest.raises(PermissionError):
        storage.write(tmp_path, m.snapshot(1.75, time()))
    assert not list(tmp_path.glob(".writing-*"))
    assert local.get_status()["elapsed_sec"] == 1.5
    m.stop("health", 2.)
    storage.write(tmp_path, m.snapshot(2., time()))
    assert local.get_status()["status"] == "stopped"


def test_wait_status_does_not_inherit_last_hp_or_end_run():
    from src.telemetry.reader import _status
    model = simulate(execute=True)
    model.accept("running", 1.)
    model.accept("decision", 2., dict(frame=1, hp=75., action="attack", time=2.))
    model.accept("waiting", 3., dict(reason="patrol_bounds_off_layer"))
    status = _status(model.snapshot(4., 10.), 10.)
    assert status["status"] == "waiting"
    assert status["reason"] == "patrol_bounds_off_layer"
    assert not status["readings_current"] and status["hp"] is None
    model.accept("resumed", 5., dict(reason="patrol_bounds_off_layer"))
    live = _status(model.snapshot(5., 11.), 11.)
    assert live["status"] == "running" and live["reason"] is None
    assert not live["readings_current"] and live["run_id"] == status["run_id"]
    model.accept("stopping", 6., dict(reason="global_stop"))
    model.accept("resumed", 7.)
    assert model.state == "stopping"
