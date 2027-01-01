"""Offline lifecycle and frame provenance checks for CN and manual observers."""
import asyncio
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from src.core.config import config
from src.decision.patrol_bounds import Bounds
from src.telemetry import runtime
from src.telemetry.reader import Monitor
from src.vision.player_identity import PlayerIdentity
from tests.test_classic_actuator import FakeClock
from tests.test_classic_patrol import _make_cn_client
from tests.test_patrol_assist import _FakeHarness, _FakeObserver, _base_argv
from tools import classic_session as cn, patrol_assist as manual


@pytest.fixture
def monitor(monkeypatch):
    sink = Mock(spec=("capture", "sample", "decision", "execution", "event", "finish", "start"))
    sink.start.return_value = nullcontext(sink)
    monkeypatch.setattr(runtime, "observe_run", sink.start)
    return sink


@pytest.mark.parametrize("execute", [True, False])
def test_classic_publishes_every_frame_and_preserves_capture_stamp(monkeypatch, tmp_path, monitor, execute):
    profile = config.profile_data("classic_cn")
    sample = _make_cn_client(profile)
    frames = iter([sample, sample, sample, _make_cn_client(profile, hp_ratio=.50), None])
    who = PlayerIdentity("海盗", "SecretName", "pirate")
    clock = FakeClock()
    cap = SimpleNamespace(capture_timing={"backend": "MSS", "title": "private"})
    obs = _FakeObserver()
    actuator = SimpleNamespace(stop_reason=None, stop_detail=None, diagnostics={}, walk_valid_until=None)

    def grab():
        cap.request_started_at = clock.advance(.011)
        clock.advance(.023)
        return next(frames)

    def step(frame, stamp, action, hp, mp):
        assert stamp == cap.request_started_at
        if action == "potion_hp":
            actuator.last_tap = (stamp, action, clock() + .003)
        clock.advance(.009)
        return (action if execute else "dry_" + action), None

    cap.grab_frame = grab
    actuator.step = step
    actuator.close = Mock()
    monitor.finish.side_effect = lambda _: actuator.close.assert_called_once()
    monkeypatch.setattr(cn, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))
    monkeypatch.setattr(cn, "_open_source", lambda *_: (cap, sample))
    monkeypatch.setattr(cn, "identify_player", lambda *_: who)
    monkeypatch.setattr(cn, "get_runtime_root", lambda: tmp_path)
    monkeypatch.setattr(cn, "load_bounds", lambda *_: Bounds(32, 120, 60, 1, 46, 102, 3))
    monkeypatch.setattr(cn, "ClassicActuator", lambda *_a, **_kw: actuator)
    cn.run_classic(["--execute" if execute else "--read-only", "--window", "21", "--pid", "17",
                    "--identity", cn.identity_key(who), "--seconds", "0", "--hp-key", "insert",
                    "--hp-pct", "60"], observer=obs)
    monitor.start.assert_called_once_with(profile=profile["profile_name"], mode="patrol", execute=execute)
    monitor.finish.assert_called_once_with("capture")
    monitor.event.assert_any_call("running", hp_pct=60, mp_pct=None)
    summary = json.loads(next(tmp_path.rglob("summary.json")).read_text("utf8"))
    assert summary["hp_pct"] == 60 and summary["mp_pct"] is None
    rows = [json.loads(line) for line in next(tmp_path.rglob("trial.jsonl")).read_text("utf8").splitlines()]
    assert len(obs.decisions) < len(rows) == monitor.capture.call_count == 4
    assert len(rows) == monitor.decision.call_count == monitor.execution.call_count
    for row, plan, result in zip(rows, monitor.decision.call_args_list, monitor.execution.call_args_list):
        sent, intent = result.args[0], plan.args[0]
        assert intent["frame"] == row["frame"] == sent["frame"]
        assert intent["action"] == row["action"] and "sent" not in intent
        assert "position" not in intent and intent["minimap"] == row["xy"]
        assert sent["sent"] == row["sent"]
        assert sent["execute_at"] - intent["time"] == pytest.approx(.023)
        assert sent["execute_done"] - sent["execute_at"] == pytest.approx(.009)
        assert intent["decision_ms"] == intent["timing"]["capture_ms"] == 23
        assert intent["timing"]["lookup_ms"] == 11 and intent["timing"]["backend"] == "MSS"
        assert sent["timing"]["dispatch_ms"] == 0 and sent["timing"]["apply_ms"] == 9
    assert intent["supply"] == "potion_hp"
    assert sent["sent"] == ("potion_hp" if execute else "dry_potion_hp")
    if execute:
        assert row["press_time"] - row["decided"] == pytest.approx(.003)
        assert sent["press_time"] - sent["execute_at"] == pytest.approx(.003)
        assert row["frame_time"] < row["press_time"] < row["execute_done"]
    else:
        assert "press_time" not in row and sent.get("press_time") is None
    assert "SecretName" not in str(monitor.mock_calls) and "private" not in str(monitor.mock_calls)


def test_editor_never_opens_an_observation(monkeypatch, monitor):
    sample = _make_cn_client(config.profile_data("classic_cn"))
    monkeypatch.setattr(cn, "_open_source", lambda *_: (None, sample))
    monkeypatch.setattr(cn, "identify_player", lambda *_: PlayerIdentity("海盗", "Test", "pirate"))
    monkeypatch.setattr(cn, "edit_bounds", lambda *_a, **_kw: Bounds(32, 120, 60, 1, 46, 102, 3))
    cn.run_classic(["--edit", "--image", "mock.png"], observer=_FakeObserver())
    monitor.start.assert_not_called()


def test_classic_supply_only_frame_is_not_position_loss(monkeypatch, tmp_path):
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "1")
    cap = SimpleNamespace(capture_timing={"backend": "MSS"})
    with runtime.observe_run(profile="classic_cn", mode="classic", execute=False) as sink:
        sink.event("running")
        for i, (action, mobs, player) in enumerate((
            ("attack", 1, [220, 220]), ("potion_hp", None, None), ("left", 1, None)
        ), 1):
            timing = dict(gap_ms=None, prior_walk_age_ms=None, lookup_ms=1., capture_ms=2.,
                          route_ms=2., decision_ms=4., frame_age_ms=8., actuator_ms=1.)
            row = dict(frame=i, hp=50., mp=80., action=action, reason="direct", xy=[70, 60],
                       player=player, detected=mobs, target={"species": "private"} if player else None,
                       sent="dry_" + action, timing=timing)
            at = cn.time.monotonic()
            sink.capture()
            cn._observe_step(sink, row, cap, at-.009, at-.007, at-.001, at)
        sink.finish("completed")

    reader = Monitor(tmp_path)
    total = reader.get_metrics(sink.run_id)["total"]
    assert total["hp_sent"] == total["attack_sent"] == 0
    assert total["dry_potion_hp"] == total["dry_attack"] == 1
    events = asyncio.run(reader.wait_events(sink.run_id, timeout_sec=0))["events"]
    assert [e["frame"] for e in events if e["kind"] == "position_lost"] == [3]
    assert "private" not in str(events)


def test_manual_reports_all_valid_frames_without_fake_decisions(monkeypatch, monitor):
    harness = _FakeHarness(monkeypatch, forbid_input_import=True)
    obs = _FakeObserver()
    monkeypatch.setattr(manual, "monotonic", FakeClock())

    def grab(n):
        if n == 4:
            obs.set_stop("global_stop")
        return np.zeros(harness.frame_shape, np.uint8)

    harness.grab_hook = grab
    argv = _base_argv("--jump-macros", mode="--read-only")
    manual.run_manual(argv, observer=obs)
    monitor.start.assert_called_once_with(profile=argv[1], mode="manual", execute=False)
    monitor.finish.assert_called_once_with("global_stop")
    assert harness.grab_count == monitor.capture.call_count == 4
    assert len(obs.decisions) == 1  # preview is throttled, telemetry is not
    samples = [arg.args[0] for arg in monitor.sample.call_args_list]
    assert [row["frame"] for row in samples] == [1, 2, 3]
    assert all(row["hp"] == harness.hp and row["mp"] == harness.mp for row in samples)
    assert not monitor.decision.called and not monitor.execution.called and not harness.keys.calls
    assert monitor.event.call_args_list.count(call("manual", focused=True)) == 1
    assert "assassin_main" not in str(monitor.mock_calls)


def test_manual_focus_changes_reach_the_independent_reader(monkeypatch, tmp_path):
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "1")
    harness = _FakeHarness(monkeypatch, focused=False, forbid_input_import=True)

    class Observer(_FakeObserver):
        def event(self, kind, **payload):
            super().event(kind, **payload)
            if kind == "manual":
                if payload["focused"]:
                    self.set_stop("global_stop")
                else:
                    harness.focused = True

    manual.run_manual(_base_argv(mode="--read-only"), observer=Observer())
    reader = Monitor(tmp_path)
    status = reader.get_status()
    assert status["reason"] == "global_stop" and status["mode"] == "manual"
    assert status["sample"]["hp"] == harness.hp
    assert reader.get_metrics()["total"]["effectiveness"]["hp"]["readings"] == 1
    assert status["decision"] is None and status["execution"] is None
    events = asyncio.run(reader.wait_events(status["run_id"], timeout_sec=0))["events"]
    assert [e["focused"] for e in events if e["kind"] == "manual"] == [False, True]
    assert not any(k in str(events) for k in ("expected_pid", "expected_window", "trigger_vks"))


@pytest.mark.parametrize("hp,reason", [(None, "health_unreadable"), (0., "health_low")])
def test_manual_reports_health_stop_and_redacts_bindings(monkeypatch, monitor, hp, reason):
    harness = _FakeHarness(monkeypatch, hp=hp)
    obs = _FakeObserver()
    manual.run_manual(_base_argv("--jump-macros"), observer=obs)
    assert obs.of_kind("macro_feedback")[0].get("triggers")
    assert monitor.sample.call_args.args[0]["hp"] == hp
    assert call("macro_feedback", status="safety", reason=reason) in monitor.event.call_args_list
    assert all(set(event.kwargs) <= {"status", "reason"} for event in monitor.event.call_args_list)
    monitor.finish.assert_called_once_with("health")
    assert harness.keys.calls == [("release_all",)]
