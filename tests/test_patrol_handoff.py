"""Offline boundaries between the real V15 executors, desktop worker and assist."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.buff_timers import BuffTimers
from src.decision.loadout import resolve
from src.decision.v09 import ROOT
from tests.test_patrol_observer import _RecordingObserver, _patch_trial_env
from tests.test_trial_buffs import tick
from tests.test_v15 import run_pair
from tools import patrol_assist, patrol_worker, trial_v14, trial_v15, trial_v111
from tools.patrol_handoff import AutomaticSession
from tools.patrol_journal import load_trial_rows


IDENTITY = ("mscw_classic", "assassin", "assassin_main", 1, 10)


class Desktop(_RecordingObserver):
    supports_handoff = True
    resume_support = None


def _auto(tmp_path, *extra):
    return ["trial_v15", "--profile", IDENTITY[0], "--job", IDENTITY[1], "--character",
            IDENTITY[2], "--attack-key", "ctrl", "--floor-strategy", "auto",
            "--output", str(tmp_path), "--final-only", *extra]


def _macros(trigger):
    raw = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    cfg = patrol_assist.load_macro_config(raw, *IDENTITY[1:3])
    # A user-selected automatic basic attack must not change the physical macros.
    _, actor, keys = run_pair(resolve(raw, "assassin", attack_key="ctrl"))
    actor.enable_macros(cfg, lambda: trigger[0])
    actor.stopped.wait = lambda dt: setattr(actor.clock, "return_value", actor.clock() + dt)
    return actor, keys


@pytest.mark.parametrize("mode", ["normal", "high"])
def test_physical_jump_on_auto_input_thread_and_shared_recovery(mode):
    trigger = [mode]
    actor, keys = _macros(trigger)
    assert tick(actor, 1.) == "macro_" + mode
    press = actor.latest["attack_press_time"]
    assert actor.latest["jump_press_time"] == 1. < press
    assert actor.last_cast == press
    assert keys.mock_calls == [call.key_down("alt"), call.key_down("a"),
                               call.key_up("a"), call.key_up("alt")]
    assert tick(actor, press + .2) == "macro_cooldown"
    assert keys.key_down.call_count == 2
    trigger[0] = None
    tick(actor, press + .3)
    assert call("ctrl") not in keys.key_down.call_args_list
    trigger[0] = "normal"
    assert tick(actor, press + actor.repeat_sec + .01) == "macro_normal"
    assert keys.key_down.call_args_list[-2:] == [call("alt"), call("a")]


@pytest.mark.parametrize("reason", ["focus", "hotkey", "human_required", "interlock", "paused"])
def test_auto_manual_trigger_interrupted_between_jump_and_throw(reason):
    actor, keys = _macros(["high"])
    actor.stopped.wait = lambda dt: setattr(actor, "guard", lambda: reason)
    assert tick(actor, 1.) == reason
    assert actor.stopped.is_set() and actor.active is None
    assert "attack_press_time" not in actor.latest
    assert keys.mock_calls == [call.key_down("alt"), call.release_all()]
    actor.guard = lambda: None
    assert tick(actor, 3.) == reason
    assert keys.key_down.call_count == 1


def test_physical_trigger_never_replaces_potion_or_spends_expired_authority():
    actor, keys = _macros(["high"])
    assert tick(actor, 1., valid_until=.99) == "phase_end"
    assert not keys.mock_calls
    tick(actor, 2., supply="potion_hp")
    assert call("alt") not in keys.key_down.call_args_list
    assert call("shift") in keys.key_down.call_args_list
    assert actor.apply(actor.latest, 2., 1.) == "health"


def test_resume_is_bound_to_both_job_and_window_and_contains_no_commands():
    timers = BuffTimers({"haste": 300., "booster": 100.})
    timers.sent("haste", 42., .8)
    state = patrol_assist.make_support(*IDENTITY, timers, 40.0)
    flags = _auto("ignored", "--execute", "--unlimited")
    args = [*flags, "--resume-support", json.dumps(state)]
    assert patrol_worker._take_support(args) == state and args == flags
    for bad in (dict(state, pid=True), dict(state, character="other"),
                dict(state, window=0), dict(state, job="stranger"), dict(state, last_cast=float("inf"))):
        with pytest.raises(ValueError):
            patrol_worker._take_support([*flags, "--resume-support", json.dumps(bad)])
    loadout = {"job": {"job": IDENTITY[1]}, "character": {"character": IDENTITY[2]}}
    observer = Desktop()
    observer.resume_support = state
    with pytest.raises(ValueError, match="pid"):
        AutomaticSession(observer, IDENTITY[0], loadout, 1, 11)
    session = AutomaticSession(observer, IDENTITY[0], loadout, 1, 10)
    fresh = SimpleNamespace(timers=BuffTimers({"haste": 300., "booster": 100.}),
                            repeat_sec=.8, ready=0., pending=None)
    session.bind(fresh)
    assert fresh.last_cast == 40. and fresh.ready == 42.8 and fresh.pending is None
    assert fresh.timers.due(43.) == "booster"
    assert session.receipt(fresh, []) == state


def test_unlimited_auto_focus_stop_exports_real_cooldown_and_no_hide(monkeypatch, tmp_path):
    focus = {"ok": True}
    env = _patch_trial_env(monkeypatch, tmp_path, focus_state=focus)
    observer = Desktop()
    output = tmp_path / "auto"
    monkeypatch.setattr(sys, "argv", _auto(output, "--execute", "--jump-macros", "--unlimited"))
    poll = Mock(return_value="high")
    monkeypatch.setattr(patrol_assist, "macro_reader", lambda *_: poll)

    def segment(loop, _frames):
        actor = loop.executor
        assert actor.macro is not None
        at = actor.clock()
        actor.timers.sent("haste", at, .8)
        row = dict(frame=1, time=at, reason="direct", phase="combat", action="attack", hp=90.)
        loop.rows.append(row)
        actor.latest = row
        row["sent"] = actor.apply(row, at, 90.)
        assert row["sent"] == "macro_cooldown"
        focus["ok"] = False
        assert not actor.check() and actor.reason == "focus"

    monkeypatch.setattr(trial_v111.SceneLoop, "run", segment)
    trial_v15.main(observer=observer)
    assert not env.kb.mock_calls and not env.announce.called
    assert observer.events[-2] == ("stopping", {"reason": "focus"})
    kind, final = observer.events[-1]
    assert kind == "final" and final["reason"] == "focus" and not final["hide"]["pressed"]
    assert final["support"]["buffs"]["next_due"]["haste"] > 0
    assert final["support"]["window"] == 1 and final["support"]["pid"] == 10
    assert load_trial_rows(output / "trial.json")[0]["sent"] == "macro_cooldown"
    assert poll.called


def test_focus_lost_in_warmup_hands_off_without_starting_timer(monkeypatch, tmp_path):
    focus = {"ok": True}
    env = _patch_trial_env(monkeypatch, tmp_path, focus_state=focus)
    observer = Desktop()
    monkeypatch.setattr(sys, "argv", _auto(tmp_path / "warmup", "--execute", "--seconds", "30"))
    monkeypatch.setattr(trial_v14.PriorityPlatform, "warmup_frame",
                        lambda *_: focus.update(ok=False))
    monkeypatch.setattr(trial_v111.SceneLoop, "run", Mock(side_effect=AssertionError("no patrol")))
    trial_v15.main(observer=observer)
    assert [kind for kind, _ in observer.events] == ["warmup", "stopping", "final"]
    result = observer.events[-1][1]
    assert result["elapsed"] == 0 and result["reason"] == "focus"
    assert result["support"]["character"] == IDENTITY[2]
    assert not env.kb.mock_calls and not env.cap.focus_window.called


def test_read_only_waits_for_player_and_blur_disables_decisions(monkeypatch, tmp_path):
    focus = {"ok": False}
    env = _patch_trial_env(monkeypatch, tmp_path, focus_state=focus)
    observer = Desktop()
    monkeypatch.setattr(sys, "argv", _auto(tmp_path / "dry", "--read-only", "--seconds", "10"))

    def player_refocus(_delay):
        assert not env.cap.grab_frame.called and not env.cap.focus_window.called
        assert observer.events == [("await_focus", {})]
        focus["ok"] = True

    def test_blur(loop, _frames):
        focus["ok"] = False
        assert not loop.executor.check()

    monkeypatch.setattr(trial_v111, "pump_events", player_refocus)
    monkeypatch.setattr(trial_v111.SceneLoop, "run", test_blur)
    trial_v15.main(observer=observer)
    assert observer.events[-1][1]["reason"] == "focus"
    assert not env.cap.focus_window.called and not env.kb.mock_calls


@pytest.mark.parametrize("still_focused", [True, False])
def test_capture_loss_uses_focus_only_when_the_game_really_lost_it(monkeypatch, tmp_path, still_focused):
    focus = {"ok": True}
    env = _patch_trial_env(monkeypatch, tmp_path, focus_state=focus)
    observer = Desktop()
    monkeypatch.setattr(sys, "argv", _auto(tmp_path / "capture", "--read-only", "--seconds", "20"))
    read_macro = Mock(side_effect=AssertionError("disabled macro"))
    monkeypatch.setattr(patrol_assist, "macro_reader", read_macro)

    def lose_capture(loop, frames):
        assert next(frames)[2] is not None
        focus["ok"] = still_focused
        env.cap.grab_frame.return_value = None
        loop.collect(frames)

    monkeypatch.setattr(trial_v111.SceneLoop, "run", lose_capture)
    trial_v15.main(observer=observer)
    assert observer.events[-1][1]["reason"] == ("capture" if still_focused else "focus")
    read_macro.assert_not_called()
    assert not env.kb.mock_calls
