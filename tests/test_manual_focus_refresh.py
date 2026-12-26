"""Manual worker focus transitions with no real capture, keyboard, or application activation."""
from __future__ import annotations

import sys
from time import monotonic
from types import SimpleNamespace

import pytest

from tests.test_patrol_assist import _base_argv, _FakeClock, _FakeHarness, _FakeObserver
from tools import patrol_assist

pytestmark = pytest.mark.macos


@pytest.mark.parametrize("cause", [
    "front_pid_mismatch", "target_missing", "owner_window_mismatch", "z_order_mismatch",
])
def test_diagnosis_uses_the_rejected_window_snapshot(monkeypatch, cause):
    from src.capture import macos_window as native

    target = native.MacWindow(101, 202, "private title", 4, 8, 1000, 600, 26)
    other = native.MacWindow(303, 404, "other", 0, 0, 800, 400, 26)
    owned = native.MacWindow(505, target.pid, "dialog", 0, 0, 400, 350, 26)
    pid = other.pid if cause == "front_pid_mismatch" else target.pid
    windows = {
        "target_missing": [other], "owner_window_mismatch": [owned, target],
        "z_order_mismatch": [other, target], "front_pid_mismatch": [target, other],
    }[cause]
    workspace = SimpleNamespace(frontmostApplication=lambda: SimpleNamespace(processIdentifier=lambda: pid))
    monkeypatch.setattr(native, "NSWorkspace", SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setattr(native, "visible_windows", lambda: windows)
    monkeypatch.setattr(native, "_accessibility_focused_bounds", lambda _: (0, 0, 400, 350))
    h = _FakeHarness(monkeypatch, focused=False, window_id=target.window_id, pid=target.pid)
    # The initial binding is known. Feed only simulated snapshots to the real foreground test.
    monkeypatch.setattr(native, "window_by_id", lambda _: target)
    monkeypatch.setitem(sys.modules, "src.capture.macos_window", native)

    class Observer(_FakeObserver):
        checks = 0

        def stop_reason(self):
            self.checks += 1
            return "paused" if self.checks > 5 else None

    obs = Observer()
    patrol_assist.run_manual(_base_argv("--jump-macros"), observer=obs)
    failures = [e for e in obs.of_kind("macro_feedback") if e["reason"] == "unfocused"]
    assert len(failures) == 1 and failures[0]["focus_cause"] == cause
    assert failures[0]["focus_stage"] == "pre_capture"
    assert failures[0]["expected_pid"] == target.pid
    assert failures[0]["front_pid"] == pid
    assert "private title" not in str(failures)
    assert h.grab_count == h.focus_window_calls == 0
    assert h.keys.calls == [("release_all",)]  # Mandatory shutdown cleanup only.


@pytest.mark.parametrize("mode", ["--read-only", "--execute"])
def test_manual_focus_three_round_trips_from_run_loop(monkeypatch, mode):
    """A simple thread-side boolean toggle would also pass on the broken worker."""
    from Foundation import NSTimer

    h = _FakeHarness(monkeypatch, focused=False, forbid_input_import=mode == "--read-only")
    transitions = []
    timers = []

    class Observer(_FakeObserver):
        deadline = None

        def event(self, kind, **payload):
            super().event(kind, **payload)
            if kind != "manual":
                return
            focused = payload["focused"]
            transitions.append(focused)
            self.deadline = monotonic() + 1
            if len(transitions) == 7:
                self.set_stop("paused")
                return
            # Each simulated foreground switch must be consumed before the next one.
            timers.append(NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                0.04, False, lambda _: setattr(h, "focused", not focused)))

        def stop_reason(self):
            if self.deadline and monotonic() >= self.deadline:
                return "paused"
            return super().stop_reason()

    obs = Observer()
    flags = ("--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster")
    try:
        patrol_assist.run_manual(_base_argv(*(flags if mode == "--execute" else ()), mode=mode), observer=obs)
    finally:
        for timer in timers:
            timer.invalidate()
    assert transitions == [False, True, False, True, False, True, False]
    events = obs.of_kind("macro_feedback")
    assert sum(ev["reason"] == "verifying_frame" for ev in events) == 3
    assert sum(ev["reason"] == "armed_reset" for ev in events) == (3 if mode == "--execute" else 0)
    assert h.grab_count >= 3 and h.focus_window_calls == 0
    assert h.input_init_count == int(mode == "--execute")
    assert not any(call[0] == "down" for call in h.keys.calls)
    assert not obs.of_kind("assist")


def test_capture_target_change_cannot_authorize_input(monkeypatch):
    h = _FakeHarness(monkeypatch, focused=True, window_id=101, pid=202)
    h.capture_hwnd = 303

    class Observer(_FakeObserver):
        def stop_reason(self):
            return "paused" if h.grab_count >= 4 else None

    obs = Observer()
    patrol_assist.run_manual(_base_argv("--jump-macros"), observer=obs)
    assert obs.of_kind("manual") == [{"focused": False}]
    failures = [e for e in obs.of_kind("macro_feedback") if e["reason"] == "unfocused"]
    assert len(failures) == 1
    assert failures[0]["focus_stage"] == "post_capture"
    assert failures[0]["focus_cause"] == "capture_hwnd_mismatch"
    assert failures[0]["expected_window"] == 101 and failures[0]["capture_window"] == 303
    assert not obs.of_kind("assist") and not any(c[0] == "down" for c in h.keys.calls)


def test_veto_after_frame_validation_cannot_arm_macros(monkeypatch):
    h = _FakeHarness(monkeypatch, focused=True)

    def read_vitals(*_):
        h.focused = False
        return 80, 80

    monkeypatch.setattr(patrol_assist.V10Pipeline, "read_vitals", staticmethod(read_vitals))

    class Observer(_FakeObserver):
        def stop_reason(self):
            return "paused" if not h.focused else None

    obs = Observer()
    patrol_assist.run_manual(_base_argv("--jump-macros"), observer=obs)
    assert obs.of_kind("manual") == [{"focused": False}]
    assert obs.of_kind("macro_feedback")[-1]["focus_stage"] == "authorize"
    assert h.keys.calls == [("release_all",)]


def test_actuator_focus_loss_invalidates_in_flight_frame_until_reported():
    state = patrol_assist._ManualState(None)
    epoch = state.mark_focused_safe(0.1)
    loss = dict(focus_stage="input", focus_cause="front_pid_mismatch")
    assert state.mark_unfocused(loss)
    assert state.mark_focused_safe(0.2, epoch=epoch) is None
    assert state.mark_focused_safe(0.3) is None
    assert state.interrupt.is_set() and not state.focus_event.is_set()
    assert state.take_input_loss() == loss
    assert state.take_input_loss() is None
    assert state.mark_focused_safe(0.4, epoch=epoch) is None
    assert state.mark_focused_safe(0.5) > epoch


def test_delayed_validation_cannot_authorize_a_stale_frame(monkeypatch):
    h = _FakeHarness(monkeypatch, focused=True)
    clock = _FakeClock()
    monkeypatch.setattr(patrol_assist, "monotonic", clock)

    def slow_read(*_):
        clock.advance(1)
        return 80, 80

    monkeypatch.setattr(patrol_assist.V10Pipeline, "read_vitals", staticmethod(slow_read))

    class Observer(_FakeObserver):
        def stop_reason(self):
            return "paused" if h.grab_count >= 2 else None

    obs = Observer()
    patrol_assist.run_manual(_base_argv("--jump-macros"), observer=obs)
    assert not obs.of_kind("manual") and not obs.of_kind("assist")
    assert obs.of_kind("macro_feedback")[-1]["reason"] == "frame_stale"
    assert h.keys.calls == [("release_all",)]


def test_changed_focus_cause_bypasses_log_throttle():
    obs = _FakeObserver()
    feedback = patrol_assist._FeedbackLimiter(obs, clock=lambda: 0.)
    for cause in ("front_pid_mismatch", "front_pid_mismatch", "z_order_mismatch"):
        feedback.waiting("unfocused", focus_cause=cause, focus_stage="pre_capture")
    assert [row["focus_cause"] for row in obs.of_kind("macro_feedback")] == [
        "front_pid_mismatch", "z_order_mismatch",
    ]


def test_desktop_stop_during_high_jump_cancels_attack(monkeypatch):
    """Arm the simulated V key, then trip the desktop stop on Alt-down."""
    h = _FakeHarness(monkeypatch, focused=True)
    h.stop_vks["desktop_hotkeys.stop"] = 111
    h.key_states[9] = True

    class Observer(_FakeObserver):
        desktop_shortcuts = True

        def event(self, kind, **payload):
            super().event(kind, **payload)
            if kind == "macro_feedback":
                if payload["reason"] == "not_armed":
                    h.key_states[9] = False
                elif payload["reason"] == "trigger_released":
                    h.key_states[9] = True

        def stop_reason(self):
            return "paused" if h.grab_count > 100 else None

    def on_down(key):
        if key == "alt":
            h.key_states[h.stop_vks["desktop_hotkeys.stop"]] = True

    obs = Observer()
    h.keys.on_key_down = on_down
    patrol_assist.run_manual(_base_argv("--jump-macros", "--disable-buff", "haste",
                                         "--disable-buff", "booster"), observer=obs)
    assert obs.of_kind("final")[-1]["reason"] == "global_stop"
    assert [call for call in h.keys.calls if call[0] == "down"] == [("down", "alt")]
    assert not h.keys.held and not obs.of_kind("assist")
