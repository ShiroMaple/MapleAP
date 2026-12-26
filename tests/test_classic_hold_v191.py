"""Offline regression tests for ClassicActuator hold expiry, recovery, and non-blocking guards."""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from tests.test_classic_actuator import (
    FakeClock,
    FakeContext,
    FakeObserver,
    RecordingInput,
    _box,
    _confirm_ocr,
    _frame,
    _merged_profile,
    _wait_until,
)
from tools.classic_actuator import ClassicActuator

_WINDOW, _PID = 1001, 2002


class _HookInput(RecordingInput):
    def __init__(self, *, fail_on: str | None = None, on_down: Any = None, on_up: Any = None) -> None:
        super().__init__(fail_on=fail_on)
        self._down_cb, self._up_cb = on_down, on_up

    def key_down(self, key: str) -> None:
        super().key_down(key)
        if self._down_cb:
            self._down_cb(key)

    def key_up(self, key: str) -> None:
        super().key_up(key)
        if self._up_cb:
            self._up_cb(key)

    def snapshot(self) -> tuple[list[tuple[str, str]], set[str]]:
        with self._lock:
            return list(self.events), set(self.held)


def _profile(*, with_potions: bool = False, **timing: float) -> dict[str, Any]:
    prof = _merged_profile()
    if with_potions:
        prof["classic_controls"]["keybindings"].update(potion_hp="insert", potion_mp="home")
    prof["classic_controls"]["timing"].update(timing)
    return prof


def _make(
    *, execute: bool = True, profile: dict[str, Any] | None = None, recovery_sec: float = 0.0, **extra: Any
):
    obs = extra.pop("observer", None) or FakeObserver()
    clk = extra.pop("clock", None) or FakeClock()
    ctrl, factory = extra.pop("input_ctrl", None), extra.get("input_factory")
    keys = ctrl if ctrl is not None else (_HookInput() if (execute and factory is None) else None)
    kw: dict[str, Any] = {
        "execute": execute,
        "clock": clk,
        "context_state": FakeContext(),
        "recovery_sec": recovery_sec,
        "window_finder": lambda: (_WINDOW, _PID),
        "front_probe": lambda w, p: w == _WINDOW and p == _PID,
        "hotkey_probe": lambda _k: False,
        "ocr_runner": lambda _f: [_box("射手训练场")],
        **extra,
    }
    if factory is None and keys is not None:
        kw["input_controller"] = keys
    return ClassicActuator(profile or _profile(), _WINDOW, _PID, obs, **kw), obs, clk, keys


def _ready(act: ClassicActuator, clk: FakeClock, advance: float = 0.05) -> Any:
    frame = _frame()
    _confirm_ocr(act, clk, frame)
    if advance:
        clk.advance(advance)
    return frame


def _expire_walk(act: ClassicActuator, clk: FakeClock, keys: _HookInput, frame: Any) -> float:
    start_at = clk()
    assert act.step(frame, start_at, "left", 90.0, 90.0) == ("left", None)
    clk.advance(0.25)
    assert _wait_until(lambda: not keys.snapshot()[1] and act.diagnostics["walk_expired"] == 1, timeout=0.5)
    return start_at


def _json_safe(diag: dict[str, Any]) -> None:
    assert json.loads(json.dumps(diag, ensure_ascii=False, allow_nan=False)) == diag


def _assert_no_down(keys: _HookInput) -> None:
    events, held = keys.snapshot()
    assert held == set() and not any(kind == "down" for kind, _ in events)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), float("-inf"), True, False, "1.0", None])
def test_recovery_sec_validation_and_initial_diagnostics(bad: Any) -> None:
    with pytest.raises(ValueError, match="recovery_sec"):
        _make(execute=False, recovery_sec=bad)
    act, _obs, _clk, _keys = _make(execute=False, recovery_sec=2.0)
    with act:
        diag = act.diagnostics
        assert diag == {
            "walk_expired": 0,
            "tap_expired": 0,
            "stale_dropped": 0,
            "recoveries": 0,
            "last_expiry": None,
        }
        _json_safe(diag)
        diag["walk_expired"] = 99
        assert act.diagnostics["walk_expired"] == 0


@pytest.mark.parametrize(
    "action, key, cd", [("attack", "ctrl", 0.50), ("face_left", "left", 0.08), ("potion_hp", "insert", 0.80)]
)
def test_watchdog_releases_short_tap_and_distinguishes_cooldowns(action: str, key: str, cd: float) -> None:
    prof = _profile(
        with_potions=True,
        attack_tap_sec=0.08,
        face_tap_sec=0.08,
        attack_cooldown_sec=0.50,
        potion_cooldown_sec=0.80,
        watchdog_interval_sec=0.01,
    )
    clk, released = FakeClock(), threading.Event()
    keys = _HookInput(
        on_down=lambda _k: clk.advance(0.15) if not released.is_set() else None,
        on_up=lambda _k: released.set(),
    )
    act, obs, _, _ = _make(profile=prof, clock=clk, input_ctrl=keys)
    with act:
        frame, sent_at = _ready(act, clk), clk()
        assert (
            act.step(frame, sent_at, action, 90.0, 90.0) == (action, None)
            and released.is_set()
            and act.stop_reason is None
        )
        assert keys.snapshot() == ([("down", key), ("up", key)], set())
        diag, exp = act.diagnostics, act.diagnostics["last_expiry"]
        _json_safe(diag)
        assert (diag["tap_expired"], diag["walk_expired"], exp["action"], exp["detail"]) == (
            1,
            0,
            action,
            "tap_expired",
        )
        assert exp["held_ms"] == pytest.approx(150.0, abs=0.2) and exp["frame_age_ms"] == pytest.approx(
            150.0, abs=0.2
        )
        assert (
            exp["late_ms"] is not None
            and exp["late_ms"] >= 0.0
            and not any(k == "stopping" for k, _ in obs.events)
        )
        assert act._next_action_at[action] == pytest.approx(sent_at + cd)
        clk.advance(0.01)
        expected = (
            (action, [("down", key), ("up", key)] * 2)
            if action == "face_left"
            else (f"{action}_cooldown", [("down", key), ("up", key)])
        )
        assert act.step(frame, clk(), action, 90.0, 90.0) == (expected[0], None) and keys.snapshot() == (
            expected[1],
            set(),
        )  # 150ms > 80ms face cd.


def test_watchdog_tap_key_up_failure_still_halts() -> None:
    prof, clk = _profile(attack_tap_sec=0.08, watchdog_interval_sec=0.01), FakeClock()
    keys = _HookInput(fail_on="key_up", on_down=lambda _k: clk.advance(0.15))
    act, _obs, _, _ = _make(profile=prof, clock=clk, input_ctrl=keys, recovery_sec=1.0)
    with act:
        frame = _ready(act, clk)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", "input_error")
        assert act.stop_reason == "input_error" and not keys.snapshot()[1]


@pytest.mark.parametrize("next_action", ["attack", "right"])
def test_slow_release_cannot_authorize_a_stale_replacement(next_action):
    clock = FakeClock()
    keys = _HookInput(on_up=lambda _: clock.advance(0.5))
    act, _, _, _ = _make(clock=clock, input_ctrl=keys, recovery_sec=1.0)
    with act:
        frame = _ready(act, clock)
        assert act.step(frame, clock(), "left", 90.0, 90.0) == ("left", None)
        clock.advance(0.1)
        at = clock()
        assert act.step(frame, at, next_action, 90.0, 90.0) == ("await_fresh", None)
        assert keys.snapshot() == ([("down", "left"), ("up", "left")], set())
        assert act.diagnostics["stale_dropped"] == 1
        assert act.step(frame, clock(), "right", 90.0, 90.0) == ("right", None)
        assert act.diagnostics["recoveries"] == 1
    assert not keys.held


def test_ambiguous_window_after_input_setup_blocks_first_key():
    ready = threading.Event()
    keys = _HookInput()

    def _factory():
        ready.set()
        return keys

    act, _, clock, _ = _make(
        input_factory=_factory,
        recovery_sec=1.0,
        window_finder=lambda: None if ready.is_set() else (_WINDOW, _PID),
    )
    with act:
        frame = _ready(act, clock)
        assert act.step(frame, clock(), "left", 90.0, 90.0) == ("stop", "window_identity")
        _assert_no_down(keys)


def test_slow_window_finder_once_unblocks_watchdog_and_rejects_replay() -> None:
    prof = _profile(stale_frame_sec=0.25, max_walk_hold_sec=0.40, watchdog_interval_sec=0.01)
    clk, counts = FakeClock(), {"finder": 0, "front": 0}
    mode, block, entered = (
        {"active": False, "advance": 0.0, "ret": (_WINDOW, _PID)},
        threading.Event(),
        threading.Event(),
    )

    def _finder() -> tuple[int, int]:
        counts["finder"] += 1
        if mode["active"]:
            entered.set()
            block.wait(timeout=1.0)
            if mode["advance"]:
                clk.advance(mode["advance"])
        return mode["ret"]

    def _front(w, p):
        counts["front"] += 1
        return (w, p) == (_WINDOW, _PID)

    act, _obs, _, keys = _make(
        profile=prof,
        clock=clk,
        window_finder=_finder,
        recovery_sec=1.0,
        front_probe=_front,
    )
    assert keys is not None
    with act:
        try:
            frame = _ready(act, clk, advance=0.0)
            bf, bp = counts["finder"], counts["front"]
            assert _wait_until(lambda: counts["front"] >= bp + 2, timeout=0.5) and counts["finder"] == bf
            for _ in range(2):
                clk.advance(0.05)
                assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
            assert counts["finder"] == bf + 2
            mode["active"] = True
            clk.advance(0.05)
            next_at, out = clk(), []
            worker = threading.Thread(target=lambda: out.append(act.step(frame, next_at, "left", 90.0, 90.0)))
            worker.start()
            assert entered.wait(timeout=0.5)
            clk.advance(0.30)
            assert _wait_until(lambda: not keys.snapshot()[1], timeout=0.5)
            block.set()
            worker.join(timeout=0.5)
            assert (
                out == [("await_fresh", None)]
                and act.stop_reason is None
                and act.diagnostics["walk_expired"] == 1
            )
            mode["advance"] = 0.30
            clk.advance(0.05)
            attack_at, (ev0, _) = clk(), keys.snapshot()
            assert act.step(frame, attack_at, "attack", 90.0, 90.0) == ("await_fresh", None)
            mode.update(active=False, advance=0.0)
            assert act.step(frame, attack_at, "attack", 90.0, 90.0) == ("await_fresh", None)
            ev1, held1 = keys.snapshot()
            assert not held1 and not any(k == "down" for k, _ in ev1[len(ev0) :])
            assert act.diagnostics["stale_dropped"] >= 1 and act.diagnostics["recoveries"] == 0
            clk.advance(0.05)
            assert (
                act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", None)
                and act.diagnostics["recoveries"] == 1
            )
            mode["ret"] = (9999, _PID)
            clk.advance(0.05)
            assert act.step(frame, clk(), "left", 90.0, 90.0) == ("stop", "window_identity")
        finally:
            block.set()


def test_slow_window_finder_tap_timing_starts_from_send_time() -> None:
    prof = _profile(
        stale_frame_sec=0.40, attack_tap_sec=0.06, attack_cooldown_sec=0.50, watchdog_interval_sec=0.02
    )
    clk = FakeClock()
    slow = threading.Event()

    def _finder():
        if slow.is_set():
            clk.advance(0.20)
            slow.clear()
        return _WINDOW, _PID

    act, _obs, _, _ = _make(profile=prof, clock=clk, window_finder=_finder)
    with act:
        frame = _ready(act, clk)
        # Delay the actual attack authorization, not the initial OCR probe.
        slow.set()
        start = clk()
        assert (
            act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", None)
            and act.diagnostics["tap_expired"] == 0
        )
        assert act._next_action_at["attack"] == pytest.approx(start + 0.20 + 0.50)
        clk.advance(0.35)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack_cooldown", None)
        clk.advance(0.20)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", None)


def test_slow_input_factory_blocks_send_and_unblocks_watchdog() -> None:
    prof = _profile(stale_frame_sec=0.25, watchdog_interval_sec=0.01)
    clk1, keys1, front_calls = FakeClock(), _HookInput(), {"n": 0}
    entered, release = threading.Event(), threading.Event()

    def _slow_factory():
        entered.set()
        release.wait(1.0)
        clk1.advance(0.30)
        return keys1

    def _front(w, p):
        front_calls["n"] += 1
        return (w, p) == (_WINDOW, _PID)

    act1, _obs1, _, _ = _make(
        profile=prof,
        clock=clk1,
        recovery_sec=1.0,
        input_factory=_slow_factory,
        front_probe=_front,
    )
    with act1:
        try:
            frame = _ready(act1, clk1)
            step_at, out = clk1(), []
            t = threading.Thread(target=lambda: out.append(act1.step(frame, step_at, "left", 90.0, 90.0)))
            t.start()
            assert entered.wait(timeout=0.5) and act1.stop_reason is None
            before = front_calls["n"]
            assert _wait_until(lambda: front_calls["n"] >= before + 2, timeout=0.5)
            release.set()
            t.join(timeout=0.5)
            assert out == [("await_fresh", None)] and act1.diagnostics["stale_dropped"] == 1
            _assert_no_down(keys1)
        finally:
            release.set()


@pytest.mark.parametrize(
    "recovery,delay,focused,reason",
    [
        (0.0, 0.30, True, "stale_frame"),
        (1.0, 0.0, False, "focus"),
    ],
)
def test_recheck_after_input_init(recovery, delay, focused, reason):
    clk, keys = FakeClock(), _HookInput()
    ready = threading.Event()

    def _factory():
        clk.advance(delay)
        ready.set()
        return keys

    act, _, _, _ = _make(
        profile=_profile(stale_frame_sec=0.25),
        clock=clk,
        recovery_sec=recovery,
        input_factory=_factory,
        front_probe=lambda *_: not ready.is_set() or focused,
    )
    with act:
        frame = _ready(act, clk)
        assert act.step(frame, clk(), "right", 90.0, 90.0) == ("stop", reason)
        _assert_no_down(keys)


def test_walk_expiry_accepts_post_auth_pre_release_frame_and_rejects_earlier() -> None:
    prof = _profile(stale_frame_sec=0.30, max_walk_hold_sec=0.20, watchdog_interval_sec=0.01)
    act, _obs, clk, keys = _make(profile=prof, recovery_sec=0.60)
    assert keys is not None
    with act:
        frame = _ready(act, clk)
        start_at = clk()
        clk.advance(0.05)
        auth_at = clk()
        assert act.step(frame, start_at, "left", 90.0, 90.0) == ("left", None)
        pre_auth_at, post_auth_at = start_at + 0.03, auth_at + 0.10
        clk.advance(0.21)
        assert _wait_until(
            lambda: not keys.snapshot()[1] and act.diagnostics["walk_expired"] == 1, timeout=0.5
        )
        assert act.stop_reason is None and post_auth_at < clk()
        assert (act.diagnostics["last_expiry"]["action"], act.diagnostics["last_expiry"]["detail"]) == (
            "left",
            "hold_expired",
        )
        for rejected in (start_at, pre_auth_at, auth_at):
            assert (
                act.step(frame, rejected, "left", 90.0, 90.0) == ("await_fresh", None)
                and not keys.snapshot()[1]
            )
        assert act.step(frame, post_auth_at, "right", 90.0, 90.0) == ("right", None)
        diag = act.diagnostics
        _json_safe(diag)
        assert (
            keys.snapshot()[1] == {"right"}
            and (diag["recoveries"], diag["walk_expired"]) == (1, 1)
            and diag["stale_dropped"] >= 3
        )


def test_recovery_timeout_hold_expired_and_zero_recovery() -> None:
    prof = _profile(stale_frame_sec=0.20, max_walk_hold_sec=0.30, watchdog_interval_sec=0.01)
    act, obs, clk, keys = _make(profile=prof, recovery_sec=0.50)
    assert keys is not None
    with act:
        frame = _ready(act, clk)
        _expire_walk(act, clk, keys, frame)
        for _ in range(3):
            clk.advance(0.15)
            assert (
                act.step(frame, clk() - 0.25, "left", 90.0, 90.0) == ("await_fresh", None)
                and not keys.snapshot()[1]
            )
        clk.advance(0.10)
        assert _wait_until(lambda: act.stop_reason == "stale_frame", timeout=0.5)
        assert act.stop_detail == "recovery_timeout:hold_expired" and act.diagnostics["recoveries"] == 0
        assert any(
            k == "stopping" and (p["reason"], p["detail"]) == ("stale_frame", "recovery_timeout:hold_expired")
            for k, p in obs.events
        )
        _json_safe(act.diagnostics)
    act0, _obs0, clk0, keys0 = _make(profile=prof, recovery_sec=0.0)
    assert keys0 is not None
    with act0:
        frame = _ready(act0, clk0)
        assert act0.step(frame, clk0(), "left", 90.0, 90.0) == ("left", None)
        clk0.advance(0.25)
        assert _wait_until(lambda: act0.stop_reason == "stale_frame" and not keys0.snapshot()[1], timeout=0.5)
        assert act0.stop_detail == "hold_expired" and act0.diagnostics["recoveries"] == 0


def test_recovery_timeout_frame_too_old_during_pending_ocr() -> None:
    prof, gate = _profile(stale_frame_sec=0.20, watchdog_interval_sec=0.01), threading.Event()
    prof["classic_controls"]["lie_detector"]["scan_timeout_sec"] = 5.0
    act, _obs, clk, _ = _make(
        execute=False,
        profile=prof,
        recovery_sec=0.40,
        ocr_runner=lambda _f: (gate.wait(2.0), [_box("正常地图")])[1],
    )
    with act:
        try:
            frame = _frame()
            clk.advance(0.30)
            assert act.step(frame, clk() - 0.25, "left", 90.0, 90.0) == ("await_fresh", None)
            clk.advance(0.20)
            assert act.step(frame, clk(), "left", 90.0, 90.0) == ("wait_ocr", None)
            clk.advance(0.25)
            assert _wait_until(lambda: act.stop_reason == "stale_frame", timeout=0.5)
            assert act.stop_detail == "recovery_timeout:frame_too_old"
        finally:
            gate.set()


@pytest.mark.parametrize(
    "case", ["hotkey", "focus", "health", "window_identity", "observer", "backward_clock", "key_up_fail"]
)
def test_hard_protections_override_recovery(case: str) -> None:
    prof = _profile(stale_frame_sec=0.20, watchdog_interval_sec=0.01)
    hk, focus, finder, obs = {"f12": False}, {"ok": True}, {"val": (_WINDOW, _PID)}, FakeObserver()
    act, _, clk, keys = _make(
        profile=prof,
        observer=obs,
        hotkey_probe=lambda k: hk.get(k, False),
        front_probe=lambda _w, _p: focus["ok"],
        window_finder=lambda: finder["val"],
        recovery_sec=2.0,
    )
    assert keys is not None
    with act:
        frame = _ready(act, clk)
        if case == "key_up_fail":
            assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
            keys.fail_on = "key_up"
            clk.advance(0.25)
            assert (
                _wait_until(lambda: act.stop_reason == "input_error", timeout=0.5) and not keys.snapshot()[1]
            )
            return
        first_at = _expire_walk(act, clk, keys, frame)
        assert act.stop_reason is None
        if case in ("hotkey", "focus", "observer"):
            if case == "hotkey":
                hk["f12"], expected = True, "global_stop"
            elif case == "focus":
                focus["ok"], expected = False, "focus"
            else:
                obs.set_reason("human_required")
                expected = "human_required"
            assert _wait_until(lambda: act.stop_reason == expected, timeout=0.5)
        else:
            clk.advance(0.05)
            if case == "window_identity":
                finder["val"] = (8888, _PID)
            at, hp, expected = {
                "backward_clock": (first_at - 0.01, 90.0, "clock"),
                "health": (clk(), 20.0, "health"),
                "window_identity": (clk(), 90.0, "window_identity"),
            }[case]
            assert act.step(frame, at, "left", hp, 90.0) == ("stop", expected)
        assert not keys.snapshot()[1]
