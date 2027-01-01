"""Offline live-path regression tests for V0.17/V0.18 manual C/V jump-throw macros.

Covers macOS and fake-Windows paths without real windows, screen capture, or key injection:
- Physical VK mapping and modifier/page key aliases on both macOS and Windows.
- Activity polling isolation (held attack/jump keys and synthetic echoes must not block C/V
  or falsely extend last_cast).
- Immediate wake on focus restoration (no 20ms standby sleep drop) while retaining
  release-before-press safety when a trigger stays held across focus loss.
- Shared cooldown, buff lockout, warning OCR wait, non-unique window wait, missing
  --jump-macros flag, and jump-sequence abort diagnostics via rate-limited observer
  ``macro_feedback`` events (leaving ``manual``/``assist`` contracts intact).
- ``ManualJumpRunner.last_outcome`` and ``HeldTriggers.poll_with_status()``.
"""
from __future__ import annotations

import copy
import json
from functools import partial
from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.core.context import context
from src.decision.buff_timers import BuffTimers
from tests.test_patrol_assist import _FakeHarness, _FakeObserver, _base_argv, _wait_until
from tests.test_patrol_windows import _install_fake_windows
from tools import manual_jump as mj, patrol_assist as pa, patrol_platform as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CLASSIC = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
FRAME_W, FRAME_H = RAW_CLASSIC["vision"]["detection"]["mob_appearance"]["frame_size"]


# ---------------------------------------------------------------------------
# HeldTriggers & ManualJumpRunner diagnostics
# ---------------------------------------------------------------------------

def test_held_triggers_poll_with_status_preserves_arming_and_reports_unarmed():
    state = {"normal": True, "high": False}
    reader = mj.HeldTriggers(
        {"normal": lambda: state["normal"], "high": lambda: state["high"]},
        reserved_vks={8, 9},
        trigger_vks={"normal": (8,), "high": (9,)},
    )
    assert reader.trigger_vks == {"normal": (8,), "high": (9,)}
    # normal is held at startup -> reported unarmed, high is armed
    assert reader.poll_with_status() == (None, ("normal",))
    # release normal -> armed
    state["normal"] = False
    assert reader.poll_with_status() == (None, ())
    # press normal -> fires
    state["normal"] = True
    assert reader.poll_with_status() == ("normal", ())
    # press high -> last pressed wins
    state["high"] = True
    assert reader.poll_with_status() == ("high", ())
    # reset while both held -> both reported unarmed
    reader.reset()
    assert reader.poll_with_status() == (None, ("normal", "high"))


def test_manual_jump_runner_records_outcomes_without_changing_return_contract():
    cfg = pa.load_macro_config(copy.deepcopy(RAW_CLASSIC), "assassin", "assassin_main")
    now = [10.0]
    blocked = [False]
    calls: list[tuple] = []

    class _Keys:
        def key_down(self, key: str) -> None:
            calls.append(("down", key))

        def key_up(self, key: str) -> None:
            calls.append(("up", key))

        def release_all(self) -> None:
            calls.append(("release_all",))

    def wait_normal(dt: float) -> None:
        now[0] += dt

    runner = mj.ManualJumpRunner(
        _Keys(),
        cfg,
        lambda: blocked[0],
        wait_normal,
        clock=lambda: now[0],
        delay_sampler=lambda _c: 25.0,
    )
    # Fired
    assert runner.fire("normal") == (True, pytest.approx(10.025))
    assert runner.last_outcome["status"] == "fired"
    assert runner.last_outcome["mode"] == "normal"
    assert runner.last_outcome["attack_press_time"] == pytest.approx(10.025)

    # Cooldown rejection preserves remaining_sec
    now[0] = 10.225
    assert runner.fire("high") == (True, None)
    assert runner.last_outcome["status"] == "cooldown"
    assert runner.last_outcome["mode"] == "high"
    assert runner.last_outcome["remaining_sec"] == pytest.approx(0.6)

    # Pre-check blocked
    blocked[0] = True
    assert runner.fire("normal") == (False, None)
    assert runner.last_outcome["status"] == "blocked"
    assert runner.last_outcome["stage"] == "pre_check"

    # Timeout abort inside jump sequence records stage without advancing cooldown
    blocked[0] = False
    now[0] = 20.0
    timeout_runner = mj.ManualJumpRunner(
        _Keys(),
        cfg,
        lambda: False,
        lambda _dt: now.__setitem__(0, 20.400),
        clock=lambda: now[0],
        delay_sampler=lambda _c: 325.0,
    )
    assert timeout_runner.fire("high") == (True, None)
    assert timeout_runner.last_outcome["status"] == "aborted"
    assert timeout_runner.last_outcome["stage"] == "timeout"
    assert timeout_runner.last_outcome["timeout_ms"] == 390
    assert timeout_runner.next_due == float("-inf")


# ---------------------------------------------------------------------------
# Physical VK mapping & aliases (macOS + Windows) & HID activity isolation
# ---------------------------------------------------------------------------

def test_macos_key_aliases_and_activity_prefers_hid_system_state(monkeypatch):
    harness = _FakeHarness(
        monkeypatch,
        key_map={"a": 0, "c": 8, "v": 9, "q": 12},
    )
    harness.special_vks.update({
        "ctrl_l": 59, "ctrl_r": 62,
        "alt_l": 58, "alt_r": 61,
        "shift_l": 56, "shift_r": 60,
        "page_up": 116, "page_down": 121,
        "space": 49,
    })
    sys.modules["pynput.keyboard"].Key.__members__ = {
        name: SimpleNamespace(value=SimpleNamespace(vk=vk))
        for name, vk in harness.special_vks.items()
    }
    quartz = sys.modules["Quartz"]
    quartz.kCGEventSourceStateCombinedSessionState = 0
    quartz.kCGEventSourceStateHIDSystemState = 1
    seen_calls: list[tuple[int, int]] = []
    combined_only = {58}  # synthetic alt held in CombinedSessionState only

    def fake_key_state(state_id: int, vk: int) -> bool:
        seen_calls.append((state_id, vk))
        if state_id == 0 and vk in combined_only:
            return True
        return bool(harness.key_states.get(vk, False))

    quartz.CGEventSourceKeyState = fake_key_state

    # Modifier aliases resolve cleanly on macOS
    reader = pa.macro_reader({"triggers": {"normal": "left_shift", "high": "page_up"}}, [101, 109])
    assert reader.trigger_vks == {"normal": (56,), "high": (116,)}
    assert reader.reserved_vks == {56, 116}
    assert reader() is None
    assert {state_id for state_id, _vk in seen_calls} == {0, 1}
    seen_calls.clear()

    # Activity reader prefers kCGEventSourceStateHIDSystemState so synthetic alt does not trigger busy
    act = pa._build_activity_reader(["a", "left_ctrl", "alt"], [101, 109], reserved_vks=reader.reserved_vks)
    assert act() is False
    assert seen_calls and all(state_id == 1 for state_id, _vk in seen_calls)
    # Real physical key in HID state IS detected
    harness.key_states[59] = True
    assert act() is True


def test_win32_key_aliases_and_trigger_vks_by_mode(monkeypatch):
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42)
    win_input = sys.modules["src.input.windows"]
    base_lookup = win_input.key_name_to_vks
    extra = {
        "page up": {0x21},
        "page down": {0x22},
        "left_alt": {0xA4},
        "right_alt": {0xA5},
        "left_shift": {0xA0},
        "right_shift": {0xA1},
        "right_ctrl": {0xA3},
        "space": {0x20},
        "q": {0x51},
    }
    win_input.key_name_to_vks = lambda name: set(extra.get(name.strip().lower(), base_lookup(name)))

    cfg = {"triggers": {"normal": "left_shift", "high": "page_up"}}
    reader = pa.macro_reader(cfg, [0x78, 0x79])
    assert reader.trigger_vks == {"normal": (0xA0,), "high": (0x21,)}
    assert reader.reserved_vks == {0xA0, 0x21}

    act = pa._build_activity_reader(["q", "right_ctrl", "space"], [0x78, 0x79], reserved_vks=reader.reserved_vks)
    assert act() is False
    rec["key_states"][0xA3] = True
    assert act() is True

    # Ensure page_down and left_alt aliases also resolve cleanly
    vks = pp.resolve_win32_trigger_vks_by_mode({"normal": "left_alt", "high": "page_down"})
    assert vks == {"normal": (0xA4,), "high": (0x22,)}


def test_modern_layout_resolves_c_v_to_space_and_q(monkeypatch):
    from src.core.config import config

    raw_modern = config.profile_data("mscw_modern")
    opts = pa._parse_args([
        "--profile", "mscw_modern",
        "--job", "assassin",
        "--character", "assassin_main",
        "--execute", "--jump-macros",
    ])
    profile, macro_cfg = pa._resolve_manual_profile(raw_modern, opts)
    assert macro_cfg is not None
    assert macro_cfg["triggers"] == {"normal": "c", "high": "v"}
    assert macro_cfg["jump_key"] == "space"
    assert macro_cfg["attack_key"] == "q"
    assert pa._activity_key_names(profile, profile["keybindings"]) == ["q", "ctrl", "space"]


# ---------------------------------------------------------------------------
# Live-path execution & feedback diagnostics (macOS + Windows)
# ---------------------------------------------------------------------------

def test_held_activity_key_does_not_block_cv_and_config_reports_vks(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    # Player holds ctrl (basic attack), a (attack), and alt (jump) simultaneously.
    harness.key_states[59] = True
    harness.key_states[0] = True
    harness.key_states[58] = True
    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--jump-macros", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": True}], timeout=2.0)
        configs = [ev for ev in obs.of_kind("macro_feedback") if ev.get("status") == "config"]
        assert len(configs) == 1
        assert configs[0]["active"] is True
        assert configs[0]["reason"] == "enabled"
        assert configs[0]["triggers"] == {"normal": "c", "high": "v"}
        assert configs[0]["trigger_vks"] == {"normal": [8], "high": [9]}
        assert configs[0]["jump_key"] == "alt" and configs[0]["attack_key"] == "a"

        # Wait until armed_reset fires, then press C while ctrl+a+alt remain held
        assert _wait_until(
            lambda: any(ev.get("status") == "ready" for ev in obs.of_kind("macro_feedback")),
            timeout=2.0,
        )
        time.sleep(0.03)
        harness.key_states[8] = True
        assert _wait_until(lambda: obs.of_kind("assist") == [{"sent": "macro_normal"}], timeout=2.0)
        fired = [ev for ev in obs.of_kind("macro_feedback") if ev.get("status") == "fired"]
        assert len(fired) == 1 and fired[0]["mode"] == "normal"

        # Holding C during cooldown emits rate-limited cooldown rejection feedback
        time.sleep(0.15)
        rejects = [
            ev for ev in obs.of_kind("macro_feedback")
            if ev.get("status") == "rejected" and ev.get("reason") == "cooldown"
        ]
        assert len(rejects) == 1  # rate-limited (< 0.5s window)
        assert rejects[0]["mode"] == "normal"
        assert rejects[0]["remaining_ms"] > 0
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()


def test_missing_jump_macros_flag_and_read_only_report_config_feedback(monkeypatch):
    _FakeHarness(monkeypatch, focused=True, forbid_input_import=True, post_ok=False, listen_ok=False)
    obs_ro = _FakeObserver()
    obs_ro.set_stop("paused")
    pa.run_manual(_base_argv("--jump-macros", mode="--read-only"), observer=obs_ro)
    cfg_ro = [ev for ev in obs_ro.of_kind("macro_feedback") if ev.get("status") == "config"]
    assert cfg_ro == [{"status": "config", "reason": "read_only", "active": False, "platform": sys.platform}]

    _FakeHarness(monkeypatch, focused=True)
    obs_noflag = _FakeObserver()
    obs_noflag.set_stop("paused")
    pa.run_manual(_base_argv("--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"), observer=obs_noflag)
    cfg_nf = [ev for ev in obs_noflag.of_kind("macro_feedback") if ev.get("status") == "config"]
    assert cfg_nf == [{"status": "config", "reason": "macro_flag_missing", "active": False, "platform": sys.platform}]


def test_buff_lockout_and_not_armed_emit_clear_rate_limited_feedback(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    # Seed haste as due immediately, booster deferred
    now = time.monotonic()
    prev = BuffTimers({"haste": 300.0, "booster": 100.0})
    prev._next_due["haste"] = now - 1.0
    prev._next_due["booster"] = now + 300.0
    obs = _FakeObserver(
        resume_support=pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, prev, now - 5.0)
    )
    # Hold V before startup -> must be reported as not_armed once actuator arms
    harness.key_states[9] = True
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--jump-macros", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(
            lambda: any(
                ev.get("status") == "rejected" and ev.get("reason") == "not_armed"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
        # Release V so haste can cast and install buff_lockout (0.8s)
        harness.key_states[9] = False
        assert _wait_until(lambda: any(
            ev["reason"] == "trigger_released" for ev in obs.of_kind("macro_feedback")
        ))
        assert _wait_until(
            lambda: any(ev.get("sent") == "buff_haste" for ev in obs.of_kind("assist")),
            timeout=2.0,
        )
        # Press C immediately during buff_lockout -> rejected with buff_lockout
        harness.key_states[8] = True
        assert _wait_until(
            lambda: any(
                ev.get("status") == "rejected" and ev.get("reason") == "buff_lockout"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
        # Still rate-limited: shouldn't spam dozens of events over 120ms
        time.sleep(0.12)
        lockouts = [
            ev for ev in obs.of_kind("macro_feedback")
            if ev.get("status") == "rejected" and ev.get("reason") == "buff_lockout"
        ]
        assert len(lockouts) == 1
        assert lockouts[0]["mode"] == "normal"
        assert lockouts[0]["remaining_ms"] > 0
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()


def test_focus_event_wakes_immediately_and_waiting_reasons_are_reported(monkeypatch):
    # Verify _ManualState.focus_event wakes immediately when mark_focused_safe is called
    state = pa._ManualState(None)
    assert not state.focus_event.is_set()
    woke_at: list[float] = []

    def waiter() -> None:
        state.focus_event.wait(1.0)
        woke_at.append(time.monotonic())

    wt = threading.Thread(target=waiter, daemon=True)
    wt.start()
    time.sleep(0.01)
    t0 = time.monotonic()
    state.mark_focused_safe(t0)
    wt.join(timeout=1.0)
    assert woke_at and (woke_at[0] - t0) < 0.05
    assert state.mark_unfocused() is True
    assert not state.focus_event.is_set()

    # Verify waiting reason "warning_ocr_pending" and "window_not_unique" surface cleanly
    harness = _FakeHarness(monkeypatch, focused=True)

    class _WaitingWarning:
        def __init__(self, _cfg) -> None:
            self.waiting = True

        def poll(self, _frame):
            return False, 0.0

    monkeypatch.setattr(pa, "ProfileWarningStrategy", _WaitingWarning)
    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(
            _base_argv("--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"),
            observer=obs,
        ),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(
            lambda: any(
                ev.get("status") == "waiting" and ev.get("reason") == "warning_ocr_pending"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
        assert obs.of_kind("manual") == []
        assert harness.keys.calls == []
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()


@pytest.mark.parametrize("prior", ["fresh", "buff", "handoff"])
@pytest.mark.parametrize("record", [False, True])
def test_windows_held_low_ten_jumps_on_manual_actuator(monkeypatch, prior, tmp_path, record):
    """Run the actual C/V poller, lockouts, guarded sequence and feedback on virtual time."""
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    rec = _install_fake_windows(monkeypatch, windows)
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(context, flag, False)
    monkeypatch.setattr(pa, "ProfileWarningStrategy", lambda _: SimpleNamespace(waiting=False, poll=lambda f: (False, 0.)))
    monkeypatch.setattr(pa, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda f, t: False))
    monkeypatch.setattr(pa, "HealthBarReader", lambda: object())
    monkeypatch.setattr(pa.V10Pipeline, "read_vitals", staticmethod(lambda h, f: (90., 80.)))
    monkeypatch.setattr(pa, "announce_stop", lambda *_: None)
    now = [100.]
    monkeypatch.setattr(pa, "monotonic", lambda: now[0])
    monkeypatch.setattr(pa, "perf_counter", lambda: now[0] + 500.)
    delays = [25, 16, 34, 22, 28, 15, 35, 20, 30, 25]
    samples = iter([*delays, 25])  # The eleventh plan must be dropped on release.
    monkeypatch.setattr(pa, "ManualJumpRunner", partial(mj.ManualJumpRunner, delay_sampler=lambda _: next(samples)))
    observed = []
    raw = pp.create_input()
    down = raw.key_down

    def stamp(key):
        observed.append((key, pa.perf_counter()))
        down(key)

    monkeypatch.setattr(raw, "key_down", stamp)
    monkeypatch.setattr(pp, "create_input", lambda: raw)
    resume = None
    lockout = 0. if prior == "fresh" else .4
    disabled = ("--disable-buff", "haste", "--disable-buff", "booster")
    if prior == "buff":
        timers = BuffTimers({"haste": 300., "booster": 100.})
        for name in ("haste", "booster"):
            timers.sent(name, 99.6, .8)
        resume = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 100, timers, None)
        disabled = ()
    elif prior == "handoff":
        resume = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 100, None, 99.6)
    obs = _FakeObserver(resume_support=resume)

    class SimulatedState(pa._ManualState):
        def __init__(self, initial_last_cast):
            super().__init__(initial_last_cast)
            self.interrupt.wait = self.tick

        def tick(self, dt):
            now[0] += max(dt, 1e-6)
            self.mark_focused_safe(now[0])  # A fresh safe observation throughout.
            rec["key_states"][0x43] = 100.008 <= now[0] < 106.55 + lockout
            if now[0] >= 107.3 + lockout:  # stay released beyond the next possible repeat
                obs.set_stop("paused")
            return False

    class VirtualThread(threading.Thread):
        def start(self):
            # Freeze the capture loop while the real actuator consumes virtual frames.
            super().start()
            self.join(timeout=5.)
            assert not self.is_alive()

    monkeypatch.setattr(pa, "_ManualState", SimulatedState)
    monkeypatch.setattr(pa, "Thread", VirtualThread)
    flags = []
    if record:
        monkeypatch.setattr("tools.manual_review.get_runtime_root", lambda: str(tmp_path))
        segment = "manual_20270101_031500_123456"
        flags = ["--record-mode", "full", "--record-id", segment]
    pa.run_manual(_base_argv("--jump-macros", *disabled, *flags, mode="--execute"), observer=obs)
    assert obs.of_kind("final")[0]["reason"] == "paused"
    feedback = obs.of_kind("macro_feedback")
    cfg = next(ev for ev in feedback if ev["status"] == "config")
    assert (cfg["manual_low_repeat_sec"], cfg["repeat_sec"]) == (.70, .80)
    fired = [ev for ev in feedback if ev["status"] == "fired"]
    assert [ev["delay_ms"] for ev in fired] == delays
    assert obs.of_kind("assist") == [{"sent": "macro_normal"}] * 10
    assert [c for c in rec["calls"] if c[0] != "release_all"] == [
        ("down", "alt"), ("down", "a"), ("up", "a"), ("up", "alt"),
    ] * 10
    assert not rec["held"]
    jumps = [t for key, t in observed if key == "alt"]
    casts = [t for key, t in observed if key == "a"]
    assert jumps[0] == pytest.approx(600. + max(.008, lockout), abs=.0011)
    if prior != "fresh":
        assert next(ev for ev in feedback if ev["status"] == "rejected")["reason"] == (
            "buff_lockout" if prior == "buff" else "cooldown")
    assert jumps == [ev["jump_press_time"] for ev in fired]
    assert casts == [ev["attack_press_time"] for ev in fired]
    assert obs.of_kind("final")[0]["support"]["last_cast"] == pytest.approx(casts[-1] - 500.)
    if record:
        # VirtualThread holds the capture loop after its first frame. Verify
        # all later receipts survive shutdown in the capture clock domain.
        path = tmp_path / "build/v015/gui/assassin_main" / segment / "trial.json"
        log = json.loads(path.read_text(encoding="utf8"))
        assert log["stats"]["saved"] == 1
        assert [a["press_time"] for a in log["pending_actions"]] == pytest.approx(
            [t - 500. for t in casts])
        assert [a["jump_press_time"] for a in log["pending_actions"]] == pytest.approx(
            [t - 500. for t in jumps])
    assert "attack_floor" not in fired[0]
    for i in range(1, 10):
        assert casts[i] >= fired[i]["attack_floor"] == casts[i-1] + .70
        # Allow a 1 ms actuator sleep and a virtual microsecond tick.
        assert casts[i] - casts[i-1] == pytest.approx(.70, abs=.00101)
        assert jumps[i] - jumps[i-1] == pytest.approx(.70 + (delays[i-1] - delays[i]) / 1000, abs=.00101)
    assert (jumps[-1] - jumps[0]) / 9 == pytest.approx(.70, abs=.001)
    print("manual simulated keys", len(casts),
          "jump intervals ms", [round((b-a)*1000, 3) for a, b in zip(jumps, jumps[1:])],
          "attack intervals ms", [round((b-a)*1000, 3) for a, b in zip(casts, casts[1:])])


def test_windows_livepath_triggers_cv_and_reports_unfocused_then_fired(monkeypatch):
    windows = {
        42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False},
        43: {"pid": 100, "title": "", "visible": True, "iconic": False},
    }
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=43, forbid_input=False)
    monkeypatch.setattr(context, "is_running", False)
    monkeypatch.setattr(context, "lie_detector_active", False)
    monkeypatch.setattr(context, "is_paused", False)
    monkeypatch.setattr(pa, "ProfileWarningStrategy", lambda _c: SimpleNamespace(waiting=False, poll=lambda _f: (False, 0.0)))
    monkeypatch.setattr(pa, "AppearanceWatch", lambda _p: SimpleNamespace(hit=None, poll=lambda _f, _t: False))
    monkeypatch.setattr(pa, "HealthBarReader", lambda: object())
    monkeypatch.setattr(pa.V10Pipeline, "read_vitals", staticmethod(lambda _h, _f: (90.0, 80.0)))
    monkeypatch.setattr(pa, "announce_stop", lambda *_a: None)
    monkeypatch.setattr(pa, "announce_appearance", lambda *_a: None)

    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(
            _base_argv("--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"),
            observer=obs,
        ),
        daemon=True,
    )
    t.start()
    try:
        # While same-PID sibling HWND 43 is in front, report waiting/unfocused
        assert _wait_until(
            lambda: any(
                ev.get("status") == "waiting" and ev.get("reason") == "unfocused"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
        # Switch foreground to real game HWND 42
        rec["user32"].fg_hwnd = 42
        assert _wait_until(
            lambda: any(ev.get("status") == "ready" for ev in obs.of_kind("macro_feedback")),
            timeout=2.0,
        )
        time.sleep(0.03)
        # Press C (0x43) -> low jump-throw fires alt+a
        rec["key_states"][0x43] = True
        assert _wait_until(lambda: obs.of_kind("assist") == [{"sent": "macro_normal"}], timeout=2.0)
        assert ("down", "alt") in rec["calls"] and ("down", "a") in rec["calls"]
        cfg_ev = next(ev for ev in obs.of_kind("macro_feedback") if ev.get("status") == "config")
        assert cfg_ev["platform"] == "win32"
        assert cfg_ev["trigger_vks"] == {"normal": [0x43], "high": [0x56]}
        rec["key_states"][0x43] = False

        # Cooldown then V (0x56) -> high jump-throw fires
        time.sleep(0.85)
        rec["key_states"][0x56] = True
        assert _wait_until(lambda: len(obs.of_kind("assist")) == 2, timeout=2.0)
        assert obs.of_kind("assist")[1] == {"sent": "macro_high"}
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()
    assert rec["held"] == []


def test_windows_synthetic_echo_after_macro_does_not_overwrite_last_cast(monkeypatch):
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42, forbid_input=False)
    monkeypatch.setattr(context, "is_running", False)
    monkeypatch.setattr(context, "lie_detector_active", False)
    monkeypatch.setattr(context, "is_paused", False)
    monkeypatch.setattr(pa, "ProfileWarningStrategy", lambda _c: SimpleNamespace(waiting=False, poll=lambda _f: (False, 0.0)))
    monkeypatch.setattr(pa, "AppearanceWatch", lambda _p: SimpleNamespace(hit=None, poll=lambda _f, _t: False))
    monkeypatch.setattr(pa, "HealthBarReader", lambda: object())
    monkeypatch.setattr(pa.V10Pipeline, "read_vitals", staticmethod(lambda _h, _f: (90.0, 80.0)))
    monkeypatch.setattr(pa, "announce_stop", lambda *_a: None)
    monkeypatch.setattr(pa, "announce_appearance", lambda *_a: None)

    now = time.monotonic()
    prev = BuffTimers({"haste": 300.0, "booster": 100.0})
    prev._next_due["haste"] = now + 300.0
    prev._next_due["booster"] = now + 300.0
    obs = _FakeObserver(
        resume_support=pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 100, prev, now - 5.0)
    )
    # Model a single, observed echo 15 ms into the guard. Sleeping 15 ms
    # on the test thread can otherwise hold Alt beyond the guard under load.
    local = threading.local()
    echo_seen = threading.Event()
    echo_times = []
    forward, build_reader = obs.event, pa._build_activity_reader

    def clock():
        local.last = getattr(local, "frozen", time.monotonic())
        return local.last

    def event(kind, **payload):
        if kind == "assist" and payload.get("sent") == "macro_normal":
            local.frozen = local.last + .015
            echo_times.append(local.frozen)
            rec["key_states"][0x43] = False
            rec["key_states"][0x12] = True
        forward(kind, **payload)

    def instrument_reader(*args, **kw):
        read = build_reader(*args, **kw)

        def poll():
            busy = read()
            if busy and getattr(local, "frozen", None) is not None:
                echo_seen.set()
            return busy

        return poll

    monkeypatch.setattr(pa, "monotonic", clock)
    monkeypatch.setattr(pa, "_build_activity_reader", instrument_reader)
    monkeypatch.setattr(obs, "event", event)
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--jump-macros", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(
            lambda: any(ev.get("status") == "ready" for ev in obs.of_kind("macro_feedback")),
            timeout=2.0,
        )
        time.sleep(0.03)
        # Simulate synthetic alt key echo lingering right after macro finishes
        rec["key_states"][0x43] = True
        assert _wait_until(lambda: obs.of_kind("assist") == [{"sent": "macro_normal"}], timeout=2.0)
        assert echo_seen.wait(timeout=2.0)
        echo_started, = echo_times
        rec["key_states"][0x12] = False
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()
    final_last_cast = obs.of_kind("final")[0]["support"]["last_cast"]
    assert final_last_cast is not None and now < final_last_cast < echo_started


def test_windows_non_unique_window_reports_waiting_reason(monkeypatch):
    windows = {
        42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False},
        99: {"pid": 200, "title": "MapleStory", "visible": True, "iconic": False},
    }
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42, pids_by_proc={"maplestory": {100}}, forbid_input=False)
    monkeypatch.setattr(context, "is_running", False)
    monkeypatch.setattr(context, "lie_detector_active", False)
    monkeypatch.setattr(context, "is_paused", False)
    monkeypatch.setattr(pa, "ProfileWarningStrategy", lambda _c: SimpleNamespace(waiting=False, poll=lambda _f: (False, 0.0)))
    monkeypatch.setattr(pa, "AppearanceWatch", lambda _p: SimpleNamespace(hit=None, poll=lambda _f, _t: False))
    monkeypatch.setattr(pa, "HealthBarReader", lambda: object())
    monkeypatch.setattr(pa.V10Pipeline, "read_vitals", staticmethod(lambda _h, _f: (90.0, 80.0)))
    monkeypatch.setattr(pa, "announce_stop", lambda *_a: None)
    monkeypatch.setattr(pa, "announce_appearance", lambda *_a: None)

    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(
            _base_argv("--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"),
            observer=obs,
        ),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(
            lambda: any(ev.get("status") == "ready" for ev in obs.of_kind("macro_feedback")),
            timeout=2.0,
        )
        # Drop focus and introduce a second matching MapleStory process -> window_not_unique on return
        rec["user32"].fg_hwnd = 0
        assert _wait_until(
            lambda: any(
                ev.get("status") == "waiting" and ev.get("reason") == "unfocused"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
        rec["ww"].pids_by_proc["maplestory"] = {100, 200}
        rec["user32"].fg_hwnd = 42
        assert _wait_until(
            lambda: any(
                ev.get("status") == "waiting" and ev.get("reason") == "window_not_unique"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()


def test_aborted_jump_timeout_emits_diagnostic_feedback(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    orig_runner = pa.ManualJumpRunner

    class _SlowJumpRunner(orig_runner):
        def fire(self, mode):
            self.last_outcome = {
                "mode": mode,
                "status": "aborted",
                "stage": "timeout",
                "elapsed_ms": 95.0,
                "timeout_ms": 85.0,
                "attack_press_time": None,
            }
            return True, None

    monkeypatch.setattr(pa, "ManualJumpRunner", _SlowJumpRunner)
    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(
            _base_argv("--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"),
            observer=obs,
        ),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(
            lambda: any(ev.get("status") == "ready" for ev in obs.of_kind("macro_feedback")),
            timeout=2.0,
        )
        time.sleep(0.03)
        harness.key_states[8] = True
        assert _wait_until(
            lambda: any(
                ev.get("status") == "rejected" and ev.get("reason") == "aborted_timeout"
                for ev in obs.of_kind("macro_feedback")
            ),
            timeout=2.0,
        )
        assert obs.of_kind("assist") == []
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()


def test_manual_jump_standalone_resolves_special_triggers_and_vk_zero(monkeypatch):
    # Verify tools/manual_jump.py stays free of legacy 620ms/manual_repeat_ms and resolves via _resolve_key_vks
    src = (REPO_ROOT / "tools/manual_jump.py").read_text(encoding="utf-8")
    assert "manual_repeat_ms" not in src and "620" not in src

    harness = _FakeHarness(monkeypatch, key_map={"a": 0, "c": 8, "v": 9})
    harness.special_vks.update({"shift_l": 56, "page_up": 116})
    sys.modules["pynput.keyboard"].Key.__members__ = {
        name: SimpleNamespace(value=SimpleNamespace(vk=vk))
        for name, vk in harness.special_vks.items()
    }
    vks = pa._resolve_key_vks("a", harness.key_map)
    assert vks == (0,)
    assert pa._resolve_key_vks("left_shift", harness.key_map) == (56,)
    assert pa._resolve_key_vks("page_up", harness.key_map) == (116,)

    # Exercise manual_jump.run() end-to-end with vk=0 trigger ('a') via monkeypatched Quartz/capture/input
    orig_cfg = mj.manual_jump_config
    monkeypatch.setattr(
        mj,
        "manual_jump_config",
        lambda profile: dict(orig_cfg(profile), triggers={"normal": "a", "high": "page_up"}),
    )
    fake_cap_mod = sys.modules["src.capture.macos"]
    monkeypatch.setattr(mj, "initial_capture", lambda *_a, **_kw: np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))
    monkeypatch.setattr(mj, "ProfileWarningStrategy", lambda _c: SimpleNamespace(
        waiting=False, poll=lambda _f: (False, 0.0), invalidate=lambda: None))
    monkeypatch.setattr(mj, "AppearanceWatch", lambda _p: SimpleNamespace(hit=None, poll=lambda _f, _t: False))
    monkeypatch.setattr(mj, "HealthBarReader", lambda: object())
    monkeypatch.setattr(mj.V10Pipeline, "read_vitals", staticmethod(lambda _h, _f: (90.0, 80.0)))
    monkeypatch.setattr(mj, "announce_stop", lambda *_a: None)
    monkeypatch.setattr(mj, "announce_appearance", lambda *_a: None)

    class _FakeFocus:
        def __init__(self, _w) -> None:
            pass

        def _resolve_hotkey_vk(self, path, _d, _f):
            return harness.stop_vks.get(path, 0)

        def _is_key_pressed(self, vk):
            return bool(harness.key_states.get(vk, False))

    monkeypatch.setattr(mj, "FocusGuard", _FakeFocus)
    fired = threading.Event()
    harness.keys.on_key_down = lambda k: fired.set() if k == "a" else None

    def _trigger_after_first_grab(n):
        if n == 2:
            harness.key_states[0] = True
        if fired.is_set():
            harness.key_states[109] = True  # stop hotkey
        return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    harness.grab_hook = _trigger_after_first_grab
    assert fake_cap_mod is sys.modules["src.capture.macos"]
    mj.run(SimpleNamespace(profile="mscw_classic", job="assassin", character="assassin_main", seconds=5))
    assert fired.is_set()
    assert ("down", "alt") in harness.keys.calls and ("down", "a") in harness.keys.calls
    assert harness.keys.held == []
