"""Offline tests for tools.patrol_assist and BuffTimers snapshot/restore."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.core.config import config
from src.core.context import context
from src.decision.buff_timers import BuffTimers
from tools import patrol_assist as pa

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PROFILE = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


class _FakeObserver:
    def __init__(self, resume_support=None) -> None:
        self.resume_support = resume_support
        self.events: list[tuple[str, dict]] = []
        self.decisions: list[tuple[dict, object]] = []
        self._stop: str | None = None
        self._lock = threading.Lock()

    def stop_reason(self) -> str | None:
        with self._lock:
            return self._stop

    def set_stop(self, reason: str | None) -> None:
        with self._lock:
            self._stop = reason

    def event(self, kind: str, **payload) -> None:
        with self._lock:
            self.events.append((kind, dict(payload)))

    def decision(self, row: dict, frame=None) -> None:
        with self._lock:
            self.decisions.append((dict(row), frame))

    def of_kind(self, kind: str) -> list[dict]:
        with self._lock:
            return [payload for k, payload in self.events if k == kind]


class _FakeKeys:
    def __init__(self, on_key_down=None) -> None:
        self.calls: list[tuple] = []
        self.held: list[str] = []
        self.on_key_down = on_key_down
        self._lock = threading.Lock()

    def key_down(self, key: str) -> None:
        with self._lock:
            self.calls.append(("down", key))
            if key not in self.held:
                self.held.append(key)
        if self.on_key_down is not None:
            self.on_key_down(key)

    def key_up(self, key: str) -> None:
        with self._lock:
            self.calls.append(("up", key))
            if key in self.held:
                self.held.remove(key)

    def release_all(self) -> None:
        with self._lock:
            self.calls.append(("release_all",))
            self.held.clear()


class _FakeHarness:
    """Install completely fake Quartz, pynput, capture, input, and safety guards."""

    def __init__(
        self,
        monkeypatch,
        *,
        window_id: int = 42,
        pid: int = 777,
        focused: bool = True,
        screen_ok: bool = True,
        post_ok: bool = True,
        listen_ok: bool = True,
        hp: float | None = 85.0,
        mp: float | None = 70.0,
        warning_hit: bool = False,
        appearance_hit: dict | None = None,
        hotkey_down: bool = False,
        forbid_input_import: bool = False,
        on_key_down=None,
        grab_hook=None,
        frame_shape: tuple[int, int, int] = (796, 1366, 3),
        key_map: dict[str, int] | None = None,
    ) -> None:
        self.window_id = window_id
        self.pid = pid
        self.focused = focused
        self.alive_window_id = window_id
        self.alive_pid = pid
        self.capture_hwnd = window_id
        self.screen_ok = screen_ok
        self.post_ok = post_ok
        self.listen_ok = listen_ok
        self.hp = hp
        self.mp = mp
        self.warning_hit = warning_hit
        self.appearance_hit = appearance_hit
        self.hotkey_down = hotkey_down
        self.key_states: dict[int, bool] = {}
        self.grab_count = 0
        self.focus_window_calls = 0
        self.input_init_count = 0
        self.grab_hook = grab_hook
        self.frame_shape = frame_shape
        self.keys = _FakeKeys(on_key_down=on_key_down)
        self.alarms: list[str] = []
        self.announced_stops: list[tuple[str, str]] = []
        self.announced_appearances: list[dict] = []
        self.key_map = key_map or {
            "a": 0, "c": 8, "v": 9, "1": 18, "2": 19, "4": 21, "5": 23,
        }
        self.special_vks = {
            "alt": 58, "alt_l": 58, "alt_r": 61,
            "ctrl": 59, "ctrl_l": 59, "ctrl_r": 62,
            "shift": 56, "shift_l": 56, "shift_r": 60,
            "f9": 101, "f10": 109,
        }
        self.stop_vks = {"safety.focus_guard.pause_hotkey": 101, "safety.focus_guard.terminate_hotkey": 109}
        harness = self

        # Always route this Quartz harness through its fake macOS adapters.
        # On a Windows test host the real Win32 polling path must stay untouched.
        from tools import patrol_platform
        monkeypatch.setattr(patrol_platform, "is_windows", lambda: False)
        fake_quartz = types.ModuleType("Quartz")
        fake_quartz.kCGEventSourceStateCombinedSessionState = 1
        fake_quartz.CGPreflightScreenCaptureAccess = lambda: harness.screen_ok
        fake_quartz.CGPreflightPostEventAccess = lambda: harness.post_ok
        fake_quartz.CGPreflightListenEventAccess = lambda: harness.listen_ok
        fake_quartz.CGEventSourceKeyState = lambda _state, vk: bool(harness.key_states.get(vk, False))
        monkeypatch.setitem(sys.modules, "Quartz", fake_quartz)

        # Fake pynput modules
        fake_pynput = types.ModuleType("pynput")
        fake_util = types.ModuleType("pynput._util")
        fake_darwin = types.ModuleType("pynput._util.darwin")
        fake_darwin.get_unicode_to_keycode_map = lambda: dict(harness.key_map)
        fake_kb = types.ModuleType("pynput.keyboard")
        fake_kb.Key = SimpleNamespace(
            __members__={
                name: SimpleNamespace(value=SimpleNamespace(vk=vk))
                for name, vk in harness.special_vks.items()
            }
        )
        monkeypatch.setitem(sys.modules, "pynput", fake_pynput)
        monkeypatch.setitem(sys.modules, "pynput._util", fake_util)
        monkeypatch.setitem(sys.modules, "pynput._util.darwin", fake_darwin)
        monkeypatch.setitem(sys.modules, "pynput.keyboard", fake_kb)

        # Fake capture modules
        fake_capture = types.ModuleType("src.capture.macos")

        class _FakeCapturer:
            def __init__(self) -> None:
                self.hwnd = harness.capture_hwnd
                self.request_started_at = None

            def find_window(self):
                return harness.window_id

            def focus_window(self, _hwnd):
                harness.focus_window_calls += 1
                raise AssertionError("manual mode must never steal window focus")

            def grab_frame(self):
                harness.grab_count += 1
                self.hwnd = harness.capture_hwnd
                if harness.grab_hook is not None:
                    return harness.grab_hook(harness.grab_count)
                return np.zeros(harness.frame_shape, dtype=np.uint8)

        fake_capture.MacOSCapturer = _FakeCapturer
        monkeypatch.setitem(sys.modules, "src.capture.macos", fake_capture)

        fake_win = types.ModuleType("src.capture.macos_window")
        fake_win.window_by_id = lambda wid: (
            SimpleNamespace(window_id=wid, pid=harness.alive_pid, layer=0, width=1366, height=796)
            if wid == harness.alive_window_id
            else None
        )
        fake_win.is_window_focused = lambda wid, pid, *, detail=None: (
            harness.focused and wid == harness.alive_window_id and pid == harness.alive_pid
        )
        fake_win.visible_windows = lambda: (
            [SimpleNamespace(window_id=harness.alive_window_id, pid=harness.alive_pid, layer=0, width=1366, height=796)]
            if harness.alive_window_id is not None
            else []
        )
        monkeypatch.setitem(sys.modules, "src.capture.macos_window", fake_win)

        # Fake input module (or forbid import in read-only tests)
        fake_input = types.ModuleType("src.input.macos")

        class _FakeMacOSInput:
            def __init__(self) -> None:
                if forbid_input_import:
                    raise AssertionError("read-only mode must never initialize MacOSInput")
                harness.input_init_count += 1

            def key_down(self, key: str) -> None:
                harness.keys.key_down(key)

            def key_up(self, key: str) -> None:
                harness.keys.key_up(key)

            def release_all(self) -> None:
                harness.keys.release_all()

        fake_input.MacOSInput = _FakeMacOSInput
        monkeypatch.setitem(sys.modules, "src.input.macos", fake_input)

        # Fake FocusGuard
        class _FakeFocusGuard:
            def __init__(self, _window) -> None:
                pass

            def _resolve_hotkey_vk(self, path, _default, _fallback):
                return harness.stop_vks.get(path, 0)

            def _is_key_pressed(self, vk):
                return bool(harness.hotkey_down or harness.key_states.get(vk, False))

        monkeypatch.setattr(pa, "FocusGuard", _FakeFocusGuard)

        # Fake warning & appearance & health
        class _FakeWarning:
            def __init__(self, _cfg) -> None:
                self.waiting = False

            def poll(self, _frame):
                return (harness.warning_hit, 1.0 if harness.warning_hit else 0.0)

        class _FakeAppearance:
            def __init__(self, _profile) -> None:
                self.hit = None

            def poll(self, _frame, _at):
                if harness.appearance_hit is not None:
                    self.hit = dict(harness.appearance_hit)
                    return True
                return False

        class _FakeLieDetectorGuard:
            def __init__(self, input_ctrl=None) -> None:
                self.input_ctrl = input_ctrl

            def trigger_alarm(self, source="manual", confidence=1.0) -> None:
                harness.alarms.append(source)
                if self.input_ctrl is not None:
                    self.input_ctrl.release_all()
                context.lie_detector_active = True
                context.is_paused = True

        monkeypatch.setattr(pa, "ProfileWarningStrategy", _FakeWarning)
        monkeypatch.setattr(pa, "AppearanceWatch", _FakeAppearance)
        monkeypatch.setattr(pa, "LieDetectorGuard", _FakeLieDetectorGuard)
        monkeypatch.setattr(pa, "HealthBarReader", lambda: object())
        monkeypatch.setattr(pa.V10Pipeline, "read_vitals", staticmethod(lambda _hud, _frame: (harness.hp, harness.mp)))
        monkeypatch.setattr(pa, "announce_appearance", lambda hit: harness.announced_appearances.append(hit))
        monkeypatch.setattr(pa, "announce_stop", lambda task, reason: harness.announced_stops.append((task, reason)))

        # Ensure clean context state per test
        monkeypatch.setattr(context, "is_running", False)
        monkeypatch.setattr(context, "lie_detector_active", False)
        monkeypatch.setattr(context, "is_paused", False)


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _base_argv(*extra: str, job: str = "assassin", character: str = "assassin_main", mode: str = "--execute") -> list[str]:
    return ["--profile", "mscw_classic", "--job", job, "--character", character, mode, *extra]


# ---------------------------------------------------------------------------
# BuffTimers / make_support / restore_support
# ---------------------------------------------------------------------------

def test_buff_timers_snapshot_restore_and_backward_compatibility():
    timers = BuffTimers({"haste": 300.0, "booster": 100.0})
    snap0 = timers.snapshot()
    assert snap0 == {"next_due": {"haste": None, "booster": None}, "blocked_until": None}
    json.dumps(snap0, allow_nan=False)

    assert timers.due(10.0) == "haste"
    timers.sent("haste", 10.0, 0.8)
    assert timers.due(10.5) is None
    assert timers.due(10.8) == "booster"
    snap1 = timers.snapshot()
    assert snap1 == {"next_due": {"haste": 310.0, "booster": None}, "blocked_until": 10.8}
    json.dumps(snap1, allow_nan=False)

    restored = BuffTimers({"haste": 300.0, "booster": 100.0})
    restored.restore(snap1)
    assert restored.due(10.7) is None
    assert restored.due(10.8) == "booster"
    restored.sent("booster", 10.8, 0.8)
    assert restored.due(110.79) is None
    assert restored.due(110.8) == "booster"
    assert restored.due(309.99) == "booster"
    assert restored.due(310.0) == "haste"

    # Atomic rejection on invalid snapshot
    bad = {"next_due": {"haste": float("nan"), "booster": 200.0}, "blocked_until": 5.0}
    with pytest.raises(ValueError):
        restored.restore(bad)
    assert restored.blocked_until == pytest.approx(11.6)


def test_make_and_restore_support_positional_disabled_and_strict_binding():
    timers = BuffTimers({"haste": 300.0, "booster": 100.0})
    timers.sent("haste", 10.0, 0.8)
    timers.sent("booster", 11.0, 0.8)
    snap = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, timers, 12.5)
    assert snap["profile"] == "mscw_classic"
    assert snap["job"] == "assassin"
    assert snap["character"] == "assassin_main"
    assert snap["window"] == 42
    assert snap["pid"] == 777
    assert snap["last_cast"] == 12.5
    encoded = json.dumps(snap, allow_nan=False)
    decoded = json.loads(encoded)

    # Restore with haste disabled (only booster active)
    partial = BuffTimers({"booster": 100.0})
    last_cast = pa.restore_support(decoded, "mscw_classic", "assassin", "assassin_main", 42, 777, partial)
    assert last_cast == 12.5
    assert partial.due(11.79) is None
    assert partial.due(110.99) is None
    assert partial.due(111.0) == "booster"

    # Restore with all buffs disabled (timers=None)
    assert pa.restore_support(decoded, "mscw_classic", "assassin", "assassin_main", 42, 777, None) == 12.5

    # None snapshot returns None without altering timers
    fresh = BuffTimers({"haste": 300.0})
    assert pa.restore_support(None, "mscw_classic", "assassin", "assassin_main", 42, 777, fresh) is None
    assert fresh.due(0.0) == "haste"

    # None timers / None last_cast
    empty_snap = pa.make_support("mscw_classic", "magician", "shiftgolf", 42, 777, None, None)
    json.dumps(empty_snap, allow_nan=False)
    assert empty_snap["buffs"] is None and empty_snap["last_cast"] is None

    # Strict identity & finiteness checks (do not mutate target timers on failure)
    target = BuffTimers({"haste": 300.0, "booster": 100.0})
    for bad_args in (
        ("other", "assassin", "assassin_main", 42, 777),
        ("mscw_classic", "magician", "assassin_main", 42, 777),
        ("mscw_classic", "assassin", "shiftgolf", 42, 777),
        ("mscw_classic", "assassin", "assassin_main", 99, 777),
        ("mscw_classic", "assassin", "assassin_main", 42, 888),
        ("mscw_classic", "assassin", "assassin_main", True, 777),
    ):
        with pytest.raises(ValueError):
            pa.restore_support(decoded, *bad_args, target)
    assert target.due(0.0) == "haste"

    for bad_num in (float("nan"), float("inf"), float("-inf"), True, "12.5"):
        with pytest.raises(ValueError):
            pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, None, bad_num)
        bad_snap = dict(decoded, last_cast=bad_num)
        with pytest.raises(ValueError):
            pa.restore_support(bad_snap, "mscw_classic", "assassin", "assassin_main", 42, 777, target)


# ---------------------------------------------------------------------------
# load_macro_config / macro_reader
# ---------------------------------------------------------------------------

def test_load_macro_config_and_rejects_non_throw():
    raw_copy = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    cfg = pa.load_macro_config(raw_copy, "assassin", "assassin_main")
    assert raw_copy == RAW_PROFILE
    assert cfg["triggers"] == {"normal": "c", "high": "v"}
    assert cfg["combos"]["high"]["delay_ms"] > cfg["combos"]["normal"]["delay_ms"]
    assert cfg["repeat_sec"] == pytest.approx(0.8)

    with pytest.raises(ValueError, match="direct"):
        pa.load_macro_config(raw_copy, "magician", "shiftgolf")


def test_macro_reader_release_first_last_pressed_wins_and_vk_zero(monkeypatch):
    harness = _FakeHarness(monkeypatch, key_map={"a": 0, "c": 8, "v": 9})
    cfg = {"triggers": {"normal": "c", "high": "v"}}
    reader = pa.macro_reader(cfg, [101, 109])

    # Pre-held trigger at startup must be released first
    harness.key_states[8] = True
    assert reader() is None
    harness.key_states[8] = False
    assert reader() is None

    # Press normal, then also hold high -> last pressed wins
    harness.key_states[8] = True
    assert reader() == "normal"
    harness.key_states[9] = True
    assert reader() == "high"
    # Release high -> falls back to still-held normal
    harness.key_states[9] = False
    assert reader() == "normal"

    # Reuse the original keyboard mapping after focus loss, but re-arm all keys.
    reader.reset()
    assert reader() is None and reader.reserved_vks == {8, 9}
    # The replacement process also requires release even if still held.
    rebuilt = pa.macro_reader(cfg, [101, 109])
    assert rebuilt() is None
    harness.key_states[8] = False
    assert rebuilt() is None
    harness.key_states[8] = True
    assert rebuilt() == "normal"

    # macOS virtual keycode 0 ('a') works cleanly
    reader_zero = pa.macro_reader({"triggers": {"normal": "a", "high": "v"}}, [101, 109])
    assert reader_zero() is None
    harness.key_states[0] = True
    assert reader_zero() == "normal"

    # Errors on missing permission, shared keycode, or stop hotkey conflict
    with pytest.raises(RuntimeError, match="Emergency"):
        pa.macro_reader({"triggers": {"normal": "c", "high": "v"}}, [8, 109])
    with pytest.raises(ValueError, match="distinct"):
        pa.macro_reader({"triggers": {"normal": "c", "high": "c"}}, [101, 109])
    harness.key_map["v"] = 8
    with pytest.raises(RuntimeError, match="share"):
        pa.macro_reader(cfg, [101, 109])
    harness.listen_ok = False
    with pytest.raises(RuntimeError, match="输入监控权限"):
        pa.macro_reader(cfg, [101, 109])


# ---------------------------------------------------------------------------
# Strict CLI & profile isolation & permissions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_args", [
    _base_argv("--seconds", "30"),
    _base_argv("--attack-key", "jump+a"),
    _base_argv("--attack-reach", "300"),
    _base_argv("--floor-strategy", "same"),
    _base_argv("--stationary"),
    _base_argv("--predict-attacks"),
    _base_argv("--one-shot"),
    _base_argv("--no-pet-food"),
    _base_argv("--output", "/tmp/out"),
    _base_argv("--scene", "test"),
    ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main"],
    ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main", "--execute", "--read-only"],
    _base_argv("--exec"),
])
def test_run_manual_rejects_disallowed_flags(bad_args):
    with pytest.raises(SystemExit):
        pa.run_manual(bad_args, observer=_FakeObserver())


def test_read_only_never_initializes_input_and_preserves_support(monkeypatch):
    harness = _FakeHarness(monkeypatch, forbid_input_import=True, post_ok=False, listen_ok=False)
    orig_user_path, orig_cfg = config.user_path, config._config
    obs = _FakeObserver()
    clock = _FakeClock(50.0)
    monkeypatch.setattr(pa, "monotonic", clock)

    def stop_on_second_grab(n):
        if n >= 2:
            obs.set_stop("paused")
        return np.zeros((796, 1366, 3), dtype=np.uint8)

    harness.grab_hook = stop_on_second_grab
    pa.run_manual(_base_argv("--jump-macros", mode="--read-only"), observer=obs)

    assert config.user_path == orig_user_path and config._config is orig_cfg
    assert harness.input_init_count == 0
    assert harness.focus_window_calls == 0
    assert obs.of_kind("manual") == [{"focused": True}]
    assert obs.of_kind("assist") == []
    assert len(obs.decisions) >= 1
    assert obs.decisions[0][0]["hp"] == 85.0
    finals = obs.of_kind("final")
    assert len(finals) == 1 and finals[0]["reason"] == "paused" and finals[0]["elapsed"] == 0
    assert finals[0]["support"]["window"] == 42 and finals[0]["support"]["pid"] == 777
    assert harness.alarms == []
    assert harness.announced_stops == []
    assert context.lie_detector_active is False and context.is_paused is False


def test_no_macro_no_buff_standby_skips_input_monitoring_permission(monkeypatch):
    harness = _FakeHarness(monkeypatch, listen_ok=False, post_ok=True)
    obs = _FakeObserver()
    harness.grab_hook = lambda n: (obs.set_stop("paused") if n >= 1 else None) or np.zeros((796, 1366, 3), dtype=np.uint8)

    pa.run_manual(_base_argv(job="magician", character="shiftgolf", mode="--execute"), observer=obs)
    assert obs.of_kind("final")[0]["reason"] == "paused"

    # Assassin with all buffs disabled and no jump-macros also needs no ListenEventAccess
    obs2 = _FakeObserver()
    harness.grab_hook = lambda n: (obs2.set_stop("paused") if n >= 1 else None) or np.zeros((796, 1366, 3), dtype=np.uint8)
    pa.run_manual(_base_argv("--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"), observer=obs2)
    assert obs2.of_kind("final")[0]["reason"] == "paused"


def test_resume_support_rejects_window_change_without_emitting_session(monkeypatch):
    harness = _FakeHarness(monkeypatch, window_id=42, pid=777)
    bad = pa.make_support("mscw_classic", "assassin", "assassin_main", 99, 777, None, 10.0)
    obs = _FakeObserver(resume_support=bad)
    with pytest.raises(ValueError, match="window"):
        pa.run_manual(_base_argv(mode="--execute"), observer=obs)
    assert obs.events == []
    assert harness.grab_count == 0
    assert harness.input_init_count == 0

    bad_pid = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 999, None, 10.0)
    obs2 = _FakeObserver(resume_support=bad_pid)
    with pytest.raises(ValueError, match="pid"):
        pa.run_manual(_base_argv(mode="--read-only"), observer=obs2)
    assert obs2.events == []


# ---------------------------------------------------------------------------
# Focus loss during high-jump delay, recovery release-first, no background grab
# ---------------------------------------------------------------------------

def test_focus_loss_aborts_high_jump_delay_and_requires_release_on_return(monkeypatch):
    high_vk = 9
    attack_key_down = threading.Event()
    jump_pressed = threading.Event()
    harness = None

    def on_key_down(key: str) -> None:
        if key == "alt":
            jump_pressed.set()
            # Drop focus right after jump-down, during the 325ms high-jump takeoff delay
            harness.focused = False
        elif key == "a":
            attack_key_down.set()

    harness = _FakeHarness(monkeypatch, focused=False, on_key_down=on_key_down)
    obs = _FakeObserver()
    started = threading.Event()

    def runner_thread():
        started.set()
        pa.run_manual(
            _base_argv("--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"),
            observer=obs,
        )

    t = threading.Thread(target=runner_thread, daemon=True)
    t.start()
    assert started.wait(1.0)
    assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": False}])
    assert harness.grab_count == 0  # No background frame capture while unfocused

    # Bring focus back with high trigger released first, then hold high trigger
    harness.focused = True
    assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": False}, {"focused": True}])
    time.sleep(0.05)  # Allow actuator loop to arm trigger while released
    harness.key_states[high_vk] = True

    assert jump_pressed.wait(1.0)
    assert _wait_until(lambda: obs.of_kind("manual")[-1] == {"focused": False})
    time.sleep(0.05)
    assert not attack_key_down.is_set()
    assert harness.keys.held == []
    assert ("release_all",) in harness.keys.calls
    assert obs.of_kind("assist") == []
    grabs_before_standby = harness.grab_count
    time.sleep(0.08)
    assert harness.grab_count == grabs_before_standby  # Still no background grabs

    # Return focus while STILL holding high trigger -> must NOT fire until released
    harness.focused = True
    assert _wait_until(lambda: obs.of_kind("manual")[-1] == {"focused": True})
    calls_at_return = len(harness.keys.calls)
    time.sleep(0.1)
    # A cleanup release may race the GUI's focus event. A new DOWN while the
    # old trigger is still held would be a genuine re-arm bug.
    assert all(call == ("release_all",) for call in harness.keys.calls[calls_at_return:])
    assert not harness.keys.held and not attack_key_down.is_set()
    assert obs.of_kind("assist") == []

    # Release and press again -> fires cleanly and completes
    harness.keys.on_key_down = None
    harness.key_states[high_vk] = False
    time.sleep(0.04)
    harness.key_states[high_vk] = True
    assert _wait_until(lambda: obs.of_kind("assist") == [{"sent": "macro_high"}], timeout=2.0)

    obs.set_stop("paused")
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert obs.of_kind("final")[0]["reason"] == "paused"
    assert harness.keys.held == []
    assert harness.alarms == []


# ---------------------------------------------------------------------------
# Cross-segment buff preservation, macro priority, activity gap
# ---------------------------------------------------------------------------

def test_cross_segment_buffs_not_reset_and_macro_not_crowded(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    # Seed timers as if haste was just cast (not due for 300s) and booster is due now
    now = time.monotonic()
    prev_timers = BuffTimers({"haste": 300.0, "booster": 100.0})
    prev_timers.sent("haste", now - 2.0, 0.8)
    prev_timers._next_due["booster"] = now - 5.0
    prev_support = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, prev_timers, now - 2.0)

    obs = _FakeObserver(resume_support=prev_support)
    # Pre-arm normal trigger as released, then hold c quickly
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--jump-macros", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    # Booster should fire once (haste must NOT be recast)
    assert _wait_until(lambda: len(obs.of_kind("assist")) == 1, timeout=2.0)
    assert obs.of_kind("assist")[0] == {"sent": "buff_booster"}

    # Physical attack held delays future buff/doesn't interfere; check outgoing snapshot keeps haste due time
    obs.set_stop("paused")
    t.join(timeout=2.0)
    assert not t.is_alive()
    final = obs.of_kind("final")[0]
    assert final["reason"] == "paused"
    assert final["support"]["buffs"]["next_due"]["haste"] == pytest.approx(prev_timers._next_due["haste"])
    assert final["support"]["buffs"]["next_due"]["booster"] > now + 90.0


def test_buff_does_not_crowd_held_macro_and_fires_after_release(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    now = time.monotonic()
    prev_timers = BuffTimers({"haste": 300.0, "booster": 100.0})
    # Wait for an actual trigger poll. Loading the profile can itself take
    # longer than 100 ms, especially when checking two sets of bindings.
    polled = threading.Event()
    ready = []
    due = BuffTimers.due

    def observed_due(timers, at):
        if not ready:
            ready.append(timers)
            polled.set()
        return due(timers, at)

    monkeypatch.setattr(BuffTimers, "due", observed_due)
    prev_timers._next_due["haste"] = now + 300.0
    prev_timers._next_due["booster"] = now + 500.0
    obs = _FakeObserver(
        resume_support=pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, prev_timers, now - 1.0)
    )
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--jump-macros", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    try:
        assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": True}], timeout=2.0)
        assert polled.wait(2.0)
        harness.key_states[8] = True
        assert _wait_until(lambda: obs.of_kind("assist"), timeout=2.0)
        ready[0]._next_due["haste"] = time.monotonic()
        assert _wait_until(lambda: len(obs.of_kind("assist")) >= 2, timeout=3.0)
        assert all(ev["sent"] == "macro_normal" for ev in obs.of_kind("assist"))
        harness.key_states[8] = False
        assert _wait_until(lambda: any(ev["sent"] == "buff_haste" for ev in obs.of_kind("assist")), timeout=3.0)
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.0)
    assert not t.is_alive()


def test_buff_respects_physical_attack_key_and_releases_on_focus_loss(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    # Hold physical basic attack (ctrl = 59) before loop starts
    harness.key_states[59] = True
    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--disable-buff", "booster", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": True}], timeout=2.0)
    time.sleep(0.15)
    assert obs.of_kind("assist") == []

    # Release ctrl, wait briefly -> still locked by after_attack_sec, then fires haste
    harness.key_states[59] = False
    time.sleep(0.2)
    assert obs.of_kind("assist") == []
    assert _wait_until(lambda: obs.of_kind("assist") == [{"sent": "buff_haste"}], timeout=2.0)

    obs.set_stop("paused")
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_buff_interrupted_by_focus_loss_does_not_advance_timer(monkeypatch):
    harness = None

    def on_key_down(key: str) -> None:
        if key == "1":
            harness.focused = False

    harness = _FakeHarness(monkeypatch, focused=True, on_key_down=on_key_down)
    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(_base_argv("--disable-buff", "booster", mode="--execute"), observer=obs),
        daemon=True,
    )
    t.start()
    assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": True}, {"focused": False}], timeout=2.0)
    assert harness.keys.held == []
    assert obs.of_kind("assist") == []
    obs.set_stop("paused")
    t.join(timeout=2.0)
    final = obs.of_kind("final")[0]
    assert final["support"]["buffs"]["next_due"]["haste"] is None


# ---------------------------------------------------------------------------
# Guard locks & stop reasons
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("setup_kind,expected_reason,expect_alarm,expect_appearance", [
    ("paused", "paused", False, False),
    ("takeover", "human_required", True, False),
    ("warning", "human_required", True, False),
    ("appearance", "appearance_alert", False, True),
    ("hotkey", "hotkey", False, False),
    ("health_low", "health", False, False),
    ("health_none", "health", False, False),
    ("context_lock", "interlock", False, False),
])
def test_stop_reasons_distinguish_pause_from_emergency_locks(
    monkeypatch, setup_kind, expected_reason, expect_alarm, expect_appearance
):
    harness = _FakeHarness(monkeypatch, focused=True)
    obs = _FakeObserver()
    if setup_kind == "paused":
        obs.set_stop("paused")
    elif setup_kind == "takeover":
        obs.set_stop("human_required")
    elif setup_kind == "warning":
        harness.warning_hit = True
    elif setup_kind == "appearance":
        harness.appearance_hit = {"template": "cap.png", "score": 0.99, "box": [0, 0, 10, 10], "mirrored": False}
    elif setup_kind == "hotkey":
        harness.hotkey_down = True
    elif setup_kind == "health_low":
        harness.hp = 25.0  # Same cutoff as automatic patrol.
    elif setup_kind == "health_none":
        harness.hp = None
    elif setup_kind == "context_lock":
        monkeypatch.setattr(context, "lie_detector_active", True)

    pa.run_manual(_base_argv("--disable-buff", "booster", mode="--execute"), observer=obs)
    finals = obs.of_kind("final")
    assert len(finals) == 1
    assert finals[0]["reason"] == expected_reason
    assert finals[0]["elapsed"] == 0
    if expected_reason == "health":
        event = next(p for p in obs.of_kind("macro_feedback") if p["status"] == "safety")
        assert event["reason"] == ("health_low" if setup_kind == "health_low" else "health_unreadable")
        assert event.get("hp") == harness.hp and event["cutoff"] == 25
    assert bool(harness.alarms) is expect_alarm
    assert bool(harness.announced_appearances) is expect_appearance
    if expected_reason == "paused":
        assert harness.announced_stops == []
        assert context.lie_detector_active is False
        assert context.is_paused is False


def test_manual_uses_the_automatic_profiles_health_cutoff(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True, hp=38.)
    obs = _FakeObserver()
    t = threading.Thread(target=lambda: pa.run_manual(_base_argv(mode="--read-only"), observer=obs), daemon=True)
    t.start()
    try:
        assert _wait_until(lambda: bool(obs.of_kind("manual")))
        assert t.is_alive()
        harness.hp = 25.
        t.join(timeout=2.)
        assert not t.is_alive() and obs.of_kind("final")[-1]["reason"] == "health"
        assert not harness.keys.calls
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.)


@pytest.mark.parametrize("flags,hp", [
    (("--hp-stop-pct", "10"), 10.),
    (("--no-hp-stop",), 0.),
])
def test_manual_health_override_preserves_zero_hp_stop(monkeypatch, flags, hp):
    harness = _FakeHarness(monkeypatch, hp=11.)
    obs = _FakeObserver()

    def step(n):
        if n >= 2:
            harness.hp = hp
        if n > 2:
            obs.set_stop("paused")
        return np.zeros(harness.frame_shape, dtype=np.uint8)

    harness.grab_hook = step
    pa.run_manual(_base_argv(*flags, job="magician", character="shiftgolf"), observer=obs)
    final, = obs.of_kind("final")
    assert harness.grab_count == 2 and final["reason"] == "health"
    assert not final["health_exit"]["attempted"] and not final["health_exit"]["pressed"]
    assert not any(op[0] == "down" for op in harness.keys.calls)


@pytest.mark.parametrize("flags", [
    ("--hp-stop-action", "town"),
    ("--hp-stop-action", "town", "--town-key", "u", "--hp-key", "u"),
    ("--hp-stop-action", "hide"),
])
def test_manual_health_exit_preflight_validates_actor_and_remapped_keys(monkeypatch, flags):
    harness = _FakeHarness(monkeypatch)
    with pytest.raises(ValueError):
        pa.run_manual(_base_argv(*flags, job="magician", character="shiftgolf"), observer=_FakeObserver())
    assert not harness.input_init_count and not harness.grab_count


@pytest.mark.parametrize("action", ["hide", "town"])
def test_manual_health_exit_handoff_after_release(monkeypatch, action):
    from src.decision import health_exit
    harness = _FakeHarness(monkeypatch, hp=10.)
    obs = _FakeObserver()
    calls = []

    def checked_exit(**kw):
        calls.append(kw["args"].hp_stop_action)
        assert kw["trigger_hp"] == kw["executor"].hp_min == 10
        assert kw["executor"].stopped.is_set() and kw["executor"].reason == "health"
        assert harness.keys.calls[-1] == ("release_all",) and not harness.keys.held
        assert kw["guard"]() is None
        assert kw["read_hp"](kw["cap"].grab_frame()) == 10.
        harness.focused = False
        assert kw["guard"]() == "focus"
        return dict(action=action, reason="focus", attempted=False, pressed=False)

    monkeypatch.setattr(health_exit, "run_health_exit", checked_exit)
    extra = ["--town-key", "u"] if action == "town" else []
    pa.run_manual(_base_argv("--hp-stop-pct", "10", "--hp-stop-action", action, *extra), observer=obs)
    final, = obs.of_kind("final")
    assert calls == [action] and final["reason"] == "health"
    assert final["health_exit"]["action"] == action and not final["health_exit"]["pressed"]
    assert not harness.focus_window_calls and not harness.keys.held


@pytest.mark.parametrize("veto", [
    "zero", "invalid", "read_only", "stale", "focus", "paused", "global_stop", "human_required", "ocr",
])
def test_manual_low_health_does_not_authorize_unsafe_exit(monkeypatch, veto):
    from src.decision import health_exit
    obs = _FakeObserver()
    harness = _FakeHarness(monkeypatch, hp={"zero": 0., "invalid": None}.get(veto, 10.))
    clock = _FakeClock()
    monkeypatch.setattr(pa, "monotonic", clock)
    monkeypatch.setattr(health_exit, "run_health_exit", lambda **_: pytest.fail("unexpected safety action"))
    original = obs.event

    def interrupt(kind, **payload):
        original(kind, **payload)
        if kind == "macro_feedback" and payload.get("status") == "safety":
            if veto == "stale":
                clock.advance(10.)
            elif veto == "focus":
                harness.focused = False
            elif veto in ("paused", "global_stop", "human_required"):
                obs.set_stop(veto)

    obs.event = interrupt
    if veto == "ocr":
        def pending(warning, _frame):
            warning.waiting = True
            return False, 0.
        monkeypatch.setattr(pa.ProfileWarningStrategy, "poll", pending)
    mode = "--read-only" if veto == "read_only" else "--execute"
    pa.run_manual(_base_argv("--hp-stop-pct", "10", "--hp-stop-action", "town",
                             "--town-key", "u", mode=mode), observer=obs)
    final, = obs.of_kind("final")
    assert not final["health_exit"]["attempted"] and not final["health_exit"]["pressed"]
    assert final["reason"] == (veto if veto in ("global_stop", "human_required") else "health")
    assert not any(op[0] == "down" for op in harness.keys.calls)
    assert bool(harness.alarms) == (veto == "human_required")


@pytest.mark.parametrize("second", ["low", "recovered", "foreign", "warning", "stop", "global_stop", "human_required"])
def test_manual_town_rechecks_after_release_and_never_assumes_arrival(monkeypatch, second):
    from src.decision import health_exit
    obs = _FakeObserver()
    interrupt = second in ("global_stop", "human_required")
    harness = _FakeHarness(monkeypatch, hp=10., on_key_down=(lambda _: obs.set_stop(second)) if interrupt else None)
    monkeypatch.setattr(pa.ProfileWarningStrategy, "detect",
                        lambda *_: (second == "warning", 1.), raising=False)
    monkeypatch.setattr(health_exit, "identify_player", lambda *_: SimpleNamespace(
        matched=True, job="magician", character="other" if second == "foreign" else "shiftgolf"))

    def capture(n):
        if n == 2:
            assert harness.keys.calls == [("release_all",)]
            if second == "recovered":
                harness.hp = 40.
            if second == "stop":
                obs.set_stop("global_stop")
        return np.zeros(harness.frame_shape, dtype=np.uint8)

    harness.grab_hook = capture
    pa.run_manual(_base_argv("--hp-stop-pct", "10", "--hp-stop-action", "town", "--town-key", "u",
                             job="magician", character="shiftgolf"), observer=obs)
    final, = obs.of_kind("final")
    assert harness.grab_count == 2
    expected = [("down", "u"), ("up", "u")] if second == "low" or interrupt else []
    assert [op for op in harness.keys.calls if op[0] != "release_all"] == expected
    assert not harness.keys.held and not final["health_exit"]["confirmed"]
    assert final["health_exit"]["pressed"] == bool(expected)
    if interrupt:
        assert final["reason"] == second and final["health_exit"]["interrupted"]
    else:
        assert final["reason"] == {"warning": "human_required", "stop": "global_stop"}.get(second, "health")


def test_guarded_keys_cancels_key_down_at_lock_boundary():
    raw = _FakeKeys()
    state = pa._ManualState(initial_last_cast=None)
    state.mark_focused_safe(10.0)
    guarded = pa._GuardedKeys(raw, state, lambda: state.snapshot()[1])
    state.mark_unfocused()
    with pytest.raises(pa._ActionCancelled):
        guarded.key_down("a")
    assert raw.calls == []
    guarded.release_all()
    assert raw.calls == [("release_all",)]


def test_unhandled_exception_releases_keys_emits_final_and_propagates(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    obs = _FakeObserver()

    def boom(_n):
        raise RuntimeError("capture exploded")

    harness.grab_hook = boom
    with pytest.raises(RuntimeError, match="capture exploded"):
        pa.run_manual(_base_argv("--disable-buff", "booster", mode="--execute"), observer=obs)
    assert ("release_all",) in harness.keys.calls
    assert obs.of_kind("final")[0]["reason"] == "error"


def test_no_qt_or_subprocess_in_patrol_assist():
    tree = ast.parse(Path(pa.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(name.startswith(("PyQt", "PySide", "qtpy", "subprocess")) for name in imported)


def test_role_and_buff_option_errors_and_future_last_cast(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    obs = _FakeObserver()
    with pytest.raises(ValueError, match="direct"):
        pa.run_manual(_base_argv("--jump-macros", job="magician", character="shiftgolf", mode="--read-only"), observer=obs)
    with pytest.raises(ValueError, match="定时增益"):
        pa.run_manual(_base_argv("--disable-buff", "haste", job="magician", character="shiftgolf", mode="--read-only"), observer=obs)
    with pytest.raises(ValueError, match="未知"):
        pa.run_manual(_base_argv("--disable-buff", "unknown_buff", mode="--read-only"), observer=obs)
    with pytest.raises(ValueError, match="Duplicate"):
        pa.run_manual(_base_argv("--disable-buff", "haste", "--disable-buff", "haste", mode="--read-only"), observer=obs)

    future = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, None, time.monotonic() + 999.0)
    with pytest.raises(ValueError, match="future"):
        pa.run_manual(_base_argv(mode="--read-only"), observer=_FakeObserver(resume_support=future))
    assert harness.grab_count == 0


def test_capture_failure_and_stale_frame_and_permission_errors(monkeypatch):
    harness = _FakeHarness(monkeypatch, screen_ok=False)
    with pytest.raises(RuntimeError, match="屏幕录制"):
        pa.run_manual(_base_argv(mode="--read-only"), observer=_FakeObserver())

    harness = _FakeHarness(monkeypatch, post_ok=False)
    with pytest.raises(RuntimeError, match="辅助功能"):
        pa.run_manual(_base_argv(mode="--execute"), observer=_FakeObserver())

    harness = _FakeHarness(monkeypatch, listen_ok=False)
    with pytest.raises(RuntimeError, match="输入监控"):
        pa.run_manual(_base_argv("--jump-macros", mode="--execute"), observer=_FakeObserver())

    # Capture returns None past max_gap_sec while focused -> stops with capture
    clock = _FakeClock(300.0)
    monkeypatch.setattr(pa, "monotonic", clock)
    harness = _FakeHarness(monkeypatch, focused=True)

    def fail_after_first(n):
        if n == 1:
            return np.zeros((796, 1366, 3), dtype=np.uint8)
        clock.advance(0.6)
        return None

    harness.grab_hook = fail_after_first
    obs = _FakeObserver()
    pa.run_manual(_base_argv("--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"), observer=obs)
    assert obs.of_kind("final")[0]["reason"] == "capture"
    assert ("release_all",) in harness.keys.calls

    # Stale frame while focused -> stops with stalled
    clock2 = _FakeClock(400.0)
    monkeypatch.setattr(pa, "monotonic", clock2)
    harness2 = _FakeHarness(monkeypatch, focused=True)

    def stale_after_first(n):
        if n == 1:
            return np.zeros((796, 1366, 3), dtype=np.uint8)
        clock2.advance(0.7)
        return np.zeros((796, 1366, 3), dtype=np.uint8)

    harness2.grab_hook = stale_after_first
    obs2 = _FakeObserver()
    pa.run_manual(_base_argv("--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"), observer=obs2)
    assert obs2.of_kind("final")[0]["reason"] == "stalled"
    assert ("release_all",) in harness2.keys.calls


def test_minimized_game_can_wait_for_the_original_identity_without_sending_input(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=False)
    saved = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 777, None, None)
    obs = _FakeObserver(resume_support=saved)
    harness.window_id = harness.alive_window_id = None
    t = threading.Thread(target=lambda: pa.run_manual(_base_argv("--jump-macros"), observer=obs), daemon=True)
    t.start()
    try:
        assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": False}])
        assert harness.grab_count == 0 and not harness.keys.calls
        harness.window_id = harness.alive_window_id = 42
        harness.alive_pid = 999
        harness.focused = True
        time.sleep(.08)
        assert harness.grab_count == 0 and not harness.keys.calls
        harness.alive_pid = 777
        assert _wait_until(lambda: obs.of_kind("manual")[-1] == {"focused": True})
        assert harness.focus_window_calls == 0
    finally:
        obs.set_stop("paused")
        t.join(timeout=2.)
    assert not t.is_alive() and not harness.keys.held


def test_release_after_losing_focus_only_sends_one_key_up():
    raw = _FakeKeys()
    state = pa._ManualState(None)
    keys = pa._GuardedKeys(raw, state, lambda: True)
    keys.key_down("alt")
    keys.release_all()
    keys.key_up("alt")
    assert raw.calls == [("down", "alt"), ("release_all",)]


def test_different_window_or_pid_never_authorizes_recovery(monkeypatch):
    harness = _FakeHarness(monkeypatch, focused=True)
    obs = _FakeObserver()
    t = threading.Thread(
        target=lambda: pa.run_manual(
            _base_argv("--disable-buff", "haste", "--disable-buff", "booster", mode="--execute"),
            observer=obs,
        ),
        daemon=True,
    )
    t.start()
    assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": True}], timeout=2.0)

    # Simulate replacement window with same id but different pid
    harness.alive_pid = 888
    assert _wait_until(lambda: obs.of_kind("manual") == [{"focused": True}, {"focused": False}], timeout=2.0)
    grabs = harness.grab_count
    time.sleep(0.08)
    assert harness.grab_count == grabs

    # Restore original pid -> authorizes again
    harness.alive_pid = 777
    assert _wait_until(lambda: obs.of_kind("manual")[-1] == {"focused": True}, timeout=2.0)
    obs.set_stop("paused")
    t.join(timeout=2.0)
    assert not t.is_alive()


@pytest.mark.parametrize("end", ["resumed", "health", "global_stop"])
def test_recovery_manual_loses_authority_until_fresh_same_hud(monkeypatch, end):
    harness = _FakeHarness(monkeypatch, focused=True)
    monkeypatch.setattr(pa.ProfileWarningStrategy, "invalidate", lambda self: None, raising=False)
    obs = _FakeObserver()
    obs.recover_transient = True
    def grab(n):
        assert n < 12
        frame = np.full(harness.frame_shape, 255, dtype=np.uint8)
        if n == 2:
            harness.hp = None
        if n >= 3:
            harness.hp = 1. if end == "health" else 90.
        if n == 3 and end == "global_stop":
            obs.set_stop("global_stop")
        if n == 4:
            return np.zeros_like(frame)
        if n <= 6:
            assert not obs.of_kind("resumed")
        if n == 7:
            obs.set_stop("paused")
        return frame
    harness.grab_hook = grab
    pa.run_manual(_base_argv("--disable-buff", "haste", "--disable-buff", "booster"), observer=obs)
    assert obs.of_kind("waiting") == [dict(reason="health_unreadable")]
    assert bool(obs.of_kind("resumed")) == (end == "resumed")
    assert obs.of_kind("final")[0]["reason"] == ("paused" if end == "resumed" else end)
    assert not harness.keys.held and not any(v[0] == "down" for v in harness.keys.calls)
