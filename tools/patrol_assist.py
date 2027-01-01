"""Shared V0.15 manual-assist runner and cross-mode support helpers.

Supports:
- Strict CLI parsing for manual mode (no timer, no attack/movement flags).
- Read-only monitoring without initializing input or requiring input permissions.
- Optional single-channel timed buffs and low/high jump-throw macros reusing
  ``tools.manual_jump.manual_jump_config`` / ``ManualJumpRunner``.
- JSON-safe support state snapshots bound to profile/job/character/window/pid.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
import logging
from functools import partial
from math import isfinite
from pathlib import Path
import sys
from threading import Event, Lock, Thread, current_thread, main_thread
from time import monotonic, perf_counter
from types import SimpleNamespace
from typing import Any

import yaml

from src.core.config import config
from src.core.context import context
from src.decision.buff_timers import BuffTimers
from src.decision.loadout import input_timing, resolve
from src.decision.patrol_options import apply_support_options, executor_bindings
from src.decision.runtime_bindings import BINDING_FIELDS, add_binding_arguments, apply_runtime_bindings
from src.decision.v10 import V10Pipeline, v10_settings
from src.decision.v132 import passage_settings
from src.safety.appearance import AppearanceWatch
from src.safety.focus_guard import FocusGuard
from src.safety.health_pause import add_health_options, validate_mscw_exit
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from src.safety.notifier import announce_appearance, announce_stop
from src.vision.health import HealthBarReader
from tools.manual_jump import HeldTriggers, ManualJumpRunner, manual_jump_config
from tools.manual_review import ManualReview, add_recording_arguments, validate_recording
from tools.trial_context import observer_stop, trial_settings
from tools.trial_v09 import is_window_active_front
from tools.trial_v111 import timed_capture

_SUPPORT_VERSION = 1
_PREVIEW_MIN_INTERVAL_SEC = 0.2
_POLL_SEC = 0.008
_STANDBY_POLL_SEC = 0.02
_CAPTURE_IDLE_SEC = 0.01
_ECHO_GUARD_SEC = 0.03
_FEEDBACK_MIN_INTERVAL_SEC = 0.5
_WAIT_FEEDBACK_INTERVAL_SEC = 2.0
_EMERGENCY_REASONS = frozenset({"human_required", "appearance_alert"})
_FOCUS_STAGES = frozenset({"pre_capture", "post_capture", "authorize", "input"})
_FOCUS_INT_FIELDS = (
    "expected_pid",
    "expected_window",
    "front_pid",
    "front_window",
    "front_window_pid",
    "capture_window",
    "layer",
)
_MODIFIER_BASES = frozenset({"alt", "ctrl", "shift", "cmd"})
_KEY_ALIASES = {
    "escape": "esc",
    "left_ctrl": "ctrl_l",
    "right_ctrl": "ctrl_r",
    "left_alt": "alt_l",
    "right_alt": "alt_r",
    "left_shift": "shift_l",
    "right_shift": "shift_r",
    "left ctrl": "ctrl_l",
    "right ctrl": "ctrl_r",
    "left alt": "alt_l",
    "right alt": "alt_r",
    "left shift": "shift_l",
    "right shift": "shift_r",
}

logger = logging.getLogger("MSAP.PatrolAssist")


class _ActionCancelled(Exception):
    """Internal signal raised when focus loss or stop blocks a key_down at lock time."""


def _is_finite_real(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _validate_identity(profile_name: Any, job: Any, character: Any, window: Any, pid: Any) -> None:
    for field, val in (("profile_name", profile_name), ("job", job), ("character", character)):
        if not isinstance(val, str) or not val.strip() or val != val.strip():
            raise ValueError(f"Invalid {field}: {val!r}")
    for field, val in (("window", window), ("pid", pid)):
        if type(val) is not int or val <= 0:
            raise ValueError(f"Invalid {field}: {val!r}")


def _encode_optional_time(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if not _is_finite_real(value):
        raise ValueError(f"Invalid {field}: {value!r}")
    return float(value)


def _validate_buff_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        raise ValueError("Invalid buff snapshot: expected mapping")
    raw_due = state.get("next_due")
    if not isinstance(raw_due, Mapping):
        raise ValueError("Invalid buff snapshot: missing next_due mapping")
    if "blocked_until" not in state:
        raise ValueError("Invalid buff snapshot: missing blocked_until")
    next_due: dict[str, float | None] = {}
    for name, raw_val in raw_due.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid buff name in snapshot: {name!r}")
        next_due[name] = _encode_optional_time(raw_val, f"next_due.{name}")
    blocked_until = _encode_optional_time(state["blocked_until"], "blocked_until")
    return {"next_due": next_due, "blocked_until": blocked_until}


def make_support(profile_name, job, character, window, pid, timers, last_cast):
    """Build a JSON-safe support state dict strictly bound to one window/session."""
    _validate_identity(profile_name, job, character, window, pid)
    encoded_last = _encode_optional_time(last_cast, "last_cast")
    buffs = None
    if timers is not None:
        snapshot_fn = getattr(timers, "snapshot", None)
        if not callable(snapshot_fn):
            raise ValueError("timers must be BuffTimers or None")
        buffs = _validate_buff_state(snapshot_fn())
    return {
        "version": _SUPPORT_VERSION,
        "profile": profile_name,
        "job": job,
        "character": character,
        "window": window,
        "pid": pid,
        "last_cast": encoded_last,
        "buffs": buffs,
    }


def restore_support(snapshot, profile_name, job, character, window, pid, timers):
    """Validate snapshot identity/values, restore timers if present, return last_cast."""
    _validate_identity(profile_name, job, character, window, pid)
    if snapshot is None:
        return None
    if not isinstance(snapshot, Mapping):
        raise ValueError("Invalid resume_support: expected dict or None")
    if "version" in snapshot and (
        type(snapshot["version"]) is not int or snapshot["version"] != _SUPPORT_VERSION
    ):
        raise ValueError(f"Unsupported support snapshot version: {snapshot['version']!r}")
    for key, expected in (
        ("profile", profile_name),
        ("job", job),
        ("character", character),
        ("window", window),
        ("pid", pid),
    ):
        actual = snapshot.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Support snapshot {key} mismatch")
    last_cast = _encode_optional_time(snapshot.get("last_cast"), "last_cast")
    raw_buffs = snapshot.get("buffs")
    clean_buffs = None if raw_buffs is None else _validate_buff_state(raw_buffs)
    if timers is not None and clean_buffs is not None:
        restore_fn = getattr(timers, "restore", None)
        if not callable(restore_fn):
            raise ValueError("timers must be BuffTimers or None")
        restore_fn(clean_buffs)
    return last_cast


def load_macro_config(
    raw_profile,
    job,
    character,
    *,
    attack_key=None,
    attack_binding=None,
    pet_food_key=None,
    low_trigger=None,
    high_trigger=None,
    resolved_profile=None,
):
    """Resolve and validate manual low/high jump-throw settings without hardware access."""
    if not isinstance(raw_profile, Mapping):
        raise ValueError("Invalid profile mapping")
    macro_resolved = resolve(dict(raw_profile), job, character, execute=True, manual_trigger=True)
    if resolved_profile is None:
        if attack_key is not None:
            resolved_profile = resolve(
                dict(raw_profile), job, character, execute=True, attack_key=attack_key
            )
        else:
            resolved_profile = macro_resolved
        resolved_profile = apply_runtime_bindings(
            resolved_profile,
            attack_binding=attack_binding,
            pet_food_key=pet_food_key,
            low_trigger=low_trigger,
            high_trigger=high_trigger,
        )
    elif any(v is not None for v in (attack_binding, pet_food_key, low_trigger, high_trigger)):
        resolved_profile = apply_runtime_bindings(
            resolved_profile,
            attack_binding=attack_binding,
            pet_food_key=pet_food_key,
            low_trigger=low_trigger,
            high_trigger=high_trigger,
        )
    if resolved_profile["loadout"]["attack_strategy"] != "throw":
        raise ValueError("Attack strategy 'direct' does not support jump-throw configuration")
    if (
        resolved_profile["loadout"]["job"]["job"] != macro_resolved["loadout"]["job"]["job"]
        or resolved_profile["loadout"]["character"]["character"]
        != macro_resolved["loadout"]["character"]["character"]
    ):
        raise ValueError("Macro loadout identity mismatch")
    eff_keys = resolved_profile["loadout"]["character"]["keybindings"]
    macro_keys = macro_resolved["loadout"]["character"]["keybindings"]
    macro_keys["jump_throw_trigger"] = eff_keys["jump_throw_trigger"]
    macro_keys["jump_throw_high_trigger"] = eff_keys["jump_throw_high_trigger"]
    macro_resolved["keybindings"]["attack"] = resolved_profile["keybindings"]["attack"]
    macro_resolved["keybindings"]["jump"] = resolved_profile["keybindings"]["jump"]
    cfg = manual_jump_config(macro_resolved)
    if resolved_profile["loadout"]["attack_mode"] in ("basic", "jump_basic"):
        # The held timing was measured for the throw skill, not a basic attack.
        cfg["manual_low_repeat_sec"] = None
    if cfg["attack_key"] in cfg["triggers"].values() or cfg["jump_key"] in cfg["triggers"].values():
        raise ValueError("Manual jump trigger conflicts with output key")
    return cfg


def _normalize_stop_vks(stop_vks: Iterable[int]) -> set[int]:
    result: set[int] = set()
    for vk in stop_vks:
        if type(vk) is not int or vk < 0:
            raise ValueError(f"Invalid stop keycode: {vk!r}")
        result.add(vk)
    return result


def _vk_from_key_member(member: Any) -> int | None:
    value = getattr(member, "value", None)
    vk = getattr(value, "vk", None)
    if type(vk) is int and vk >= 0:
        return vk
    return None


def _resolve_key_vks(key_name: str, key_map: Mapping[str, Any]) -> tuple[int, ...]:
    if not isinstance(key_name, str) or not key_name.strip():
        raise RuntimeError(f"无效的按键配置: {key_name!r}")
    norm = key_name.strip().lower()
    vk = key_map.get(norm)
    if type(vk) is int and vk >= 0:
        return (vk,)

    from pynput.keyboard import Key

    members = Key.__members__
    base = _KEY_ALIASES.get(norm, norm.replace(" ", "_"))
    candidates = [base]
    if base in _MODIFIER_BASES:
        candidates.extend((f"{base}_l", f"{base}_r"))
    found: list[int] = []
    for candidate in candidates:
        member = members.get(candidate)
        if member is None:
            continue
        member_vk = _vk_from_key_member(member)
        if member_vk is not None and member_vk not in found:
            found.append(member_vk)
    if not found:
        raise RuntimeError(f"无法解析按键 {key_name!r}，请确认配置和英文键盘布局")
    return tuple(found)


def _require_input_monitoring(quartz: Any) -> None:
    if not quartz.CGPreflightListenEventAccess():
        raise RuntimeError("需要输入监控权限以读取物理按键状态")


def _build_vk_poller(
    quartz: Any,
    vks: tuple[int, ...],
    *,
    physical_only: bool = False,
) -> Callable[[], bool]:
    state_id = (
        getattr(quartz, "kCGEventSourceStateHIDSystemState", quartz.kCGEventSourceStateCombinedSessionState)
        if physical_only
        else quartz.kCGEventSourceStateCombinedSessionState
    )
    # Some games consume key events before the combined session sees them.
    # Check hardware as well. Trigger keys are reserved and never synthesized.
    states = (state_id,)
    hid = getattr(quartz, "kCGEventSourceStateHIDSystemState", state_id)
    if not physical_only and hid != state_id:
        states += (hid,)
    return lambda: any(bool(quartz.CGEventSourceKeyState(source, vk)) for source in states for vk in vks)


def macro_reader(cfg, stop_vks) -> HeldTriggers:
    """Build a release-before-press physical trigger reader ('normal'/'high'/None).

    Last newly pressed held trigger wins. Reset after focus loss so held triggers
    must be released before firing again. Never injects keys.
    """
    if not isinstance(cfg, Mapping) or not isinstance(cfg.get("triggers"), Mapping):
        raise ValueError("Invalid manual jump config")
    triggers = cfg["triggers"]
    modes = ("normal", "high")
    names: dict[str, str] = {}
    for mode in modes:
        raw = triggers.get(mode)
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Missing trigger binding: {mode}")
        names[mode] = raw.strip().lower()
    if names["normal"] == names["high"]:
        raise ValueError("Manual jump triggers must be distinct")
    stops = _normalize_stop_vks(stop_vks)

    from tools import patrol_platform

    if patrol_platform.is_windows():
        is_pressed, reserved = patrol_platform.resolve_win32_trigger_pollers(names, stops)
        trigger_vks: dict[str, tuple[int, ...]] | None = None
        try:
            trigger_vks = patrol_platform.resolve_win32_trigger_vks_by_mode(names)
        except Exception:
            trigger_vks = None
        return HeldTriggers(is_pressed, reserved_vks=reserved, trigger_vks=trigger_vks)

    import Quartz
    from pynput._util.darwin import get_unicode_to_keycode_map

    _require_input_monitoring(Quartz)
    key_map = get_unicode_to_keycode_map()
    trigger_vks = {mode: _resolve_key_vks(names[mode], key_map) for mode in modes}
    if set(trigger_vks["normal"]) & set(trigger_vks["high"]):
        raise RuntimeError("Manual jump triggers share a keycode")
    if any(vk in stops for vks in trigger_vks.values() for vk in vks):
        raise RuntimeError("Emergency hotkeys unavailable")

    is_pressed = {mode: _build_vk_poller(Quartz, trigger_vks[mode]) for mode in modes}
    return HeldTriggers(is_pressed, reserved_vks=set().union(*trigger_vks.values()), trigger_vks=trigger_vks)


def _build_activity_reader(key_names: Iterable[str], stop_vks: Iterable[int], *, reserved_vks: set[int] = frozenset()) -> Callable[[], bool]:
    stops = _normalize_stop_vks(stop_vks)

    from tools import patrol_platform

    if patrol_platform.is_windows():
        return patrol_platform.build_win32_activity_reader(key_names, stops, reserved_vks=reserved_vks)

    import Quartz
    from pynput._util.darwin import get_unicode_to_keycode_map

    _require_input_monitoring(Quartz)
    key_map = get_unicode_to_keycode_map()
    all_vks: list[int] = []
    for name in key_names:
        for vk in _resolve_key_vks(name, key_map):
            if vk in stops:
                raise RuntimeError("Emergency hotkeys unavailable")
            if vk in reserved_vks:
                raise RuntimeError(f"Physical activity key conflicts with manual trigger: {name!r}")
            if vk not in all_vks:
                all_vks.append(vk)
    if not all_vks:
        raise ValueError("Missing physical activity keys")
    # Prefer hardware HID state on macOS so our own synthetic alt/a presses
    # never falsely extend physical activity lockouts.
    return _build_vk_poller(Quartz, tuple(all_vks), physical_only=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="patrol_assist",
        description="V0.15 manual assist runner (no timer, no patrol/attack automation).",
        allow_abbrev=False,
    )
    add_health_options(parser)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--identity-job")
    parser.add_argument("--character", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    parser.add_argument("--disable-buff", action="append", default=[], metavar="ID")
    parser.add_argument("--jump-macros", action="store_true")
    parser.add_argument("--basic-binding", action="store_true",
                        help="Follow the character's configured basic attack during manual assist")
    add_recording_arguments(parser)
    add_binding_arguments(parser)
    return parser


def _parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(list(argv))
    validate_recording(args, parser)
    for field in ("profile", "job", "character"):
        val = getattr(args, field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Empty --{field}")
    return args


def _supports_manual_triggers(raw_profile: Mapping[str, Any], job: str, character: str) -> bool:
    """Detect throw-trigger characters from profile/job/character configuration."""
    probe = resolve(dict(raw_profile), job, character, execute=False, manual_trigger=False)
    loadout = probe["loadout"]
    if loadout["attack_strategy"] != "throw":
        return False
    raw_keys = loadout["character"]["keybindings"]
    low = raw_keys.get("jump_throw_trigger")
    high = raw_keys.get("jump_throw_high_trigger")
    trajectory = (loadout["job"].get("throw_cone") or {}).get("trajectory")
    return (
        isinstance(low, str)
        and bool(low.strip())
        and isinstance(high, str)
        and bool(high.strip())
        and isinstance(trajectory, dict)
        and isinstance(trajectory.get("high_jump"), dict)
    )


def _resolve_manual_profile(raw_profile: Mapping[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any] | None]:
    triggers = args.jump_macros or _supports_manual_triggers(raw_profile, args.job, args.character)
    profile = resolve(dict(raw_profile), args.job, args.character,
                      execute=args.execute, manual_trigger=triggers)
    if getattr(args, "basic_binding", False):
        basic = profile["loadout"]["character"]["keybindings"].get("basic_attack")
        if not basic:
            raise ValueError("当前角色未配置普通攻击键")
        profile = resolve(dict(raw_profile), args.job, args.character, execute=args.execute,
                          attack_key=("jump+" if args.jump_macros else "") + basic)
    overrides = {field: getattr(args, field, None) for field in BINDING_FIELDS}
    profile = apply_runtime_bindings(profile, **overrides)
    validate_mscw_exit(profile, args)
    macro_cfg = (load_macro_config(raw_profile, args.job, args.character, resolved_profile=profile)
                 if args.jump_macros and profile["loadout"]["attack_mode"] == "jump_basic"
                 else manual_jump_config(profile) if args.jump_macros else None)
    profile = apply_support_options(profile, disabled_buffs=args.disable_buff)
    return profile, macro_cfg


def _activity_key_names(profile: Mapping[str, Any], bindings: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    raw_keys = profile["loadout"]["character"]["keybindings"]
    for candidate in (bindings.get("attack"), raw_keys.get("attack"),
                      raw_keys.get("basic_attack"), bindings.get("jump")):
        if isinstance(candidate, str) and candidate.strip():
            norm = candidate.strip().lower()
            if norm not in names:
                names.append(norm)
    return names


def _sanitize_focus_detail(detail: Mapping[str, Any] | None) -> dict[str, int | str]:
    clean: dict[str, int | str] = {}
    if not isinstance(detail, Mapping):
        return clean
    stage = detail.get("focus_stage")
    if isinstance(stage, str) and stage in _FOCUS_STAGES:
        clean["focus_stage"] = stage
    cause = detail.get("focus_cause")
    if isinstance(cause, str) and cause and cause.isascii() and cause.replace("_", "").isalnum():
        clean["focus_cause"] = cause
    for field in _FOCUS_INT_FIELDS:
        value = detail.get(field)
        if type(value) is int:
            clean[field] = value
    return clean


class _FeedbackLimiter:
    """Thread-safe, rate-limited macro diagnostic emitter via the existing observer."""

    def __init__(self, observer: Any, clock: Callable[[], float] = monotonic, *, monitor=None) -> None:
        self._observer = observer
        self._monitor = monitor
        self._clock = clock
        self._lock = Lock()
        self._last_sent: dict[tuple[Any, ...], float] = {}
        self._last_wait_sig: tuple[Any, ...] | None = None

    def emit(
        self,
        status: str,
        reason: str,
        *,
        mode: str | None = None,
        min_interval: float = _FEEDBACK_MIN_INTERVAL_SEC,
        **extra: Any,
    ) -> bool:
        key = (status, reason, mode)
        now = self._clock()
        with self._lock:
            if status == "waiting":
                signature = (reason, tuple(sorted(extra.items())))
                if self._last_wait_sig != signature:
                    self._last_wait_sig = signature
                    min_interval = 0.0
            prev = self._last_sent.get(key)
            if prev is not None and now - prev < min_interval:
                return False
            self._last_sent[key] = now
        payload: dict[str, Any] = {"status": status, "reason": reason}
        if mode is not None:
            payload["mode"] = mode
        for field, value in extra.items():
            if value is None:
                continue
            if type(value) is float and not isfinite(value):
                continue
            payload[field] = value
        logger.info("macro_feedback %s", payload)
        _emit_safe(self._observer, "macro_feedback", **payload)
        if self._monitor is not None:
            # Never forward binding details, window identifiers or trigger codes.
            self._monitor.event("macro_feedback", status=status, reason=reason)
        return True

    def waiting(self, reason: str, **extra: Any) -> None:
        self.emit("waiting", reason, min_interval=_WAIT_FEEDBACK_INTERVAL_SEC, **extra)

    def clear_waiting(self) -> bool:
        with self._lock:
            was_waiting = self._last_wait_sig is not None
            self._last_wait_sig = None
            return was_waiting


class _ManualState:
    """Thread-safe lifecycle, focus epoch, freshness, and last_cast state."""

    def __init__(self, initial_last_cast: float | None) -> None:
        self._lock = Lock()
        self._stop_reason: str | None = None
        self._focus_ready = False
        self._focus_epoch = 0
        self._input_loss: dict[str, int | str] | None = None
        self._last_safe_at: float | None = None
        self.last_cast: float | None = initial_last_cast
        self.done = Event()
        self.interrupt = Event()
        self.interrupt.set()
        self.focus_event = Event()
        self.key_lock = Lock()

    def stop(self, reason: str) -> str:
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            elif reason in _EMERGENCY_REASONS and self._stop_reason not in _EMERGENCY_REASONS:
                self._stop_reason = reason
            self._focus_ready = False
            self._focus_epoch += 1
            self.done.set()
            self.interrupt.set()
            self.focus_event.set()
            return self._stop_reason

    @property
    def stop_reason(self) -> str | None:
        with self._lock:
            return self._stop_reason

    def take_input_loss(self) -> dict[str, int | str] | None:
        """Report actuator vetoes on the main thread, outside input critical sections."""
        with self._lock:
            loss, self._input_loss = self._input_loss, None
            return loss

    def mark_unfocused(self, detail: dict[str, int | str] | None = None) -> bool:
        with self._lock:
            if not self._focus_ready:
                return False
            self._focus_ready = False
            self._focus_epoch += 1
            self._last_safe_at = None
            self._input_loss = detail
            self.interrupt.set()
            self.focus_event.clear()
            return True

    def mark_focused_safe(self, at: float, *, epoch: int | None = None) -> int | None:
        with self._lock:
            if self._stop_reason is not None or self._input_loss is not None:
                return None
            if epoch is not None and epoch != self._focus_epoch:
                return None
            if not self._focus_ready:
                self._focus_epoch += 1
                self._focus_ready = True
            self._last_safe_at = at if self._last_safe_at is None else max(self._last_safe_at, at)
            self.interrupt.clear()
            self.focus_event.set()
            return self._focus_epoch

    def snapshot(self) -> tuple[str | None, bool, int, float | None]:
        with self._lock:
            return self._stop_reason, self._focus_ready, self._focus_epoch, self._last_safe_at

    def set_last_cast(self, at: float) -> None:
        with self._lock:
            self.last_cast = at if self.last_cast is None else max(self.last_cast, at)

    def get_last_cast(self) -> float | None:
        with self._lock:
            return self.last_cast


class _GuardedKeys:
    """Serialize key events with release_all so stale key_down cannot win after focus loss."""

    def __init__(self, raw_keys: Any, state: _ManualState, can_press: Callable[[], bool]) -> None:
        self._raw = raw_keys
        self._state = state
        self._can_press = can_press
        self._held: set[str] = set()
        self.last_down_at: float | None = None

    def key_down(self, key: str) -> None:
        with self._state.key_lock:
            if not self._can_press():
                raise _ActionCancelled
            self._held.add(key)
            getattr(self._raw, "checked_key_down", self._raw.key_down)(key)
            self.last_down_at = monotonic()

    def key_up(self, key: str) -> None:
        with self._state.key_lock:
            if key in self._held:
                self._raw.key_up(key)
                self._held.discard(key)

    def release_all(self) -> None:
        with self._state.key_lock:
            self._raw.release_all()
            self._held.clear()


def _emit_safe(observer: Any, kind: str, **payload: Any) -> None:
    if observer is None:
        return
    observer.event(kind, **payload)


def _expected_frame_size(profile: Mapping[str, Any]) -> tuple[int, int]:
    size = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    if not isinstance(size, (list, tuple)) or len(size) != 2 or not all(type(v) is int and v > 0 for v in size):
        raise ValueError("Invalid frame_size configuration")
    return int(size[0]), int(size[1])


def _emit_preview(observer: Any, frame_seq: int, hp: float, mp: float | None, frame: Any, review=None) -> None:
    if observer is None:
        return
    decision_fn = getattr(observer, "decision", None)
    if not callable(decision_fn):
        return
    row: dict[str, Any] = {
        "frame": frame_seq,
        "action": "manual",
        "phase": "manual",
        "hp": hp,
    }
    if mp is not None:
        row["mp"] = mp
    if review:
        row["_review"] = review
    decision_fn(row, frame)


def _observe_vitals(monitor, cap, frame_seq, at, hp, mp):
    """Keep verified readings independent of the preview without inventing patrol actions."""
    capture = getattr(cap, "capture_timing", None)
    timing = {}
    if isinstance(capture, dict):
        timing = {k: capture[k] for k in ("backend", "capture_ms") if k in capture}
    monitor.sample(dict(frame=frame_seq, time=at, hp=hp, mp=mp, timing=timing))


def run_manual(argv, *, observer) -> None:
    """Run V0.15 manual-assist mode (read-only or execute) with strict session binding."""
    args = _parse_args(argv)
    if observer is None:
        raise ValueError("Manual assist requires an observer")

    with trial_settings(), ExitStack() as session:
        if args.profile not in config.list_profiles() or not config.switch_profile(args.profile, persist=False):
            raise ValueError("Unknown profile")
        from src.core.asset_pack import check_installation
        check_installation()
        from src.decision.loadout import with_identity_job
        raw_profile = with_identity_job(config.profile_data(args.profile), args.identity_job)
        profile, macro_cfg = _resolve_manual_profile(raw_profile, args)
        bindings = executor_bindings(profile)
        buffs = bindings.get("timed_buffs")
        limits = v10_settings(profile)
        timing = input_timing(profile, config.get("input.humanizer"))
        strike = float(timing["down_time_mean"])
        if not _is_finite_real(strike) or strike <= 0:
            raise ValueError("Invalid input_timing down_time_mean")
        max_gap_sec = float(limits["runtime"]["max_gap_sec"])
        # CLI callers without an override use the calibrated profile cutoff.
        hp_stop_pct = float(passage_settings(profile)["supply"]["hp_stop_pct"])
        if not 0 < hp_stop_pct < 100:
            raise ValueError("Invalid trial health stop threshold")
        if args.hp_stop_pct is not None:
            hp_stop_pct = args.hp_stop_pct
        expected_size = _expected_frame_size(profile)

        from tools import patrol_platform

        patrol_platform.require_capture_access("请为启动脚本的终端应用开启屏幕录制权限")
        needs_input = bool(args.execute)
        needs_monitor = bool(args.execute and (macro_cfg is not None or buffs is not None))
        if needs_input:
            patrol_platform.require_input_access("需要辅助功能权限以启用手动辅助按键")
        if needs_monitor:
            patrol_platform.require_key_monitor_access("需要输入监控权限以读取物理按键状态")

        cap = patrol_platform.create_capturer(profile, allow_focus=False)
        resume_support = getattr(observer, "resume_support", None)
        window = cap.find_window()
        pid = patrol_platform.window_pid(window) if window else None
        if pid is None and isinstance(resume_support, Mapping):
            # Wait on the previous window while minimized. Re-arming below still
            # requires an exact foreground match, uniqueness and a fresh frame.
            window = resume_support.get("window")
            pid = resume_support.get("pid")
            if patrol_platform.is_windows() and patrol_platform.find_unique_win32_window(
                profile, standby=True
            ) != (window, pid):
                raise RuntimeError("请确认存在唯一的可见游戏窗口")
        elif pid is None:
            raise RuntimeError("请确认存在唯一的可见游戏窗口")
        if type(window) is not int or window <= 0 or type(pid) is not int or pid <= 0:
            raise RuntimeError("游戏窗口标识无效")
        patrol_platform.pin_window(cap, window, pid)

        focus = FocusGuard(window)
        stops = [
            focus._resolve_hotkey_vk("safety.focus_guard." + k, "", 0)
            for k in ("pause_hotkey", "terminate_hotkey")
        ]
        global_stop = None
        if getattr(observer, "desktop_shortcuts", False) is True:
            global_stop = focus._resolve_hotkey_vk("desktop_hotkeys.stop", "", 0)
            stops.append(global_stop)
        if not all(type(v) is int and v > 0 for v in stops):
            raise RuntimeError("Emergency hotkeys unavailable")

        timers = BuffTimers(buffs["intervals_sec"]) if buffs is not None else None
        initial_last_cast = restore_support(
            resume_support, args.profile, args.job, args.character, window, pid, timers
        )
        now0 = monotonic()
        if initial_last_cast is not None and initial_last_cast > now0:
            raise ValueError("Invalid future last_cast in resume_support")

        warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
        appearance = AppearanceWatch(profile)
        hud = SimpleNamespace(size=list(expected_size), hp_reader=HealthBarReader())

        # Validate trigger/activity bindings up front before entering the session loop.
        activity_names = _activity_key_names(profile, bindings) if (needs_monitor and buffs is not None) else []
        read_macro = macro_reader(macro_cfg, stops) if needs_monitor and macro_cfg is not None else None
        trigger_vks = read_macro.reserved_vks if read_macro else set()
        activity_poll = (
            _build_activity_reader(activity_names, stops, reserved_vks=trigger_vks)
            if (needs_monitor and buffs is not None)
            else None
        )

        # Never import or construct input backends in read-only mode.
        raw_keys = patrol_platform.create_input() if needs_input else None

        from src.telemetry.runtime import observe_run
        monitor = session.enter_context(observe_run(profile=args.profile, mode="manual", execute=needs_input))
        state = _ManualState(initial_last_cast)
        from src.decision.session_recovery import WaitState
        from src.safety.lie_detector import WarningScanDelayed
        from src.vision.player_identity import identity_ink
        recovery = WaitState(observer, monitor) if getattr(observer, "recover_transient", False) is True else None
        original_ink = None
        feedback = _FeedbackLimiter(observer, clock=monotonic, monitor=monitor)
        current_epoch_box = [0]
        post_macro_echo_until = [float("-inf")]
        # Only the child main thread services AppKit. The actuator keeps its
        # interruptible waits and never owns or activates an application window.
        use_main_runloop = (sys.platform == "darwin" and not patrol_platform.is_windows()
                            and current_thread() is main_thread())

        def refresh_focus_events() -> None:
            if use_main_runloop and not state.done.is_set():
                patrol_platform.pump_events(0.0)

        def wait_main(seconds: float) -> None:
            if not use_main_runloop:
                state.done.wait(seconds)
                return
            deadline = perf_counter() + seconds
            while not state.done.is_set():
                now = perf_counter()
                if now >= deadline:
                    return
                until = min(deadline, now + _POLL_SEC)
                patrol_platform.pump_events(until - now)
                # A loop with no sources may immediately return.
                remaining = until - perf_counter()
                if remaining > 0:
                    state.done.wait(remaining)

        def _trigger_vks_payload() -> dict[str, list[int]] | None:
            raw_vks = getattr(read_macro, "trigger_vks", None) if read_macro is not None else None
            if not isinstance(raw_vks, Mapping):
                return None
            return {mode: [int(vk) for vk in vks] for mode, vks in raw_vks.items()}

        def _emit_startup_feedback() -> None:
            platform_name = "win32" if patrol_platform.is_windows() else sys.platform
            if not args.execute:
                feedback.emit(
                    "config",
                    "read_only",
                    min_interval=0.0,
                    active=False,
                    platform=platform_name,
                )
            elif macro_cfg is None:
                supported = _supports_manual_triggers(raw_profile, args.job, args.character)
                feedback.emit(
                    "config",
                    "macro_flag_missing" if supported else "macro_unsupported",
                    min_interval=0.0,
                    active=False,
                    platform=platform_name,
                )
            else:
                feedback.emit(
                    "config",
                    "enabled",
                    min_interval=0.0,
                    active=True,
                    platform=platform_name,
                    triggers=dict(macro_cfg["triggers"]),
                    trigger_vks=_trigger_vks_payload(),
                    jump_key=macro_cfg["jump_key"],
                    attack_key=macro_cfg["attack_key"],
                    repeat_sec=float(macro_cfg["repeat_sec"]),
                    manual_low_repeat_sec=macro_cfg.get("manual_low_repeat_sec"),
                )

        def fatal_guard() -> str | None:
            obs_reason = observer_stop(observer)
            if obs_reason == "human_required":
                return "human_required"
            if global_stop and focus._is_key_pressed(global_stop):
                return "global_stop"
            if any(focus._is_key_pressed(v) for v in stops if v != global_stop):
                return "hotkey"
            if context.is_running or context.lie_detector_active or context.is_paused:
                return "interlock"
            return obs_reason

        if not patrol_platform.is_windows():
            from src.capture.macos_window import is_window_focused, visible_windows

        def check_window_front(stage: str, *, capture_window: int | None = None):
            detail: dict[str, int | str] = {"focus_stage": stage, "expected_window": window, "expected_pid": pid}
            if type(capture_window) is int:
                detail["capture_window"] = capture_window
            if stage == "post_capture" and capture_window != window:
                detail["focus_cause"] = "capture_hwnd_mismatch"
                return False, detail
            if patrol_platform.is_windows():
                ok = patrol_platform.is_win32_window_active_front(window, pid)
            else:
                ok = is_window_active_front(
                    window, pid, partial(is_window_focused, detail=detail), visible_windows, detail=detail,
                )
            if not ok:
                detail.setdefault("focus_cause", "focus_check_failed")
            return ok, detail

        def blocked_for_epoch(epoch: int | None) -> bool:
            reason = fatal_guard()
            if reason is not None:
                state.stop(reason)
                return True
            if state.done.is_set():
                return True
            ok, focus_diag = check_window_front("input")
            if not ok:
                state.mark_unfocused(focus_diag)
                return True
            # A simultaneous loss or stop can invalidate the epoch during an AX query.
            stop_reason, focus_ready, focus_epoch, last_safe_at = state.snapshot()
            if stop_reason is not None or not focus_ready or (epoch is not None and focus_epoch != epoch):
                return True
            if last_safe_at is None or monotonic() - last_safe_at > max_gap_sec:
                if recovery:
                    state.mark_unfocused({"focus_cause": "stalled"})
                else:
                    state.stop("stalled")
                return True
            return False

        guarded_keys = (
            _GuardedKeys(raw_keys, state, lambda: not blocked_for_epoch(current_epoch_box[0]))
            if raw_keys is not None
            else None
        )

        def release_all_safe() -> None:
            if guarded_keys is not None:
                guarded_keys.release_all()

        def wait_interruptible(seconds: float, epoch: int, clock=monotonic) -> bool:
            if seconds <= 0:
                return blocked_for_epoch(epoch)
            end = clock() + seconds
            while True:
                if blocked_for_epoch(epoch):
                    return True
                rem = end - clock()
                if rem <= 0:
                    return False
                state.interrupt.wait(min(rem, _POLL_SEC))

        runner = None
        # Windows Python 3.12 monotonic() can tick only every 15.6 ms.
        # Keep precise combo deadlines separate from the session clock used
        # for buffs, frame freshness, focus and cross-process handoff.
        macro_clock = monotonic
        resume_until = float("-inf")
        if needs_input and macro_cfg is not None:
            if macro_cfg.get("manual_low_repeat_sec") and patrol_platform.is_windows():
                macro_clock = perf_counter
            runner = ManualJumpRunner(
                guarded_keys,
                macro_cfg,
                lambda: blocked_for_epoch(current_epoch_box[0]),
                lambda sec: wait_interruptible(sec, current_epoch_box[0], macro_clock),
                clock=macro_clock,
                held_repeats=True,
            )
            if initial_last_cast is not None:
                resume_until = initial_last_cast + macro_cfg["repeat_sec"]

        def cast_buff(name: str, epoch: int) -> bool:
            assert buffs is not None and timers is not None and guarded_keys is not None
            key = buffs["keys"][name]
            current_epoch_box[0] = epoch
            if blocked_for_epoch(epoch):
                return False
            pressed_at = monotonic()
            key_is_down = False
            try:
                guarded_keys.key_down(key)
                key_is_down = True
                review.sent("buff_" + name, guarded_keys.last_down_at)
                aborted = wait_interruptible(strike, epoch)
            except _ActionCancelled:
                return False
            finally:
                if key_is_down:
                    guarded_keys.key_up(key)
            if aborted or blocked_for_epoch(epoch):
                return False
            timers.sent(name, pressed_at, buffs["after_buff_sec"])
            if runner is not None:
                runner.trigger_due(None)
            _emit_safe(observer, "assist", sent="buff_" + name)
            monitor.event("assist", sent="buff_" + name)
            return True

        def fire_macro(mode: str, epoch: int) -> None:
            assert runner is not None and guarded_keys is not None
            current_epoch_box[0] = epoch
            attack_at = None
            try:
                _, attack_at = runner.fire(mode)
            except _ActionCancelled:
                release_all_safe()
                feedback.emit("rejected", "cancelled", mode=mode)
                return
            outcome = getattr(runner, "last_outcome", None)
            outcome_map = outcome if isinstance(outcome, Mapping) else {}
            if attack_at is not None:
                # The last down in a fired sequence is the attack. Never
                # serialize a performance-counter value into resume_support.
                state.set_last_cast(guarded_keys.last_down_at)
                # The high-resolution Windows combo clock has a different
                # origin. Only transfer durations to the capture timeline.
                press = guarded_keys.last_down_at
                jump = outcome_map.get("jump_press_time")
                stamps = dict(attack_press_time=press, attack_pressed=True, jump_pressed=True,
                              throw_mode=mode)
                if _is_finite_real(jump) and jump <= attack_at:
                    stamps["jump_press_time"] = press - (attack_at - jump)
                review.sent("macro_" + mode, press, **stamps)
                post_macro_echo_until[0] = monotonic() + _ECHO_GUARD_SEC
                _emit_safe(observer, "assist", sent="macro_" + mode)
                monitor.event("assist", sent="macro_" + mode)
                feedback.emit(
                    "fired",
                    "ok",
                    mode=mode,
                    min_interval=0.0,
                    jump_key=macro_cfg["jump_key"] if macro_cfg is not None else None,
                    attack_key=macro_cfg["attack_key"] if macro_cfg is not None else None,
                    jump_press_time=outcome_map.get("jump_press_time"),
                    attack_press_time=attack_at,
                    attack_floor=outcome_map.get("attack_floor"),
                    delay_ms=outcome_map.get("delay_ms"),
                    elapsed_ms=round(float(outcome_map["elapsed_ms"]), 1)
                    if _is_finite_real(outcome_map.get("elapsed_ms"))
                    else None,
                )
            else:
                out_status = str(outcome_map.get("status") or "aborted")
                stage = outcome_map.get("stage")
                reason = f"aborted_{stage}" if out_status == "aborted" and stage else out_status
                remaining_sec = outcome_map.get("remaining_sec")
                feedback.emit(
                    "rejected",
                    reason,
                    mode=mode,
                    remaining_ms=max(0, int(round(float(remaining_sec) * 1000.0)))
                    if _is_finite_real(remaining_sec)
                    else None,
                    elapsed_ms=round(float(outcome_map["elapsed_ms"]), 1)
                    if _is_finite_real(outcome_map.get("elapsed_ms"))
                    else None,
                    timeout_ms=round(float(outcome_map["timeout_ms"]), 1)
                    if _is_finite_real(outcome_map.get("timeout_ms"))
                    else None,
                )
            if blocked_for_epoch(epoch):
                release_all_safe()

        def actuator_loop() -> None:
            active_epoch = -1
            waiting_for_release = False
            reader = None
            poll_status = None
            try:
                while not state.done.is_set():
                    stop_reason, focus_ready, epoch, _ = state.snapshot()
                    if stop_reason is not None:
                        return
                    if not focus_ready:
                        if reader is not None:
                            reader = None
                            poll_status = None
                            release_all_safe()
                        # Wake immediately on refocus or stop without busy-spinning while unfocused.
                        state.focus_event.wait(_STANDBY_POLL_SEC)
                        continue
                    if epoch != active_epoch:
                        waiting_for_release = False
                        active_epoch = epoch
                        release_all_safe()
                        if runner is not None:
                            runner.trigger_due(None)
                        reader = read_macro
                        poll_status = None
                        if reader is not None:
                            reader.reset()
                            status_fn = getattr(reader, "poll_with_status", None)
                            poll_status = status_fn if callable(status_fn) else None
                            feedback.emit("ready", "armed_reset", min_interval=0.0)
                    if blocked_for_epoch(epoch):
                        active_epoch = -1
                        reader = None
                        poll_status = None
                        release_all_safe()
                        continue

                    if reader is None:
                        macro_mode, unarmed_held = None, ()
                    elif poll_status is not None:
                        macro_mode, unarmed_held = poll_status()
                    else:
                        macro_mode, unarmed_held = reader(), ()

                    if waiting_for_release and not unarmed_held:
                        feedback.emit("ready", "trigger_released", min_interval=0.0)
                    waiting_for_release = bool(unarmed_held)
                    due = runner.trigger_due(macro_mode) if runner is not None else None
                    if macro_mode is not None:
                        now = monotonic()
                        buff_wait = timers.blocked_until - now if timers is not None else 0.
                        cooldown = max(resume_until - now, due - macro_clock()) if runner is not None else 0.
                        remaining = max(buff_wait, cooldown)
                        if runner is not None and remaining <= 0:
                            feedback.emit("pressed", "physical_key", mode=macro_mode, min_interval=0.0)
                            fire_macro(macro_mode, epoch)
                        elif runner is None:
                            feedback.emit("rejected", "macro_disabled", mode=macro_mode)
                            state.interrupt.wait(_POLL_SEC)
                        else:
                            lock_reason = "buff_lockout" if buff_wait >= cooldown else "cooldown"
                            feedback.emit(
                                "rejected",
                                lock_reason,
                                mode=macro_mode,
                                remaining_ms=int(round(remaining * 1000.0)),
                            )
                            state.interrupt.wait(min(_POLL_SEC, max(0.001, remaining)))
                        continue

                    if unarmed_held:
                        feedback.emit(
                            "rejected",
                            "not_armed",
                            mode=unarmed_held[-1],
                            modes=list(unarmed_held),
                        )

                    activity_busy = activity_poll() if activity_poll is not None else False
                    if activity_busy and monotonic() >= post_macro_echo_until[0]:
                        state.set_last_cast(monotonic())

                    if timers is not None and buffs is not None and not activity_busy:
                        now = monotonic()
                        last_cast = state.get_last_cast()
                        due_name = timers.due(now)
                        if due_name is not None and (
                            last_cast is None or now >= last_cast + buffs["after_attack_sec"]
                        ):
                            cast_buff(due_name, epoch)
                            continue

                    state.interrupt.wait(_POLL_SEC)
            except Exception:
                state.stop("error")
                release_all_safe()
                raise

        actuator_error: list[BaseException] = []

        def actuator_entry() -> None:
            try:
                actuator_loop()
            except BaseException as exc:
                actuator_error.append(exc)

        thread: Thread | None = None
        if needs_monitor:
            thread = Thread(target=actuator_entry, name="ManualAssistActuator", daemon=True)

        reported_focus: bool | None = None
        frame_seq = 0
        last_preview_at = float("-inf")
        unverified_focus_since: float | None = None
        verifying_frame_sent = False
        final_reason = "error"
        health_trigger = None

        def finish_health_stop(at, epoch, hp):
            """After the actuator exits, require a second independent, safe observation."""
            def veto(reason):
                return dict(action=args.hp_stop_action, reason=reason, attempted=False, pressed=False,
                            interrupted=False, confirmed=False, stop_reason="health")

            if not needs_input:
                return veto("read_only")
            if not _is_finite_real(hp) or not 0 < hp <= hp_stop_pct:
                return veto("health_unreadable")
            if args.hp_stop_action == "stop":
                return veto("stop_only")
            if actuator_error or (thread is not None and thread.is_alive()):
                return veto("actuator_error")
            # stop() increments the focus epoch once. Any other change means
            # a stop or focus loss raced the capture, even if focus returned.
            if state.snapshot()[2] != epoch + 1:
                return veto("focus_changed")
            if getattr(warning, "waiting", False):
                return veto("warning_pending")

            blocked = None

            def exit_guard():
                nonlocal blocked
                if blocked:
                    return blocked
                if use_main_runloop:
                    patrol_platform.pump_events(0.0)
                blocked = fatal_guard()
                if not blocked:
                    ok, _ = check_window_front("post_capture", capture_window=cap.hwnd)
                    # Window queries can take time. A stop while checking the
                    # foreground must invalidate the very next key-down.
                    blocked = fatal_guard() or (None if ok else "focus")
                return blocked

            from src.decision.health_exit import run_health_exit
            if reason := exit_guard():
                return veto(reason)
            if not 0 <= monotonic() - at <= max_gap_sec:
                return veto("stale_frame")
            stopped = SimpleNamespace(reason="health", stopped=state.done, hp_min=hp_stop_pct,
                                      last_cast=state.get_last_cast())
            try:
                result = run_health_exit(
                    profile=profile, args=args, executor=stopped, keys=raw_keys, guard=exit_guard,
                    cap=cap, window=window, warning=warning, appearance=appearance, trigger_hp=hp,
                    read_hp=lambda frame: V10Pipeline.read_vitals(hud, frame)[0], clock=monotonic,
                )
                # A stop can arrive after key-down. Keep the actual dispatch
                # result while preserving the user's stop or emergency lock.
                if blocked:
                    result["interlock"] = blocked
                return result
            finally:
                release_all_safe()

        def suspend(reason):
            # The actuator can only revoke an epoch. The main thread alone
            # grants a fresh one after independent observations.
            if state.mark_unfocused():
                release_all_safe()
            if recovery.reason is None:
                warning.invalidate()
                if accounting is not None:
                    accounting.focus(False, monotonic())
            recovery.enter(reason)

        def report_unfocused(focus_diag: Mapping[str, Any] | None) -> None:
            nonlocal reported_focus, unverified_focus_since
            unverified_focus_since = None
            if recovery and (reported_focus is True or recovery.reason):
                suspend("stalled" if (focus_diag or {}).get("focus_cause") == "stalled" else "focus")
            if state.mark_unfocused():
                release_all_safe()
            if reported_focus is not False:
                reported_focus = False
                _emit_safe(observer, "manual", focused=False)
                monitor.event("manual", focused=False)
                if accounting is not None:
                    accounting.focus(False, monotonic())
            feedback.waiting("unfocused", **_sanitize_focus_detail(focus_diag))

        def reject_stale_frame(at: float, now: float) -> bool:
            if now - at <= max_gap_sec:
                return False
            if recovery:
                suspend("stalled")
                wait_main(_STANDBY_POLL_SEC)
                return True
            _, ready, _, last_safe_at = state.snapshot()
            if ready and last_safe_at is not None and now - last_safe_at > max_gap_sec:
                state.stop("stalled")
            else:
                feedback.waiting("frame_stale")
                wait_main(_CAPTURE_IDLE_SEC)
            return True

        review = ManualReview(args, observer, profile, monotonic(), hp_stop_pct)
        try:
            start_accounting = getattr(monitor, "start_accounting", None)
            accounting = start_accounting(profile, observer) if start_accounting else None
            monitor.event("running")
            _emit_startup_feedback()
            # Start only after all session checks succeed.
            while not state.done.is_set():
                reason = fatal_guard()
                if reason is not None:
                    state.stop(reason)
                    break
                loss = state.take_input_loss()
                if loss is not None:
                    verifying_frame_sent = False
                    release_all_safe()
                    report_unfocused(loss)
                refresh_focus_events()
                ok, focus_diag = check_window_front("pre_capture")
                if not ok:
                    verifying_frame_sent = False
                    report_unfocused(focus_diag)
                    wait_main(_STANDBY_POLL_SEC)
                    continue

                _, focus_ready, capture_epoch, _ = state.snapshot()
                if not focus_ready:
                    if cap.find_window() != window:
                        # Also require a unique profile match before rearming.
                        if recovery:
                            suspend("window_identity")
                        feedback.waiting("window_not_unique")
                        wait_main(_STANDBY_POLL_SEC)
                        continue
                    if not verifying_frame_sent:
                        verifying_frame_sent = True
                        feedback.waiting("verifying_frame")
                at, frame = timed_capture(cap, clock=monotonic)
                if frame is not None:
                    monitor.capture()
                reason = fatal_guard()
                if reason is not None:
                    state.stop(reason)
                    break
                refresh_focus_events()
                cap_hwnd = cap.hwnd
                ok, focus_diag = check_window_front("post_capture", capture_window=cap_hwnd)
                if not ok:
                    report_unfocused(focus_diag)
                    wait_main(_STANDBY_POLL_SEC)
                    continue
                now = monotonic()
                if frame is None:
                    if recovery:
                        suspend("capture")
                        wait_main(_STANDBY_POLL_SEC)
                        continue
                    _, focus_ready, _, last_safe_at = state.snapshot()
                    if focus_ready and last_safe_at is not None and now - last_safe_at > max_gap_sec:
                        state.stop("capture")
                        break
                    if unverified_focus_since is None:
                        unverified_focus_since = now
                    elif now - unverified_focus_since > max_gap_sec:
                        state.stop("capture")
                        break
                    feedback.waiting("capture_none")
                    wait_main(_CAPTURE_IDLE_SEC)
                    continue
                if reject_stale_frame(at, now):
                    continue

                delayed = False
                try:
                    detected = warning.poll(frame)[0]
                except WarningScanDelayed:
                    if not recovery:
                        raise
                    suspend("warning_ocr_pending")
                    delayed, detected = True, False
                if detected:
                    state.stop("human_required")
                    break
                if appearance.poll(frame, at):
                    state.stop("appearance_alert")
                    break
                hp, mp = V10Pipeline.read_vitals(hud, frame)
                if not _is_finite_real(hp) or not hp_stop_pct < hp <= 100:
                    valid = _is_finite_real(hp) and 0 <= hp <= 100
                    if recovery and not valid:
                        suspend("health_unreadable")
                        wait_main(_STANDBY_POLL_SEC)
                        continue
                    state.stop("health")
                    _observe_vitals(monitor, cap, frame_seq + 1, at, hp if valid else None, mp)
                    feedback.emit("safety", "health_low" if valid else "health_unreadable",
                                  hp=round(hp, 1) if valid else None, cutoff=hp_stop_pct)
                    health_trigger = at, capture_epoch, hp
                    break
                if delayed or getattr(warning, "waiting", False):
                    if recovery:
                        recovery.last = None
                    feedback.waiting("warning_ocr_pending")
                    wait_main(_STANDBY_POLL_SEC if delayed else _CAPTURE_IDLE_SEC)
                    continue

                # Re-check focus right before authorizing the frame.
                refresh_focus_events()
                ok, focus_diag = check_window_front("authorize", capture_window=cap_hwnd)
                if not ok:
                    report_unfocused(focus_diag)
                    wait_main(_STANDBY_POLL_SEC)
                    continue
                if reject_stale_frame(at, monotonic()):
                    continue

                if recovery and (original_ink is None or recovery.reason):
                    current_ink = identity_ink(frame, profile)
                    if not current_ink or (original_ink is not None and current_ink != original_ink):
                        suspend("identity_mismatch")
                        wait_main(_STANDBY_POLL_SEC)
                        continue
                    original_ink = current_ink
                    if recovery.reason and not recovery.confirm(at, max_gap_sec):
                        wait_main(_CAPTURE_IDLE_SEC)
                        continue
                    if (reason := fatal_guard()) is not None:
                        state.stop(reason)
                        break
                unverified_focus_since = None
                if state.mark_focused_safe(at, epoch=capture_epoch) is None:
                    continue  # A defocus observed during capture invalidates this frame.
                if recovery and recovery.reason:
                    recovery.resume()
                    if accounting is not None and reported_focus is True:
                        accounting.focus(True, at)
                verifying_frame_sent = False
                recovered = feedback.clear_waiting()
                frame_seq += 1
                if reported_focus is not True:
                    monitor.event("manual", focused=True)
                    if accounting is not None:
                        accounting.focus(True, at)
                _observe_vitals(monitor, cap, frame_seq, at, hp, mp)
                preview = now - last_preview_at >= _PREVIEW_MIN_INTERVAL_SEC
                evidence = review.observe(frame_seq, at, frame, hp, mp, preview=preview)
                if accounting is not None:
                    accounting.offer(frame, at)
                if reported_focus is not True or recovered:
                    reported_focus = True
                    _emit_safe(observer, "manual", focused=True)
                if thread is not None and thread.ident is None:
                    thread.start()
                if preview:
                    last_preview_at = now
                    _emit_preview(observer, frame_seq, hp, mp, frame, evidence)

                if actuator_error:
                    raise actuator_error[0]
                wait_main(_CAPTURE_IDLE_SEC)
        except KeyboardInterrupt:
            state.stop("manual")
        except Exception:
            state.stop("error")
            raise
        finally:
            final_reason = state.stop_reason or "error"
            state.done.set()
            state.interrupt.set()
            if thread is not None and thread.ident is not None:
                thread.join(timeout=2.0)
            release_all_safe()
            final_reason = state.stop_reason or final_reason
            ended = monotonic()
            details = {}
            try:
                if final_reason == "health" and health_trigger is not None and not appearance.hit:
                    result = finish_health_stop(*health_trigger)
                    details["health_exit"] = result
                    cause = result.get("interlock") or result["reason"].rsplit(":", 1)[-1]
                    if cause in ("human_required", "lie_detector"):
                        final_reason = "human_required"
                    elif cause == "global_stop":
                        final_reason = "global_stop"
                if appearance.hit:
                    final_reason = "appearance_alert"
                    announce_appearance(appearance.hit)
                elif final_reason == "human_required":
                    LieDetectorGuard(raw_keys).trigger_alarm("manual_assist")
                if final_reason not in ("paused", "global_stop") and (args.execute or final_reason in _EMERGENCY_REASONS):
                    announce_stop("手动辅助", final_reason)
            finally:
                # Do not drain JPEGs until input has stopped and urgent
                # health exits have finished. Manual time stays off the auto timer.
                details.update(review.finish(final_reason, ended))
                monitor.finish(final_reason)
                support = make_support(
                    args.profile, args.job, args.character, window, pid, timers, state.get_last_cast()
                )
                _emit_safe(observer, "final", reason=final_reason, elapsed=0, support=support, **details)
        if actuator_error and final_reason == "error":
            raise actuator_error[0]
