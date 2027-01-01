"""Guarded, opt-in combat, patrol and support actions for classic_cn.

Responsibilities:
- Strict profile-scoped configuration (``classic_controls`` merged into ``classic_cn``).
- Read-only mode never constructs or imports an input controller.
- Execute mode requires unique foreground window identity and releases input on focus loss,
  emergency hotkeys (configured ``stop`` / ``pause`` / ``terminate`` and existing
  ``desktop_hotkeys.stop`` / ``safety.focus_guard.*``), observer stop signals,
  context interlocks, low/invalid health, clock faults, or deadlines. A stale frame immediately
  releases movement. The session may wait for fresh authorization, without replaying it.
- Dedicated watchdog thread monitors continuous walking holds and releases keys
  automatically when frames stop updating or any safety condition trips.
- Asynchronous full-screen Chinese OCR anti-bot warning scanner reusing
  ``src.vision.stat_checker.run_ocr_on_frame`` (no MSCW title templates); blocks
  all input before initial clean confirmation and escalates hits, suspects, errors,
  or timeouts to ``human_required``.
- Walking and rope travel share the same expiring movement lease. A rope
  jump is the sole two-key tap. Manual macro attacks need a new guarded frame.
  A return scroll is a terminal health action only, never a route command.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
import math
import re
import sys
from threading import Event, Lock, RLock, Thread
from time import get_clock_info, monotonic
from typing import Any

import numpy as np

from src.core.keys import _conflict_key, normalize_binding_key, profile_capture_keys
from src.vision import stat_checker
from tools.trial_context import observer_stop

WALK_ACTIONS: frozenset[str] = frozenset({"left", "right"})
_ROPE_KEYS = {"climb": "up", "descend": "down"}
POTION_ACTIONS: frozenset[str] = frozenset({"potion_hp", "potion_mp"})
FACE_ACTIONS: frozenset[str] = frozenset({"face_left", "face_right"})
ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {"left", "right", "wait", "attack", "potion_hp", "potion_mp", "face_left", "face_right", "stop"}
)
_FACE_KEY_ACTION: dict[str, str] = {"face_left": "left", "face_right": "right"}
_PROFILE_ID = "classic_cn"
_MAX_ATTACK_TAP_SEC = 0.15
_MODIFIER_CONFLICT_ALIASES: dict[str, str] = {
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "alt_l": "alt",
    "alt_r": "alt",
    "shift_l": "shift",
    "shift_r": "shift",
}


def _binding_conflict_key(raw: str) -> str:
    norm = _conflict_key(raw)
    return _MODIFIER_CONFLICT_ALIASES.get(norm, norm)


def _send(keys: Any, method: str, key: str) -> None:
    checked = getattr(keys, "try_" + method, None)
    if checked is None:
        getattr(keys, method)(key)
    elif not checked(key):
        raise OSError(f"Windows rejected {method}")


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_mapping(parent: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    raw = parent.get(key)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Missing or invalid mapping: {label}")
    return raw


def _require_positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Invalid {label}: expected positive int")
    return value


def _require_finite_float(
    value: Any,
    label: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
) -> float:
    if not _is_real_number(value):
        raise ValueError(f"Invalid {label}: expected number")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Invalid {label}: must be finite")
    if min_value is not None:
        if min_exclusive and not (num > min_value):
            raise ValueError(f"Invalid {label}: must be > {min_value}")
        if not min_exclusive and not (num >= min_value):
            raise ValueError(f"Invalid {label}: must be >= {min_value}")
    if max_value is not None and not (num <= max_value):
        raise ValueError(f"Invalid {label}: must be <= {max_value}")
    return num


def _normalize_text(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _normalize_terms(raw: Any, label: str, *, required: bool) -> tuple[str, ...]:
    if raw is None and not required:
        return ()
    if not isinstance(raw, list) or (required and not raw):
        raise ValueError(f"Invalid {label}: expected {'non-empty ' if required else ''}list of strings")
    terms: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid {label}: blank or non-string term")
        norm = _normalize_text(item)
        if not norm:
            raise ValueError(f"Invalid {label}: term has no alphanumeric/CJK chars: {item!r}")
        if norm not in terms:
            terms.append(norm)
    if required and not terms:
        raise ValueError(f"Invalid {label}: no usable warning terms")
    return tuple(terms)


@dataclass(frozen=True)
class _WarningConfig:
    warning_terms: tuple[str, ...]
    suspect_terms: tuple[str, ...]
    min_ocr_confidence: float
    scan_interval_sec: float
    scan_timeout_sec: float
    max_frame_age_sec: float


@dataclass(frozen=True)
class _ClassicConfig:
    frame_size: tuple[int, int]
    bindings: dict[str, str]
    tap_cooldowns: dict[str, float]
    stop_hotkeys: tuple[str, ...]
    hotkey_reasons: dict[str, str]
    hp_stop_pct: float
    mp_stop_pct: float | None
    stale_frame_sec: float
    max_walk_hold_sec: float
    attack_tap_sec: float
    attack_cooldown_sec: float
    potion_cooldown_sec: float
    face_tap_sec: float
    watchdog_interval_sec: float
    future_clock_tolerance_sec: float
    max_runtime_sec: float
    warning: _WarningConfig


def _load_classic_config(profile: Mapping[str, Any]) -> _ClassicConfig:
    if not isinstance(profile, Mapping):
        raise ValueError("Profile must be a mapping")
    if profile.get("profile_name") != _PROFILE_ID:
        raise ValueError(f"ClassicActuator only supports {_PROFILE_ID!r} profile")
    game_ver = profile.get("game_version")
    if game_ver is not None and game_ver != _PROFILE_ID:
        raise ValueError(f"Profile game_version mismatch: expected {_PROFILE_ID!r}")

    controls = _require_mapping(profile, "classic_controls", "classic_controls")
    if type(controls.get("manual", False)) is not bool:
        raise ValueError("Invalid classic_controls.manual")

    raw_size = controls.get("frame_size")
    mob_size = (
        ((profile.get("vision") or {}).get("detection") or {}).get("mob_appearance") or {}
    ).get("frame_size")
    if raw_size is None:
        raw_size = mob_size
    if (
        not isinstance(raw_size, (list, tuple))
        or len(raw_size) != 2
        or not all(type(v) is int and v > 0 for v in raw_size)
    ):
        raise ValueError("Invalid classic_controls.frame_size")
    frame_size = (int(raw_size[0]), int(raw_size[1]))
    if (
        isinstance(mob_size, (list, tuple))
        and len(mob_size) == 2
        and all(type(v) is int and v > 0 for v in mob_size)
        and (int(mob_size[0]), int(mob_size[1])) != frame_size
    ):
        raise ValueError("classic_controls.frame_size disagrees with profile mob_appearance.frame_size")

    hk_cfg = _require_mapping(controls, "hotkeys", "classic_controls.hotkeys")
    hotkey_reasons: dict[str, str] = {}

    def _register_hotkey(raw_key: Any, label: str, reason: str) -> None:
        canon = normalize_binding_key(raw_key, label)
        # Prefer global_stop over generic hotkey when the same key is listed in both sections.
        if canon not in hotkey_reasons or reason == "global_stop":
            hotkey_reasons[canon] = reason

    for field, reason in (("pause", "hotkey"), ("terminate", "hotkey"), ("stop", "global_stop")):
        _register_hotkey(hk_cfg.get(field), f"classic_controls.hotkeys.{field}", reason)

    safety_cfg = profile.get("safety") if isinstance(profile.get("safety"), Mapping) else {}
    fg_cfg = safety_cfg.get("focus_guard") if isinstance(safety_cfg.get("focus_guard"), Mapping) else {}
    for field in ("pause_hotkey", "terminate_hotkey"):
        if fg_cfg.get(field) is not None:
            _register_hotkey(fg_cfg[field], f"safety.focus_guard.{field}", "hotkey")

    reserved_hotkey_conflicts: set[str] = set()
    desktop_hk = profile.get("desktop_hotkeys")
    if isinstance(desktop_hk, Mapping):
        if desktop_hk.get("stop") is not None:
            _register_hotkey(desktop_hk["stop"], "desktop_hotkeys.stop", "global_stop")
        for field, raw_hk in desktop_hk.items():
            if field == "stop" or raw_hk is None:
                continue
            if isinstance(raw_hk, str) and raw_hk.strip():
                reserved_hotkey_conflicts.add(_binding_conflict_key(raw_hk))
    reserved_hotkey_conflicts.update(_binding_conflict_key(v) for v in hotkey_reasons)

    kb_cfg = controls.get("keybindings")
    if kb_cfg is None:
        kb_cfg = {}
    if not isinstance(kb_cfg, Mapping):
        raise ValueError("Invalid classic_controls.keybindings")
    base_kb = profile.get("keybindings") if isinstance(profile.get("keybindings"), Mapping) else {}
    raw_bindings: dict[str, Any] = {}
    for action in ("left", "right", "attack"):
        raw_bindings[action] = kb_cfg.get(action, base_kb.get(action))
    extras = controls.get("support_cooldowns", {})
    if not isinstance(extras, Mapping) or any(
        not isinstance(action, str) or not re.fullmatch(r"pet_food|loot|buff_[1-9][0-9]*", action)
        for action in extras
    ):
        raise ValueError("Invalid classic_controls.support_cooldowns")
    if "town" in kb_cfg and "hide" in kb_cfg:
        raise ValueError("Choose one low HP response")
    for action in ("potion_hp", "potion_mp", "town", "hide", "up", "down", "jump",
                   "low_trigger", "high_trigger", *extras):
        raw_key = kb_cfg.get(action)
        if raw_key is not None:
            raw_bindings[action] = raw_key

    reserved_hotkey_conflicts.update(_binding_conflict_key(v) for v in profile_capture_keys(profile))
    seen_conflicts: dict[str, str] = {}
    for action, raw_key in raw_bindings.items():
        if isinstance(raw_key, str) and raw_key.strip():
            ckey = _binding_conflict_key(raw_key)
            if ckey in reserved_hotkey_conflicts:
                raise ValueError("Control keybindings collide with emergency hotkeys")
            if ckey in seen_conflicts:
                raise ValueError(
                    f"Control keybindings must be distinct ({seen_conflicts[ckey]} and {action} collide on {ckey!r})"
                )
            seen_conflicts[ckey] = action

    bindings: dict[str, str] = {}
    for action, raw_key in raw_bindings.items():
        bindings[action] = normalize_binding_key(raw_key, f"classic_controls.keybindings.{action}")

    health_cfg = _require_mapping(controls, "health", "classic_controls.health")
    hp_stop_pct = _require_finite_float(
        health_cfg.get("hp_stop_pct"),
        "classic_controls.health.hp_stop_pct",
        min_value=0.0,
        min_exclusive=True,
        max_value=99.999,
    )
    if type(health_cfg.get("hp_stop_enabled", True)) is not bool:
        raise ValueError("Invalid classic_controls.health.hp_stop_enabled")
    if health_cfg.get("hp_stop_enabled") is False:
        if "town" in bindings or "hide" in bindings:
            raise ValueError("Exit action requires low HP protection")
        hp_stop_pct = 0.0
    raw_mp_stop = health_cfg.get("mp_stop_pct")
    mp_stop_pct = None if raw_mp_stop is None else _require_finite_float(
        raw_mp_stop,
        "classic_controls.health.mp_stop_pct",
        min_value=0.0,
        min_exclusive=False,
        max_value=99.999,
    )

    timing_cfg = _require_mapping(controls, "timing", "classic_controls.timing")
    stale_frame_sec = _require_finite_float(
        timing_cfg.get("stale_frame_sec"), "classic_controls.timing.stale_frame_sec", min_value=0.0, min_exclusive=True
    )
    max_walk_hold_sec = _require_finite_float(
        timing_cfg.get("max_walk_hold_sec"), "classic_controls.timing.max_walk_hold_sec", min_value=0.0, min_exclusive=True
    )
    attack_tap_sec = _require_finite_float(
        timing_cfg.get("attack_tap_sec"),
        "classic_controls.timing.attack_tap_sec",
        min_value=0.0,
        min_exclusive=True,
        max_value=_MAX_ATTACK_TAP_SEC,
    )
    attack_cooldown_sec = _require_finite_float(
        timing_cfg.get("attack_cooldown_sec"),
        "classic_controls.timing.attack_cooldown_sec",
        min_value=attack_tap_sec,
        min_exclusive=True,
    )
    tap_cooldowns = {}
    for action, interval in extras.items():
        if action not in bindings:
            raise ValueError(f"Missing classic_controls.keybindings.{action}")
        tap_cooldowns[action] = _require_finite_float(
            interval, f"support_cooldowns.{action}", min_value=attack_tap_sec, min_exclusive=True)
    if "up" in bindings or "down" in bindings:
        if not {"up", "down", "jump"}.issubset(bindings):
            raise ValueError("转层必须配置上、下和跳跃按键。")
        tap_cooldowns["rope_jump"] = _require_finite_float(
            timing_cfg.get("rope_jump_cooldown_sec"), "rope_jump_cooldown_sec",
            min_value=attack_tap_sec, min_exclusive=True)
    for height in ("low", "high"):
        if height + "_trigger" in bindings or controls.get("jump_throw"):
            if "jump" not in bindings:
                raise ValueError("跳攻需要跳跃按键。")
            _require_finite_float(timing_cfg.get(height + "_delay_sec"), height + "_delay_sec",
                                  min_value=attack_tap_sec, max_value=stale_frame_sec, min_exclusive=True)
            tap_cooldowns["jump_" + height] = attack_cooldown_sec
    if "jump_low" in tap_cooldowns or "jump_high" in tap_cooldowns:
        for name in ("manual_low_repeat_sec", "manual_repeat_sec"):
            _require_finite_float(timing_cfg.get(name), name, min_value=attack_cooldown_sec,
                                  min_exclusive=False)
    raw_potion_cooldown = timing_cfg.get("potion_cooldown_sec")
    potion_cooldown_sec = (
        attack_cooldown_sec
        if raw_potion_cooldown is None
        else _require_finite_float(
            raw_potion_cooldown,
            "classic_controls.timing.potion_cooldown_sec",
            min_value=attack_tap_sec,
            min_exclusive=True,
        )
    )
    raw_face_tap = timing_cfg.get("face_tap_sec")
    face_tap_sec = (
        attack_tap_sec
        if raw_face_tap is None
        else _require_finite_float(
            raw_face_tap,
            "classic_controls.timing.face_tap_sec",
            min_value=0.0,
            min_exclusive=True,
            max_value=_MAX_ATTACK_TAP_SEC,
        )
    )
    watchdog_interval_sec = _require_finite_float(
        timing_cfg.get("watchdog_interval_sec"),
        "classic_controls.timing.watchdog_interval_sec",
        min_value=0.0,
        min_exclusive=True,
        max_value=0.25,
    )
    future_clock_tolerance_sec = _require_finite_float(
        timing_cfg.get("future_clock_tolerance_sec"),
        "classic_controls.timing.future_clock_tolerance_sec",
        min_value=0.0,
        min_exclusive=False,
        max_value=1.0,
    )
    max_runtime_sec = _require_finite_float(
        timing_cfg.get("max_runtime_sec"), "classic_controls.timing.max_runtime_sec", min_value=0.0, min_exclusive=True
    )

    ld_cfg = _require_mapping(controls, "lie_detector", "classic_controls.lie_detector")
    safety_ld = safety_cfg.get("lie_detector") if isinstance(safety_cfg.get("lie_detector"), Mapping) else {}
    if ld_cfg.get("enabled") is not True:
        raise ValueError("classic_controls.lie_detector.enabled must be True")
    if safety_ld.get("enabled") is False:
        raise ValueError("safety.lie_detector.enabled cannot be False for classic_cn")
    if ld_cfg.get("ocr_full_screen") is not True:
        raise ValueError("classic_controls.lie_detector.ocr_full_screen must be True")
    if ld_cfg.get("title_templates") or safety_ld.get("title_templates"):
        raise ValueError("classic_cn must not configure lie detector title_templates")

    warning_terms = _normalize_terms(
        ld_cfg.get("warning_terms"), "classic_controls.lie_detector.warning_terms", required=True
    )
    suspect_terms = _normalize_terms(
        ld_cfg.get("suspect_terms"), "classic_controls.lie_detector.suspect_terms", required=False
    )
    min_ocr_confidence = _require_finite_float(
        ld_cfg.get("min_ocr_confidence"),
        "classic_controls.lie_detector.min_ocr_confidence",
        min_value=0.0,
        max_value=1.0,
    )
    scan_interval_sec = _require_finite_float(
        ld_cfg.get("scan_interval_sec"),
        "classic_controls.lie_detector.scan_interval_sec",
        min_value=0.0,
        min_exclusive=True,
    )
    scan_timeout_sec = _require_finite_float(
        ld_cfg.get("scan_timeout_sec"),
        "classic_controls.lie_detector.scan_timeout_sec",
        min_value=scan_interval_sec,
        min_exclusive=True,
    )
    max_frame_age_sec = _require_finite_float(
        ld_cfg.get("max_frame_age_sec"),
        "classic_controls.lie_detector.max_frame_age_sec",
        min_value=0.0,
        min_exclusive=True,
    )

    return _ClassicConfig(
        frame_size=frame_size,
        bindings=bindings,
        tap_cooldowns=tap_cooldowns,
        stop_hotkeys=tuple(hotkey_reasons.keys()),
        hotkey_reasons=hotkey_reasons,
        hp_stop_pct=hp_stop_pct,
        mp_stop_pct=mp_stop_pct,
        stale_frame_sec=stale_frame_sec,
        max_walk_hold_sec=max_walk_hold_sec,
        attack_tap_sec=attack_tap_sec,
        attack_cooldown_sec=attack_cooldown_sec,
        potion_cooldown_sec=potion_cooldown_sec,
        face_tap_sec=face_tap_sec,
        watchdog_interval_sec=watchdog_interval_sec,
        future_clock_tolerance_sec=future_clock_tolerance_sec,
        max_runtime_sec=max_runtime_sec,
        warning=_WarningConfig(
            warning_terms=warning_terms,
            suspect_terms=suspect_terms,
            min_ocr_confidence=min_ocr_confidence,
            scan_interval_sec=scan_interval_sec,
            scan_timeout_sec=scan_timeout_sec,
            max_frame_age_sec=max_frame_age_sec,
        ),
    )


def _resolve_hotkey_vk(key_name: str) -> int:
    canon = normalize_binding_key(key_name, "hotkey")
    if sys.platform == "win32":
        from src.input.windows import key_name_to_vk

        return int(key_name_to_vk(canon) or 0)
    if sys.platform == "darwin":
        from pynput.keyboard import Key

        member_name = "esc" if canon == "escape" else canon
        key = Key.__members__.get(member_name)
        return int(key.value.vk or 0) if key is not None else 0
    return 0


def _build_default_hotkey_probe(hotkey_names: Sequence[str]) -> Callable[[str], bool]:
    vks: dict[str, int] = {}
    for name in hotkey_names:
        vk = _resolve_hotkey_vk(name)
        if vk <= 0:
            raise RuntimeError(f"Emergency hotkey unavailable on {sys.platform}: {name!r}")
        vks[name] = vk

    if sys.platform == "win32":
        import ctypes

        user32 = ctypes.windll.user32

        def _win_probe(key_name: str) -> bool:
            vk = vks.get(key_name, 0)
            return vk > 0 and bool(user32.GetAsyncKeyState(vk) & 0x8000)

        return _win_probe

    import Quartz

    def _mac_probe(key_name: str) -> bool:
        vk = vks.get(key_name, 0)
        return vk > 0 and bool(
            Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateCombinedSessionState, vk)
        )

    return _mac_probe


def _default_window_finder(profile: Mapping[str, Any]) -> tuple[int, int] | None:
    from tools import patrol_platform
    if patrol_platform.is_windows():
        return patrol_platform.find_unique_win32_window(profile)
    return None


def _default_front_probe(window: int, pid: int) -> bool:
    from tools import patrol_platform
    if patrol_platform.is_windows():
        return patrol_platform.is_win32_window_active_front(window, pid)
    return False


def _delta_ms(delta: float | None) -> float | None:
    if delta is None or not math.isfinite(delta):
        return None
    return round(delta * 1000.0, 1)


def _validate_frame(frame: Any, expected_size: tuple[int, int]) -> bool:
    if not isinstance(frame, np.ndarray):
        return False
    width, height = expected_size
    return frame.dtype == np.uint8 and frame.shape == (height, width, 3) and frame.size > 0


class ClassicWarningScanner:
    """Async full-screen Chinese OCR warning scanner without title templates.

    Reuses ``src.vision.stat_checker.run_ocr_on_frame`` so RapidOCR stays
    initialized once and serialized by ``stat_checker._OCR_LOCK``.
    Never queues frames and never mutates actuator state from the worker thread.
    """

    def __init__(
        self,
        cfg: _WarningConfig,
        *,
        ocr_runner: Callable[[np.ndarray], Sequence[stat_checker.OcrTextBox]] | None = None,
    ) -> None:
        self._cfg = cfg
        self._ocr_runner = ocr_runner
        self._lock = Lock()
        self._pending: Future[tuple[bool, float, str | None]] | None = None
        self._started: float | None = None
        self._last_completed: float | None = None
        self._confirmed = False
        self._discard_clean = False
        self.recover_timeout = False
        self._closed = False
        self._fault_detail: str | None = None
        self._last_thread: Thread | None = None

    @property
    def confirmed(self) -> bool:
        with self._lock:
            return self._confirmed

    def invalidate(self) -> None:
        """An in-flight warning is binding even if a clean result would now be stale."""
        with self._lock:
            self._confirmed = False
            self._discard_clean = self._pending is not None
            if self._pending is None:
                self._started = None

    def _evaluate_boxes(self, boxes: Any) -> tuple[bool, float, str | None]:
        if boxes is None or not isinstance(boxes, Sequence) or isinstance(boxes, (str, bytes)):
            raise ValueError("Invalid OCR result container")
        cfg = self._cfg
        confident_parts: list[str] = []
        best_conf = 0.0
        for box in boxes:
            text = getattr(box, "text", None)
            score = getattr(box, "score", None)
            if not isinstance(text, str):
                raise ValueError("Invalid OCR box text")
            if not _is_real_number(score):
                raise ValueError("Invalid OCR box score")
            score_f = float(score)
            norm = _normalize_text(text)
            if not norm:
                continue
            if not math.isfinite(score_f) or score_f < 0.0 or score_f > 1.0:
                if any(term in norm for term in cfg.warning_terms) or any(
                    term in norm for term in cfg.suspect_terms
                ):
                    return True, 1.0, "lie_detector_suspect"
                continue
            if score_f >= cfg.min_ocr_confidence:
                confident_parts.append(norm)
                best_conf = max(best_conf, score_f)
                if any(term in norm for term in cfg.warning_terms):
                    return True, score_f, "lie_detector_warning"
                if any(term in norm for term in cfg.suspect_terms):
                    return True, score_f, "lie_detector_suspect"
            else:
                if any(term in norm for term in cfg.warning_terms) or any(
                    term in norm for term in cfg.suspect_terms
                ):
                    return True, score_f, "lie_detector_suspect"

        joined = "".join(confident_parts)
        if joined:
            if any(term in joined for term in cfg.warning_terms):
                return True, best_conf, "lie_detector_warning"
            if any(term in joined for term in cfg.suspect_terms):
                return True, best_conf, "lie_detector_suspect"
        return False, 0.0, None

    def _run_worker(self, pending: Future[tuple[bool, float, str | None]], snapshot: np.ndarray) -> None:
        try:
            runner = stat_checker.run_ocr_on_frame if self._ocr_runner is None else self._ocr_runner
            boxes = runner(snapshot)
            result = self._evaluate_boxes(boxes)
        except Exception as exc:
            pending.set_exception(exc)
        else:
            pending.set_result(result)

    def poll_pending(self, now: float) -> str | None:
        """Check any in-flight OCR future or timeout without starting a new scan.

        Returns ``None`` if safe/pending within timeout, or a non-empty detail string
        indicating ``human_required`` escalation (warning, suspect, error, timeout).
        """
        with self._lock:
            if self._fault_detail is not None:
                return self._fault_detail
            if self._pending is None:
                return None
            if self._pending.done():
                pending = self._pending
                self._pending = None
                self._last_completed = now
                try:
                    detected, _score, detail = pending.result()
                except Exception as exc:
                    self._fault_detail = f"ocr_error:{type(exc).__name__}"
                    return self._fault_detail
                if detected:
                    self._fault_detail = detail or "lie_detector_warning"
                    return self._fault_detail
                if self._discard_clean:
                    self._started = None
                    self._discard_clean = False
                else:
                    self._confirmed = True
                return None
            if self._started is None or now < self._started:
                self._fault_detail = "ocr_clock_error"
                return self._fault_detail
            if now - self._started >= self._cfg.scan_timeout_sec:
                if self.recover_timeout:
                    return "ocr_timeout"
                self._fault_detail = "ocr_timeout"
                return self._fault_detail
            return None

    def poll(self, frame: np.ndarray, at: float, now: float) -> tuple[bool, str | None]:
        """Advance async OCR and return ``(confirmed_clean, fault_detail)``."""
        fault = self.poll_pending(now)
        if fault is not None:
            return False, fault
        with self._lock:
            if self._closed:
                return False, self._fault_detail
            should_start = (
                self._pending is None
                and (now - at) <= self._cfg.max_frame_age_sec
                and (self._started is None or (now - self._started) >= self._cfg.scan_interval_sec)
            )
            if self._started is not None and now < self._started:
                self._fault_detail = "ocr_clock_error"
                return False, self._fault_detail
            if should_start:
                self._start_locked(frame, now)
            return self._confirmed, None

    def _start_locked(self, frame: np.ndarray, now: float) -> Future:
        pending: Future[tuple[bool, float, str | None]] = Future()
        snapshot = frame.copy()
        self._pending = pending
        self._started = now
        worker = Thread(
            target=self._run_worker,
            args=(pending, snapshot),
            name="ClassicWarningOCR",
            daemon=True,
        )
        self._last_thread = worker
        worker.start()
        return pending

    def check_exit(self, frame: np.ndarray, now: float, budget: float) -> str | None:
        """A previous clean result cannot authorize a terminal tap."""
        with self._lock:
            if self._closed or self._pending is not None or self._fault_detail:
                return self._fault_detail or "ocr_pending"
            pending = self._start_locked(frame, now)
        try:
            detected, _, detail = pending.result(timeout=min(budget, self._cfg.scan_timeout_sec))
        except TimeoutError:
            return "ocr_timeout"
        except Exception as exc:
            return f"ocr_error:{type(exc).__name__}"
        return (detail or "lie_detector_warning") if detected else None

    def close(self, timeout: float = 0.05) -> None:
        with self._lock:
            self._closed = True
            worker = self._last_thread
        if worker is not None and worker.is_alive() and timeout > 0:
            worker.join(timeout=timeout)


class ClassicActuator:
    """All CN input actions pass the same watchdog, warning, health and focus guards."""

    def __init__(
        self,
        profile: Mapping[str, Any],
        window: int,
        pid: int,
        observer: Any,
        *,
        execute: bool,
        input_controller: Any = None,
        input_factory: Callable[[], Any] | None = None,
        window_finder: Callable[[], tuple[int, int] | None] | None = None,
        front_probe: Callable[[int, int], bool] | None = None,
        hotkey_probe: Callable[[str], bool] | None = None,
        ocr_runner: Callable[[np.ndarray], Sequence[stat_checker.OcrTextBox]] | None = None,
        clock: Callable[[], float] = monotonic,
        context_state: Any = None,
        runtime_sec: float | None = None,
        recovery_sec: float = 0.0,
        town_check: Callable[[], tuple[np.ndarray, float, float, float | None] | str] | None = None,
    ) -> None:
        if type(execute) is not bool:
            raise ValueError("execute must be a bool")
        self._window = _require_positive_int(window, "window")
        self._pid = _require_positive_int(pid, "pid")
        if observer is None or not callable(getattr(observer, "stop_reason", None)):
            raise ValueError("observer must provide a callable stop_reason()")
        if not execute and (input_controller is not None or input_factory is not None):
            raise ValueError("Read-only mode must not receive an input controller or factory")
        if input_controller is not None and input_factory is not None:
            raise ValueError("Pass either input_controller or input_factory, not both")

        self._cfg = _load_classic_config(profile)
        self._town_check = town_check
        self._health_exit: dict[str, Any] | None = None
        self._recovery_sec = _require_finite_float(
            recovery_sec,
            "recovery_sec",
            min_value=0.0,
            min_exclusive=False,
        )
        if runtime_sec is None:
            runtime_limit: float | None = self._cfg.max_runtime_sec
        else:
            parsed_runtime = _require_finite_float(
                runtime_sec,
                "runtime_sec",
                min_value=0.0,
                min_exclusive=False,
            )
            runtime_limit = None if parsed_runtime == 0.0 else parsed_runtime
        self._profile = profile
        self._observer = observer
        self.recover_transient = getattr(observer, "recover_transient", False) is True
        self._waiting: str | None = None
        self._resume_after = float("-inf")
        self._ready_at: float | None = None
        self._execute = execute
        self._clock = clock
        self._context_state = context_state

        self._keys = input_controller
        self._input_factory = input_factory
        self._window_finder = window_finder or (lambda: _default_window_finder(self._profile))
        self._front_probe = front_probe or _default_front_probe
        self._triggers = {height: self._cfg.bindings[height + "_trigger"] for height in ("low", "high")
                          if execute and height + "_trigger" in self._cfg.bindings}
        self._triggers_armed = False
        self._manual = profile["classic_controls"].get("manual", False)
        self._activity = ()
        if self._manual and execute and any(k.startswith("buff_") for k in self._cfg.tap_cooldowns):
            # A scheduled buff should not take over a physical attack or jump.
            jump = self._cfg.bindings.get("jump") or profile["keybindings"]["jump"]
            self._activity = (self._cfg.bindings["attack"], normalize_binding_key(jump, "jump"))
        self._hotkey_probe = hotkey_probe or _build_default_hotkey_probe(
            (*self._cfg.stop_hotkeys, *self._triggers.values(), *self._activity))
        self._warning = ClassicWarningScanner(self._cfg.warning, ocr_runner=ocr_runner)
        self._warning.recover_timeout = self.recover_transient

        self._last_clock = float("-inf")
        start = self._safe_clock()
        if runtime_limit is None:
            self._deadline: float | None = None
        else:
            deadline = start + runtime_limit
            if not math.isfinite(deadline):
                raise ValueError("Invalid runtime_sec: deadline overflow")
            self._deadline = deadline

        self._lock = RLock()
        self._input_init_lock = Lock()
        self._stop_event = Event()
        self._closed = False
        self._stop_reason: str | None = None
        self._stop_detail: str | None = None
        self._notified_stop = False

        self._held_action: str | None = None
        self._held_key: str | None = None
        self._chord_key: str | None = None
        self._held_since: float | None = None
        self._held_frame_at: float | None = None
        self._hold_expires_at: float | None = None
        self._tap_in_progress = False
        self._last_tap: tuple[float, str, float] | None = None
        self._recovery_deadline: float | None = None
        self._recovery_trigger_detail: str | None = None
        self._walk_expired = 0
        self._tap_expired = 0
        self._stale_dropped = 0
        self._recoveries = 0
        self._last_expiry: dict[str, Any] | None = None
        self._last_frame_at: float | None = None
        self._last_step_at: float | None = None
        self._last_attack_at: float | None = None
        self._allowed = ALLOWED_ACTIONS.union(self._cfg.tap_cooldowns)
        if "rope_jump" in self._allowed:
            self._allowed = self._allowed.union(_ROPE_KEYS)
        if self._manual:
            self._allowed = {"wait", "stop"}
            self._allowed.update(name for name in self._cfg.tap_cooldowns if name.startswith("buff_"))
            if self._triggers:
                self._allowed.add("attack")
                self._allowed.update("jump_" + height for height in self._triggers)
        self._next_action_at: dict[str, float] = {
            action: float("-inf")
            for action in ("attack", "potion_hp", "potion_mp", "face_left", "face_right", *self._cfg.tap_cooldowns)
        }

        self._watchdog = Thread(
            target=self._watchdog_loop,
            name="ClassicActuatorWatchdog",
            daemon=True,
        )
        self._watchdog.start()

    @property
    def execute(self) -> bool:
        return self._execute

    def manual_trigger(self) -> str | None:
        """Only accept a physical trigger after all keys have been released in this run."""
        if not self._triggers or self.waiting or not self.warning_confirmed:
            return None
        held = [height for height, key in self._triggers.items() if self._hotkey_probe(key)]
        with self._lock:
            if self._waiting or self._stop_reason or self._recovery_deadline is not None:
                return None
            if not held:
                self._triggers_armed = True
            return held[0] if self._triggers_armed and len(held) == 1 else None

    @property
    def waiting(self) -> str | None:
        with self._lock:
            return self._waiting

    def suspend(self, reason: str) -> None:
        with self._lock:
            self._suspend_locked(reason)

    def _suspend_locked(self, reason: str) -> None:
        if self._stop_reason is not None:
            return
        self._release_all_locked()
        if self._waiting is None:
            self._waiting = reason
        self._warning.invalidate()
        self._triggers_armed = False
        self._ready_at = self._recovery_deadline = self._recovery_trigger_detail = None
        self._resume_after = self._last_clock

    @property
    def stop_reason(self) -> str | None:
        with self._lock:
            return self._stop_reason

    @property
    def stop_detail(self) -> str | None:
        with self._lock:
            return self._stop_detail

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def warning_confirmed(self) -> bool:
        return self._warning.confirmed

    @property
    def last_tap(self) -> tuple[float, str, float] | None:
        """Source frame, action and dispatch clock of the last successful tap key-down."""
        with self._lock:
            return self._last_tap

    @property
    def walk_valid_until(self) -> float | None:
        """End of the last accepted walk, independent of the next capture time."""
        with self._lock:
            return self._hold_expires_at if self._held_action in WALK_ACTIONS else None

    @property
    def health_exit(self) -> dict[str, Any] | None:
        with self._lock:
            if self._health_exit is None:
                return None
            reason = self._stop_detail if self._stop_reason == "health" else self._stop_reason
            return dict(self._health_exit, reason=reason or "pending", confirmed=False)

    @property
    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "walk_expired": self._walk_expired,
                "tap_expired": self._tap_expired,
                "stale_dropped": self._stale_dropped,
                "recoveries": self._recoveries,
                "last_expiry": None if self._last_expiry is None else dict(self._last_expiry),
            }

    def __enter__(self) -> ClassicActuator:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _safe_clock(self) -> float:
        val = self._clock()
        if not _is_real_number(val) or not math.isfinite(float(val)):
            raise RuntimeError("Invalid monotonic clock value")
        if val < self._last_clock:
            raise RuntimeError("Monotonic clock moved backwards")
        self._last_clock = float(val)
        return self._last_clock

    def _get_context_state(self) -> Any:
        if self._context_state is not None:
            return self._context_state
        from src.core.context import context

        return context

    def _ensure_keys(self) -> Any:
        if not self._execute:
            raise RuntimeError("Input access attempted in read-only mode")
        with self._lock:
            keys = self._keys
        if keys is not None:
            return keys
        with self._input_init_lock:
            with self._lock:
                if self._keys is not None:
                    return self._keys
                if self._stop_reason is not None:
                    return None
            from tools import patrol_platform
            factory = self._input_factory or patrol_platform.create_input
            created = factory()
            with self._lock:
                if self._stop_reason is not None:
                    return None
                if self._keys is None:
                    self._keys = created
                return self._keys

    def _release_all_locked(self, *, force: bool = False) -> None:
        held_key = self._held_key
        chord_key, self._chord_key = self._chord_key, None
        keys = self._keys
        self._held_key = None
        self._held_action = None
        self._held_since = None
        self._held_frame_at = None
        self._hold_expires_at = None
        if keys is None or (not force and held_key is None):
            return
        release_err: Exception | None = None
        for key in (chord_key, held_key):
            if key is None:
                continue
            try:
                _send(keys, "key_up", key)
            except Exception as exc:
                release_err = release_err or exc
        if force:
            try:
                keys.release_all()
            except Exception as exc:
                release_err = release_err or exc
        if release_err is not None and self._stop_reason is None:
            self._halt_locked("input_error", f"key_up:{type(release_err).__name__}")

    def _record_expiry_locked(
        self,
        action: str | None,
        detail: str,
        *,
        now: float,
        held_since: float | None = None,
        expires_at: float | None = None,
        frame_at: float | None = None,
    ) -> None:
        self._last_expiry = {
            "action": action,
            "detail": detail,
            "held_ms": _delta_ms(now - held_since) if held_since is not None else None,
            "late_ms": _delta_ms(now - expires_at) if expires_at is not None else None,
            "frame_age_ms": _delta_ms(now - frame_at) if frame_at is not None else None,
        }

    def _recovery_timeout_detail(self) -> str:
        return f"recovery_timeout:{self._recovery_trigger_detail or 'stale_frame'}"

    def _enter_recovery_locked(self, detail: str) -> None:
        """A release never grants permission to repeat the old action."""
        self._triggers_armed = False
        if self._stop_reason is not None or self._recovery_deadline is not None:
            return
        if not self._recovery_sec:
            if self.recover_transient:
                self._suspend_locked("stale_frame")
            else:
                self._halt_locked("stale_frame", detail)
            return
        try:
            deadline = self._safe_clock() + self._recovery_sec
            if not math.isfinite(deadline):
                raise OverflowError
        except Exception as exc:
            self._halt_locked("clock", type(exc).__name__)
            return
        self._recovery_deadline = deadline
        self._recovery_trigger_detail = detail

    def _finish_recovery_locked(self) -> None:
        if self._recovery_deadline is not None:
            self._recovery_deadline = None
            self._recovery_trigger_detail = None
            self._recoveries += 1

    def _expire_held_locked(self, now: float) -> None:
        is_tap = self._tap_in_progress
        detail = "tap_expired" if is_tap else "hold_expired"
        self._record_expiry_locked(
            self._held_action, detail, now=now, held_since=self._held_since,
            expires_at=self._hold_expires_at, frame_at=self._held_frame_at,
        )
        self._release_all_locked()
        if is_tap:
            # key_down succeeded. The caller still owns the receipt and cooldown.
            self._tap_expired += 1
        else:
            self._walk_expired += 1
            self._enter_recovery_locked(detail)

    def _halt_locked(self, reason: str, detail: str | None = None) -> tuple[str, str]:
        if self._stop_reason is None:
            self._stop_reason = reason
            self._stop_detail = detail
            self._recovery_deadline = None
            self._stop_event.set()
            self._release_all_locked(force=True)
        return "stop", self._stop_reason

    def _notify_stop(self) -> None:
        # Emit notifications outside the key lock.
        with self._lock:
            if self._stop_reason is None or self._notified_stop:
                return
            self._notified_stop = True
            reason, detail = self._stop_reason, self._stop_detail
        self._emit_stop(reason, detail)

    def _emit_stop(self, reason: str, detail: str | None) -> None:
        event_fn = getattr(self._observer, "event", None)
        if not callable(event_fn):
            return
        try:
            if reason == "human_required":
                event_fn("human_required", source="classic_ocr", detail=detail or "warning")
            event_fn("stopping", reason=reason, detail=detail)
        except Exception:
            pass

    def _check_safety_locked(self, now: float) -> tuple[str, str | None] | None:
        if self._stop_reason is not None:
            return self._stop_reason, self._stop_detail

        # 1. Emergency hotkeys (F12 / F9 / F10 or configured aliases).
        for key_name in self._cfg.stop_hotkeys:
            try:
                pressed = bool(self._hotkey_probe(key_name))
            except Exception as exc:
                return "guard_error", f"hotkey:{type(exc).__name__}"
            if pressed:
                return self._cfg.hotkey_reasons[key_name], key_name

        # 2. Observer stop channel.
        obs_reason = observer_stop(self._observer)
        if obs_reason:
            return obs_reason, "observer"

        # 3. Shared runtime context interlock (read-only inspection).
        try:
            ctx = self._get_context_state()
            if getattr(ctx, "lie_detector_active", False):
                return "human_required", "context_lie_detector"
            if getattr(ctx, "is_running", False) or getattr(ctx, "is_paused", False):
                return "interlock", "context_active"
        except Exception as exc:
            return "guard_error", f"context:{type(exc).__name__}"

        # 4. Async OCR warning result / fault / timeout.
        ocr_fault = self._warning.poll_pending(now)
        if ocr_fault == "ocr_timeout" and self.recover_transient and self._health_exit is None:
            self._suspend_locked("warning_ocr_pending")
        elif ocr_fault is not None:
            return "human_required", ocr_fault

        # 5. Fast exact foreground HWND+PID check (full unique enumeration runs outside lock in step).
        if self._execute:
            try:
                focused = bool(self._front_probe(self._window, self._pid))
            except Exception as exc:
                return "guard_error", f"front_probe:{type(exc).__name__}"
            if not focused:
                return "focus", "focus_lost"

        return None

    def _verify_window_identity(self) -> tuple[str, str | None] | None:
        if not self._execute:
            return None
        try:
            found = self._window_finder()
        except Exception as exc:
            return "guard_error", f"window_finder:{type(exc).__name__}"
        if (
            not isinstance(found, tuple)
            or len(found) != 2
            or type(found[0]) is not int
            or type(found[1]) is not int
            or found != (self._window, self._pid)
        ):
            return "window_identity", "window_mismatch"
        return None

    def _check_health(self, hp: Any, mp: Any) -> tuple[str, str | None] | None:
        if not _is_real_number(hp):
            return "health", "hp_invalid"
        hp_val = float(hp)
        if not math.isfinite(hp_val) or not 0 < hp_val <= 100.0:
            return "health", "hp_invalid"
        if mp is not None:
            if not _is_real_number(mp):
                return "health", "mp_invalid"
            mp_val = float(mp)
            if not math.isfinite(mp_val) or mp_val < 0.0 or mp_val > 100.0:
                return "health", "mp_out_of_range"
            if self._cfg.mp_stop_pct is not None and mp_val <= self._cfg.mp_stop_pct:
                return "health", "mp_low"
        elif self._cfg.mp_stop_pct is not None:
            return "health", "mp_missing"
        if hp_val <= self._cfg.hp_stop_pct:
            return "health", "hp_low"
        return None

    def _tick_locked(self) -> float | None:
        """Synchronous guard shared by the watchdog and the foreground loop."""
        while self._stop_reason is None:
            try:
                safety = self._check_safety_locked(self._safe_clock())
                now = self._safe_clock()  # A probe may consume the last few milliseconds.
            except Exception as exc:
                self._halt_locked("clock", type(exc).__name__)
                return None
            if safety == ("focus", "focus_lost") and self.recover_transient and self._health_exit is None:
                self._suspend_locked("focus")
                safety = None
            if safety is not None:
                self._halt_locked(*safety)
            elif self._deadline is not None and now >= self._deadline:
                self._halt_locked("deadline", "max_runtime")
            elif self._recovery_deadline is not None and now >= self._recovery_deadline:
                if self.recover_transient and self._health_exit is None:
                    self._suspend_locked("stale_frame")
                else:
                    self._halt_locked("stale_frame", self._recovery_timeout_detail())
            elif self._hold_expires_at is not None and now >= self._hold_expires_at:
                # At most one release. Recheck time and focus after the OS call.
                self._expire_held_locked(now)
            else:
                return now
        return None

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(self._cfg.watchdog_interval_sec):
            with self._lock:
                if self._tick_locked() is None:
                    break
        self._notify_stop()

    def _gate_locked(self, at: float, action: str) -> tuple[str, str | None] | None:
        """Check one independent observation, including after potentially slow work."""
        now = self._tick_locked()
        if now is None:
            return "stop", self._stop_reason
        if self._waiting and action not in ("town", "hide") and (action != "wait" or at <= self._resume_after):
            return "waiting", None
        if self._health_exit is not None and action not in ("town", "hide"):
            return self._halt_locked("health", "interrupted")
        if at > now + self._cfg.future_clock_tolerance_sec:
            return self._halt_locked("clock", "future_frame")
        if self._last_frame_at is not None and at < self._last_frame_at:
            return self._halt_locked("clock", "backward_frame")
        # The old walk may expire while processing a genuinely new frame.
        # Never authorize a frame captured before the previous dispatch or
        # reuse a timestamp that was already consumed or rejected.
        duplicate = at == self._last_frame_at
        recovering = self._recovery_deadline is not None
        pre_dispatch = self._last_step_at is not None and at <= self._last_step_at
        expires = at + self._cfg.stale_frame_sec
        if now >= expires or (recovering and (pre_dispatch or duplicate)):
            self._stale_dropped += 1
            if not recovering:
                self._record_expiry_locked(action, "frame_too_old", now=now,
                                           expires_at=expires, frame_at=at)
            self._release_all_locked()
            self._last_frame_at = at
            self._enter_recovery_locked("frame_too_old")
            return ("stop", self._stop_reason) if self._stop_reason else ("await_fresh", None)
        if self._tap_in_progress:
            if action in POTION_ACTIONS and not self._cfg.bindings.get(action):
                return f"{action}_unconfigured", None
            return "tap_busy", None
        # Stop moving before slow checks for an attack, wait or opposite walk.
        # Repeat this at the final gate in case another step ran during a probe.
        if self._held_action is not None and self._held_action != action:
            self._release_all_locked()
            if self._stop_reason:
                return "stop", self._stop_reason
            # One key at most. A slow key-up can invalidate the new frame.
            return self._gate_locked(at, action)
        if duplicate:
            return "wait", None
        return None

    def step(self, frame: Any, at: Any, action: Any, hp: Any, mp: Any, *,
             valid_until: float | None = None, resume: bool = False) -> tuple[str, str | None]:
        """Validate a new plan. Never queue or replay a discarded movement."""
        try:
            with self._lock:
                self._last_tap = None
                if self._stop_reason is not None:
                    return "stop", self._stop_reason
                if (not isinstance(action, str) or action not in self._allowed
                        or self._manual and action == "attack" and valid_until is None):
                    return self._halt_locked("invalid_action", repr(action))
                if not _validate_frame(frame, self._cfg.frame_size):
                    if self.recover_transient:
                        self._suspend_locked("invalid_frame")
                        return "waiting", self._stop_reason
                    return self._halt_locked("invalid_frame", "frame_shape_or_dtype")
                if not _is_real_number(at) or not math.isfinite(float(at)):
                    return self._halt_locked("clock", "frame_timestamp_invalid")
                if action == "stop":
                    return self._halt_locked("stop", "requested")
                at = float(at)
                health = self._check_health(hp, mp)
                if health is not None:
                    if self._health_exit is not None:
                        return self._halt_locked("health", "interrupted")
                    if self.recover_transient and (hp is None or
                            (health[1] == "mp_missing" and hp > self._cfg.hp_stop_pct)):
                        self._suspend_locked("health_unreadable")
                        return "waiting", self._stop_reason
                    exit_action = next((k for k in ("town", "hide") if k in self._cfg.bindings), "stop")
                    self._health_exit = dict(action=exit_action, attempted=False, pressed=False)
                    if health[1] != "hp_low":
                        return self._halt_locked("health", "health_unreadable" if health[1] == "hp_invalid" else health[1])
                    if not self._execute or exit_action == "stop":
                        return self._halt_locked("health", "stop_only" if self._execute else "read_only")
                    self._release_all_locked(force=True)
                    if self._gate_locked(at, exit_action) or self._recovery_deadline is not None:
                        return self._halt_locked("health", "stale_frame")
                else:
                    blocked = self._gate_locked(at, action)
                    if blocked:
                        return blocked
            if health is not None:
                return self._return_once(at)
            # Enumeration is deliberately outside the watchdog lock. Every
            # dispatch still requires an unambiguous identity and exact focus.
            window_error = self._verify_window_identity()
            with self._lock:
                if window_error:
                    if self.recover_transient and window_error[0] == "window_identity":
                        self._suspend_locked("window_identity")
                        return "waiting", self._stop_reason
                    return self._halt_locked(*window_error)
                blocked = self._gate_locked(at, action)
                if blocked:
                    return blocked
                now = self._last_clock
            confirmed, fault = self._warning.poll(frame, at, now)
            if fault or not confirmed:
                with self._lock:
                    if fault == "ocr_timeout" and self.recover_transient:
                        self._suspend_locked("warning_ocr_pending")
                        return "waiting", self._stop_reason
                    if fault:
                        return self._halt_locked("human_required", fault)
                    self._triggers_armed = False
                    self._ready_at = None
                    self._release_all_locked()
                    return ("stop", self._stop_reason) if self._stop_reason else ("wait_ocr", None)

            configured = action not in POTION_ACTIONS or self._cfg.bindings.get(action)
            if self._execute and action != "wait" and configured and self._keys is None:
                self._ensure_keys()
                # The very first backend initialization can block. Recheck the
                # original HWND/PID and uniqueness as well as the fast guards.
                window_error = self._verify_window_identity()
            busy = (self._manual and action.startswith("buff_")
                    and any(self._hotkey_probe(k) for k in (*self._activity, *self._triggers.values())))
            with self._lock:
                if window_error:
                    if self.recover_transient and window_error[0] == "window_identity":
                        self._suspend_locked("window_identity")
                        return "waiting", self._stop_reason
                    return self._halt_locked(*window_error)
                blocked = self._gate_locked(at, action)
                if blocked:
                    return blocked
                now = self._last_clock
                self._last_frame_at, self._last_step_at = at, now
                self._finish_recovery_locked()
                if self._waiting is not None:
                    # Both observations must be independent, recent, and authorized
                    # by the session's identity and original-route checks. Consume
                    # the confirmation frame itself without dispatching anything.
                    if not resume or action != "wait":
                        self._ready_at = None
                    elif (self._ready_at is not None
                          and 0 < at - self._ready_at < self._cfg.stale_frame_sec):
                        self._waiting = self._ready_at = None
                        self._recoveries += 1
                        return "resumed", None
                    else:
                        self._ready_at = at
                    return "waiting", None
                if valid_until is not None and (not math.isfinite(valid_until) or now >= valid_until):
                    self._release_all_locked()
                    return "macro_expired", self._stop_reason
                if action == "wait":
                    return "wait", None
                if busy:
                    return "buff_wait", None
                if action in WALK_ACTIONS or action in _ROPE_KEYS:
                    return self._step_walk_locked(action, at, now)
                key, tap_sec, cooldown = self._tap_params(action)
                if key is None:
                    return f"{action}_unconfigured", None
                if now < self._next_action_at[action]:
                    return f"{action}_cooldown", None
                self._next_action_at[action] = now + cooldown
                if action == "attack":
                    self._last_attack_at = now
                if not self._execute:
                    return f"dry_{action}", None
                self._tap_in_progress = True
                expiry = min(now + tap_sec + self._cfg.watchdog_interval_sec * 2.,
                             at + self._cfg.stale_frame_sec + tap_sec)
                self._press_locked(action, key, at, now, expiry)
                if action == "rope_jump" and not self._stop_reason:
                    # The first key-down can block. A revoked or expired lease
                    # must never be used to send the second key of the chord.
                    check = self._tick_locked()
                    if check is None or self._held_key != key or check >= at + self._cfg.stale_frame_sec:
                        self._release_all_locked()
                        self._tap_in_progress = False
                        return ("stop", self._stop_reason) if self._stop_reason else ("await_fresh", None)
                    self._chord_key = self._cfg.bindings["jump"]
                    try:
                        _send(self._keys, "key_down", self._chord_key)
                    except Exception as exc:
                        self._halt_locked("input_error", f"key_down:{type(exc).__name__}")
                if self._stop_reason:
                    self._tap_in_progress = False
                    return "stop", self._stop_reason
            self._end_tap(key, tap_sec)
            return action, self.stop_reason
        except Exception as exc:
            with self._lock:
                return self._halt_locked("actuator_error", type(exc).__name__)
        finally:
            self._notify_stop()

    def _end_tap(self, key: str, tap_sec: float) -> None:
        try:
            self._stop_event.wait(tap_sec)
        finally:
            with self._lock:
                if self._held_key == key:
                    self._release_all_locked()
                self._tap_in_progress = False

    def _return_once(self, trigger: float) -> tuple[str, str]:
        """Either make one checked key press or stop. Never retry or claim a map change."""
        window_error = self._verify_window_identity()
        with self._lock:
            if window_error:
                return self._halt_locked(*window_error)
            action = self._health_exit["action"]
            if self._gate_locked(trigger, action) or not self._town_check:
                return self._halt_locked("health", "unconfirmed")
            same_tick = self._last_clock <= trigger
        # Python 3.12 on Windows can timestamp two consecutive grabs with the
        # same GetTickCount64 tick. Wait one tick with no keys down. Never
        # accept a repeated timestamp as a second, independent observation.
        if same_tick and self._stop_event.wait(get_clock_info("monotonic").resolution):
            return "stop", self.stop_reason
        check = self._town_check()
        if isinstance(check, str):
            with self._lock:
                return self._halt_locked("health", check)
        frame, at, hp, mp = check
        with self._lock:
            if (not _validate_frame(frame, self._cfg.frame_size) or not _is_real_number(at)
                    or not math.isfinite(at) or at <= trigger or self._gate_locked(at, action)):
                return self._halt_locked("health", "stale_frame")
            health = self._check_health(hp, mp)
            if health != ("health", "hp_low"):
                return self._halt_locked("health", "health_unreadable" if health else "recovered")
            now = self._last_clock
            deadline = at + min(self._cfg.stale_frame_sec, self._cfg.warning.max_frame_age_sec)
            if now >= deadline:
                return self._halt_locked("health", "stale_frame")
        # Keep the watchdog active through OCR, input initialization and window lookup.
        fault = self._warning.check_exit(frame, now, deadline - now)
        if fault:
            with self._lock:
                return self._halt_locked("human_required", fault)
        self._ensure_keys()
        window_error = self._verify_window_identity()
        with self._lock:
            if window_error:
                return self._halt_locked(*window_error)
            if self._gate_locked(at, action) or self._last_clock >= deadline:
                return self._halt_locked("health", "stale_frame")
            key, duration = self._cfg.bindings[action], self._cfg.attack_tap_sec
            self._tap_in_progress = True
            self._health_exit["attempted"] = True
            expiry = min(self._last_clock + duration + self._cfg.watchdog_interval_sec * 2., deadline + duration)
            self._press_locked(action, key, at, self._last_clock, expiry)
            if self._stop_reason:
                self._tap_in_progress = False
                return "stop", self._stop_reason
            self._health_exit["pressed"] = True
        self._end_tap(key, duration)
        with self._lock:
            self._halt_locked("health", "sent")
            return action, self._stop_reason

    def _press_locked(self, action: str, key: str, at: float, now: float, expiry: float) -> None:
        self._held_action, self._held_key = action, key
        self._held_frame_at, self._held_since, self._hold_expires_at = at, now, expiry
        try:
            _send(self._keys, "key_down", key)
            if action in POTION_ACTIONS or action == "attack" or action in self._cfg.tap_cooldowns:
                self._last_tap = (at, action, now)
        except Exception as exc:
            self._halt_locked("input_error", f"key_down:{type(exc).__name__}")

    def _step_walk_locked(self, action: str, at: float, now: float) -> tuple[str, str | None]:
        if not self._execute:
            return f"dry_{action}", None
        expiry = min(at + self._cfg.stale_frame_sec, now + self._cfg.max_walk_hold_sec)
        if self._held_action == action:
            self._held_frame_at = at
            self._hold_expires_at = expiry
        else:
            self._press_locked(action, self._cfg.bindings[_ROPE_KEYS.get(action, action)], at, now, expiry)
        return ("stop", self._stop_reason) if self._stop_reason else (action, None)

    def _tap_params(self, action: str) -> tuple[str | None, float, float]:
        if action in FACE_ACTIONS:
            return self._cfg.bindings[_FACE_KEY_ACTION[action]], self._cfg.face_tap_sec, self._cfg.face_tap_sec
        if action in POTION_ACTIONS:
            return self._cfg.bindings.get(action), self._cfg.attack_tap_sec, self._cfg.potion_cooldown_sec
        if action in self._cfg.tap_cooldowns:
            binding = {"rope_jump": "up", "jump_low": "jump", "jump_high": "jump"}.get(action, action)
            return self._cfg.bindings[binding], self._cfg.attack_tap_sec, self._cfg.tap_cooldowns[action]
        return self._cfg.bindings["attack"], self._cfg.attack_tap_sec, self._cfg.attack_cooldown_sec

    def close(self, timeout: float = 0.5) -> None:
        """Release all keys and stop background watchdog/OCR threads safely."""
        with self._lock:
            self._closed = True
            self._halt_locked("closed", "close")
            watchdog = self._watchdog
        self._notify_stop()
        if watchdog is not None and watchdog.is_alive():
            watchdog.join(timeout=max(0.0, float(timeout)))
        self._warning.close(timeout=0.05)
