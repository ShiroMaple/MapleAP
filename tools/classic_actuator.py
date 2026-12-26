"""Standalone single-platform ground patrol & attack actuator for classic_cn.

Responsibilities:
- Strict profile-scoped configuration (``classic_controls`` merged into ``classic_cn``).
- Read-only mode never constructs or imports an input controller.
- Execute mode requires unique foreground window identity and stops on focus loss,
  emergency hotkeys (configured ``stop`` / ``pause`` / ``terminate`` and existing
  ``desktop_hotkeys.stop`` / ``safety.focus_guard.*``), observer stop signals,
  context interlocks, low/invalid health, stale frames, clock faults, or deadlines.
- Dedicated watchdog thread monitors continuous walking holds and releases keys
  automatically when frames stop updating or any safety condition trips.
- Asynchronous full-screen Chinese OCR anti-bot warning scanner reusing
  ``src.vision.stat_checker.run_ocr_on_frame`` (no MSCW title templates); blocks
  all input before initial clean confirmation and escalates hits, suspects, errors,
  or timeouts to ``human_required``.
- Round-1 scope: ground walking (``left`` / ``right`` / ``wait``), short single-tap
  normal ``attack`` (no jump, no auto-turn, cooldown enforced), optional supply
  taps (``potion_hp`` / ``potion_mp``), short facing taps (``face_left`` /
  ``face_right``), and ``stop``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
import math
import sys
from threading import Event, Lock, RLock, Thread
from time import monotonic
from typing import Any

import numpy as np

from src.core.keys import _conflict_key, normalize_binding_key
from src.vision import stat_checker
from tools import patrol_platform
from tools.trial_context import observer_stop

WALK_ACTIONS: frozenset[str] = frozenset({"left", "right"})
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
    for action in ("potion_hp", "potion_mp"):
        raw_key = kb_cfg.get(action)
        if raw_key is not None:
            raw_bindings[action] = raw_key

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
    if patrol_platform.is_windows():
        return patrol_platform.find_unique_win32_window(profile)
    return None


def _default_front_probe(window: int, pid: int) -> bool:
    if patrol_platform.is_windows():
        return patrol_platform.is_win32_window_active_front(window, pid)
    return False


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
        self._closed = False
        self._fault_detail: str | None = None
        self._last_thread: Thread | None = None

    @property
    def confirmed(self) -> bool:
        with self._lock:
            return self._confirmed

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
                self._confirmed = True
                return None
            if self._started is None or now < self._started:
                self._fault_detail = "ocr_clock_error"
                return self._fault_detail
            if now - self._started >= self._cfg.scan_timeout_sec:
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
            return self._confirmed, None

    def close(self, timeout: float = 0.05) -> None:
        with self._lock:
            self._closed = True
            worker = self._last_thread
        if worker is not None and worker.is_alive() and timeout > 0:
            worker.join(timeout=timeout)


class ClassicActuator:
    """Single-platform guarded executor for classic_cn ground patrol & normal attack."""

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
        self._execute = execute
        self._clock = clock
        self._context_state = context_state

        self._keys = input_controller
        self._input_factory = input_factory
        self._window_finder = window_finder or (lambda: _default_window_finder(self._profile))
        self._front_probe = front_probe or _default_front_probe
        self._hotkey_probe = hotkey_probe or _build_default_hotkey_probe(self._cfg.stop_hotkeys)
        self._warning = ClassicWarningScanner(self._cfg.warning, ocr_runner=ocr_runner)

        start = self._safe_clock()
        if runtime_limit is None:
            self._deadline: float | None = None
        else:
            deadline = start + runtime_limit
            if not math.isfinite(deadline):
                raise ValueError("Invalid runtime_sec: deadline overflow")
            self._deadline = deadline

        self._lock = RLock()
        self._stop_event = Event()
        self._closed = False
        self._stop_reason: str | None = None
        self._stop_detail: str | None = None
        self._notified_stop = False

        self._held_action: str | None = None
        self._held_key: str | None = None
        self._held_since: float | None = None
        self._hold_expires_at: float | None = None
        self._tap_in_progress = False
        self._last_frame_at: float | None = None
        self._last_step_at: float | None = None
        self._last_attack_at: float | None = None
        self._next_action_at: dict[str, float] = {
            action: float("-inf")
            for action in ("attack", "potion_hp", "potion_mp", "face_left", "face_right")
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

    def __enter__(self) -> ClassicActuator:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _safe_clock(self) -> float:
        val = self._clock()
        if not _is_real_number(val) or not math.isfinite(float(val)):
            raise RuntimeError("Invalid monotonic clock value")
        return float(val)

    def _get_context_state(self) -> Any:
        if self._context_state is not None:
            return self._context_state
        from src.core.context import context

        return context

    def _ensure_keys_locked(self) -> Any:
        if not self._execute:
            raise RuntimeError("Input access attempted in read-only mode")
        if self._keys is None:
            factory = self._input_factory or patrol_platform.create_input
            self._keys = factory()
        return self._keys

    def _release_key_locked(self, key: str) -> None:
        keys = self._keys
        err: Exception | None = None
        if keys is not None:
            try:
                _send(keys, "key_up", key)
            except Exception as exc:
                err = exc
        if self._held_key == key:
            self._held_key = None
            self._held_action = None
            self._held_since = None
            self._hold_expires_at = None
        if err is not None:
            self._halt_locked("input_error", f"key_up:{type(err).__name__}")

    def _release_all_locked(self, *, force: bool = False) -> None:
        held_key = self._held_key
        keys = self._keys
        self._held_key = None
        self._held_action = None
        self._held_since = None
        self._hold_expires_at = None
        if keys is None or (not force and held_key is None):
            return
        release_err: Exception | None = None
        if held_key is not None:
            try:
                _send(keys, "key_up", held_key)
            except Exception as exc:
                release_err = exc
        if force:
            try:
                keys.release_all()
            except Exception as exc:
                release_err = release_err or exc
        if release_err is not None and self._stop_reason is None:
            self._stop_reason = "input_error"
            self._stop_detail = f"release:{type(release_err).__name__}"

    def _halt_locked(self, reason: str, detail: str | None = None) -> tuple[str, str | None, bool]:
        if self._stop_reason is None:
            self._stop_reason = reason
            self._stop_detail = detail
        self._stop_event.set()
        self._release_all_locked(force=True)
        notify = not self._notified_stop
        if notify:
            self._notified_stop = True
        return self._stop_reason, self._stop_detail, notify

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

    def _halt(self, reason: str, detail: str | None = None) -> str:
        with self._lock:
            final_reason, final_detail, notify = self._halt_locked(reason, detail)
        if notify:
            self._emit_stop(final_reason, final_detail)
        return final_reason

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
        if ocr_fault is not None:
            return "human_required", ocr_fault

        # 5. Unique foreground game window identity (execute mode only).
        if self._execute:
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
            try:
                focused = bool(self._front_probe(self._window, self._pid))
            except Exception as exc:
                return "guard_error", f"front_probe:{type(exc).__name__}"
            if not focused:
                return "focus", "focus_lost"

        # 6. Runtime deadline.
        if self._deadline is not None and now >= self._deadline:
            return "deadline", "max_runtime"

        return None

    def _check_health(self, hp: Any, mp: Any) -> tuple[str, str | None] | None:
        if not _is_real_number(hp):
            return "health", "hp_invalid"
        hp_val = float(hp)
        if not math.isfinite(hp_val) or hp_val <= self._cfg.hp_stop_pct or hp_val > 100.0:
            return "health", "hp_low_or_out_of_range"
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
        return None

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(self._cfg.watchdog_interval_sec):
            notify_info: tuple[str, str | None] | None = None
            with self._lock:
                if self._stop_reason is not None:
                    break
                try:
                    now = self._safe_clock()
                except Exception as exc:
                    reason, detail, notify = self._halt_locked("clock", type(exc).__name__)
                    if notify:
                        notify_info = (reason, detail)
                else:
                    safety = self._check_safety_locked(now)
                    if safety is not None:
                        reason, detail, notify = self._halt_locked(*safety)
                        if notify:
                            notify_info = (reason, detail)
                    elif (
                        self._held_key is not None
                        and self._hold_expires_at is not None
                        and now >= self._hold_expires_at
                    ):
                        reason, detail, notify = self._halt_locked("stale_frame", "hold_expired")
                        if notify:
                            notify_info = (reason, detail)
            if notify_info is not None:
                self._emit_stop(*notify_info)
                break

    def step(
        self,
        frame: Any,
        at: Any,
        action: Any,
        hp: Any,
        mp: Any,
    ) -> tuple[str, str | None]:
        """Validate safety/freshness/OCR for one frame and execute at most one allowed action."""
        try:
            with self._lock:
                if self._stop_reason is not None:
                    self._release_all_locked(force=True)
                    return "stop", self._stop_reason

            if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
                return "stop", self._halt("invalid_action", repr(action))

            if not _validate_frame(frame, self._cfg.frame_size):
                return "stop", self._halt("invalid_frame", "frame_shape_or_dtype")

            if not _is_real_number(at) or not math.isfinite(float(at)):
                return "stop", self._halt("clock", "frame_timestamp_invalid")
            at_val = float(at)
            now = self._safe_clock()

            with self._lock:
                if self._stop_reason is not None:
                    self._release_all_locked(force=True)
                    return "stop", self._stop_reason
                if at_val > now + self._cfg.future_clock_tolerance_sec:
                    final_reason, final_detail, notify = self._halt_locked("clock", "future_frame")
                    halt_notify = (final_reason, final_detail, notify)
                elif self._last_frame_at is not None and at_val < self._last_frame_at:
                    final_reason, final_detail, notify = self._halt_locked("clock", "backward_frame")
                    halt_notify = (final_reason, final_detail, notify)
                else:
                    halt_notify = None
                    safety = self._check_safety_locked(now)
                    if safety is not None:
                        final_reason, final_detail, notify = self._halt_locked(*safety)
                        halt_notify = (final_reason, final_detail, notify)
            if halt_notify is not None:
                if halt_notify[2]:
                    self._emit_stop(halt_notify[0], halt_notify[1])
                return "stop", halt_notify[0]

            if action == "stop":
                return "stop", self._halt("stop", "requested")

            health = self._check_health(hp, mp)
            if health is not None:
                return "stop", self._halt(*health)

            if (now - at_val) > self._cfg.stale_frame_sec:
                return "stop", self._halt("stale_frame", "frame_too_old")

            confirmed, ocr_fault = self._warning.poll(frame, at_val, now)
            if ocr_fault is not None:
                return "stop", self._halt("human_required", ocr_fault)

            if not confirmed:
                with self._lock:
                    self._release_all_locked()
                    stop = self._stop_reason
                return ("stop", stop) if stop is not None else ("wait_ocr", None)

            if action == "wait":
                with self._lock:
                    self._release_all_locked()
                    self._last_frame_at = at_val
                    self._last_step_at = now
                    stop = self._stop_reason
                return ("stop", stop) if stop is not None else ("wait", None)

            with self._lock:
                if self._last_frame_at is not None and at_val == self._last_frame_at:
                    if (
                        self._held_key is not None
                        and self._hold_expires_at is not None
                        and now >= self._hold_expires_at
                    ):
                        final_reason, final_detail, notify = self._halt_locked("stale_frame", "duplicate_frame_expired")
                        dup_notify = (final_reason, final_detail, notify)
                    else:
                        dup_notify = None
                else:
                    dup_notify = False  # Sentinel meaning fresh frame.
            if isinstance(dup_notify, tuple):
                if dup_notify[2]:
                    self._emit_stop(dup_notify[0], dup_notify[1])
                return "stop", dup_notify[0]
            if dup_notify is None:
                return "wait", None

            if action in WALK_ACTIONS:
                return self._step_walk(action, at_val)
            return self._step_tap(action, at_val)
        except Exception as exc:
            return "stop", self._halt("actuator_error", type(exc).__name__)

    def _step_walk(self, action: str, at_val: float) -> tuple[str, str | None]:
        key = self._cfg.bindings[action]
        notify_info: tuple[str, str | None] | None = None
        result: tuple[str, str | None]
        with self._lock:
            now = self._safe_clock()
            safety = self._check_safety_locked(now)
            if safety is not None:
                reason, detail, notify = self._halt_locked(*safety)
                if notify:
                    notify_info = (reason, detail)
                result = ("stop", reason)
            elif (now - at_val) > self._cfg.stale_frame_sec:
                reason, detail, notify = self._halt_locked("stale_frame", "frame_too_old")
                if notify:
                    notify_info = (reason, detail)
                result = ("stop", reason)
            elif self._tap_in_progress:
                self._last_frame_at = at_val
                self._last_step_at = now
                result = ("tap_busy", None)
            elif not self._execute:
                self._last_frame_at = at_val
                self._last_step_at = now
                result = (f"dry_{action}", None)
            else:
                expires_at = min(at_val + self._cfg.stale_frame_sec, now + self._cfg.max_walk_hold_sec)
                self._last_frame_at = at_val
                self._last_step_at = now
                if self._held_action == action and self._held_key == key:
                    self._hold_expires_at = expires_at
                    result = (action, None)
                else:
                    self._release_all_locked()
                    if self._stop_reason is not None:
                        reason, detail, notify = self._halt_locked(self._stop_reason, self._stop_detail)
                        if notify:
                            notify_info = (reason, detail)
                        result = ("stop", reason)
                    else:
                        keys = self._ensure_keys_locked()
                        self._held_action = action
                        self._held_key = key
                        self._held_since = now
                        self._hold_expires_at = expires_at
                        try:
                            _send(keys, "key_down", key)
                        except Exception as exc:
                            reason, detail, notify = self._halt_locked("input_error", f"key_down:{type(exc).__name__}")
                            if notify:
                                notify_info = (reason, detail)
                            result = ("stop", reason)
                        else:
                            result = (action, None)
        if notify_info is not None:
            self._emit_stop(*notify_info)
        return result

    def _tap_params(self, action: str) -> tuple[str | None, float, float]:
        if action in FACE_ACTIONS:
            return self._cfg.bindings[_FACE_KEY_ACTION[action]], self._cfg.face_tap_sec, self._cfg.face_tap_sec
        if action in POTION_ACTIONS:
            return self._cfg.bindings.get(action), self._cfg.attack_tap_sec, self._cfg.potion_cooldown_sec
        return self._cfg.bindings["attack"], self._cfg.attack_tap_sec, self._cfg.attack_cooldown_sec

    def _step_tap(self, action: str, at_val: float) -> tuple[str, str | None]:
        key, tap_sec, cooldown_sec = self._tap_params(action)
        notify_info: tuple[str, str | None] | None = None
        sent_key_down = False
        with self._lock:
            now = self._safe_clock()
            safety = self._check_safety_locked(now)
            if safety is not None:
                reason, detail, notify = self._halt_locked(*safety)
                if notify:
                    notify_info = (reason, detail)
                early: tuple[str, str | None] | None = ("stop", reason)
            elif (now - at_val) > self._cfg.stale_frame_sec:
                reason, detail, notify = self._halt_locked("stale_frame", "frame_too_old")
                if notify:
                    notify_info = (reason, detail)
                early = ("stop", reason)
            elif key is None:
                self._last_frame_at = at_val
                self._last_step_at = now
                if not self._tap_in_progress:
                    self._release_all_locked()
                    if self._stop_reason is not None:
                        reason, detail, notify = self._halt_locked(self._stop_reason, self._stop_detail)
                        if notify:
                            notify_info = (reason, detail)
                        early = ("stop", reason)
                    else:
                        early = (f"{action}_unconfigured", None)
                else:
                    early = (f"{action}_unconfigured", None)
            elif self._tap_in_progress:
                self._last_frame_at = at_val
                self._last_step_at = now
                early = ("tap_busy", None)
            else:
                self._release_all_locked()
                self._last_frame_at = at_val
                self._last_step_at = now
                if self._stop_reason is not None:
                    reason, detail, notify = self._halt_locked(self._stop_reason, self._stop_detail)
                    if notify:
                        notify_info = (reason, detail)
                    early = ("stop", reason)
                elif now < self._next_action_at[action]:
                    early = (f"{action}_cooldown", None)
                elif not self._execute:
                    self._next_action_at[action] = now + cooldown_sec
                    if action == "attack":
                        self._last_attack_at = now
                    early = (f"dry_{action}", None)
                else:
                    keys = self._ensure_keys_locked()
                    self._tap_in_progress = True
                    self._next_action_at[action] = now + cooldown_sec
                    if action == "attack":
                        self._last_attack_at = now
                    self._held_action = action
                    self._held_key = key
                    self._held_since = now
                    self._hold_expires_at = min(
                        now + tap_sec + self._cfg.watchdog_interval_sec * 2.0,
                        at_val + self._cfg.stale_frame_sec + tap_sec,
                    )
                    try:
                        _send(keys, "key_down", key)
                    except Exception as exc:
                        self._tap_in_progress = False
                        reason, detail, notify = self._halt_locked("input_error", f"key_down:{type(exc).__name__}")
                        if notify:
                            notify_info = (reason, detail)
                        early = ("stop", reason)
                    else:
                        sent_key_down = True
                        early = None

        if early is not None:
            if notify_info is not None:
                self._emit_stop(*notify_info)
            return early

        assert key is not None
        try:
            self._stop_event.wait(tap_sec)
        finally:
            with self._lock:
                self._tap_in_progress = False
                if self._held_key == key:
                    self._release_key_locked(key)
                stop = self._stop_reason
                stop_detail = self._stop_detail
                notify = False
                if stop is not None and not self._notified_stop:
                    self._notified_stop = True
                    notify = True
            if notify and stop is not None:
                self._emit_stop(stop, stop_detail)

        return (action, stop) if sent_key_down else ("stop", stop)

    def close(self, timeout: float = 0.5) -> None:
        """Release all keys and stop background watchdog/OCR threads safely."""
        notify_info: tuple[str, str | None] | None = None
        with self._lock:
            self._closed = True
            reason, detail, notify = self._halt_locked("closed", "close")
            if notify:
                notify_info = (reason, detail)
            watchdog = self._watchdog
        if notify_info is not None:
            self._emit_stop(*notify_info)
        if watchdog is not None and watchdog.is_alive():
            watchdog.join(timeout=max(0.0, float(timeout)))
        self._warning.close(timeout=0.05)
