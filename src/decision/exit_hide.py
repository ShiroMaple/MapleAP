"""A guarded exit tap after releasing all previous input."""
from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeout
from math import isfinite
from threading import Thread
from time import monotonic, sleep

from src.input.humanizer import Humanizer
from src.safety.lie_detector import ProfileWarningStrategy

# Legacy callers lack visual confirmation. Patrol bounds failures are a
# navigation family. Supply and timing stops additionally require buff vision.
# Unknown failures never authorize input, even when the window still has focus.
SAFE_STOP_REASONS = frozenset((
    "deadline",
    "stale_result",
    "expired",
    "exploration_stalled",
    "position_lost",
    "platform_lost",
    "platform_changed",
    "camera_lost",
    "hang_timeout",
    "rope_lost",
    "switch_timeout",
    "drop_timeout",
    "grab_failed",
    "unexpected_travel",
    "no_return_rope",
    "parked",
    "wrong_landing",
    "reset_timeout",
    "start_unconfirmed",
))

_DEFAULT_WARNING_TIMEOUT_SEC = 4.0


def _is_number(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _is_input_blocked(keys) -> bool:
    return getattr(keys, "_input_blocker", None) is not None and bool(keys.is_input_blocked())


def _held_keys_present(keys) -> bool:
    held = getattr(keys, "_held_keys", None)
    return isinstance(held, (set, frozenset, list, tuple)) and bool(held)


def last_attack_time(executor, rows) -> float | None:
    """Return the most recent confirmed attack timestamp, ignoring stale intents."""
    latest = None
    last_cast = getattr(executor, "last_cast", None)
    if _is_number(last_cast):
        latest = float(last_cast)
    for row in reversed(rows or ()):
        if not isinstance(row, dict):
            continue
        if row.get("pressed_action") == "attack" or row.get("sent") == "attack":
            press_time = row.get("press_time")
            if _is_number(press_time):
                ts = float(press_time)
                latest = ts if latest is None else max(latest, ts)
                break
    return latest


def _result(cfg, stop_reason, reason, *, attempted=False, pressed=False,
            waited_ms=0.0, hp=None, interrupted=False, warning_score=None) -> dict:
    data = {
        "attempted": attempted,
        "pressed": pressed,
        "key": cfg["key"],
        "stop_reason": stop_reason,
        "reason": reason,
        "waited_ms": round(float(waited_ms), 1),
        "hp": None if hp is None else round(float(hp), 2),
        "interrupted": interrupted,
    }
    if warning_score is not None:
        data["warning_score"] = float(warning_score)
    return data


def _check_warning_sync(warning, frame, guard, poll_sec) -> tuple[str | None, float | None]:
    raw_timeout = getattr(warning, "timeout", None)
    timeout = float(raw_timeout) if _is_number(raw_timeout) and raw_timeout > 0 else _DEFAULT_WARNING_TIMEOUT_SEC
    pending: Future = Future()
    snapshot = frame.copy() if hasattr(frame, "copy") else frame

    def worker():
        try:
            pending.set_result(warning.detect(snapshot))
        except Exception as exc:
            pending.set_exception(exc)

    Thread(target=worker, name="ExitHideWarningCheck", daemon=True).start()
    try:
        until = monotonic() + timeout
        while not pending.done():
            remaining = until - monotonic()
            if remaining <= 0:
                return "lie_detector_timeout", None
            try:
                pending.result(timeout=min(poll_sec, remaining))
            except FutureTimeout:
                if reason := guard():
                    return f"warning_guard:{reason}", None
        outcome = pending.result()
    except FutureTimeout:
        return "lie_detector_timeout", None
    except Exception:
        return "lie_detector_error", None
    if not isinstance(outcome, tuple) or len(outcome) != 2:
        return "lie_detector_error", None
    detected, score = outcome
    if bool(detected):
        return "lie_detector", float(score) if _is_number(score) else 1.0
    return None, None


def _check_hp(read_hp, frame, hp_min: float) -> tuple[str | None, float | None]:
    try:
        hp = read_hp(frame)
    except Exception:
        return "health_error", None
    if not _is_number(hp):
        return "health_unreadable", None
    hp_val = float(hp)
    if not hp_min < hp_val <= 100.0:
        return "health_unsafe", hp_val
    return None, hp_val


def _grab_fresh(cap, window, clock):
    grabbed_at = clock()
    try:
        frame = cap.grab_frame()
    except Exception:
        return None, grabbed_at, "capture_error"
    if cap.hwnd != window:
        return None, grabbed_at, "window_changed"
    if frame is None:
        return None, grabbed_at, "capture_failed"
    return frame, grabbed_at, None


def _check_appearance(appearance, frame, now: float) -> bool:
    if appearance is None:
        return False
    if appearance.hit:
        return True
    return bool(appearance.poll(frame, now))


def run_exit_hide(
    cfg: dict,
    *,
    execute: bool,
    executor,
    keys,
    guard,
    cap,
    window,
    warning,
    read_hp,
    rows,
    errors=(),
    appearance=None,
    clock=monotonic,
    sleeper=sleep,
    buff=None,
    _rescued=False,
    _low_hp_identity=None,
    integrated=False,
) -> dict:
    """Wait briefly for attack recovery after key release, re-check safety, then tap once."""
    stop_reason = getattr(executor, "reason", None)
    if not execute:
        return _result(cfg, stop_reason, "read_only")
    if integrated and stop_reason in ("stale_result", "expired", "stale_capture", "capture_gap", "stalled"):
        return _result(cfg, stop_reason, f"stop_reason:{stop_reason}")
    # Patrol faults invalidate navigation, not fresh, stationary safety actions.
    navigation = isinstance(stop_reason, str) and stop_reason.startswith(("patrol_bounds_", "home_return_"))
    rescue = buff is not None and stop_reason in (
        "health", "hp_potion_depleted", "mp_potion_depleted", "stale_capture", "capture_gap", "stalled",
    )
    # Explicit health actions are independent of the old navigation fallback.
    # They require a second, still-low HP reading AND a matched character.
    health_exit = _low_hp_identity is not None
    if health_exit and stop_reason != "health":
        return _result(cfg, stop_reason, f"stop_reason:{stop_reason}")
    if not (health_exit or navigation or rescue or stop_reason in SAFE_STOP_REASONS):
        return _result(cfg, stop_reason, f"stop_reason:{stop_reason}")
    if errors:
        return _result(cfg, stop_reason, "loop_error")
    stopped = getattr(executor, "stopped", None)
    if stopped is None or not stopped.is_set():
        return _result(cfg, stop_reason, "not_stopped")
    if (getattr(executor, "active", None) is not None
            or getattr(executor, "held", None) is not None
            or bool(getattr(executor, "timing_jump", False))
            or _held_keys_present(keys)):
        return _result(cfg, stop_reason, "keys_not_released")
    if appearance is not None and appearance.hit:
        return _result(cfg, stop_reason, "appearance_alert")
    if _is_input_blocked(keys):
        return _result(cfg, stop_reason, "input_blocked")
    hp_min = getattr(executor, "hp_min", None)
    if not _is_number(hp_min) or not 0 <= float(hp_min) < 100:
        return _result(cfg, stop_reason, "invalid_hp_threshold")
    hp_min = float(hp_min)

    def safe_guard() -> str | None:
        try:
            return guard()
        except Exception:
            return "guard_error"

    reason = safe_guard()
    if reason:
        return _result(cfg, stop_reason, f"guard:{reason}")

    wait_start = clock()
    last_attack = last_attack_time(executor, rows)
    if last_attack is not None and last_attack > wait_start:
        return _result(cfg, stop_reason, "clock_error")
    wait_until = wait_start + cfg["settle_sec"]
    if last_attack is not None:
        wait_until = max(wait_until, last_attack + cfg["after_attack_sec"])

    poll_sec = cfg["poll_sec"]
    while True:
        remaining = wait_until - clock()
        if remaining <= 0:
            break
        sleeper(min(poll_sec, remaining))
        if appearance is not None and appearance.hit:
            return _result(cfg, stop_reason, "appearance_alert",
                           waited_ms=(clock() - wait_start) * 1000)
        if _is_input_blocked(keys):
            return _result(cfg, stop_reason, "input_blocked",
                           waited_ms=(clock() - wait_start) * 1000)
        reason = safe_guard()
        if reason:
            return _result(cfg, stop_reason, f"wait_guard:{reason}",
                           waited_ms=(clock() - wait_start) * 1000)

    waited_ms = (clock() - wait_start) * 1000
    reason = safe_guard()
    if reason:
        return _result(cfg, stop_reason, f"guard:{reason}", waited_ms=waited_ms)

    frame, grabbed_at, cap_err = _grab_fresh(cap, window, clock)
    if cap_err:
        return _result(cfg, stop_reason, cap_err, waited_ms=waited_ms)
    try:
        if _check_appearance(appearance, frame, clock()):
            return _result(cfg, stop_reason, "appearance_alert", waited_ms=waited_ms)
    except Exception:
        return _result(cfg, stop_reason, "appearance_error", waited_ms=waited_ms)

    warn_err, warn_score = _check_warning_sync(warning, frame, safe_guard, poll_sec)
    if warn_err:
        return _result(cfg, stop_reason, warn_err, waited_ms=waited_ms, warning_score=warn_score)

    reason = safe_guard()
    if reason:
        return _result(cfg, stop_reason, f"post_warning_guard:{reason}", waited_ms=waited_ms)

    now = clock()
    if now < grabbed_at:
        return _result(cfg, stop_reason, "clock_error", waited_ms=waited_ms)

    target_frame = frame
    target_grabbed_at = grabbed_at
    if now - grabbed_at > cfg["max_frame_age_sec"]:
        if health_exit and not isinstance(warning, ProfileWarningStrategy):
            return _result(cfg, stop_reason, "stale_frame", waited_ms=waited_ms)
        target_frame, target_grabbed_at, cap_err = _grab_fresh(cap, window, clock)
        if cap_err:
            return _result(cfg, stop_reason, cap_err, waited_ms=waited_ms)
        try:
            if _check_appearance(appearance, target_frame, clock()):
                return _result(cfg, stop_reason, "appearance_alert", waited_ms=waited_ms)
        except Exception:
            return _result(cfg, stop_reason, "appearance_error", waited_ms=waited_ms)
        if isinstance(warning, ProfileWarningStrategy):
            try:
                title, score = warning._match_title(target_frame)
            except Exception:
                return _result(cfg, stop_reason, "lie_detector_error", waited_ms=waited_ms)
            if title:
                return _result(cfg, stop_reason, "lie_detector",
                               waited_ms=waited_ms, warning_score=score)

    hp_err, hp_val = _check_hp(read_hp, target_frame, hp_min)
    potion = (getattr(executor, "supply_keys", None) or {}).get("potion_hp") if buff else None
    low = hp_err == "health_unsafe" and hp_val is not None and 0 < hp_val <= hp_min
    # A health action must never send a potion or a second action implicitly.
    heal = not health_exit and low and potion and not _rescued and stop_reason != "hp_potion_depleted"
    if health_exit:
        if not low:
            return _result(cfg, stop_reason, hp_err or "health_recovered", waited_ms=waited_ms, hp=hp_val)
        try:
            matches = _low_hp_identity(target_frame)
        except Exception:
            return _result(cfg, stop_reason, "identity_error", waited_ms=waited_ms, hp=hp_val)
        if matches is not True:
            return _result(cfg, stop_reason, "identity_mismatch", waited_ms=waited_ms, hp=hp_val)
    elif hp_err and (integrated or not (low and buff)):
        return _result(cfg, stop_reason, hp_err, waited_ms=waited_ms, hp=hp_val)

    if buff:
        active = buff.active(target_frame)
        if active is not False:
            return _result(cfg, stop_reason, "already_hidden" if active else "icon_uncertain",
                           waited_ms=waited_ms, hp=hp_val)

    age = clock() - target_grabbed_at
    if not 0 <= age <= cfg["max_frame_age_sec"]:
        return _result(cfg, stop_reason, "stale_frame", waited_ms=waited_ms, hp=hp_val)

    reason = safe_guard()
    if reason:
        return _result(cfg, stop_reason, f"guard:{reason}", waited_ms=waited_ms, hp=hp_val)
    if _is_input_blocked(keys):
        return _result(cfg, stop_reason, "input_blocked", waited_ms=waited_ms, hp=hp_val)

    key = potion if heal else cfg["key"]
    press_sec = Humanizer.get_down_time(cfg["press_sec"])
    pressed = False
    interrupted = False
    if health_exit or integrated:
        if _held_keys_present(keys) or cap.hwnd != window:
            return _result(cfg, stop_reason, "interlock", waited_ms=waited_ms, hp=hp_val)
        if not 0 <= clock() - target_grabbed_at <= cfg["max_frame_age_sec"]:
            return _result(cfg, stop_reason, "stale_frame", waited_ms=waited_ms, hp=hp_val)
    try:
        # A rejected native dispatch is not a key press. A successful one
        # only means the operating system received it, not that the item worked.
        if health_exit and hasattr(type(keys), "try_key_down"):
            if not keys.try_key_down(key):
                return _result(cfg, stop_reason, "input_rejected", attempted=True,
                               waited_ms=waited_ms, hp=hp_val)
        elif health_exit and hasattr(type(keys), "checked_key_down"):
            keys.checked_key_down(key)
        else:
            keys.key_down(key)
        pressed = True
        hold_until = clock() + press_sec
        while True:
            remaining = hold_until - clock()
            if remaining <= 0:
                break
            sleeper(min(poll_sec, remaining))
            if safe_guard() or _is_input_blocked(keys):
                interrupted = True
                break
    except Exception as exc:
        return _result(cfg, stop_reason, f"input_error:{exc!r}",
                       attempted=not heal, pressed=pressed and not heal, waited_ms=waited_ms,
                       hp=hp_val, interrupted=interrupted)
    finally:
        if pressed:
            keys.key_up(key)
            if health_exit and _held_keys_present(keys):
                keys.release_all()
                interrupted = True

    if heal:
        if interrupted:
            result = _result(cfg, stop_reason, "potion_interrupted", interrupted=True, hp=hp_val)
        else:
            # Recapture and re-run all guards before the single possible toggle.
            result = run_exit_hide(dict(cfg, settle_sec=max(cfg["settle_sec"], buff.potion_wait)),
                                   execute=execute, executor=executor, keys=keys, guard=guard,
                                   cap=cap, window=window, warning=warning, read_hp=read_hp,
                                   rows=rows, errors=errors, appearance=appearance, clock=clock,
                                   sleeper=sleeper, buff=buff, _rescued=True)
        result.update(potion_sent=True, hp_before=hp_val)
        return result

    result = _result(cfg, stop_reason, "sent", attempted=True, pressed=True,
                     waited_ms=waited_ms, hp=hp_val, interrupted=interrupted)
    if buff:
        result["confirmed"] = False
        deadline = clock() + buff.verify_sec
        while not interrupted and clock() < deadline:
            sleeper(poll_sec)
            if safe_guard() or _is_input_blocked(keys):
                break
            after, _, err = _grab_fresh(cap, window, clock)
            if err:
                break
            if buff.active(after) is True:
                result["confirmed"] = True
                break
    return result
