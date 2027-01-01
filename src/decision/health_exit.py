"""One optional emergency action for confirmed, still-low HP in MSCW."""
from __future__ import annotations

from time import monotonic, sleep

from src.core.keys import normalize_binding_key
from src.decision.exit_hide import _is_number, run_exit_hide
from src.decision.loadout import exit_hide, exit_plan
from src.safety.health_pause import validate_mscw_exit
from src.vision.hide_buff import HideBuff
from src.vision.player_identity import identify_player


def _matches_player(frame, profile):
    job = profile["loadout"]["job"]
    avatar = profile["loadout"]["character"]
    actual = profile["loadout"].get("identity_job", job["job"])
    # A trial preset can still use the independently bound town scroll. It
    # cannot grant an uncalibrated hide skill or authorize a different player.
    loadout = profile["loadout"]
    direct_trial = (loadout.get("direct_preset") is True and job["status"] == "provisional"
                    and loadout.get("mode_status") == "trial" and loadout.get("attack_strategy") == "direct"
                    and loadout.get("exit_strategy") == "release" and loadout.get("templates", {}).get("plate"))
    if ((job["status"] != "verified" and not direct_trial)
            or avatar["status"] != "verified" or avatar["job"] != actual):
        return False
    expected = actual, avatar["character"]
    identity = identify_player(frame, profile, (expected,))
    return bool(identity and identity.matched and (identity.job, identity.character) == expected)


def _warning_block(warning):
    # Health is checked before the normal frame's warning poll. Do not
    # discard an earlier OCR result just because we will check a fresh frame.
    pending = getattr(warning, "_pending", None)
    if pending is not None:
        if not pending.done():
            return "warning_pending"
        try:
            detected, _ = pending.result()
        except Exception:
            return "lie_detector_error"
        if detected:
            return "lie_detector"
    if getattr(warning, "waiting", False):
        return "warning_pending"
    return None


def automatic_trigger(loop, clock=monotonic):
    """Pair stop timing with the same frame, ignoring late or unrelated incidents."""
    packet = loop.incidents.get("incident")
    if not packet or loop.stop_timing.get("status") != "health_low":
        return None
    details = packet[0]
    if details.get("stop") != "health" or details.get("frame") != loop.stop_timing.get("frame"):
        return None
    at = details.get("time")
    if not _is_number(at) or not 0 <= clock() - at <= loop.executor.cfg.grace:
        return None
    return loop.stop_timing.get("hp")


def run_health_exit(*, profile, args, executor, keys, guard, cap, window, warning,
                    read_hp, trigger_hp, rows=(), errors=(), appearance=None,
                    clock=monotonic, sleeper=sleep, buff=None):
    """Called after release. A low reading starts a check, never a blind key tap."""
    action = getattr(args, "hp_stop_action", "stop")
    result = dict(action=action, reason="stop_only", stop_reason=executor.reason,
                  hp=None, key=None, attempted=False, pressed=False, interrupted=False,
                  confirmed=False)
    if not args.execute:
        return dict(result, reason="read_only")
    limit = executor.hp_min
    if (executor.reason != "health" or not _is_number(limit) or not 0 < limit < 100
            or not _is_number(trigger_hp) or not 0 < trigger_hp <= limit):
        return dict(result, reason="health_unreadable")
    result["hp"] = trigger_hp
    if action == "stop":
        return result
    if reason := _warning_block(warning):
        return dict(result, reason=reason)
    try:
        validate_mscw_exit(profile, args)
        if action == "hide":
            cfg = exit_plan(profile)
            if not cfg:
                return dict(result, reason="hide_unavailable")
            if buff is None:
                buff = HideBuff(profile["vision"]["exit_hide_icon"])
        elif action == "town":
            # Reuse the bounds validation for a timed tap. The only key
            # allowed here is the separately selected and validated scroll.
            key = normalize_binding_key(args.town_key, "town_key")
            cfg = exit_hide({"exit_hide": dict(profile["health_exit_town"], key=key)}, set())
            buff = None
        else:
            return dict(result, reason="invalid_action")
    except (ValueError, KeyError, OSError, TypeError):
        return dict(result, reason="invalid_exit")
    try:
        checked = run_exit_hide(
            cfg, execute=args.execute, executor=executor, keys=keys, guard=guard,
            cap=cap, window=window, warning=warning, read_hp=read_hp,
            rows=rows, errors=errors, appearance=appearance, clock=clock, sleeper=sleeper,
            buff=buff, _low_hp_identity=lambda frame: _matches_player(frame, profile))
    except Exception:
        # Even a backend error after a key-down must not leave an input held.
        keys.release_all()
        return dict(result, reason="exit_error", interrupted=True)
    result.update(checked)
    if result["reason"] == "already_hidden":
        result["confirmed"] = True
    return result
