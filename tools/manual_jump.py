"""Attended macOS jump throw (low/high triggers). Keep physical triggers unbound in game."""
import argparse
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace

import yaml

from src.combat.jump_sequence import SHORT_COMBO_SLACK_MS, run_jump_sequence
from src.core.config import config
from src.core.context import context
from src.decision.loadout import resolve, sample_jump_delay_ms
from src.decision.v10 import V10Pipeline, v10_settings
from src.safety.appearance import AppearanceWatch
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy, WarningScanDelayed
from src.safety.notifier import announce_appearance, announce_stop
from src.vision.health import HealthBarReader
from src.vision.player_identity import identity_ink
from tools.trial_v09 import is_window_active_front
from tools.trial_v111 import initial_capture, timed_capture


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def manual_jump_config(profile):
    """Validate and extract manual low/high jump-throw settings from a resolved profile."""
    loadout = profile["loadout"]
    if loadout["attack_mode"] != "jump_throw":
        raise ValueError("Invalid manual jump settings")
    avatar_keys = loadout["character"]["keybindings"]
    low_trigger = avatar_keys.get("jump_throw_trigger")
    high_trigger = avatar_keys.get("jump_throw_high_trigger")
    if not isinstance(low_trigger, str) or not low_trigger.strip():
        raise ValueError("Missing binding: jump_throw_trigger")
    if not isinstance(high_trigger, str) or not high_trigger.strip():
        raise ValueError("Missing binding: jump_throw_high_trigger")
    low_trigger = low_trigger.strip().lower()
    high_trigger = high_trigger.strip().lower()
    if low_trigger == high_trigger:
        raise ValueError("Conflicting binding: jump_throw_high_trigger")
    job = loadout["job"]
    repeat_sec = job.get("repeat_sec")
    cooldown = job["combat"]["attack_cooldown_sec"]
    if not _finite_number(repeat_sec) or repeat_sec < cooldown:
        raise ValueError("Invalid repeat_sec")
    low_repeat = job.get("manual_low_repeat_sec")
    if low_repeat is not None and (not _finite_number(low_repeat) or low_repeat < cooldown):
        raise ValueError("Invalid manual_low_repeat_sec")
    bindings = profile["keybindings"]
    low_combo = bindings.get("jump_combo")
    high_cfg = job.get("throw_cone", {}).get("trajectory", {}).get("high_jump")
    if not isinstance(low_combo, dict) or not isinstance(high_cfg, dict):
        raise ValueError("Invalid manual jump timing")
    return dict(
        triggers={"normal": low_trigger, "high": high_trigger},
        jump_key=bindings["jump"],
        attack_key=bindings["attack"],
        combos={"normal": dict(low_combo), "high": dict(high_cfg)},
        hold_ms=low_combo["hold_ms"],
        repeat_sec=float(repeat_sec),
        manual_low_repeat_sec=low_repeat,
    )


class HeldTriggers:
    """Require release after startup or focus loss. The last held press wins."""

    def __init__(self, triggers, *, reserved_vks=(), trigger_vks=None):
        self.items = tuple(triggers.items() if isinstance(triggers, dict) else triggers)
        self.reserved_vks = frozenset(reserved_vks)
        self.trigger_vks = (
            {mode: tuple(vks) for mode, vks in trigger_vks.items()}
            if isinstance(trigger_vks, dict)
            else None
        )
        self.reset()

    def reset(self):
        self._armed = set()
        self._held = []

    def poll_with_status(self):
        unarmed_held = []
        for mode, pressed in self.items:
            if not pressed():
                self._armed.add(mode)
                if mode in self._held:
                    self._held.remove(mode)
            elif mode in self._armed:
                if mode not in self._held:
                    self._held.append(mode)
            else:
                unarmed_held.append(mode)
        return (self._held[-1] if self._held else None), tuple(unarmed_held)

    def __call__(self):
        return self.poll_with_status()[0]


def poll_triggers(triggers, blocked, wait, fire, interval, clock=monotonic, *, poll_sec=0.008,
                  trigger_due=None):
    """Poll one or more hold-to-repeat triggers serially with a shared cooldown.

    - Each trigger must be observed released at least once after startup before firing.
    - Releasing drops any held repeat (nothing is queued).
    - Cooldown is never reset on release or trigger switch; it runs from the actual
      attack press time returned by ``fire(mode)`` as ``(keep_running, attack_press_time)``.
    """
    reader = HeldTriggers(triggers)
    if not reader.items:
        return
    due = float("-inf")
    while not blocked():
        mode = reader()
        if trigger_due is not None:
            due = trigger_due(mode)
        if mode is not None and clock() >= due:
            keep_running, attack_at = fire(mode)
            if attack_at is not None and trigger_due is None:
                due = attack_at + interval
            if not keep_running:
                return
        remaining = due - clock() if trigger_due is not None and mode is not None else 0
        wait(min(poll_sec, remaining) if remaining > 0 else poll_sec)


def poll_trigger(pressed, blocked, wait, fire, interval, clock=monotonic):
    # Require a fresh press after startup. Never queue a missed repeat.
    def fire_single(_mode):
        now = clock()
        keep_running = bool(fire())
        return keep_running, now

    poll_triggers([("normal", pressed)], blocked, wait, fire_single, interval, clock=clock)


class ManualJumpRunner:
    """Non-reentrant manual jump-throw runner enforcing shared cooldown from actual throw."""

    def __init__(
        self,
        keys,
        cfg,
        blocked,
        wait,
        *,
        clock=monotonic,
        delay_sampler=sample_jump_delay_ms,
        held_repeats=False,
    ):
        self.keys = keys
        self.cfg = cfg
        self.blocked = blocked
        self.wait = wait
        self.clock = clock
        self.delay_sampler = delay_sampler
        self._lock = Lock()
        self._active = False
        # Only trigger-polling manual sessions opt in. Automatic patrol
        # overrides continue to use the planner's unmodified repeat budget.
        self._low_interval = cfg.get("manual_low_repeat_sec") if held_repeats else None
        self._low_attack_due = None
        self._planned_delay_ms = None
        self.next_due = float("-inf")
        self.last_outcome = None

    def _trigger_due(self, mode):
        if mode != "normal":
            self._low_attack_due = self._planned_delay_ms = None
        if self._low_attack_due is None:
            return self.next_due
        if self._planned_delay_ms is None:
            self._planned_delay_ms = self.delay_sampler(self.cfg["combos"]["normal"])
        return self._low_attack_due - self._planned_delay_ms / 1000.0

    def trigger_due(self, mode):
        """Poll on every trigger sample, including releases. Never queue a cast."""
        with self._lock:
            return self._trigger_due(mode)

    def fire(self, mode):
        if mode not in self.cfg["combos"]:
            raise ValueError(f"Unknown manual jump mode: {mode}")
        with self._lock:
            if self._active:
                self.last_outcome = {"mode": mode, "status": "busy", "stage": None, "attack_press_time": None}
                return True, None
            if self.blocked():
                self._low_attack_due = self._planned_delay_ms = None
                self.last_outcome = {
                    "mode": mode,
                    "status": "blocked",
                    "stage": "pre_check",
                    "attack_press_time": None,
                }
                return False, None
            now = self.clock()
            due = self._trigger_due(mode)
            if now < due:
                self.last_outcome = {
                    "mode": mode,
                    "status": "cooldown",
                    "stage": None,
                    "remaining_sec": float(due - now),
                    "attack_press_time": None,
                }
                return True, None
            attack_floor, delay_ms = self._low_attack_due, self._planned_delay_ms
            self._low_attack_due = self._planned_delay_ms = None
            self._active = True
        attack_at = None
        aborted_stage = None
        timeout_ms = None
        started = self.clock()
        raised = None

        def can_attack():
            if self.blocked():
                return False
            if attack_floor is not None:
                remaining = attack_floor - self.clock()
                if remaining > 0:
                    self.wait(remaining)
                    return not self.blocked() and self.clock() >= attack_floor
            return True

        timed_low = self._low_interval is not None and mode == "normal"
        try:
            combo = self.cfg["combos"][mode]
            if delay_ms is None:
                delay_ms = self.delay_sampler(combo)
            timeout_ms = combo.get("timeout_ms")
            if timeout_ms is None:
                timeout_ms = (combo["delay_ms"] + combo.get("delay_jitter_ms", 0)
                              + SHORT_COMBO_SLACK_MS)
            result = run_jump_sequence(
                self.keys,
                self.cfg["jump_key"],
                self.cfg["attack_key"],
                delay_ms,
                self.cfg["hold_ms"],
                self.wait,
                clock=self.clock,
                before_jump=lambda: not self.blocked(),
                before_attack=can_attack,
                timeout_ms=timeout_ms,
                confirm_attack_time=timed_low,
            )
            attack_at = result.attack_press_time
            aborted_stage = result.aborted_stage
        except BaseException as exc:
            raised = exc
            raise
        finally:
            elapsed_ms = max(0.0, (self.clock() - started) * 1000.0)
            with self._lock:
                if attack_at is not None:
                    self.next_due = attack_at + self.cfg["repeat_sec"]
                    if timed_low:
                        self._low_attack_due = attack_at + self._low_interval
                elif timed_low and aborted_stage == "timeout":
                    # The jump was sent but its attack window expired.
                    # A held key must not immediately retry that missed jump.
                    self.next_due = self.clock() + self._low_interval
                if raised is not None:
                    self.last_outcome = {
                        "mode": mode,
                        "status": "error",
                        "stage": type(raised).__name__,
                        "delay_ms": delay_ms,
                        "timeout_ms": timeout_ms,
                        "elapsed_ms": elapsed_ms,
                        "attack_press_time": attack_at,
                    }
                elif attack_at is not None:
                    self.last_outcome = {
                        "mode": mode,
                        "status": "fired",
                        "stage": aborted_stage,
                        "jump_press_time": result.jump_press_time,
                        "attack_floor": attack_floor,
                        "delay_ms": delay_ms,
                        "timeout_ms": timeout_ms,
                        "elapsed_ms": elapsed_ms,
                        "attack_press_time": attack_at,
                    }
                else:
                    self.last_outcome = {
                        "mode": mode,
                        "status": "aborted",
                        "stage": aborted_stage or "unknown",
                        "delay_ms": delay_ms,
                        "timeout_ms": timeout_ms,
                        "elapsed_ms": elapsed_ms,
                        "attack_press_time": None,
                    }
                self._active = False
        if aborted_stage == "clock" or self.blocked():
            self.trigger_due(None)
            return False, attack_at
        return True, attack_at


def run(args):
    if args.profile not in config.list_profiles() or not config.switch_profile(args.profile, persist=False):
        raise ValueError("Unknown profile")
    profile = resolve(config.profile_data(args.profile), args.job, args.character,
                          execute=True, manual_trigger=True)
    cfg = manual_jump_config(profile)
    limits = v10_settings(profile)
    if not 0 < args.seconds <= 120:
        raise ValueError("Expected 1–120 seconds")

    import Quartz
    from pynput._util.darwin import get_unicode_to_keycode_map
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, visible_windows, window_by_id
    from src.input.macos import MacOSInput
    from tools.patrol_assist import _resolve_key_vks, _build_vk_poller

    if not (Quartz.CGPreflightScreenCaptureAccess() and Quartz.CGPreflightPostEventAccess()
            and Quartz.CGPreflightListenEventAccess()):
        raise RuntimeError("需要录屏、辅助功能和输入监控权限")
    key_map = get_unicode_to_keycode_map()
    trigger_vks = {mode: _resolve_key_vks(key, key_map) for mode, key in cfg["triggers"].items()}
    cap = MacOSCapturer()
    window = cap.find_window()
    target = window_by_id(window) if window else None
    if target is None:
        raise RuntimeError("请确认游戏窗口和英文键盘布局")
    if set(trigger_vks["normal"]) & set(trigger_vks["high"]):
        raise RuntimeError("Manual jump triggers share a keycode")
    focus = FocusGuard(window)
    stops = [focus._resolve_hotkey_vk("safety.focus_guard."+k, "", 0)
             for k in ("pause_hotkey", "terminate_hotkey")]
    if not all(stops) or any(vk in stops for vks in trigger_vks.values() for vk in vks):
        raise RuntimeError("Emergency hotkeys unavailable")

    def guard():
        if any(focus._is_key_pressed(v) for v in stops):
            return "hotkey"
        if context.is_running or context.lie_detector_active or context.is_paused:
            return "interlock"
        if not is_window_active_front(window, target.pid, is_window_focused, visible_windows):
            return "focus"

    keys = MacOSInput()
    warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    appearance = AppearanceWatch(profile)
    hud = SimpleNamespace(size=profile["vision"]["detection"]["mob_appearance"]["frame_size"],
                          hp_reader=HealthBarReader())
    frame = initial_capture(cap, window, guard, True, limits["warmup"]["max_sec"])
    identity = identity_ink(frame, profile)
    suspended = Event()
    done = Event()
    reasons = []
    last = monotonic()
    deadline = last + args.seconds

    def stop(reason):
        reasons.append(reason)
        done.set()

    def blocked():
        if done.is_set():
            return True
        reason = guard()
        now = monotonic()
        if reason and reason != "focus":
            stop(reason)
        elif now >= deadline:
            stop("deadline")
        elif reason or now-last > limits["runtime"]["max_gap_sec"]:
            suspended.set()
        return done.is_set() or suspended.is_set()

    def wait_interruptible(seconds):
        if seconds <= 0:
            return blocked()
        end = monotonic() + seconds
        while True:
            if blocked():
                return True
            rem = end - monotonic()
            if rem <= 0:
                return False
            done.wait(min(rem, 0.008))

    runner = ManualJumpRunner(keys, cfg, blocked, wait_interruptible, held_repeats=True)

    def worker():
        try:
            poll_triggers(
                [
                    (mode, _build_vk_poller(Quartz, vks))
                    for mode, vks in (("normal", trigger_vks["normal"]), ("high", trigger_vks["high"]))
                ],
                blocked, done.wait, runner.fire, cfg["repeat_sec"],
                trigger_due=runner.trigger_due,
            )
        except Exception:
            stop("input_error")
            raise
        finally:
            if not suspended.is_set() and not done.is_set():
                stop("input_stopped")

    thread = Thread(target=worker)
    verifying = False
    confirmed = None
    try:
        while not done.is_set():
            reason = guard()
            if reason and reason != "focus" or monotonic() >= deadline:
                stop(reason if reason and reason != "focus" else "deadline")
                break
            at, frame = timed_capture(cap) if not reason else (monotonic(), None)
            gap = limits["runtime"]["max_gap_sec"]
            if frame is None or cap.hwnd != window or not 0 <= monotonic() - at <= gap:
                suspended.set()
                confirmed = None
                done.wait(.05)
                continue
            if suspended.is_set() and not verifying:
                if thread.ident is not None:
                    thread.join()
                keys.release_all()
                thread = Thread(target=worker)
                warning.invalidate()
                verifying = True
                confirmed = None
            delayed = False
            try:
                alert = warning.poll(frame)[0]
            except WarningScanDelayed:
                suspended.set()
                delayed, alert = True, False
            if alert or appearance.poll(frame, at):
                stop("human_required")
                break
            hp, _ = V10Pipeline.read_vitals(hud, frame)
            if hp is None or not 0 <= hp <= 100:
                suspended.set()
                confirmed = None
                done.wait(.05)
                continue
            if hp <= limits["supply"]["hp_stop_pct"]:
                stop("health")
                break
            if delayed or warning.waiting:
                confirmed = None
                done.wait(.05 if delayed else .02)
                continue
            if verifying:
                if not identity or identity_ink(frame, profile) != identity or cap.find_window() != window:
                    confirmed = None
                    done.wait(.05)
                    continue
                if confirmed is None or not 0 < at - confirmed <= gap:
                    confirmed = at
                    done.wait(.02)
                    continue
                if guard() or not 0 <= monotonic() - at <= gap:
                    confirmed = None
                    continue
                suspended.clear()
                verifying = False
            last = at
            if thread.ident is None and not done.is_set():
                print(
                    f"手动跳镖已就绪，按 {cfg['triggers']['normal'].upper()} 矮跳、"
                    f"{cfg['triggers']['high'].upper()} 高跳，"
                    f"矮跳连发 {cfg.get('manual_low_repeat_sec') or cfg['repeat_sec']:g}s，"
                    f"切换冷却 {cfg['repeat_sec']:g}s，原键透传",
                    flush=True,
                )
                thread.start()
            done.wait(.01)
    except KeyboardInterrupt:
        stop("manual")
    except Exception:
        stop("error")
        raise
    finally:
        done.set()
        if thread.ident is not None:
            thread.join()
        keys.release_all()
        if appearance.hit:
            announce_appearance(appearance.hit)
        elif "human_required" in reasons:
            LieDetectorGuard(keys).trigger_alarm("manual_jump")
            print("测谎提示，请立即人工接管")
        announce_stop("手动跳镖", "appearance_alert" if appearance.hit else next(iter(reasons), "error"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "job", "character"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--execute", action="store_true", required=True)
    run(parser.parse_args())
