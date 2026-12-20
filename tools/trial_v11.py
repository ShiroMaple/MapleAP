"""V0.11 attended single-platform acceptance. Exactly one two-minute round."""
from benchmarks.mobs.v11.protocol import SECONDS, VERSION
from hashlib import sha256
import argparse
import json
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import cv2
import yaml

from src.core.config import config
from src.core.context import context
from src.decision.scene_loop import SceneLoop
from src.decision.v09 import locate
from src.decision.v10 import V10Executor, V10Pipeline, v10_settings
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from tools.realtime_scene import summary
from tools.trial_v09 import is_window_active_front


class SinglePlatform(V10Pipeline):
    """Leave the optional route unset. Record long-range scans independently of intent."""
    def targets(self, frame, ref):
        self.scan = super().targets(frame, ref)
        return self.scan

    def step(self, frame, captured, clock=monotonic):
        self.scan = None
        row = super().step(frame, captured, clock)
        ref = row.get("platform")
        row.update(phase="combat", scan_x=self.scan,
                   world_x=ref["x"] - self.scene.offset[0] if ref else None,
                   world_feet=ref["feet"] - self.scene.offset[1] if ref else None)
        if self.route is not None or row.get("travel") or row["action"] not in (
                "attack", "left", "right", "pause", "wait"):
            self.stop("unexpected_travel")
        return row


class TrialExecutor(V10Executor):
    def tap(self, action, duration, at):
        result = super().tap(action, duration, at)
        # A deadline can interrupt the pulse after key-down but before key-up.
        if self.last_press is not None:
            self.processing["pressed_action"] = action
        return result


def run(args):
    import Quartz
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, visible_windows, window_by_id

    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    profile = yaml.safe_load(Path(config._find_profile_path(name)).read_text())
    v10_cfg = v10_settings(profile)
    if args.execute and not Quartz.CGPreflightPostEventAccess():
        raise ValueError("Input permission required")
    if not args.scene.strip():
        raise ValueError("Expected a scene label for reporting")
    settings = [profile, v10_cfg, config.get("input.humanizer")]

    warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    cap = MacOSCapturer()
    window = cap.find_window()
    if not window or context.is_running:
        raise RuntimeError("Need a unique game window and no other controller")
    pid = window_by_id(window).pid
    focus = FocusGuard(window)
    stops = [
        focus._resolve_hotkey_vk("safety.focus_guard." + k, "", 0)
        for k in ("pause_hotkey", "terminate_hotkey")
    ]
    if not all(stops):
        raise RuntimeError("Emergency hotkeys unavailable")

    if args.execute:
        from src.input.macos import MacOSInput
        keys = MacOSInput()
    else:
        from unittest.mock import Mock
        keys = Mock()

    def guard():
        if any(focus._is_key_pressed(v) for v in stops):
            return "hotkey"
        if context.is_running or context.lie_detector_active or context.is_paused:
            return "interlock"
        if args.execute and not is_window_active_front(window, pid, is_window_focused, visible_windows):
            return "focus"
        return None

    args.output.mkdir(parents=True, exist_ok=False)
    if args.execute:
        cap.focus_window(window)
        sleep(max(0.5, config.get("input.humanizer.action_interval_mean") * 7))

    first = cap.grab_frame()
    if first is None or cap.hwnd != window or guard():
        raise RuntimeError("No focused capture before initialization")
    plate = locate(first, profile)
    rt = SinglePlatform(profile, plate, warning, window_id=window)
    settings.extend([rt.cfg, rt.probe.identity])
    fingerprint = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    # Read-only warmup before starting timers and stalled watchdog.
    warmup_n = int(v10_cfg["warmup"]["frames"])
    warmup_deadline = monotonic() + float(v10_cfg["warmup"]["max_sec"])
    warmed = 0
    while warmed < warmup_n and monotonic() < warmup_deadline:
        wf = cap.grab_frame()
        if wf is not None and cap.hwnd == window:
            rt.warmup_frame(wf)
            warmed += 1

    if warmed < warmup_n or guard():
        raise RuntimeError("Warmup incomplete or interlock active")
    supply_keys = v10_cfg["keybindings"]
    all_keys = [
        *(profile["keybindings"][k] for k in ("left", "right", "attack")),
        supply_keys["potion_hp"],
        supply_keys["potion_mp"],
    ]
    if not all(all_keys) or len(set(all_keys)) != len(all_keys):
        raise ValueError("Invalid or colliding V0.10 keybindings")

    start = monotonic()
    executor = TrialExecutor(
        keys,
        profile["keybindings"],
        config.get("input.humanizer"),
        replace(rt.policy.cfg, gap=float(v10_cfg["runtime"]["max_gap_sec"])),
        guard,
        start + SECONDS,
        v10_cfg["supply"]["hp_stop_pct"],
        cfg=rt.cfg,
        supply_keys=supply_keys,
        supply_guard=rt.supply_guard,
        supply_pulse=v10_cfg["supply"]["pulse_sec"],
    )

    def frames():
        index = 0
        while not executor.stopped.is_set():
            at = monotonic()
            image = cap.grab_frame()
            index += 1
            yield index, at, image if cap.hwnd == window else None

    def save(index, image):
        if not cv2.imwrite(str(args.output / f"{index}.jpg"), image):
            raise OSError("Evidence write failed")

    loop = SceneLoop(executor, rt, lambda frame: rt.read_vitals(frame)[0], save)
    try:
        loop.run(frames())
    finally:
        if executor.reason == "human_required":
            LieDetectorGuard(keys).trigger_alarm("V11")
            print("\a测谎提示，已停止并释放按键，请人工接管", flush=True)
        stats = summary(loop.rows)
        stats.update(
            mode="execute" if args.execute else "read_only",
            stop=executor.reason,
            captured=loop.captured,
            unsaved=loop.unsaved,
            warmed_frames=warmed,
            probe=rt.probe.stats(),
            supply=rt.supply_guard.stats(),
            sent=dict(Counter(r["sent"] for r in loop.rows)),
        )
        record = dict(
            stats=stats,
            version=VERSION, seconds=SECONDS, scene=args.scene, profile=name,
            settings_sha256=fingerprint, gap_sec=executor.cfg.gap,
            cooldown_sec=executor.cfg.cooldown, scan_interval=rt.cfg["search"]["interval"],
            plate=plate,
            start=start,
            rows=loop.rows,
            errors=loop.errors,
        )
        (args.output / "trial.json").write_text(json.dumps(record, allow_nan=False))
        print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--scene", required=True, help="Report label only")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp) / "unused.yaml")
        run(parser.parse_args())
