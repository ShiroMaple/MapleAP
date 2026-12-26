"""Short attended macOS game trial. Never consumes replay intents."""
import argparse
import json
import tempfile
from pathlib import Path
from collections import Counter
from time import monotonic, sleep

import cv2
import yaml

from src.decision.scene_loop import SceneLoop
from tools.realtime_scene import summary
from src.core.config import config
from src.core.context import context
from src.decision.v09 import Pipeline, Executor, locate
from src.decision.rope_trip import Trip
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from src.vision.health import HealthBarReader


def is_window_active_front(window_id, pid, focused_fn, visible_fn, *, detail=None):
    """Verify both AppKit focus and z-order at the target window's current layer."""
    if not focused_fn(window_id, pid):
        return False
    visible = visible_fn()
    target = next((w for w in visible if w.window_id == window_id and w.pid == pid), None)
    if target is None:
        if detail is not None:
            same_id = any(w.window_id == window_id for w in visible)
            detail["focus_cause"] = "target_pid_mismatch" if same_id else "target_missing"
        return False
    front = next((w for w in visible if w.layer == target.layer and w.width > 1 and w.height > 1), None)
    if front is not None and front.window_id == window_id and front.pid == pid:
        return True
    if detail is not None:
        detail.update(focus_cause="z_order_mismatch", layer=target.layer)
        if front is not None:
            detail.update(front_window=front.window_id, front_window_pid=front.pid)
    return False


def run(args):
    import Quartz
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, visible_windows, window_by_id

    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    profile = config.profile_data(name)
    if args.fps < 0:
        raise ValueError("FPS must be non-negative")
    if not 0 < args.seconds <= 60 or (args.execute and not Quartz.CGPreflightPostEventAccess()):
        raise ValueError("Expected input permission and a trial of at most 60 seconds")
    warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    hp_reader = HealthBarReader()
    cap = MacOSCapturer()
    window = cap.find_window()
    if not window or context.is_running:
        raise RuntimeError("Need a unique game window and no other controller")
    pid = window_by_id(window).pid
    focus = FocusGuard(window)
    stops = [focus._resolve_hotkey_vk("safety.focus_guard."+k, "", 0)
             for k in ("pause_hotkey", "terminate_hotkey")]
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
        sleep(config.get("input.humanizer.action_interval_mean") * 6)
    first = cap.grab_frame()
    if first is None or cap.hwnd != window or guard():
        raise RuntimeError("No focused capture before initialization")
    plate = tuple(args.plate) if args.plate else locate(first, profile)
    rt = Pipeline(profile, plate, warning)
    travel = {k: profile["keybindings"][k] for k in ("jump", "up", "down")}
    bindings = [*travel.values(), *(profile["keybindings"][k] for k in ("left", "right", "attack"))]
    if not all(bindings) or len(set(bindings)) != len(bindings):
        raise ValueError("Invalid travel keys")
    start = monotonic()
    rt.route = Trip(rt.cfg, start, args.seconds, args.from_rope, args.return_rope)
    limit = args.seconds
    if args.execute:
        limit += (int(args.from_rope)+int(args.return_rope))*rt.cfg["rope"]["timeout"]
    executor = Executor(keys, profile["keybindings"], config.get("input.humanizer"),
                        rt.policy.cfg, guard, start+limit,
                        config.get("safety.health_monitor.hp_threshold"), cfg=rt.cfg)
    executor.travel = travel

    def frames():
        index = 0
        period = 1.0 / args.fps if args.fps > 0 else 0.0
        while not executor.stopped.is_set():
            at = monotonic()
            image = cap.grab_frame()
            index += 1
            yield index, at, image if cap.hwnd == window else None
            if period:
                executor.stopped.wait(max(0.0, at+period-monotonic()))

    def read_health(image):
        if image.shape != (*rt.size[::-1], 3):
            return None
        hp, mp, _ = hp_reader._resolve_boxes_from_config(*rt.size)
        if not hp_reader._verify_box_activity(image, hp, mp):
            return None
        return hp_reader._measure_bar_fill(image, hp, "red")

    def save(index, image):
        if not cv2.imwrite(str(args.output/f"{index}.jpg"), image):
            raise OSError("Evidence write failed")

    loop = SceneLoop(executor, rt, read_health, save)
    try:
        loop.run(frames())
    finally:
        if executor.reason == "human_required":
            LieDetectorGuard(keys).trigger_alarm("V0.9")
            print("\a测谎提示，已停止并释放按键，请人工接管", flush=True)
        stats = summary(loop.rows)
        stats.update(mode="execute" if args.execute else "read_only", stop=executor.reason, captured=loop.captured, unsaved=loop.unsaved,
                     sent=dict(Counter(r["sent"] for r in loop.rows)))
        record = dict(stats=stats, phase=rt.route.phase, plate=plate, start=start, rows=loop.rows, errors=loop.errors)
        (args.output/"trial.json").write_text(json.dumps(record, allow_nan=False))
        print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--plate", type=int, nargs=2)
    parser.add_argument("--from-rope", action="store_true")
    parser.add_argument("--return-rope", action="store_true")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--fps", type=float, default=0.0, help="Optional capture rate cap (0 means uncapped).")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--read-only", action="store_true", help="Mock keyboard, no focus change. Sent counts are simulated.")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        run(parser.parse_args())
