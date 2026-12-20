"""Short attended macOS game trial. Never consumes replay intents."""
import argparse
import json
import tempfile
from pathlib import Path
from collections import Counter
from src.decision.scene_loop import SceneLoop
from tools.realtime_scene import summary
from time import monotonic, sleep

import cv2
import yaml

from src.core.config import config
from src.core.context import context
from src.decision.realtime import Realtime
from src.decision.scene_execution import SceneExecution
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from src.vision.health import HealthBarReader


def run(args):
    import Quartz
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, window_by_id
    from src.input.macos import MacOSInput

    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    profile = yaml.safe_load(Path(config._find_profile_path(name)).read_text())
    if not 0 < args.seconds <= 60 or not Quartz.CGPreflightPostEventAccess():
        raise ValueError("Expected input permission and a trial of at most 60 seconds")
    warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    rt = Realtime(profile, tuple(args.plate), warning)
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
    keys = MacOSInput()
    def guard():
        if any(focus._is_key_pressed(v) for v in stops):
            return "hotkey"
        if context.is_running or context.lie_detector_active or context.is_paused:
            return "interlock"
        if not is_window_focused(window, pid):
            return "focus"
        return None

    args.output.mkdir(parents=True, exist_ok=False)
    cap.focus_window(window)
    sleep(config.get("input.humanizer.action_interval_mean") * 6)
    start = monotonic()
    executor = SceneExecution(keys, profile["keybindings"], config.get("input.humanizer"),
                              rt.policy.cfg, guard, start+args.seconds, config.get("safety.health_monitor.hp_threshold"))

    def frames():
        index = 0
        while not executor.stopped.is_set():
            at = monotonic()
            image = cap.grab_frame()
            index += 1
            yield index, at, image if cap.hwnd == window else None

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
            LieDetectorGuard(keys).trigger_alarm("V0.8")
            print("\a测谎提示，已停止并释放按键，请人工接管", flush=True)
        stats = summary(loop.rows)
        stats.update(stop=executor.reason, captured=loop.captured, unsaved=loop.unsaved,
                     sent=dict(Counter(r["sent"] for r in loop.rows)))
        record = dict(stats=stats, start=start, rows=loop.rows, errors=loop.errors)
        (args.output/"trial.json").write_text(json.dumps(record, allow_nan=False))
        print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--plate", type=int, nargs=2, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", required=True)
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        run(parser.parse_args())
