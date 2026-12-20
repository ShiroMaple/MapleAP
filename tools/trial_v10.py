"""V0.10 attended macOS live trial (up to 600s) with combat supply, warmup, and floor switch."""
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
from src.decision.v10 import SmartFrameSaver, V10Executor, V10Pipeline, V10Trip, v10_settings
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from tools.realtime_scene import summary
from tools.trial_v09 import is_window_active_front


def run(args):
    import Quartz
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, visible_windows, window_by_id

    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    profile = yaml.safe_load(Path(config._find_profile_path(name)).read_text())
    v10_cfg = v10_settings(profile)
    if args.fps < 0 or args.save_every < 1:
        raise ValueError("fps must be >= 0 and save_every must be >= 1")
    if not 0 < args.seconds <= 600 or (args.execute and not Quartz.CGPreflightPostEventAccess()):
        raise ValueError("Expected input permission and a trial of at most 600 seconds")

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
    plate = tuple(args.plate) if args.plate else locate(first, profile)
    rt = V10Pipeline(profile, plate, warning, window_id=window)

    # Read-only warmup before starting timers and stalled watchdog.
    warmup_n = int(v10_cfg["warmup"]["frames"])
    warmup_deadline = monotonic() + float(v10_cfg["warmup"]["max_sec"])
    warmed = 0
    while warmed < warmup_n and monotonic() < warmup_deadline:
        wf = cap.grab_frame()
        if wf is not None and cap.hwnd == window:
            rt.warmup_frame(wf)
            warmed += 1

    travel = {k: profile["keybindings"][k] for k in ("jump", "up", "down")}
    supply_keys = v10_cfg["keybindings"]
    all_keys = [
        *travel.values(),
        *(profile["keybindings"][k] for k in ("left", "right", "attack")),
        supply_keys["potion_hp"],
        supply_keys["potion_mp"],
    ]
    if not all(all_keys) or len(set(all_keys)) != len(all_keys):
        raise ValueError("Invalid or colliding V0.10 keybindings")

    start = monotonic()
    rt.route = V10Trip(rt.cfg, v10_cfg, start, args.seconds, args.from_rope, args.return_rope)
    limit = args.seconds
    if args.execute:
        limit += (int(args.from_rope) + int(args.return_rope)) * rt.cfg["rope"]["timeout"]
    executor = V10Executor(
        keys,
        profile["keybindings"],
        config.get("input.humanizer"),
        replace(rt.policy.cfg, gap=float(v10_cfg["runtime"]["max_gap_sec"])),
        guard,
        start + limit,
        v10_cfg["supply"]["hp_stop_pct"],
        cfg=rt.cfg,
        supply_keys=supply_keys,
        supply_guard=rt.supply_guard,
        supply_pulse=v10_cfg["supply"]["pulse_sec"],
    )
    executor.travel = travel

    saver = SmartFrameSaver(save_every=args.save_every)
    row_by_index: dict[int, dict] = {}
    last_frame_holder: list[tuple[int, object] | None] = [None]

    def frames():
        index = 0
        period = 1.0 / args.fps if args.fps > 0 else 0.0
        while not executor.stopped.is_set():
            at = monotonic()
            image = cap.grab_frame()
            index += 1
            yield index, at, image if cap.hwnd == window else None
            if period:
                executor.stopped.wait(max(0.0, at + period - monotonic()))

    def read_health(image):
        hp_pct, _ = rt.read_vitals(image)
        return hp_pct

    def save(index, image):
        last_frame_holder[0] = (index, image)
        row = row_by_index.get(index)
        if saver.should_save(index, row):
            if not cv2.imwrite(str(args.output / f"{index}.jpg"), image):
                raise OSError("Evidence write failed")
            saver.saved += 1
        else:
            saver.skipped += 1

    class V10Loop(SceneLoop):
        def decide(self):
            e = self.executor
            while not e.stopped.is_set():
                try:
                    packet = self.frames.get(timeout=0.02)
                except Exception:
                    continue
                if packet is None:
                    return
                index, at, frame = packet
                hp = self.health(frame)
                if hp is None or not e.hp_min < hp <= 100:
                    e.halt("health")
                    return
                decision = self.pipeline.step(frame, at)
                if self.pipeline.stop_reason:
                    e.halt(self.pipeline.stop_reason)
                    return
                now = monotonic()
                self.last_decision = now
                row = dict(decision, frame=index, time=at, decided=now, hp=hp, sent="superseded")
                row_by_index[index] = row
                self.rows.append(row)
                e.publish(row, self.intents)
                try:
                    self.images.put_nowait((index, frame))
                except Exception:
                    self.unsaved += 1

    loop = V10Loop(executor, rt, read_health, save)
    try:
        loop.run(frames())
    finally:
        # Guarantee the final captured frame is always saved for visual verification.
        if last_frame_holder[0] is not None:
            lidx, limg = last_frame_holder[0]
            lpath = args.output / f"{lidx}.jpg"
            if not lpath.exists():
                cv2.imwrite(str(lpath), limg)
                saver.saved += 1
        if executor.reason == "human_required":
            LieDetectorGuard(keys).trigger_alarm("V10")
            print("\a测谎提示，已停止并释放按键，请人工接管", flush=True)
        stats = summary(loop.rows)
        stats.update(
            mode="execute" if args.execute else "read_only",
            stop=executor.reason,
            captured=loop.captured,
            unsaved=loop.unsaved,
            warmed_frames=warmed,
            saved_images=saver.saved,
            skipped_images=saver.skipped,
            probe=rt.probe.stats(),
            supply=rt.supply_guard.stats(),
            floor_switch=rt.route.switch_stats(),
            sent=dict(Counter(r["sent"] for r in loop.rows)),
        )
        record = dict(
            stats=stats,
            phase=rt.route.phase,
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
    parser.add_argument("--plate", type=int, nargs=2)
    parser.add_argument("--from-rope", action="store_true")
    parser.add_argument("--return-rope", action="store_true")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--fps", type=float, default=0.0, help="Optional capture rate cap (0 means uncapped).")
    parser.add_argument("--save-every", type=int, default=1, help="Subsample idle combat frames.")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp) / "unused.yaml")
        run(parser.parse_args())
