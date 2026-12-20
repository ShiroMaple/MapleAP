"""V0.11.1 attended single-platform acceptance. Exactly one two-minute round."""
from benchmarks.mobs.v11.protocol import SECONDS
from hashlib import sha256
import argparse
import json
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import yaml

from src.core.config import config
from src.core.context import context
from src.decision.scene_loop import SceneLoop
from src.decision.v09 import locate
from src.decision.v10 import v10_settings
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from tools.realtime_scene import summary
from tools.trial_v09 import is_window_active_front
from tools.trial_v11 import SinglePlatform, TrialExecutor
from src.decision.v111 import Explore, settings as exploration_settings


class ExploratoryPlatform(SinglePlatform):
    def __init__(self, profile, *args, executing=False, **kwargs):
        super().__init__(profile, *args, **kwargs)
        self.search = Explore(self.cfg, profile, self.policy.cfg, exploration_settings(profile),
                              executing=executing)

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        if self.search.fault:
            self.stop(self.search.fault)
        return row


def seed_first_frame(rt, image, profile):
    # The character may have been knocked back while the probe was warming up.
    if rt.scene.last is not None:
        raise RuntimeError("Cannot reseed a running tracker")
    rt.center = locate(image, profile)
    rt.scene.seed = replace(rt.scene.seed, plate=rt.center)
    return rt.center


class TrialImages:
    def __init__(self, output, final_only):
        self.output = output
        self.final_only = final_only
        self.latest = None

    def capture(self, index, image):
        if self.final_only and image is not None:
            self.latest = (index, image)

    def record(self, index, image):
        if not self.final_only:
            self.write(f"{index}.jpg", image)

    def write(self, name, image):
        if not cv2.imwrite(str(self.output / name), image):
            raise OSError(f"Evidence write failed: {name}")

    def finish(self):
        if self.latest is not None:
            index, image = self.latest
            self.write("final.jpg", image)
            return index


def pump_events(seconds):
    from Foundation import NSDate, NSRunLoop
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))


def initial_capture(cap, window, guard, activate, timeout, pump=pump_events, clock=monotonic):
    """Allow asynchronous AppKit activation only during startup, before any inputs."""
    if activate:
        reason = guard()
        if reason == "focus":
            cap.focus_window(window)
            deadline = clock() + timeout
            while True:
                reason = guard()
                if reason != "focus":
                    break
                remaining = deadline - clock()
                if remaining <= 0:
                    raise RuntimeError("游戏窗口未置前，请取消最小化、关闭遮挡窗口后重试")
                pump(min(0.05, remaining))
        if reason:
            raise RuntimeError(f"启动被安全守卫中止 ({reason})")
    image = cap.grab_frame()
    if image is None:
        raise RuntimeError("游戏画面采集失败，请检查窗口和录屏权限")
    if cap.hwnd != window:
        raise RuntimeError("采集窗口已变化，启动中止")
    reason = guard()
    if reason:
        raise RuntimeError(f"首帧采集后安全检查未通过 ({reason})")
    return image


def run(args, *, variant=None):
    import Quartz
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, visible_windows, window_by_id

    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    profile = yaml.safe_load(Path(config._find_profile_path(name)).read_text())
    if variant:
        from src.decision.v112 import trial_profile
        profile = trial_profile(profile, args.attack_reach)
        print(f"本轮水平攻击距离 {profile['combat']['attack_reach_x']:g} px", flush=True)
    v10_cfg = v10_settings(profile)
    needs_focus = args.execute or args.check_startup
    if not Quartz.CGPreflightScreenCaptureAccess():
        raise RuntimeError("请为启动脚本的终端应用开启屏幕录制权限")
    if needs_focus and not Quartz.CGPreflightPostEventAccess():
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
        if needs_focus and not is_window_active_front(window, pid, is_window_focused, visible_windows):
            return "focus"
        return None

    first = initial_capture(cap, window, guard, needs_focus, float(v10_cfg["warmup"]["max_sec"]))
    plate = locate(first, profile)
    stable = variant is not None
    actor = TrialExecutor
    if stable:
        StablePlatform, actor, TailImages = variant
        rt = StablePlatform(profile, plate, warning, window_id=window, executing=args.execute)
    elif args.baseline:
        rt = SinglePlatform(profile, plate, warning, window_id=window)
    else:
        rt = ExploratoryPlatform(profile, plate, warning, window_id=window, executing=args.execute)
    settings.extend([rt.cfg, rt.probe.identity])
    control_digest = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if not args.baseline:
        settings.append(rt.search.options)
    if stable:
        settings.append(rt.stability)
        if args.skip_aligned_turn:
            settings.append({"skip_aligned_turn": True})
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

    reason = guard()
    if reason:
        raise RuntimeError(f"预热后安全检查未通过 ({reason})")
    if warmed < warmup_n:
        raise RuntimeError("画面采集预热未完成")
    if args.check_startup:
        print(f"启动检查通过，窗口 {window} 已置前，完成 {warmed} 帧预热，未发送按键")
        return
    supply_keys = v10_cfg["keybindings"]
    all_keys = [
        *(profile["keybindings"][k] for k in ("left", "right", "attack")),
        supply_keys["potion_hp"],
        supply_keys["potion_mp"],
    ]
    if not all(all_keys) or len(set(all_keys)) != len(all_keys):
        raise ValueError("Invalid or colliding V0.10 keybindings")

    args.output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    executor = actor(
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

    images = (TailImages(args.output, args.final_only, rt.stability) if stable
              else TrialImages(args.output, args.final_only))

    if stable:
        executor.skip_aligned_turn = args.skip_aligned_turn
        if args.strike_samples:
            executor.strike_samples = images.strikes

    def frames():
        nonlocal plate
        index = 0
        while not executor.stopped.is_set():
            at = monotonic()
            image = cap.grab_frame()
            if index == 0 and image is not None and cap.hwnd == window:
                plate = seed_first_frame(rt, image, profile)
            index += 1
            valid = image if cap.hwnd == window else None
            if stable:
                images.capture(index, valid, at)
            else:
                images.capture(index, valid)
            yield index, at, valid

    loop = SceneLoop(executor, rt, lambda frame: rt.read_vitals(frame)[0], images.record)
    try:
        loop.run(frames())
    finally:
        if executor.reason == "human_required":
            LieDetectorGuard(keys).trigger_alarm("V111")
            print("\a测谎提示，已停止并释放按键，请人工接管", flush=True)
        final_frame = None
        try:
            final_frame = images.finish()
        except (OSError, cv2.error) as exc:
            loop.errors.append(repr(exc))
            print(f"结束截图保存失败: {exc}", flush=True)
        extra = {}
        if stable:
            extra["attack_reach_px"] = rt.policy.cfg.reach
            extra.update(skip_aligned_turn=args.skip_aligned_turn, strike_samples=args.strike_samples)
            extra.update(recoveries=rt.scene.recoveries, last_camera=rt.scene.camera.metrics)
            try:
                extra["tail"] = images.dump(executor.reason)
            except (OSError, cv2.error) as exc:
                loop.errors.append(repr(exc))
                print(f"异常截图保存失败: {exc}", flush=True)
        stats = summary(loop.rows)
        stats.update(
            mode="execute" if args.execute else "read_only",
            stop=executor.reason,
            captured=loop.captured,
            final_only=args.final_only, final_frame=final_frame,
            unsaved=loop.unsaved,
            warmed_frames=warmed,
            probe=rt.probe.stats(),
            supply=rt.supply_guard.stats(),
            sent=dict(Counter(r["sent"] for r in loop.rows)),
        )
        record = dict(
            stats=stats,
            **extra,
            version=getattr(rt, "version", "0.11.2") if stable else "0.11" if args.baseline else "0.11.1", first_frame_seed=True, seconds=SECONDS, scene=args.scene, profile=name,
            base_sha256=control_digest, settings_sha256=fingerprint, gap_sec=executor.cfg.gap,
            cooldown_sec=executor.cfg.cooldown, scan_interval=rt.cfg["search"]["interval"],
            plate=plate,
            start=start,
            rows=loop.rows,
            errors=loop.errors,
        )
        (args.output / "trial.json").write_text(json.dumps(record, allow_nan=False))
        print(stats)


def main(*, variant=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--final-only", action="store_true",
                        help=("Save final.jpg and trial.json plus a short image sequence on abnormal stops"
                              if variant else "Save only the last valid game frame as final.jpg and keep trial.json"))
    parser.set_defaults(baseline=False)
    if variant is None:
        parser.add_argument("--baseline", action="store_true", help="Frozen V0.11 policy with shared first-frame alignment")
    if variant:
        parser.add_argument("--attack-reach", type=float, metavar="PX",
                            help="Horizontal attack range for this run (mscw_classic default 300 px)")
        parser.add_argument("--skip-aligned-turn", action="store_true",
                            help="Skip redundant direction taps when already facing the target")
        parser.add_argument("--strike-samples", action="store_true",
                            help="Also save attack evidence and follow-up images in final-only mode")
    parser.add_argument("--scene", default="manual_test", help="Report label only")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-startup", action="store_true",
                      help="Check permissions, focus and warmup without sending keys or saving files")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp) / "unused.yaml")
        args = parser.parse_args()
        if not args.check_startup and args.output is None:
            parser.error("--output is required for trials")
        if variant and args.strike_samples and not (args.execute and args.final_only):
            parser.error("--strike-samples requires --execute --final-only")
        run(args, variant=variant)


if __name__ == "__main__":
    main()
