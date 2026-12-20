"""Attended town-only test of the configured attack key, independent of combat."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import cv2
import yaml

from src.core.config import config
from src.core.context import context
from src.decision.cast_timing import play, report, schedule
from src.decision.v09 import ROOT
from src.decision.v10 import V10Pipeline, v10_settings
from src.safety.focus_guard import FocusGuard
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from src.vision.health import HealthBarReader
from tools.trial_v09 import is_window_active_front
from tools.trial_v111 import initial_capture


def run(args):
    import Quartz
    from src.capture.macos import MacOSCapturer
    from src.capture.macos_window import is_window_focused, visible_windows, window_by_id

    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    profile = yaml.safe_load(Path(config._find_profile_path(name)).read_text())
    cfg = yaml.safe_load((ROOT/"config/profiles"/name/"cast_timing.yaml").read_text())
    if cfg["profile"] != name:
        raise ValueError("Wrong timing profile")
    limits = v10_settings(profile)
    key = profile["keybindings"]["attack"]
    plan = schedule(cfg, config.get("input.humanizer.down_time_mean"))
    if not key or not Quartz.CGPreflightScreenCaptureAccess():
        raise RuntimeError("请检查攻击键配置和终端录屏权限")
    keys = None
    if args.town_test:
        if not Quartz.CGPreflightPostEventAccess():
            raise RuntimeError("请检查终端的辅助功能权限")
        from src.input.macos import MacOSInput
        keys = MacOSInput()
    else:
        from pynput._util.darwin import get_unicode_to_keycode_map
        vk = get_unicode_to_keycode_map().get(key.lower())
        if vk is None:
            raise RuntimeError("请切换到英文键盘布局以读取当前攻击键")

    cap = MacOSCapturer()
    window = cap.find_window()
    target = window_by_id(window) if window else None
    if target is None:
        raise RuntimeError("未找到游戏窗口")
    focus = FocusGuard(window)
    stops = [focus._resolve_hotkey_vk("safety.focus_guard."+k, "", 0)
             for k in ("pause_hotkey", "terminate_hotkey")]
    if not all(stops):
        raise RuntimeError("Emergency hotkeys unavailable")

    def guard():
        if any(focus._is_key_pressed(v) for v in stops):
            return "hotkey"
        if context.is_running or context.lie_detector_active or context.is_paused:
            return "interlock"
        if not is_window_active_front(window, target.pid, is_window_focused, visible_windows):
            return "focus"

    warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    hud = SimpleNamespace(size=profile["vision"]["detection"]["mob_appearance"]["frame_size"],
                          hp_reader=HealthBarReader())
    initial_capture(cap, window, guard, True, limits["warmup"]["max_sec"])
    output = args.output or ROOT/"build/cadence"/datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    print(f"录制目录 {output}", flush=True)
    rows, blocks, reasons = [], [], []
    done = Event()
    start = last = monotonic()
    max_gap = limits["runtime"]["max_gap_sec"]

    def stop(reason):
        reasons.append(reason)
        done.set()

    def wait(deadline):
        while not done.is_set():
            problem = guard()
            now = monotonic()
            if problem or now-last > max_gap:
                stop(problem or "stalled")
                return False
            if now >= deadline:
                return not done.is_set()
            done.wait(min(.02, deadline-now))
        return False

    def worker():
        try:
            if keys is None:
                print(f"请手动长按 {key.upper()} 约 5 秒，然后松开", flush=True)
                print("\a", flush=True)
                block = dict(kind="manual", requested=None, presses=[], complete=False)
                blocks.append(block)
                end = monotonic()+cfg["manual_sec"]
                pressed = False
                while wait(monotonic()):
                    now = monotonic()
                    held = bool(Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateCombinedSessionState, vk))
                    if held and not pressed:
                        block["presses"].append(dict(down=now))
                    if pressed and not held:
                        block["presses"][-1]["up"] = now
                    pressed = held
                    if now >= end:
                        block.update(complete=not held, end=now)
                        break
                    done.wait(.01)
            else:
                print(f"城镇测试开始，仅使用 {key.upper()}，请勿操作", flush=True)
                if wait(monotonic()+1):
                    play(plan, cfg["rest_sec"], keys, key, blocks, monotonic, wait)
            if not done.is_set():
                stop("finished")
        except Exception as exc:
            stop(f"input_error: {exc!r}")
        finally:
            if keys is not None:
                keys.release_all()

    thread = Thread(target=worker)
    try:
        while not done.is_set():
            frame = cap.grab_frame()
            at = monotonic()
            if frame is None or cap.hwnd != window:
                stop("capture")
                break
            if warning.poll(frame)[0]:
                stop("human_required")
                break
            hp, mp = V10Pipeline.read_vitals(hud, frame)
            if hp is None or mp is None or not limits["supply"]["hp_stop_pct"] < hp <= 100:
                stop("health")
                break
            if not limits["supply"]["mp_heal_pct"] < mp <= 100:
                stop("low_mp")
                break
            last = at
            index = len(rows)+1
            rows.append(dict(frame=index, time=at, hp=hp, mp=mp))
            if not cv2.imwrite(str(output/f"{index}.jpg"), frame):
                raise OSError("截图写入失败")
            if thread.ident is None:
                problem = guard()
                if problem or at-start > limits["warmup"]["max_sec"]:
                    stop(problem or "startup_timeout")
                elif not warning.waiting and index >= limits["warmup"]["frames"]:
                    thread.start()
    except KeyboardInterrupt:
        stop("manual_stop")
    finally:
        done.set()
        if thread.ident is not None:
            thread.join()
        if "human_required" in reasons:
            LieDetectorGuard(keys).trigger_alarm("cast_timing")
            print("\a测谎提示，请立即人工接管", flush=True)
        analysis = report(rows, blocks, cfg)
        data = dict(profile=name, mode="manual" if args.manual else "town_test",
                    start=start, stop=next(iter(reasons), "capture_error"),
                    rows=rows, blocks=blocks, **analysis)
        (output/"timing.json").write_text(json.dumps(data, allow_nan=False))
        print("停止原因", data["stop"], "画面帧数", len(rows))
        for g in analysis["groups"]:
            print(g["kind"], "按键间隔", g["input_gaps"], "扣蓝次数", g["drops"],
                  "扣蓝间隔", g["response_gaps"], "完整" if g["complete"] else "中断")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manual", action="store_true", help="Record your own hold without sending input")
    mode.add_argument("--town-test", action="store_true", help="Send the attack key. Town only!")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        run(parser.parse_args())


if __name__ == "__main__":
    main()
