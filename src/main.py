"""
MSAP Main Application Entry Point.
Supports both modern Qt Desktop GUI and headless CLI execution modes.
"""

from __future__ import annotations
import argparse
import json
import logging
import os
import sys
import time

if getattr(sys, "frozen", False):
    _RUNTIME_ROOT = os.path.dirname(os.path.abspath(sys.executable))
    _BUNDLE_ROOT = os.path.abspath(getattr(sys, "_MEIPASS", _RUNTIME_ROOT))
    for _p in (_RUNTIME_ROOT, _BUNDLE_ROOT):
        if _p not in sys.path:
            sys.path.insert(0, _p)
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)

from src.core.app_bootstrap import (
    bootstrap_sys_paths,
    configure_app_logging,
    install_gui_excepthook,
    require_windows_admin_or_exit,
    show_fatal_dialog,
)
from src.core.paths import resolve_resource_path
from src.version import __version__

logger = logging.getLogger("MSAP")


def macos_permission_status() -> dict[str, bool]:
    """Read permission state without displaying prompts or sending input."""
    import Quartz

    return {
        "screen_recording": bool(Quartz.CGPreflightScreenCaptureAccess()),
        "keyboard_control": bool(Quartz.CGPreflightPostEventAccess()),
        "input_monitoring": bool(Quartz.CGPreflightListenEventAccess()),
    }


def run_diagnostics() -> None:
    """Perform self-test diagnosis across hardware, models, and dependencies."""
    print("=" * 60)
    print("[MSAP] System Diagnostics")
    print("=" * 60)

    # 1. Environment & Python
    print(f"✅ Python Runtime: {sys.version.split()[0]} ({sys.platform})")

    # 2. Capture & Window
    from src.core.config import config
    offline = os.environ.get("MSAP_OFFLINE_DIAGNOSTICS") == "1"
    if offline:
        print("Offline diagnostics. Window lookup and input initialization skipped.")
    else:
        from src.capture import create_capturer
        target_title = config.get("window.title")
        hwnd = create_capturer().find_window(target_title) if target_title else None
        if hwnd:
            print(f"✅ Game Window Found: '{target_title}' (HWND: {hwnd})")
        else:
            print("⚠️ Configured game window not detected.")

    # 3. ONNX Model
    model_cfg = config.get("vision.detection.model_path", "assets/models/mob_yolov8n.onnx")
    model_path = resolve_resource_path(model_cfg)
    if os.path.exists(model_path):
        import onnxruntime as ort
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        providers = ort.get_available_providers()
        print(f"✅ YOLOv8 ONNX Model: {model_path} ({size_mb:.1f} MB)")
        print(f"   Available Providers: {providers}")
    else:
        print(f"❌ ONNX Model Missing: {model_path}")

    # 4. Input Simulation
    if not offline:
        from src.input import create_input_controller
        input_ctrl = create_input_controller()
        print(f"✅ Input Controller: {input_ctrl.__class__.__name__}")

    # 5. Routine and CommandBook
    from src.combat.loader import CommandBookLoader
    from src.navigation.routine import Routine
    cb = CommandBookLoader.load(resolve_resource_path("resources/command_books/default.py"))
    if cb:
        print(f"✅ Default CommandBook: {cb.name} ({len(cb.commands)} commands)")
    else:
        print("❌ Default CommandBook failed to load")

    r = Routine()
    if r.load_csv(resolve_resource_path("resources/routines/sample.csv")):
        print(f"✅ Sample Routine: {r.name} ({len(r)} components)")
    else:
        print("❌ Sample Routine failed to load")

    print("=" * 60)
    print("Diagnostic Complete.")


def run_cli_mode(routine_path: str | None, job_name: str | None) -> None:
    """Run in terminal-only headless mode with global hotkey support."""
    from pynput import keyboard
    from src.core.context import context
    from src.engine import engine

    start_key = keyboard.Key.__members__.get("insert", keyboard.Key.f11)
    pause_key = keyboard.Key.__members__.get("pause", keyboard.Key.f12)
    start_label = "Insert" if start_key != keyboard.Key.f11 else "F11"
    pause_label = "Pause/Break" if pause_key != keyboard.Key.f12 else "F12"

    print("\n[~] Starting MSAP in Headless CLI Mode...")
    print(f"Hotkeys: [{start_label}] = Start/Stop | [{pause_label}] = Pause | [Ctrl+C] = Exit\n")

    if job_name:
        engine.load_job(job_name)
    else:
        engine.load_job("default")

    if routine_path:
        engine.load_routine(resolve_resource_path(routine_path))
    else:
        engine.load_routine(resolve_resource_path("resources/routines/sample.csv"))

    def on_press(key):
        try:
            if key == start_key:
                if context.is_running:
                    engine.stop()
                    print("\n[■] Bot Stopped")
                else:
                    engine.start()
                    print("\n[▶] Bot Running")
            elif key == pause_key:
                engine.pause()
                status = "Paused" if context.is_paused else "Resumed"
                print(f"\n[⏸] Bot {status}")
        except Exception as e:
            logger.error(f"Hotkey error: {e}")

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()

    try:
        while True:
            if context.is_running:
                px, py = context.player_pos
                status = (
                    f"\r[Running] FPS: {context.fps:4.1f} | Pos: ({px:5.1f}, {py:5.1f}) | "
                    f"HP: {context.hp_percent:3.0f}% | MP: {context.mp_percent:3.0f}% | "
                    f"Mobs: {len(context.detected_mobs)} | Step: {context.current_step_index}   "
                )
                sys.stdout.write(status)
                sys.stdout.flush()
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\nExiting MSAP...")
        engine.stop()


def main() -> int:
    bootstrap_sys_paths()
    if sys.argv[1:2] == ["--offline-performance"]:
        from src.core.patrol_performance import offline_main
        return offline_main(sys.argv[2:])
    if sys.argv[1:2] == ["--patrol-worker"]:
        from tools.patrol_worker import main as run_worker
        del sys.argv[1]
        return run_worker()

    parser = argparse.ArgumentParser(description="MSAP (MapleStoryAutoPilot): Automation Framework for MapleStory Worlds (Unity)")
    parser.add_argument("--version", action="version", version=f"MSAP v{__version__}")
    parser.add_argument("--profile", help="Select the GUI profile for this launch only")
    parser.add_argument("--no-gui", action="store_true", help="Launch in headless terminal CLI mode")
    parser.add_argument("--test", action="store_true", help="Run system diagnostics and verify dependencies")
    parser.add_argument("--check-platform", metavar="PROFILE",
                        help="Load the packaged single-platform strategy without game capture or input")
    parser.add_argument("--check-desktop", nargs="?", const="", metavar="PROFILE",
                        help="Check the offscreen console and its loadout workers without game access")
    parser.add_argument("--permissions", action="store_true", help="Print macOS permission status without requesting access")
    parser.add_argument("--routine", type=str, default=None, help="Path to initial Routine CSV")
    parser.add_argument("--job", type=str, default=None, help="Job CommandBook name or file path")

    args = parser.parse_args()
    if args.profile:
        from src.core.config import config
        if args.no_gui or args.test or args.permissions or args.check_platform or args.check_desktop is not None:
            parser.error("--profile selects the desktop workspace only")
        if args.profile not in config.list_profiles() or not config.switch_profile(args.profile, persist=False):
            parser.error("Unknown desktop profile")
    if args.permissions:
        if sys.platform != "darwin":
            parser.error("--permissions requires macOS")
        print(json.dumps(macos_permission_status()))
        return 0

    log_path = configure_app_logging("msap.log")
    logger.info("MSAP v%s on %s", __version__, sys.platform)
    if args.check_desktop is not None:
        if args.no_gui or args.test or args.check_platform:
            parser.error("--check-desktop is a standalone diagnostic")
        try:
            from src.gui.patrol_check import check_desktop
            jobs = check_desktop(args.check_desktop)
            logger.info("Desktop check passed: MSAP v%s, %s", __version__, ", ".join(jobs))
            return 0
        except Exception:
            logger.exception("Desktop check failed")
            return 1
    if args.check_platform:
        try:
            from queue import SimpleQueue
            from src.core.config import config
            from src.decision.single_platform import MODE, PlatformCombat, ProfileWarningStrategy
            if args.check_platform not in config.list_profiles() or not config.switch_profile(
                    args.check_platform, persist=False):
                raise ValueError("Single-platform strategy not available for this profile")
            if args.check_platform == "classic_cn":
                from tools.classic_session import check_platform
                logger.info("CN single-platform check passed: %s", check_platform())
                return 0
            if not config.get(f"navigation.{MODE}.enabled"):
                raise ValueError("Single-platform strategy not available for this profile")
            profile = config.raw
            from src.core.asset_pack import check_installation
            check_installation()
            warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
            if "include_candidates" in profile["navigation"][MODE]:
                profile["navigation"][MODE]["include_candidates"] = True
            pipe = PlatformCombat(profile, None, warning, 0, SimpleQueue())
            logger.info("Single-platform assets loaded: %s, %s poses", args.check_platform, len(pipe.probe.poses))
            return 0
        except Exception:
            logger.exception("Single-platform startup check failed")
            return 1
    if args.test:
        run_diagnostics()
        return 0

    denied_msg = (
        "MSAP 主程序需要以管理员权限运行，以确保后台键鼠控制、热键监听及窗口捕获在游戏客户端中正常生效。\n"
        "请在系统 UAC 提示中选择「是」，或右键程序选择「以管理员身份运行」。"
    )
    elev_code = require_windows_admin_or_exit("MSAP", denied_msg, logger, allow_dialog=not args.no_gui)
    if elev_code is not None:
        return elev_code

    if args.no_gui:
        run_cli_mode(args.routine, args.job)
        return 0

    install_gui_excepthook("MSAP", log_path, logger)
    try:
        from src.core.config import config
        if not args.profile:
            saved = config._resolved_user_path()
            preferred = config.get("desktop_profile")
            if (preferred and preferred in config.list_profiles()
                    and (not os.path.isfile(saved) or not config._load_file(saved).get("active_profile"))):
                config.switch_profile(preferred, persist=False)
        from src.gui.app import launch_gui
        return int(launch_gui())
    except Exception as exc:
        import traceback

        formatted = traceback.format_exc()
        logger.critical(f"Fatal error in MSAP main():\n{formatted}")
        show_fatal_dialog(
            "MSAP 启动失败",
            f"启动失败，日志路径：\n{log_path}\n\n{type(exc).__name__}: {exc}",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
