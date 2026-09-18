"""
MaplePilot Main Application Entry Point.
Supports both modern Qt Desktop GUI and headless CLI execution modes.
"""

from __future__ import annotations
import argparse
import logging
import os
import sys
import time

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("MaplePilot")


if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def run_diagnostics() -> None:
    """Perform self-test diagnosis across hardware, models, and dependencies."""
    print("=" * 60)
    print("[MaplePilot] System Diagnostics")
    print("=" * 60)

    # 1. Environment & Python
    print(f"✅ Python Runtime: {sys.version.split()[0]} ({sys.platform})")

    # 2. Capture & Window
    from src.capture import create_capturer
    from src.core.config import config
    capturer = create_capturer()
    target_title = config.get("window.title", "MapleStory Worlds")
    hwnd = capturer.find_window(target_title)
    if hwnd:
        print(f"✅ Game Window Found: '{target_title}' (HWND: {hwnd})")
    else:
        print(f"⚠️ Game Window '{target_title}' not currently detected (launch game to test live capture)")

    # 3. ONNX Model
    model_path = config.get("vision.detection.model_path", "assets/models/mob_yolov8n.onnx")
    if os.path.exists(model_path):
        import onnxruntime as ort
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        providers = ort.get_available_providers()
        print(f"✅ YOLOv8 ONNX Model: {model_path} ({size_mb:.1f} MB)")
        print(f"   Available Providers: {providers}")
    else:
        print(f"❌ ONNX Model Missing: {model_path}")

    # 4. Input Simulation
    from src.input import create_input_controller
    input_ctrl = create_input_controller()
    print(f"✅ Input Controller: {input_ctrl.__class__.__name__}")

    # 5. Routine and CommandBook
    from src.combat.loader import CommandBookLoader
    from src.navigation.routine import Routine
    cb = CommandBookLoader.load("resources/command_books/default.py")
    if cb:
        print(f"✅ Default CommandBook: {cb.name} ({len(cb.commands)} commands)")
    else:
        print("❌ Default CommandBook failed to load")

    r = Routine()
    if r.load_csv("resources/routines/sample.csv"):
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

    print("\n[~] Starting MaplePilot in Headless CLI Mode...")
    print("Hotkeys: [Insert] = Start/Stop | [Pause/Break] = Pause | [Ctrl+C] = Exit\n")

    if job_name:
        engine.load_job(job_name)
    else:
        engine.load_job("default")

    if routine_path:
        engine.load_routine(routine_path)
    else:
        engine.load_routine("resources/routines/sample.csv")

    def on_press(key):
        try:
            if key == keyboard.Key.insert:
                if context.is_running:
                    engine.stop()
                    print("\n[■] Bot Stopped")
                else:
                    engine.start()
                    print("\n[▶] Bot Running")
            elif key == keyboard.Key.pause:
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
        print("\n\nExiting MaplePilot...")
        engine.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="MaplePilot: Automation Framework for MapleStory Worlds (Unity)")
    parser.add_argument("--no-gui", action="store_true", help="Launch in headless terminal CLI mode")
    parser.add_argument("--test", action="store_true", help="Run system diagnostics and verify dependencies")
    parser.add_argument("--routine", type=str, default=None, help="Path to initial Routine CSV")
    parser.add_argument("--job", type=str, default=None, help="Job CommandBook name or file path")

    args = parser.parse_args()

    if args.test:
        run_diagnostics()
        sys.exit(0)

    if args.no_gui:
        run_cli_mode(args.routine, args.job)
    else:
        from src.gui.app import launch_gui
        sys.exit(launch_gui())


if __name__ == "__main__":
    main()
