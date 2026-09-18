"""
Central coordinating orchestrator binding Capture, Vision, Navigation, Combat, and Safety.
"""

from __future__ import annotations
import logging
import threading
import time
from typing import Optional

from src.capture import BaseCapturer, create_capturer
from src.combat import CommandBook, CommandBookLoader, DualModeNavigator
from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, BotStatusChangedEvent
from src.input import BaseInput, create_input_controller
from src.navigation import Layout, Routine
from src.safety import HealthMonitor, Notifier, SessionManager, Watchdog
from src.vision import HealthBarReader, MinimapTracker, OnnxYoloDetector, RuneSolver

logger = logging.getLogger("MaplePilot.Engine")


class MaplePilotEngine:
    """The master automation engine running the perception-decision-action loop."""

    def __init__(self) -> None:
        logger.info("Initializing MaplePilot Engine...")

        # 1. Platform & Input
        self.input_ctrl: BaseInput = create_input_controller()
        context.input_controller = self.input_ctrl

        # 2. Screen Capture
        self.capturer: BaseCapturer = create_capturer()

        # 3. Vision Perception
        self.minimap_tracker = MinimapTracker()
        self.health_reader = HealthBarReader()
        self.detector = OnnxYoloDetector()
        self.rune_solver = RuneSolver(input_controller=self.input_ctrl)

        # 4. Combat & Navigation
        self.command_book: Optional[CommandBook] = None
        self.navigator = DualModeNavigator(self.input_ctrl)

        # 5. Autonomous Safeguards
        self.health_monitor = HealthMonitor(self.input_ctrl)
        self.notifier = Notifier(self.input_ctrl)
        self.watchdog = Watchdog(self.input_ctrl)
        self.session_mgr = SessionManager(self.input_ctrl)

        # Internal Threading
        self._thread: Optional[threading.Thread] = None
        self._is_active: bool = False

        # Load default Routine and Layout
        context.layout = Layout("active_map", tolerance=config.get("navigation.move_tolerance", 3.5))
        context.routine = Routine("active_routine")

        logger.info("MaplePilot Engine successfully initialized.")

    def load_job(self, job_name_or_path: str) -> bool:
        """Load a job's CommandBook."""
        path = job_name_or_path
        if not path.endswith(".py"):
            path = f"resources/command_books/{job_name_or_path}.py"
        cb = CommandBookLoader.load(path, self.input_ctrl)
        if cb:
            self.command_book = cb
            self.navigator.command_book = cb
            return True
        return False

    def load_routine(self, routine_path: str) -> bool:
        """Load a routine CSV script."""
        routine = Routine()
        if routine.load_csv(routine_path, self.command_book):
            context.routine = routine
            event_bus.publish(
                BotStatusChangedEvent(
                    is_running=context.is_running,
                    routine_name=routine.name,
                    current_step=0,
                    status_text=f"Loaded routine '{routine.name}'",
                )
            )
            return True
        return False

    def start(self) -> None:
        """Start all subsystem threads and begin bot execution."""
        if context.is_running:
            return

        logger.info("Starting MaplePilot Engine...")
        context.is_running = True
        context.is_paused = False
        context.start_time = time.time()
        context.last_move_time = time.time()

        # Start Capturer and HealthMonitor
        self.capturer.start()
        self.health_monitor.start()

        self._is_active = True
        self._thread = threading.Thread(target=self._main_loop, name="EngineMainLoop", daemon=True)
        self._thread.start()

        event_bus.publish(
            BotStatusChangedEvent(
                is_running=True,
                routine_name=context.routine.name if context.routine else "",
                status_text="Running",
            )
        )

    def pause(self) -> None:
        """Pause bot movement and combat."""
        context.is_paused = not context.is_paused
        status = "Paused" if context.is_paused else "Resumed"
        logger.info(f"MaplePilot {status}")
        self.input_ctrl.release_all()
        event_bus.publish(
            BotStatusChangedEvent(
                is_running=context.is_running,
                routine_name=context.routine.name if context.routine else "",
                status_text=status,
            )
        )

    def stop(self) -> None:
        """Stop bot execution cleanly."""
        logger.info("Stopping MaplePilot Engine...")
        context.is_running = False
        self._is_active = False

        self.input_ctrl.release_all()
        self.capturer.stop()
        self.health_monitor.stop()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        event_bus.publish(
            BotStatusChangedEvent(
                is_running=False,
                routine_name=context.routine.name if context.routine else "",
                status_text="Stopped",
            )
        )

    def _main_loop(self) -> None:
        """Master loop synchronizing perception, navigation, combat, and safety."""
        while self._is_active and context.is_running:
            tick_start = time.perf_counter()

            # 1. Get Latest Frame
            frame = context.latest_frame
            if frame is None:
                time.sleep(0.02)
                continue

            # 2. Check Session Limit & Reconnection
            if self.session_mgr.check_runtime_limit():
                break
            if self.session_mgr.check_and_reconnect(frame):
                time.sleep(2.0)
                continue

            # 3. Vision Perception (Minimap, Health, YOLO Mobs, Rune)
            self.minimap_tracker.update(frame)
            self.health_reader.analyze(frame)

            if config.get("vision.detection.enabled", True):
                self.detector.detect(frame)

            if self.rune_solver.is_puzzle_visible(frame):
                solution = self.rune_solver.solve(frame)
                if solution:
                    self.rune_solver.execute_solution(solution)

            # 4. Anti-stuck Watchdog
            self.watchdog.check()

            # 5. Combat & Navigation Tick
            if not context.is_paused:
                self.navigator.cycle()

            # Regulate Loop Frequency (~30-40 Hz)
            elapsed = time.perf_counter() - tick_start
            sleep_time = 0.025 - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


# Global default engine instance
engine = MaplePilotEngine()
