"""
Central coordinating orchestrator binding Capture, Vision, Navigation, Combat, and Safety.
"""

from __future__ import annotations
import logging
import threading
import time
from typing import Optional

from src.capture import BaseCapturer, create_capturer
from src.combat import (
    CommandBook,
    CommandBookLoader,
    DualModeNavigator,
    apply_job_to_runtime,
)
from src.combat.jump_throw import JumpThrowMacroGuard, is_jump_throw_feature_enabled
from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, BotStatusChangedEvent
from src.input import BaseInput, create_input_controller
from src.navigation import Layout, Routine
from src.safety import (
    FocusGuard,
    HealthMonitor,
    LieDetectorGuard,
    Notifier,
    SessionManager,
    TargetFocusGate,
    Watchdog,
)
from src.vision import HealthBarReader, MinimapTracker, OnnxYoloDetector, PlayerScreenTracker, RuneSolver

logger = logging.getLogger("MSAP.Engine")


class MSAPEngine:
    """The master automation engine running the perception-decision-action loop."""

    def __init__(self) -> None:
        logger.info("Initializing MSAP Engine...")

        # 1. Platform & Input
        self.input_ctrl: BaseInput = create_input_controller()
        if hasattr(self.input_ctrl, "set_input_blocker"):
            self.input_ctrl.set_input_blocker(lambda: bool(context.focus_input_blocked))
        context.input_controller = self.input_ctrl

        # 2. Screen Capture
        self.capturer: BaseCapturer = create_capturer()

        # 3. Vision Perception
        self.minimap_tracker = MinimapTracker()
        self.player_tracker = PlayerScreenTracker()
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
        self.lie_detector_guard = LieDetectorGuard(self.input_ctrl)

        # Internal Threading & Safeguard Handle
        self.focus_guard: Optional[FocusGuard] = None
        self.buff_focus_gate = TargetFocusGate(hwnd_resolver=self._resolve_target_hwnd)
        self.jump_throw_macro = JumpThrowMacroGuard(
            input_provider=lambda: self.input_ctrl,
            is_active_fn=self._can_fire_manual_jump_throw,
        )
        self._manual_paused: bool = False
        self._last_guard_paused: bool = False
        self._last_focus_blocked: bool = False
        self._capture_requested: bool = False
        self._calibrator_preview: bool = False
        self._thread: Optional[threading.Thread] = None
        self._is_active: bool = False
        self._preview_active: bool = False
        self._preview_thread: Optional[threading.Thread] = None
        self._last_perception_time: float = 0.0
        self._last_perception_frame_seq: int = -1
        self._no_capture_notice_logged: bool = False
        context.is_capturing = False
        context.is_running = False
        context.is_paused = False
        context.focus_input_blocked = False
        context.set_buff_focus_state(blocked=False, reason="ready", remaining_sec=0.0)

        # Load default Routine and Layout
        context.layout = Layout("active_map", tolerance=config.get("navigation.move_tolerance", 3.5))
        context.routine = Routine("active_routine")

        logger.info("MSAP Engine successfully initialized.")

    def load_job(self, job_name_or_path: str) -> bool:
        """Load a job's CommandBook."""
        path = job_name_or_path
        if not path.endswith(".py"):
            path = f"resources/command_books/{job_name_or_path}.py"
        cb = CommandBookLoader.load(path, self.input_ctrl)
        if cb:
            self.command_book = cb
            self.navigator.command_book = cb
            apply_job_to_runtime(cb)
            self.jump_throw_macro.sync_config(enabled=is_jump_throw_feature_enabled(cb))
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

    def _ensure_preview_thread(self) -> None:
        """Start background read-only capture & perception preview thread if idle."""
        if context.is_running or self._is_active or self._preview_active:
            return
        self.capturer.start()
        self._preview_active = True
        self._preview_thread = threading.Thread(target=self._preview_loop, name="EnginePreviewLoop", daemon=True)
        self._preview_thread.start()

    def _stop_preview_thread(self, stop_capturer: bool = False) -> None:
        """Stop read-only preview worker, optionally keeping underlying capturer alive."""
        self._preview_active = False
        if self._preview_thread and self._preview_thread.is_alive() and threading.current_thread() is not self._preview_thread:
            self._preview_thread.join(timeout=0.8)
        self._preview_thread = None
        if stop_capturer and not context.is_running:
            self.capturer.stop()

    def start_capture(self) -> None:
        """Enable live screen capture cleanly without disturbing active automation state."""
        logger.info("Starting live screen capture...")
        self._capture_requested = True
        self._no_capture_notice_logged = False
        context.is_capturing = True
        if context.is_running:
            if self._preview_active:
                self._stop_preview_thread(stop_capturer=False)
            self.capturer.start()
            event_bus.publish(
                BotStatusChangedEvent(
                    is_running=True,
                    is_capturing=True,
                    routine_name=context.routine.name if context.routine else "",
                    status_text="Paused" if context.is_paused else "Running",
                )
            )
        else:
            self._ensure_preview_thread()
            event_bus.publish(
                BotStatusChangedEvent(
                    is_running=False,
                    is_capturing=True,
                    routine_name=context.routine.name if context.routine else "",
                    status_text="Capturing",
                )
            )

    def stop_capture(self) -> None:
        """Stop screen capture cleanly (releases patrol movement; keeps non-vision automation alive if running)."""
        logger.info("Stopping live screen capture...")
        self._capture_requested = False
        self._calibrator_preview = False
        was_running = context.is_running
        context.is_capturing = False

        if was_running:
            self._stop_preview_thread(stop_capturer=False)
            self.capturer.stop()
            self.navigator.reset_patrol_state()
            self.input_ctrl.release_all()
        else:
            self._stop_preview_thread(stop_capturer=True)
            context.is_paused = False

        context.latest_frame = None
        context.fps = 0.0
        context.detected_mobs = []
        context.detected_items = []
        context.raw_yolo_detections = []
        context.yolo_infer_ms = 0.0
        context.yolo_near_roi_rect = None
        context.latest_perception_frame = None
        context.set_decision_analysis({})
        context.set_current_platform_bounds(None)
        context.set_facing(None)
        context.clear_health_numbers()
        self.navigator.reset_patrol_state()
        self.detector.reset_tracks()
        self.minimap_tracker.reset_visual_anchor()
        self.player_tracker.reset(keep_hud_name=False)
        self.lie_detector_guard.reset()

        if was_running:
            logger.info(
                "[ENGINE] Screen capture stopped during Run: movement keys released, "
                "continuing non-vision timed buffs only."
            )
            self._no_capture_notice_logged = True
            event_bus.publish(
                BotStatusChangedEvent(
                    is_running=True,
                    is_capturing=False,
                    routine_name=context.routine.name if context.routine else "",
                    status_text="Paused" if context.is_paused else "Running (No Capture)",
                )
            )
        else:
            event_bus.publish(
                BotStatusChangedEvent(
                    is_running=False,
                    is_capturing=False,
                    routine_name=context.routine.name if context.routine else "",
                    status_text="Stopped",
                )
            )

    def reidentify_nameplate(self, manual_name: Optional[str] = None) -> None:
        """Trigger one-shot nameplate re-identification (or lock a user-supplied IGN) and recalibrate anchor."""
        self.minimap_tracker.reset_visual_anchor()
        self.player_tracker.request_reidentify(manual_name=manual_name)
        logger.info(
            f"Nameplate re-identification requested (manual_name={manual_name!r})"
        )

    def toggle_current_map_safe_zone(self, is_safe: Optional[bool] = None) -> bool:
        """Toggle non-combat safe-zone flag on the active cached minimap."""
        return self.minimap_tracker.toggle_current_map_safe_zone(is_safe=is_safe)

    def rescan_current_map(self) -> None:
        """Trigger an immediate one-shot rescan of all platforms and slopes on the active minimap."""
        self.minimap_tracker.rescan_current_map()

    def toggle_capture(self) -> None:
        """Toggle live screen capture state."""
        if context.is_capturing or self._capture_requested:
            self.stop_capture()
        else:
            self.start_capture()

    def start_preview(self) -> None:
        """
        Start lightweight read-only capture + minimap tracking for calibration UI
        without launching automation inputs, FocusGuard, or health monitoring.
        """
        self._calibrator_preview = True
        if context.is_running or self._is_active or self._preview_active:
            return

        logger.info("Starting read-only minimap calibration preview...")
        self._ensure_preview_thread()

    def stop_preview(self) -> None:
        """Stop read-only calibration preview (keeps capture alive if user capture or engine is active)."""
        self._calibrator_preview = False
        if self._capture_requested or context.is_running:
            return
        if not self._preview_active and self._preview_thread is None:
            return

        self._stop_preview_thread(stop_capturer=True)
        logger.info("Stopped read-only minimap calibration preview.")

    @staticmethod
    def _get_perception_period() -> float:
        """Compute minimum interval between perception ticks from `vision.perception_fps_limit` ([5, 60] FPS)."""
        fps_cap = max(5.0, min(60.0, float(config.get("vision.perception_fps_limit", 15))))
        return 1.0 / fps_cap

    def _should_run_perception(self, now: float, frame_seq: int, period: float) -> bool:
        """Gate heavy vision work by configured perception FPS cap and frame change sequence."""
        if self._last_perception_time <= 0.0:
            return True
        elapsed = now - self._last_perception_time
        if elapsed < period:
            return False
        if frame_seq > 0 and frame_seq == self._last_perception_frame_seq and elapsed < max(period * 3.0, 0.35):
            return False
        return True

    def _update_perception(
        self,
        frame: np.ndarray,
        run_full_analysis: bool = True,
        frame_seq: Optional[int] = None,
    ) -> None:
        """Update minimap tracking, HUD status, visual character anchor, and YOLO detections."""
        seq = int(frame_seq) if frame_seq is not None else context.latest_frame_seq
        mm_res = self.minimap_tracker.update(frame)
        player_pos = mm_res[0] if isinstance(mm_res, tuple) and len(mm_res) >= 1 else None
        if not run_full_analysis:
            self._last_perception_time = time.perf_counter()
            self._last_perception_frame_seq = seq
            return

        self.health_reader.analyze(frame)
        hp_boxes = self.health_reader.get_cached_boxes()
        hp_box = hp_boxes[0] if hp_boxes else None
        vis_pos = self.player_tracker.update(
            frame,
            minimap_rect=context.minimap_rect,
            camera_prior=context.player_screen_pos,
            detected_strangers=context.detected_strangers,
            hp_box=hp_box,
            player_pos=player_pos,
        )
        if vis_pos is not None:
            self.minimap_tracker.record_visual_anchor(
                frame.shape[1],
                frame.shape[0],
                player_pos,
                vis_pos,
                content_bounds=context.minimap_content_bounds,
            )
            context.set_player_screen_pos(vis_pos[0], vis_pos[1])

        if config.get("vision.detection.enabled", True):
            self.detector.detect(frame)
        else:
            context.detected_mobs = []
            context.detected_items = []
            self.detector.reset_tracks()

        context.latest_perception_frame = frame
        context.perception_seq += 1
        self._last_perception_time = time.perf_counter()
        self._last_perception_frame_seq = seq

        # Publish read-only decision diagnostics when only capturing or paused
        if not context.is_running or context.is_paused:
            self.navigator.analyze_dry_run()

    def _preview_loop(self) -> None:
        while self._preview_active and not context.is_running:
            tick_start = time.perf_counter()
            period = self._get_perception_period()
            frame = context.latest_frame
            frame_seq = context.latest_frame_seq
            if frame is not None and frame.size > 0:
                if self._should_run_perception(tick_start, frame_seq, period):
                    try:
                        self._update_perception(
                            frame,
                            run_full_analysis=bool(self._capture_requested),
                            frame_seq=frame_seq,
                        )
                    except Exception as e:
                        logger.debug(f"Preview perception update error: {e}")
            elapsed = time.perf_counter() - tick_start
            sleep_time = max(0.008, period - elapsed)
            time.sleep(sleep_time)

    def _has_vision_features_enabled(self) -> bool:
        """Return True if any configured automation module requires live screen frames."""
        mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        if mode in ("generic", "routine"):
            return True
        if config.get("safety.health_monitor.enabled", True) and (
            config.get("safety.health_monitor.hp_enabled", True)
            or config.get("safety.health_monitor.mp_enabled", True)
        ):
            return True
        if config.get("vision.detection.enabled", True):
            return True
        if config.get("safety.lie_detector.enabled", True) or config.get("safety.rune_solver.enabled", False):
            return True
        return False

    def start(self) -> None:
        """Start automation engine cleanly without forcing screen capture if inactive."""
        if context.is_running:
            if context.is_paused:
                self.resume()
            return

        capture_on = bool(self._capture_requested or context.is_capturing)
        self._capture_requested = capture_on
        context.is_capturing = capture_on
        if capture_on and self._preview_active:
            self._stop_preview_thread(stop_capturer=False)

        logger.info("Starting MSAP Engine...")
        context.is_running = True
        self._manual_paused = False
        self._last_guard_paused = False
        context.is_paused = False
        context.start_time = time.time()
        context.last_move_time = time.time()
        self.lie_detector_guard.reset()

        if capture_on:
            self._no_capture_notice_logged = False
            self.capturer.start()
        elif not self._no_capture_notice_logged:
            self._no_capture_notice_logged = True
            if self._has_vision_features_enabled():
                logger.info(
                    "[ENGINE] Started without screen capture: vision-dependent modules "
                    "(patrol/combat/HP-MP/YOLO) are skipped; non-vision timed buffs remain active."
                )
            else:
                logger.info(
                    "[ENGINE] Started in non-vision mode (capture OFF; timed buffs active)."
                )

        # Start HealthMonitor (skips reads safely whenever capture is OFF)
        self.health_monitor.start()

        # Resolve target HWND, reset focus settle tracker, and honor auto_focus
        self.buff_focus_gate.reset()
        hwnd = self._resolve_target_hwnd()
        self.buff_focus_gate.set_hwnd(hwnd)

        if hwnd and config.get("window.auto_focus", True) and hasattr(self.capturer, "focus_window"):
            try:
                self.capturer.focus_window(hwnd)
            except Exception as e:
                logger.warning(f"Auto-focus game window failed: {e}")

        # Start FocusGuard watchdog when running with a live game HWND (enforce settle immediately)
        self._last_focus_blocked = False
        context.set_focus_input_blocked(False)
        if hwnd and config.get("safety.focus_guard.enabled", True):
            self.focus_guard = FocusGuard(
                target_hwnd=hwnd,
                release_keys_callback=self.input_ctrl.release_all,
                sound_feedback=bool(config.get("safety.focus_guard.sound_feedback", True)),
                on_focus_block_changed=self._on_focus_block_changed,
            )
            self.focus_guard.start()
            self._last_focus_blocked = self.focus_guard.is_input_blocked()
            context.set_focus_input_blocked(self._last_focus_blocked)
        else:
            self.focus_guard = None

        snap = self.buff_focus_gate.evaluate(force_probe_hwnd=False)
        context.set_buff_focus_state(
            blocked=not snap.ready,
            reason=snap.reason,
            remaining_sec=snap.remaining_sec,
        )

        self._is_active = True
        self.jump_throw_macro.start(enabled=is_jump_throw_feature_enabled(self.command_book))
        self._thread = threading.Thread(target=self._main_loop, name="EngineMainLoop", daemon=True)
        self._thread.start()

        if self.focus_guard is not None and self._last_focus_blocked:
            status_text = self.focus_guard.get_status_text()
        else:
            status_text = "Running" if context.is_capturing else "Running (No Capture)"
        event_bus.publish(
            BotStatusChangedEvent(
                is_running=True,
                is_capturing=context.is_capturing,
                routine_name=context.routine.name if context.routine else "",
                status_text=status_text,
            )
        )

    def _resolve_target_hwnd(self) -> int:
        """Resolve configured target game window HWND from capturer cache or Win32 search."""
        hwnd = int(getattr(self.capturer, "hwnd", 0) or 0)
        if hwnd > 0:
            return hwnd
        if hasattr(self.capturer, "find_window"):
            try:
                return int(self.capturer.find_window() or 0)
            except Exception as e:
                logger.warning(f"Resolve target HWND failed: {e}")
        return 0

    def _update_buff_focus_gate(self) -> None:
        """Evaluate target-window presence and continuous focus settle duration for timed buffs."""
        snap = self.buff_focus_gate.evaluate()
        context.set_buff_focus_state(
            blocked=not snap.ready,
            reason=snap.reason,
            remaining_sec=snap.remaining_sec,
        )

    def _can_fire_manual_jump_throw(self) -> bool:
        """Gate manual hotkey macro strictly by active run state and synchronous target-window focus."""
        if not context.is_running or context.is_paused or context.focus_input_blocked:
            return False
        if not is_jump_throw_feature_enabled(self.command_book):
            return False
        return self.buff_focus_gate.is_currently_focused()

    def _on_focus_block_changed(self, blocked: bool) -> None:
        context.set_focus_input_blocked(bool(blocked))
        if blocked:
            self.jump_throw_macro.reset_input_state()
            self.navigator.release_movement()

    def _set_paused(self, paused: bool) -> None:
        if not context.is_running:
            return
        self._manual_paused = paused
        if self.focus_guard is not None:
            if paused:
                self.focus_guard.pause(play_sound=False)
            else:
                self.focus_guard.resume(
                    activate=bool(config.get("window.auto_focus", True)),
                    play_sound=False,
                )
            self._last_guard_paused = self.focus_guard.is_paused()
            self._last_focus_blocked = self.focus_guard.is_input_blocked()
            context.set_focus_input_blocked(self._last_focus_blocked)
        else:
            self._last_focus_blocked = False
            context.set_focus_input_blocked(False)
        guard_paused = bool(self.focus_guard and self.focus_guard.is_paused())
        context.is_paused = self._manual_paused or guard_paused
        status = "Paused" if context.is_paused else "Resumed"
        logger.info(f"MSAP {status}")
        if context.is_paused:
            self.jump_throw_macro.reset_input_state()
            self.navigator.release_movement()
            self.input_ctrl.release_all()
        event_bus.publish(
            BotStatusChangedEvent(
                is_running=context.is_running,
                is_capturing=context.is_capturing,
                routine_name=context.routine.name if context.routine else "",
                status_text=status,
            )
        )

    def pause(self) -> None:
        """Pause or resume bot movement and combat."""
        if not context.is_running:
            return
        self._set_paused(not context.is_paused)

    def resume(self) -> None:
        """Resume paused bot execution."""
        if context.is_running and context.is_paused:
            self._set_paused(False)

    def toggle_run_pause(self) -> None:
        """Toggle automation between Run and Pause independently of screen capture state."""
        if not context.is_running:
            self.start()
        elif context.is_paused:
            self.resume()
        else:
            self.pause()

    def _shutdown_subsystems(self, status_text: str = "Stopped", keep_capture: bool = False) -> None:
        """Release all inputs and stop automation workers (optionally keeping read-only capture alive)."""
        context.is_running = False
        context.is_paused = False
        context.set_focus_input_blocked(False)
        context.set_buff_focus_state(blocked=False, reason="ready", remaining_sec=0.0)
        self.buff_focus_gate.reset()
        self._manual_paused = False
        self._last_guard_paused = False
        self._last_focus_blocked = False
        self._is_active = False

        self.navigator.reset_patrol_state()
        self.jump_throw_macro.stop()
        self.input_ctrl.release_all()
        if self.focus_guard is not None:
            self.focus_guard.stop()
            self.focus_guard = None
        self.health_monitor.stop()

        if keep_capture and self._capture_requested:
            context.is_capturing = True
            self._ensure_preview_thread()
        else:
            self._capture_requested = False
            self._stop_preview_thread(stop_capturer=True)
            self.capturer.stop()
            context.is_capturing = False

        event_bus.publish(
            BotStatusChangedEvent(
                is_running=False,
                is_capturing=context.is_capturing,
                routine_name=context.routine.name if context.routine else "",
                status_text=status_text,
            )
        )

    def stop(self) -> None:
        """Stop bot execution cleanly without disturbing user-requested screen capture."""
        logger.info("Stopping MSAP Engine...")
        self._no_capture_notice_logged = False
        self._shutdown_subsystems(status_text="Stopped", keep_capture=bool(self._capture_requested))

        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    def sync_runtime_toggles(self) -> None:
        """Apply live feature-toggle changes immediately without restarting the engine."""
        if not config.get("vision.detection.enabled", True):
            context.detected_mobs = []
            context.detected_items = []
            self.detector.reset_tracks()
        if not config.get("safety.lie_detector.enabled", True):
            self.lie_detector_guard.reset()
        self.jump_throw_macro.sync_config(enabled=is_jump_throw_feature_enabled(self.command_book))
        if context.is_running and self._is_active:
            self._sync_focus_guard_state()

    def _sync_focus_guard_state(self) -> bool:
        """
        Synchronize engine pause, focus-block, and termination state with FocusGuard.
        Focus loss only blocks outgoing keys (`context.focus_input_blocked`) while keeping
        running/paused state untouched, and silently auto-resumes when focus returns.
        Returns False if emergency termination occurred and loop should exit.
        """
        if not config.get("safety.focus_guard.enabled", True):
            if self.focus_guard is not None:
                self.focus_guard.stop()
                self.focus_guard = None
            was_blocked = bool(context.focus_input_blocked or self._last_focus_blocked)
            context.set_focus_input_blocked(False)
            self._last_focus_blocked = False
            if context.is_paused != self._manual_paused or was_blocked:
                context.is_paused = self._manual_paused
                if context.is_paused:
                    self.navigator.release_movement()
                    self.input_ctrl.release_all()
                event_bus.publish(
                    BotStatusChangedEvent(
                        is_running=context.is_running,
                        is_capturing=context.is_capturing,
                        routine_name=context.routine.name if context.routine else "",
                        status_text="Paused" if context.is_paused else ("Running" if context.is_capturing else "Running (No Capture)"),
                    )
                )
            return True

        if self.focus_guard is None:
            hwnd = 0
            if hasattr(self.capturer, "find_window"):
                try:
                    hwnd = int(getattr(self.capturer, "hwnd", 0) or self.capturer.find_window() or 0)
                except Exception as e:
                    logger.warning(f"Resolve target HWND failed: {e}")
            if not hwnd:
                return True
            self.focus_guard = FocusGuard(
                target_hwnd=hwnd,
                release_keys_callback=self.input_ctrl.release_all,
                sound_feedback=bool(config.get("safety.focus_guard.sound_feedback", True)),
                on_focus_block_changed=self._on_focus_block_changed,
            )
            self.focus_guard.start()

        if self.focus_guard.is_terminated():
            logger.warning("[ENGINE] FocusGuard emergency termination triggered. Halting engine.")
            self._shutdown_subsystems(
                status_text=self.focus_guard.get_status_text(),
                keep_capture=bool(self._capture_requested),
            )
            return False

        focus_blocked = self.focus_guard.is_input_blocked()
        guard_paused = self.focus_guard.is_paused()
        if self._last_guard_paused and not guard_paused:
            self._manual_paused = False
        self._last_guard_paused = guard_paused

        effective_paused = self._manual_paused or guard_paused
        pause_changed = effective_paused != context.is_paused
        block_changed = (
            focus_blocked != self._last_focus_blocked
            or focus_blocked != context.focus_input_blocked
        )
        if pause_changed or block_changed:
            context.is_paused = effective_paused
            context.set_focus_input_blocked(focus_blocked)
            self._last_focus_blocked = focus_blocked
            if effective_paused or focus_blocked:
                self.navigator.release_movement()
                self.input_ctrl.release_all()
            running_lbl = "Running" if context.is_capturing else "Running (No Capture)"
            if guard_paused or focus_blocked:
                status_text = self.focus_guard.get_status_text()
            elif effective_paused:
                status_text = "Paused"
            else:
                status_text = running_lbl
            event_bus.publish(
                BotStatusChangedEvent(
                    is_running=context.is_running,
                    is_capturing=context.is_capturing,
                    routine_name=context.routine.name if context.routine else "",
                    status_text=status_text,
                )
            )
        return True

    def _main_loop(self) -> None:
        """Master loop synchronizing captureless tasks, perception, navigation, combat, and safety."""
        while self._is_active and context.is_running:
            tick_start = time.perf_counter()

            # 0. Sync FocusGuard safety state & continuous target-focus buff gate before reading/acting
            if not self._sync_focus_guard_state():
                break
            self._update_buff_focus_gate()

            # 1. Session runtime ceiling always applies (with or without capture)
            if self.session_mgr.check_runtime_limit():
                break

            period = self._get_perception_period()
            loop_step = min(0.025, period)

            # 2. Captureless Execution Path (timed buffs & non-vision tasks only)
            if not context.is_capturing:
                if not context.is_paused and not context.focus_input_blocked:
                    self.navigator.tick_buffs_only()
                elif context.focus_input_blocked:
                    self.navigator.release_movement()
                elapsed = time.perf_counter() - tick_start
                sleep_time = loop_step - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                continue

            # 3. Get Latest Frame
            frame = context.latest_frame
            if frame is None:
                time.sleep(0.02)
                continue

            # 4. Reconnection safeguard (vision-based)
            if self.session_mgr.check_and_reconnect(frame):
                time.sleep(2.0)
                continue

            # 5. Vision Perception (throttled cleanly by `vision.perception_fps_limit` & frame seq)
            frame_seq = context.latest_frame_seq
            if self._should_run_perception(tick_start, frame_seq, period):
                self._update_perception(frame, run_full_analysis=True, frame_seq=frame_seq)

            # 6. Actions guarded by FocusGuard & manual pause (focus loss only blocks keys)
            if not context.is_paused and not context.focus_input_blocked:
                if self.lie_detector_guard.check_and_handle(frame):
                    self.navigator.release_movement()
                else:
                    if config.get("safety.rune_solver.enabled", False) and self.rune_solver.is_puzzle_visible(frame):
                        solution = self.rune_solver.solve(frame)
                        if solution:
                            self.rune_solver.execute_solution(solution)

                    if not context.is_paused and not context.focus_input_blocked:
                        self.watchdog.check()
                        self.navigator.cycle()
            elif context.focus_input_blocked:
                self.navigator.release_movement()

            # Regulate Control Loop Frequency (~40 Hz default; scales cleanly up to 60 Hz when requested)
            elapsed = time.perf_counter() - tick_start
            sleep_time = loop_step - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


# Global Singleton Engine Instance
engine = MSAPEngine()
