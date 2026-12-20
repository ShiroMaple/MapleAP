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
from src.core.context import DetectionBox, context
from src.core.event_bus import BotStatusChangedEvent, PotionStockDepletedEvent, event_bus
from src.decision import grinding, movement
from src.decision.execution import Execution, MovementHold
from src.decision.battle_map import BattleMapController
from src.decision.local_patrol import LocalPatrol, LocalSettings
from src.decision.local_target import LocalTarget, TargetSettings
from src.decision.single_platform import MODE as PLATFORM_MODE, PlatformSession
from src.decision.resources import Inventory, PotionRule, Resource
from src.input import BaseInput, create_input_controller
from src.navigation import Layout, Routine
from src.navigation.components import Point, Wait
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
from src.vision.potion_stock import PotionStockMonitor

logger = logging.getLogger("MSAP.Engine")


def _potion_keys() -> tuple[str, str]:
    hp = config.get("keybindings.potion_hp")
    mp = config.get("keybindings.potion_mp")
    return (hp if isinstance(hp, str) else "", mp if isinstance(mp, str) else "")


class MSAPEngine:
    """The master automation engine running the perception-decision-action loop."""

    _platform: PlatformSession | None = None

    def __init__(self) -> None:
        logger.info("Initializing MSAP Engine...")

        # 1. Platform & Input
        self.input_ctrl: BaseInput = create_input_controller()
        if hasattr(self.input_ctrl, "set_input_blocker"):
            self.input_ctrl.set_input_blocker(self._input_is_blocked)
        context.input_controller = self.input_ctrl

        # 2. Screen Capture
        self._grinding_trial = False
        self._local: LocalPatrol | None = None
        self._local_result: dict | None = None
        self._grinding_decisions = BattleMapController()
        self._grinding_execution = Execution(self._release_grinding_input)
        self._grinding_frame = None
        self._routine_wait = None
        self._grinding_log_state = None
        self._logged_stock: dict[tuple[str, int, Resource, str], int] = {}

        self.capturer: BaseCapturer = create_capturer()

        # 3. Vision Perception
        self.minimap_tracker = MinimapTracker()
        self.player_tracker = PlayerScreenTracker()
        self.health_reader = HealthBarReader()
        self._potion_stock = PotionStockMonitor()
        self.detector = OnnxYoloDetector()
        self.rune_solver = RuneSolver(input_controller=self.input_ctrl)

        # 4. Combat & Navigation
        self.command_book: Optional[CommandBook] = None
        self.navigator = DualModeNavigator(self.input_ctrl)
        self._grinding_walk = MovementHold(self.navigator._hold_direction, self.navigator.release_movement)
        self._decision_preview = BattleMapController()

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
        if not self._capture_requested:
            self._local_result = None
            self._decision_preview = BattleMapController()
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
        """Stop capture and end any active decision trial."""
        logger.info("Stopping live screen capture...")
        self._capture_requested = False
        self._calibrator_preview = False
        was_running = context.is_running
        trial_stopped = was_running and (self._grinding_trial or self._platform is not None)
        context.is_capturing = False
        if self._grinding_trial:
            self._grinding_frame = None

        if trial_stopped:
            self._shutdown_subsystems(status_text="Decision trial stopped (capture stopped)")
        elif was_running:
            self._stop_preview_thread(stop_capturer=False)
            self.capturer.stop()
            self.navigator.reset_patrol_state()
            self.input_ctrl.release_all()
        else:
            self._stop_preview_thread(stop_capturer=True)
            context.is_paused = False

        context.clear_captured_frame()
        self._potion_stock = PotionStockMonitor()
        context.detected_mobs = []
        context.detected_items = []
        context.raw_yolo_detections = []
        context.yolo_infer_ms = 0.0
        context.latest_perception_frame = None
        context.set_decision_analysis({})
        context.set_current_platform_bounds(None)
        context.set_facing(None)
        context.clear_health_numbers()
        self.navigator.reset_patrol_state()
        self.detector.reset_tracks()
        self.minimap_tracker.reset_visual_anchor()
        self.player_tracker.reset(keep_hud_name=False)

        if trial_stopped:
            return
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
        preview_requested = (
            not context.is_running
            and context.is_capturing
            and bool(config.get("navigation.decision_preview.enabled", False))
            and config.get("navigation.patrol_mode") == "routine"
        )
        trial_running = getattr(self, "_grinding_trial", False) and context.is_running
        stock_settings = config.get("vision.potion_stock")
        read_stock = context.is_capturing and bool(stock_settings)
        need_capture_identity = run_full_analysis and (preview_requested or trial_running or read_stock)
        identity = context.capture_identity(frame, seq) if need_capture_identity else None
        captured_at, capture_window = identity if identity is not None else (None, 0)
        potion_keys = _potion_keys() if preview_requested or trial_running or read_stock else ("", "")
        inventory = None
        if identity is not None:
            inventory = self._potion_stock.observe(
                frame,
                profile=str(config.get("active_profile", "")),
                window_id=capture_window,
                sequence=seq,
                captured_at=captured_at,
                settings=stock_settings,
                potion_keys=potion_keys,
            )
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

        local = self._local if trial_running else None
        local_preview = not context.is_running and config.get("navigation.patrol_mode") == "local"
        target_scan = (bool(local.selector) if local else
                       (local_preview and config.get("navigation.local_target_only", False)))
        direct_mobs = []
        if target_scan and config.get("vision.detection.enabled", True):
            direct_mobs = self.detector.detect(frame, direct_only=True)
        elif not local and not local_preview and config.get("vision.detection.enabled", True):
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
        if trial_running:
            analysis = {} if local else self.navigator.analyze_dry_run()
            evidence = self._decision_evidence(analysis, player_pos, captured_at, seq, capture_window, potion_keys)
            target = None
            if local:
                local.prepare(evidence, context.current_platform_bounds, time.monotonic())
                analysis = dict(player_pos=player_pos, platform_bounds=context.current_platform_bounds,
                                bounds_source="minimap_terrain")
                if local.selector:
                    target = self._observe_local_target(local, evidence, vis_pos, direct_mobs)
                    if target:
                        analysis["selected_target"] = dict(bbox=target.bbox, class_name=target.class_name,
                                                           confidence=target.confidence,
                                                           dx_screen=round(target.center[0] - vis_pos[0]),
                                                           dy_screen=round(target.center[1] - vis_pos[1]))
            elif evidence["waypoint"] is not None and config.get("navigation.enable_dynamic_hunting", True):
                target = self.navigator.find_routine_combat_target(time.time())
            # Local combat is concurrent with walking. Never turn a detection into a route stop.
            evidence["target"] = str(target.track_id or target.center) if target and not local else None
            evidence["inventory"] = inventory
            self._grinding_frame = (analysis, evidence, target)
        elif local_preview:
            context.set_decision_analysis(self._local_result or dict(
                patrol_mode="local", execution_mode="preview", state="idle",
                player_pos=player_pos, platform_bounds=context.current_platform_bounds))
        elif not context.is_running or context.is_paused:
            analysis = self.navigator.analyze_dry_run()
            if preview_requested and not context.is_running and isinstance(analysis, dict):
                self._update_decision_preview(analysis, player_pos, captured_at, seq, capture_window, potion_keys, inventory)

    def _update_decision_preview(self, analysis, player_pos, captured_at, sequence, window_id, potion_keys, inventory) -> None:
        evidence = self._decision_evidence(analysis, player_pos, captured_at, sequence, window_id, potion_keys)
        preview = self._decision_preview.evaluate(now=time.monotonic(), inventory=inventory, **evidence)
        context.set_decision_analysis({**analysis, "grinding_preview": preview})

    def current_potion_stock(self) -> Inventory | None:
        frame = context.latest_frame
        if not context.is_capturing or frame is None:
            return None
        identity = (
            str(config.get("active_profile", "")), context.window_handle, frame.shape,
            config.get("vision.potion_stock"), _potion_keys(),
        )
        return self._potion_stock.current(identity, time.monotonic())

    def _decision_evidence(self, analysis, player_pos, captured_at, sequence, window_id, potion_keys) -> dict:
        routine = None if context.is_running and self._local else context.routine
        waypoint = routine[routine.index] if routine and 0 <= routine.index < len(routine) else None
        settings = config.get("navigation.decision_preview", {})
        tolerance = float(config.get("navigation.move_tolerance", 3.5))
        progress_timeout = float(config.get("navigation.stuck_threshold_seconds", 5.0))
        cooldown = float(config.get("safety.health_monitor.cooldown_seconds", 1.0))
        health_enabled = bool(config.get("safety.health_monitor.enabled", True))
        limits = grinding.Limits(
            movement.Limits(
                observation_max_age=float(settings.get("observation_max_age", max(0.35, 3 * self._get_perception_period()))),
                progress_timeout=progress_timeout,
                recovery_timeout=float(settings.get("recovery_timeout", progress_timeout)),
                min_progress=float(settings.get("min_progress", tolerance)),
                arrival_tolerance=tolerance,
                max_recovery_attempts=int(settings.get("max_recovery_attempts", 1)),
                recovery_enabled=bool(config.get("safety.watchdog.enabled", True)),
            ),
            PotionRule(
                float(config.get("safety.health_monitor.hp_threshold", 65.0)),
                cooldown,
                health_enabled and bool(potion_keys[0]) and bool(config.get("safety.health_monitor.hp_enabled", True)),
            ),
            PotionRule(
                float(config.get("safety.health_monitor.mp_threshold", 40.0)),
                cooldown,
                health_enabled and bool(potion_keys[1]) and bool(config.get("safety.health_monitor.mp_enabled", True)),
            ),
        )
        target = analysis.get("selected_target")
        return dict(
            captured_at=captured_at,
            sequence=sequence,
            window_id=window_id,
            potion_keys=potion_keys,
            profile=str(config.get("active_profile", "")),
            observed_map=context.minimap_map_id,
            approved_map=str(settings.get("battle_map_id") or ""),
            map_ready=(
                player_pos is not None
                and not context.minimap_is_safe_zone
                and context.minimap_scan_status in ("cached", "scanned")
            ),
            route=routine,
            waypoint_index=routine.index if routine else 0,
            waypoint=(waypoint.x, waypoint.y) if isinstance(waypoint, Point) else None,
            position=player_pos,
            target=(
                str(target["class_name"])
                if target and isinstance(waypoint, Point)
                and analysis.get("state") == "routine_attack"
                else None
            ),
            health=(context.hp_percent, context.mp_percent) if context.hud_valid else None,
            blocked=context.focus_input_blocked or context.lie_detector_active,
            limits=limits,
            route_step=waypoint is not None and not isinstance(waypoint, Point),
        )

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
        if mode in ("generic", "routine", "local"):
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
        if context.lie_detector_active:
            logger.warning("Manual takeover active. Acknowledge in the app before starting a new run.")
            return
        if context.is_running:
            if context.is_paused:
                self.resume()
            return

        if self._thread is not None and self._thread.is_alive():
            logger.warning("Wait for the previous run to finish releasing its inputs")
            return

        self._local = None
        self._local_result = None
        mode = config.get("navigation.patrol_mode")
        self.lie_detector_guard.configure_local(None)
        self._platform = None
        if mode == PLATFORM_MODE:
            try:
                if not self.input_ctrl.request_control_access():
                    raise ValueError("Keyboard control permission required")
                self._platform = PlatformSession(config.raw, self._resolve_target_hwnd(), self.input_ctrl)
            except (KeyError, ValueError, TypeError) as exc:
                logger.warning("Single-platform unavailable: %s", exc)
                event_bus.publish(BotStatusChangedEvent(
                    is_running=False, is_capturing=context.is_capturing, routine_name="", status_text=str(exc)))
                return
        if mode == "local":
            try:
                settings = LocalSettings(**config.get("navigation.local_patrol", {}))
                warning = config.get("safety.lie_detector", {})
                self.lie_detector_guard.configure_local(warning)
                if warning.get("enabled", True):
                    logger.warning("Local warning OCR is experimental. Attend the game and take over manually if needed.")
                self._local = LocalPatrol(settings, config.get("active_profile"), time.monotonic())
                if config.get("navigation.local_target_only", False):
                    self._local.selector = LocalTarget(TargetSettings(**config.get("navigation.local_target", {})))
                logger.info("Local strategy: %s attack_enabled=%s", "V0.3" if self._local.selector else "V0.2",
                            config.get("navigation.enable_dynamic_hunting"))
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Local patrol unavailable for this profile: %s", exc)
                return
        self._grinding_trial = not self._platform and (
            self._local is not None or bool(config.get("navigation.decision_runtime.enabled", False)))
        if self._grinding_trial:
            if not self._grinding_trial_configured():
                logger.warning("Local patrol requires both movement keys and an enabled attack binding" if self._local
                               else "Decision trial requires Routine mode, a loaded route, capture and a configured battle map")
                return
            if not self.input_ctrl.request_control_access():
                message = "Decision trial requires keyboard control permission in macOS Accessibility settings"
                logger.warning(message)
                event_bus.publish(BotStatusChangedEvent(
                    is_running=False,
                    is_capturing=context.is_capturing,
                    routine_name=context.routine.name if context.routine else "",
                    status_text=message,
                ))
                return
            self._grinding_decisions.start_session()
            self._grinding_execution = Execution(self._release_grinding_input)
            self._grinding_frame = None
            self._routine_wait = None
            self._grinding_log_state = None
            self._logged_stock.clear()

        capture_on = bool(self._platform or self._local or self._capture_requested or context.is_capturing)
        self._capture_requested = capture_on
        context.is_capturing = capture_on
        if capture_on and self._preview_active:
            self._stop_preview_thread(stop_capturer=False)

        logger.info("Starting MSAP Engine...")
        logger.info(
            "Engine session: mode=%s profile=%s max_runtime_hours=%s",
            mode if self._local or self._platform else ("decision_trial" if self._grinding_trial else "legacy"),
            config.get("active_profile", ""),
            config.get("safety.session.max_runtime_hours", 8.0),
        )
        context.is_running = True
        self._manual_paused = False
        self._last_guard_paused = False
        context.is_paused = False
        context.start_time = time.time()
        context.last_move_time = time.time()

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

        if not self._grinding_trial and not self._platform:
            self.health_monitor.start()

        # Resolve target HWND, reset focus settle tracker, and honor auto_focus
        self.buff_focus_gate.reset()
        hwnd = self._platform.window if self._platform else self._resolve_target_hwnd()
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
                release_keys_callback=self._release_grinding_input if self._grinding_trial else self.input_ctrl.release_all,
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
        if not self._grinding_trial and not self._platform:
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
            if self._local and self._local.selector:
                self._local.selector.clear()
            if self._grinding_trial:
                self._grinding_execution.interrupt()
            self.jump_throw_macro.reset_input_state()
            self.navigator.release_movement()

    def _set_paused(self, paused: bool) -> None:
        if not context.is_running or context.lie_detector_active:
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
            if self._grinding_trial:
                self._grinding_execution.interrupt()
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

    def request_takeover(self) -> None:
        """Revoke the current input permit before the engine loop shuts down."""
        if not context.is_running or context.lie_detector_active:
            return
        self.lie_detector_guard.trigger_alarm(source="manual")
        if self._grinding_trial:
            self._grinding_execution.interrupt()

    def acknowledge_takeover(self) -> None:
        """Acknowledge only. A separate explicit Run starts a new session."""
        if not context.is_running and not self._is_active:
            self.lie_detector_guard.reset()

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
        if self._platform:
            self._platform.interrupt("stopped")
            self._platform = None
        if self._grinding_trial:
            self._grinding_execution.interrupt()
        if self._local and self._local_result is None:
            self._local_result = self._local.telemetry(context.exp_value)
            self._local_result.update(execution_mode="stopped", safe_bounds=None)
            logger.info("Local patrol stopped: %s, %s", status_text, self._local_result)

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
        if context.is_running and (self._platform or config.get("navigation.patrol_mode") == PLATFORM_MODE):
            if not self._platform or self._platform.changed():
                self.stop()
            return
        if context.is_running and self._local and bool(self._local.selector) != bool(config.get("navigation.local_target_only", False)):
            self.stop()
            return
        if context.is_running and (self._local is not None) != (config.get("navigation.patrol_mode") == "local"):
            self.stop()
            return
        if not config.get("vision.detection.enabled", True):
            context.detected_mobs = []
            context.detected_items = []
            self.detector.reset_tracks()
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
        if context.lie_detector_active:
            self._shutdown_subsystems(status_text="Stopped for manual takeover")
            return False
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
            if self._local:
                self.request_takeover()
            self._shutdown_subsystems(
                status_text=self.focus_guard.get_status_text(),
                keep_capture=bool(self._capture_requested) and not context.lie_detector_active,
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

    def _grinding_trial_configured(self) -> bool:
        if self._local:
            return bool(
                config.get("navigation.patrol_mode") == "local"
                and bool(self._local.selector) == bool(config.get("navigation.local_target_only", False))
                and self._local.profile == config.get("active_profile")
                and config.get("keybindings.left") and config.get("keybindings.right")
                and (not config.get("navigation.enable_dynamic_hunting") or config.get("keybindings.attack"))
            )
        return bool(
            (self._capture_requested or context.is_capturing)
            and config.get("navigation.patrol_mode") == "routine"
            and config.get("navigation.decision_preview.battle_map_id")
            and context.routine
        )

    def _input_is_blocked(self) -> bool:
        if self._platform:
            try:
                return not self._platform.permits_input()
            except Exception:
                return True
        if context.lie_detector_active or (self.focus_guard is not None and self.focus_guard.is_terminated()):
            return True
        if not self._grinding_trial:
            return bool(context.focus_input_blocked)
        # Permit only the dispatcher thread for a currently valid decision. A
        # provider error must leave the input gate closed.
        try:
            return not self._grinding_execution.permits_input()
        except Exception:
            return True

    def _release_grinding_input(self) -> None:
        self._grinding_walk.cancel()
        self.input_ctrl.release_all()

    def _grinding_context_matches(self, evidence: dict) -> bool:
        if self._local:
            valid_goal = (
                evidence["route"] is self._local
                and evidence["waypoint_index"] == self._local.end
                and evidence["approved_map"] == self._local.map_id
                and evidence["window_id"] == self._local.window_id
                and self._local.reason == "ready"
            )
        else:
            valid_goal = (
                config.get("navigation.decision_runtime.enabled", False)
                and evidence["approved_map"] == config.get("navigation.decision_preview.battle_map_id")
                and context.routine is not None and context.routine is evidence["route"]
                and context.routine.index == evidence["waypoint_index"]
            )
        return bool(
            valid_goal and self._grinding_trial_configured()
            and context.is_capturing
            and context.latest_frame is not None
            and context.window_handle > 0
            and context.window_handle == self.buff_focus_gate.hwnd == evidence["window_id"]
            and evidence["potion_keys"] == _potion_keys()
            and evidence["profile"] == config.get("active_profile", "")
            and evidence["observed_map"] == evidence["approved_map"] == context.minimap_map_id
            and evidence["map_ready"]
            and not context.minimap_is_safe_zone
        )

    def _grinding_focus_ready(self) -> bool:
        return bool(
            not context.focus_input_blocked
            and not context.buff_focus_blocked
            and not context.lie_detector_active
            and self.buff_focus_gate.is_currently_focused()
        )

    def _grinding_can_act(self, evidence: dict) -> bool:
        captured_at = evidence["captured_at"]
        return bool(
            self._is_active and context.is_running and not context.is_paused
            and self._grinding_context_matches(evidence)
            and captured_at is not None
            and 0 <= time.monotonic() - captured_at <= evidence["limits"].movement.observation_max_age
            and self._grinding_focus_ready()
        )

    def _perform_grinding_action(
        self, decision: grinding.Decision, target: DetectionBox | None, evidence: dict
    ) -> None:
        action = decision.action
        hp_key, mp_key = evidence["potion_keys"]
        if action is grinding.Action.POTION:
            key = hp_key if decision.potion is Resource.HP else mp_key
            if key:
                self.input_ctrl.press(key, down_time=0.04)
                if self._local:
                    self._local.potions[decision.potion.value] += 1
            return
        if self._local:
            self._perform_local_action(action, evidence, target)
            return

        walk_budget_ms = None
        if action in (grinding.Action.MOVE, grinding.Action.RECOVER):
            age = time.monotonic() - evidence["captured_at"]
            max_age = evidence["limits"].movement.observation_max_age
            # Leave time for the fresh perception tick and input release.
            walk_budget_ms = min(120.0, (max_age - age) * 1000.0 - 40.0)
            if walk_budget_ms <= 0:
                return

        if action is grinding.Action.RECOVER:
            if config.get("navigation.single_platform_mode", True):
                self.watchdog.recover_once(walk_budget_ms=walk_budget_ms)
            else:
                self.watchdog.recover_once()
            return

        self.navigator.tick_buffs_only()
        if self._input_is_blocked():
            return
        if action is grinding.Action.ATTACK:
            if target is not None and self.navigator.attack_routine_target(target, time.time()):
                logger.info(
                    "Decision trial issued attack: frame=%d player=%s target=%s track=%d "
                    "bbox=%s status=%s confidence=%.3f mob_hp=%s",
                    evidence["sequence"], self.navigator._get_player_screen_anchor(), target.class_name, target.track_id,
                    target.bbox, target.status, target.confidence, target.hp_ratio,
                )
        elif action is grinding.Action.ROUTE_STEP and isinstance(context.routine[context.routine.index], Wait):
            routine = context.routine
            identity = (routine, routine.index)
            if self._routine_wait is None or self._routine_wait[0] != identity:
                self._routine_wait = (identity, time.monotonic() + routine[routine.index].duration)
            if time.monotonic() >= self._routine_wait[1]:
                self._routine_wait = None
                routine.step()
        else:
            self._routine_wait = None
            if action is grinding.Action.MOVE and config.get("navigation.single_platform_mode", True):
                valid_until = evidence["captured_at"] + evidence["limits"].movement.observation_max_age

                def hold_walk(direction: str | None, distance: float) -> None:
                    if direction is None:
                        self._grinding_walk.cancel()
                        return
                    speed = self.navigator.physics.effective_walk_speed_px_per_sec()
                    self._grinding_walk.renew(direction, min(valid_until, time.monotonic() + distance / speed))

                self.navigator._progress_routine(
                    can_advance=lambda: not self._input_is_blocked(), hold_walk=hold_walk,
                )
                return
            self.navigator._progress_routine(
                can_advance=lambda: not self._input_is_blocked(), walk_budget_ms=walk_budget_ms,
            )

    def _observe_local_target(self, patrol, evidence, anchor, mobs):
        now = time.monotonic()
        enabled = (evidence["map_ready"] and not context.is_paused and not context.focus_input_blocked
                   and config.get("vision.detection.enabled", True) and config.get("navigation.enable_dynamic_hunting"))
        patrol.scans += 1
        patrol.visual_frames += int(anchor is not None)
        patrol.seen_frames += int(bool(mobs))
        target = patrol.selector.observe(
            sequence=evidence["sequence"], captured=evidence["captured_at"], now=now, direction=patrol.direction,
            anchor=anchor if enabled else None, mobs=mobs,
            reach=tuple(float(config.get(f"combat.attack_reach_{k}")) for k in ("x", "up", "down")),
        )
        patrol.confirmed_frames += int(target is not None)
        if now - patrol.last_report >= 3:
            patrol.last_report = now
            logger.info("Local sight: anchor=%s dir=%s mobs=%s visual=%d/%d seen=%d confirmed=%d attacks=%d exp=%s",
                        anchor, patrol.direction, [m.center for m in mobs[:8]], patrol.visual_frames, patrol.scans,
                        patrol.seen_frames, patrol.confirmed_frames, patrol.attacks, context.exp_value)
        return target

    def _perform_local_action(self, action: grinding.Action, evidence: dict, target=None) -> None:
        patrol = self._local
        if action is grinding.Action.ADVANCE_WAYPOINT:
            patrol.reached()
            logger.info("Local turn: position=%s next=%s laps=%d attacks=%d exp=%s",
                        context.player_pos, patrol.direction, patrol.laps, patrol.attacks, context.exp_value)
            return
        if action is not grinding.Action.MOVE:
            return
        now = time.monotonic()
        remaining = abs(evidence["waypoint"][0] - evidence["position"][0])
        speed = self.navigator.physics.effective_walk_speed_px_per_sec()
        deadline = evidence["captured_at"] + min(
            evidence["limits"].movement.observation_max_age, remaining / speed
        )
        self._grinding_walk.renew(patrol.direction, deadline)
        if patrol.selector and (target is None or not config.get("vision.detection.enabled", True)
                                or time.monotonic() - evidence["captured_at"] > patrol.selector.settings.max_age_sec):
            return
        # Both strategies keep walking. V0.3 additionally requires a fresh, confirmed mob.
        if (now < deadline and config.get("navigation.enable_dynamic_hunting")
                and patrol.attack_due(now, float(config.get("combat.attack_cooldown_sec")))
                and not self._input_is_blocked()):
            self.input_ctrl.press(config.get("keybindings.attack"))
            patrol.last_attack = now
            patrol.attacks += 1
            logger.info("Local primary command: frame=%d position=%s direction=%s count=%d exp=%s target=%s score=%s",
                        evidence["sequence"], context.player_pos, patrol.direction, patrol.attacks, context.exp_value,
                        target.bbox if target else None, round(target.confidence, 3) if target else None)

    def _report_stock_depleted(self, resource: Resource) -> None:
        logger.warning("%s potion stock depleted", resource.name)
        event_bus.publish(PotionStockDepletedEvent(resource=resource.value))

    def _log_confirmed_stock(self, evidence: dict, stock: dict[str, int | None]) -> None:
        for resource, key in zip(Resource, evidence["potion_keys"]):
            count = stock[resource.value]
            identity = (evidence["profile"], evidence["window_id"], resource, key)
            if count is None or self._logged_stock.get(identity) == count:
                continue
            self._logged_stock[identity] = count
            logger.info(
                "Decision trial stock: %s key=%s count=%d hud_hp_mp=%s",
                resource.name, key, count, evidence["health"],
            )

    def _tick_grinding_trial(self, tick_start: float, period: float) -> None:
        frame = context.latest_frame if context.is_capturing else None
        seq = context.latest_frame_seq
        if frame is not None and self.lie_detector_guard.check_and_handle(frame):
            self._grinding_execution.interrupt()
            self._grinding_frame = None
            return
        if frame is not None and self._should_run_perception(tick_start, seq, period):
            self._update_perception(frame, run_full_analysis=True, frame_seq=seq)

        sample = self._grinding_frame
        if sample is None:
            return
        analysis, evidence, target = sample
        scene = {**evidence, "map_ready": self._grinding_context_matches(evidence)}
        scene["blocked"] = not context.is_paused and not self._grinding_focus_ready()
        decision, telemetry = self._grinding_decisions.step(
            now=time.monotonic(),
            **scene,
            requested=grinding.Session.PAUSED if context.is_paused else grinding.Session.RUNNING,
        )
        if self._local:
            analysis = {**analysis, **self._local.telemetry(context.exp_value)}
        context.set_decision_analysis({**analysis, "grinding_trial": telemetry})
        if scene["map_ready"] and telemetry["inventory"] is not None:
            self._log_confirmed_stock(evidence, telemetry["inventory"])
        if decision.reason == "recovery_limit_reached" and not context.is_paused:
            self._set_paused(True)
        reason = decision.reason
        if self._local:
            if reason == "battle_map_unconfirmed":
                reason = self._local.reason
            elif decision.action is grinding.Action.MOVE:
                reason = self._local.direction
        outcome = (telemetry["map_id"], telemetry["waypoint"], decision.action, reason, decision.potion)
        if outcome != self._grinding_log_state:
            self._grinding_log_state = outcome
            logger.info(
                "Decision trial: map=%s waypoint=%s action=%s reason=%s potion=%s",
                telemetry["map_id"], telemetry["waypoint"], decision.action.value,
                reason, telemetry["potion"],
            )
            if self._local:
                logger.info("Local patrol: %s position=%s platform=%s span=%s HP=%s MP=%s exp=%s",
                            reason, context.player_pos, context.current_platform_bounds, self._local.bounds,
                            context.hp_percent, context.mp_percent, context.exp_value)
        dispatched = self._grinding_execution.dispatch(
            decision,
            evidence["sequence"],
            allowed=lambda: self._grinding_can_act(evidence),
            perform=lambda chosen: self._perform_grinding_action(chosen, target, evidence),
            alert=self._report_stock_depleted,
        )
        route = evidence["route"]
        if dispatched and decision.action is grinding.Action.ADVANCE_WAYPOINT and route is context.routine:
            previous = evidence["waypoint_index"]
            if route.index != previous:
                logger.info("Decision trial reached waypoint %d at minimap position %s", previous + 1, evidence["position"])

    def _main_loop(self) -> None:
        try:
            self._run_main_loop()
        except Exception:
            mode = "Decision trial" if self._grinding_trial else "Engine"
            logger.exception("%s stopped after an execution error", mode)
            self._shutdown_subsystems(
                status_text=f"{mode} stopped (execution error)",
                keep_capture=bool(self._capture_requested),
            )

    def _run_platform(self, session: PlatformSession) -> None:
        def guard():
            focus = self.focus_guard
            if (not self._is_active or self._platform is not session or not context.is_running
                    or not context.is_capturing or not focus or focus.is_terminated()):
                return "stopped"
            if context.lie_detector_active:
                return "human_required"
            if self._manual_paused or focus.is_paused() or context.is_paused:
                return "paused"
            if (focus.is_input_blocked() or context.focus_input_blocked
                    or not self.buff_focus_gate.is_currently_focused()):
                return "focus"
            if session.changed():
                return "settings_changed"
            return None

        waiting_since = time.monotonic()
        while self._is_active and self._platform is session:
            if not self._sync_focus_guard_state():
                return
            if time.monotonic() >= session.deadline:
                reason = "runtime_limit"
            elif context.is_paused:
                waiting_since = time.monotonic()
                time.sleep(.025)
                continue
            elif guard() == "focus" and time.monotonic()-waiting_since < session.timeout:
                time.sleep(.025)
                continue
            else:
                try:
                    reason = session.run(guard)
                except (ValueError, RuntimeError) as exc:
                    logger.exception("Single-platform stopped")
                    reason = str(exc)
            if reason == "paused":
                waiting_since = time.monotonic()
                continue
            if reason == "human_required" and not context.lie_detector_active:
                self.lie_detector_guard.trigger_alarm(source=PLATFORM_MODE)
            if self._is_active and self._platform is session:
                logger.info("Single-platform stopped: %s", reason)
                self._shutdown_subsystems(status_text=f"Single-platform: {reason}",
                                          keep_capture=not context.lie_detector_active)
            return

    def _run_main_loop(self) -> None:
        """Master loop synchronizing captureless tasks, perception, navigation, combat, and safety."""
        if self._platform:
            self._run_platform(self._platform)
            return
        while self._is_active and context.is_running:
            tick_start = time.perf_counter()

            # 0. Sync FocusGuard safety state & continuous target-focus buff gate before reading/acting
            if not self._sync_focus_guard_state():
                break
            self._update_buff_focus_gate()

            # 1. Session runtime ceiling always applies (with or without capture)
            if self.session_mgr.check_runtime_limit():
                status = "Decision trial stopped (runtime limit)" if self._grinding_trial else "Stopped (runtime limit)"
                self._shutdown_subsystems(status_text=status, keep_capture=bool(self._capture_requested))
                break

            period = self._get_perception_period()
            loop_step = min(0.025, period)

            if self._grinding_trial:
                self._tick_grinding_trial(tick_start, period)
                sleep_time = loop_step - (time.perf_counter() - tick_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                continue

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
