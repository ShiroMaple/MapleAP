"""
Master Application Window for MSAP desktop interface.
"""

from __future__ import annotations
import glob
import logging
import os
import sys
from src.combat import save_job_attack_reach
from src.core.config import config
from src.core.context import context
from src.core.event_bus import BotStatusChangedEvent, PotionStockDepletedEvent, event_bus
from src.core.i18n import tr, LanguageChangedEvent
from src.core.paths import resolve_resource_dirs, resolve_resource_path
from src.engine import engine
from src.gui.buff_editor import BuffScheduleEditor
from src.gui.debug_canvas import DebugCanvas
from src.gui.feature_toggles import FeatureTogglePanel, is_single_platform_combat_available
from src.gui.hotkey_button import HotkeyButton, format_hotkey_badge, qt_key_to_canonical_name
from src.gui.job_panel import JobAttributePanel
from src.gui.log_panel import LogDebugWidget
from src.gui.perception_supply_panel import PerceptionSupplyPanel
from src.gui.qt_compat import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QIcon,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QTimer,
    Qt,
    QVBoxLayout,
    Signal,
    QWidget,
)
from src.gui.routine_editor import RoutineEditor
from src.gui.settings_widget import SettingsWidget
from src.version import __version__

logger = logging.getLogger("MSAP.GUI")


class MainWindow(QMainWindow):
    """Main desktop control console for MSAP."""

    profile_changed = Signal(str)
    potion_stock_depleted = Signal(str)
    bot_status_changed = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.resize(1120, 780)
        icon_path = resolve_resource_path("resources/icons/MSAP.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self._hotkey_prev_down = {"capture": False, "run": False}
        self._last_patrol_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        self._init_ui()
        self.retranslate_ui()
        self._setup_timer()

        # Signals queue inventory alerts from the engine thread to the UI thread.
        self.potion_stock_depleted.connect(self._show_potion_stock_alert)
        self._stock_handler = lambda event: self.potion_stock_depleted.emit(event.resource)
        self.bot_status_changed.connect(self._on_bot_status_changed)
        self._status_handler = self.bot_status_changed.emit
        self._lang_handler = self._on_language_changed
        event_bus.subscribe(PotionStockDepletedEvent, self._stock_handler)
        event_bus.subscribe(BotStatusChangedEvent, self._status_handler)
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

    def _on_language_changed(self, _event) -> None:
        try:
            self.retranslate_ui()
        except RuntimeError:
            event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def _init_ui(self) -> None:
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 1. Top Control Ribbon (defaults to non-capturing and non-running)
        ctrl_ribbon = QHBoxLayout()

        self.btn_capture = QPushButton()
        self.btn_capture.setFixedHeight(36)
        self.btn_capture.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_capture.clicked.connect(self._toggle_capture)
        ctrl_ribbon.addWidget(self.btn_capture)

        self.btn_run_pause = QPushButton()
        self.btn_run_pause.setFixedHeight(36)
        self.btn_run_pause.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_run_pause.clicked.connect(self._toggle_run_pause)
        ctrl_ribbon.addWidget(self.btn_run_pause)

        self.btn_takeover = QPushButton()
        self.btn_takeover.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_takeover.setFixedHeight(36)
        self.btn_takeover.setStyleSheet(
            "background-color: #b71c1c; color: white; font-weight: bold; font-size: 13px; padding: 0 12px;"
        )
        self.btn_takeover.clicked.connect(self._toggle_takeover)
        ctrl_ribbon.addWidget(self.btn_takeover)

        # Profile selector
        self.lbl_profile = QLabel()
        ctrl_ribbon.addWidget(self.lbl_profile)
        self.combo_profile = QComboBox()
        self.combo_profile.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._populate_profiles()
        self.combo_profile.currentIndexChanged.connect(self._on_profile_changed)
        ctrl_ribbon.addWidget(self.combo_profile)

        # Routine selector
        self.lbl_routine = QLabel()
        ctrl_ribbon.addWidget(self.lbl_routine)
        self.combo_routine = QComboBox()
        self.combo_routine.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._populate_routines()
        self.combo_routine.currentIndexChanged.connect(self._on_routine_changed)
        ctrl_ribbon.addWidget(self.combo_routine)
        self.lbl_local = QLabel()
        ctrl_ribbon.addWidget(self.lbl_local)

        ctrl_ribbon.addStretch()
        main_layout.addLayout(ctrl_ribbon)
        self.lbl_takeover = QLabel()
        self.lbl_takeover.setWordWrap(True)
        main_layout.addWidget(self.lbl_takeover)
        self.lbl_single_platform_hint = QLabel()
        self.lbl_single_platform_hint.setWordWrap(True)
        self.lbl_single_platform_hint.setStyleSheet(
            "background-color: #1e3a5f; color: #e5f0ff; border: 1px solid #3b82f6; "
            "border-radius: 4px; font-size: 12px; padding: 4px 8px;"
        )
        self.lbl_single_platform_hint.setVisible(False)
        main_layout.addWidget(self.lbl_single_platform_hint)
        self._warning_timer = QTimer(self)
        self._warning_timer.setInterval(3000)
        self._warning_timer.timeout.connect(self._notify_takeover)
        self._warning_shown = False

        # 2. Main Tabbed Workspace
        self.tabs = QTabWidget()
        self.btn_samples = QPushButton()
        self.btn_samples.clicked.connect(self._open_samples)
        self.tabs.setCornerWidget(self.btn_samples)
        self._reviewing = False

        # Tab 1: Left Perception & Supply Sidebar + Right Live Perception Canvas
        perception_tab = QWidget(self)
        perception_layout = QHBoxLayout(perception_tab)
        perception_layout.setContentsMargins(4, 4, 4, 4)
        perception_layout.setSpacing(8)

        self.perception_panel = PerceptionSupplyPanel(perception_tab, engine_ref=engine)
        self.perception_panel.toggle_changed.connect(self._on_feature_toggle_changed)
        self.perception_panel.hotkey_changed.connect(self._on_feature_hotkey_changed)
        self.perception_panel.potion_threshold_changed.connect(self._on_potion_threshold_changed)
        self.perception_panel.yolo_threshold_changed.connect(self._on_yolo_threshold_changed)
        self.perception_panel.perception_fps_changed.connect(self._on_perception_fps_changed)
        self.perception_panel.reidentify_requested.connect(self._on_nameplate_reidentify_requested)
        self.perception_panel.safe_zone_toggled.connect(self._on_map_safe_zone_toggled)
        self.perception_panel.map_rescan_requested.connect(self._on_map_rescan_requested)
        perception_layout.addWidget(self.perception_panel)

        self.canvas = DebugCanvas(perception_tab)
        perception_layout.addWidget(self.canvas, 1)
        self.tabs.addTab(perception_tab, "")

        # Tab 2: Routine Editor
        self.routine_editor = RoutineEditor()
        self.routine_editor.status_message.connect(lambda msg: self.status_bar.showMessage(msg, 4000))
        self.routine_editor.log_message.connect(self._log)
        self.tabs.addTab(self.routine_editor, "")

        # Tab 3: Timed Buff Planner
        self.buff_editor = BuffScheduleEditor(self, engine_ref=engine)
        self.buff_editor.entries_changed.connect(self._on_buff_entries_changed)
        self.buff_editor.status_message.connect(lambda msg: self.status_bar.showMessage(msg, 4000))
        self.buff_editor.log_message.connect(self._log)
        self.tabs.addTab(self.buff_editor, "")

        # Tab 4: Settings
        self.settings_widget = SettingsWidget()
        self.settings_widget.settings_saved.connect(lambda msg: self._on_settings_feedback(msg))
        self.settings_widget.settings_reloaded.connect(lambda msg: self._on_settings_feedback(msg))
        self.tabs.addTab(self.settings_widget, "")

        # Tab 5: System Event Log & Debug Analysis
        self.log_panel = LogDebugWidget(self)
        self.log_view = self.log_panel.log_view
        self.log_panel.debug_mode_changed.connect(self._on_debug_mode_changed)
        self.log_panel.cleared.connect(lambda: self.status_bar.showMessage(tr("logs_ui.cleared_msg"), 3000))
        self.tabs.addTab(self.log_panel, "")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        main_layout.addWidget(self.tabs, 1)

        # 3. Collapsible Bottom Areas (Upper Row: Navigation/Combat | Safety; Lower Row: Dedicated Job Block)
        self.feature_panel = FeatureTogglePanel(self)
        self.feature_panel.toggle_changed.connect(self._on_feature_toggle_changed)
        self.feature_panel.hotkey_changed.connect(self._on_feature_hotkey_changed)
        self.feature_panel.patrol_mode_changed.connect(self._on_patrol_mode_changed)
        self.feature_panel.defaults_restored.connect(self._on_feature_defaults_restored)
        main_layout.addWidget(self.feature_panel)

        self.job_panel = JobAttributePanel(self, engine_ref=engine)
        self.job_panel.populate_jobs(load_selected=True)
        self.job_panel.job_changed.connect(self._on_job_changed)
        self.job_panel.reach_changed.connect(self._on_job_reach_or_stats_changed)
        self.job_panel.stats_changed.connect(self._on_job_reach_or_stats_changed)
        self.job_panel.feature_changed.connect(self._on_job_feature_changed)
        self.job_panel.drag_edit_toggled.connect(self._on_drag_reach_toggled)
        self.job_panel.feedback_message.connect(self._on_job_panel_feedback)
        self.canvas.reach_edited.connect(self.job_panel.sync_reach_from_canvas)
        self.canvas.reach_edit_committed.connect(self._on_canvas_reach_committed)
        main_layout.addWidget(self.job_panel)

        # 4. Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        self.lbl_fps = QLabel("FPS: 0.0")
        self.lbl_pos = QLabel("Pos: (0.0, 0.0)")
        self.lbl_health = QLabel("HP: 100% | MP: 100%")
        self.lbl_mobs = QLabel("Mobs: 0")

        self.status_bar.addPermanentWidget(self.lbl_fps)
        self.status_bar.addPermanentWidget(self.lbl_pos)
        self.status_bar.addPermanentWidget(self.lbl_health)
        self.status_bar.addPermanentWidget(self.lbl_mobs)
        self.status_bar.showMessage(tr("status.ready"))

    def _sync_action_buttons(self) -> None:
        """Synchronize top control ribbon Capture & Run/Pause buttons with live state and hotkeys."""
        mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        local = mode == "local"
        single_platform = mode == "single_platform"
        self._sync_takeover(local or single_platform)
        self.lbl_routine.setVisible(not local and not single_platform)
        self.combo_routine.setVisible(not local and not single_platform)
        self.lbl_local.setVisible(local and not context.lie_detector_active)
        if hasattr(self, "lbl_single_platform_hint"):
            self.lbl_single_platform_hint.setVisible(single_platform)
            if single_platform:
                self.lbl_single_platform_hint.setText(tr("toggles.mode_single_platform_tip"))
        if local:
            info = context.get_decision_analysis()
            state = info.get("state") if info.get("patrol_mode") == "local" else "idle"
            gain = info.get("exp_gain")
            self.lbl_local.setText(tr(f"status.local_{state}", laps=info.get("laps", 0),
                                      attacks=info.get("attacks", 0), gain="—" if gain is None else f"+{gain}"))
        cap_key = str(config.get("keybindings.capture_toggle", "f11") or "").strip().lower()
        run_key = str(config.get("keybindings.start_stop", "insert") or "").strip().lower()

        base_cap = tr("buttons.stop_capture") if context.is_capturing else tr("buttons.capture")
        cap_txt = f"{base_cap} [{format_hotkey_badge(cap_key)}]" if cap_key else base_cap
        cap_bg = "#b71c1c" if context.is_capturing else "#1565c0"
        cap_style = f"background-color: {cap_bg}; color: white; font-weight: bold; font-size: 13px; border-radius: 4px; padding: 0 12px;"
        if self.btn_capture.text() != cap_txt:
            self.btn_capture.setText(cap_txt)
        if self.btn_capture.styleSheet() != cap_style:
            self.btn_capture.setStyleSheet(cap_style)

        is_actively_running = context.is_running and not context.is_paused
        base_run = tr("buttons.pause_run") if is_actively_running else tr("buttons.run")
        run_txt = f"{base_run} [{format_hotkey_badge(run_key)}]" if run_key else base_run
        run_bg = "#ef6c00" if is_actively_running else "#2e7d32"
        run_style = f"background-color: {run_bg}; color: white; font-weight: bold; font-size: 13px; border-radius: 4px; padding: 0 14px;"
        if self.btn_run_pause.text() != run_txt:
            self.btn_run_pause.setText(run_txt)
        if self.btn_run_pause.styleSheet() != run_style:
            self.btn_run_pause.setStyleSheet(run_style)

    def keyPressEvent(self, event) -> None:
        # A key delivered directly to the Qt window need not update global key
        # state. It may stop the run, but must never acknowledge the warning.
        key = str(config.get("safety.focus_guard.terminate_hotkey", "") or "").strip().lower()
        if (key and context.is_running and config.get("navigation.patrol_mode") in ("local", "single_platform")
                and qt_key_to_canonical_name(event.key(), event.text()) == key):
            engine.request_takeover()
            event.accept()
            return
        super().keyPressEvent(event)

    def _toggle_takeover(self) -> None:
        if context.lie_detector_active:
            engine.acknowledge_takeover()
        else:
            engine.request_takeover()
        self._sync_action_buttons()

    def _notify_takeover(self) -> None:
        if not context.lie_detector_active:
            self._warning_timer.stop()
            return
        QApplication.alert(self, 2500)
        if config.get("safety.lie_detector.alert_sound", True):
            QApplication.beep()

    def _sync_takeover(self, local: bool) -> None:
        locked = context.lie_detector_active
        self.btn_run_pause.setEnabled(not locked)
        self.btn_capture.setEnabled(not locked)
        self.btn_takeover.setVisible(locked or (local and context.is_running))
        self.btn_takeover.setEnabled(not locked or not context.is_running)
        self.lbl_takeover.setVisible(locked or local)
        if locked:
            source = engine.lie_detector_guard.source
            state = {"manual": "manual", "scan_error": "failed"}.get(source, "warning")
            self.btn_takeover.setText(tr("status.takeover_ack"))
            if not self._warning_shown and source != "manual":
                self._notify_takeover()
                self._warning_timer.start()
        else:
            self._warning_timer.stop()
            if not local:
                self._warning_shown = False
                return
            state = "experimental" if config.get("safety.lie_detector.enabled", True) else "disabled"
            key = str(config.get("safety.focus_guard.terminate_hotkey", "") or "")
            suffix = f" [{format_hotkey_badge(key)}]" if key and engine.focus_guard else ""
            self.btn_takeover.setText(tr("status.takeover_stop") + suffix)
        self._warning_shown = locked
        self.lbl_takeover.setText(tr(f"status.takeover_{state}"))
        color = "#b71c1c" if locked else "#75430b"
        style = f"background-color: {color}; color: white; font-size: 13px; padding: 5px 8px;"
        if self.lbl_takeover.styleSheet() != style:
            self.lbl_takeover.setStyleSheet(style)

    def retranslate_ui(self) -> None:
        """Update window and controls text on language change."""
        self.setWindowTitle(f"{tr('app.title')}   ·   V{__version__}")
        self._sync_action_buttons()

        if not context.is_running:
            self.status_bar.showMessage(tr("status.capturing") if context.is_capturing else tr("status.ready"))
        elif not context.is_paused and (context.focus_input_blocked or context.buff_focus_blocked):
            self.status_bar.showMessage(self._format_running_focus_status())
        elif not context.is_paused and not context.is_capturing:
            self.status_bar.showMessage(tr("status.running_no_capture"))

        self.lbl_profile.setText(tr("labels.profile"))
        self.lbl_routine.setText(tr("labels.routine"))

        self.btn_samples.setText(tr("mob_studio.title"))
        self.tabs.setTabText(0, tr("tabs.perception"))
        self.tabs.setTabText(1, tr("tabs.routine"))
        self.tabs.setTabText(2, tr("tabs.buffs"))
        self.tabs.setTabText(3, tr("tabs.settings"))
        self.tabs.setTabText(4, tr("tabs.logs"))
        if hasattr(self, "perception_panel"):
            self.perception_panel.retranslate_ui()
        if hasattr(self, "buff_editor"):
            self.buff_editor.retranslate_ui()
        if hasattr(self, "log_panel"):
            self.log_panel.retranslate_ui()
        if hasattr(self, "feature_panel"):
            self.feature_panel.retranslate_ui()
        if hasattr(self, "job_panel"):
            self.job_panel.retranslate_ui()

    def _setup_timer(self) -> None:
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._on_ui_tick)
        self.ui_timer.start(33)  # ~30 Hz UI refresh

    def _populate_profiles(self) -> None:
        self.combo_profile.blockSignals(True)
        self.combo_profile.clear()
        profiles = config.list_profiles()
        active = config.get("active_profile", "")

        for p in profiles:
            self.combo_profile.addItem(config.get_profile_label(p), p)

        idx = self.combo_profile.findData(active)
        if idx >= 0:
            self.combo_profile.setCurrentIndex(idx)
        self.combo_profile.blockSignals(False)

    def _on_profile_changed(self) -> None:
        if context.lie_detector_active:
            self.sync_profile_combo()
            return
        p = self.combo_profile.currentData()
        if p and p != config.get("active_profile"):
            prev_mode = self._last_patrol_mode
            success = config.switch_profile(p, persist=True)
            if success:
                new_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
                if context.is_running and (
                    (prev_mode != new_mode and "single_platform" in (prev_mode, new_mode))
                    or (new_mode == "single_platform" and not is_single_platform_combat_available())
                ):
                    engine.stop()
                self._last_patrol_mode = new_mode
                self._log(f"[Profile] 已切换目标配置为 '{p}'")
                self.settings_widget.populate_tree()
                if hasattr(self.settings_widget, "sync_profile_combo"):
                    self.settings_widget.sync_profile_combo()
                self.sync_feature_toggles()
                if hasattr(engine, "minimap_tracker") and engine.minimap_tracker:
                    engine.minimap_tracker.reload_templates()
                if hasattr(engine, "player_tracker") and engine.player_tracker:
                    engine.player_tracker.reset(keep_hud_name=False)
                if hasattr(engine, "navigator") and engine.navigator:
                    engine.navigator.reset_patrol_state()
                if hasattr(engine, "detector") and engine.detector:
                    engine.detector.reset_tracks()
                if hasattr(engine, "capturer") and engine.capturer:
                    engine.capturer.target_title = config.get("window.title", "")
                    engine.capturer.target_process = config.get("window.process", "")

    def sync_feature_toggles(self) -> None:
        """Synchronize bottom quick-toggle checkboxes, perception panel, job panel, buff planner, and engine gates."""
        self.profile_changed.emit(config.get("active_profile"))
        self._last_patrol_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        if hasattr(self, "perception_panel"):
            self.perception_panel.refresh_from_config()
        if hasattr(self, "feature_panel"):
            self.feature_panel.refresh_from_config()
        if hasattr(self, "job_panel"):
            self.job_panel.refresh_from_state()
        if hasattr(self, "buff_editor"):
            self.buff_editor.reload_from_config()
        self._sync_action_buttons()
        engine.sync_runtime_toggles()

    def _on_feature_toggle_changed(self, key_path: str, enabled: bool) -> None:
        engine.sync_runtime_toggles()
        self.settings_widget.populate_tree()
        if hasattr(self, "buff_editor"):
            self.buff_editor.refresh_live_status()
        msg = f"[Toggle] {key_path} -> {'ON' if enabled else 'OFF'}"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_buff_entries_changed(self) -> None:
        engine.sync_runtime_toggles()
        self.settings_widget.populate_tree()

    def _on_tab_changed(self, _index: int) -> None:
        if hasattr(self, "buff_editor") and self.tabs.currentWidget() is self.buff_editor:
            self.buff_editor.refresh_live_status()

    def _on_patrol_mode_changed(self, mode: str) -> None:
        prev_mode = self._last_patrol_mode
        normalized_mode = str(mode or "generic").strip().lower()
        self._last_patrol_mode = normalized_mode
        if context.is_running and prev_mode != normalized_mode and "single_platform" in (prev_mode, normalized_mode):
            engine.stop()
        if normalized_mode == "routine" and not context.routine and self.combo_routine.currentData():
            self._on_routine_changed()
        if hasattr(engine, "navigator") and engine.navigator:
            engine.navigator.reset_patrol_state()
        self.settings_widget.populate_tree()
        self._sync_action_buttons()
        msg = f"[PatrolMode] -> {normalized_mode}"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_nameplate_reidentify_requested(self, manual_name: str) -> None:
        msg = (
            f"[Nameplate] Re-lock using manual IGN '{manual_name}'"
            if manual_name
            else "[Nameplate] Triggered fresh one-shot IGN scan"
        )
        self._log(msg)
        self.status_bar.showMessage(msg, 3500)

    def _on_debug_mode_changed(self, enabled: bool) -> None:
        if hasattr(self, "canvas"):
            self.canvas.set_debug_overlay(enabled)
        msg = f"[DebugMode] -> {'ON' if enabled else 'OFF'}"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_feature_hotkey_changed(self, key_path: str, key_name: str) -> None:
        self.settings_widget.populate_tree()
        msg = f"[Hotkey] {key_path} -> {key_name}"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_potion_threshold_changed(self, key_path: str, val: float) -> None:
        self.settings_widget.populate_tree()
        pct = int(round(val * 100.0)) if val <= 1.0 else int(round(val))
        msg = f"[Supply] {key_path} -> {pct}%"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_yolo_threshold_changed(self, val: float) -> None:
        self.settings_widget.populate_tree()
        msg = f"[YOLO] confidence_threshold -> {val:.2f}"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_perception_fps_changed(self, fps: int) -> None:
        self.settings_widget.populate_tree()
        msg = f"[Perception] perception_fps_limit -> {int(fps)} FPS"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_map_safe_zone_toggled(self, is_safe: bool) -> None:
        if not context.minimap_map_id:
            msg = tr("perception_panel.safe_zone_need_map_msg")
        else:
            msg = tr("perception_panel.safe_zone_changed_msg", map_id=context.minimap_map_id, state=str(bool(is_safe)))
        self._log(msg)
        self.status_bar.showMessage(msg, 3500)
        self.canvas.update()

    def _on_map_rescan_requested(self) -> None:
        msg = tr("perception_panel.rescan_map_msg", map_id=context.minimap_map_id or "--")
        self._log(msg)
        self.status_bar.showMessage(msg, 3500)
        self.canvas.update()

    def _on_feature_defaults_restored(self) -> None:
        prev_mode = self._last_patrol_mode
        cur_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        self._last_patrol_mode = cur_mode
        if context.is_running and prev_mode != cur_mode and "single_platform" in (prev_mode, cur_mode):
            engine.stop()
        if hasattr(self, "perception_panel"):
            self.perception_panel.refresh_from_config()
        if hasattr(self, "buff_editor"):
            self.buff_editor.refresh_live_status()
        engine.sync_runtime_toggles()
        self.settings_widget.populate_tree()
        self._sync_action_buttons()
        msg = tr("toggles.reset_msg")
        self._log(f"[Toggle] {msg}")
        self.status_bar.showMessage(msg, 3000)

    def sync_profile_combo(self) -> None:
        """Sync top ribbon combo if profile changed externally."""
        self.combo_profile.blockSignals(True)
        active = config.get("active_profile", "")
        idx = self.combo_profile.findData(active)
        if idx >= 0:
            self.combo_profile.setCurrentIndex(idx)
        self.combo_profile.blockSignals(False)

    def _populate_routines(self) -> None:
        self.combo_routine.clear()
        seen_names = set()
        for rdir in resolve_resource_dirs("resources/routines"):
            for f in sorted(glob.glob(os.path.join(rdir, "*.csv"))):
                name = os.path.splitext(os.path.basename(f))[0]
                if name in seen_names:
                    continue
                seen_names.add(name)
                self.combo_routine.addItem(name, f)
        if self.combo_routine.count() > 0 and config.get("navigation.patrol_mode") not in ("local", "single_platform"):
            engine.load_routine(self.combo_routine.currentData())

    def _on_job_changed(self, job: str) -> None:
        self.canvas.update()
        self.settings_widget.populate_tree()
        msg = tr("status.loaded_job", job=job)
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_job_reach_or_stats_changed(self) -> None:
        self.canvas.update()
        self.settings_widget.populate_tree()

    def _on_job_feature_changed(self, feature_key: str, enabled: bool) -> None:
        engine.sync_runtime_toggles()
        self.settings_widget.populate_tree()
        msg = f"[JobFeature] {feature_key} -> {'ON' if enabled else 'OFF'}"
        self._log(msg)
        self.status_bar.showMessage(msg, 3000)

    def _on_drag_reach_toggled(self, enabled: bool) -> None:
        if enabled:
            self.tabs.setCurrentIndex(0)
        self.canvas.update()

    def _on_job_panel_feedback(self, msg: str) -> None:
        self._log(f"[Job] {msg}")
        self.status_bar.showMessage(msg, 4500)

    def _on_canvas_reach_committed(self, reach_x: float, reach_up: float, reach_down: float) -> None:
        job_id = str(context.active_job or "beginner")
        save_job_attack_reach(job_id, reach_x, reach_up, reach_down, persist=True)
        self.job_panel.sync_reach_from_canvas(reach_x, reach_up, reach_down)
        self.settings_widget.populate_tree()
        msg = f"[Reach] ({job_id}) X={int(reach_x)}px, Up={int(reach_up)}px, Down={int(reach_down)}px"
        self._log(msg)
        self.status_bar.showMessage(msg, 3500)

    def _on_routine_changed(self) -> None:
        path = self.combo_routine.currentData()
        if path:
            engine.load_routine(path)
            self.routine_editor.on_routine_reloaded()
            self._log(tr("status.loaded_routine", name=os.path.basename(path)))

    def _on_settings_feedback(self, msg: str) -> None:
        self.sync_feature_toggles()
        self._log(f"[Settings] {msg}")
        self.status_bar.showMessage(msg, 4000)

    def _is_hotkey_recording(self) -> bool:
        """True if user is actively recording a hotkey badge or editing text input."""
        fw = QApplication.focusWidget()
        if fw is not None:
            if getattr(fw, "is_recording", False):
                return True
            if isinstance(fw, QLineEdit):
                return True
        for hk in self.findChildren(HotkeyButton):
            if hk.is_recording:
                return True
        return False

    def _poll_global_hotkeys(self, vk_pressed_fn=None, focus_checker=None) -> None:
        """Poll configured Capture, Run/Pause, and game-focused Buff Trigger hotkeys on rising edge."""
        if self._reviewing or self._is_hotkey_recording():
            self._hotkey_prev_down["capture"] = False
            self._hotkey_prev_down["run"] = False
            if hasattr(self, "buff_editor"):
                self.buff_editor.poll_trigger_hotkey(suppressed=True)
            return

        if vk_pressed_fn is None:
            if sys.platform != "win32":
                return
            from src.input.windows import is_vk_pressed, key_name_to_vk
            check_vk = is_vk_pressed
            to_vk = key_name_to_vk
        else:
            from src.input.windows import key_name_to_vk
            check_vk = vk_pressed_fn
            to_vk = key_name_to_vk

        cap_key = str(config.get("keybindings.capture_toggle", "f11") or "").strip().lower()
        cap_vk = int(to_vk(cap_key) or 0) if cap_key else 0
        cap_down = bool(cap_vk > 0 and check_vk(cap_vk))
        if cap_down and not self._hotkey_prev_down["capture"]:
            self._toggle_capture()
        self._hotkey_prev_down["capture"] = cap_down

        run_key = str(config.get("keybindings.start_stop", "insert") or "").strip().lower()
        guard_active = (
            context.is_running
            and engine.focus_guard is not None
            and bool(config.get("safety.focus_guard.enabled", True))
        )
        guard_pause_key = str(config.get("safety.focus_guard.pause_hotkey", "f9") or "").strip().lower()
        if guard_active and run_key and run_key == guard_pause_key:
            self._hotkey_prev_down["run"] = False
            return

        run_vk = int(to_vk(run_key) or 0) if run_key else 0
        run_down = bool(run_vk > 0 and check_vk(run_vk))
        if run_down and not self._hotkey_prev_down["run"]:
            self._toggle_run_pause()
        self._hotkey_prev_down["run"] = run_down

        if hasattr(self, "buff_editor"):
            rc = getattr(getattr(self, "routine_editor", None), "rope_calibrator", None)
            rope_cal_visible = bool(rc is not None and rc.isVisible())
            self.buff_editor.poll_trigger_hotkey(
                vk_pressed_fn=vk_pressed_fn,
                focus_checker=focus_checker,
                suppressed=rope_cal_visible,
            )

    def _open_samples(self) -> None:
        if context.is_running or context.lie_detector_active:
            self.status_bar.showMessage(tr("mob_studio.blocked"), 5000)
            return
        from src.gui.mob_studio import MobStudio
        studio = MobStudio(self)
        self._reviewing = True
        try:
            studio.exec()
        finally:
            self._reviewing = False
            studio.deleteLater()

    def _toggle_capture(self) -> None:
        engine.toggle_capture()
        self._sync_action_buttons()

    def _toggle_run_pause(self) -> None:
        engine.toggle_run_pause()
        self._sync_action_buttons()

    def closeEvent(self, event) -> None:
        if hasattr(self, "ui_timer") and self.ui_timer is not None:
            self.ui_timer.stop()
        event_bus.unsubscribe(PotionStockDepletedEvent, self._stock_handler)
        event_bus.unsubscribe(BotStatusChangedEvent, self._status_handler)
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)
        for attr in (
            "perception_panel",
            "log_panel",
            "feature_panel",
            "job_panel",
            "buff_editor",
            "settings_widget",
            "routine_editor",
        ):
            widget = getattr(self, attr, None)
            if widget is not None and hasattr(widget, "cleanup"):
                widget.cleanup()
        self.routine_editor.close_calibrator()
        engine.stop()
        engine.stop_capture()
        super().closeEvent(event)

    def _format_running_focus_status(self, fallback_detail: str = "") -> str:
        """Compute live status bar message reflecting focus settle countdown / block state."""
        delay_sec = max(0.0, float(config.get("combat.buff_scheduler.focus_delay_ms", 1000.0))) / 1000.0
        reason = getattr(context, "buff_focus_reason", "ready")
        rem = float(getattr(context, "buff_focus_remaining_sec", 0.0) or 0.0)
        if context.focus_input_blocked:
            if reason == "settling":
                return tr("status.running_settling_focus", sec=rem)
            return tr("status.running_focus_blocked")
        buffs_on = bool(config.get("combat.buffs_enabled", True))
        if buffs_on and context.buff_focus_blocked and (
            not context.is_capturing or reason == "settling"
        ):
            if reason == "settling":
                return tr("status.running_settling_focus", sec=rem)
            if reason == "no_target":
                return tr("status.running_waiting_target")
            return tr("status.running_waiting_focus", delay=delay_sec)
        if context.is_capturing and config.get("navigation.patrol_mode") == "local":
            return tr("status.running", detail=tr("toggles.mode_local"))
        if context.is_capturing and config.get("navigation.patrol_mode") == "single_platform":
            return tr("status.running", detail=tr("toggles.mode_single_platform"))
        if context.is_capturing:
            detail = fallback_detail or (context.routine.name if context.routine else "")
            return tr("status.running", detail=detail)
        return tr("status.running_no_capture")

    def _on_bot_status_changed(self, event: BotStatusChangedEvent) -> None:
        self._sync_action_buttons()
        if event.is_running and not context.is_paused:
            self.status_bar.showMessage(self._format_running_focus_status(event.status_text))
        elif event.is_running and context.is_paused:
            self.status_bar.showMessage(f"{tr('status.paused')} - {event.status_text}")
        elif event.status_text == "Single-platform: appearance_alert":
            self.status_bar.showMessage(tr("status.appearance_alert"))
        elif event.is_capturing:
            self.status_bar.showMessage(tr("status.capturing"))
        else:
            self.status_bar.showMessage(tr("status.ready"))

        self._log(f"[Status] {event.status_text}")

    def _show_potion_stock_alert(self, resource: str) -> None:
        message = tr(f"status.{resource}_potions_depleted")
        self.status_bar.showMessage(message, 10000)
        self._log(message)
        if config.get("safety.player_alert.alert_sound", True):
            QApplication.beep()

    def _on_ui_tick(self) -> None:
        self._poll_global_hotkeys()
        self.canvas.update()
        self._sync_action_buttons()
        if context.is_running and not context.is_paused and (
            context.focus_input_blocked or context.buff_focus_blocked
        ):
            msg = self._format_running_focus_status()
            if self.status_bar.currentMessage() != msg:
                self.status_bar.showMessage(msg)
        if hasattr(self, "perception_panel"):
            self.perception_panel.refresh_live_state()
        if hasattr(self, "buff_editor") and self.tabs.currentWidget() is self.buff_editor:
            self.buff_editor.refresh_live_status()
        if hasattr(self, "log_panel"):
            self.log_panel.refresh_debug_views()
        if hasattr(self, "job_panel") and not self.job_panel._block_signals:
            self.job_panel.refresh_live_physics_readout()

        # Update HUD stats
        self.lbl_fps.setText(f"FPS: {context.fps:.1f}")
        px, py = context.player_pos
        self.lbl_pos.setText(f"Pos: ({px:.1f}, {py:.1f})")
        self.lbl_health.setText(f"HP: {context.hp_percent:.0f}% | MP: {context.mp_percent:.0f}%")
        self.lbl_mobs.setText(f"Mobs: {len(context.detected_mobs)}")

    def _log(self, text: str) -> None:
        if hasattr(self, "log_panel"):
            self.log_panel.append_log(text)
        else:
            self.log_view.append(text)
