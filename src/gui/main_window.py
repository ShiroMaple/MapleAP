"""
Master Application Window for MaplePilot desktop interface.
"""

from __future__ import annotations
import glob
import logging
import os
from src.core.context import context
from src.core.event_bus import event_bus, BotStatusChangedEvent
from src.core.i18n import i18n, tr, LanguageChangedEvent
from src.engine import engine
from src.gui.debug_canvas import DebugCanvas
from src.gui.qt_compat import (
    QComboBox,
    QFont,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QTextEdit,
    QTimer,
    QVBoxLayout,
    QWidget,
)
from src.gui.routine_editor import RoutineEditor
from src.gui.settings_widget import SettingsWidget

logger = logging.getLogger("MaplePilot.GUI")


class MainWindow(QMainWindow):
    """Main desktop control console for MaplePilot."""

    def __init__(self) -> None:
        super().__init__()
        self.resize(1100, 720)
        self._init_ui()
        self.retranslate_ui()
        self._setup_timer()

        # Subscribe to status and language events
        event_bus.subscribe(BotStatusChangedEvent, self._on_bot_status_changed)
        event_bus.subscribe(LanguageChangedEvent, lambda _: self.retranslate_ui())

    def _init_ui(self) -> None:
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 1. Top Control Ribbon
        ctrl_ribbon = QHBoxLayout()

        self.btn_start_stop = QPushButton()
        self.btn_start_stop.setFixedHeight(36)
        self.btn_start_stop.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; font-size: 13px; border-radius: 4px;")
        self.btn_start_stop.clicked.connect(self._toggle_start_stop)
        ctrl_ribbon.addWidget(self.btn_start_stop)

        self.btn_pause = QPushButton()
        self.btn_pause.setFixedHeight(36)
        self.btn_pause.clicked.connect(self._toggle_pause)
        ctrl_ribbon.addWidget(self.btn_pause)

        # Job selector
        self.lbl_job = QLabel()
        ctrl_ribbon.addWidget(self.lbl_job)
        self.combo_job = QComboBox()
        self._populate_jobs()
        self.combo_job.currentIndexChanged.connect(self._on_job_changed)
        ctrl_ribbon.addWidget(self.combo_job)

        # Routine selector
        self.lbl_routine = QLabel()
        ctrl_ribbon.addWidget(self.lbl_routine)
        self.combo_routine = QComboBox()
        self._populate_routines()
        self.combo_routine.currentIndexChanged.connect(self._on_routine_changed)
        ctrl_ribbon.addWidget(self.combo_routine)

        ctrl_ribbon.addStretch()
        main_layout.addLayout(ctrl_ribbon)

        # 2. Main Tabbed Workspace
        self.tabs = QTabWidget()

        # Tab 1: Live Perception & CV Canvas
        self.canvas = DebugCanvas()
        self.tabs.addTab(self.canvas, "")

        # Tab 2: Routine Editor
        self.routine_editor = RoutineEditor()
        self.tabs.addTab(self.routine_editor, "")

        # Tab 3: Settings
        self.settings_widget = SettingsWidget()
        self.tabs.addTab(self.settings_widget, "")

        # Tab 4: System Event Log
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setStyleSheet("background-color: #1a1c21; color: #d1d5db; font-family: Consolas, monospace;")
        self.tabs.addTab(self.log_view, "")

        main_layout.addWidget(self.tabs)

    def retranslate_ui(self) -> None:
        """Update window and controls text on language change."""
        self.setWindowTitle(tr("app.title"))

        if context.is_running:
            self.btn_start_stop.setText(tr("buttons.stop"))
        else:
            self.btn_start_stop.setText(tr("buttons.start"))

        if context.is_paused:
            self.btn_pause.setText(tr("buttons.resume"))
        else:
            self.btn_pause.setText(tr("buttons.pause"))

        self.lbl_job.setText(tr("labels.job"))
        self.lbl_routine.setText(tr("labels.routine"))

        self.tabs.setTabText(0, tr("tabs.perception"))
        self.tabs.setTabText(1, tr("tabs.routine"))
        self.tabs.setTabText(2, tr("tabs.settings"))
        self.tabs.setTabText(3, tr("tabs.logs"))

        # 3. Status Bar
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
        self.status_bar.showMessage("Engine Ready")

    def _setup_timer(self) -> None:
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._on_ui_tick)
        self.ui_timer.start(33)  # ~30 Hz UI refresh

    def _populate_jobs(self) -> None:
        self.combo_job.clear()
        files = glob.glob("resources/command_books/*.py")
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            self.combo_job.addItem(name, f)
        if self.combo_job.count() > 0:
            engine.load_job(self.combo_job.currentText())

    def _populate_routines(self) -> None:
        self.combo_routine.clear()
        files = glob.glob("resources/routines/*.csv")
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            self.combo_routine.addItem(name, f)
        if self.combo_routine.count() > 0:
            engine.load_routine(self.combo_routine.currentData())

    def _on_job_changed(self) -> None:
        job = self.combo_job.currentText()
        if job:
            engine.load_job(job)
            self._log(tr("status.loaded_job", job=job))

    def _on_routine_changed(self) -> None:
        path = self.combo_routine.currentData()
        if path:
            engine.load_routine(path)
            self.routine_editor.refresh()
            self._log(tr("status.loaded_routine", name=os.path.basename(path)))

    def _toggle_start_stop(self) -> None:
        if context.is_running:
            engine.stop()
        else:
            engine.start()

    def _toggle_pause(self) -> None:
        engine.pause()
        self.btn_pause.setText(tr("buttons.resume") if context.is_paused else tr("buttons.pause"))

    def _on_bot_status_changed(self, event: BotStatusChangedEvent) -> None:
        if event.is_running:
            self.btn_start_stop.setText(tr("buttons.stop"))
            self.btn_start_stop.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; font-size: 13px; border-radius: 4px;")
            self.status_bar.showMessage(tr("status.running", detail=event.status_text))
        else:
            self.btn_start_stop.setText(tr("buttons.start"))
            self.btn_start_stop.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; font-size: 13px; border-radius: 4px;")
            self.status_bar.showMessage(tr("status.stopped"))

        self._log(f"[Status] {event.status_text}")

    def _on_ui_tick(self) -> None:
        self.canvas.update()

        # Update HUD stats
        self.lbl_fps.setText(f"FPS: {context.fps:.1f}")
        px, py = context.player_pos
        self.lbl_pos.setText(f"Pos: ({px:.1f}, {py:.1f})")
        self.lbl_health.setText(f"HP: {context.hp_percent:.0f}% | MP: {context.mp_percent:.0f}%")
        self.lbl_mobs.setText(f"Mobs: {len(context.detected_mobs)}")

    def _log(self, text: str) -> None:
        self.log_view.append(text)
