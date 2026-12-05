"""
Interactive Routine pathway and action component editor.
"""

from __future__ import annotations
from typing import Optional
from src.core.context import context
from src.core.event_bus import event_bus
from src.core.i18n import tr, LanguageChangedEvent
from src.core.paths import resolve_resource_dirs, resolve_writable_path
from src.gui.qt_compat import (
    QColor,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    Qt,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    Signal,
)
from src.navigation.components import Jump, Label, Point, Setting, Wait
from src.navigation.routine import Routine


class RoutineEditor(QWidget):
    """Visual sequence editor for inspecting, authoring routines, and calibrating map ropes."""

    status_message = Signal(str)
    log_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rope_calibrator = None
        self._init_ui()
        self.retranslate_ui()
        self._lang_handler = self._on_external_language_change
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

    def _on_external_language_change(self, _event) -> None:
        try:
            self.retranslate_ui()
        except RuntimeError:
            event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def cleanup(self) -> None:
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Action Buttons
        btn_layout = QHBoxLayout()
        self.btn_load = QPushButton()
        self.btn_load.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_load.clicked.connect(self._on_load_csv)
        self.btn_add_point = QPushButton()
        self.btn_add_point.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_add_point.clicked.connect(self._on_add_current_pos)
        self.btn_up = QPushButton()
        self.btn_up.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_up.clicked.connect(self._on_move_up)
        self.btn_down = QPushButton()
        self.btn_down.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_down.clicked.connect(self._on_move_down)
        self.btn_delete = QPushButton()
        self.btn_delete.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_delete.clicked.connect(self._on_delete)

        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_add_point)
        btn_layout.addWidget(self.btn_up)
        btn_layout.addWidget(self.btn_down)
        btn_layout.addWidget(self.btn_delete)

        # Separator before Rope Calibration controls
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #3a404a;")
        btn_layout.addWidget(sep)

        self.btn_calibrate_ropes = QPushButton()
        self.btn_calibrate_ropes.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_calibrate_ropes.setStyleSheet(
            "background-color: #1f538d; color: white; font-weight: bold; padding: 5px 12px; border-radius: 4px;"
        )
        self.btn_calibrate_ropes.clicked.connect(self._open_rope_calibrator)
        btn_layout.addWidget(self.btn_calibrate_ropes)

        self.btn_save_ropes = QPushButton()
        self.btn_save_ropes.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_save_ropes.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 5px 12px; border-radius: 4px;"
        )
        self.btn_save_ropes.clicked.connect(self._save_ropes)
        btn_layout.addWidget(self.btn_save_ropes)

        btn_layout.addStretch()
        self.lbl_rope_summary = QLabel()
        self.lbl_rope_summary.setStyleSheet("color: #9aa5b4; font-size: 12px;")
        btn_layout.addWidget(self.lbl_rope_summary)

        layout.addLayout(btn_layout)

        # Table of Steps
        self.table = QTableWidget(0, 4)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

    def retranslate_ui(self) -> None:
        """Update all text on the editor based on current language."""
        self.btn_load.setText(tr("buttons.load_csv"))
        self.btn_add_point.setText(tr("buttons.add_pos"))
        self.btn_up.setText(tr("buttons.move_up"))
        self.btn_down.setText(tr("buttons.move_down"))
        self.btn_delete.setText(tr("buttons.delete"))
        self.btn_calibrate_ropes.setText(tr("buttons.calibrate_ropes"))
        self.btn_save_ropes.setText(tr("buttons.save_ropes"))

        headers = tr("routine_table.headers")
        if isinstance(headers, list) and len(headers) == 4:
            self.table.setHorizontalHeaderLabels(headers)
        else:
            self.table.setHorizontalHeaderLabels(["Index", "Type", "Details", "Actions/Bound"])

        self.refresh()

    def refresh(self) -> None:
        """Refresh table contents from context.routine."""
        self._update_rope_summary()
        routine: Routine = context.routine
        if not routine:
            self.table.setRowCount(0)
            return

        self.table.setRowCount(len(routine))
        for idx, comp in enumerate(routine.sequence):
            # Index
            item_idx = QTableWidgetItem(str(idx))
            # Type
            type_name = comp.__class__.__name__
            item_type = QTableWidgetItem(type_name)
            # Details
            if isinstance(comp, Point):
                details = tr("routine_table.pos_detail", x=comp.x, y=comp.y, adj=comp.adjust)
                actions = tr("routine_table.actions_count", count=len(comp.commands))
            elif isinstance(comp, Label):
                details = tr("routine_table.label_detail", name=comp.name)
                actions = "-"
            elif isinstance(comp, Jump):
                details = tr("routine_table.jump_detail", target=comp.label_name)
                actions = "-"
            elif isinstance(comp, Setting):
                details = tr("routine_table.setting_detail", key=comp.key_path, value=comp.value)
                actions = "-"
            elif isinstance(comp, Wait):
                details = tr("routine_table.wait_detail", duration=comp.duration)
                actions = "-"
            else:
                details = str(comp)
                actions = "-"

            self.table.setItem(idx, 0, item_idx)
            self.table.setItem(idx, 1, item_type)
            self.table.setItem(idx, 2, QTableWidgetItem(details))
            self.table.setItem(idx, 3, QTableWidgetItem(actions))

            # Highlight current step
            if idx == context.current_step_index and context.is_running:
                for col in range(4):
                    it = self.table.item(idx, col)
                    if it:
                        from src.gui.qt_compat import QColor
                        it.setBackground(QColor(50, 90, 140))

    def _on_load_csv(self) -> None:
        dirs = resolve_resource_dirs("resources/routines")
        initial_dir = dirs[0] if dirs else resolve_writable_path("resources/routines")
        path, _ = QFileDialog.getOpenFileName(self, "Open Routine CSV", initial_dir, "CSV Files (*.csv)")
        if path:
            from src.engine import engine
            if engine.load_routine(path):
                self.on_routine_reloaded()
            else:
                QMessageBox.warning(self, "Error", f"Failed to load routine from {path}")

    def _on_add_current_pos(self) -> None:
        px, py = context.player_pos
        routine: Routine = context.routine
        if routine:
            routine.append(Point(px, py, adjust=False))
            self.refresh()

    def _on_move_up(self) -> None:
        row = self.table.currentRow()
        routine: Routine = context.routine
        if routine and 0 < row < len(routine):
            routine.sequence[row - 1], routine.sequence[row] = routine.sequence[row], routine.sequence[row - 1]
            self.refresh()
            self.table.setCurrentCell(row - 1, 0)

    def _on_move_down(self) -> None:
        row = self.table.currentRow()
        routine: Routine = context.routine
        if routine and 0 <= row < len(routine) - 1:
            routine.sequence[row + 1], routine.sequence[row] = routine.sequence[row], routine.sequence[row + 1]
            self.refresh()
            self.table.setCurrentCell(row + 1, 0)

    def _on_delete(self) -> None:
        row = self.table.currentRow()
        routine: Routine = context.routine
        if routine and 0 <= row < len(routine):
            routine.sequence.pop(row)
            self.refresh()

    def _update_rope_summary(self) -> None:
        rope_count = len(getattr(context, "ropes", []) or [])
        from src.core.i18n import i18n
        if i18n.current_language == "en_US":
            self.lbl_rope_summary.setText(f"Ropes: {rope_count}")
        elif i18n.current_language == "zh_TW":
            self.lbl_rope_summary.setText(f"已標定繩索: {rope_count} 條")
        else:
            self.lbl_rope_summary.setText(f"已标定绳索: {rope_count} 条")

    def _ensure_rope_calibrator(self):
        if self.rope_calibrator is None:
            from src.engine import engine
            from src.gui.rope_calibrator import RopeCalibratorWindow

            self.rope_calibrator = RopeCalibratorWindow(
                preview_starter=engine.start_preview,
                preview_stopper=engine.stop_preview,
                parent=self,
            )
            self.rope_calibrator.ropes_changed.connect(self._on_rope_feedback)
        return self.rope_calibrator

    def _open_rope_calibrator(self) -> None:
        win = self._ensure_rope_calibrator()
        win.reload_from_context()
        win.show()
        win.raise_()
        win.activateWindow()
        self.status_message.emit(tr("status.ropes_opened"))

    def _save_ropes(self) -> None:
        if self.rope_calibrator is not None and self.rope_calibrator.isVisible():
            self.rope_calibrator.save_ropes()
            self._update_rope_summary()
            return
        if context.routine is not None and hasattr(context.routine, "save_ropes"):
            ok = context.routine.save_ropes()
            if ok:
                msg = tr(
                    "status.ropes_saved",
                    count=len(context.routine.ropes),
                    path=context.routine.default_ropes_path(),
                )
            else:
                msg = tr("status.ropes_save_failed")
            self._on_rope_feedback(msg)
        else:
            self._on_rope_feedback(tr("status.ropes_save_failed"))

    def _on_rope_feedback(self, message: str) -> None:
        self._update_rope_summary()
        self.log_message.emit(f"[Rope] {message}")
        self.status_message.emit(message)

    def on_routine_reloaded(self) -> None:
        """Refresh routine table, rope count badge, and any open RopeCalibrator window."""
        self.refresh()
        if self.rope_calibrator is not None:
            self.rope_calibrator.reload_from_context()

    def close_calibrator(self) -> None:
        """Close the auxiliary rope calibrator window cleanly if open."""
        if self.rope_calibrator is not None:
            self.rope_calibrator.close()
