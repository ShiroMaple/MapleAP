"""
Interactive Routine pathway and action component editor.
"""

from __future__ import annotations
from src.core.context import context
from src.core.event_bus import event_bus
from src.core.i18n import tr, LanguageChangedEvent
from src.gui.qt_compat import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from src.navigation.components import Jump, Label, Point, Setting, Wait
from src.navigation.routine import Routine


class RoutineEditor(QWidget):
    """Visual sequence editor for inspecting and authoring Routine scripts."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._init_ui()
        self.retranslate_ui()
        event_bus.subscribe(LanguageChangedEvent, lambda _: self.retranslate_ui())

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Action Buttons
        btn_layout = QHBoxLayout()
        self.btn_load = QPushButton()
        self.btn_load.clicked.connect(self._on_load_csv)
        self.btn_add_point = QPushButton()
        self.btn_add_point.clicked.connect(self._on_add_current_pos)
        self.btn_up = QPushButton()
        self.btn_up.clicked.connect(self._on_move_up)
        self.btn_down = QPushButton()
        self.btn_down.clicked.connect(self._on_move_down)
        self.btn_delete = QPushButton()
        self.btn_delete.clicked.connect(self._on_delete)

        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_add_point)
        btn_layout.addWidget(self.btn_up)
        btn_layout.addWidget(self.btn_down)
        btn_layout.addWidget(self.btn_delete)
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

        headers = tr("routine_table.headers")
        if isinstance(headers, list) and len(headers) == 4:
            self.table.setHorizontalHeaderLabels(headers)
        else:
            self.table.setHorizontalHeaderLabels(["Index", "Type", "Details", "Actions/Bound"])

        self.refresh()

    def refresh(self) -> None:
        """Refresh table contents from context.routine."""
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
        path, _ = QFileDialog.getOpenFileName(self, "Open Routine CSV", "resources/routines", "CSV Files (*.csv)")
        if path:
            from src.engine import engine
            if engine.load_routine(path):
                self.refresh()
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
