"""Two-level classic job tree dropdown widget backed by a macOS-safe QTreeWidget popup."""
from __future__ import annotations

from collections.abc import Sequence

from src.core.i18n import tr
from src.gui.patrol_options import JobSpec
from src.gui.qt_compat import (
    QAbstractItemView,
    QApplication,
    QColor,
    QFrame,
    QHeaderView,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    Qt,
    QtCore,
    QtGui,
    Signal,
)
from src.gui.patrol_theme import MOON, Theme
from src.gui.theme import MIN_UI_FONT_PX, make_ui_font

# Desktop groups are shared. A row's capabilities still come from its own client profile.
JOB_TREE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("beginner", ()),
    ("warrior", ("fighter", "page", "spearman")),
    ("magician", ("fp_wizard", "il_wizard", "cleric")),
    ("bowman", ("hunter", "crossbowman")),
    ("thief", ("assassin", "bandit")),
    ("pirate", ("brawler", "gunslinger", "marauder", "outlaw", "buccaneer", "corsair")),
)

_JOB_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_SELECTABLE_ROLE = int(Qt.ItemDataRole.UserRole) + 2



def job_display_name(job_id: str) -> str:
    """Resolve localized job display text reusing jobs.names (which keeps English job IDs)."""
    key = f"jobs.names.{job_id}"
    translated = str(tr(key))
    return job_id if translated == key else translated


def job_status_text(spec: JobSpec | None) -> str:
    """Return concise calibration status text for a tree row or picker button."""
    if spec is None:
        return str(tr("patrol_panel.status_pending"))
    if spec.error:
        return str(tr("patrol_controls.job_status_unavailable"))
    mapping = {
        "verified": "patrol_panel.status_verified",
        "provisional": "patrol_panel.status_provisional",
        "pending": "patrol_panel.status_pending",
    }
    return str(tr(mapping.get(spec.calibration_status, "patrol_panel.status_pending")))


class _PickerButton(QPushButton):
    """Display a dropdown marker even when the platform lacks a triangle glyph."""

    def paintEvent(self, event):
        super().paintEvent(event)
        x, y = self.width() - 14, self.height() // 2
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.palette().buttonText())
        painter.drawPolygon(QtGui.QPolygon([
            QtCore.QPoint(x - 4, y - 2), QtCore.QPoint(x + 4, y - 2), QtCore.QPoint(x, y + 3)
        ]))
        painter.end()


class PatrolJobPicker(QWidget):
    """Compact dropdown button opening a frameless QTreeWidget popup for job selection."""

    job_selected = Signal(str)
    automatic_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._jobs: dict[str, JobSpec] = {}
        self._pending: frozenset[str] = frozenset()
        self._current_job: str = ""
        self._unavailable_reason: str = ""
        self._items: dict[str, QTreeWidgetItem] = {}

        base_font = make_ui_font(pixel_size=MIN_UI_FONT_PX)
        self.setFont(base_font)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.button = _PickerButton(self)
        self.button.setObjectName("patrolJobPickerBtn")
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.button.setFont(base_font)
        self.button.setMinimumHeight(24)
        self.button.setMinimumWidth(190)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._theme = MOON
        self.button.clicked.connect(self.toggle_popup)
        layout.addWidget(self.button)

        self.popup = QFrame(self, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.popup.setObjectName("patrolJobPickerPopup")
        self.popup.setFont(base_font)
        self.popup.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        pop_layout = QVBoxLayout(self.popup)
        pop_layout.setContentsMargins(4, 4, 4, 4)
        pop_layout.setSpacing(0)

        self.automatic = QPushButton(tr("patrol_controls.auto_job"), self.popup)
        self.automatic.setFont(base_font)
        self.automatic.setMinimumHeight(28)
        self.automatic.clicked.connect(self.hide_popup)
        self.automatic.clicked.connect(lambda: self.automatic_requested.emit())
        pop_layout.addWidget(self.automatic)
        self.tree = QTreeWidget(self.popup)
        self.tree.setObjectName("patrolJobTree")
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setItemsExpandable(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setAnimated(False)
        self.tree.setIndentation(16)
        self.tree.setUniformRowHeights(True)
        self.tree.setAllColumnsShowFocus(False)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setFont(base_font)
        self.tree.viewport().setFont(base_font)
        self.tree.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        header = self.tree.header()
        header.setFont(base_font)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)

        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.installEventFilter(self)
        pop_layout.addWidget(self.tree)

        self._rebuild_tree()
        self._update_button()

    def apply_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.popup.setPalette(theme.palette())
        self.popup.setStyleSheet(f"""
            QFrame#patrolJobPickerPopup {{ background: {theme.panel}; border: 1px solid {theme.rim}; border-radius: 8px; }}
            QTreeWidget#patrolJobTree {{ background: {theme.panel}; color: {theme.text}; border: 0;
                font-size: {MIN_UI_FONT_PX}px; }}
            QTreeWidget#patrolJobTree::item {{ padding: 0 4px; min-height: 28px; }}
            QTreeWidget#patrolJobTree::item:hover {{ background: {theme.low}; }}
            QTreeWidget#patrolJobTree::item:selected {{ background: {theme.solid}; color: {theme.on_solid}; }}
        """)
        for job_id, item in self._items.items():
            self._apply_item_text(item, job_id, self._jobs.get(job_id))

    def set_jobs(self, jobs: Sequence[JobSpec], *, pending_jobs=(), unavailable_reason: str = "") -> None:
        self._jobs = {job.job: job for job in jobs}
        self._pending = frozenset(pending_jobs).difference(self._jobs)
        self._unavailable_reason = unavailable_reason
        if self._current_job and not self.is_selectable(self._current_job):
            self._current_job = ""
        self._rebuild_tree()
        self._update_button()
        self.button.setEnabled(bool(self._jobs) and self.isEnabled())

    def current_job(self) -> str:
        return self._current_job

    def is_selectable(self, job_id: str) -> bool:
        spec = self._jobs.get(job_id)
        return job_id in self._pending or bool(spec is not None and not spec.error)

    def item_for_job(self, job_id: str) -> QTreeWidgetItem | None:
        return self._items.get(job_id)

    def set_current_job(self, job_id: str) -> None:
        self._current_job = job_id if self.is_selectable(job_id) else ""
        item = self._items.get(self._current_job)
        if item is not None:
            parent = item.parent()
            if parent is not None:
                parent.setExpanded(True)
            self.tree.setCurrentItem(item)
        else:
            self.tree.clearSelection()
        self._update_button()

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        super().setEnabled(enabled)
        self.button.setEnabled(bool(enabled and self._jobs))
        if not enabled:
            self.hide_popup()

    def _make_item(self, job_id: str) -> QTreeWidgetItem:
        spec = self._jobs.get(job_id)
        selectable = self.is_selectable(job_id)
        item = QTreeWidgetItem()
        item.setData(0, _JOB_ID_ROLE, job_id)
        item.setData(0, _SELECTABLE_ROLE, selectable)
        item_font = make_ui_font(pixel_size=MIN_UI_FONT_PX, bold=selectable)
        status_font = make_ui_font(pixel_size=MIN_UI_FONT_PX)
        item.setFont(0, item_font)
        item.setFont(1, status_font)
        # Some Qt styles ignore ::item padding and pack the whole tree into
        # the top half of the popup. Keep the same hit area on both platforms.
        item.setSizeHint(0, QtCore.QSize(0, self._row_height()))
        item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        # Keep ItemIsEnabled on uncalibrated parents so Qt still lets users expand them and click calibrated children.
        flags = Qt.ItemFlag.ItemIsEnabled
        if selectable:
            flags |= Qt.ItemFlag.ItemIsSelectable
        item.setFlags(flags)

        self._apply_item_text(item, job_id, spec)
        self._items[job_id] = item
        return item

    def _apply_item_text(self, item: QTreeWidgetItem, job_id: str, spec: JobSpec | None) -> None:
        selectable = self.is_selectable(job_id)
        item.setText(0, job_display_name(job_id))
        item.setText(1, job_status_text(spec))

        if selectable and spec is not None:
            item.setForeground(0, QColor(self._theme.text))
            if spec.calibration_status == "verified":
                item.setForeground(1, QColor(self._theme.good))
            elif spec.calibration_status == "provisional":
                item.setForeground(1, QColor(self._theme.warn))
            else:
                item.setForeground(1, QColor(self._theme.disabled))
            tip = f"{job_id} / {spec.character} · {job_status_text(spec)}"
        elif job_id in self._pending:
            item.setForeground(0, QColor(self._theme.text))
            item.setForeground(1, QColor(self._theme.warn))
            tip = str(tr("patrol_ui.sample_identity_only"))
        elif spec is not None and spec.error:
            item.setForeground(0, QColor(self._theme.disabled))
            item.setForeground(1, QColor(self._theme.disabled))
            tip = str(tr("patrol_panel.job_unavailable", error=spec.error))
        else:
            item.setForeground(0, QColor(self._theme.disabled))
            item.setForeground(1, QColor(self._theme.disabled))
            tip = str(tr("patrol_controls.job_unconfigured_tip"))
        item.setToolTip(0, tip)
        item.setToolTip(1, tip)

    def _rebuild_tree(self) -> None:
        expanded = {
            jid: it.isExpanded()
            for jid, it in self._items.items()
            if it.childCount() > 0
        }
        self.tree.clear()
        self._items.clear()

        known: set[str] = set()
        for parent_id, children in JOB_TREE:
            known.add(parent_id)
            parent_item = self._make_item(parent_id)
            self.tree.addTopLevelItem(parent_item)
            for child_id in children:
                known.add(child_id)
                parent_item.addChild(self._make_item(child_id))
            if children:
                parent_item.setExpanded(expanded.get(parent_id, True))

        for extra_id in (*self._jobs, *sorted(self._pending)):
            if extra_id not in known:
                self.tree.addTopLevelItem(self._make_item(extra_id))

        if self._current_job and self._current_job in self._items:
            self.tree.setCurrentItem(self._items[self._current_job])

    def _update_button(self) -> None:
        spec = self._jobs.get(self._current_job)
        if not self.is_selectable(self._current_job):
            empty_text = str(tr("patrol_controls.job_picker_empty"))
            self.button.setText(empty_text)
            tip = (
                str(tr("patrol_controls.profile_unconfigured_hint", error=self._unavailable_reason or "missing loadouts.yaml"))
                if not self._jobs
                else str(tr("patrol_controls.job_picker_tip"))
            )
            self.button.setToolTip(tip)
            return
        sep = str(tr("patrol_controls.job_header_sep"))
        text = f"{job_display_name(self._current_job)}{sep}{job_status_text(spec)}"
        self.button.setText(text)
        fm = self.button.fontMetrics()
        min_w = max(210, fm.horizontalAdvance(text) + 38)
        self.button.setMinimumWidth(min_w)
        self.button.setToolTip(self._items[self._current_job].toolTip(0) if spec is None else
                               f"{spec.job} / {spec.character} · {str(tr('patrol_controls.job_picker_tip'))}")

    def _row_height(self) -> int:
        return max(28, self.tree.fontMetrics().height() + 8)

    def _popup_size(self) -> tuple[int, int]:
        fm = self.tree.fontMetrics()
        max_name = 0
        max_status = 0
        row_count = 0
        for item in self._items.values():
            parent = item.parent()
            visible = parent is None or parent.isExpanded()
            if visible:
                row_count += 1
            indent = self.tree.indentation() if parent is not None else 0
            # Explicit item fonts and the themed tree can have different metrics.
            name_width = max(fm.horizontalAdvance(item.text(0)),
                             QtGui.QFontMetrics(item.font(0)).horizontalAdvance(item.text(0)))
            status_width = max(fm.horizontalAdvance(item.text(1)),
                               QtGui.QFontMetrics(item.font(1)).horizontalAdvance(item.text(1)))
            max_name = max(max_name, name_width + indent + 38)
            max_status = max(max_status, status_width + 20)
        self.tree.setColumnWidth(1, max_status)
        width = max(280, self.button.width(), min(480, max_name + max_status + 24))
        row_h = max(self._row_height(), self.tree.sizeHintForRow(0))
        height = max(140, max(row_count, 1) * row_h + 14) + self.automatic.sizeHint().expandedTo(self.automatic.minimumSize()).height()
        return width, height

    def _position_popup(self) -> None:
        width, height = self._popup_size()
        pos = self.button.mapToGlobal(QtCore.QPoint(0, self.button.height() + 2))
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            above = self.button.mapToGlobal(QtCore.QPoint(0, -2)).y() - avail.top()
            below = avail.bottom() + 1 - pos.y()
            if height > below and above > below:
                height = min(height, above)
                pos.setY(avail.top() + above - height)
            else:
                height = min(height, below)
            width = min(width, avail.width())
            pos.setX(max(avail.left(), min(pos.x(), avail.right() + 1 - width)))
        self.popup.resize(width, height)
        self.popup.move(pos)

    def show_popup(self) -> None:
        if not self.button.isEnabled() or not self._jobs:
            return
        self.tree.ensurePolished()
        self._position_popup()
        if self._current_job in self._items:
            item = self._items[self._current_job]
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)
        self.popup.show()
        self.popup.raise_()
        self.tree.setFocus(Qt.FocusReason.PopupFocusReason)

    def hide_popup(self) -> None:
        if self.popup.isVisible():
            self.popup.hide()

    def toggle_popup(self) -> None:
        if self.popup.isVisible():
            self.hide_popup()
        else:
            self.show_popup()

    def _activate_item(self, item: QTreeWidgetItem | None) -> None:
        if item is None:
            return
        if bool(item.data(0, _SELECTABLE_ROLE)):
            job_id = str(item.data(0, _JOB_ID_ROLE) or "")
            self.hide_popup()
            if job_id and self.is_selectable(job_id):
                self.job_selected.emit(job_id)
        elif item.childCount() > 0:
            item.setExpanded(not item.isExpanded())
            self._position_popup()

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        self._activate_item(item)

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is self.tree and event.type() == QtCore.QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Escape:
                self.hide_popup()
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                self._activate_item(self.tree.currentItem())
                return True
        return super().eventFilter(obj, event)

    def retranslate_ui(self) -> None:
        self.automatic.setText(tr("patrol_controls.auto_job"))
        for job_id, item in self._items.items():
            self._apply_item_text(item, job_id, self._jobs.get(job_id))
        if self.popup.isVisible():
            self._position_popup()
        self._update_button()

    def hideEvent(self, event) -> None:  # noqa: N802
        self.hide_popup()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.hide_popup()
        super().closeEvent(event)
