"""
Dedicated Timed Buff Schedule Planner widget (per-profile persistence + live countdowns).
"""

from __future__ import annotations

import sys
import uuid
from typing import Any, Callable, List, Optional

from src.combat.buff_scheduler import (
    TimedBuffEntry,
    TimedBuffScheduler,
    effective_recast_interval,
)
from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, tr
from src.gui.hotkey_button import HotkeyButton, format_hotkey_badge
from src.safety.focus_guard import is_configured_game_window_focused
from src.gui.qt_compat import (
    QAbstractItemView,
    QCheckBox,
    QColor,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)


def _btn_style(bg: str, fg: str, border: str, hover_bg: str, hover_border: str = "") -> str:
    hb = f" border-color: {hover_border};" if hover_border else ""
    return (
        f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
        f"border-radius: 4px; font-size: 12px; padding: 4px 10px; }} "
        f"QPushButton:hover {{ background-color: {hover_bg};{hb} }}"
    )


_BTN_PRIMARY_STYLE = _btn_style("#1f3a2a", "#bbf7d0", "#166534", "#265138")
_BTN_NEUTRAL_STYLE = _btn_style("#2b2b2b", "#ddd", "#444", "#363636", "#666")
_BTN_DANGER_STYLE = _btn_style("#3a1f1f", "#fecaca", "#7f1d1d", "#4c2323")
_INPUT_CELL_STYLE = (
    "QLineEdit, QDoubleSpinBox { background-color: #1e1e1e; color: #f3f4f6; "
    "border: 1px solid #3a3a3a; border-radius: 3px; padding: 2px 6px; font-size: 12px; } "
    "QLineEdit:focus, QDoubleSpinBox:focus { border-color: #60a5fa; }"
)


class BuffScheduleEditor(QWidget):
    """Profile-scoped timed buff schedule table supporting captureless background execution."""

    entries_changed = Signal()
    status_message = Signal(str)
    log_message = Signal(str)

    def __init__(
        self,
        parent=None,
        engine_ref: Optional[Any] = None,
        scheduler_provider: Optional[Callable[[], TimedBuffScheduler]] = None,
        input_provider: Optional[Callable[[], Any]] = None,
        command_book_provider: Optional[Callable[[], Any]] = None,
        running_provider: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__(parent)
        self.engine_ref = engine_ref
        self._scheduler_provider = scheduler_provider
        self._input_provider = input_provider
        self._command_book_provider = command_book_provider
        self._running_provider = running_provider
        self._entries: List[TimedBuffEntry] = []
        self._block_signals = False
        self._trigger_hotkey_prev_down = False
        self._init_ui()
        self.retranslate_ui()
        self.reload_from_config()
        self._lang_handler = self._on_external_language_change
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

    def _get_scheduler(self) -> TimedBuffScheduler:
        if self._scheduler_provider is not None:
            sched = self._scheduler_provider()
            if isinstance(sched, TimedBuffScheduler):
                return sched
        nav = getattr(self.engine_ref, "navigator", None) if self.engine_ref is not None else None
        sched = getattr(nav, "buff_scheduler", None) if nav is not None else None
        if isinstance(sched, TimedBuffScheduler):
            return sched
        if not hasattr(self, "_fallback_scheduler"):
            self._fallback_scheduler = TimedBuffScheduler()
        return self._fallback_scheduler

    def _get_input_ctrl(self) -> Any:
        if self._input_provider is not None:
            ctrl = self._input_provider()
            if ctrl is not None:
                return ctrl
        return getattr(self.engine_ref, "input_ctrl", None) if self.engine_ref is not None else None

    def _get_command_book(self) -> Any:
        if self._command_book_provider is not None:
            cb = self._command_book_provider()
            if cb is not None:
                return cb
        return getattr(self.engine_ref, "command_book", None) if self.engine_ref is not None else None

    def _is_runner_active(self) -> bool:
        if self._running_provider is not None:
            return bool(self._running_provider())
        return bool(context.is_running)

    def _on_external_language_change(self, _event) -> None:
        try:
            self.retranslate_ui()
            self.refresh_live_status()
        except RuntimeError:
            event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def cleanup(self) -> None:
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)
        self._get_scheduler().cancel_manual_trigger()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Toolbar Row
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self.btn_add = QPushButton()
        self.btn_add.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_add.setStyleSheet(_BTN_PRIMARY_STYLE)
        self.btn_add.clicked.connect(self._on_add_buff)

        self.btn_import = QPushButton()
        self.btn_import.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_import.setStyleSheet(_BTN_NEUTRAL_STYLE)
        self.btn_import.clicked.connect(self._on_import_job_buffs)

        self.btn_test = QPushButton()
        self.btn_test.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_test.setStyleSheet(_BTN_NEUTRAL_STYLE)
        self.btn_test.clicked.connect(self._on_test_selected)

        self.btn_reset_timers = QPushButton()
        self.btn_reset_timers.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reset_timers.setStyleSheet(_BTN_NEUTRAL_STYLE)
        self.btn_reset_timers.clicked.connect(self._on_reset_timers)

        self.btn_up = QPushButton()
        self.btn_up.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_up.setStyleSheet(_BTN_NEUTRAL_STYLE)
        self.btn_up.clicked.connect(lambda: self._move_selected(-1))

        self.btn_down = QPushButton()
        self.btn_down.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_down.setStyleSheet(_BTN_NEUTRAL_STYLE)
        self.btn_down.clicked.connect(lambda: self._move_selected(1))

        self.btn_delete = QPushButton()
        self.btn_delete.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_delete.setStyleSheet(_BTN_DANGER_STYLE)
        self.btn_delete.clicked.connect(self._on_delete_selected)

        for b in (
            self.btn_add,
            self.btn_import,
            self.btn_test,
            self.btn_reset_timers,
            self.btn_up,
            self.btn_down,
            self.btn_delete,
        ):
            toolbar.addWidget(b)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)

        # Timing Parameters + Enabled Summary Row
        timing_row = QHBoxLayout()
        timing_row.setSpacing(8)

        spin_style = (
            "QSpinBox { background-color: #1e1e1e; color: #f3f4f6; "
            "border: 1px solid #3a3a3a; border-radius: 3px; padding: 2px 6px; font-size: 12px; } "
            "QSpinBox:focus { border-color: #60a5fa; }"
        )
        self.lbl_cast_interval = QLabel()
        self.lbl_cast_interval.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        self.spin_cast_interval = QSpinBox()
        self.spin_cast_interval.setRange(0, 10000)
        self.spin_cast_interval.setSingleStep(50)
        self.spin_cast_interval.setSuffix(" ms")
        self.spin_cast_interval.setMinimumWidth(86)
        self.spin_cast_interval.setStyleSheet(spin_style)
        self.spin_cast_interval.valueChanged.connect(self._on_cast_interval_changed)

        self.lbl_focus_delay = QLabel()
        self.lbl_focus_delay.setStyleSheet("color: #cbd5e1; font-size: 12px; margin-left: 8px;")
        self.spin_focus_delay = QSpinBox()
        self.spin_focus_delay.setRange(0, 10000)
        self.spin_focus_delay.setSingleStep(100)
        self.spin_focus_delay.setSuffix(" ms")
        self.spin_focus_delay.setMinimumWidth(86)
        self.spin_focus_delay.setStyleSheet(spin_style)
        self.spin_focus_delay.valueChanged.connect(self._on_focus_delay_changed)

        timing_row.addWidget(self.lbl_cast_interval)
        timing_row.addWidget(self.spin_cast_interval)
        timing_row.addWidget(self.lbl_focus_delay)
        timing_row.addWidget(self.spin_focus_delay)
        timing_row.addStretch(1)

        self.lbl_count = QLabel()
        self.lbl_count.setStyleSheet("color: #9ca3af; font-size: 12px;")
        timing_row.addWidget(self.lbl_count)
        layout.addLayout(timing_row)

        # Hint & Master Switch Warning Banner
        self.lbl_hint = QLabel()
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet("color: #9ca3af; font-size: 12px; padding: 2px 2px;")
        layout.addWidget(self.lbl_hint)

        self.lbl_master_warn = QLabel()
        self.lbl_master_warn.setWordWrap(True)
        self.lbl_master_warn.setStyleSheet(
            "background-color: #2e240d; color: #fbbf24; border: 1px solid #92400e; "
            "border-radius: 4px; padding: 4px 8px; font-size: 12px;"
        )
        self.lbl_master_warn.setVisible(False)
        layout.addWidget(self.lbl_master_warn)

        # 6-Column Buff Table: Enabled | Name | Duration (s) | Cooldown (s) | Hotkey | Status / Countdown
        self.table = QTableWidget(0, 6, self)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 48)
        self.table.setColumnWidth(2, 118)
        self.table.setColumnWidth(3, 118)
        self.table.setColumnWidth(4, 110)

        layout.addWidget(self.table, 1)

    def retranslate_ui(self) -> None:
        self.btn_add.setText(tr("buttons.add_buff"))
        self.btn_import.setText(tr("buttons.import_job_buffs"))
        trig_key = str(config.get("keybindings.trigger_buffs", "f8") or "").strip()
        badge = format_hotkey_badge(trig_key) if trig_key else ""
        base_trig = tr("buttons.test_buff")
        self.btn_test.setText(f"{base_trig} [{badge}]" if badge else base_trig)
        self.btn_test.setToolTip(tr("buff_editor.trigger_now_tip", key=badge or "F8"))
        self.btn_reset_timers.setText(tr("buttons.reset_timers"))
        self.btn_up.setText(tr("buttons.move_up"))
        self.btn_down.setText(tr("buttons.move_down"))
        self.btn_delete.setText(tr("buttons.delete"))
        self.lbl_cast_interval.setText(tr("buff_editor.cast_interval_label"))
        self.lbl_cast_interval.setToolTip(tr("buff_editor.cast_interval_tip"))
        self.spin_cast_interval.setToolTip(tr("buff_editor.cast_interval_tip"))
        self.lbl_focus_delay.setText(tr("buff_editor.focus_delay_label"))
        self.lbl_focus_delay.setToolTip(tr("buff_editor.focus_delay_tip"))
        self.spin_focus_delay.setToolTip(tr("buff_editor.focus_delay_tip"))

        headers = tr("buff_editor.headers")
        if isinstance(headers, list) and len(headers) == 6:
            self.table.setHorizontalHeaderLabels([str(h) for h in headers])

        pre = float(config.get("combat.buff_scheduler.pre_cast_sec", 2.0) or 0.0)
        self.lbl_hint.setText(tr("buff_editor.hint_text", pre=pre))
        self.lbl_master_warn.setText(tr("buff_editor.master_warn"))
        for row in range(self.table.rowCount()):
            cell = self.table.cellWidget(row, 4)
            if cell is not None:
                hk_btn = cell if isinstance(cell, HotkeyButton) else cell.findChild(HotkeyButton)
                if hk_btn is not None:
                    hk_btn.retranslate_ui()
        self.refresh_live_status()

    @staticmethod
    def _sync_ms_spinbox(spin: QSpinBox, config_path: str, default_ms: int) -> None:
        raw_ms = config.get(config_path, default_ms)
        try:
            ms_val = max(0, min(10000, int(round(float(raw_ms)))))
        except (TypeError, ValueError):
            ms_val = default_ms
        spin.blockSignals(True)
        spin.setValue(ms_val)
        spin.blockSignals(False)

    def _on_cast_interval_changed(self, value: int) -> None:
        if self._block_signals:
            return
        ms_val = max(0, int(value))
        config.save_user_override("combat.buff_scheduler.cast_interval_ms", ms_val)
        self.entries_changed.emit()
        self.status_message.emit(f"[TimedBuff] {tr('buff_editor.cast_interval_label')} {ms_val} ms")

    def _on_focus_delay_changed(self, value: int) -> None:
        if self._block_signals:
            return
        ms_val = max(0, int(value))
        config.save_user_override("combat.buff_scheduler.focus_delay_ms", ms_val)
        self.entries_changed.emit()
        self.status_message.emit(f"[TimedBuff] {tr('buff_editor.focus_delay_label')} {ms_val} ms")

    def reload_from_config(self) -> None:
        """Rebuild table rows & scheduler timing parameters from the active profile."""
        self._sync_ms_spinbox(self.spin_cast_interval, "combat.buff_scheduler.cast_interval_ms", 800)
        self._sync_ms_spinbox(self.spin_focus_delay, "combat.buff_scheduler.focus_delay_ms", 1000)
        scheduler = self._get_scheduler()
        self._entries = scheduler.get_entries()
        self._rebuild_table()

    def _persist_entries(self) -> None:
        scheduler = self._get_scheduler()
        self._entries = scheduler.save_entries(self._entries)
        self.entries_changed.emit()
        self.refresh_live_status()

    def _rebuild_table(self, select_row: Optional[int] = None) -> None:
        self._block_signals = True
        try:
            self.table.setRowCount(0)
            for row_idx, entry in enumerate(self._entries):
                self.table.insertRow(row_idx)
                self._populate_row(row_idx, entry)
            if select_row is not None and 0 <= select_row < len(self._entries):
                self.table.selectRow(select_row)
            elif len(self._entries) > 0 and self.table.currentRow() < 0:
                self.table.selectRow(0)
        finally:
            self._block_signals = False
        self.refresh_live_status()

    def _populate_row(self, row_idx: int, entry: TimedBuffEntry) -> None:
        # Col 0: Enabled checkbox
        chk_container = QWidget(self.table)
        chk_layout = QHBoxLayout(chk_container)
        chk_layout.setContentsMargins(0, 0, 0, 0)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cb = QCheckBox(chk_container)
        cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        cb.setChecked(entry.enabled)
        cb.toggled.connect(lambda checked, eid=entry.id: self._on_row_enabled_toggled(eid, checked))
        chk_layout.addWidget(cb)
        self.table.setCellWidget(row_idx, 0, chk_container)

        # Col 1: Buff Name
        edit_name = QLineEdit(entry.name, self.table)
        edit_name.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        edit_name.setStyleSheet(_INPUT_CELL_STYLE)
        edit_name.editingFinished.connect(
            lambda eid=entry.id, w=edit_name: self._on_row_name_committed(eid, w)
        )
        self.table.setCellWidget(row_idx, 1, edit_name)

        # Col 2: Duration (s)
        spin_dur = QDoubleSpinBox(self.table)
        spin_dur.setRange(0.0, 36000.0)
        spin_dur.setDecimals(1)
        spin_dur.setSingleStep(5.0)
        spin_dur.setSuffix(" s")
        spin_dur.setValue(float(entry.duration_sec))
        spin_dur.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        spin_dur.setStyleSheet(_INPUT_CELL_STYLE)
        spin_dur.editingFinished.connect(
            lambda eid=entry.id, w=spin_dur: self._on_row_duration_committed(eid, w)
        )
        self.table.setCellWidget(row_idx, 2, spin_dur)

        # Col 3: Cooldown (s)
        spin_cd = QDoubleSpinBox(self.table)
        spin_cd.setRange(0.0, 36000.0)
        spin_cd.setDecimals(1)
        spin_cd.setSingleStep(5.0)
        spin_cd.setSuffix(" s")
        spin_cd.setValue(float(entry.cooldown_sec))
        spin_cd.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        spin_cd.setStyleSheet(_INPUT_CELL_STYLE)
        spin_cd.editingFinished.connect(
            lambda eid=entry.id, w=spin_cd: self._on_row_cooldown_committed(eid, w)
        )
        self.table.setCellWidget(row_idx, 3, spin_cd)

        # Col 4: Hotkey badge widget
        hk_container = QWidget(self.table)
        hk_layout = QHBoxLayout(hk_container)
        hk_layout.setContentsMargins(6, 2, 6, 2)
        hk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hk_btn = HotkeyButton(f"buff_scheduler.{entry.id}", entry.hotkey, parent=hk_container)
        hk_btn.setToolTip(tr("buff_editor.hotkey_tip"))
        hk_btn.hotkey_changed.connect(
            lambda _path, key_name, eid=entry.id: self._on_row_hotkey_changed(eid, key_name)
        )
        hk_layout.addWidget(hk_btn)
        self.table.setCellWidget(row_idx, 4, hk_container)

        # Col 5: Status / Live Timer Item
        status_item = QTableWidgetItem("")
        status_item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
        status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(row_idx, 5, status_item)

    def _find_entry_index(self, entry_id: str) -> int:
        for idx, e in enumerate(self._entries):
            if e.id == entry_id:
                return idx
        return -1

    def _on_row_enabled_toggled(self, entry_id: str, checked: bool) -> None:
        if self._block_signals:
            return
        idx = self._find_entry_index(entry_id)
        if idx >= 0:
            self._entries[idx].enabled = bool(checked)
            self._persist_entries()

    def _on_row_name_committed(self, entry_id: str, widget: QLineEdit) -> None:
        widget.clearFocus()
        if self._block_signals:
            return
        idx = self._find_entry_index(entry_id)
        if idx >= 0:
            new_name = widget.text().strip() or self._entries[idx].name
            widget.setText(new_name)
            if new_name != self._entries[idx].name:
                self._entries[idx].name = new_name
                self._persist_entries()

    def _on_row_duration_committed(self, entry_id: str, widget: QDoubleSpinBox) -> None:
        widget.clearFocus()
        if self._block_signals:
            return
        idx = self._find_entry_index(entry_id)
        if idx >= 0:
            val = round(float(widget.value()), 2)
            if abs(val - self._entries[idx].duration_sec) > 1e-4:
                self._entries[idx].duration_sec = val
                self._persist_entries()

    def _on_row_cooldown_committed(self, entry_id: str, widget: QDoubleSpinBox) -> None:
        widget.clearFocus()
        if self._block_signals:
            return
        idx = self._find_entry_index(entry_id)
        if idx >= 0:
            val = round(float(widget.value()), 2)
            if abs(val - self._entries[idx].cooldown_sec) > 1e-4:
                self._entries[idx].cooldown_sec = val
                self._persist_entries()

    def _on_row_hotkey_changed(self, entry_id: str, key_name: str) -> None:
        if self._block_signals:
            return
        idx = self._find_entry_index(entry_id)
        if idx >= 0:
            norm = (key_name or "").strip().lower()
            self._entries[idx].hotkey = norm
            self._persist_entries()

    def _on_add_buff(self) -> None:
        new_id = f"buff_{uuid.uuid4().hex[:6]}"
        entry = TimedBuffEntry(
            id=new_id,
            name=tr("buff_editor.new_buff_name", idx=len(self._entries) + 1),
            duration_sec=180.0,
            cooldown_sec=0.0,
            hotkey="",
            enabled=True,
        )
        self._entries.append(entry)
        self._persist_entries()
        self._rebuild_table(select_row=len(self._entries) - 1)

    def _on_import_job_buffs(self) -> None:
        scheduler = self._get_scheduler()
        cb = self._get_command_book()
        job_name = str(config.get("combat.active_job", "beginner") or "beginner")
        added, updated = scheduler.import_job_presets(cb, label_resolver=tr)
        if added > 0 or updated > 0:
            self.reload_from_config()
            self.entries_changed.emit()
            msg = tr("buff_editor.imported_msg", job=job_name, added=added, updated=updated)
        else:
            specs = list(getattr(cb, "buff_specs", []) or []) if cb is not None else []
            msg = (
                tr("buff_editor.imported_msg", job=job_name, added=0, updated=0)
                if specs
                else tr("buff_editor.no_presets_msg", job=job_name)
            )
        self.log_message.emit(f"[TimedBuff] {msg}")
        self.status_message.emit(msg)

    def _on_test_selected(self) -> None:
        scheduler = self._get_scheduler()
        input_ctrl = self._get_input_ctrl()
        cb = self._get_command_book()
        triggered = scheduler.trigger_enabled_buffs(input_ctrl, command_book=cb)
        if triggered:
            interval_ms = int(round(scheduler._cast_spacing_sec() * 1000.0))
            names = ", ".join(f"{e.name}[{e.hotkey}]" for e in triggered)
            msg = tr("buff_editor.tested_msg", count=len(triggered), interval_ms=interval_ms, names=names)
        else:
            msg = tr("buff_editor.tested_failed")
        self.log_message.emit(f"[TimedBuff] {msg}")
        self.status_message.emit(msg)
        self.refresh_live_status()

    def poll_trigger_hotkey(
        self,
        vk_pressed_fn: Optional[Callable[[int], bool]] = None,
        focus_checker: Optional[Callable[[], bool]] = None,
        suppressed: bool = False,
    ) -> bool:
        """Poll configured buff-trigger hotkey (default F8); fires only while target game is focused."""
        if suppressed:
            self._trigger_hotkey_prev_down = False
            return False

        if vk_pressed_fn is None:
            if sys.platform != "win32":
                return False
            from src.input.windows import is_vk_pressed, key_name_to_vk

            check_vk = is_vk_pressed
            to_vk = key_name_to_vk
        else:
            from src.input.windows import key_name_to_vk

            check_vk = vk_pressed_fn
            to_vk = key_name_to_vk

        trig_key = str(config.get("keybindings.trigger_buffs", "f8") or "").strip().lower()
        vk = int(to_vk(trig_key) or 0) if trig_key else 0
        down = bool(vk > 0 and check_vk(vk))
        fired = False
        if down and not self._trigger_hotkey_prev_down:
            focused = bool(focus_checker()) if focus_checker is not None else is_configured_game_window_focused()
            if focused:
                self._on_test_selected()
                fired = True
        self._trigger_hotkey_prev_down = down
        return fired

    def _on_reset_timers(self) -> None:
        scheduler = self._get_scheduler()
        scheduler.reset_timers()
        msg = tr("buff_editor.timers_reset_msg")
        self.log_message.emit(f"[TimedBuff] {msg}")
        self.status_message.emit(msg)
        self.refresh_live_status()

    def _move_selected(self, delta: int) -> None:
        row = self.table.currentRow()
        target = row + delta
        if not (0 <= row < len(self._entries) and 0 <= target < len(self._entries)):
            return
        self._entries[row], self._entries[target] = self._entries[target], self._entries[row]
        self._persist_entries()
        self._rebuild_table(select_row=target)

    def _on_delete_selected(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._entries)):
            return
        self._entries.pop(row)
        self._persist_entries()
        next_row = min(row, len(self._entries) - 1) if self._entries else None
        self._rebuild_table(select_row=next_row)

    def refresh_live_status(self) -> None:
        """Update per-row timer/state text & master-switch warning without rebuilding editors."""
        master_on = bool(config.get("combat.buffs_enabled", True))
        self.lbl_master_warn.setVisible(not master_on and len(self._entries) > 0)
        enabled_cnt = sum(1 for e in self._entries if e.enabled)
        master_str = tr("buff_editor.master_on") if master_on else tr("buff_editor.master_off")
        self.lbl_count.setText(
            tr("buff_editor.count_label", enabled=enabled_cnt, total=len(self._entries), master=master_str)
        )

        scheduler = self._get_scheduler()
        pre = float(config.get("combat.buff_scheduler.pre_cast_sec", 2.0) or 0.0)
        self.lbl_hint.setText(tr("buff_editor.hint_text", pre=pre))

        for row_idx, entry in enumerate(self._entries):
            item = self.table.item(row_idx, 5)
            if item is None:
                continue
            st = scheduler.get_entry_status(entry)
            state = st["state"]
            if state == "disabled":
                txt = tr("buff_editor.status_disabled")
                color = "#6b7280"
            elif state == "no_hotkey":
                txt = tr("buff_editor.status_no_hotkey")
                color = "#f59e0b"
            elif state == "no_interval":
                txt = tr("buff_editor.status_no_interval")
                color = "#f59e0b"
            elif state == "ready":
                txt = tr("buff_editor.status_ready")
                color = "#4ade80" if self._is_runner_active() else "#93c5fd"
            elif state == "active":
                recast = effective_recast_interval(entry.duration_sec, entry.cooldown_sec, pre)
                txt = tr(
                    "buff_editor.status_active_left",
                    sec=st["remaining_sec"],
                    recast=st["recast_in_sec"] if recast > 0 else 0.0,
                )
                color = "#38bdf8"
            else:
                txt = tr("buff_editor.status_cooldown", sec=st["recast_in_sec"])
                color = "#a78bfa"

            item.setText(txt)
            item.setForeground(QColor(color))
