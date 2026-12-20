"""
Interactive Event Log & Live Diagnostics Panel with Clear button and toggleable Debug Mode
displaying raw YOLO candidates (detected/tracked/ghost/below-threshold) alongside Decision Layer analysis.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional
import time

import cv2

from src.combat.reach_calibrator import resolve_player_screen_anchor
from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, tr
from src.gui.qt_compat import (
    QAbstractItemView,
    QCheckBox,
    QColor,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    Qt,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    Signal,
)


_STATUS_COLORS = {
    "detected": "#4ade80",
    "tracked": "#38bdf8",
    "ghost": "#fb923c",
    "below_threshold": "#9ca3af",
}


class LogDebugWidget(QWidget):
    """Tab widget combining history log controls, YOLO raw table, and Decision Layer readout."""

    debug_mode_changed = Signal(bool)
    cleared = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._debug_mode: bool = False
        self._last_decision_sig: Optional[tuple] = None
        self._last_yolo_sig: Optional[tuple] = None

        self._init_ui()
        self.retranslate_ui()
        self._lang_handler = lambda _: self._on_language_changed()
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

    def _on_language_changed(self) -> None:
        try:
            self.retranslate_ui()
        except RuntimeError:
            self.cleanup()

    def cleanup(self) -> None:
        """Unsubscribe global event bus listeners when widget closes."""
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # 1. Top Toolbar: Clear, Debug Mode toggle, Auto Scroll, Live latency summary
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.btn_clear = QPushButton()
        self.btn_clear.setFixedHeight(28)
        self.btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_clear.setStyleSheet(
            "background-color: #2c2f38; color: #f3f4f6; border: 1px solid #4b5563; "
            "border-radius: 4px; font-size: 12px; padding: 2px 12px;"
        )
        self.btn_clear.clicked.connect(self.clear_logs)
        toolbar.addWidget(self.btn_clear)

        self.btn_debug_mode = QPushButton()
        self.btn_debug_mode.setCheckable(True)
        self.btn_debug_mode.setFixedHeight(28)
        self.btn_debug_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._apply_debug_btn_style(False)
        self.btn_debug_mode.toggled.connect(self._on_debug_toggled)
        toolbar.addWidget(self.btn_debug_mode)

        self.btn_save_frame = QPushButton()
        self.btn_save_frame.setFixedHeight(28)
        self.btn_save_frame.clicked.connect(self.save_capture_frame)
        toolbar.addWidget(self.btn_save_frame)

        self.chk_auto_scroll = QCheckBox()
        self.chk_auto_scroll.setChecked(True)
        self.chk_auto_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_auto_scroll.setStyleSheet("color: #d1d5db; font-size: 12px;")
        toolbar.addWidget(self.chk_auto_scroll)

        toolbar.addStretch()

        self.lbl_stats = QLabel("YOLO: 0.0 ms | Raw: 0 | Valid: 0")
        self.lbl_stats.setStyleSheet("color: #9ca3af; font-size: 12px; font-family: Consolas, monospace;")
        toolbar.addWidget(self.lbl_stats)
        root.addLayout(toolbar)

        # 2. Main Vertical Splitter: Debug Split (top, hidden when Debug Mode OFF) + Event Log (bottom)
        self.main_splitter = QSplitter(Qt.Orientation.Vertical, self)

        # 2a. Horizontal Debug Split: Left Raw YOLO | Right Decision Analysis
        self.debug_splitter = QSplitter(Qt.Orientation.Horizontal, self.main_splitter)

        self.group_yolo = QGroupBox(self.debug_splitter)
        yolo_layout = QVBoxLayout(self.group_yolo)
        yolo_layout.setContentsMargins(6, 10, 6, 6)

        self.yolo_table = QTableWidget(0, 6, self.group_yolo)
        self.yolo_table.setHorizontalHeaderLabels(["#", "Class", "Conf", "Status", "BBox", "ΔScreen"])
        self.yolo_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.yolo_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.yolo_table.verticalHeader().setVisible(False)
        self.yolo_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.yolo_table.horizontalHeader().setStretchLastSection(True)
        self.yolo_table.setStyleSheet(
            "QTableWidget { background-color: #14171d; color: #e5e7eb; gridline-color: #272d38; "
            "font-family: Consolas, monospace; font-size: 12px; border: 1px solid #2b313c; }"
            "QHeaderView::section { background-color: #1e232c; color: #cbd5e1; border: 1px solid #2b313c; "
            "font-size: 12px; padding: 3px; }"
        )
        yolo_layout.addWidget(self.yolo_table)

        self.group_decision = QGroupBox(self.debug_splitter)
        dec_layout = QVBoxLayout(self.group_decision)
        dec_layout.setContentsMargins(6, 10, 6, 6)

        self.decision_view = QTextEdit(self.group_decision)
        self.decision_view.setReadOnly(True)
        self.decision_view.setStyleSheet(
            "background-color: #14171d; color: #dbeafe; font-family: Consolas, monospace; "
            "font-size: 12px; border: 1px solid #2b313c;"
        )
        dec_layout.addWidget(self.decision_view)

        self.debug_splitter.addWidget(self.group_yolo)
        self.debug_splitter.addWidget(self.group_decision)
        self.debug_splitter.setStretchFactor(0, 1)
        self.debug_splitter.setStretchFactor(1, 1)
        self.debug_splitter.setVisible(False)

        # 2b. Bottom History Log Panel
        self.group_events = QGroupBox(self.main_splitter)
        ev_layout = QVBoxLayout(self.group_events)
        ev_layout.setContentsMargins(6, 10, 6, 6)

        self.log_view = QTextEdit(self.group_events)
        self.log_view.setReadOnly(True)
        self.log_view.document().setMaximumBlockCount(1500)
        self.log_view.setStyleSheet(
            "background-color: #1a1c21; color: #d1d5db; font-family: Consolas, monospace; border: 1px solid #2b313c;"
        )
        ev_layout.addWidget(self.log_view)

        self.main_splitter.addWidget(self.debug_splitter)
        self.main_splitter.addWidget(self.group_events)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 1)
        root.addWidget(self.main_splitter, 1)

        group_style = (
            "QGroupBox { color: #93c5fd; font-weight: bold; font-size: 12px; border: 1px solid #2b313c; "
            "border-radius: 5px; margin-top: 8px; padding-top: 6px; background-color: #171a21; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
        )
        self.group_yolo.setStyleSheet(group_style)
        self.group_decision.setStyleSheet(group_style)
        self.group_events.setStyleSheet(group_style)

    def _apply_debug_btn_style(self, active: bool) -> None:
        if active:
            self.btn_debug_mode.setStyleSheet(
                "background-color: #1e40af; color: #ffffff; border: 1px solid #60a5fa; "
                "border-radius: 4px; font-weight: bold; font-size: 12px; padding: 2px 12px;"
            )
        else:
            self.btn_debug_mode.setStyleSheet(
                "background-color: #252a34; color: #d1d5db; border: 1px solid #374151; "
                "border-radius: 4px; font-size: 12px; padding: 2px 12px;"
            )

    def is_debug_mode(self) -> bool:
        return self._debug_mode

    def set_debug_mode(self, enabled: bool) -> None:
        self.btn_debug_mode.setChecked(bool(enabled))

    def _on_debug_toggled(self, checked: bool) -> None:
        self._debug_mode = bool(checked)
        self._apply_debug_btn_style(self._debug_mode)
        self.debug_splitter.setVisible(self._debug_mode)
        self._last_decision_sig = None
        self._last_yolo_sig = None
        if self._debug_mode:
            self.refresh_debug_views()
        self.debug_mode_changed.emit(self._debug_mode)

    def retranslate_ui(self) -> None:
        self.btn_clear.setText(tr("logs_ui.clear_btn"))
        self.btn_debug_mode.setText(tr("logs_ui.debug_mode_btn"))
        self.btn_save_frame.setText(tr("logs_ui.save_frame_btn"))
        self.chk_auto_scroll.setText(tr("logs_ui.auto_scroll"))
        self.group_yolo.setTitle(tr("logs_ui.yolo_title"))
        self.group_decision.setTitle(tr("logs_ui.decision_title"))
        self.group_events.setTitle(tr("logs_ui.events_title"))

    def save_capture_frame(self) -> None:
        frame = context.latest_frame
        if frame is None:
            self.append_log(tr("logs_ui.save_frame_missing"))
            return

        original = frame.copy()
        filename = time.strftime("capture-%Y%m%d-%H%M%S.png")
        path, _ = QFileDialog.getSaveFileName(
            self, tr("logs_ui.save_frame_btn"), filename, "PNG (*.png)",
        )
        if not path:
            return
        try:
            if not Path(path).suffix:
                path += ".png"
            ok, encoded = cv2.imencode(".png", original)
            if not ok:
                raise ValueError("PNG encoding failed")
            Path(path).write_bytes(encoded.tobytes())
        except (OSError, ValueError, cv2.error) as exc:
            self.append_log(tr("logs_ui.save_frame_failed", reason=str(exc)))
            return
        self.append_log(tr("logs_ui.save_frame_done", path=Path(path).name))

    def append_log(self, text: str) -> None:
        """Append a single line to the history log view and auto-scroll if enabled."""
        self.log_view.append(text)
        if self.chk_auto_scroll.isChecked():
            sb = self.log_view.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())

    def clear_logs(self) -> None:
        """Clear the history log view without halting runtime tracking."""
        self.log_view.clear()
        self._last_decision_sig = None
        self._last_yolo_sig = None
        self.cleared.emit()

    def refresh_debug_views(self) -> None:
        """Refresh top YOLO/Decision diagnostic panels and emit transition-only history records."""
        raw_list = list(context.raw_yolo_detections)
        valid_cnt = len(context.detected_mobs)
        infer_ms = float(context.yolo_infer_ms or 0.0)
        self.lbl_stats.setText(f"YOLO: {infer_ms:.1f} ms | Raw: {len(raw_list)} | Valid: {valid_cnt}")

        if not self._debug_mode:
            return

        # 1. Populate Raw YOLO Candidates Table
        psx, psy = resolve_player_screen_anchor()
        self.yolo_table.setRowCount(len(raw_list))
        for row, box in enumerate(raw_list):
            x1, y1, x2, y2 = box.bbox
            dx = box.center[0] - psx
            dy = box.center[1] - psy
            id_text = f"#{box.track_id}" if box.track_id else "-"
            values = [
                id_text,
                str(box.class_name),
                f"{box.confidence:.3f}",
                str(box.status),
                f"({x1},{y1})-({x2},{y2})",
                f"({dx:+.0f},{dy:+.0f})",
            ]
            color = QColor(_STATUS_COLORS.get(box.status, "#e5e7eb"))
            for col, text_val in enumerate(values):
                item = QTableWidgetItem(text_val)
                item.setForeground(color)
                self.yolo_table.setItem(row, col, item)

        # 2. Render Structured Decision Analysis Readout
        analysis: Dict[str, Any] = context.get_decision_analysis()
        if not analysis:
            self.decision_view.setPlainText("(No decision telemetry yet — start Capture or Run to populate)")
            return

        lines: List[str] = [
            f"Mode         : {analysis.get('patrol_mode', '-')}  ({analysis.get('execution_mode', '-')})",
            f"State        : {analysis.get('state', '-')}",
            f"Patrol / Face: dir={analysis.get('patrol_dir', '-')} | facing={analysis.get('facing', '-')}",
            f"Minimap Pos  : {analysis.get('player_pos', [0, 0])}  |  Screen Anchor: {analysis.get('player_screen_pos', [0, 0])}",
            f"Platform Span: {analysis.get('platform_bounds')}  (src={analysis.get('bounds_source', '-')})",
            f"Safe Turn X  : {analysis.get('safe_bounds')}",
            (
                f"Entity Counts: raw={analysis.get('raw_candidate_count', 0)}, "
                f"valid={analysis.get('valid_mob_count', 0)}, "
                f"in_reach={analysis.get('in_reach_count', 0)}, "
                f"same_plat={analysis.get('same_platform_count', 0)}, "
                f"items={analysis.get('valid_item_count', len(context.detected_items))}, "
                f"lie_detector={'ALERT' if context.lie_detector_active else 'OK'}"
            ),
            "",
            "Selected Target:",
        ]
        sel = analysis.get("selected_target")
        if isinstance(sel, dict):
            lines.append(
                f"  -> {sel.get('class_name')} ({sel.get('confidence', 0):.3f}) "
                f"dx={sel.get('dx_screen')} dy={sel.get('dy_screen')} "
                f"edge=({sel.get('dx_edge')}, U{sel.get('dy_up')}/D{sel.get('dy_dn')})"
            )
        else:
            lines.append("  -> None")

        skipped = analysis.get("skipped_mobs") or []
        lines.append("")
        lines.append(f"Skipped Mobs ({len(skipped)}):")
        for sk in skipped[:8]:
            lines.append(
                f"  - {sk.get('class_name')} ({sk.get('confidence', 0):.2f}) "
                f"[{sk.get('reason')}] {sk.get('detail', '')}"
            )

        lines.append("")
        lines.append("Emitted / Planned Actions:")
        for act in analysis.get("emitted_actions") or []:
            lines.append(f"  * {act}")

        trial = analysis.get("grinding_trial")
        preview = trial or analysis.get("grinding_preview")
        if preview:
            heading = "Battle-map decision trial:" if trial else "Battle-map decision preview (read-only):"
            stock = preview.get("inventory")
            stock_text = "unobserved"
            if stock:
                hp = stock.get("hp")
                mp = stock.get("mp")
                stock_text = f"HP {hp if hp is not None else '?'} / MP {mp if mp is not None else '?'}"
            lines.extend([
                "",
                heading,
                f"  Map: {preview['map_id'] or '-'} | Waypoint: {preview['waypoint'] or '-'}",
                f"  Action: {preview['action']} | Reason: {preview['reason']}",
                f"  Potion: {preview['potion'] or '-'} | Stock: {stock_text}",
                f"  Recovery attempts: {preview['recovery_attempts']}",
            ])

        self.decision_view.setPlainText("\n".join(lines))

        # 3. Emit zero-spam transition records to bottom Event Log
        stamp = time.strftime("%H:%M:%S")
        dec_sig = (
            analysis.get("patrol_mode"),
            analysis.get("execution_mode"),
            analysis.get("state"),
            analysis.get("patrol_dir"),
            (sel or {}).get("class_name") if isinstance(sel, dict) else None,
            tuple(analysis.get("emitted_actions") or ()),
        )
        if dec_sig != self._last_decision_sig and analysis.get("summary"):
            self._last_decision_sig = dec_sig
            self.append_log(f"[{stamp}] [Decision] {analysis['summary']}")

        if bool(config.get("vision.detection.debug_log_all_candidates", False)):
            yolo_sig = tuple((b.class_name, b.status, round(b.confidence, 2)) for b in raw_list)
            if yolo_sig != self._last_yolo_sig:
                self._last_yolo_sig = yolo_sig
                if raw_list:
                    summary_items = ", ".join(f"{b.class_name}:{b.confidence:.2f}[{b.status}]" for b in raw_list[:6])
                    self.append_log(f"[{stamp}] [YOLO-Raw] ({len(raw_list)}) {summary_items}")
