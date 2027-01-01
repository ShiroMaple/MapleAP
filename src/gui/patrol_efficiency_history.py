"""Local run comparison. User edits never replace the original readings."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from threading import Event

from src.core.config import config
from src.earnings import history
from src.earnings.report import role_key
from src.earnings.settlement import apply_settlement, SettlementError
from src.gui.patrol_efficiency import EfficiencyPanel, text, duration, amount
from src.gui.patrol_tasks import run_task
from src.gui.patrol_theme import MAPLE, symbol, window_close_button
from src.gui.qt_compat import Qt, QtCore, QtWidgets as W
from src.gui.theme import make_ui_font


def _load(root, profile):
    rows = []
    for report, items in history.recent(root, profile):
        try:
            values = apply_settlement(report["earnings"], items)
        except SettlementError:
            values, items = report["earnings"], None
        rows.append((report, items, values))
    return rows


def _stamp(stamp):
    try:
        return datetime.fromtimestamp(stamp).strftime("%m-%d %H:%M:%S")
    except (ValueError, OverflowError, OSError):
        return "—"


def _mode(r):
    return " · ".join([text(r["mode"]), text("use" if r["execute"] else "dry")]
                      + ([text("offline")] if r.get("offline") else []))


def _difference(rows, index):
    report, _, current = rows[index]
    if not report.get("role_key"):
        return text("start_note") if report.get("offline") else text("unassigned")
    for other, _, previous in rows[index+1:]:
        if report["role_key"] != other.get("role_key"):
            continue
        if any(report[k] != other[k] for k in ("profile", "mode", "execute", "offline")):
            continue
        delta = []
        for key, name in (("exp_per_hour", "xp"), ("meso_per_hour", "money"), ("net_per_hour", "net")):
            a, b = current.get(key), previous.get(key)
            if a is not None and b is not None:
                delta.append(text(name)+" "+amount(a-b, signed=True))
        if delta:
            return text("vs")+"  "+_stamp(other["started_at"])+"   ·   "+"    ".join(delta)
        break
    return text("ledger")


def _import(path, root, selection, profile, cancel):
    from src.earnings.offline import analyze_recording, AnalysisError
    try:
        report = analyze_recording(path, selection=selection, profile=profile, cancel=cancel)
        if cancel.is_set():
            return None, "cancelled"
        try:
            history.save_report(root, report)
        except ValueError:
            if not any(r["id"] == report["id"] for r, _ in history.recent(root, selection)):
                raise
            return report["id"], "duplicate"
        return report["id"], ""
    except AnalysisError as exc:
        return None, exc.reason


class HistoryDialog(W.QDialog):
    def __init__(self, parent, selection, *, root=None):
        super().__init__(parent)
        self.selection = selection
        self.generation = 0
        self.root = Path(root) if root is not None else history.directory()
        self.theme = t = getattr(getattr(parent, "appearance", None), "theme", MAPLE)
        self.setFont(make_ui_font(pixel_size=13))
        self.setPalette(t.palette())
        self.setWindowTitle(text("compare")+"  ·  "+selection)
        self.setWindowIcon(symbol("activity", t.accent))
        self.resize(955, 686)
        self.setMinimumSize(650, 518)
        self.rows, self.all_rows = [], []
        self.job = None
        self.focus_id = None
        self.duplicate_id = None
        identity = getattr(parent, "_identity", None)
        from src.gui.patrol_preview_meter import current_character
        self.role = role_key(selection, current_character(parent, identity))
        body = W.QVBoxLayout(self)
        body.setContentsMargins(16, 14, 16, 14)
        body.setSpacing(9)
        head = W.QHBoxLayout()
        self.filter = W.QComboBox()
        self.filter.setAccessibleName(text("role"))
        self.filter.setMaximumWidth(154)
        self.filter.currentIndexChanged.connect(self.filter_rows)
        head.addWidget(self.filter)
        self.info = W.QLabel()
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:"+t.muted)
        head.addWidget(self.info, 1)
        self.load_video = W.QPushButton(text("file"))
        self.load_video.clicked.connect(self.choose_folder)
        from src.earnings import HUD_SELECTIONS
        self.load_video.setVisible(selection in HUD_SELECTIONS)
        self.edit = W.QPushButton(text("settle"))
        self.edit.clicked.connect(self.edit_selected)
        self.refresh = W.QPushButton(text("refresh"))
        self.refresh.clicked.connect(self.reload)
        self.close_button = window_close_button(self)
        for b in (self.refresh, self.load_video, self.edit, self.close_button):
            b.setMinimumHeight(32)
            b.setAutoDefault(False)
            head.addWidget(b)
        body.addLayout(head)
        self.table = W.QTableWidget(0, 9)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setHorizontalHeaderLabels([text(k) for k in
                    ("time", "role", "mode", "clock", "xp", "wallet", "money", "net", "v")])
        self.table.horizontalHeaderItem(0).setToolTip(text("start_note"))
        self.table.setStyleSheet("QTableWidget {background:"+t.panel+"; alternate-background-color:"+t.low+
            "; color:"+t.text+"; border:1px solid "+t.line+"; border-radius:7px; }"
            "QTableWidget::item {padding: 4px 8px;} QTableWidget::item:selected {background:"+t.tint+
            "; color:"+t.accent+";} QHeaderView::section {background:"+t.low+"; color:"+t.muted+
            "; border:none; padding:7px; font-size:12px;}")
        self.table.currentCellChanged.connect(self.select)
        self.table.cellDoubleClicked.connect(lambda *_: self.edit_selected())
        body.addWidget(self.table, 4)
        self.panel = EfficiencyPanel(history=True)
        self.panel.apply_theme(t)
        body.addWidget(self.panel, 6)
        self.reload()

    def _busy(self, value):
        self.table.setEnabled(not value)
        self.filter.setEnabled(not value)
        self.refresh.setEnabled(not value)
        self.edit.setEnabled(not value and 0 <= self.table.currentRow() < len(self.rows))
        self.load_video.setEnabled(not value or self.job is not None)
        self.load_video.setText(text("cancel" if self.job is not None else "file"))

    def reload(self):
        self.generation += 1
        self._busy(True)
        self.info.setText(text("loading"))
        root, profile = self.root, self.selection
        run_task(self.generation, lambda: _load(root, profile), self._ready)

    def _ready(self, generation, rows, error):
        if generation != self.generation:
            return
        self.all_rows = rows or []
        selected = self.filter.currentData() or "*"
        keys = list(dict.fromkeys(r.get("role_key", "") for r, _, _ in self.all_rows))
        with QtCore.QSignalBlocker(self.filter):
            self.filter.clear()
            self.filter.addItem(text("roles"), "*")
            for key in keys:
                self.filter.addItem(self._display_role(key), key or "?")
            self.filter.setCurrentIndex(max(0, self.filter.findData(selected)))
        self.filter.setVisible(len(keys) > 1)
        self.filter_rows(error=error)

    def _display_role(self, key):
        if not key:
            return text("unassigned")
        return text("same_role") if key == self.role else "#"+key[:6].upper()

    def filter_rows(self, *_args, error=None):
        selected = self.filter.currentData() or "*"
        self.rows = [item for item in self.all_rows if selected == "*" or item[0].get("role_key", "?") == selected]
        row = 0
        with QtCore.QSignalBlocker(self.table):
            self.table.setRowCount(len(self.rows))
            for n, (report, items, e) in enumerate(self.rows):
                if report["id"] == self.focus_id:
                    row = n
                cells = (_stamp(report["started_at"]), self._display_role(report.get("role_key")),
                         _mode(report), duration(e["active_sec"]),
                         amount(e.get("exp_per_hour")), amount(e.get("meso_change"), signed=True),
                         amount(e.get("meso_per_hour"), signed=True), amount(e.get("net_per_hour"), signed=True),
                         report["version"])
                for j, val in enumerate(cells):
                    item = W.QTableWidgetItem(val)
                    item.setToolTip(val)
                    if j in (3, 4, 5, 6, 7):
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(n, j, item)
            if self.rows:
                self.table.setCurrentCell(row, 0)
        self._busy(False)
        if not self.rows:
            self.info.setText(text("load_failed" if error else "empty"))
            self.panel.present(None)
        else:
            self.select(row)

    def select(self, row, *_):
        if not 0 <= row < len(self.rows):
            self.edit.setEnabled(False)
            return
        report, items, values = self.rows[row]
        self.focus_id = report["id"]
        self.panel.present(report, values)
        self.info.setText(_difference(self.rows, row) if items is not None else text("read_error"))
        if self.duplicate_id == report["id"] and items is not None:
            self.info.setText(text("duplicate"))
            self.duplicate_id = None
        self.edit.setEnabled(items is not None and self.job is None)

    def edit_selected(self):
        from src.gui.patrol_settlement_dialog import SettlementDialog
        index = self.table.currentRow()
        if self.job or not 0 <= index < len(self.rows):
            return
        report, items, _ = self.rows[index]
        if items is None:
            return
        dialog = SettlementDialog(self, report["earnings"], items, profile=report["profile"])
        accepted = dialog.exec() == W.QDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted:
            try:
                history.save_items(self.root, report, dialog.value)
            except (OSError, ValueError, TypeError, RecursionError):
                W.QMessageBox.warning(self, text("settle"), text("invalid"))
            self.reload()

    def choose_folder(self):
        if self.job is not None:
            self.job.set()
            self.load_video.setEnabled(False)
            return
        path = W.QFileDialog.getExistingDirectory(self, text("file"), str(self.root.parent))
        if path:
            self.analyze(Path(path))

    def analyze(self, path):
        selection, root = self.selection, self.root
        profile = config.profile_data(selection)
        self.job = cancel = Event()
        self.generation += 1
        self._busy(True)
        self.info.setText(text("calculating"))
        run_task(self.generation, lambda: _import(path, root, selection, profile, cancel), self._analysed)

    def _analysed(self, generation, result, error):
        if generation != self.generation:
            return
        self.job = None
        self._busy(False)
        key, reason = result or (None, "")
        if key:
            with QtCore.QSignalBlocker(self.filter):
                self.filter.setCurrentIndex(0)
            if reason == "duplicate":
                self.duplicate_id = key
            self.focus_id = key
            self.reload()
        elif reason == "cancelled":
            self.select(self.table.currentRow())
            if not self.rows:
                self.info.setText(text("empty"))
        else:
            self.info.setText(text("load_failed")+"  ·  "+(reason or error))

    def done(self, result):
        self.generation += 1
        if self.job:
            self.job.set()
        super().done(result)
