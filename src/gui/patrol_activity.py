"""Read-only detail page within the efficiency tab. Never polls a game or a file."""
from __future__ import annotations

from src.gui.patrol_efficiency import _label, _set, amount, duration, text
from src.gui.qt_compat import Qt, QtCore as C, QtGui as G, QtWidgets as W

_PARTS = ("combat", "patrol", "supply", "recovery", "wait", "other")
_MAIN = ("actions", "latency", "waiting", "located", "late_rate")
_TABLE = ("dose", "req", "sent", "stock_delta", "press_latency")


def _percent(value):
    return f"{value:.1f}%" if value is not None else "—"


def _seconds(value):
    return f"{value:.2f} s" if value is not None else "—"


def _ratio(value, total):
    return amount(value, short=False)+" / "+amount(total, short=False)


def _latency(row, key):
    p50, p95 = (row.get(key + ending) for ending in ("_p50_ms", "_p95_ms"))
    if p50 is None or p95 is None:
        return "—"
    return f"{p50:,.0f} / {p95:,.0f} ms"


class _Times(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(9)
        self.parts = []
        self.setAccessibleName(text("control_seconds"))

    def paintEvent(self, event):
        painter = G.QPainter(self)
        try:
            area = C.QRectF(self.rect())
            path = G.QPainterPath()
            radius = 0 if self.theme.pixel else self.height()/2
            path.addRoundedRect(area, radius, radius)
            painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
            painter.setClipPath(path)
            painter.fillRect(area, G.QColor(self.theme.low))
            x = offset = 0
            for fraction, color in self.parts:
                offset += fraction
                end = round(self.width()*min(offset, 1))
                if end > x:
                    painter.fillRect(C.QRect(x, 0, end-x, self.height()), G.QColor(color))
                x = end
        finally:
            painter.end()


class ActivityPanel(W.QFrame):
    """Bounded, responsive cards. All totals use the current segment only."""
    def __init__(self, theme):
        super().__init__()
        self.setObjectName("activityCard")
        self.setMinimumHeight(192)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(12, 8, 12, 8)
        body.setSpacing(5)
        self.metrics, self.legend, self.table = [], [], []
        head = W.QHBoxLayout()
        for _ in _MAIN:
            col = W.QVBoxLayout()
            col.setSpacing(2)
            pair = _label(), _label(15, True)
            self.metrics.append(pair)
            for label in pair:
                col.addWidget(label)
            head.addLayout(col, 1)
        body.addLayout(head, 2)
        self.timeline = _Times()
        body.addWidget(self.timeline)
        legend = W.QHBoxLayout()
        for _ in _PARTS:
            field = _label()
            self.legend.append(field)
            legend.addWidget(field, 1)
        body.addLayout(legend)
        line = W.QFrame()
        line.setFixedHeight(1)
        self.rule = line
        body.addWidget(line)
        table = W.QGridLayout()
        table.setVerticalSpacing(2)
        for i in range(3):
            cells = [_label(13 if i else 12, bool(i)) for _ in _TABLE]
            self.table.append(cells)
            for j, cell in enumerate(cells):
                if j:
                    cell.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.addWidget(cell, i, j)
        for j, stretch in enumerate((8, 12, 13, 22, 32)):
            table.setColumnStretch(j, stretch)
        body.addLayout(table, 3)
        self.apply_theme(theme)

    def apply_theme(self, t):
        self.setStyleSheet(f"QFrame#activityCard {{background:{t.panel};border:1px solid {t.line};"
                           f"border-radius:{3 if t.pixel else 9}px;}}")
        self.timeline.theme = t
        self.colors = (t.accent, t.info, t.warn, t.danger, t.muted, t.disabled)
        self.rule.setStyleSheet("background:"+t.line)
        for caption, reading in self.metrics:
            caption.setStyleSheet("color:"+t.muted)
            reading.setStyleSheet("font-size:15px;font-weight:bold;color:"+t.text)
        for field, color in zip(self.legend, self.colors):
            field.setStyleSheet("color:"+(t.muted if color == t.disabled else color))
        for field in self.table[0]:
            field.setStyleSheet("color:"+t.muted)
        for row, shade in zip(self.table[1:], (t.danger, t.info)):
            row[0].setStyleSheet("font-size:13px;font-weight:bold;color:"+shade)

    def display(self, report):
        a, c, e = (report.get(k, {}) for k in ("activity", "combat", "earnings"))
        period = e.get("elapsed_sec" if report.get("offline") else "active_sec")
        actions = c.get("sent") if a.get("executions") else None
        rate = f"{60*actions/period:.1f}" if period and actions is not None else "—"
        fields = (
            (rate, text("over_time")),
            (_latency(a, "first_press"), text("timing_note")+"  ·  n="+amount(a.get("first_press_n"))),
            (_percent(a.get("wait_pct")), text("wait_note")+"\n"+_seconds(a.get("target_wait_sec"))+
             " / "+_seconds(a.get("wait_assessed_sec"))),
            (_percent(a.get("located_pct")), _ratio(a.get("located_frames"), a.get("position_frames"))),
            (_percent(a.get("late_scan_pct")), _ratio(a.get("late_scans"), a.get("scan_frames"))),
        )
        for (title, field), key, (value, tooltip) in zip(self.metrics, _MAIN, fields):
            _set(title, text(key), tooltip)
            _set(field, value, tooltip)
        total = a.get("observed_sec") or 0.
        tooltip = [text("time_note")]
        self.timeline.parts = []
        for key, color, field in zip(_PARTS, self.colors, self.legend):
            seconds = a.get(key + "_sec")
            part = (seconds or 0)/total if total else 0.
            legend = text("parts_"+key)
            tip = legend+"  "+_seconds(seconds)
            tooltip.append(tip)
            _set(field, legend+"  "+(_percent(part*100) if total else "—"), tip)
            self.timeline.parts.append((part, color))
        self.timeline.setToolTip("\n".join(tooltip))
        self.timeline.update()
        for cell, name in zip(self.table[0], _TABLE):
            _set(cell, text(name), text("stock_note") if name == "stock_delta" else "")
        for row, key in zip(self.table[1:], ("hp", "mp")):
            latency = key+"_request_to_press"
            _set(row[0], key.upper())
            for cell, field in zip(row[1:4], ("requests", "sent", "consumed")):
                _set(cell, amount(a.get(key+"_"+field)), text("stock_note") if field == "consumed" else "")
            _set(row[4], _latency(a, latency), text("press_latency")+"  ·  n="+amount(a.get(latency+"_n")))
        if not a.get("decisions"):
            return text("insufficient")
        return "   ·   ".join([text("control_seconds")+"  "+duration(total),
                                text("issued")+"  "+amount(a.get("decisions"), short=False),
                                text("planned")+"  "+amount(c.get("planned")),
                                text("pending")+"  "+amount(c.get("pending")),
                                text("interrupted")+"  "+amount(a.get("interruptions"))])
