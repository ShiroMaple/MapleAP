"""Responsive read-only rates shared by the live tab and the history window."""
from __future__ import annotations

from src.core.i18n import i18n, tr
from src.gui.patrol_dashboard import FieldLabel
from src.gui.patrol_theme import MAPLE
from src.gui.qt_compat import Qt, QtCore as C, QtGui as G, QtWidgets as W, Signal
from src.gui.theme import make_ui_font


def text(key):
    return tr("efficiency." + key)


def duration(seconds):
    if seconds is None:
        return "—"
    total = max(0, round(seconds))
    h, rest = divmod(total, 3600)
    return (f"{h}:" if h else "") + f"{rest // 60:02}:{rest % 60:02}"


def amount(value, *, signed=False, short=True):
    if value is None:
        return "—"
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    value = abs(value)
    if short:
        lang = i18n.current_language
        steps = ((1e9, "B"), (1e6, "M"), (1e3, "k")) if lang == "en_US" else (
            (1e8, "億" if lang == "zh_TW" else "亿"), (1e4, "萬" if lang == "zh_TW" else "万"))
        for scale, token in steps:
            if value >= scale:
                return f"{sign}{value/scale:,.2f}{token}"
    return f"{sign}{value:,.0f}"


def _label(px=12, bold=False):
    field = FieldLabel()
    field.setTextFormat(Qt.TextFormat.PlainText)
    field.setFont(make_ui_font(pixel_size=px, bold=bold))
    field.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
    field.setMinimumWidth(1)
    return field


def _set(field, message, tooltip=""):
    if field.text() != message:
        field.setText(message)
    field.setToolTip(tooltip or message)


def rate_series(rows, name):
    """A trailing minute of observed deltas. No slope across a missing interval."""
    segments, segment, samples = [], [], []
    channels = {"exp_gain": "exp", "exp_percent_gain": "percent", "meso_change": "meso"}
    channel = channels.get(name, name)
    rate, gap = channel + "_rate", channel + "_gap"
    if any(rate in item for item in rows):
        # Current reports compute the minute rate before compression, using
        # actual observations of this channel only. An absent key belongs to
        # another channel, whereas a null value is an explicit interruption.
        for item in rows:
            if rate not in item:
                continue
            if item.get(gap) or item[rate] is None:
                if segment:
                    segments.append(segment)
                segment = []
            if item[rate] is not None:
                segment.append((item["t"], item[rate]))
        if segment:
            segments.append(segment)
        return segments
    # Legacy reports contain cumulative values only. Do not use a baseline
    # outside the minute or bridge an interval with no comparable readings.
    for item in rows:
        at, total = item["t"], item.get(name)
        if item.get("gap") or total is None:
            if segment:
                segments.append(segment)
            segment, samples = [], []
        if total is None:
            continue
        while samples and samples[0][0] < at-60:
            samples.pop(0)
        if not samples and segment:
            segments.append(segment)
            segment = []
        samples.append((at, total))
        if len(samples) > 1 and at > samples[0][0]:
            segment.append((at, 3600*(total-samples[0][1])/(at-samples[0][0])))
    if segment:
        segments.append(segment)
    return segments


class _Trend(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(28)
        self.setMaximumHeight(100)
        self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Expanding)
        self.segments = []
        self.color = MAPLE.accent
        self.parts = []
        self.hint = ""
        self.setMouseTracking(True)

    def display(self, rows, key, color, *, hint="", parts=()):
        segments = rate_series(rows, key)
        if (segments, color, hint, parts) != (self.segments, self.color, self.hint, self.parts):
            self.segments, self.color, self.hint, self.parts = segments, color, hint, parts
            self.update()
        self.setToolTip(hint if not segments else text("trend"))

    def mouseMoveEvent(self, event):
        if not self.segments:
            return
        first, last = self.segments[0][0][0], self.segments[-1][-1][0]
        stamp = first + (last-first) * event.position().x() / max(self.width(), 1)
        at, rate = min((pair for segment in self.segments for pair in segment),
                       key=lambda pair: abs(pair[0]-stamp))
        W.QToolTip.showText(event.globalPosition().toPoint(),
                            f"{duration(at)}    {amount(rate, short=False)} / h", self)

    def _breakdown(self, painter, inner):
        count = len(self.parts)
        if inner.height() < 16*count:
            painter.setPen(G.QColor(self.color))
            painter.drawText(inner, Qt.AlignmentFlag.AlignCenter, self.hint)
            return
        high = max(1, *(abs(v or 0) for _, v, _ in self.parts))
        h = inner.height()/count
        for i, (tag, value, color) in enumerate(self.parts):
            cell = C.QRectF(inner.left(), inner.top()+i*h, inner.width(), h)
            painter.setPen(G.QColor(color))
            painter.drawText(cell, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, tag)
            painter.drawText(cell, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             amount(value, signed=True))
            if value and cell.width() >= 260:
                area = cell.adjusted(110, 0, -82, 0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(G.QColor(color))
                painter.drawRoundedRect(C.QRectF(area.left(), area.center().y()-2.5,
                                        max(2., area.width()*abs(value)/high), 5), 2.5, 2.5)

    def paintEvent(self, event):
        inner = C.QRectF(self.rect()).adjusted(4, 5, -5, -5)
        if inner.isEmpty():
            return
        p = G.QPainter(self)
        try:
            p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
            p.setFont(make_ui_font(pixel_size=12))
            if self.parts:
                self._breakdown(p, inner)
                return
            if not self.segments and self.hint:
                p.setPen(G.QColor(self.color))
                p.drawText(inner, Qt.AlignmentFlag.AlignCenter, p.fontMetrics().elidedText(
                    self.hint, Qt.TextElideMode.ElideRight, int(inner.width())))
                return
            grid = G.QColor(self.color)
            grid.setAlpha(48)
            p.setPen(G.QPen(grid, 1., Qt.PenStyle.DotLine))
            for y in (inner.top(), inner.center().y(), inner.bottom()):
                p.drawLine(C.QPointF(inner.left(), y), C.QPointF(inner.right(), y))
            values = [v for seg in self.segments for _, v in seg]
            if not values:
                return
            low, high = min(values), max(values)
            first = self.segments[0][0][0]
            last = self.segments[-1][-1][0]
            color = G.QColor(self.color)
            gradient = G.QLinearGradient(0, inner.top(), 0, inner.bottom())
            wash = G.QColor(color)
            wash.setAlpha(58)
            gradient.setColorAt(0, wash)
            wash.setAlpha(3)
            gradient.setColorAt(1, wash)
            for segment in self.segments:
                points = []
                for at, value in segment:
                    x = inner.left()+inner.width()*(at-first)/(last-first) if last > first else inner.center().x()
                    y = inner.bottom()-inner.height()*(value-low)/(high-low) if high > low else inner.center().y()
                    points.append(C.QPointF(x, y))
                trail = G.QPainterPath(points[0])
                for point in points[1:]:
                    trail.lineTo(point)
                fill = G.QPainterPath(trail)
                fill.lineTo(points[-1].x(), inner.bottom())
                fill.lineTo(points[0].x(), inner.bottom())
                fill.closeSubpath()
                p.fillPath(fill, gradient)
                p.setPen(G.QPen(color, 1.7))
                p.drawPath(trail)
                p.setBrush(color)
                p.drawEllipse(points[-1], 2.5, 2.5)
                p.setBrush(Qt.BrushStyle.NoBrush)
        finally:
            p.end()


class _Card(W.QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("rateCard")
        body = W.QVBoxLayout(self)
        body.setContentsMargins(13, 10, 13, 10)
        body.setSpacing(3)
        header = W.QHBoxLayout()
        self.title, self.recent = _label(13, True), _label()
        self.recent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.title, 5)
        header.addWidget(self.recent, 6)
        body.addLayout(header)
        self.number = _label(25, True)
        body.addWidget(self.number)
        self.chart = _Trend()
        body.addWidget(self.chart, 1)
        self.a, self.b = _label(13, True), _label()
        body.addWidget(self.a)
        body.addWidget(self.b)
        self.bar = W.QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        self.bar.setRange(0, 10000)
        body.addWidget(self.bar)

    def theme(self, theme, color):
        radius = 3 if theme.pixel else 10
        self.setStyleSheet(f"QFrame#rateCard {{background:{theme.panel}; border:1px solid {theme.line};"
                           f"border-radius:{radius}px;}}")
        self.title.setStyleSheet("font-size:13px; font-weight:bold; color:"+theme.text)
        self.number.setStyleSheet("font-size:25px; font-weight:bold; color:"+color)
        self.a.setStyleSheet("font-size:13px; font-weight:bold; color:"+theme.text)
        self.b.setStyleSheet("color:"+theme.muted)
        self.recent.setStyleSheet("color:"+theme.muted)
        self.bar.setStyleSheet(f"QProgressBar {{ background:{theme.low}; border:none; border-radius:2px; }}"
                               f"QProgressBar::chunk {{ background:{color}; border-radius:2px; }}")


class EfficiencyPanel(W.QWidget):
    """A zero-hint tab. Even a very small preview must keep its original geometry."""
    history_requested = Signal()

    def __init__(self, *, history=False):
        super().__init__()
        self.report = self.adjusted = None
        self.tracking = True
        self.history = history
        self.theme = MAPLE
        self.setFont(make_ui_font(pixel_size=13))
        root = W.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = W.QScrollArea()
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        root.addWidget(scroll)
        inner = self.inner = W.QWidget()
        inner.setObjectName("ratesBackground")
        inner.setMinimumSize(395, 252 if history else 286)
        scroll.setWidget(inner)
        body = W.QVBoxLayout(inner)
        body.setContentsMargins(8, 7, 8, 7)
        body.setSpacing(7)
        title = W.QHBoxLayout()
        self.status = _label(13, True)
        title.addWidget(self.status, 1)
        self.meter = W.QPushButton()
        self.meter_pause = W.QPushButton()
        for button in (self.meter_pause, self.meter):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.hide()
            title.addWidget(button)
        self.details = W.QPushButton()
        self.details.setCheckable(True)
        self.details.setCursor(Qt.CursorShape.PointingHandCursor)
        self.details.toggled.connect(self._page)
        self.activity = None
        title.addWidget(self.details)
        self.open_history = W.QPushButton()
        self.open_history.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_history.setVisible(not history)
        self.open_history.clicked.connect(self.history_requested)
        title.addWidget(self.open_history)
        body.addLayout(title)
        self.xp, self.cash = _Card(), _Card()
        pair = W.QHBoxLayout()
        pair.setSpacing(8)
        pair.addWidget(self.xp, 1)
        pair.addWidget(self.cash, 1)
        body.addLayout(pair, 1)
        self.body = body
        self.fight = W.QFrame()
        self.fight.setObjectName("rateCombat")
        strip = W.QHBoxLayout(self.fight)
        strip.setContentsMargins(10, 7, 10, 7)
        strip.setSpacing(5)
        self.cols = []
        for _ in range(5):
            col = W.QVBoxLayout()
            col.setSpacing(1)
            title, value = _label(), _label(15, True)
            col.addWidget(title)
            col.addWidget(value)
            strip.addLayout(col, 1)
            self.cols.append((title, value))
        body.addWidget(self.fight)
        self.note = _label()
        body.addWidget(self.note)
        self.apply_theme(self.theme)

    def sizeHint(self):
        return C.QSize(0, 0)

    def minimumSizeHint(self):
        return C.QSize(0, 0)

    def apply_theme(self, theme):
        self.theme = theme
        self.setPalette(theme.palette())
        self.inner.setStyleSheet("QWidget#ratesBackground {background:"+theme.desk+";}")
        self.xp.theme(theme, theme.accent)
        self.cash.theme(theme, theme.warn)
        if self.activity is not None:
            self.activity.apply_theme(theme)
        self.status.setStyleSheet("color:"+theme.accent)
        self.note.setStyleSheet("color:"+theme.muted)
        self.fight.setStyleSheet(
            f"QFrame#rateCombat {{background:{theme.panel}; border:1px solid {theme.line};"
            f"border-radius:{3 if theme.pixel else 8}px;}}")
        for title, value in self.cols:
            title.setStyleSheet("color:"+theme.muted)
            value.setStyleSheet("font-size:16px; font-weight:bold; color:"+theme.text)
        self.refresh()

    def _page(self, details):
        if details and self.activity is None:
            from .patrol_activity import ActivityPanel
            self.activity = ActivityPanel(self.theme)
            self.body.insertWidget(2, self.activity, 1)
        if self.activity is not None:
            self.activity.setVisible(details)
        self.body.setStretch(1, 0 if details else 1)
        self.xp.setVisible(not details)
        self.cash.setVisible(not details)
        self.refresh()

    def present(self, report, adjusted=None):
        self.report, self.adjusted = report, adjusted
        if report and report.get("mode") == "preview":
            self.details.setChecked(False)
        self.refresh()

    def refresh(self):
        self.open_history.setText(text("history"))
        self.details.setText(text("earn_tab" if self.details.isChecked() else "fight_tab"))
        r = self.report or {}
        preview_only = r.get("mode") == "preview"
        self.details.setVisible(not preview_only)
        self.fight.setVisible(not preview_only)
        e = self.adjusted or r.get("earnings", {})
        q = e.get("quality", {})
        reader, combat = r.get("reader", {}), r.get("combat", {})
        self.fight.setToolTip(text("disclaimer"))
        for (title, num), (key, field) in zip(self.cols, (
                ("attack", "sent"), ("drop", "hp_drop"), ("other", "action_only"),
                ("obscured", "occluded"), ("ambiguous", "ambiguous"))):
            _set(title, text(key), text("disclaimer"))
            _set(num, amount(combat.get(field)), text("disclaimer"))
        if not r:
            status = text("cold" if self.tracking else "disabled")
        else:
            parts = [text("offline" if r.get("offline") else "summary" if r.get("final") else
                          "paused" if e.get("paused") else "active"), duration(e["active_sec"]),
                     text(r["mode"]), text("use" if r["execute"] else "dry")]
            if q.get("small_sample"):
                parts.append(text("few"))
            if q.get("partial") and q.get("confirmed"):
                parts.append(text("gap"))
            status = "   ·   ".join(parts)
        _set(self.status, status)
        if self.details.isChecked() and self.activity is not None:
            _set(self.note, self.activity.display(r), text("time_note")+"\n"+text("stock_note"))
            return
        points = e.get("trend", [])
        progress = e.get("exp_percent")
        _set(self.xp.title, text("xp"))
        _set(self.xp.recent, text("last")+"  "+amount(e.get("exp_per_hour_5m")))
        _set(self.xp.number, amount(e.get("exp_per_hour")), amount(e.get("exp_per_hour"), short=False))
        self.xp.chart.display(points, "exp_gain", self.theme.accent,
                              hint=text("xp_wait" if reader.get("enabled") and not r.get("final") else "unknown"))
        _set(self.xp.a, text("gain")+"  "+amount(e.get("exp_gain"), signed=True, short=False))
        progress_text = (f"{progress:.2f}%" if progress is not None else "—")
        if e.get("level") is not None:
            progress_text = f"Lv. {e['level']}  ·  "+progress_text
        eta = duration(e.get("eta_sec"))
        _set(self.xp.b, progress_text+"   ·   "+text("next")+"  "+eta,
             "EXP "+amount(e.get("exp"), short=False)+"   ·   "+text("next")+"  "+eta)
        self.xp.bar.setValue(round((progress or 0)*100))
        self.xp.bar.setToolTip(progress_text)
        net = e.get("net_estimate") is not None
        manual = e.get("wallet_source") in ("manual_range", "manual_change")
        _set(self.cash.title, text("net" if net else "money"))
        _set(self.cash.recent, text("manual_money") if manual else
             text("last")+"  "+amount(e.get("meso_per_hour_5m"), signed=True))
        rate = e.get("net_per_hour" if net else "meso_per_hour")
        _set(self.cash.number, amount(rate, signed=True), amount(rate, signed=True, short=False))
        wallet_status = reader.get("wallet_status")
        if not wallet_status and reader.get("skipped_shape") and not reader.get("prepared"):
            wallet_status = "shape"
        hint = (text("wallet_"+wallet_status)
                if wallet_status in ("inventory", "field", "digit", "hud", "shape", "calibrate") else None)
        parts = []
        if net or manual:
            deduction = e.get("deducted_cost")
            parts = [(text("wallet"), e.get("meso_change"), self.theme.text),
                     (text("price"), e.get("added_drop_value"), self.theme.good),
                     (text("cost"), -deduction if deduction is not None else None, self.theme.danger)]
        waiting = wallet_status == "read" and not r.get("final")
        self.cash.chart.display([] if parts else points, "meso_change", self.theme.warn,
                                parts=parts, hint=text("manual_money" if parts else "xp_wait" if waiting else "unknown"))
        wallet = text("wallet")+"  "+amount(e.get("meso_change"), signed=True, short=False)
        balance = text("latest")+"  "+amount(e.get("meso"), short=False)
        _set(self.cash.a, text("earn")+"  "+amount(e["net_estimate"], signed=True, short=False)
             if net else wallet, wallet+"   ·   "+balance)
        if e.get("settlement_status") in ("complete", "unpriced"):
            info = "   ·   ".join([text("price")+"  "+amount(e.get("drop_value")),
                                  text("cost")+"  "+amount(e.get("consumption_cost"))])
            if not net:
                info = text("no_price")+"  ·  "+info
        elif hint and not manual and (e.get("meso_change") is None or not r.get("final")):
            info = hint
        elif e.get("settlement_status") == "wallet_gap" or q.get("meso_partial") and not manual:
            info = text("wallet_partial")
        elif e.get("meso_change") is None:
            info = text("wallet_read") if wallet_status == "read" else text("money_wait")
        else:
            info = balance if not manual else wallet
        _set(self.cash.b, info)
        cov = e.get("active_sec") if manual else q.get("meso_coverage_sec")
        fraction = min(1., (cov or 0)/(e.get("active_sec" if manual else "elapsed_sec") or 1))
        self.cash.bar.setValue(round(10000*fraction))
        self.cash.bar.setToolTip(text("coverage")+"  "+duration(cov))
        if r:
            note = "   ·   ".join((text("samples")+"  "+str(q.get("confirmed") or 0)+"/"+str(q.get("samples") or 0),
                                   "EXP "+duration(q.get("exp_coverage_sec")),
                                   text("wallet")+" "+duration(cov),
                                   text("read_time")+f" {(reader.get('read_mean_ms') or 0):.2f} ms",
                                   text("skips")+" "+str(reader.get("skipped_load") or 0)))
            if not reader.get("enabled"):
                note = text("manual_only")
        else:
            note = text("ledger")
        _set(self.note, note, note+"\n"+text("preview_no_commands" if preview_only else "ledger"))
