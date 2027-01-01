"""Pure layout dashboard widget for live patrol preview and telemetry."""
from __future__ import annotations

from src.core.i18n import tr
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets
from src.gui.patrol_theme import MAPLE, Theme, symbol, tone, ui_image
from src.gui.theme import MIN_UI_FONT_PX, make_ui_font

_IGNORED = QtWidgets.QSizePolicy.Policy.Ignored
_PREFERRED = QtWidgets.QSizePolicy.Policy.Preferred
_FIXED = QtWidgets.QSizePolicy.Policy.Fixed


class FieldLabel(QtWidgets.QLabel):
    """Preserve the actual feedback text and ellipsize only its visual representation."""

    def paintEvent(self, event):
        if self.fontMetrics().horizontalAdvance(self.text()) <= self.contentsRect().width():
            super().paintEvent(event)
            return
        painter = QtGui.QPainter(self)
        painter.setPen(self.palette().windowText().color())
        short = painter.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width())
        painter.drawText(self.contentsRect(), self.alignment(), short)
        painter.end()

    def event(self, event):
        if (event.type() == QtCore.QEvent.Type.ToolTip and not self.toolTip()
                and self.fontMetrics().horizontalAdvance(self.text()) > self.width()):
            QtWidgets.QToolTip.showText(event.globalPos(), self.text(), self)
            return True
        return super().event(event)


def _make_label(
    name: str,
    pixel_size: int = MIN_UI_FONT_PX,
    *,
    bold: bool = False,
    mono: bool = False,
    word_wrap: bool = False,
    align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
    h_policy: QtWidgets.QSizePolicy.Policy = _IGNORED,
    v_policy: QtWidgets.QSizePolicy.Policy = _FIXED,
) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel() if word_wrap else FieldLabel()
    lbl.setObjectName(name)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setWordWrap(word_wrap)
    lbl.setAlignment(align)
    lbl.setSizePolicy(h_policy, v_policy)
    font = make_ui_font("Menlo" if mono else "Segoe UI", pixel_size, bold=bold)
    if mono:
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
    lbl.setFont(font)
    return lbl


def _make_divider() -> QtWidgets.QFrame:
    line = QtWidgets.QFrame()
    line.setObjectName("patrolDashDivider")
    line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
    line.setFixedHeight(1)
    return line


class VitalBar(QtWidgets.QProgressBar):
    """Draw the numeric reading above its track, including the unknown state."""

    def __init__(self, name: str):
        super().__init__()
        self.setObjectName("patrol" + name.title() + "Bar")
        self._hp = name == "HP"
        self.theme = MAPLE
        self.setRange(0, 100)
        self.setValue(0)
        self.setFormat(name + "  —")
        self.setAccessibleName(name)
        self.setFixedHeight(44)
        self.setSizePolicy(_IGNORED, _FIXED)
        self.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX, bold=True))

    def bind_threshold(self, spin, key):
        """Move the existing editors here so dragging and typing share one value."""
        self._spin = spin
        self._dragging = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 15)
        row.setSpacing(5)
        row.addStretch(1)
        self._caption = _make_label("patrolThreshold", MIN_UI_FONT_PX, h_policy=_PREFERRED)
        self._caption.setTextFormat(Qt.TextFormat.PlainText)
        self._caption.setBuddy(spin)
        row.addWidget(self._caption)
        spin.setRange(0, 100)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setKeyboardTracking(False)
        spin.setSuffix("%")
        spin.setFixedWidth(55)
        spin.setSpecialValueText("")
        spin.setAccessibleName(self.accessibleName() + " %")
        row.addWidget(spin)
        key.setMinimumWidth(54)
        key.setMaximumWidth(78)
        row.addWidget(key)
        spin.valueChanged.connect(self.sync_threshold)
        self.sync_threshold()

    def sync_threshold(self):
        self.setCursor(Qt.CursorShape.SizeHorCursor if self._spin.isEnabled() else Qt.CursorShape.ArrowCursor)
        self.setToolTip(str(tr("patrol_controls.threshold_tip")))
        self._spin.setToolTip(self.toolTip())
        self._caption.setText(str(tr("patrol_controls.threshold_label")) + " <" if self._spin.value()
                              else str(tr("patrol_controls.threshold_off")))
        self.update()

    def commit_threshold(self):
        if self._spin.isEnabled() and self._spin.hasFocus():
            self._spin.interpretText()

    def _seek(self, event):
        x = event.position().x() if hasattr(event, "position") else event.pos().x()
        self._spin.setValue(round(100 * (x - 6) / max(1, self.width() - 12)))

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and hasattr(self, "_spin")
                and self._spin.isEnabled()):
            self._dragging = True
            self._seek(event)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if getattr(self, "_dragging", False) and self._spin.isEnabled():
            self._seek(event)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and getattr(self, "_dragging", False):
            self._dragging = False
            if self._spin.isEnabled():
                self._seek(event)
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if hasattr(self, "_spin") and self._spin.isEnabled():
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Down):
                self._spin.stepDown()
                return
            if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Up):
                self._spin.stepUp()
                return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        t = self.theme
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, not t.pixel)
        color = QtGui.QColor("#f16d77" if self._hp else "#5793ef")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.save()
        p.translate(0, 6)
        if self._hp:
            heart = QtGui.QPainterPath(QtCore.QPointF(6, 15))
            heart.cubicTo(-7, 5, 3, 0, 6, 5)
            heart.cubicTo(10, 0, 19, 5, 6, 15)
            p.drawPath(heart)
        else:
            drop = QtGui.QPainterPath(QtCore.QPointF(6, 2))
            drop.cubicTo(-11, 20, 23, 20, 6, 2)
            p.drawPath(drop)
        p.setPen(QtGui.QColor(t.text))
        metric, _, reading = self.text().partition(" ")
        p.drawText(QtCore.QRect(17, 0, 25, 17), Qt.AlignmentFlag.AlignVCenter, metric)
        right = self._caption.x() - 4 if hasattr(self, "_caption") else self.width()
        width = max(0, right - 42)
        value = p.fontMetrics().elidedText(reading.strip(), Qt.TextElideMode.ElideRight, width)
        p.drawText(QtCore.QRect(42, 0, width, 17), Qt.AlignmentFlag.AlignVCenter, value)
        p.restore()
        p.translate(0, 14)
        p.setPen(Qt.PenStyle.NoPen)
        track = QtGui.QColor(color)
        track.setAlpha(60 if t.dark else 45)
        for fill, length in ((track, self.width()), (color, self.width() * max(0, self.value()) // 100)):
            p.setBrush(fill)
            if t.pixel:
                for x in range(0, length, 10):
                    p.drawRect(x, 21, min(9, length - x), 8)
            elif length:
                p.drawRoundedRect(0, 21, length, 6, 3, 3)
        if hasattr(self, "_spin"):
            x = 6 + round((self.width() - 12) * self._spin.value() / 100)
            edge = QtGui.QColor(t.text)
            if not self._spin.isEnabled():
                edge.setAlpha(120)
            p.setPen(QtGui.QPen(edge, 2 if self.hasFocus() else 1))
            p.setBrush(QtGui.QColor(t.panel))
            p.drawRoundedRect(x - 4, 18, 8, 11, 0 if t.pixel else 4, 0 if t.pixel else 4)
            p.setPen(QtGui.QPen(color, 2))
            p.drawLine(x, 21, x, 26)
        p.end()


class PatrolPreview(QtWidgets.QLabel):
    """Show decorative art only when no camera or offline frame is present."""

    def __init__(self):
        super().__init__()
        self.setObjectName("patrolPreview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(_IGNORED, _IGNORED)
        self.setFont(make_ui_font(pixel_size=13))
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.compact = False
        self.art = QtGui.QPixmap()
        self._frame = None
        self.idle = True
        self.frame_badge = ""
        self.evidence = None
        self.radius = 12

    # QTabWidget consults page hints even when the label uses Ignored.
    # A scaled pixmap must never increase the workspace height on the next frame.
    def sizeHint(self):
        return QtCore.QSize(0, 0)

    def minimumSizeHint(self):
        return QtCore.QSize(0, 0)

    def setText(self, text):
        self._frame = None
        super().setText(text)

    def set_frame(self, frame):
        self._frame = frame
        self.setPixmap(frame.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._frame is not None:
            self.set_frame(self._frame)

    def set_scene(self, theme: Theme, compact: bool):
        self.compact = compact
        self.art = ui_image("sakura" if compact else theme.scene)
        self.radius = 6 if theme.pixel else 11
        self.update()

    @staticmethod
    def _paint_badge(painter, chip):
        width = painter.fontMetrics().horizontalAdvance(chip) + 36
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(13, 23, 39, 202))
        painter.drawRoundedRect(12, 12, width, 27, 7, 7)
        painter.setBrush(QtGui.QColor("#e9c078"))
        painter.drawEllipse(21, 23, 6, 6)
        painter.setPen(QtGui.QColor("#ffffff"))
        painter.drawText(QtCore.QRect(33, 12, width - 25, 27), Qt.AlignmentFlag.AlignVCenter, chip)

    def paintEvent(self, event):
        if not self.idle or not self.text() or self.art.isNull():
            super().paintEvent(event)
            if self.evidence and self._frame is not None:
                from src.gui.patrol_evidence import paint_evidence
                area = QtCore.QRectF(self.pixmap().rect())
                area.moveCenter(QtCore.QRectF(self.contentsRect()).center())
                painter = QtGui.QPainter(self)
                try:
                    paint_evidence(painter, area, self.evidence, layers=getattr(self, "evidence_layers", None))
                finally:
                    painter.end()
            if self._frame is not None and self.frame_badge:
                # Overlay on the widget only. Keep the saved capture unchanged.
                painter = QtGui.QPainter(self)
                painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
                self._paint_badge(painter, self.frame_badge)
                painter.end()
            return
        painter = QtGui.QPainter(self)
        clip = QtGui.QPainterPath()
        clip.addRoundedRect(QtCore.QRectF(self.rect()), self.radius, self.radius)
        painter.setClipPath(clip)
        source = self.art.rect()
        target = self.rect()
        size = target.size().scaled(source.size(), Qt.AspectRatioMode.KeepAspectRatio)
        source = QtCore.QRect(QtCore.QPoint(), size)
        source.moveCenter(self.art.rect().center())
        painter.drawPixmap(target, self.art, source)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        # Clearly distinguish the illustration from an actual capture.
        chip = tr("appearance.preview_off")
        self._paint_badge(painter, chip)
        if self.compact:
            painter.end()
            return
        # Keep the real placeholder readable, even on the most detailed illustration.
        flags = Qt.AlignmentFlag.AlignCenter.value | Qt.TextFlag.TextWordWrap.value
        area = target.adjusted(16, 4, -16, -4)
        text_bounds = painter.fontMetrics().boundingRect(area.adjusted(12, 5, -12, -5), flags, self.text())
        pill = text_bounds.adjusted(-13, -7, 13, 7)
        pill.moveCenter(QtCore.QPoint(area.center().x(), area.bottom() - pill.height() // 2 - 8))
        painter.setBrush(QtGui.QColor(13, 23, 39, 218))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(pill, self.radius, self.radius)
        painter.setPen(QtGui.QColor("#ffffff"))
        painter.drawText(pill.adjusted(9, 2, -9, -2), flags, self.text())
        painter.end()


class StatusFields(QtWidgets.QFrame):
    """Allow more room for real long-form feedback when the console is tall."""

    def __init__(self, rows):
        super().__init__()
        self.setObjectName("patrolFacts")
        self.setMinimumHeight(87)
        self.setMaximumHeight(186)
        self.setSizePolicy(_PREFERRED, _IGNORED)
        self.rows = []
        self.stacked = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(4)
        for title, value in rows:
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(8)
            icon = QtWidgets.QLabel()
            icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            icon.setObjectName("patrolFactIcon")
            row.addWidget(icon)
            labels = QtWidgets.QHBoxLayout()
            labels.setSpacing(2)
            labels.addWidget(title)
            labels.addWidget(value, 1)
            row.addLayout(labels, 1)
            layout.addLayout(row, 1)
            self.rows.append((icon, labels, title, value))
        self._arrange(False)

    def apply_theme(self, theme: Theme):
        names = ("activity", "target", "keys")
        for name, (icon, *_) in zip(names, self.rows):
            icon.setPixmap(symbol(name, theme.accent).pixmap(16, 16))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange(self.height() >= 146)

    def _arrange(self, stacked):
        if self.stacked == stacked:
            return
        self.stacked = stacked
        direction = QtWidgets.QBoxLayout.Direction
        size = 30 if stacked else 21
        for icon, labels, title, value in self.rows:
            icon.setFixedSize(size, size)
            labels.setDirection(direction.TopToBottom if stacked else direction.LeftToRight)
            title.setSizePolicy(_IGNORED if stacked else _PREFERRED, _FIXED)
            align = Qt.AlignmentFlag.AlignLeft if stacked else Qt.AlignmentFlag.AlignRight
            value.setAlignment(align | Qt.AlignmentFlag.AlignVCenter)


class PatrolDashboard(QtWidgets.QWidget):
    """Compact middle dashboard: 70% preview/history tabs + 30% status card."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PatrolDashboard")
        self.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))
        self._theme = MAPLE
        self._compact = False
        self._build_ui()

    def apply_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.preview.set_scene(theme, self._compact)
        self.efficiency.apply_theme(theme)
        self.tabs.setTabIcon(2, symbol("activity", theme.accent))
        for button, icon in ((self.layers, "layers"), (self.mark, "camera"), (self.review, "play")):
            button.setIcon(symbol(icon, theme.accent))
        self.fields.apply_theme(theme)
        for gauge in (self.hp, self.mp):
            gauge.theme = theme
            gauge.update()
        self.tabs.setIconSize(QtCore.QSize(24, 24) if theme.pixel else QtCore.QSize(17, 17))
        for i, (regular, pixel) in enumerate((("preview", "pixel-map"), ("history", "pixel-diary"))):
            icon = QtGui.QIcon(ui_image(pixel)) if theme.pixel else symbol(regular, theme.accent)
            self.tabs.setTabIcon(i, icon)
        self._arrange()

    def set_compact(self, compact: bool) -> None:
        self._compact = compact
        self.preview.set_scene(self._theme, compact)
        self._arrange()

    def _arrange(self) -> None:
        direction = QtWidgets.QBoxLayout.Direction
        compact = self._compact
        self.setMinimumSize(0 if compact else 830, 0)
        self.layout().setDirection(direction.TopToBottom if compact else (
            direction.RightToLeft if self._theme.pixel else direction.LeftToRight))
        self.layout().setSpacing(9 if compact else 19 if self._theme.pixel else 15)
        self.tabs.tabBar().setVisible(not compact)
        self.tabs.setMinimumHeight(80 if compact else 112)
        self.folder_holder.setVisible(not compact)
        self.media.setMaximumHeight(126 if compact else 16777215)
        self.layout().setStretch(0, 2 if compact else 7)
        self.layout().setStretch(1, 6 if compact else 3)
        self.identity.setVisible(compact and bool(self.identity.text()))
        layout = self.card.layout()
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(4 if compact else 5)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._theme.pixel and not self._compact:
            # Binder rings sit in the gutter, outside both interactive panels.
            painter = QtGui.QPainter(self)
            x = (self.card.geometry().right() + self.media.geometry().left()) // 2
            painter.setBrush(QtGui.QColor("#e9aa5d"))
            painter.setPen(QtGui.QColor(self._theme.rim))
            for y in (self.height() // 5, self.height() * 4 // 5):
                painter.drawRoundedRect(x - 8, y, 16, 6, 2, 2)
                painter.setPen(QtGui.QColor("#fff0b5"))
                painter.drawLine(x - 6, y + 2, x + 6, y + 2)
                painter.setPen(QtGui.QColor(self._theme.rim))
            painter.end()

    def _build_ui(self) -> None:
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 4)
        root.setSpacing(10)

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.setObjectName("patrolDashTabs")
        self.tabs.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tabs.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))

        self.preview = PatrolPreview()
        self.history = QtWidgets.QPlainTextEdit(self)
        self.history.setObjectName("patrolHistory")
        self.history.setReadOnly(True)
        self.history.setMaximumBlockCount(500)
        self.history.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        history_font = make_ui_font("Menlo", MIN_UI_FONT_PX)
        history_font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        self.history.setFont(history_font)

        self.tabs.addTab(self.preview, "")
        self.tabs.addTab(self.history, "")
        from src.gui.patrol_efficiency import EfficiencyPanel
        self.efficiency = EfficiencyPanel()
        self.tabs.addTab(self.efficiency, "")

        self.folder = QtWidgets.QPushButton(self.tabs)
        self.folder.setObjectName("patrolFolderBtn")
        self.folder.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))
        self.folder_holder = QtWidgets.QWidget(self.tabs)
        folder_row = QtWidgets.QHBoxLayout(self.folder_holder)
        folder_row.setContentsMargins(0, 0, 0, 0)
        folder_row.setSpacing(4)
        self.layers, self.mark, self.review = (QtWidgets.QPushButton(self.tabs) for _ in range(3))
        self.layers.setCheckable(True)
        for button in (self.layers, self.mark, self.review):
            button.setObjectName("patrolFolderBtn")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))
            folder_row.addWidget(button)
        folder_row.addWidget(self.folder)
        self.tabs.setCornerWidget(self.folder_holder, Qt.Corner.TopRightCorner)
        self.media = QtWidgets.QWidget(self)
        media = QtWidgets.QVBoxLayout(self.media)
        media.setContentsMargins(0, 0, 0, 0)
        media.setSpacing(7)
        media.addWidget(self.tabs, 1)

        root.addWidget(self.media, 7)

        self.card = card = QtWidgets.QFrame(self)
        card.setObjectName("patrolStatusCard")
        card.setMinimumWidth(286)
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)

        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        self.caption = _make_label("patrolCaption", MIN_UI_FONT_PX, bold=True)
        self.clock = _make_label(
            "patrolClock", 13, bold=True, mono=True,
            align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, h_policy=_PREFERRED,
        )
        self.clock.setMinimumWidth(52)
        head.addWidget(self.caption, 1)
        head.addWidget(self.clock, 0)
        layout.addLayout(head)
        self.identity = _make_label("patrolIdentity", 13, bold=True)
        layout.addWidget(self.identity)

        top_left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        self.decision = _make_label("patrolDecision", 19, bold=True, word_wrap=True, align=top_left, v_policy=_PREFERRED)
        self.decision.setMinimumHeight(30)
        self.decision.setMaximumHeight(54)
        self.detail = _make_label("patrolDetail", MIN_UI_FONT_PX, word_wrap=True, align=top_left, v_policy=_PREFERRED)
        self.detail.setMinimumHeight(18)
        self.detail.setMaximumHeight(38)
        layout.addWidget(self.decision)
        layout.addWidget(self.detail)
        layout.addWidget(_make_divider())

        self.feedback_title = _make_label("patrolFieldTitle", MIN_UI_FONT_PX)
        self.feedback = _make_label("patrolFeedback", 13, bold=True)
        self.target_title = _make_label("patrolFieldTitle", MIN_UI_FONT_PX)
        self.target = _make_label("patrolTarget", 13)
        self.recent_title = _make_label("patrolFieldTitle", MIN_UI_FONT_PX)
        self.recent = _make_label("patrolTarget", 13)
        self.fields = StatusFields(((self.feedback_title, self.feedback),
                                    (self.target_title, self.target),
                                    (self.recent_title, self.recent)))
        layout.addWidget(self.fields, 1)
        self.vitals = QtWidgets.QFrame(card)
        self.vitals.setObjectName("patrolReadings")
        tone(self.vitals, "side")
        readings = QtWidgets.QVBoxLayout(self.vitals)
        readings.setContentsMargins(0, 0, 0, 0)
        readings.setSpacing(7)
        self.hp, self.mp = VitalBar("HP"), VitalBar("MP")
        readings.addWidget(self.hp)
        readings.addWidget(self.mp)
        layout.addWidget(self.vitals)

        # The footer owns the permission switch and its active safety message.
        self.authority = QtWidgets.QWidget()
        self.authority_row = QtWidgets.QHBoxLayout(self.authority)
        self.authority_row.setContentsMargins(0, 0, 0, 0)
        self.note = _make_label("patrolNote", MIN_UI_FONT_PX, word_wrap=True, v_policy=_PREFERRED)
        self.note.setMinimumHeight(36)
        self.note.setMaximumHeight(80)

        root.addWidget(card, 3)
        self._arrange()
