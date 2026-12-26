"""Two accessible click targets on one sliding mode switch."""
from src.gui.qt_compat import Qt, QtCore, QtWidgets
from src.gui.theme import make_ui_font


class ModeSwitch(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("modeTrack")
        self.setFixedHeight(38)
        self.thumb = QtWidgets.QFrame(self)
        self.thumb.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.thumb.hide()
        self.slide = QtCore.QPropertyAnimation(self.thumb, b"geometry", self)
        self.slide.setDuration(160)
        self.slide.setEasingCurve(QtCore.QEasingCurve.Type.OutCubic)
        self.slide.valueChanged.connect(self._update_contrast)
        self.active = None
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(0)
        self.auto = QtWidgets.QPushButton(self)
        self.manual = QtWidgets.QPushButton(self)
        self.auto.setObjectName("modeAuto")
        self.manual.setObjectName("modeManual")
        for button in (self.auto, self.manual):
            button.setMinimumWidth(96)
            button.setFixedHeight(32)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFont(make_ui_font(pixel_size=13, bold=True))
            row.addWidget(button, 1)
        self.key = QtWidgets.QLabel(self)
        self.key.setFont(make_ui_font(pixel_size=12, bold=True))
        self.key.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.key.setMinimumWidth(34)
        row.addWidget(self.key)
        self.setStyleSheet("""
            QFrame#modeTrack { background:#111923; border:1px solid #344456; border-radius:18px; }
            QFrame#modeTrack QLabel { color:#91a5bb; padding:0 5px; font-size:12px; }
            QPushButton#modeAuto, QPushButton#modeManual {
                background:transparent; border:none; padding:0 9px; color:#cbd5e1; font-size:13px;
            }
            QPushButton#modeAuto:hover, QPushButton#modeManual:hover { color:white; }
            QPushButton#modeAuto:disabled, QPushButton#modeManual:disabled { color:#788898; }
            QPushButton#modeAuto[overThumb=true], QPushButton#modeManual[overThumb=true] {
                color:#072028; font-weight:bold;
            }
        """)

    def _update_contrast(self, rect):
        # Keep both labels readable while the highlight is moving between them.
        for button in (self.auto, self.manual):
            covered = rect.contains(button.geometry().center())
            if button.property("overThumb") is not covered:
                button.setProperty("overThumb", covered)
                button.style().unpolish(button)
                button.style().polish(button)
                button.update()

    def display(self, mode):
        active = {"auto": self.auto, "manual": self.manual}.get(mode)
        if self.active is active:
            return
        old, self.active = self.active, active
        for button in (self.auto, self.manual):
            button.setProperty("activeMode", button is active)
        self.slide.stop()
        if not active:
            self.thumb.hide()
            self._update_contrast(QtCore.QRect())
            return
        color = "#2dd4bf" if active is self.auto else "#7dd3fc"
        self.thumb.setStyleSheet(f"background:{color}; border:none; border-radius:15px;")
        self.thumb.show()
        self.thumb.lower()
        if old and self.isVisible():
            self.slide.setStartValue(self.thumb.geometry())
            self.slide.setEndValue(active.geometry())
            self.slide.start()
        else:
            self.thumb.setGeometry(active.geometry())
            self._update_contrast(active.geometry())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.active:
            self.slide.stop()
            self.thumb.setGeometry(self.active.geometry())
            self._update_contrast(self.active.geometry())
