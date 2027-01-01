"""Shared visual roles for the patrol console. Never used for game recognition."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.paths import get_bundle_root
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX


@dataclass(frozen=True)
class Theme:
    dark: bool
    pixel: bool
    desk: str
    panel: str
    low: str
    line: str
    rim: str
    text: str
    muted: str
    disabled: str
    accent: str
    tint: str
    solid: str
    on_solid: str
    good: str
    info: str
    warn: str
    warn_bg: str
    danger: str
    danger_bg: str

    @property
    def scene(self) -> str:
        if self.dark:
            return "moon"
        return "meadow" if self.pixel else "autumn"

    def palette(self) -> QtGui.QPalette:
        roles = QtGui.QPalette.ColorRole
        pal = QtGui.QPalette()
        for key, value in {
            roles.Window: self.desk, roles.WindowText: self.text,
            roles.Base: self.panel, roles.AlternateBase: self.low,
            roles.Text: self.text, roles.Button: self.low, roles.ButtonText: self.text,
            roles.Link: self.accent, roles.Highlight: self.solid, roles.HighlightedText: self.on_solid,
            roles.ToolTipBase: self.panel, roles.ToolTipText: self.text, roles.PlaceholderText: self.muted,
            roles.BrightText: self.danger, roles.Mid: self.line,
        }.items():
            pal.setColor(key, QtGui.QColor(value))
        for key in (roles.Text, roles.ButtonText, roles.WindowText):
            pal.setColor(QtGui.QPalette.ColorGroup.Disabled, key, QtGui.QColor(self.disabled))
        return pal


MAPLE = Theme(
    False, False, "#f2f6f4", "#ffffff", "#f2f6f5", "#dce5e1", "#cfddd8",
    "#1d302c", "#536860", "#84938f", "#076f5a", "#def2ea", "#087562",
    "#ffffff", "#107055", "#26639e", "#935508", "#fff2d8", "#b83c3a", "#fff1ef",
)
MOON = Theme(
    True, False, "#101629", "#1b233c", "#252f4a", "#343f5c", "#415071",
    "#f1f3ff", "#bdc7e3", "#8996b7", "#c0c6ff", "#343d65", "#b7baff",
    "#18143d", "#6ce3bf", "#8cbfff", "#f8cb80", "#422f2b", "#ffa6a4", "#3f2937",
)
JOURNAL = Theme(
    False, True, "#e7c08a", "#fff8e1", "#f7e9c6", "#d2b481", "#79532e",
    "#493421", "#775535", "#937c5e", "#864215", "#ffe4a4", "#ffc356",
    "#442a15", "#316a42", "#376889", "#8d4814", "#ffe4ad", "#9b3224", "#ffddc1",
)
JOURNAL_NIGHT = Theme(
    True, True, "#291e19", "#392a20", "#4c3725", "#806044", "#aa7c4c",
    "#ffe9c8", "#e5c498", "#bba584", "#ffcd80", "#644523", "#ffc357",
    "#462913", "#a4df8a", "#9dc5ff", "#ffd589", "#593823", "#ffae99", "#5b3026",
)


def theme_for(dark: bool, pixel: bool) -> Theme:
    if pixel:
        return JOURNAL_NIGHT if dark else JOURNAL
    return MOON if dark else MAPLE


def _image_path(name: str) -> str:
    return (Path(get_bundle_root()) / "resources" / "ui" / (name + ".png")).as_posix()


def ui_image(name: str) -> QtGui.QPixmap:
    """Decorative art lives inside the program, apart from the replaceable asset pack."""
    return QtGui.QPixmap(_image_path(name))


def symbol(name: str, color: str) -> QtGui.QIcon:
    """High-DPI toolbar icons, independent of platform icon fonts."""
    pixmap = QtGui.QPixmap(48, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.scale(2, 2)
    pen = QtGui.QPen(QtGui.QColor(color), 1.9)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    if name == "sun":
        painter.drawEllipse(QtCore.QPointF(12, 12), 4.2, 4.2)
        painter.translate(12, 12)
        for _ in range(8):
            painter.drawLine(0, -8, 0, -10)
            painter.rotate(45)
    elif name == "moon":
        path = QtGui.QPainterPath(QtCore.QPointF(10, 3))
        path.cubicTo(5, 4, 2, 9, 3.5, 15)
        path.cubicTo(6, 23, 18, 23, 21, 14)
        path.cubicTo(14, 17, 7, 10, 10, 3)
        painter.drawPath(path)
    elif name in ("fold", "expand"):
        painter.drawRoundedRect(2, 3, 20, 18, 3, 3)
        painter.drawLine(15, 4, 15, 20)
        start, end = (7, 10) if name == "fold" else (10, 7)
        painter.drawLine(start, 9, end, 12)
        painter.drawLine(start, 15, end, 12)
    elif name == "palette":
        path = QtGui.QPainterPath(QtCore.QPointF(12, 21))
        path.cubicTo(0, 21, 0, 3, 12, 3)
        path.cubicTo(23, 3, 24, 15, 17, 15)
        path.cubicTo(10, 14, 18, 21, 12, 21)
        painter.drawPath(path)
        for x, y in ((7, 12), (10, 8), (15, 8)):
            painter.drawEllipse(QtCore.QPointF(x, y), .65, .65)
    elif name == "layers":
        painter.drawPolygon(QtGui.QPolygon([QtCore.QPoint(x, y) for x, y in
                                           ((2, 8), (12, 3), (22, 8), (12, 13))]))
        for y in (12, 16):
            painter.drawLine(2, y, 12, y + 5)
            painter.drawLine(12, y + 5, 22, y)
    elif name == "camera":
        path = QtGui.QPainterPath(QtCore.QPointF(4, 7))
        for x, y in ((7, 7), (9, 4), (15, 4), (17, 7), (20, 7)):
            path.lineTo(x, y)
        path.quadTo(22, 7, 22, 9)
        path.lineTo(22, 18)
        path.quadTo(22, 20, 20, 20)
        path.lineTo(4, 20)
        path.quadTo(2, 20, 2, 18)
        path.lineTo(2, 9)
        path.quadTo(2, 7, 4, 7)
        painter.drawPath(path)
        painter.drawEllipse(8, 9, 8, 8)
    elif name == "history":
        painter.drawArc(3, 3, 18, 18, 185 * 16, 320 * 16)
        painter.drawLine(3, 4, 3, 9)
        painter.drawLine(3, 9, 8, 9)
        painter.drawLine(12, 7, 12, 12)
        painter.drawLine(12, 12, 15, 14)
    elif name == "preview":
        painter.drawRoundedRect(2, 4, 20, 14, 3, 3)
        painter.drawLine(9, 21, 15, 21)
        painter.drawLine(12, 18, 12, 21)
    elif name == "eye":
        path = QtGui.QPainterPath(QtCore.QPointF(2, 12))
        path.cubicTo(8, 2, 16, 2, 22, 12)
        path.cubicTo(16, 22, 8, 22, 2, 12)
        painter.drawPath(path)
        painter.drawEllipse(9, 9, 6, 6)
    elif name == "activity":
        painter.drawPolyline(QtGui.QPolygon([QtCore.QPoint(x, y) for x, y in
                                            ((2, 13), (7, 13), (10, 4), (14, 20), (17, 11), (22, 11))]))
    elif name == "target":
        painter.drawEllipse(4, 4, 16, 16)
        painter.drawEllipse(10, 10, 4, 4)
        for line in ((12, 2, 12, 5), (12, 19, 12, 22), (2, 12, 5, 12), (19, 12, 22, 12)):
            painter.drawLine(*line)
    elif name == "keys":
        painter.drawRoundedRect(2, 5, 20, 14, 3, 3)
        for x in range(6, 20, 4):
            for y in (9, 12):
                painter.drawPoint(x, y)
        painter.drawLine(8, 15, 16, 15)
    elif name == "pin":
        path = QtGui.QPainterPath(QtCore.QPointF(12, 22))
        path.cubicTo(-13, -3, 37, -3, 12, 22)
        painter.drawPath(path)
        painter.drawEllipse(9, 7, 6, 6)
    elif name == "play":
        painter.setBrush(QtGui.QColor(color))
        painter.drawPolygon(QtGui.QPolygon([QtCore.QPoint(x, y) for x, y in ((6, 4), (19, 12), (6, 20))]))
    elif name == "stop":
        painter.setBrush(QtGui.QColor(color))
        painter.drawRoundedRect(5, 5, 14, 14, 2, 2)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QtGui.QIcon(pixmap)


def window_close_button(window: W.QWidget) -> W.QPushButton:
    """Keep the tool closable even when macOS presents it without a title bar."""
    from src.core.i18n import tr

    button = W.QPushButton(tr("patrol_ui.close_window"), window)
    button.setAutoDefault(False)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.clicked.connect(window.close)
    keys = QtGui.QKeySequence.keyBindings(QtGui.QKeySequence.StandardKey.Close)
    escape = QtGui.QKeySequence(Qt.Key.Key_Escape)
    # Dialogs already reject on Escape. The template manager is a QMainWindow.
    shortcut = QtGui.QShortcut(window)
    shortcut.setKeys(keys if isinstance(window, W.QDialog) else [escape, *keys])
    shortcut.setAutoRepeat(False)
    shortcut.activated.connect(window.close)
    fmt = QtGui.QKeySequence.SequenceFormat.NativeText
    button.setToolTip("  /  ".join(key.toString(fmt) for key in [escape, *keys]))
    return button


def tone(widget: W.QWidget, role: str) -> None:
    """Change the semantic role only on transitions, not on every incoming frame."""
    if widget.property("tone") != role:
        widget.setProperty("tone", role)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


def authority_style(t: Theme) -> str:
    """Keep the permission switch distinct from the mode switch in the footer."""
    return f"""
        QFrame#runModeBox {{ background: {t.low}; border: 1px solid {t.line}; border-radius: 7px; }}
        QFrame#runModeBox[executeArmed=true] {{ border-color: {t.warn}; }}
        QRadioButton {{ color: {t.muted}; font-size: {MIN_UI_FONT_PX}px; spacing: 7px;
                        padding: 4px 8px; border-radius: 5px; }}
        QRadioButton:hover {{ color: {t.accent}; }}
        QRadioButton#radioReadOnly:checked {{ color: {t.accent}; background: {t.tint}; font-weight: bold; }}
        QRadioButton#radioExecute:checked {{ color: {t.warn}; background: {t.warn_bg}; font-weight: bold; }}
        QRadioButton:disabled:!checked {{ color: {t.disabled}; }}
        QRadioButton::indicator {{ width: 12px; height: 12px; border-radius: 7px; border: 1px solid {t.muted}; }}
        QRadioButton::indicator:checked {{ background: {t.solid}; border-color: {t.accent}; }}
        QRadioButton#radioExecute::indicator:checked {{ background: {t.warn}; border-color: {t.warn}; }}
    """


def console_style(t: Theme) -> str:
    """One set of component rules, with the journal's stronger edges and square tabs."""
    radius, control = (7, 4) if t.pixel else (13, 7)
    edge = 2 if t.pixel else 1
    border = t.rim if t.pixel else t.line
    arrow = "pale" if t.dark else "ink"
    up, down = _image_path("up-" + arrow), _image_path("down-" + arrow)
    check = _image_path("check-dark" if t.dark or t.pixel else "check-light")
    return f"""
    QWidget {{ font-family: "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif; }}
    QDialog, QMessageBox {{ background-color: {t.panel}; color: {t.text}; }}
    QDialog QLabel, QMessageBox QLabel {{ color: {t.text}; font-size: 13px; }}
    QMainWindow#patrolRoot, QWidget#patrolShell {{ background-color: {t.desk}; }}
    QScrollArea#patrolWorkspace {{ background: transparent; border: none; }}
    QFrame#header, QFrame#commands {{ background: {t.panel}; border: none; }}
    QFrame#header {{ border-bottom: {edge}px solid {border}; }}
    QFrame#commands {{ border-top: {edge}px solid {border}; }}
    QFrame#headerDivider, QFrame#patrolDashDivider, QFrame#settingsDivider {{ background: {t.line}; border: none; }}
    QLabel {{ color: {t.text}; font-size: 12px; background: transparent; border: none; }}
    QLabel#brandName {{ color: {t.text}; font-size: 21px; font-weight: bold;
                       font-family: "{'Georgia' if t.pixel else 'Segoe UI'}", sans-serif; }}
    QLabel#patrolClock {{ font-family: "Consolas", "Microsoft YaHei UI", "PingFang SC", monospace; }}
    QFrame#header QComboBox {{ font-size: 13px; background: {t.low}; min-height: 28px; border-color: {t.line}; }}
    QFrame#header QComboBox:hover {{ border-color: {t.accent}; }}
    QPushButton {{ color: {t.text}; background: {t.panel}; border: 1px solid {t.rim};
                   font-size: 13px; padding: 4px 10px; border-radius: {control}px; }}
    QPushButton:hover:!disabled, QPushButton:focus {{ color: {t.accent}; background: {t.tint}; border-color: {t.accent}; }}
    QPushButton:pressed:!disabled {{ border-color: {t.accent}; background: {t.low}; }}
    QPushButton:disabled {{ color: {t.disabled}; border-color: {t.line}; background: {t.low}; }}
    QFrame#header QPushButton {{ border: none; background: transparent; font-weight: 500; padding: 2px 9px; }}
    QFrame#header QPushButton:hover:!disabled {{ background: {t.tint}; color: {t.accent}; }}
    QFrame#header QPushButton:focus {{ border: 1px solid {t.line}; }}
    QFrame#header QPushButton[menuButton=true] {{ padding-right: 22px; }}
    QFrame#header QPushButton::menu-indicator {{ subcontrol-position: right center; right: 6px; }}
    QFrame#header QPushButton#themeToggle, QFrame#header QPushButton#compactToggle {{ padding: 0; }}
    QFrame#header QPushButton#compactToggle {{ background: {t.tint}; }}
    QFrame#header QPushButton#compactToggle:hover {{ border: 1px solid {t.accent}; }}
    QMenu {{ color: {t.text}; background: {t.panel}; border: 1px solid {t.rim}; padding: 5px; font-size: 13px; }}
    QMenu::item {{ padding: 7px 24px; border-radius: 4px; }}
    QMenu::item:selected {{ color: {t.accent}; background: {t.tint}; }}
    QMenu::item:disabled {{ color: {t.disabled}; }}
    QMenu::separator {{ height: 1px; margin: 4px 7px; background: {t.line}; }}
    QToolTip {{ background-color: {t.panel}; color: {t.text}; border: 1px solid {t.rim}; padding: 5px; font-size: 12px; }}
    QStatusBar {{ background: {t.panel}; color: {t.muted}; font-size: 12px; }}
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
        color: {t.text}; background: {t.panel}; border: 1px solid {t.rim}; border-radius: {control}px;
        font-size: 12px; padding: 1px 6px; min-height: 24px; selection-background-color: {t.solid};
        selection-color: {t.on_solid};
    }}
    QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: right center;
                            border: none; width: 19px; background: transparent; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
        border: none; width: 17px; background: transparent; }}
    QComboBox::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{down}"); width: 10px; height: 6px; }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{up}"); width: 10px; height: 6px; }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {t.tint}; }}
    QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t.accent}; }}
    QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{
        background: {t.low}; border-color: {t.line}; color: {t.disabled};
    }}
    QComboBox QAbstractItemView {{ background: {t.panel}; color: {t.text};
        selection-background-color: {t.tint}; selection-color: {t.accent}; font-size: 13px; border: 1px solid {t.line}; }}
    QCheckBox {{ font-size: 12px; spacing: 5px; color: {t.text}; }}
    QCheckBox:disabled {{ color: {t.disabled}; }}
    QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {t.disabled};
                            border-radius: {2 if t.pixel else 5}px; background-color: {t.panel}; }}
    QCheckBox::indicator:checked {{ background: {t.solid}; border: 1px solid {t.accent};
        image: url("{check}"); }}
    QCheckBox::indicator:hover {{ border-color: {t.accent}; }}
    QCheckBox::indicator:disabled {{ border-color: {t.line}; background: {t.low}; }}
    QCheckBox::indicator:checked:disabled {{ background: {t.disabled}; }}
    QFrame#patrolStatusCard, QFrame#PatrolPanel, QFrame#patrolReadings {{
        background: {t.panel}; border: {edge}px solid {border}; border-radius: {radius}px;
    }}
    QFrame#patrolReadings[tone=side] {{ background: transparent; border: none; }}
    QFrame#patrolReadings QLabel#patrolThreshold {{ color: {t.muted}; font-size: 12px; }}
    QFrame#patrolReadings QAbstractSpinBox {{ padding: 1px 3px; min-height: 22px; }}
    QFrame#patrolReadings QPushButton[patrolKey=true] {{ padding: 1px 5px; min-height: 22px; }}
    QFrame#patrolFacts {{ background: {t.low}; border-radius: {control}px; }}
    QLabel#patrolFactIcon {{ background: {t.tint}; border-radius: {control}px; }}
    QTabWidget::pane {{ background: {t.panel}; border: 1px solid {t.line}; border-radius: {control}px;
                        border-top-left-radius: 0; top: -1px; }}
    QTabBar::tab {{ background: {t.low}; color: {t.muted}; border: 1px solid {t.line};
        border-bottom: none; border-top-left-radius: {control}px; border-top-right-radius: {control}px;
        margin-right: 3px; padding: 4px 8px; font-size: 12px; min-height: 19px; }}
    QTabBar::tab:selected {{ background: {t.tint}; color: {t.accent}; font-weight: bold; }}
    QTabBar::tab:hover:!selected {{ background: {t.panel}; color: {t.accent}; }}
    QTabWidget#patrolDashTabs::pane {{ border: {edge}px solid {border}; border-radius: {radius}px;
        border-top-left-radius: 0; top: 0; }}
    QTabWidget#patrolDashTabs QTabBar::tab {{ font-size: 14px; min-height: 24px;
        margin-right: 5px; padding: 5px 16px; background: {t.desk}; border-color: {t.desk}; }}
    QTabWidget#patrolDashTabs QTabBar::tab:selected {{ background: {t.panel}; border: {edge}px solid {border};
        border-bottom: none; color: {t.accent}; font-weight: bold; }}
    QTabWidget#patrolDashTabs QTabBar::tab:hover:!selected {{ color: {t.accent}; background: {t.tint}; }}
    QPushButton#patrolFolderBtn {{ font-size: 12px; padding: 2px 8px; margin-bottom: 3px; }}
    QPlainTextEdit#patrolHistory {{ color: {t.text}; background: {t.panel}; padding: 12px;
        border: none; border-radius: {radius}px; font-size: 13px; }}
    QLabel#patrolPreview {{ color: {t.muted}; background: {t.desk}; font-size: 13px; }}
    QLabel#patrolCaption, QLabel#patrolClock {{ color: {t.accent}; font-weight: bold; font-size: 13px; }}
    QLabel#patrolIdentity {{ font-size: 13px; font-weight: 600; }}
    QLabel#patrolDecision {{ font-size: 21px; font-weight: bold; color: {t.accent}; }}
    QLabel#patrolDetail, QLabel#patrolFieldTitle {{ color: {t.muted}; font-size: 12px; }}
    QLabel#patrolFeedback, QLabel#patrolTarget {{ color: {t.text}; font-size: 13px; }}
    QLabel#patrolNote {{ font-size: 12px; background: {t.warn_bg}; color: {t.warn}; padding: 5px 7px;
                         border-radius: {control}px; }}
    QLabel#patrolNote[tone=read] {{ color: {t.accent}; background: {t.tint}; }}
    QLabel#patrolDecision[tone=warn], QLabel#patrolCaption[tone=warn] {{ color: {t.warn}; }}
    QLabel#patrolDecision[tone=error] {{ color: {t.danger}; }}
    QLabel#patrolDecision[tone=info] {{ color: {t.info}; }}
    QFrame#patrolTopBar, QFrame#patrolCommonBar, QFrame#patrolJobCard {{
        background: {t.low}; border: 1px solid {t.line}; border-radius: {control}px;
    }}
    QFrame#patrolJobCard {{ background: {t.panel}; }}
    QLabel[role=muted], QLabel#classicStatus, QLabel#classicSupplyHint {{ color: {t.muted}; }}
    QLabel[role=accent], QLabel#classicSupply {{ color: {t.accent}; font-weight: 600; }}
    QLabel#classicWho {{ color: {t.muted}; font-size: 12px; }}
    QLabel[role=warn], QLabel#classicSupplyHint[tone=warn] {{ color: {t.warn}; }}
    QLabel[role=error] {{ color: {t.danger}; }}
    QLabel[role=badge_ok], QLabel[role=badge_warn], QLabel[role=badge_err] {{
        padding: 2px 6px; border-radius: 4px; background: {t.tint}; color: {t.good}; }}
    QLabel[role=badge_warn] {{ color: {t.warn}; background: {t.warn_bg}; }}
    QLabel[role=badge_err] {{ color: {t.danger}; background: {t.danger_bg}; }}
    QFrame#PatrolPanel QPushButton {{
        padding: 2px 7px; font-size: 12px; min-height: 20px;
    }}
    QFrame#PatrolPanel QPushButton#resetKey {{ padding: 0; color: {t.accent}; }}
    QFrame#PatrolPanel QPushButton#patrolJobPickerBtn {{
        background: {t.low}; padding: 1px 24px 1px 9px; min-height: 24px; text-align: left; }}
    QFrame#PatrolPanel QPushButton#patrolJobPickerBtn:hover {{ border-color: {t.accent}; }}
    QPushButton[patrolKey=true] {{ color: {t.info}; background: {t.low}; font-weight: 600; }}
    QPushButton[patrolKey=true][recording=true] {{ color: {t.warn}; border-color: {t.warn}; background: {t.warn_bg}; }}
    QPushButton[patrolKey=true]:disabled {{ color: {t.disabled}; }}
    QPushButton#previewButton:enabled {{
        background: {t.solid}; color: {t.on_solid}; font-weight: bold; border: 1px solid {t.solid};
        font-size: 13px; padding: 3px 14px;
    }}
    QPushButton#previewButton:hover:enabled {{
        background: {t.tint}; color: {t.accent}; border-color: {t.accent}; }}
    QFrame#modeTrack {{ background: {t.low}; border: 1px solid {t.rim}; border-radius: {control + 2}px; }}
    QFrame#modeTrack QLabel {{ color: {t.muted}; padding: 0 5px; font-size: 12px; }}
    QPushButton#modeAuto, QPushButton#modeManual {{ background: transparent; border: none; padding: 0 6px;
        font-size: 13px; color: {t.text}; font-weight: 600; }}
    QPushButton#modeAuto:hover, QPushButton#modeManual:hover {{ color: {t.accent}; }}
    QPushButton#modeAuto:disabled, QPushButton#modeManual:disabled {{ color: {t.disabled}; }}
    QFrame#modeTrack QLabel {{ border: 1px solid {t.rim}; border-radius: 4px;
        min-height: 20px; max-height: 20px; background: {t.panel}; }}
    QFrame#modeThumb {{ background: {t.solid}; border: none; border-radius: {control}px; }}
    QFrame#modeThumb[tone=manual] {{ background: {t.info}; }}
    QPushButton#modeAuto[overThumb=true], QPushButton#modeManual[overThumb=true] {{ color: {t.on_solid}; }}
    QPushButton#takeover {{ background: {t.danger_bg}; color: {t.danger}; border: 1px solid {t.danger};
        padding: 4px 16px; font-size: 13px; font-weight: bold; }}
    QPushButton#takeover:hover {{ background: {t.danger}; color: {t.panel}; }}
    QPushButton#takeover:disabled {{ border-color: {t.line}; color: {t.muted}; background: {t.danger_bg}; }}
    QScrollBar:vertical {{ background: {t.low}; width: 11px; margin: 0; border-radius: 5px; }}
    QScrollBar::handle:vertical {{ background: {t.rim}; min-height: 20px; border-radius: 4px; }}
    QScrollBar::handle:vertical:hover {{ background: {t.muted}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    """
