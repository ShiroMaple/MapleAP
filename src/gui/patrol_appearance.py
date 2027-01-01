"""Live appearance and compact layout for the same, continuously running console."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import logging
from pathlib import Path

from src.core.i18n import i18n, tr
from src.core.paths import get_runtime_root
from src.gui.patrol_preferences import _atomic_write_json
from src.gui.patrol_theme import authority_style, console_style, symbol, theme_for, ui_image
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W
from src.gui.theme import make_ui_font


MODES = ("system", "light", "dark")
SKINS = ("standard", "pixel")
logger = logging.getLogger(__name__)


def text(key: str) -> str:
    return tr("appearance." + key)


def default_path() -> Path:
    return Path(get_runtime_root()) / "config" / "appearance.json"


@dataclass(frozen=True)
class Appearance:
    mode: str = "system"
    skin: str = "standard"
    compact: bool = False

    @classmethod
    def read(cls, path: Path) -> Appearance:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        mode, skin = data.get("mode"), data.get("skin")
        return cls(mode if mode in MODES else "system",
                   skin if skin in SKINS else "standard", data.get("compact") is True)


class ConsoleSurface(W.QWidget):
    """The journal skin uses a subtle square grid on the exposed paper."""

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.property("paper"):
            painter = QtGui.QPainter(self)
            ink = self.palette().windowText().color()
            ink.setAlpha(14)
            painter.setPen(ink)
            for x in range(0, self.width(), 16):
                painter.drawLine(x, 0, x, self.height())
            for y in range(0, self.height(), 16):
                painter.drawLine(0, y, self.width(), y)
            painter.end()


class AppearanceBar(W.QWidget):
    """The three choices are independent of game and keyboard profile settings."""

    def __init__(self, host, *, remember: bool):
        super().__init__(host)
        self.host = host
        self.path = default_path() if remember else None
        self.state = Appearance.read(self.path) if self.path else Appearance()
        self._full_geometry = None
        self._saved_geometry = None
        self._maximized = False
        self._compact = False
        self._last_tab = 0
        self._last_scroll = (0, 0)
        # Wait for child LayoutRequest events before sizing a previously full-width window.
        self._fit = QtCore.QTimer(self)
        self._fit.setSingleShot(True)
        self._fit.timeout.connect(self._finish_layout)
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.toggle = W.QPushButton()
        self.toggle.setObjectName("themeToggle")
        self.button = W.QPushButton()
        self.button.setObjectName("appearanceButton")
        self.button.setProperty("menuButton", True)
        self.fold = W.QPushButton()
        self.fold.setObjectName("compactToggle")
        for button in (self.toggle, self.button, self.fold):
            button.setMinimumHeight(34)
            button.setIconSize(QtCore.QSize(18, 18))
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            if button is not self.button:
                button.setFixedWidth(35)
            layout.addWidget(button)
        self.menu = W.QMenu(self.button)
        self.button.setMenu(self.menu)
        self.actions = {}
        for keys, handler in ((MODES, self.set_mode), (SKINS, self.set_skin)):
            group = QtGui.QActionGroup(self.menu)
            group.setExclusive(True)
            if self.actions:
                self.menu.addSeparator()
            for key in keys:
                action = self.menu.addAction(text(key))
                action.setCheckable(True)
                action.setData(key)
                action.triggered.connect(lambda _, k=key, fn=handler: fn(k))
                group.addAction(action)
                self.actions[key] = action
        self.menu.addSeparator()
        self.language_menu = self.menu.addMenu("")
        self.language_actions = {}
        group = QtGui.QActionGroup(self.language_menu)
        group.setExclusive(True)
        for code, name in i18n.SUPPORTED_LANGUAGES.items():
            action = self.language_menu.addAction(name)
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda _, locale=code: self.host._language(locale))
            self.language_actions[code] = action
        self.menu.addSeparator()
        self.dock_action = self.menu.addAction(text("compact"))
        self.dock_action.setCheckable(True)
        self.dock_action.triggered.connect(self.set_compact)
        self.toggle.clicked.connect(self.toggle_light)
        self.fold.clicked.connect(lambda: self.set_compact(not self._compact))
        hints = W.QApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._system_changed)
        self._apply()

    @property
    def compact(self):
        return self._compact

    def inherit(self, state: Appearance):
        """Preserve a live selection even if preferences cannot be written."""
        if self.state != state:
            self.state = state
            self._apply()

    def save_geometry(self):
        # A docked window must not replace the normal desktop geometry on disk.
        return self._saved_geometry if self.compact else self.host.saveGeometry()

    def restore_layout(self):
        if self.state.compact:
            self.set_compact(True)

    def _system_changed(self, _scheme):
        if self.state.mode == "system" and not self.host._closing:
            self._apply()

    def toggle_light(self):
        self.set_mode("light" if self.theme.dark else "dark")

    def set_mode(self, mode):
        if mode in MODES:
            self._change(replace(self.state, mode=mode))

    def set_skin(self, skin):
        if skin in SKINS:
            self._change(replace(self.state, skin=skin))

    def _change(self, state):
        old, self.state = self.state, state
        if old == state:
            return
        if old.mode != state.mode or old.skin != state.skin:
            self._apply()
        if self.path:
            try:
                _atomic_write_json(self.path, asdict(state))
            except OSError as exc:
                logger.warning("Saving appearance failed: %s", exc)
                self.host.statusBar().showMessage(text("unsaved"), 5000)

    def translate(self):
        for key, action in self.actions.items():
            action.setText(text(key))
        for button, key in ((self.toggle, "use_light" if self.theme.dark else "use_dark"),
                            (self.button, "menu"),
                            (self.fold, "expand" if self.compact else "compact")):
            button.setToolTip(text(key))
            button.setAccessibleName(text(key))
        self.language_menu.setTitle(text("ui_language"))
        self.language_actions[i18n.current_language].setChecked(True)
        self.dock_action.setText(text("compact"))
        self.dock_action.setChecked(self.compact)
        self.button.setText("" if self.compact else text("menu"))
        self.button.setMaximumWidth(45 if self.compact else 16777215)
        self.host.brand.setText("MapleAP")

    def _apply(self):
        mode, skin = self.state.mode, self.state.skin
        scheme = getattr(W.QApplication.styleHints(), "colorScheme", lambda: None)()
        dark = mode == "dark" or (mode == "system" and scheme == Qt.ColorScheme.Dark)
        self.theme = t = theme_for(dark, skin == "pixel")
        self.actions[mode].setChecked(True)
        self.actions[skin].setChecked(True)
        host = self.host
        host.setPalette(t.palette())
        host.centralWidget().setProperty("paper", t.pixel)
        host.setStyleSheet(console_style(t))
        host.panel.run_mode_box.setStyleSheet(authority_style(t))
        host.dashboard.apply_theme(t)
        if host._map_dialog is not None:
            host._map_dialog.apply_theme(t)
        if host._manager:
            host._manager.apply_theme(t)
        host.panel.job_picker.apply_theme(t)
        decorations = [(host.panel.cb_pet_food, "pixel-pet")]
        for job in host.panel._job_widgets.values():
            decorations.extend((cb, "pixel-spark") for cb in job.buff_checks.values())
        for widget, image in decorations:
            widget.setIcon(QtGui.QIcon(ui_image(image)) if t.pixel else QtGui.QIcon())
            widget.setIconSize(QtCore.QSize(20, 20))
        host.brand.setFont(make_ui_font("Georgia" if t.pixel else "Segoe UI", 21, bold=True))
        host.brand_icon.setPixmap(ui_image("pixel-leaf" if t.pixel else "logo").scaled(
            34 if t.pixel else 28, 34 if t.pixel else 28, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation if t.pixel else Qt.TransformationMode.SmoothTransformation))
        host.templates.setIcon(QtGui.QIcon(ui_image("pixel-box")) if t.pixel else symbol("layers", t.accent))
        host.sample_player.setIcon(symbol("camera", t.accent))
        host.sample_player.setIconSize(QtCore.QSize(18, 18))
        host.templates.setIconSize(QtCore.QSize(24, 24) if t.pixel else QtCore.QSize(17, 17))
        host.takeover.setIcon(symbol("stop", t.danger))
        host.capture.setIcon(symbol("eye", t.on_solid))
        self.toggle.setIcon(symbol("sun" if t.dark else "moon", t.accent))
        self.button.setIcon(symbol("palette", t.accent))
        self.fold.setIcon(symbol("expand" if self.compact else "fold", t.accent))
        self.translate()
        host.update()

    def set_compact(self, enabled: bool):
        """Keep the original widgets, connections and session locks in both layouts."""
        enabled = bool(enabled)
        if self._compact == enabled or self.host._closing:
            return
        host = self.host
        if enabled:
            self._saved_geometry = host.saveGeometry()
            self._maximized = host.isMaximized()
            self._full_geometry = host.normalGeometry() if self._maximized else host.geometry()
            self._last_tab = host.dashboard.tabs.currentIndex()
            self._last_scroll = host.scroll.horizontalScrollBar().value(), host.scroll.verticalScrollBar().value()
            if self._maximized:
                host.showNormal()
        self._fit.stop()
        self._compact = enabled
        host.tool_group.setVisible(not enabled)
        host.header_divider.setVisible(not enabled)
        host.settings_area.setVisible(not enabled)
        host.dashboard.set_compact(enabled)
        host.dashboard.tabs.setCurrentIndex(0 if enabled else self._last_tab)
        host.set_compact_commands(enabled)
        self.fold.setIcon(symbol("expand" if enabled else "fold", self.theme.accent))
        self.translate()
        host.centralWidget().layout().activate()
        host.layout().activate()
        was_visible = host.isVisible()
        host.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, enabled)
        if was_visible:
            host.show()
        if enabled:
            self._fit_to_edge()
        else:
            if self._full_geometry:
                host.setGeometry(self._full_geometry)
            if self._maximized:
                host.showMaximized()
        self._fit.start(0)
        self._change(replace(self.state, compact=enabled))
        host._paint_preview()

    def _finish_layout(self):
        host = self.host
        if host._closing:
            return
        if self.compact:
            self._fit_to_edge()
        elif self._full_geometry and not self._maximized:
            host.setGeometry(self._full_geometry)
        x, y = (0, 0) if self.compact else self._last_scroll
        host.scroll.horizontalScrollBar().setValue(x)
        host.scroll.verticalScrollBar().setValue(y)

    def _fit_to_edge(self):
        host = self.host
        if not self.compact or host._closing:
            return
        screen = host.screen().availableGeometry()
        width = max(360, host.minimumSizeHint().width())
        height = min(max(700, host.minimumSizeHint().height()),
                     screen.height() - (host.frameGeometry().height() - host.height()) - 16)
        host.resize(width, height)
        frame = host.frameGeometry()
        top = max(screen.top(), min(host.y(), screen.bottom() - frame.height() - 10))
        host.move(max(screen.left(), screen.right() - frame.width() - 10), top)
