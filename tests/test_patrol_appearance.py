"""Offline checks for the console's shared shell, styles and safety controls."""
from __future__ import annotations

from copy import deepcopy
import json

import pytest

from src.core.config import config
from src.core.i18n import i18n, tr
from src.gui import classic_panel, patrol_appearance, patrol_preferences
from src.gui.patrol_appearance import Appearance
from src.gui.patrol_form import PatrolForm
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON, ui_image
from src.gui.patrol_window import PatrolWindow
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets, Signal
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from tools._desktop_package import DESKTOP_RESOURCES


class OfflineTransport(QtCore.QObject):
    packet = Signal(object)
    log = Signal(str)
    finished = Signal(int)

    def __init__(self):
        super().__init__()
        self.busy = False
        self.requests = []

    def start(self, _args):
        pytest.fail("Appearance controls must never launch a worker")

    def request(self, command):
        self.requests.append(command)
        return self.busy


def _flush(app):
    for _ in range(3):
        app.processEvents()


@pytest.fixture
def console(qapp, monkeypatch, tmp_path):
    apply_dark_theme(qapp)
    monkeypatch.setattr(config, "_config", deepcopy(config._config))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    monkeypatch.setattr(patrol_appearance, "default_path", lambda: tmp_path / "appearance.json")
    monkeypatch.setattr(patrol_preferences, "default_preferences_path", lambda: tmp_path / "patrol.json")
    monkeypatch.setattr(classic_panel, "default_classic_prefs_path", lambda: tmp_path / "classic.json")
    settings = QtCore.QSettings(str(tmp_path / "desktop.ini"), QtCore.QSettings.Format.IniFormat)
    monkeypatch.setattr(QtCore, "QSettings", lambda: settings)
    windows = []

    def create(profile="mscw_classic", remember=False):
        assert config.switch_profile(profile, persist=False)
        win = PatrolWindow(profile, remember=remember, desktop=False, transport=OfflineTransport(),
                           preview_factory=lambda: pytest.fail("Unexpected capture"))
        windows.append(win)
        win.show()
        win.appearance.restore_layout()
        _flush(qapp)
        return win

    yield create
    for win in windows:
        win.transport.busy = False
        win.close()
        win.deleteLater()
    _flush(qapp)


def test_explicit_fallback_for_invalid_preferences(tmp_path):
    path = tmp_path / "appearance.json"
    assert Appearance.read(path) == Appearance()
    for value in ("{", "null", "[]", '{"mode": {}, "compact": "false", "skin": "unknown"}'):
        path.write_text(value, encoding="utf-8")
        assert Appearance.read(path) == Appearance()
    path.write_text('{"mode": "dark", "skin": ["pixel"], "compact": true}', encoding="utf-8")
    assert Appearance.read(path) == Appearance("dark", "standard", True)


@pytest.mark.parametrize("profile", ["classic_cn", "mscw_classic", "mscw_modern"])
def test_shared_layout_and_no_selection_side_effects(qapp, console, tmp_path, profile):
    win = console(profile)
    bar, dash = win.appearance, win.dashboard
    controls = win.classic if win._cn else win.panel
    assert isinstance(controls.form, PatrolForm)
    assert controls.form.routes.count() == (1 if win._cn else 4)
    assert win.mode_controls.isVisible()
    assert win.mode_switch.isVisible() and win.panel.isVisible()
    assert win.panel.run_mode_box.isVisible() and win.mode_controls is win.mode_switch
    if win._cn:
        controls.seconds.setValue(75)
        assert dash.clock.text() == controls.seconds.text()
        assert not win.run.isEnabled() and not win.manual.isEnabled()
    else:
        controls.cb_timer.setChecked(True)
        controls.spin_seconds.setValue(75)
        controls.radio_read_only.setChecked(True)
        controls.env_tabs.setCurrentIndex(controls._env_order.index("same"))
    before = deepcopy(controls.export_preferences())
    active = config.get("active_profile")
    assert bar.state == Appearance()
    bar.actions["light"].trigger()
    assert bar.theme == MAPLE and dash.preview.art.size() == ui_image("autumn").size()
    bar.toggle.click()
    assert bar.theme == MOON and bar.actions["dark"].isChecked()
    bar.actions["pixel"].trigger()
    assert bar.theme == JOURNAL_NIGHT
    bar.toggle.click()
    _flush(qapp)
    assert bar.theme == JOURNAL and dash.card.x() < dash.media.x()
    bar.actions["standard"].trigger()
    _flush(qapp)
    assert bar.theme == MAPLE and dash.card.x() > dash.media.x()
    assert controls.export_preferences() == before
    assert win.profile == active == config.get("active_profile")
    assert not win.transport.requests and not win.transport.busy
    assert not (tmp_path / "appearance.json").exists()
    assert not (tmp_path / "config_user.yaml").exists()


def test_system_theme_updates_both_skins_and_respects_manual_override(qapp, console, monkeypatch):
    class Hints(QtCore.QObject):
        colorSchemeChanged = Signal(object)
        scheme = Qt.ColorScheme.Light

        def colorScheme(self):
            return self.scheme

        def change(self, scheme):
            self.scheme = scheme
            self.colorSchemeChanged.emit(scheme)
            _flush(qapp)

    hints = Hints()
    monkeypatch.setattr(QtWidgets.QApplication, "styleHints", staticmethod(lambda: hints))
    win = console()
    bar = win.appearance
    assert bar.actions["system"].isChecked() and bar.theme == MAPLE
    hints.change(Qt.ColorScheme.Dark)
    assert bar.theme == MOON
    bar.actions["pixel"].trigger()
    assert bar.theme == JOURNAL_NIGHT
    hints.change(Qt.ColorScheme.Light)
    assert bar.theme == JOURNAL
    bar.toggle.click()
    hints.change(Qt.ColorScheme.Dark)
    hints.change(Qt.ColorScheme.Light)
    assert bar.actions["dark"].isChecked() and bar.theme == JOURNAL_NIGHT
    bar.actions["system"].trigger()
    assert bar.state.mode == "system" and bar.theme == JOURNAL
    assert not win.transport.requests


def test_compact_restores_history_geometry_and_frame(qapp, console):
    win = console()
    win.setGeometry(38, 40, 1050, 765)
    win.dashboard.tabs.setCurrentIndex(1)
    _flush(qapp)
    original = win.geometry()
    win._picture = QtGui.QPixmap(400, 225)
    win._picture.fill(QtGui.QColor("#28a166"))
    win._paint_preview()
    bar = win.appearance
    bar.fold.click()
    _flush(qapp)
    assert win.width() <= 400 and bar.dock_action.isChecked()
    assert win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    assert win.dashboard.tabs.currentIndex() == 0
    assert not win.settings_area.isVisible()
    assert win.takeover.isVisible() and win.capture.isVisible()
    assert not win.dashboard.preview.text()
    for skin in ("pixel", "standard"):
        bar.set_skin(skin)
        bar.toggle.click()
        _flush(qapp)
        preview = win.dashboard.preview
        assert preview.pixmap().toImage().pixelColor(1, 1).name() == "#28a166"
        assert preview.pixmap().size() == win._picture.size().scaled(preview.size(), Qt.AspectRatioMode.KeepAspectRatio)
    bar.dock_action.trigger()
    _flush(qapp)
    assert not bar.compact
    assert not win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    assert win.geometry() == original
    assert win.dashboard.tabs.currentIndex() == 1
    assert win.settings_area.isVisible() and win.mode_controls.isVisible()


@pytest.mark.parametrize("profile", ["mscw_classic", "classic_cn"])
def test_compact_retains_session_lock_and_stop(qapp, console, profile):
    win = console(profile)
    win.transport.busy = True
    win.state = "running"
    win._sync()
    win.appearance.set_skin("pixel")
    win.appearance.fold.click()
    win.appearance.toggle.click()
    _flush(qapp)
    assert win.takeover.isVisible() and win.takeover.isEnabled()
    assert not win.profile_box.isEnabled()
    assert not win.capture.isVisible()
    if win._cn:
        assert not win.classic.isEnabled() and not win.panel.run_mode_box.isEnabled()
        assert not win.run.isEnabled() and not win.classic.edit.isEnabled()
    else:
        assert not win.panel.run_mode_box.isEnabled()
        assert not win.panel.job_picker.isEnabled()
    assert win.transport.requests == []
    win.takeover.click()
    assert win.transport.requests == ["takeover"]
    assert win._locked and win.state == "stopping"
    win.appearance.fold.click()
    _flush(qapp)
    assert not win.profile_box.isEnabled()
    assert not win.takeover.isEnabled()


@pytest.mark.parametrize("exit_code", [0, 1])
def test_classic_stop_reason_visible_when_folded(qapp, console, exit_code):
    win = console("classic_cn")
    win.appearance.set_compact(True)
    win.transport.busy = True
    win.transport.packet.emit({"kind": "final", "stop": "hold_expired", "elapsed": 3.22})
    win.transport.busy = False
    win.transport.finished.emit(exit_code)
    _flush(qapp)
    assert win.dashboard.note.isVisible()
    assert "hold_expired" in win.dashboard.note.text()
    assert win.dashboard.note.text() == win.classic.status.text()
    assert win.dashboard.note.property("tone") == "warn"


def test_saved_appearance_and_normal_geometry_survive_restart(qapp, console, tmp_path):
    win = console(remember=True)
    win.appearance.set_mode("dark")
    win.appearance.set_skin("pixel")
    original = win.saveGeometry()
    win.appearance.set_compact(True)
    _flush(qapp)
    win.close()
    assert QtCore.QSettings().value("patrol/geometry") == original
    data = json.loads((tmp_path / "appearance.json").read_text(encoding="utf-8"))
    assert data == {"mode": "dark", "skin": "pixel", "compact": True}
    reopened = console("classic_cn", remember=True)
    assert reopened.appearance.theme == JOURNAL_NIGHT
    assert reopened.appearance.compact and reopened.width() <= 400
    reopened.appearance.fold.click()
    _flush(qapp)
    assert reopened.width() > 650 and reopened.classic.isVisible()
    assert not (tmp_path / "config_user.yaml").exists()


@pytest.mark.parametrize("locale", ["zh_CN", "zh_TW", "en_US"])
def test_localized_appearance_and_minimum_fonts(qapp, console, monkeypatch, locale):
    monkeypatch.setattr(i18n, "current_language", locale)
    win = console()
    win.resize(960, 620)
    for mode, skin in (("dark", "standard"), ("light", "pixel")):
        win.appearance.set_mode(mode)
        win.appearance.set_skin(skin)
        _flush(qapp)
        assert win.rect().contains(win.takeover.mapTo(win, win.takeover.rect().bottomRight()))
        assert win.scroll.verticalScrollBar().maximum() > 0
        for button in (win.run, win.manual, win.capture, win.takeover):
            assert button.fontMetrics().horizontalAdvance(button.text()) <= button.contentsRect().width()
        dialog = QtWidgets.QMessageBox(win)
        dialog.setText(win.dashboard.note.text())
        dialog.ensurePolished()
        assert dialog.palette().window().color().name() == win.appearance.theme.panel
        dialog.deleteLater()
        for key, action in win.appearance.actions.items():
            assert action.text() == tr("appearance." + key)
            assert not action.text().startswith("appearance.")
        for widget in win.findChildren(QtWidgets.QWidget):
            font = widget.font()
            assert font.pixelSize() >= MIN_UI_FONT_PX or font.pointSizeF() >= 9, widget.objectName()


def test_bundled_appearance_images_are_loadable(qapp):
    names = [name for name in DESKTOP_RESOURCES if name.startswith("resources/ui/")]
    assert {"resources/ui/" + name + ".png" for name in ("autumn", "moon", "sakura", "meadow")} <= set(names)
    for path in names:
        assert not ui_image(path.split("/")[-1].removesuffix(".png")).isNull(), path
