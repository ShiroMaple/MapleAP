"""One patrol console for every client, with profile-specific capabilities."""
import os
from pathlib import Path
import sys

import yaml

from src.core.config import config
from src.core.game_profiles import calibration_id, selection_id
from src.core.context import context
from src.core.paths import get_bundle_root, resolve_resource_path
from src.gui.qt_compat import QApplication, QIcon, Qt, QtCore
from src.gui.theme import apply_dark_theme
from src.version import __version__


def has_patrol_console(profile):
    if sys.platform not in ("darwin", "win32") or profile not in config.list_profiles():
        return False
    profile = calibration_id(profile)
    path = Path(get_bundle_root()) / "config/profiles" / profile / "loadouts.yaml"
    if not path.is_file():
        return False
    defaults = yaml.safe_load(path.read_text(encoding="utf8"))
    return defaults.get("profile") == profile and defaults.get("desktop") is True


class Desktop(QtCore.QObject):
    """Own a single visible workspace, even without a calibrated loadout."""

    def __init__(self, *, remember=False):
        super().__init__()
        self.remember = remember
        self.window = None
        self.patrol = False
        self.select(config.get("active_profile"))

    def select(self, name):
        name = selection_id(name)
        if self.window is not None:
            if (not self.window.isVisible() or context.lie_detector_active
                    or self.sender() not in (None, self.window)):
                return
            # Recheck after the event queue drains. A patrol may have started
            # between selecting a profile and receiving the queued signal.
            if (not self.window.profile_box.isEnabled() or self.window.profile == name
                    or self.window.transport.busy or self.window._confirming or self.window._locked
                    or self.window._scan_mode or self.window._deferred_args or self.window._closing):
                return
        if name not in config.list_profiles() or context.is_running:
            return
        if name != config.get("active_profile") and not config.switch_profile(name, persist=True):
            return
        from src.gui.patrol_window import PatrolWindow
        patrol = has_patrol_console(name)
        if self.window:
            self.window.save_settings()
            self.window.detach_entry()
            self.window._stop_preview()
        new = PatrolWindow(name, desktop=QApplication.platformName() != "offscreen",
                           remember=self.remember)
        new.profile_changed.connect(self.select, Qt.ConnectionType.QueuedConnection)
        old, self.window = self.window, new
        self.patrol = patrol
        if old:
            new.restoreGeometry(old.appearance.save_geometry())
            new.appearance.inherit(old.appearance.state)
        if not new.isMaximized():
            available = new.screen().availableGeometry()
            new.resize(min(new.width(), available.width() - 20), min(new.height(), available.height() - 48))
        new.show()
        new.appearance.restore_layout()
        if old:
            old.close()
            old.deleteLater()


def create_application(argv: list[str]) -> QApplication:
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("MSAP")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("SRMP")
    icon_path = resolve_resource_path("resources/icons/MSAP.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    apply_dark_theme(app)
    return app


def launch_gui() -> int:
    app = create_application(sys.argv)
    desktop = Desktop(remember=True)
    return app.exec() if desktop.window is not None else 1
