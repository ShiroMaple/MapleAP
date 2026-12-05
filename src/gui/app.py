"""
Qt application launcher with dark theme styling.
"""

import os
import sys
from src.core.paths import resolve_resource_path
from src.gui.main_window import MainWindow
from src.gui.qt_compat import QApplication, QIcon
from src.gui.theme import apply_dark_theme


def launch_gui() -> int:
    """Initialize Qt Application, apply stylesheet, and display MainWindow."""
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)

    app.setApplicationName("MSAP")
    app.setApplicationVersion("v0.1.0")
    app.setOrganizationName("SRMP")
    icon_path = resolve_resource_path("resources/icons/MSAP.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    apply_dark_theme(app)

    window = MainWindow()
    window.show()

    return app.exec()
