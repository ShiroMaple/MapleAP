"""
Qt application launcher with dark theme styling.
"""

import sys
from src.gui.main_window import MainWindow
from src.gui.qt_compat import QApplication, QColor, QFont, QPalette


def launch_gui() -> int:
    """Initialize Qt Application, apply stylesheet, and display MainWindow."""
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)

    app.setStyle("Fusion")

    # Dark Theme Palette
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(24, 26, 31))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(220, 225, 230))
    palette.setColor(QPalette.ColorRole.Base, QColor(18, 20, 24))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(28, 30, 36))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Text, QColor(220, 225, 230))
    palette.setColor(QPalette.ColorRole.Button, QColor(36, 40, 48))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(220, 225, 230))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 60, 60))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(50, 110, 180))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)

    # Standard typography
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = MainWindow()
    window.show()

    return app.exec()
