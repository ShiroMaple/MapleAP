"""
Shared Fusion dark theme styling helper usable by both main MSAP UI and standalone utilities.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

from src.gui.qt_compat import QApplication, QColor, QFont, QPalette, QtCore, QtGui

MIN_UI_FONT_PX: int = 12
DEFAULT_UI_FONT_PX: int = 13


def clamp_font_px(px: int) -> int:
    """Enforce the global >=12px UI typography floor."""
    return max(MIN_UI_FONT_PX, int(px))


def make_ui_font(
    family: str = "Segoe UI",
    pixel_size: int = DEFAULT_UI_FONT_PX,
    bold: bool = False,
) -> QFont:
    """Create a QFont with an explicit >=12px pixel size."""
    font = QFont(family)
    font.setPixelSize(clamp_font_px(pixel_size))
    if bold:
        font.setWeight(QFont.Weight.Bold)
    return font


def _ensure_offscreen_fonts(app: QApplication) -> None:
    """Windows' offscreen plugin may start with no system fonts and square glyph metrics."""
    if sys.platform != "win32" or app.platformName() != "offscreen" or QtGui.QFontDatabase.families():
        return
    if not os.environ.get("WINDIR"):
        return
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    for filename in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf", "msyh.ttc", "msyhbd.ttc",
                     "consola.ttf", "georgia.ttf", "georgiab.ttf"):
        path = fonts / filename
        if path.is_file():
            QtGui.QFontDatabase.addApplicationFont(str(path))


def translate_qt_dialogs(language: str) -> None:
    """Use the installed Qt translations for standard dialog buttons and menus."""
    app = QApplication.instance()
    if app is None or getattr(app, "_msap_qt_locale", None) == language:
        return
    old = getattr(app, "_msap_qt_translator", None)
    if old is not None:
        app.removeTranslator(old)
        old.deleteLater()
    translator = QtCore.QTranslator(app)
    directory = QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.LibraryPath.TranslationsPath)
    if language != "en_US" and translator.load("qtbase_" + language, directory):
        app.installTranslator(translator)
        app._msap_qt_translator = translator
    else:
        translator.deleteLater()
        app._msap_qt_translator = None
    app._msap_qt_locale = language


def apply_dark_theme(app: QApplication) -> QApplication:
    """Apply unified Fusion dark theme palette and typography to a Qt application."""
    _ensure_offscreen_fonts(app)
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(24, 26, 31))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(220, 225, 230))
    palette.setColor(QPalette.ColorRole.Base, QColor(18, 20, 24))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(28, 30, 36))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(32, 37, 45))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(236, 241, 248))
    palette.setColor(QPalette.ColorRole.Text, QColor(220, 225, 230))
    palette.setColor(QPalette.ColorRole.Button, QColor(36, 40, 48))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(220, 225, 230))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 60, 60))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(50, 110, 180))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    font = make_ui_font("Segoe UI", DEFAULT_UI_FONT_PX)
    tooltip = (
        f"QToolTip {{ background-color: #1f242d; color: #f3f4f6; "
        f"border: 1px solid #374151; font-size: {MIN_UI_FONT_PX}px; padding: 3px 6px; }}"
    )
    # Reapplying an unchanged application style repolishes every open window.
    if app.styleSheet() == tooltip and app.palette() == palette and app.font() == font:
        return app
    app.setStyle("Fusion")
    app.setPalette(palette)
    app.setFont(font)
    app.setStyleSheet(tooltip)
    return app
