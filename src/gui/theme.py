"""
Shared Fusion dark theme styling helper usable by both main MSAP UI and standalone utilities.
"""

from __future__ import annotations

from src.gui.qt_compat import QApplication, QColor, QFont, QPalette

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


def apply_dark_theme(app: QApplication) -> QApplication:
    """Apply unified Fusion dark theme palette and typography to a Qt application."""
    app.setStyle("Fusion")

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
    app.setPalette(palette)

    app.setFont(make_ui_font("Segoe UI", DEFAULT_UI_FONT_PX))
    app.setStyleSheet(
        f"QToolTip {{ background-color: #1f242d; color: #f3f4f6; "
        f"border: 1px solid #374151; font-size: {MIN_UI_FONT_PX}px; padding: 3px 6px; }}"
    )
    return app
