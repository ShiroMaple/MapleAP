"""
GUI package containing PySide6/PyQt6 desktop interface components.
Lazy exports prevent lightweight entry points (e.g. `buff_timer.py`) from importing
the full main-window + engine/vision dependency graph when importing widgets like `BuffScheduleEditor`.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.gui.app import launch_gui
    from src.gui.main_window import MainWindow


def __getattr__(name: str):
    if name == "MainWindow":
        from src.gui.main_window import MainWindow
        return MainWindow
    if name == "launch_gui":
        from src.gui.app import launch_gui
        return launch_gui
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MainWindow", "launch_gui"]
