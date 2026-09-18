"""
Automated unit tests for Desktop GUI interface and widgets.
"""

import sys
import pytest
from src.gui.qt_compat import QApplication
from src.gui.main_window import MainWindow


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    return app


def test_main_window_instantiation(qapp):
    window = MainWindow()
    assert window is not None
    assert window.tabs.count() == 4

    # Test UI tick
    window._on_ui_tick()
    assert window.lbl_fps.text().startswith("FPS:")

    # Test tab switching
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
        qapp.processEvents()

    # Verify widget rendering grab
    pix = window.grab()
    assert pix.width() > 0 and pix.height() > 0

    window.close()
