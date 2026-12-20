"""Shared fixtures and platform selection for the automated tests."""

import os
import sys

import pytest


@pytest.fixture(scope="session")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from src.gui.qt_compat import QApplication

    return QApplication.instance() or QApplication([])


def pytest_collection_modifyitems(items):
    platforms = {"windows": ("win32", "Windows"), "macos": ("darwin", "macOS")}
    for item in items:
        for marker, (platform, label) in platforms.items():
            if item.get_closest_marker(marker) and sys.platform != platform:
                item.add_marker(pytest.mark.skip(reason=f"Requires {label}"))
