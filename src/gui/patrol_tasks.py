"""Lightweight background jobs. A closed window owns no running QThread."""
from __future__ import annotations

from src.gui.qt_compat import QtCore, Qt, Signal


class _Result(QtCore.QObject):
    done = Signal(int, object, str)


class Task(QtCore.QRunnable):
    def __init__(self, generation, fn, callback):
        super().__init__()
        self.generation = generation
        self.fn = fn
        self.result = _Result()
        self.result.done.connect(callback, Qt.ConnectionType.QueuedConnection)

    def run(self):
        try:
            payload, error = self.fn(), ""
        except Exception as exc:
            payload, error = None, type(exc).__name__
        self.result.done.emit(self.generation, payload, error)


def run_task(generation, fn, callback):
    """Pass a bound receiver and capture only non-Qt data in fn."""
    QtCore.QThreadPool.globalInstance().start(Task(generation, fn, callback))
