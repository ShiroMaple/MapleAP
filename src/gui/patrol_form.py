"""One layout for the patrol settings, populated by the active client's controls."""
from __future__ import annotations

from src.gui.qt_compat import Qt, QtWidgets as W


class PatrolForm(W.QVBoxLayout):
    """Supply and session options, behavior, then character and route side by side."""

    def __init__(self, parent: W.QFrame):
        super().__init__(parent)
        self.setContentsMargins(9, 7, 9, 7)
        self.setSpacing(6)
        self.top_bar, self.top = self._row("patrolTopBar")
        self.common_bar, self.common = self._row("patrolCommonBar")

        split = W.QHBoxLayout()
        split.setSpacing(9)
        self.job_card = W.QFrame(parent)
        self.job_card.setObjectName("patrolJobCard")
        self.job = W.QVBoxLayout(self.job_card)
        self.job.setContentsMargins(10, 7, 10, 7)
        self.job.setSpacing(5)
        self.routes = W.QTabWidget(parent)
        self.routes.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        split.addWidget(self.job_card, 12)
        split.addWidget(self.routes, 9)
        self.addLayout(split, 1)

    def _row(self, name):
        frame = W.QFrame(self.parentWidget())
        frame.setObjectName(name)
        row = W.QHBoxLayout(frame)
        row.setContentsMargins(10, 4, 10, 4)
        row.setSpacing(8)
        self.addWidget(frame)
        return frame, row
