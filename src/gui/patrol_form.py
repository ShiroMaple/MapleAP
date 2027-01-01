"""One layout for the patrol settings, populated by the active client's controls."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.core.config import config
from src.safety.health_pause import HealthPause
from src.gui.qt_compat import Qt, QtWidgets as W

COMBAT_MODES = ("target", "walk", "timed")


class CombatSelector(W.QComboBox):
    """An explicit run choice. Changing language must preserve its data."""
    def __init__(self, owner, host):
        super().__init__(owner)
        for mode in COMBAT_MODES:
            self.addItem("", mode)
        self.extra = None
        if hasattr(host, "menu") and hasattr(host.menu, "addMenu"):
            self.extra = host.menu.addMenu("")
            item = W.QWidgetAction(self.extra)
            item.setDefaultWidget(self)
            self.extra.addAction(item)
        else:
            self.hide()
        self.translate()

    def translate(self):
        from src.core.i18n import tr
        for i, mode in enumerate(COMBAT_MODES):
            self.setItemText(i, str(tr("patrol_ui.cn_mode_" + mode)))
        if self.extra is not None:
            self.extra.setTitle(str(tr("patrol_ui.cn_mode_label")))
        self.setToolTip(str(tr("patrol_ui.cn_mode_tip")))


@dataclass(frozen=True)
class PatrolDefaults:
    """Desktop choices only. Never use another client's inputs or calibration."""
    execute: bool
    supply: tuple[int, int]
    include_candidates: bool
    record_mode: str
    health: HealthPause

    @classmethod
    def read(cls, profile: str | None = None):
        def baseline():
            return yaml.safe_load(Path(config._resolved_default_path()).read_text("utf8"))["patrol_desktop"]

        if profile is None or profile == config.get("active_profile"):
            settings = config.get("patrol_desktop", {})
        else:
            # A preferences editor can open an inactive client without switching sessions.
            settings = baseline()
            try:
                local = config.profile_data(profile).get("patrol_desktop")
            except (OSError, ValueError, yaml.YAMLError):
                local = None
            if isinstance(local, dict):
                settings.update(local)
        if not isinstance(settings, dict):
            settings = {}

        def percent(name):
            value = settings.get(name)
            return value if type(value) is int and 0 <= value <= 100 else 0

        mode = settings.get("record_mode")
        health = HealthPause.read(settings)
        if health is None:
            health = HealthPause.read(baseline())
            if health is None:
                raise ValueError("Missing default health protection")
        return cls(settings.get("execute") is True, (percent("hp_pct"), percent("mp_pct")),
                   settings.get("include_candidates") is True,
                   mode if mode in ("final_tail", "final_only", "full") else "final_only", health)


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
