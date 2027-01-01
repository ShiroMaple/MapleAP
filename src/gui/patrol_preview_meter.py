"""Opt-in, passive statistics for the existing preview. Never creates a capture or input device."""
from __future__ import annotations

import os
import sys
from time import monotonic

from src.core.config import config
from src.earnings import HUD_SELECTIONS, history
from src.earnings.session import RunAccounting, reader_for
from src.gui.patrol_efficiency import text


def current_character(owner, identity):
    """Use only the identity bound to this client, never a free-form HUD string."""
    if getattr(owner, "_offline", False):
        return None
    if getattr(owner, "profile", None) != "classic_cn":
        return getattr(identity, "character", None) if getattr(identity, "matched", False) else None
    if not getattr(identity, "name", None) or not getattr(identity, "job", None):
        return None
    active = getattr(getattr(owner, "panel", None), "_active_job", None)
    if active is not None:
        from tools.classic_session import identity_key
        key = identity_key(identity)
        if getattr(active(), "character", None) == key:
            return key
    return None


class PreviewMeter:
    """The GUI owns transitions. The one-slot reader owns decoding, stats and writes."""

    def __init__(self, owner):
        self.owner = owner
        self.page = owner.dashboard.efficiency
        self.session = None
        self.paused = self.missing = self.unverified = False
        self.character = self.handle = self.shape = None
        self.last_frame = self.armed_at = None
        self.page.meter.clicked.connect(self.toggle)
        self.page.meter_pause.clicked.connect(self.pause)

    def _available(self):
        owner = self.owner
        return (sys.platform in ("win32", "darwin") and owner.profile in HUD_SELECTIONS
                and owner.record_rates.isChecked() and os.environ.get("MAPLEAP_EFFICIENCY") != "0"
                and not owner.transport.busy and not owner._locked and not owner._closing
                and not owner._annotation and not owner.plan and not owner._scan_mode
                and not owner._sampling and not owner._manager and not owner._offline)

    def sync(self):
        owner, page = self.owner, self.page
        visible = self._available()
        ready = visible and owner._monitor and owner.source is not None
        if not ready and self.session is not None:
            self.finish()
        active = self.session is not None
        page.meter.setVisible(visible)
        page.meter.setEnabled(ready)
        page.meter.setText(text("preview_stop" if active else "preview_timer"))
        page.meter.setToolTip(text("preview_session" if ready else "preview_ready"))
        page.meter_pause.setVisible(active)
        page.meter_pause.setText(text("preview_resume" if self.paused else "preview_pause"))

    def toggle(self):
        if self.session is not None:
            self.finish()
            self.owner._sync()
            return
        owner = self.owner
        if not self._available() or not owner._monitor or owner.source is None:
            return
        try:
            profile = config.profile_data(owner.profile)
            reader = reader_for(owner.profile, profile)
            if not reader.enabled:
                raise ValueError("No calibrated preview reader")
            self.shapes = tuple((h, w, 3) for w, h in reader.sizes)
            self.character = current_character(owner, owner._identity)
            self.handle = self.last_frame = None
            self.paused = self.unverified = False
            self.missing = True
            self._missing_reported = False
            self.armed_at = monotonic()
            self.session = RunAccounting(owner.profile, profile, "preview", False, reader=reader,
                                         started=self.armed_at, character_id=self.character,
                                         root=history.directory())
            self.session.focus(False, self.armed_at)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError):
            owner._log(text("preview_shape"))
            return
        self.page.present(None)
        owner._sync()

    def _transition(self, *, paused=None, missing=None, unverified=None, at=None):
        before = self.paused or self.missing or self.unverified
        if paused is not None:
            self.paused = paused
        if missing is not None:
            self.missing = missing
        if unverified is not None:
            self.unverified = unverified
        after = self.paused or self.missing or self.unverified
        if before != after:
            stamp = monotonic() if at is None else at
            self.session.focus(not after, stamp)
            if not after:
                self.armed_at = stamp

    def pause(self):
        if self.session is not None:
            self._transition(paused=not self.paused)
            self.owner._sync()

    def identify(self, identity):
        if self.session is None:
            return
        character = current_character(self.owner, identity)
        if self.character and character and self.character != character:
            self.finish()
            self.owner._log(text("preview_changed"))
        elif self.character:
            self._transition(unverified=not character)
        elif character:
            # A session that started anonymously stays anonymous in history.
            self.character = character

    def tick(self, frame, at, handle):
        session = self.session
        if session is None:
            return
        if at is None or not handle:
            if not self._missing_reported:
                self._transition(missing=True)
                self.owner._log(text("preview_wait"))
                self._missing_reported = True
        elif at >= self.armed_at and (self.last_frame is None or at > self.last_frame):
            if self.handle is not None and self.handle != handle:
                self.finish()
                self.owner._sync()
                self.owner._log(text("preview_changed"))
                return
            if getattr(frame, "shape", None) not in self.shapes or getattr(frame, "dtype", None) != "uint8":
                self.finish()
                self.owner._sync()
                self.owner._log(text("preview_shape"))
                return
            self.handle, self.last_frame = handle, at
            self._missing_reported = False
            self._transition(missing=False, at=at)
            if not self.paused and not self.unverified:
                session.offer(frame, at)
        # Poll the once-a-second immutable report on the UI thread. Never
        # dispatch a queued callback into a different character or worker.
        report = session.report
        if report is not None and report is not self.page.report:
            self.page.present(report)

    def finish(self):
        session, self.session = self.session, None
        if session is None:
            return
        report = session.finish()
        if report and report["final"] and report["earnings"]["quality"]["confirmed"]:
            self.page.present(report)
            if not session.saved:
                self.owner._log(text("failed"))
        else:
            self.page.present(None)
            self.owner._log(text("preview_empty" if report and report["final"] else "failed"))
        self.page.meter_pause.hide()
        self.page.meter.setText(text("preview_timer"))
