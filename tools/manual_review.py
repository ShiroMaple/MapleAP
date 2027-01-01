"""Bind a manual session's verified frames and synthetic input receipts to its local recording."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import logging
from pathlib import Path
import re
from threading import Event

from src.core.paths import get_runtime_root

logger = logging.getLogger("MSAP.ManualRecording")


def add_recording_arguments(parser):
    parser.add_argument("--record-mode", choices=("full", "final_tail", "final_only", "strikes"))
    parser.add_argument("--record-id")
    parser.add_argument("--incident-clips", action="store_true")
    parser.add_argument("--show-evidence", action="store_true")


def validate_recording(args, parser):
    # A directory identifier, never a worker-supplied file system path.
    if (args.record_id is None) != (args.record_mode is None):
        parser.error("Expected both --record-id and --record-mode")
    if args.record_id is not None:
        if not (re.fullmatch(r"manual_[0-9]{8}_[0-9]{6}_[0-9]{6}", args.record_id)
                and re.fullmatch(r"[a-zA-Z0-9_-]+", args.character)):
            parser.error("Invalid manual recording identifier")
        try:
            datetime.strptime(args.record_id, "manual_%Y%m%d_%H%M%S_%f")
        except ValueError:
            parser.error("Invalid manual recording timestamp")
    if args.record_mode == "strikes" and not args.execute:
        parser.error("Attack samples require execution")
    if args.incident_clips and args.record_mode in (None, "final_only"):
        parser.error("Incident clips require a recording that permits extra samples")


class ManualReview:
    """Owned by the capture loop. Input only appends small, completed action receipts."""

    def __init__(self, args, observer, profile, started, hp_stop):
        self._observer = observer
        self._mode = args.record_mode
        self._failed = Event()
        self._recording = self._clips = None
        self._pending = deque()
        if self._mode:
            try:
                from src.core.manual_recording import ManualRecording
                from src.decision.v112 import settings

                root = Path(get_runtime_root()).resolve()
                output = root / "build" / "v015" / "gui" / args.character / args.record_id
                if output.resolve() != output:
                    raise ValueError("Linked manual recording path")
                self._recording = ManualRecording(
                    output, mode=self._mode, profile=args.profile, job=args.job,
                    character=args.character, execute=args.execute, started=started,
                    image_cfg=settings(profile), on_error=self._error,
                )
                if args.incident_clips:
                    from src.replay.incidents import IncidentRecorder
                    self._clips = IncidentRecorder(output, enabled=True, images=True, hp_stop_pct=hp_stop)
            except Exception as exc:
                self._error(exc)
        bind = getattr(observer, "bind_review", None)
        if callable(bind):
            bind(self._clips, args.show_evidence)

    def _error(self, error):
        if not self._failed.is_set():
            self._failed.set()
            logger.warning("Manual recording failed: %s", error)
            try:
                self._observer.event("recording_error", reason="recording_failed")
            except Exception:
                logger.debug("Could not report recording failure", exc_info=True)

    def sent(self, sent, press_time, **details):
        if self._recording is not None:
            self._pending.append(dict(sent=sent, press_time=press_time, **details))

    def observe(self, index, at, frame, hp, mp, *, preview):
        live = preview and getattr(self._observer, "show_evidence", False)
        if not (self._recording or live):
            return None
        row = dict(frame=index, time=at, action="manual", phase="manual", reason="manual", hp=hp, mp=mp)
        # A command completed during capture belongs to a subsequent observation.
        # Keep the press time even when there is no later frame before shutdown.
        actions = []
        while self._pending and self._pending[0]["press_time"] <= at:
            actions.append(self._pending.popleft())
        if actions:
            row.update(actions[-1], actions=actions)
        try:
            if self._recording:
                self._recording.offer(row, frame)
            if self._clips:
                self._clips.capture(index, at, frame)
                self._clips.decision(row)
                if actions:
                    self._clips.execution(row)
            if live:
                from src.replay.incidents_archive import project
                size = [frame.shape[1], frame.shape[0]]
                return dict(size=size, decision=project(row, decision=True, size=size))
        except Exception as exc:
            self._error(exc)
        return None

    def finish(self, reason, ended):
        if self._mode is None:
            return {}
        result = dict(mode=self._mode, captured=0, saved=0, failed=True)
        if self._recording is not None:
            try:
                result = self._recording.finish(reason, ended, pending_actions=list(self._pending))
            except Exception as exc:
                self._error(exc)
        if self._clips:
            try:
                stats = self._clips.finish(reason)
                if stats.get("errors"):
                    self._error("incident clips")
            except Exception as exc:
                self._error(exc)
        if self._failed.is_set():
            result["failed"] = True
        return {"recording": {k: result[k] for k in (
            "mode", "captured", "saved", "dropped", "failed", "final_frame", "rows"
        ) if k in result}}
