"""Read-only console observations, never read by the policy or the actuator."""
from __future__ import annotations

import math
from numbers import Real

from .incidents import IncidentRecorder
from .incidents_archive import overlay, project


def _num(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _point(values):
    if isinstance(values, (list, tuple)) and len(values) == 2 and all(_num(v) for v in values):
        return list(map(float, values))


def landmarks(pipe, row, size, reach):
    """Collect this step's direct observations, in unscaled capture coordinates."""
    data = dict(position=_point(row.get("position")), facing=row.get("facing"),
                planned_side=row.get("side"), targets=[])
    for mob in (getattr(pipe, "direct", None) or ())[:24]:
        box = mob.get("box") if isinstance(mob, dict) else None
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(_num(v) for v in box):
            data["targets"].append(list(map(float, box)))
    ref = row.get("platform")
    if isinstance(ref, dict):
        limits = [ref.get(key) for key in ("left", "right", "x", "feet")]
        if all(_num(v) for v in limits):
            data["floor"] = list(map(float, limits))
    pos = data.get("position")
    policy = getattr(pipe, "policy", None)
    offset = getattr(pipe, "origin_offset", getattr(policy, "origin_offset", None))
    if pos and _num(offset):
        start = [pos[0], pos[1]-float(offset)]
        data.update(origin=start, reach=reach)
        dx, dy = row.get("target_dx"), row.get("target_dy")
        if _num(dx) and _num(dy):
            data["target"] = [start[0]+float(dx), start[1]+float(dy)]
    inference = row.get("inference")
    if isinstance(inference, dict) and _point(inference.get("target_pos")):
        data["target"] = _point(inference["target_pos"])
    return overlay(data, size)


class RunReview:
    """A best-effort sink. Errors here are never actuator failures."""
    def __init__(self, args, profile, executor, observer, *, quality=82):
        self.clips = None
        self.observer = observer
        self.errors = 0
        combat = profile.get("combat", {})
        self.reach = [combat.get(k) for k in ("attack_reach_x", "attack_reach_up", "attack_reach_down")]
        if getattr(args, "incident_clips", False) and not getattr(args, "no_tail", False):
            try:
                self.clips = IncidentRecorder(args.output, enabled=True, images=True, jpeg_quality=quality,
                                              hp_stop_pct=executor.hp_min, grace_ms=executor.cfg.grace*1000)
            except Exception:
                self.errors += 1
        if observer is not None:
            bind = getattr(observer, "bind_review", None)
            if callable(bind):
                bind(self.clips, getattr(args, "show_evidence", False))

    def decision(self, pipe, row, frame):
        live = self.observer is not None and getattr(self.observer, "show_evidence", False) is True
        if not (self.clips or live):
            return
        try:
            size = [int(frame.shape[1]), int(frame.shape[0])]
            marks = landmarks(pipe, row, size, self.reach)
            if self.clips:
                self.clips.decision(row, overlay=marks)
            if live:
                view = project(row, decision=True, landmarks=marks, size=size)
                row["_review"] = dict(size=size, decision=view)
        except Exception:
            self.errors += 1

    def finish(self, reason, stop_timing):
        if self.clips is None:
            return {"enabled": False, "errors": self.errors} if self.errors else None
        try:
            info = self.clips.finish(reason, stop_timing=stop_timing, timeout=1.5)
            info["errors"] += self.errors
            return info
        except Exception:
            return {"enabled": False, "errors": self.errors+1}
