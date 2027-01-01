"""MSCW player observations for one planner tick. Never issue or renew input.

The only policy hook checks a *new* detector result from this very call. The
public summary and the timestamp of an older lock have no control authority.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


EVIDENCE_CODES = {
    "plate": frozenset("full partial full_pending partial_pending ambiguous missing local_full seed unknown".split()),
    "head": frozenset("hint pending missing unknown".split()),
    "marker": frozenset("direct off_layer conflict review missing unknown".split()),
    "camera": frozenset("stable shift reference uncertain recovering timeout stationary unknown".split()),
    "platform": frozenset("available missing unknown".split()),
    "facing": frozenset("left right back unknown".split()),
    "support_wait": frozenset("airborne landing platform_missing edge_guard unknown".split()),
}


@dataclass(frozen=True, slots=True)
class PlateSample:
    """A fresh object per locate() call, including failures. No pixels or coordinates."""

    kind: str
    score: float | None = None
    confirmations: int = 0
    head: str = "unknown"


def _code(field, value):
    return value if isinstance(value, str) and value in EVIDENCE_CODES[field] else "unknown"


def _point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(type(v) in (float, int) and isfinite(v) for v in value))


def _marker(bounds):
    if not isinstance(bounds, dict):
        return "unknown"
    state = bounds.get("state")
    if state == "map_mismatch":
        return "conflict"
    if state == "map_review":
        return "review"
    if state in ("lost", "occluded"):
        return "missing"
    if _point(bounds.get("xy")):
        if state == "off_layer":
            return "off_layer"
        if state in ("inside", "near_left", "near_right", "narrow", "outside_left",
                     "outside_right", "exceeded_left", "exceeded_right"):
            return "direct"
    return "unknown"


def _camera(row, captured):
    camera = row.get("camera") or {}
    # StablePlatform can retain metrics from the last tick on an early stop.
    if camera.get("at", captured) != captured:
        return "unknown"
    view = _code("camera", camera.get("view"))
    if view not in ("uncertain", "timeout") and (camera.get("waiting") or row.get("camera_rebuilding")):
        return "recovering"
    return view


def _sample(scene):
    result = getattr(getattr(scene, "plate", None), "observation", None)
    return result if isinstance(result, PlateSample) else None


def _support_wait(scene, row, marker):
    """Label the final wait, without inferring a landing from an absent platform."""
    reason = row.get("reason")
    if row.get("action") not in ("pause", "wait"):
        return None
    if reason in ("edge_guard", "narrow_support", "bounds_turn_blocked", "bounds_turn_margin"):
        return "edge_guard"
    if reason == "confirm_landing":
        return "landing"
    if reason not in ("await_support", "bounds_return_wait"):
        return None
    bounds = row.get("patrol_bounds") or {}
    if (marker not in ("direct", "off_layer") or bounds.get("source") == "nameplate"
            or (row.get("localization") or {}).get("measured_map") is False):
        return "unknown"
    y, tolerance = bounds.get("y"), bounds.get("tolerance")
    if not _point((y, tolerance)) or tolerance < 0:
        return "unknown"
    delta = bounds["xy"][1] - y
    if delta < -tolerance or row.get("paired_airborne"):
        return "airborne"
    if (delta > tolerance or row.get("head_only") or not _point(row.get("position"))
            or row.get("facing") == "back" or row.get("platform")):
        return "unknown"
    support = getattr(scene, "support", None)
    history = getattr(support, "bounds", None)
    if history is not None:
        if not history:
            return "platform_missing"
        needed = getattr(getattr(support, "cfg", None), "settle_frames", 0)
        if getattr(support, "abrupt", False) or len(history) < needed:
            return "landing"
    return "unknown"


class PlayerEvidence:
    """Decision-thread only. An older plate is remembered by time, never by position."""

    def __init__(self, timeout_s):
        self._timeout = timeout_s
        self._last_plate = self._last_frame = self._scene_id = None
        self._before = self._at = None

    def begin(self, scene, captured):
        if (self._scene_id != id(scene) or self._last_frame is None
                or not 0 < captured - self._last_frame < self._timeout):
            self._last_plate = None
        self._scene_id = id(scene)
        self._last_frame = self._at = captured
        self._before = _sample(scene)
        self._initial = getattr(scene, "plate", None) is None

    def pending(self, scene, captured):
        """Veto a recovery pulse only on a unique, unconfirmed current glyph match."""
        if self._at is None or self._at != captured or id(scene) != self._scene_id:
            return False
        sample = _sample(scene)
        return bool(sample is not None and sample is not self._before and sample.confirmations > 0
                    and sample.kind in ("full_pending", "partial_pending"))

    def finish(self, scene, row, captured):
        changed = id(scene) != self._scene_id
        sample = _sample(scene)
        if sample is self._before or self._at != captured:
            sample = None
        self._before = self._at = None

        located = _point(row.get("position"))
        camera = _camera(row, captured)
        bounds = row.get("patrol_bounds")
        marker = _marker(bounds)
        plate = _code("plate", sample.kind) if sample else "unknown"
        if row.get("local_reacquired"):
            # Screen-only lookup while the registered world is unavailable.
            plate = "local_full"
        elif not sample and located and not row.get("head_only"):
            if camera == "stationary":
                # A stationary tracker starts at its seed. A clipped plate is
                # checked by the separate edge detector without a tracker.
                plate = "partial" if getattr(scene, "plate", None) is None else "seed"
            elif self._initial or changed:
                # DynamicScene calls Nameplate.locate before installing the wrapper.
                plate = "full"
        if (row.get("localization") or {}).get("source") == "marker_avatar":
            plate = "missing"
        fresh = located and plate in ("full", "partial") and not row.get("head_only")
        platform = "unknown"
        if camera in ("stable", "shift", "reference", "recovering") and "platform" in row:
            platform = "available" if row["platform"] else "missing"
        result = dict(plate=plate, head=_code("head", sample.head) if sample else "unknown",
                      marker=marker, camera=camera, platform=platform,
                      facing=_code("facing", row.get("facing")), fresh_plate=fresh)
        wait = _support_wait(scene, row, marker)
        if wait:
            result["support_wait"] = wait
        if sample:
            if sample.score is not None and 0 <= sample.score <= 1:
                result["plate_score"] = round(float(sample.score), 3)
            if sample.kind in ("full_pending", "partial_pending") and sample.confirmations > 0:
                result["confirmations"] = sample.confirmations
        if isinstance(bounds, dict) and (bounds.get("minimap_recovery") or {}).get("reason") == "plate_pending":
            result["recovery_blocked"] = True

        # History describes an earlier lock only. Unregistered camera changes,
        # scene switches, map conflicts and expired observations break continuity.
        eligible = (marker not in ("conflict", "review")
                    and camera in ("stable", "shift", "reference", "stationary"))
        if changed or not eligible:
            self._last_plate = None
        if self._last_plate is not None and 0 < captured - self._last_plate < self._timeout:
            result["prior_plate_ms"] = round((captured - self._last_plate) * 1000, 3)
        if fresh and eligible:
            self._last_plate = captured
        row["player_evidence"] = result
