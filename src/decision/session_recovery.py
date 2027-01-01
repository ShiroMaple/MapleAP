"""Session-level recovery. A stopped executor is never rearmed."""
from __future__ import annotations

from collections import Counter


# An unknown reason is terminal. In particular a guard fault, bad clock, failed
# input/release, real low HP, depleted supplies and operator stops never retry.
TRANSIENT = frozenset("""
    capture invalid_frame stale_capture capture_gap stale_result stale_frame stalled expired
    hold_expired focus camera_lost position_lost health_unreadable warning_ocr_pending
    start_unconfirmed startup_unconfirmed platform_lost platform_changed unexpected_travel
    map_changed minimap_lost exploration_stalled patrol_bounds_lost patrol_bounds_timeout
    patrol_bounds_map_mismatch patrol_bounds_off_layer reset_timeout no_return_rope
    wrong_landing rope_lost hang_timeout drop_timeout switch_timeout grab_failed depart_timeout return_timeout
    hop_timeout drop_align_timeout drop_overlap_lost drop_unexpected_landing unexpected_landing
    ledge_timeout ledge_caught_rope ledge_unexpected_landing
    home_return_unverified home_return_timeout home_return_too_far home_return_caught_rope
    home_return_unexpected_landing home_return_max_attempts home_return_hop_timeout
    home_return_approach_blocked
""".split())


def suspension(loop):
    """Resolve races after all worker threads have released their resources."""
    actor = loop.executor
    if not getattr(loop, "quiescent", False) or loop.errors or not actor.stopped.is_set():
        return None
    reason = actor.reason
    if reason == "health" and loop.stop_timing.get("status") == "health_unreadable":
        reason = "health_unreadable"
    if reason not in TRANSIENT:
        return None
    # A concurrent capture/watchdog miss must not mask an alert or a low reading.
    other = loop.pipeline.stop_reason
    if loop.stop_timing.get("status") == "health_low":
        other = "health"
    if getattr(loop.appearance, "hit", None):
        other = "appearance_alert"
    if other and other not in TRANSIENT:
        actor.reason = other
        return None
    return reason


class WaitState:
    """Report transitions once, independently of per-frame feedback."""
    def __init__(self, observer, monitor):
        self.observer, self.monitor = observer, monitor
        self.reason = self.last = None
        self.counts = Counter()

    def _event(self, kind):
        if self.observer is not None:
            self.observer.event(kind, reason=self.reason)
        if self.monitor is not None:
            self.monitor.event(kind, reason=self.reason)

    def enter(self, reason):
        self.last = None
        if self.reason is None:
            self.reason = reason
            self.counts[reason] += 1
            self._event("waiting")

    def confirm(self, at, max_gap):
        previous, self.last = self.last, at
        return previous is not None and 0 < at - previous <= max_gap

    def resume(self):
        self._event("resumed")
        self.last = self.reason = None
