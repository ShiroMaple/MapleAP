"""CN fixed positions, with a bounded, opt-in correction for a small push."""
from __future__ import annotations

from src.decision.classic_patrol import _require_number


class FixedPosition:
    """Reuse CN map and health reads without routing manual or stationary play."""

    def __init__(self, native, profile, *, manual=False):
        self.native = native
        self.manual = manual
        self.options = native.options
        self.read, self.vitals, self.same_map = native.read, native.vitals, native.same_map
        self.suspend_progress = native.suspend_progress
        self.layer = profile["classic_combat"]["layer_tolerance_px"] / self.options["pixels_per_minimap_px"]

    def reset(self, reference):
        self.reference = reference

    def intent(self, sample, bounds, at, *, monitor_motion=False):
        if not self.options["enabled"]:
            return "stop", "patrol_disabled"
        if not self.same_map(self.reference, sample):
            return "stop", "map_changed"
        if self.manual:
            return "wait", "manual"
        x, y = sample.xy
        if abs(y - self.reference.xy[1]) > self.layer:
            return "stop", "height_mismatch"
        if bounds is not None:
            if abs(y - bounds.y) > bounds.height_tolerance:
                return "stop", "height_mismatch"
            if not bounds.left <= x <= bounds.right:
                return "stop", "outside_left" if x < bounds.left else "outside_right"
        return "wait", "stationary"


class ClassicReturn:
    """Correction uses both the current nameplate and minimap on a known span.

    A moving camera can make their displacements disagree. Never use old
    observations, or the minimap alone, to command another direction tap.
    """

    def __init__(self, profile, priority):
        patrol = profile["classic_patrol"]
        cfg = patrol["stationary"]
        self.scale = patrol["pixels_per_minimap_px"]
        self.max_y = profile["classic_combat"]["layer_tolerance_px"]
        self.timeout = patrol["recover_timeout_sec"]
        self.frames = cfg["stable_frames"]
        self.arrival = _require_number(cfg, "arrival_px", strictly_greater=True)
        self.maximum = _require_number(cfg, "max_drift_px", min_value=self.arrival, strictly_greater=True)
        self.slop = _require_number(cfg, "position_slop_px")
        self.interval = _require_number(cfg, "return_interval_sec", strictly_greater=True)
        self.priority = cfg["return_priority_px"] if priority is None else priority
        if (type(self.frames) is not int or self.frames < 2 or type(self.priority) is not int
                or not 0 <= self.priority <= self.maximum):
            raise ValueError(f"国服驻点复位优先距离须在 0 到 {self.maximum:g} 像素之间。")
        self.anchor = self.candidate = self.deadline = None
        self.confirmed = 0
        self.due = float("-inf")

    def choose(self, player, point, bounds, proposal, at, row):
        if bounds is None or point is None:
            return "stop", "bounds_missing"
        if self.deadline is not None and at >= self.deadline:
            return "stop", "stationary_return_timeout"
        if player is None:
            self.confirmed = 0
            return "wait", "player_missing"
        x = point.xy[0]
        if self.anchor is None:
            if not bounds.patrol_left <= x <= bounds.patrol_right:
                return "stop", "stationary_origin_outside"
            current = (x, player.x, player.y)
            if (self.candidate is None or x != self.candidate[0]
                    or abs(player.x - self.candidate[1]) > self.arrival
                    or abs(player.y - self.candidate[2]) > self.max_y):
                self.confirmed = 0
                self.candidate = current
            self.confirmed += 1
            if self.confirmed < self.frames:
                return "wait", "stationary_confirm"
            self.anchor = current
        mx, px, py = self.anchor
        dx, actual = (x - mx) * self.scale, player.x - px
        row.update(return_dx=dx, return_origin=[mx, px, py], return_priority_px=self.priority)
        if abs(dx) > self.maximum:
            return "stop", "stationary_drift"
        if abs(dx) <= self.arrival:
            self.deadline = None
            return proposal
        if (abs(player.y - py) > self.max_y or dx * actual <= 0 or abs(dx - actual) > self.slop):
            row["return_status"] = "position_unconfirmed"
            return proposal
        if abs(dx) <= self.priority and row.get("target") is not None:
            self.deadline = None
            return proposal
        if self.deadline is None:
            self.deadline = at + self.timeout
        if at < self.due:
            return "wait", "stationary_settle"
        self.due = at + self.interval
        # A single, watchdog-bounded pulse. Never lease a walking key.
        return ("face_left" if dx > 0 else "face_right"), "stationary_return"
