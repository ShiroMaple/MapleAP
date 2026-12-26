"""Horizontal patrol on one observed platform, independent of saved routines."""

from dataclasses import dataclass, replace
from math import isfinite
from src.decision.local_target import LocalTarget


@dataclass(frozen=True)
class LocalSettings:
    radius_px: float
    edge_margin_px: float
    min_span_px: float
    level_tolerance_px: float
    turn_tolerance_px: float
    attack_interval_sec: float

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Local patrol settings must be finite and positive")
        if not 2 * self.turn_tolerance_px < self.min_span_px <= 2 * self.radius_px:
            raise ValueError("Local patrol needs room for two distinct turns")


class LocalPatrol:
    """Freeze a measured span for this run. Never follow a drop or expand on re-detection."""

    def __init__(self, settings: LocalSettings, profile: str, started_at: float):
        self.settings = settings
        self.profile = profile
        self.started_at = started_at
        self.window_id = 0
        self.map_id = ""
        self.bounds: tuple[float, float] | None = None
        self.origin: tuple[float, float] | None = None
        self._candidate = None
        self.end = 1
        self.arrivals = 0
        self.attacks = 0
        self.last_attack = started_at
        self.reason = "waiting_platform"
        self.exp_start: int | None = None
        self.selector: LocalTarget | None = None
        self.potions = {"hp": 0, "mp": 0}
        self.last_report = started_at
        self.seen_frames = 0
        self.confirmed_frames = 0
        self.visual_frames = 0
        self.scans = 0

    @property
    def laps(self):
        return max(0, self.arrivals - 1) // 2

    @property
    def direction(self):
        return "right" if self.end else "left"

    def _observe(self, evidence, platform, now):
        pos = evidence["position"]
        captured = evidence["captured_at"]
        if (captured is None or captured <= self.started_at
                or not 0 <= now - captured <= evidence["limits"].movement.observation_max_age
                or not evidence["map_ready"] or not evidence["observed_map"]
                or evidence["profile"] != self.profile or not evidence["window_id"]
                or pos is None or not all(map(isfinite, pos))):
            self._candidate = None
            return "waiting_position"
        if self.bounds and (self.map_id != evidence["observed_map"] or self.window_id != evidence["window_id"]):
            return "scene_changed"
        x, y = pos
        cfg = self.settings
        if self.origin and abs(y - self.origin[1]) > cfg.level_tolerance_px:
            return "off_platform"
        if platform is None or not all(map(isfinite, platform)) or not platform[0] <= x <= platform[1]:
            self._candidate = None
            return "waiting_platform"
        if self.bounds is not None:
            if not self.bounds[0] - cfg.edge_margin_px <= x <= self.bounds[1] + cfg.edge_margin_px:
                return "outside_span"
            return "ready"
        # Two different frames must agree on the floor before any keys are allowed.
        left = max(x - cfg.radius_px, platform[0] + cfg.edge_margin_px)
        right = min(x + cfg.radius_px, platform[1] - cfg.edge_margin_px)
        if right - left < cfg.min_span_px:
            self._candidate = None
            return "too_narrow"
        identity = (evidence["window_id"], evidence["observed_map"], platform[:2])
        previous = self._candidate
        self._candidate = (identity, captured, pos)
        if (not previous or previous[0] != identity or previous[1] >= captured
                or captured - previous[1] > evidence["limits"].movement.observation_max_age
                or abs(y - previous[2][1]) > cfg.level_tolerance_px):
            return "waiting_platform"
        self.window_id, self.map_id = identity[:2]
        self.origin = pos
        self.bounds = (left, right)
        self.end = int(x <= (left + right) / 2)
        return "ready"

    def prepare(self, evidence: dict, platform, now: float) -> None:
        """Supply the common safety/potion controller with a horizontal goal for this frame."""
        self.reason = self._observe(evidence, platform, now)
        limits = evidence["limits"]
        motion = replace(limits.movement, arrival_tolerance=self.settings.turn_tolerance_px,
                         min_progress=self.settings.turn_tolerance_px, max_recovery_attempts=0,
                         recovery_enabled=True)
        evidence.update(approved_map=self.map_id, map_ready=self.reason == "ready",
                        route=self, waypoint_index=self.end, limits=replace(limits, movement=motion))
        if self.bounds:
            x_goal = self.bounds[self.end]
            evidence["waypoint"] = (x_goal, self.origin[1])
            if self.reason == "ready":
                # Only horizontal progress matters. Crossing a turn between frames counts as arrival.
                x = evidence["position"][0]
                evidence["position"] = (min(x, x_goal) if self.end else max(x, x_goal), self.origin[1])

    def reached(self) -> None:
        if self.selector:
            self.selector.clear()
        self.arrivals += 1
        self.end = 1 - self.end

    def attack_due(self, now: float, cooldown: float) -> bool:
        interval = self.selector.settings.interval_sec if self.selector else self.settings.attack_interval_sec
        return now - self.last_attack >= max(interval, cooldown)

    def telemetry(self, exp):
        if self.bounds and self.exp_start is None and exp is not None:
            self.exp_start = exp
        gain = exp - self.exp_start if self.exp_start is not None and exp is not None and exp >= self.exp_start else None
        return dict(patrol_mode="local", execution_mode="live", patrol_dir=self.direction,
                    safe_bounds=self.bounds, state=self.reason, laps=self.laps, attacks=self.attacks, exp_gain=gain,
                    target_only=bool(self.selector), potions=self.potions.copy(), scans=self.scans,
                    seen_frames=self.seen_frames, visual_frames=self.visual_frames, confirmed_frames=self.confirmed_frames)
