"""Prioritize on-platform exploration, using actual movement feedback for progress."""
import logging
from collections import deque
from queue import Empty

from src.decision.v09 import command
from src.decision.v111 import HorizontalPatrol


logger = logging.getLogger("MSAP.TrialV14")
_PATROL_HOLD_REASONS = frozenset(("explore", "local_patrol_bias"))
_SHORT_RELEASE_MAX_SEC = 0.05
_CONFLICT_STREAK_LIMIT = 3
_MAX_CONFLICT_RECHECKS = 2
_SHORT_RELEASE_REASONS = frozenset((
    "lost_support", "track_edge", "patrol_limit", "lost_plate",
    "jump_dx", "jump_dy", "facing_back", "facing_reversal",
    "edge",
))


class PriorityPatrol(HorizontalPatrol):
    """Only throttle expensive scans. A scan can guide movement, never authorize a cast."""

    def __init__(self, cfg, profile, policy, options, *, executing=True):
        self.pickup = None
        self.sweep_target = None
        self.explore_events = None
        self.hold = None
        self._pending_short_stops = deque(maxlen=8)
        self._conflict_side = None
        self._conflict_anchor = None
        self._conflict_progress_anchor = None
        self._conflict_level = None
        self._conflict_count = 0
        self._conflict_holds = deque(maxlen=_CONFLICT_STREAK_LIMIT)
        self._conflict_rechecks = 0
        super().__init__(cfg, profile, policy, options, executing=executing)
        self.interval = cfg["search"]["interval"]

    def _patrol_ready(self, row, at, offset, scan):
        if not super()._patrol_ready(row, at, offset, scan):
            return False
        if self.sweep_target:
            # Combat and pickup have their own directions; resume the same leg.
            self.direction = self.sweep_target
        return True

    def _visual_edge(self, row, side, at):
        if self.sweep_target:
            row["local_edge"] = side
            return
        super()._visual_edge(row, side, at)

    def _stalled(self, at):
        # With input feedback, check the final command after combat and supply
        # arbitration. A proposed move alone never starts a walking timer.
        return self.explore_events is None and super()._stalled(at)

    def _reset_leg(self):
        self._leg_side = None
        self._leg_anchor = None
        self._leg_started_at = None
        self._leg_closed = 0.0
        self._progress_closed = 0.0
        self._leg_hold_seq = None
        self._leg_hold_start = None
        self._leg_progress_start = None

    def _begin_leg(self, side, world, at):
        self._reset_leg()
        self._leg_side = side
        self._leg_anchor = world
        self._leg_started_at = at
        if self.hold is not None and self.hold[1] == side:
            seq, _, start, _ = self.hold
            start = max(start, at)
            self._leg_hold_seq = seq
            self._leg_hold_start = start
            self._leg_progress_start = start

    def _sync_leg(self, side, world, at):
        if self._leg_side != side:
            self._begin_leg(side, world, at)
            return
        advance = (world - self._leg_anchor) * (1 if side == "right" else -1)
        if advance >= self.options["min_progress_px"]:
            self._leg_anchor = world
            self._progress_closed = 0.0
            if self._leg_hold_seq is not None:
                self._leg_progress_start = max(self._leg_hold_start, at)

    def drain_events(self):
        if self.explore_events is None:
            return
        while True:
            try:
                kind, seq, side, at, reason = self.explore_events.get_nowait()
            except Empty:
                break
            if kind == "start":
                # Only an executed reversal breaks the previous patrol progress baseline.
                if self.sweep_target and self._leg_side and side != self._leg_side:
                    self._reset_leg()
                self.hold = (seq, side, at, reason)
                if self._leg_side == side and self._leg_hold_seq is None:
                    start = at if reason in _PATROL_HOLD_REASONS else max(at, self._leg_started_at)
                    self._leg_hold_seq = seq
                    self._leg_hold_start = start
                    self._leg_progress_start = start
            elif kind == "stop":
                if self.hold is not None and self.hold[0] == seq:
                    _, open_side, open_at, open_reason = self.hold
                    if open_reason in _PATROL_HOLD_REASONS:
                        hold_sec = max(0.0, at - open_at)
                        if reason in _SHORT_RELEASE_REASONS and hold_sec <= _SHORT_RELEASE_MAX_SEC:
                            self._pending_short_stops.append((open_side, round(hold_sec * 1000, 1), reason))
                        else:
                            self._clear_conflict_streak()
                if self._leg_hold_seq == seq:
                    self._leg_closed += max(0.0, at - self._leg_hold_start)
                    self._progress_closed += max(0.0, at - self._leg_progress_start)
                    self._leg_hold_seq = self._leg_hold_start = self._leg_progress_start = None
                if self.hold is not None and self.hold[0] == seq:
                    self.hold = None

    def _clear_conflict_streak(self):
        self._pending_short_stops.clear()
        self._conflict_side = None
        self._conflict_anchor = None
        self._conflict_count = 0
        self._conflict_holds.clear()

    def _sync_conflict(self, row, offset):
        action, reason = row.get("action"), row.get("reason")
        ref = row.get("platform")
        world = ref["x"] - offset[0]
        wy = ref["feet"] - offset[1]
        min_prog = self.options["min_progress_px"]
        if (self._conflict_level is not None
                and abs(wy - self._conflict_level) > self.options["floor_slop_px"]):
            self._clear_conflict_streak()
            self._conflict_progress_anchor = world
            self._conflict_rechecks = 0
        self._conflict_level = wy
        if (self._conflict_progress_anchor is None
                or abs(world - self._conflict_progress_anchor) >= min_prog):
            self._conflict_progress_anchor = world
            self._conflict_rechecks = 0
        if self._conflict_anchor is not None and abs(world - self._conflict_anchor) >= min_prog:
            self._clear_conflict_streak()
            return
        while self._pending_short_stops:
            ev_side, hold_ms, ev_reason = self._pending_short_stops.popleft()
            if self._conflict_side != ev_side:
                self._conflict_side = ev_side
                self._conflict_anchor = world
                self._conflict_count = 0
                self._conflict_holds.clear()
            elif self._conflict_anchor is None:
                self._conflict_anchor = world
            self._conflict_count += 1
            self._conflict_holds.append(hold_ms)
            if self._conflict_count >= _CONFLICT_STREAK_LIMIT:
                disp = abs(world - self._conflict_anchor)
                self._conflict_rechecks += 1
                exhausted = self._conflict_rechecks > _MAX_CONFLICT_RECHECKS
                review = row.get("track_renew")
                compact_review = (
                    {k: review[k] for k in ("status", "reason", "evidence", "source", "at", "auth_at") if k in review}
                    if isinstance(review, dict) else None
                )
                info = dict(
                    action="defer_to_stall_timer" if exhausted else "reevaluate",
                    side=ev_side,
                    streak=self._conflict_count,
                    rechecks=self._conflict_rechecks,
                    max_rechecks=_MAX_CONFLICT_RECHECKS,
                    displacement_px=round(disp, 1),
                    last_release=ev_reason,
                    holds_ms=list(self._conflict_holds),
                    command_action=action,
                    command_reason=reason,
                    review=compact_review,
                )
                logger.warning(
                    "move_conflict action=%s side=%s streak=%d rechecks=%d/%d disp_px=%.1f "
                    "last_release=%s holds_ms=%s cmd=%s:%s review=%s",
                    info["action"], ev_side, info["streak"], info["rechecks"], _MAX_CONFLICT_RECHECKS,
                    info["displacement_px"], ev_reason, info["holds_ms"], action, reason, compact_review,
                )
                self._clear_conflict_streak()
                row["move_conflict"] = info
                if exhausted:
                    # A short local veto is not proof of a global stall. After the
                    # bounded retries only the normal execution timers may stop us.
                    return
                self.forget_scan()
                if self._conflict_rechecks == _MAX_CONFLICT_RECHECKS:
                    # A preference for the next empty sweep, never an input grant.
                    self.direction = "right" if ev_side == "left" else "left"
                row.update(command("pause", "move_conflict_recheck", ev_side))
                return

    def _leg_elapsed(self, at):
        if self._leg_hold_seq is None:
            return self._leg_closed, self._progress_closed
        return (self._leg_closed + max(0.0, at - self._leg_hold_start),
                self._progress_closed + max(0.0, at - self._leg_progress_start))

    def reset(self):
        self._reset_leg()
        self._clear_conflict_streak()
        super().reset()
        self.forget_scan()

    def step(self, row, at, offset, scan):
        if not self.executing or self.explore_events is None:
            return super().step(row, at, offset, scan)
        self.drain_events()
        if (self.sweep_target and row.get("action") == "pause"
                and row.get("reason") in ("await_support", "edge_guard", "narrow_support")):
            # HorizontalPatrol.reset would erase the held-key timer before
            # the minimap can adjudicate this local pause.
            self.leg = None
            self.edge_frames = 0
            return
        super().step(row, at, offset, scan)
        if self.sweep_target:
            # Bounds arbitration runs later and tracks actual yellow-dot progress.
            return
        if self.leg is None or row.get("reason") != "explore":
            self._reset_leg()
            return
        self._sync_leg(row["action"], row["platform"]["x"] - offset[0], at)

    def check_stall(self, row, at, offset):
        if not self.executing or self.explore_events is None:
            return False
        self.drain_events()
        if self.fault:
            return False
        action, reason = row.get("action"), row.get("reason")
        if reason == "local_attack" or action == "attack":
            self._reset_leg()
            self._clear_conflict_streak()
            return False
        if (row.get("supply") or row.get("hungry") or row.get("travel")
                or row.get("phase") != "combat"):
            return False
        ref = row.get("platform")
        if reason not in _PATROL_HOLD_REASONS or action not in ("left", "right"):
            return False
        if row.get("marked_walk") == action:
            self._sync_leg(action, row["patrol_progress_px"], at)
        elif ref:
            self._sync_conflict(row, offset)
            # Registered sweeps report map progress independently of walking
            # permission. Refresh the same leg even with the camera moving.
            if self.sweep_target and row.get("patrol_progress_px") is not None:
                self._sync_leg(action, row["patrol_progress_px"], at)
            elif self._leg_side != action:
                self._sync_leg(action, ref["x"] - offset[0], at)
        else:
            return False
        leg_sec, stall_sec = self._leg_elapsed(at)
        row["patrol_elapsed"] = dict(leg=round(leg_sec, 3), stalled=round(stall_sec, 3))
        c = self.options
        if stall_sec >= c["stalled_sec"] or leg_sec >= c["max_leg_sec"]:
            self.fault = "exploration_stalled"
            row.pop("marked_walk", None)
            row.update(command("pause", self.fault))
            return True
        return False

    def forget_scan(self):
        self.next_scan = float("-inf")
        self.goal = None
        self.clear_origin = None
        self.full_view = False
        if self.pickup:
            self.pickup.reset()

    def wait_or_collect(self, row, frame, floor, dx, at, bounds=None):
        # Endpoint visibility determines if drops can be scanned. Marked width
        # independently determines whether a clear floor needs a sweep.
        idle = getattr(bounds, "wait_when_clear", None)
        if idle is True or (idle is None and floor):
            row.update(command("wait", "await_spawn"), floor_scan="clear")
        else:
            row["floor_scan"] = "sweeping"
        if self.pickup and floor:
            points = self.drops.detect(frame, floor)
            if idle is not None and (points or self.pickup.goal is not None):
                marker = bounds.assess_minimap(frame)
                if not marker.xy or not marker.allowed or marker.off_layer:
                    self.pickup.reset()
                    return
                x = row["platform"]["x"]
                lo = x + (bounds.left - marker.xy[0]) * bounds.scale
                hi = x + (bounds.right - marker.xy[0]) * bounds.scale
                points = [p for p in points if lo <= p <= hi]
                if self.pickup.goal is not None and not lo <= self.pickup.goal + dx <= hi:
                    self.pickup.reset()
            move = self.pickup.step(points, row["platform"], dx, self.buffer, at,
                                    lock_sec=getattr(bounds, "pickup_lock", 0.0))
            if move:
                side, x = move
                row.update(command(side, "approach_drop", side), drop_x=x)

    def inspect_floor(self, pipe, row, frame, at):
        """Authorize a passage check only after a second empty view during patrol."""
        ref = row["platform"]
        dx, _ = pipe.scene.offset
        floor = pipe.visible_floor(frame, ref) if pipe.floor_strategy == "same" and not row.get("grade") else None
        bounds = getattr(pipe, "patrol_bounds", None)
        wait_without_floor = getattr(bounds, "wait_when_clear", None) is True
        if self.full_view != bool(floor):
            self.forget_scan()
            self.full_view = bool(floor)
        if not pipe.discovery.active_poses:
            # An empty roster during background discovery says nothing about the floor.
            self.forget_scan()
            row["floor_scan"] = "discovering"
            if floor:
                row.update(command("wait", "discovering"))
            return False
        if self.goal is not None and not ref["left"] <= self.goal+dx < ref["right"]:
            self.forget_scan()
            self.full_view = bool(floor)
        if at >= self.next_scan:
            points = pipe.visible_targets(frame, floor) if floor else pipe.targets(frame, ref)
            self.next_scan = at + self.interval
            if not points:
                self.goal = None
                if floor or wait_without_floor:
                    self.wait_or_collect(row, frame, floor, dx, at, bounds)
                    return False
                world = ref["x"] - dx
                if self.clear_origin is None:
                    self.clear_origin = world
                    row["floor_scan"] = "first_clear"
                    return False
                # A changed viewpoint or an edge with no room to patrol supplies
                # new evidence. Time alone cannot authorize leaving this floor.
                moved = abs(world-self.clear_origin) >= self.options["min_progress_px"]
                confined = max(ref["x"]-ref["left"], ref["right"]-ref["x"]) <= self.buffer
                row["floor_scan"] = "clear" if moved or confined else "sweeping"
                return moved or confined
            self.clear_origin = None
            if self.pickup:
                self.pickup.reset()
            self.goal = min(points, key=lambda x: abs(x-ref["x"]))-dx
            row["floor_scan"] = "observed"
        elif self.goal is None:
            if floor or wait_without_floor:
                self.wait_or_collect(row, frame, floor, dx, at, bounds)
                return False
            row["floor_scan"] = "sweeping"
            return False
        else:
            row["floor_scan"] = "remembered"
        distance = self.goal + dx - ref["x"]
        side = "left" if distance < 0 else "right"
        if abs(distance) > pipe.policy.cfg.deadzone and abs(ref[side]-ref["x"]) > self.buffer:
            self.direction = side
            if abs(distance) > pipe.policy.cfg.reach:
                row.update(command(side, "distant", side))
        return False
