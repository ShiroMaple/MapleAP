"""V0.13.1 attended trial: rope-independent lower-floor discovery and single-shot down-jump."""
from functools import partial
import logging
from queue import SimpleQueue
from time import monotonic

from benchmarks.mobs.v11.protocol import SECONDS
from src.decision.v09 import command
from src.decision.v10 import V10Trip
from src.decision.v131 import discover_lower_floors, drop_settings, select_drop_plan
from tools.trial_v13 import ExploreTrip, MultiExecutor, MultiPlatform, TailImages, main

logger = logging.getLogger(__name__)


class DropExploreTrip(ExploreTrip):
    recover_drop = False

    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds)
        self.drop_cfg = cfg["drop_down"]
        self.blocked_drops = {}
        self.drop_stage = None
        self.drop_dest = None
        self.drop_span = None
        self.drop_key = None
        self.drop_occluded = False
        self.drop_sent = False
        self.drop_moved = False
        self.fallback_rope = False
        self.drop_sent_at = float("-inf")
        self.drop_last_move_at = float("-inf")
        self.drop_until = float("-inf")
        self.drop_wait_until = float("-inf")
        self.drop_attempts = 0
        self.drop_successes = 0
        self.drop_aborts = 0

    def _step_switch(self, pipe, row, frame, at):
        super()._step_switch(pipe, row, frame, at)
        if row.get("reason") != "align_rope" or self.switch_dir != "up":
            self.last_gap = None
            return
        gap = row["position"][0]-row["rope"][0]
        prev = getattr(self, "last_gap", None)
        self.last_gap = gap
        # Coast into the catch zone instead of adding a final directional pulse.
        if (prev is not None and gap*prev > 0 and abs(gap) <= 2*self.c["align"]
                and abs(prev)-abs(gap) >= abs(gap)-self.c["align"]):
            row.update(command("pause", "coast_to_rope"))

    def drop_stats(self) -> dict:
        return dict(
            attempts=self.drop_attempts,
            successes=self.drop_successes,
            aborts=self.drop_aborts,
        )

    def _clear_drop_state(self):
        self.drop_stage = self.drop_dest = self.drop_span = self.drop_key = None
        self.drop_occluded = self.drop_sent = self.drop_moved = self.fallback_rope = False
        self.drop_sent_at = self.drop_last_move_at = float("-inf")
        self.drop_until = self.drop_wait_until = float("-inf")

    def _adopt(self, pipe, row, at, reason):
        self._clear_drop_state()
        super()._adopt(pipe, row, at, reason)
        row.update(drop_attempts=self.drop_attempts, drop_successes=self.drop_successes,
                   drop_aborts=self.drop_aborts)
        logger.info("v131 adopt reason=%s landed_feet=%s drops=%s", reason, self.home, self.drop_stats())

    def _abort_drop(self, pipe, row, at, reason):
        if self.drop_key is not None:
            self.blocked_drops[self.drop_key] = at + self.drop_cfg["drop_retry_sec"]
        self.drop_aborts += 1
        self._clear_drop_state()
        self.phase = "combat"
        self.until = self.deadline
        self.count = 0
        self.fallback_rope = True
        self.next_switch_scan = at
        pipe.policy.clear()
        pipe.policy.ready = at + self.c["settle_sec"]
        row.update(
            command("pause", reason),
            travel=False,
            phase="combat",
            valid_until=self.deadline,
            drop_fallback="rope",
            drop_attempts=self.drop_attempts,
            drop_successes=self.drop_successes,
            drop_aborts=self.drop_aborts,
        )
        logger.info("v131 drop_abort reason=%s fallback=rope drops=%s", reason, self.drop_stats())

    def _safe_overlap(self, pipe, ref, dx):
        ref_margin = max(float(pipe.policy.cfg.margin), float(self.drop_cfg["edge_margin_px"]))
        land_margin = float(self.drop_cfg["landing_margin_px"])
        ref_safe_left = ref["left"] - dx + ref_margin
        ref_safe_right = ref["right"] - dx - ref_margin
        lo = max(ref_safe_left, self.drop_span[0] + land_margin)
        hi = min(ref_safe_right, self.drop_span[1] - land_margin)
        return ref_safe_left, ref_safe_right, lo, hi

    def _emit_drop_jump(self, pipe, row, at, mode="drop_jump"):
        if self.drop_sent:
            # Never emit a second down+jump for the same attempt.
            row.update(command("pause", "await_drop"), travel=True, phase="drop",
                       valid_until=self.drop_wait_until, drop_dest=self.drop_dest)
            return
        self.drop_sent = True
        self.drop_stage = "wait"
        self.drop_sent_at = at
        self.drop_wait_until = min(self.deadline, at + self.drop_cfg["drop_timeout_sec"])
        self.count = 0
        row.update(
            command("down", "drop_jump"),
            travel=True,
            phase="drop",
            valid_until=self.drop_wait_until,
            travel_mode=mode,
            drop_dest=self.drop_dest,
            drop_span=list(self.drop_span),
            drop_occluded=self.drop_occluded,
            drop_attempts=self.drop_attempts,
        )
        logger.info("v131 drop_jump mode=%s origin=%s dest=%s span=%s occluded=%s",
                    mode, self.origin_world_feet, self.drop_dest, self.drop_span, self.drop_occluded)

    def _step_drop_align(self, pipe, row, at, dx, ref):
        ref_safe_left, ref_safe_right, lo, hi = self._safe_overlap(pipe, ref, dx)
        if hi - lo < self.drop_cfg["min_overlap_px"]:
            self._abort_drop(pipe, row, at, "drop_overlap_lost")
            return
        world_x = ref["x"] - dx
        if lo <= world_x <= hi:
            if not self.drop_moved:
                self._emit_drop_jump(pipe, row, at, "drop_in_place")
                return
            self.drop_stage = "settle"
            row.update(command("pause", "drop_settle"), travel=True, phase="drop",
                       valid_until=self.drop_until, drop_dest=self.drop_dest,
                       drop_span=list(self.drop_span), drop_overlap=[round(lo, 1), round(hi, 1)])
            return
        side = "right" if world_x < lo else "left"
        if (side == "left" and world_x <= ref_safe_left) or (side == "right" and world_x >= ref_safe_right):
            self._abort_drop(pipe, row, at, "drop_edge_guard")
            return
        self.drop_moved = True
        self.drop_last_move_at = at
        row.update(
            command(side, "drop_align", side),
            travel=True,
            phase="drop",
            valid_until=self.drop_until,
            travel_mode="drop_align",
            drop_dest=self.drop_dest,
            drop_span=list(self.drop_span),
            drop_overlap=[round(lo, 1), round(hi, 1)],
            drop_occluded=self.drop_occluded,
        )

    def _finish_drop(self, pipe, row, at, level, slop):
        if self.drop_sent and ((self.drop_dest is None and level > self.origin_world_feet + slop)
                or (self.drop_dest is not None and abs(level - self.drop_dest) <= slop)):
            self.drop_successes += 1
            self._adopt(pipe, row, at, "drop_landed")
        else:
            self.drop_aborts += 1
            if self.drop_key is not None:
                self.blocked_drops[self.drop_key] = at + self.drop_cfg["drop_retry_sec"]
            self._adopt(pipe, row, at, "drop_unexpected_landing")

    def _step_drop(self, pipe, row, frame, at):
        ref = row["platform"]
        dx, dy = pipe.scene.offset
        level = ref["feet"] - dy if ref and row["position"] else None
        slop = pipe.search.options["floor_slop_px"]

        waiting = self.drop_stage == "wait"
        expired = at >= (self.drop_wait_until if waiting else self.drop_until)
        if self.recover_drop and expired:
            if level is not None and abs(level - self.origin_world_feet) <= slop:
                self._abort_drop(pipe, row, at, "drop_no_pass" if waiting else "drop_align_timeout")
                return
            if level is None or not self._stable(level):
                # Pause for camera/support confirmation, then re-localize if needed.
                self._abort_drop(pipe, row, at, "drop_recovery")
                row.update(drop_fallback="scene", supply=None)
                pipe.scene.pending_since = at
                pipe.scene.confirmed = 0
                return
            self._finish_drop(pipe, row, at, level, slop)
            return

        if waiting:
            if expired:
                if level is not None and row["facing"] in ("left", "right"):
                    # Never adopt an unconfirmed surface on a timeout. The
                    # normal fall detector will confirm a changed floor.
                    self._abort_drop(pipe, row, at, "drop_timeout")
                else:
                    pipe.stop("drop_timeout")
                return
            row.update(command("pause", "await_drop"), travel=True, phase="drop",
                       valid_until=self.drop_wait_until, drop_dest=self.drop_dest)
            if level is None or (not self.recover_drop and row["facing"] not in ("left", "right")):
                self.count = 0
                return
            if not self._stable(level):
                return
            if abs(level - self.origin_world_feet) <= slop:
                if at - self.drop_sent_at >= self.drop_cfg["fail_detect_sec"]:
                    self._abort_drop(pipe, row, at, "drop_no_pass")
                return
            self._finish_drop(pipe, row, at, level, slop)
            return

        # Pre-jump stages ("align" and "settle").
        if at >= self.drop_until:
            if ref and row["facing"] in ("left", "right"):
                self._abort_drop(pipe, row, at, "drop_align_timeout")
            else:
                pipe.stop("drop_timeout")
            return
        if level is None or row["facing"] not in ("left", "right"):
            self.count = 0
            row.update(command("pause", "await_drop_support"), travel=True, phase="drop",
                       valid_until=self.drop_until, drop_dest=self.drop_dest)
            return
        if abs(level - self.origin_world_feet) > slop:
            row.update(command("pause", "confirm_landing"), travel=True, phase="drop",
                       valid_until=self.drop_until, drop_dest=self.drop_dest)
            if self._stable(level):
                self.drop_aborts += 1
                if self.drop_key is not None:
                    self.blocked_drops[self.drop_key] = at + self.drop_cfg["drop_retry_sec"]
                self._adopt(pipe, row, at, "drop_unexpected_landing")
            return
        self.count = 0

        if self.drop_stage == "settle":
            _, _, lo, hi = self._safe_overlap(pipe, ref, dx)
            if hi - lo < self.drop_cfg["min_overlap_px"]:
                self._abort_drop(pipe, row, at, "drop_overlap_lost")
                return
            world_x = ref["x"] - dx
            if not (lo <= world_x <= hi):
                self.drop_stage = "align"
                self._step_drop_align(pipe, row, at, dx, ref)
                return
            if at - self.drop_last_move_at >= self.drop_cfg["align_settle_sec"]:
                self._emit_drop_jump(pipe, row, at, "drop_align")
                return
            row.update(command("pause", "drop_settle"), travel=True, phase="drop",
                       valid_until=self.drop_until, drop_dest=self.drop_dest,
                       drop_span=list(self.drop_span), drop_overlap=[round(lo, 1), round(hi, 1)])
            return

        self._step_drop_align(pipe, row, at, dx, ref)

    def _start_drop(self, pipe, row, at, plan):
        self.phase = "drop"
        self.origin_world_feet = self.home
        self.drop_dest = plan.feet
        self.drop_span = plan.span
        self.drop_key = (self.home, plan.feet)
        self.drop_occluded = plan.occluded
        self.drop_sent = False
        self.drop_moved = False
        self.fallback_rope = False
        self.drop_sent_at = self.drop_last_move_at = float("-inf")
        self.drop_until = min(self.deadline, at + self.drop_cfg["align_timeout_sec"])
        self.drop_wait_until = float("-inf")
        self.count = 0
        self.drop_attempts += 1
        self.switch_times.append(at)
        self.empty_since = None
        pipe.search.reset()
        if plan.in_place:
            self._emit_drop_jump(pipe, row, at, "drop_in_place")
        else:
            self.drop_stage = "align"
            self._step_drop_align(pipe, row, at, pipe.scene.offset[0], row["platform"])

    def _explore(self, pipe, row, frame, at):
        if row["reason"] != "empty" or row["action"] != "wait" or pipe.search.scan.goal is not None:
            self.empty_since = None
            self.fallback_rope = False
            return
        if self.empty_since is None:
            self.empty_since = at
        if not V10Trip._can_consider_switch(self, at) or row["facing"] not in ("left", "right"):
            return
        immediate_fallback = self.fallback_rope
        if not immediate_fallback:
            if at < self.next_switch_scan or at - self.empty_since < self.options["clear_sec"]:
                return
            self.next_switch_scan = at + self.fs["scan_interval"]
        ref = row["platform"]
        if pipe.targets(frame, ref):
            self.empty_since = None
            self.fallback_rope = False
            return
        self._choose_passage(pipe, row, frame, at)

    def _choose_passage(self, pipe, row, frame, at):
        ref = row["platform"]
        if self.fallback_rope:
            self.fallback_rope = False
            row["travel_mode"] = "rope_fallback"
            self.next_switch_scan = at+self.fs["scan_interval"]
            self._explore_rope(pipe, row, frame, at)
            return

        dx, dy = pipe.scene.offset
        self.blocked_drops = {k: until for k, until in self.blocked_drops.items() if until > at}

        if "minimap_probe" in self.drop_cfg:
            from src.decision.v132 import lower_floor_hint
            hint = lower_floor_hint(frame, self.drop_cfg["minimap_probe"])
            row["lower_floor_hint"] = hint
            if hint and (self.home, None) not in self.blocked_drops:
                from src.decision.v131 import DropPlan
                span = (ref["left"]-dx, ref["right"]-dx)
                self._start_drop(pipe, row, at, DropPlan(None, span, span, ref["x"]-dx,
                                                         True, 0, False))
                return
            if hint is not None:
                self._explore_rope(pipe, row, frame, at)
                return

        # Discover occupied lower floors independently of ropes before picking travel mode.
        floors = discover_lower_floors(pipe, frame, ref, self.drop_cfg)
        row["lower_floors"] = len(floors)
        plan = select_drop_plan(
            floors,
            ref,
            (dx, dy),
            self.home,
            pipe.policy.cfg.margin,
            self.blocked_drops,
            self.c["align"],
            self.drop_cfg,
        )
        if plan is not None:
            logger.info("v131 plan mode=%s dest=%s count=%s overlap=%s occluded=%s",
                        "drop_in_place" if plan.in_place else "drop_align",
                        plan.feet, plan.count, plan.overlap, plan.occluded)
            self._start_drop(pipe, row, at, plan)
            return
        row["travel_mode"] = "rope_fallback" if floors else "rope"
        self._explore_rope(pipe, row, frame, at)

    def step(self, pipe, row, frame, at):
        if at >= self.deadline:
            pipe.stop("deadline")
            return
        if pipe.scene.pending_since is not None:
            self.count = 0
            self.empty_since = None
            row.update(command("pause", "camera_recovery"))
            return
        if self.phase == "drop":
            self._step_drop(pipe, row, frame, at)
            return
        super().step(pipe, row, frame, at)


class DropPlatform(MultiPlatform):
    version = "0.13.1"

    def __init__(self, profile, *args, **kwargs):
        super().__init__(profile, *args, **kwargs)
        self.cfg = dict(self.cfg, drop_down=drop_settings(profile))
        timeout = self.cfg["drop_down"]["landing_recovery_sec"]
        if not self.stability["recovery_sec"] < timeout <= self.cfg["drop_down"]["drop_timeout_sec"]:
            raise ValueError("Invalid landing recovery window")
        self.scene.options = dict(self.scene.options, landing_recovery_sec=timeout)

    def step(self, frame, captured, clock=monotonic):
        if self.route is None:
            self.route = DropExploreTrip(self.cfg, self.v10_cfg, captured, SECONDS)
        return super().step(frame, captured, clock)


class DropExecutor(MultiExecutor):
    def key_sequence(self, action):
        if (self.processing.get("travel") and self.processing.get("reason") == "drop_jump"
                and action == "down"):
            return [self.travel["down"], self.travel["jump"]]
        return super().key_sequence(action)


def variant():
    strikes = SimpleQueue()
    return partial(DropPlatform, strikes=strikes), partial(DropExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__)
