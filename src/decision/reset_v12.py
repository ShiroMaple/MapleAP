"""One visible connection back to the starting platform. No timed floor changes."""
from src.decision.v09 import command
from src.decision.v10 import V10Trip


class AutoReset(V10Trip):
    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds, True, False)
        self.phase = "observe"
        self.deadline = start + seconds
        self.home = self.candidate = self.start_feet = None
        self.pose_missing = cfg.get("pose", {}).get("available") is False
        self.count = 0

    def _can_consider_switch(self, at):
        return False

    def _abort_switch_to_combat(self, pipe, row, at, reason):
        pipe.stop(reason)

    def _stable(self, level):
        self.count = self.count+1 if self.candidate is not None and abs(
            level-self.candidate) <= self.c["align"] else 1
        self.candidate = level
        return self.count >= self.c["stable_frames"]

    def step(self, pipe, row, frame, at):
        if at >= self.deadline:
            pipe.stop("deadline")
            return
        if self.phase == "observe" and at >= self.until:
            pipe.stop("start_unconfirmed")
            return
        if pipe.scene.pending_since is not None:
            self.count = self.switch_stable = self.stable = 0
            row.update(command("pause", "camera_recovery"))
            return
        ref = row["platform"]
        dx, dy = pipe.scene.offset
        level = ref["feet"]-dy if ref and row["position"] else None
        facing = row["facing"]
        tolerance = pipe.search.options["floor_slop_px"]
        if self.phase == "observe":
            row.update(command("pause", "confirm_start"))
            if facing == "back" and row["position"]:
                self.start_feet = row["position"][1] - pipe.scene.support.cfg.plate_offset - dy
                self.phase = "depart"
                self.count = 0
            elif level is not None and (
                    facing in ("left", "right") or (
                        self.pose_missing and facing is None and not row.get("head_only")
                        and not row.get("camera_rebuilding") and ref["left"] < ref["x"] < ref["right"])):
                # Confirm only the current floor. A nameplate plus stable support
                # carries no authority to enter a rope or target another level.
                if self._stable(level):
                    self.home, self.phase, self.until = level, "combat", self.deadline
                    self.count = 0
                    pipe.policy.clear()
                    pipe.policy.ready = at
                return
            else:
                self.count = 0
                return
        if self.phase in ("depart", "switch"):
            if self.phase == "switch" and at >= self.switch_until:
                pipe.stop("reset_timeout")
                return
            super().step(pipe, row, frame, at)
            # The visual rope top can sit above the walkable surface. Accept
            # stable measured support after an actual ascent, never a lower floor.
            if self.phase == "depart" and not pipe.stop_reason:
                gain = self.fs["min_climb_gain_px"]
                if (self.depart_direction == "up" and level is not None
                        and facing in ("left", "right") and self.start_feet is not None
                        and self.start_feet - level >= gain
                        and self.destination is not None and 0 <= level-self.destination < gain):
                    if self._stable(level):
                        row["rope_top_offset"] = level-self.destination
                        self.phase = "combat"
                        self.last_landed_at = at
                        pipe.policy.clear()
                        pipe.policy.ready = at+self.c["settle_sec"]
                        row.update(command("pause", "landed"), phase="combat")
                else:
                    self.count = 0
            if self.phase == "combat":
                self.until = self.deadline
                row.update(travel=False, valid_until=self.deadline)
                if self.home is None:
                    self.home = level
                elif level is None or abs(level-self.home) > tolerance:
                    pipe.stop("wrong_landing")
                pipe.search.reset()
                pipe.search.visited.clear()
                pipe.search.rest_until = pipe.search.direction = None
            return
        if level is None or abs(level-self.home) <= tolerance:
            self.count = 0
            return
        row.update(command("pause", "confirm_landing"))
        if facing not in ("left", "right"):
            self.count = 0
            return
        if not self._stable(level):
            return
        self.count = 0
        support = pipe.scene.support
        ropes = [r for r in self.vision.find(frame, support)
                 if abs(r.top-dy-self.home) <= self.c["align"]
                 and level-self.home >= self.fs["min_climb_gain_px"]
                 and support.span(frame, r.x, r.top)]
        rope = self.vision.nearest(ropes, ref, pipe.policy.cfg.margin)
        if not rope:
            pipe.stop("no_return_rope")
            return
        self.phase, self.switch_stage, self.switch_dir = "switch", "mount", "up"
        self.switch_locked = rope.shift(-dx, -dy)
        self.switch_seen = at
        self.switch_until = min(self.deadline, at+self.c["timeout"])
        self.switch_dest, self.origin_world_feet = self.home, level
        self.ever_hung, self.landing_kind = False, None
        self.switch_jumps = self.switch_stable = 0
        self.switch_grab_until = self.switch_retry_at = float("-inf")
        self.switch_attempts += 1
        row.update(command("pause", "return_start"), travel=True, valid_until=self.switch_until)
