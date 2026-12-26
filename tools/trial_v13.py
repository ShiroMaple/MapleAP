"""V0.13 attended trial: explore visible neighbouring floors and recover after falls."""
from functools import partial
from math import isfinite
from queue import SimpleQueue
from time import monotonic

import yaml

from benchmarks.mobs.v11.protocol import SECONDS
from src.decision.v09 import ROOT, command
from src.decision.v10 import V10Trip
from src.decision.v13 import choose, connections, short_return
from tools.trial_v125 import RopeStart
from tools.trial_v127 import BundledPlatform, CrowdExecutor, TailImages, main


class ExploreTrip(RopeStart):
    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds)
        self.options = cfg["explore_floors"]
        self.last_span = None
        self.blocked = {}
        self.recovering = False

    def _adopt(self, pipe, row, at, reason):
        """Bind all horizontal state to the measured landing, never to the plan."""
        ref = row["platform"]
        self.phase, self.until = "combat", self.deadline
        self.home = ref["feet"]-pipe.scene.offset[1]
        self.count = self.switch_stable = 0
        self.candidate = self.last_span = self.empty_since = None
        self.last_landed_at = at
        self.recovering = False
        pipe.search.reset()
        pipe.search.visited.clear()
        pipe.search.level = pipe.search.left = pipe.search.right = None
        pipe.search.direction = pipe.search.rest_until = None
        pipe.scene.trackers.clear()
        pipe.policy.clear()
        pipe.policy.memory = pipe.policy.facing = None
        pipe.policy.ready = at+self.c["settle_sec"]
        row.update(command("pause", reason), travel=False, valid_until=self.deadline,
                   phase="combat", landed_feet=self.home)

    def _abort_switch_to_combat(self, pipe, row, at, reason):
        if self.switch_locked is not None:
            self.blocked[self.switch_locked.x, self.switch_dest] = at+self.options["retry_sec"]
        V10Trip._abort_switch_to_combat(self, pipe, row, at, reason)
        self.next_switch_at = at+self.fs["scan_interval"]
        self.count = 0
        # The original floor remains authoritative until stable support returns.

    def _check_landing(self, pipe, row, at, dy):
        ref = row["platform"]
        if not ref or row["facing"] not in ("left", "right"):
            self.count = 0
            return
        level = ref["feet"]-dy
        if not self._stable(level):
            return
        if abs(level-self.origin_world_feet) <= self.c["align"]:
            self._abort_switch_to_combat(pipe, row, at, "switch_fell_back")
            return
        if abs(level-self.switch_dest) > pipe.search.options["floor_slop_px"]:
            self.switch_aborts += 1
            reason = "unexpected_landing"
        else:
            self.switch_successes += 1
            reason = "return_landed" if self.recovering else "switch_landed"
        self._adopt(pipe, row, at, reason)

    def _mount(self, pipe, row, at, rope, dest, recovering=False):
        dx, dy = pipe.scene.offset
        self.phase, self.switch_stage = "switch", "mount"
        self.switch_locked = rope.shift(-dx, -dy)
        self.switch_dest, self.origin_world_feet = dest, self.home
        self.switch_dir = "up" if dest < self.home else "down"
        self.switch_seen = at
        self.switch_until = min(self.deadline, at+self.c["timeout"])
        self.recovering = recovering
        self.count = self.switch_jumps = self.switch_stable = 0
        self.ever_hung = False
        self.switch_grab_until = self.switch_retry_at = float("-inf")
        self.switch_attempts += 1
        self.switch_times.append(at)
        self.empty_since = None
        pipe.search.reset()
        row.update(command("pause", "return_start" if recovering else "switch_start"),
                   travel=True, valid_until=self.switch_until, switch_dest=dest,
                   switch_direction=self.switch_dir, rope=[rope.x, rope.top, rope.end])

    def _fall(self, pipe, row, frame, at, level):
        ref = row["platform"]
        old, previous = self.home, self.last_span
        self._adopt(pipe, row, at, "rebase_landing")
        if (level <= old or not previous
                or self.deadline-at < self.fs.get("reserve_sec", self.c["timeout"])
                or at < self.next_switch_at):
            return
        # A useful new floor does not require a detour to the old one.
        if pipe.targets(frame, ref):
            row["reason"] = "occupied_landing"
            return
        side = short_return(pipe, frame, ref, previous, self.options)
        if side:
            self.phase = "hop"
            self.hop_span = previous[:2]
            self.switch_dest = old
            self.hop_until = min(self.deadline, at+self.options["hop_timeout_sec"])
            self.switch_attempts += 1
            self.switch_times.append(at)
            row.update(command(side, "return_hop", side), travel=True,
                       valid_until=self.hop_until, switch_dest=old)
            return
        dx, dy = pipe.scene.offset
        ropes = [r for r in self.vision.find(frame, pipe.scene.support)
                 if abs(r.top-dy-old) <= self.c["align"]
                 and previous[0] < r.x-dx < previous[1]]
        rope = self.vision.nearest(ropes, ref, pipe.policy.cfg.margin)
        if rope:
            self._mount(pipe, row, at, rope, old, True)

    def _hop(self, pipe, row, at, level):
        row.update(command("pause", "await_hop"), travel=True, valid_until=self.hop_until)
        if at >= self.hop_until:
            self.switch_aborts += 1
            self.next_switch_at = at+self.options["retry_sec"]
            self.phase = "combat"
            self.count = 0
            row.update(command("pause", "hop_timeout"), travel=False)
            return
        if (level is None or row["facing"] not in ("left", "right")
                or abs(level-self.switch_dest) > self.c["align"]
                or not self.hop_span[0] < row["platform"]["x"]-pipe.scene.offset[0] < self.hop_span[1]):
            self.count = 0
        elif self._stable(level):
            self.switch_successes += 1
            self._adopt(pipe, row, at, "return_landed")

    def _explore(self, pipe, row, frame, at):
        if row["reason"] != "empty" or row["action"] != "wait" or pipe.search.scan.goal is not None:
            self.empty_since = None
            return
        if self.empty_since is None:
            self.empty_since = at
        if (not V10Trip._can_consider_switch(self, at) or at < self.next_switch_scan
                or at-self.empty_since < self.options["clear_sec"]
                or row["facing"] not in ("left", "right")):
            return
        self.next_switch_scan = at+self.fs["scan_interval"]
        ref = row["platform"]
        if pipe.targets(frame, ref):
            self.empty_since = None
            return
        self._explore_rope(pipe, row, frame, at)

    def _explore_rope(self, pipe, row, frame, at):
        ref = row["platform"]
        dx, _ = pipe.scene.offset
        self.blocked = {k: until for k, until in self.blocked.items() if until > at}
        routes = dict(connections(pipe, frame, ref, self.vision))
        target = choose(routes, ref["x"]-dx, self.blocked, self.c["align"])
        row["connections"] = len(routes)
        if target is None:
            return
        row.update(candidate_feet=target.feet, candidate_count=target.count)
        # One direct sighting on a supported, connected floor can justify
        # travel. It never authorizes an attack after arrival.
        self._mount(pipe, row, at, routes[target], target.feet)

    def step(self, pipe, row, frame, at):
        if at >= self.deadline:
            pipe.stop("deadline")
            return
        if pipe.scene.pending_since is not None:
            self.count = 0
            self.empty_since = None
            row.update(command("pause", "camera_recovery"))
            return
        if self.phase in ("observe", "depart"):
            super().step(pipe, row, frame, at)
            return
        ref = row["platform"]
        dx, dy = pipe.scene.offset
        level = ref["feet"]-dy if ref and row["position"] else None
        if self.phase == "hop":
            self._hop(pipe, row, at, level)
            return
        if self.phase == "switch":
            if at >= self.switch_until and (not ref or row["facing"] == "back"):
                pipe.stop("switch_timeout")
                return
            if level is None or row["facing"] not in ("left", "right"):
                self.count = 0
            elif (self.switch_stage == "mount" and at >= self.switch_grab_until
                  and abs(level-self.origin_world_feet) > pipe.search.options["floor_slop_px"]):
                row.update(command("pause", "confirm_landing"), travel=True)
                self._check_landing(pipe, row, at, dy)
                return
            elif self.switch_stage == "mount":
                self.count = 0
            self._step_switch(pipe, row, frame, at)
            return
        if level is None:
            self.count = 0
            self.empty_since = None
            row.update(command("pause", "await_support"))
            return
        if abs(level-self.home) > pipe.search.options["floor_slop_px"]:
            row.update(command("pause", "confirm_landing"))
            self.empty_since = None
            if row["facing"] not in ("left", "right"):
                self.count = 0
            elif self._stable(level):
                self._fall(pipe, row, frame, at, level)
            return
        self.count = 0
        self.last_span = (ref["left"]-dx, ref["right"]-dx, self.home)
        self._explore(pipe, row, frame, at)


class MultiPlatform(BundledPlatform):
    version = "0.13"

    def __init__(self, profile, *args, **kwargs):
        super().__init__(profile, *args, **kwargs)
        name = profile["profile_name"]
        options = yaml.safe_load((ROOT/"config/profiles"/name/"v13.yaml").read_text())
        if options["profile"] != name or any(not isfinite(options[k]) or options[k] <= 0 for k in (
                "clear_sec", "retry_sec", "max_hop_rise_px", "max_hop_dx_px", "hop_timeout_sec")):
            raise ValueError("Invalid exploration profile")
        self.cfg = dict(self.cfg, explore_floors=options)

    def step(self, frame, captured, clock=monotonic):
        if self.route is None:
            self.route = ExploreTrip(self.cfg, self.v10_cfg, captured, SECONDS)
        return super().step(frame, captured, clock)


class MultiExecutor(CrowdExecutor):
    def key_sequence(self, action):
        if (self.processing.get("travel") and self.processing.get("reason") == "return_hop"
                and action in ("left", "right")):
            return [self.bindings[action], self.travel["jump"]]
        return super().key_sequence(action)


def variant():
    strikes = SimpleQueue()
    return partial(MultiPlatform, strikes=strikes), partial(MultiExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__)
