"""V0.14.1: V0.14 with run-local short-term platform exploration memory."""
from src.decision.v13 import choose, connections
from src.decision.v131 import DropPlan, discover_lower_floors, select_drop_plan
from src.decision.v132 import lower_floor_hint
from tools.trial_v14 import (
    DEFAULT_SECONDS,
    PriorityPlatform,
    PriorityTrip,
    variant as patrol_variant,
    main,
)


def _matches_floor(table, feet, slop):
    return any(abs(feet - y) <= slop for y in table)


class MemoryTrip(PriorityTrip):
    """Per-run short-term memory using camera-compensated world coordinates."""

    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds)
        self.travel_bias = None
        self.avoid_down = {}
        self.avoid_up = {}
        self.reclimb_seen = {}

    def _prune_memory(self, at, slop):
        self.avoid_down = {y: until for y, until in self.avoid_down.items() if until > at}
        if not self.avoid_down:
            self.travel_bias = None
        self.avoid_up = {y: until for y, until in self.avoid_up.items() if until > at}
        self.reclimb_seen = {
            y: seen_at for y, seen_at in self.reclimb_seen.items()
            if _matches_floor(self.avoid_up, y, slop)
        }

    def _adopt(self, pipe, row, at, reason):
        origin = self.origin_world_feet
        recovering = self.recovering
        super()._adopt(pipe, row, at, reason)
        self.reclimb_seen.clear()
        self.travel_bias = None
        if recovering or origin is None or reason not in (
            "switch_landed", "unexpected_landing", "drop_landed", "drop_unexpected_landing"
        ):
            return
        # Only measured height changes count, even if the intended landing differed.
        slop = pipe.search.options["floor_slop_px"]
        if self.home < origin - slop:
            self.avoid_down[origin] = at + self.drop_cfg["drop_retry_sec"]
            if reason == "switch_landed":
                self.travel_bias = "up"
                row["explore_bias"] = "up"
        elif self.home > origin + slop:
            self.avoid_up[origin] = at + self.options["retry_sec"]
        row["departed_floor"] = origin

    def _start_drop(self, pipe, row, at, plan):
        self.reclimb_seen.clear()
        super()._start_drop(pipe, row, at, plan)

    def _explore(self, pipe, row, frame, at):
        if row["reason"] != "empty" or row["action"] != "wait":
            self.reclimb_seen.clear()
        super()._explore(pipe, row, frame, at)

    def _filter_routes(self, routes, at, slop):
        kept = {}
        seen_now = {}
        for route, rope in routes.items():
            if route.count <= 0:
                continue
            if route.direction == "down" and _matches_floor(self.avoid_down, route.feet, slop):
                continue
            if route.direction == "up" and _matches_floor(self.avoid_up, route.feet, slop):
                prev_at = next(
                    (t for y, t in self.reclimb_seen.items() if abs(route.feet - y) <= slop),
                    None,
                )
                if prev_at is not None and at > prev_at:
                    kept[route] = rope
                else:
                    seen_now[route.feet] = at if prev_at is None else prev_at
                continue
            kept[route] = rope
        self.reclimb_seen = seen_now
        return kept

    def _mount_route(self, pipe, row, at, target, rope, slop):
        if target.direction == "up":
            self.avoid_up = {y: until for y, until in self.avoid_up.items() if abs(target.feet - y) > slop}
        self.reclimb_seen.clear()
        row.update(candidate_feet=target.feet, candidate_count=target.count)
        self._mount(pipe, row, at, rope, target.feet)

    def _choose_rope(self, pipe, row, frame, at, *, routes=None, candidates=None, prefer_up=False):
        ref = row["platform"]
        dx, _ = pipe.scene.offset
        slop = pipe.search.options["floor_slop_px"]
        self.blocked = {k: until for k, until in self.blocked.items() if until > at}
        if routes is None:
            routes = dict(connections(pipe, frame, ref, self.vision))
        if candidates is None:
            candidates = self._filter_routes(routes, at, slop)
        row["connections"] = len(routes)
        row["ladders"] = len(self.vision.visible)
        pool = {r: rope for r, rope in candidates.items() if r.direction == "up"} if prefer_up else candidates
        target = choose(pool, ref["x"] - dx, self.blocked, self.c["align"])
        if self.reclimb_seen:
            row["reclimb_pending"] = list(self.reclimb_seen)
        if target is None:
            return False
        self._mount_route(pipe, row, at, target, pool[target], slop)
        return True

    def _explore_rope(self, pipe, row, frame, at):
        self._choose_rope(pipe, row, frame, at)

    def _choose_passage(self, pipe, row, frame, at):
        ref = row["platform"]
        slop = pipe.search.options["floor_slop_px"]
        self._prune_memory(at, slop)

        if self.fallback_rope:
            self.fallback_rope = False
            row["travel_mode"] = "rope_fallback"
            self.next_switch_scan = at + self.fs["scan_interval"]
            self._choose_rope(pipe, row, frame, at)
            return

        dx, _ = pipe.scene.offset
        self.blocked_drops = {k: until for k, until in self.blocked_drops.items() if until > at}

        routes = candidates = None
        if self.travel_bias == "up":
            routes = dict(connections(pipe, frame, ref, self.vision))
            candidates = self._filter_routes(routes, at, slop)
            if self._choose_rope(pipe, row, frame, at, routes=routes, candidates=candidates, prefer_up=True):
                row["explore_bias"] = "up"
                return
            self.travel_bias = None

        if "minimap_probe" in self.drop_cfg:
            hint = lower_floor_hint(frame, self.drop_cfg["minimap_probe"])
            row["lower_floor_hint"] = hint
            if hint:
                if any(y > self.home + slop for y in self.avoid_down):
                    row["drop_suppressed"] = "recent_cleared"
                elif (self.home, None) not in self.blocked_drops:
                    span = (ref["left"] - dx, ref["right"] - dx)
                    self._start_drop(pipe, row, at, DropPlan(None, span, span, ref["x"] - dx, True, 0, False))
                    return
                else:
                    self._choose_rope(pipe, row, frame, at, routes=routes, candidates=candidates)
                    return
            elif hint is not None:
                self._choose_rope(pipe, row, frame, at, routes=routes, candidates=candidates)
                return

        floors = discover_lower_floors(pipe, frame, ref, self.drop_cfg)
        row["lower_floors"] = len(floors)
        eligible = [f for f in floors if not _matches_floor(self.avoid_down, f.feet, slop)]
        plan = select_drop_plan(
            eligible,
            ref,
            pipe.scene.offset,
            self.home,
            pipe.policy.cfg.margin,
            self.blocked_drops,
            self.c["align"],
            self.drop_cfg,
        )
        if plan is not None:
            self._start_drop(pipe, row, at, plan)
            return
        row["travel_mode"] = "rope_fallback" if floors else "rope"
        self._choose_rope(pipe, row, frame, at, routes=routes, candidates=candidates)


class MemoryPlatform(PriorityPlatform):
    version = "0.14.1"
    route_class = MemoryTrip


def variant():
    return patrol_variant(MemoryPlatform)


if __name__ == "__main__":
    main(variant=variant(), description=__doc__, custom_trial=True, floor_strategy=True,
         default_seconds=DEFAULT_SECONDS)
