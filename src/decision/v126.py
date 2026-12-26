"""Rank confirmed same-floor targets, retaining only direction across knockback."""
from dataclasses import dataclass

from src.decision.v125 import LabelPolicy


def choose_side(points, x, preferred, step):
    nearest = {}
    for point in points:
        dx = point["x"] - x
        if not dx:
            continue
        side = "left" if dx < 0 else "right"
        candidate = (abs(dx), not point.get("closing"))
        if side not in nearest or candidate < nearest[side]:
            nearest[side] = candidate
    if preferred not in nearest:
        return min(nearest, key=nearest.get, default=None)
    other = "right" if preferred == "left" else "left"
    if other in nearest:
        distance = nearest[preferred][0]
        opposite = nearest[other][0]
        closing = not nearest[other][1]
        if opposite + step < distance and (opposite <= step or closing):
            return other
    return preferred


@dataclass
class Engagement:
    time: float
    floor: float
    side: str
    interrupted: bool = False


class CrowdPolicy(LabelPolicy):
    memory = None
    facing = None
    attack_range = None

    def _apply_attack_range(self, frame, stream, ref):
        # Recheck only targets on the observed span. The tactical corner
        # exception below stays independent of navigation permissions.
        allows_point = getattr(self.attack_range, "allows_point", None)
        if allows_point is None:
            return frame
        source = frame["streams"][stream]
        density = source["density"]
        updated = []
        changed = False
        for p in density["projections"]:
            if ref["left"] <= p["x"] <= ref["right"]:
                ok = allows_point(p, ref["feet"])
                if p.get("height_ok") != ok:
                    changed = True
                    p = dict(p, height_ok=ok)
            updated.append(p)
        if not changed:
            return frame
        data = dict(source, density=dict(density, projections=updated))
        return dict(frame, streams={**frame["streams"], stream: data})

    def step(self, frame, stream):
        self.confirmed = set()
        ref, now = frame["reference"], frame["captured"]
        gap = self.previous and (frame["seq"] != self.previous[0]+1 or now-self.previous[1] > self.cfg.gap)
        if gap or not frame["registered"] or frame["view"] == "uncertain":
            self.memory = None
        if ref and not gap and frame["registered"] and frame["view"] != "uncertain":
            frame = self._apply_attack_range(frame, stream, ref)
        # Extend targeting only. The original support still limits walking and turns.
        c = getattr(self, "corner", None)
        if (c and ref and self.support.levels and ref["left"] <= c["edge_px"]
                and abs(ref["feet"]-frame["offset"][1]-self.support.levels[0]) <= c["slop"]):
            source = frame["streams"][stream]
            centers = {((h["box"][0]+h["box"][2])/2, h["box"][3]) for h in source["direct"]
                       if h["species"] == c["species"]}
            g = self.geometry
            for p in source["density"]["projections"]:
                if (p["observed"] and p["confirmed"] and p["x"] < ref["left"]
                        and (p["x"], p["feet"]) in centers and ref["x"]-p["x"] <= self.cfg.reach-self.cfg.deadzone
                        and abs(p["feet"]-ref["feet"]) <= c["slop"]
                        and -g.up <= p["center_y"]-ref["feet"]+g.feet_offset <= g.down):
                    p["height_ok"] = True
                    ref = dict(ref, left=p["x"])
                    frame = dict(frame, reference=ref)
                    break
        previous = self.memory
        hits = []
        if ref and not gap and frame["registered"] and frame["view"] != "uncertain":
            floor = ref["feet"]-frame["offset"][1]
            if previous and (now-previous.time > self.tracker.overlay_memory_sec
                             or abs(floor-previous.floor) > self.tolerance):
                self.memory = previous = None
                self.side = None
            points = frame["streams"][stream]["density"]["projections"]
            hits = [p for p in points if p.get("height_ok") and p["observed"] and p["confirmed"]
                    and ref["left"] <= p["x"] <= ref["right"]
                    and self.cfg.deadzone < abs(p["x"]-ref["x"]) <= self.cfg.reach-self.cfg.deadzone]
            self.confirmed = {(p["x"], p["feet"]) for p in hits}
            if hits:
                preferred = previous.side if previous else self.facing
                if previous and previous.interrupted and self.facing in ("left", "right"):
                    preferred = self.facing
                near = [p for p in hits if abs(p["x"]-ref["x"]) <= self.cfg.step_px*2]
                self.side = choose_side(near or hits, ref["x"], preferred, self.cfg.step_px)

        choice = super().step(frame, stream)
        if choice["action"] == "pause":
            # No stale target, attack or movement may survive loss of support.
            if self.memory and choice["reason"] == "unavailable":
                self.memory.interrupted = True
            return choice
        if choice["eligible"]:
            choice["reacquired"] = bool(previous and previous.interrupted)
            self.memory = Engagement(now, floor, choice["side"])
            choice["two_sided"] = len({p["x"] < ref["x"] for p in hits}) == 2
        return choice

    def _choose(self, frame, stream, points, evidence, bar):
        if evidence == "contact":
            preferred = self.memory.side if self.memory else self.facing
            self.side = choose_side(points, frame["reference"]["x"], preferred, self.cfg.step_px)
        return super()._choose(frame, stream, points, evidence, bar)
