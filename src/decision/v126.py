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

    def step(self, frame, stream):
        ref, now = frame["reference"], frame["captured"]
        gap = self.previous and (frame["seq"] != self.previous[0]+1 or now-self.previous[1] > self.cfg.gap)
        if gap or not frame["registered"] or frame["view"] == "uncertain":
            self.memory = None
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
            if hits:
                preferred = previous.side if previous else self.facing
                if previous and previous.interrupted and self.facing in ("left", "right"):
                    preferred = self.facing
                self.side = choose_side(hits, ref["x"], preferred, self.cfg.step_px)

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
