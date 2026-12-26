"""Short-lived combat focus. Only the normal visible-target policy can authorize attack."""
from dataclasses import dataclass
from queue import Empty

from src.decision.scene_policy import ScenePolicy
from src.vision.combat_bars import find_bars


@dataclass
class Strike:
    species: str
    x: float
    floor: float
    time: float


class FocusPolicy(ScenePolicy):
    def __init__(self, settings, tracker, tolerance, bars, strikes):
        self.focus = self.image = None
        self.tracker, self.tolerance = tracker, tolerance
        self.bars, self.strikes = bars, strikes
        super().__init__(settings)

    def clear(self):
        super().clear()
        self.focus = None

    def _feedback(self):
        while True:
            try:
                self.focus = self.strikes.get_nowait()
            except Empty:
                return

    def step(self, frame, stream):
        self._feedback()
        f, ref, now = self.focus, frame["reference"], frame["captured"]
        if not f or not ref or frame["view"] == "uncertain" or not frame["registered"]:
            return super().step(frame, stream)
        dx, dy = frame["offset"]
        x = f.x + dx
        if (abs(ref["feet"]-dy-f.floor) > self.tolerance or not ref["left"] <= x <= ref["right"]
                or now-f.time > self.tracker.overlay_memory_sec):
            self.focus = None
            return super().step(frame, stream)

        source = frame["streams"][stream]
        density = source["density"]
        points = density["projections"]
        # A visible sprite may come back with a different track ID after hit stun.
        # Work in world space and prefer the wounded target's bar over a distant sprite.
        nearby = [(bx, hp) for bx, hp in find_bars(self.image, ref["feet"], self.bars)
                  if abs(bx-x) <= self.cfg.step_px and ref["left"] <= bx <= ref["right"]]
        bar = min(nearby, key=lambda pair: abs(pair[0]-x), default=None)
        if bar:
            x = bar[0]
            f.x = x-dx
        centers = {((o["box"][0]+o["box"][2])/2, o["box"][3]) for o in source["direct"]
                   if o["species"] == f.species}
        visible = [p for p in points if p.get("height_ok") and p["observed"] and p["confirmed"]
                   and ref["left"] <= p["x"] <= ref["right"]]
        match = min((p for p in visible if (p["x"], p["feet"]) in centers
                     and abs(p["x"]-x) <= self.cfg.step_px),
                    key=lambda p: abs(p["x"]-x), default=None)
        reach = self.cfg.reach - self.cfg.deadzone
        close = [p for p in visible
                 if self.cfg.deadzone < abs(p["x"]-ref["x"]) <= min(reach, self.cfg.step_px*2)]
        if close and match not in close:
            self.focus = None
            self.side = None
            return self._choose(frame, stream, close, "contact", None)
        if match:
            if not self.cfg.deadzone < abs(match["x"]-ref["x"]) <= reach:
                self.focus = None
                return super().step(frame, stream)
            f.x, f.time = match["x"]-dx, now
            return self._choose(frame, stream, [match], "visible", bar)
        predicted = any(t["species"] == f.species and not t["observed"]
                        and abs((t["box"][0]+t["box"][2])/2-x) <= self.cfg.step_px
                        and abs(t["box"][3]-ref["feet"]) <= self.tolerance
                        for t in source["tracks"])
        if not bar and not predicted and now-f.time > self.tracker.memory_sec:
            self.focus = None
            return super().step(frame, stream)
        return self._choose(frame, stream, [], "bar" if bar else "memory", bar)

    def _choose(self, frame, stream, points, evidence, bar):
        source = frame["streams"][stream]
        filtered = dict(source, density=dict(source["density"], projections=points))
        choice = super().step(dict(frame, streams={stream: filtered}), stream)
        if not points and choice["action"] == "wait":
            # Prevent the distant scanner and patrol from taking over during a hit.
            choice["reason"] = "await_target"
        choice.update(focus_evidence=evidence, bar_fraction=bar[1] if bar else None)
        return choice
