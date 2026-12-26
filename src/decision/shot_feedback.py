"""Short-lived, world-relative evidence for unsuccessful ranged attacks."""
from dataclasses import dataclass
from queue import Empty

from src.vision.combat_bars import find_bars


@dataclass
class Attempt:
    species: str
    x: float
    feet: float
    mode: str
    at: float
    before: float
    misses: int = 0
    resolved: bool = False


class ShotFeedback:
    def __init__(self, cfg, events, bars):
        self.cfg, self.events, self.bars = cfg, events, bars
        self.attempts = []

    def near(self, species, x, feet):
        matches = [a for a in self.attempts if species == a.species
                   and abs(x-a.x) <= self.cfg["region_px"]
                   and abs(feet-a.feet) <= self.cfg["floor_slop"]]
        return min(matches, key=lambda a: abs(x-a.x), default=None)

    def health(self, image, x, feet):
        if image is None:
            return 1.
        bars = find_bars(image, round(feet), self.bars)
        return min((hp for bx, hp in bars if abs(bx-x) <= self.cfg["bar_radius"]), default=1.)

    def update(self, now, image, offset, visible):
        self.attempts = [a for a in self.attempts if now-a.at <= self.cfg["memory_sec"]]
        while self.events is not None:
            try:
                a = self.events.get_nowait()
            except Empty:
                break
            old = self.near(a.species, a.x, a.feet)
            if old:
                if old.mode == a.mode:
                    a.misses = old.misses
                self.attempts.remove(old)
            self.attempts.append(a)
        dx, dy = offset
        for a in self.attempts[:]:
            nearby = [(x, y) for (x, y), species in visible.items()
                      if self.near(species, x-dx, y-dy) is a]
            x, y = min(nearby, key=lambda p: abs(p[0]-dx-a.x), default=(a.x+dx, a.feet+dy))
            if self.health(image, x, y) < a.before:
                self.attempts.remove(a)
            elif not a.resolved and now-a.at >= self.cfg["feedback_sec"]:
                # Vanishing or ambiguous targets are not evidence of a miss.
                if len(nearby) == 1:
                    a.misses += 1
                    a.resolved = True
                elif now-a.at > self.cfg["feedback_timeout"]:
                    self.attempts.remove(a)
