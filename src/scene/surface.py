from dataclasses import dataclass
from typing import Literal, Optional

Classification = Literal["normal", "high", "blocked", "buried"]


@dataclass(frozen=True)
class Surface:
    """Piecewise linear continuous ground from left to right (screen y down)."""

    left: float
    right: float
    start: float
    end: float
    top: float
    rise: float

    def height(self, x: float) -> Optional[float]:
        if x < self.left or x > self.right:
            return None
        if x <= self.start:
            return float(self.top)
        if x >= self.end:
            return float(self.top + self.rise)
        return self.top + self.rise * (x - self.start) / (self.end - self.start)

    def clear(
        self,
        x: float,
        y: float,
        tx: float,
        ty: float,
        margin: float = 0.0,
    ) -> bool:
        if x == tx:
            floor = self.height(x)
            return floor is None or max(y, ty) <= floor - margin

        lo = max(min(x, tx), self.left)
        hi = min(max(x, tx), self.right)
        if lo > hi:
            return True

        dx = tx - x
        dy = ty - y
        xs = [lo, hi]
        for knot in (self.start, self.end):
            if lo < knot < hi:
                xs.append(knot)

        for px in xs:
            floor = self.height(px)
            if floor is not None and y + dy * (px - x) / dx > floor - margin:
                return False
        return True

    def classify(
        self,
        x: float,
        y: float,
        tx: float,
        ty: float,
        margin: float = 0.0,
        lift: float = 0.0,
    ) -> Classification:
        floor = self.height(tx)
        if floor is not None and ty >= floor:
            return "buried"
        if self.clear(x, y, tx, ty, margin):
            return "normal"
        if self.clear(x, y - lift, tx, ty, margin):
            return "high"
        return "blocked"
