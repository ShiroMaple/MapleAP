"""Short, interruptible approaches to confirmed drops on a cleared platform."""


class DropApproach:
    def __init__(self, options):
        self.radius = options["arrival_px"]
        self.slop = options["merge_px"]
        self.limit = options["approach_sec"]
        self.absence = options["absent_sec"]
        if not 0 < self.slop <= self.radius or not 0 < self.absence < self.limit:
            raise ValueError("Invalid drop approach settings")
        self.visited = {}
        self.reset()

    def reset(self):
        self.goal = None
        self.previous = []

    def step(self, points, ref, offset, buffer, at, *, lock_sec=0.0):
        """Return a side and a screen x. Nothing here authorizes an attack or item key."""
        x = ref["x"]
        current = [p-offset for p in points if ref["left"] <= p <= ref["right"]]
        self.visited = {p: seen for p, seen in self.visited.items() if at-seen <= self.absence}
        candidates = []
        for p in current:
            old = next((q for q in self.visited if abs(q-p) <= self.slop), None)
            if old is not None:
                self.visited[old] = at
            elif any(abs(q-p) <= self.slop for q in self.previous):
                candidates.append(p)
        self.previous = current
        if self.goal is not None:
            if any(abs(self.goal-p) <= self.slop for p in current):
                self.last_seen = at
            elif (not lock_sec or at - self.last_seen >= lock_sec
                  or not ref["left"] <= self.goal + offset <= ref["right"]):
                self.goal = None
        if self.goal is None and candidates:
            self.goal = min(candidates, key=lambda p: abs(p+offset-x))
            self.last_seen = at
            self.until = at + self.limit
        if self.goal is None:
            return None
        target = self.goal+offset
        side = "left" if target < x else "right"
        if (abs(target-x) <= self.radius or at >= self.until
                or abs(ref[side]-x) <= buffer):
            # Suppress the same pile while visible, even if it belongs to another player.
            self.visited[self.goal] = at
            self.goal = None
            return None
        return side, target
