"""V0.11.3 single-platform trial with partial edge detection and stationary attacks."""
from src.vision.edge_targets import detect_edge_targets, prepare_edge_targets

from tools.trial_v112 import StablePlatform, ContinuousExecutor, TailImages, main


class EdgePlatform(StablePlatform):
    version = "0.11.3"

    def prepare_pixels(self, frame):
        prepare_edge_targets(self, frame)

    def detect(self, frame):
        return detect_edge_targets(self, frame)


class EdgeExecutor(ContinuousExecutor):
    def apply(self, row, at, hp):
        # A fresh user-marked horizontal walk needs no visual floor. Keep
        # ContinuousExecutor.tap's focus, supersession and expiry checks.
        if (row.get("marked_walk") in ("left", "right")
                and row["marked_walk"] == row["action"] == row["side"]
                and not row.get("supply") and not row.get("travel")):
            self.processing, self.last_press, self.pending = row, None, None
            if not self.check():
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            return self.tap(row["action"], self.move, at)
        ref, side = row.get("platform"), row.get("side")
        if (not ref or side not in ("left", "right") or row.get("supply")
                or not ref["left"] < ref["x"] < ref["right"]
                or abs(ref[side]-ref["x"]) > self.cfg.margin):
            return super().apply(row, at, hp)
        # No turn or movement inside the margin. Reconfirm from a fresh frame.
        self.processing, self.last_press = row, None
        pending, self.pending = self.pending, None
        if not self.check():
            return self.reason
        if hp is None or not self.hp_min < hp <= 100:
            return self.halt("health")
        now = self.clock()
        if (row["action"] not in ("attack", "wait") or not row.get("eligible")
                or row.get("facing") != side or now < self.ready
                or not 0 <= now-at < self.cfg.grace or self.latest is not row):
            return "edge"
        if pending and pending[0] == side and 0 < at-pending[1] <= self.cfg.grace:
            if self.turn_done is not None and at < self.turn_done:
                self.pending = pending
                return "await_fresh"
            self.ready = now+self.cfg.cooldown
            return self.tap("attack", self.strike, at)
        if row["action"] == "attack":
            self.pending, self.turn_done = (side, at), now
            return "aligned"
        return "idle"


if __name__ == "__main__":
    main(variant=(EdgePlatform, EdgeExecutor, TailImages), description=__doc__)
