"""V0.11.3 single-platform trial with partial edge detection and stationary attacks."""
import cv2

from tools.trial_v112 import StablePlatform, ContinuousExecutor, TailImages, main


class EdgePlatform(StablePlatform):
    version = "0.11.3"

    def detect(self, frame):
        x, y = self.center
        w = frame.shape[1]
        l, t = max(0, x-self.radius), max(0, y-self.above)
        r = min(w, x+self.radius)
        crop = frame[t:y+self.below, l:r]
        # Keep normal template scores and NMS. Only extend actual screen edges.
        pad = max(p[3] for p in self.probe.poses)
        left, right = pad if l == 0 else 0, pad if r == w else 0
        if left or right:
            crop = cv2.copyMakeBorder(crop, 0, 0, left, right, cv2.BORDER_CONSTANT)
        strong, weak = self.probe.detect_with_support(crop, self.minimum)
        for hits in (strong, weak):
            hits[:] = [hit for hit in hits if left <= (hit["box"][0]+hit["box"][2])/2 < left+r-l]
        for item in strong+weak:
            a, b, c, d = item["box"]
            item["box"] = [max(l, a+l-left), b+t, min(r, c+l-left), d+t]
        return dict(direct=strong, partial_candidates=weak)


class EdgeExecutor(ContinuousExecutor):
    def apply(self, row, at, hp):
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
