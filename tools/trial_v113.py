"""V0.11.3 single-platform trial with partial edge detection and stationary attacks."""
import cv2

from tools.trial_v112 import StablePlatform, ContinuousExecutor, TailImages, main


class EdgePlatform(StablePlatform):
    version = "0.11.3"

    def detect(self, frame):
        x, y = self.center
        w = frame.shape[1]
        poses = self.probe.poses
        above = self.above
        if getattr(self, "discovery", None) is not None:
            poses = self.discovery.active_poses
            if not poses:
                return dict(direct=[], partial_candidates=[])
            above = max(p[4] for p in poses) + self.motion.search_px
        padding = getattr(self, "vertical_padding", 0)
        l, t = max(0, x-self.radius), max(0, y-above-padding)
        r = min(w, x+self.radius)
        crop = frame[t:y+self.below+padding, l:r]
        # Keep normal template scores and NMS. Only extend actual screen edges.
        pad = max(p[3] for p in poses)
        left, right = pad if l == 0 else 0, pad if r == w else 0
        if left or right:
            crop = cv2.copyMakeBorder(crop, 0, 0, left, right, cv2.BORDER_CONSTANT)
        bounds = {}
        if getattr(self.probe, "has_candidates", False) is True:
            bounds["min_bottom"] = max(0, y - t - self.motion.search_px - padding)
        strong, weak = self.probe.detect_with_support(crop, self.minimum, **bounds)
        for hits in (strong, weak):
            hits[:] = [hit for hit in hits if left <= (hit["box"][0]+hit["box"][2])/2 < left+r-l]
        for item in strong+weak:
            a, b, c, d = item["box"]
            item["box"] = [max(l, a+l-left), b+t, min(r, c+l-left), d+t]
        return dict(direct=strong, partial_candidates=weak)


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
