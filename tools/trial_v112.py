"""V0.11.2 attended single-platform test with bounded camera recovery."""
from time import monotonic

from src.core.patrol_images import TailImages
from src.decision.v112 import RecoveringScene, settings
from tools.trial_v111 import ExploratoryPlatform, TrialExecutor, main


class StablePlatform(ExploratoryPlatform):
    def __init__(self, profile, *args, **kwargs):
        super().__init__(profile, *args, **kwargs)
        self.stability = settings(profile)
        studio = profile["vision"]["detection"]["sample_studio"]
        self.scene = RecoveringScene(self.scene, studio, self.stability)

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        row["camera"] = self.scene.camera.metrics
        if self.scene.pending_since is not None and not self.stop_reason:
            row.update(action="pause", reason="camera_recovery", supply=None,
                       side=None, eligible=False, target_dx=None)
        return row


class ContinuousExecutor(TrialExecutor):
    """Movement is leased until the source frame expires, never indefinitely."""
    held = None
    skip_aligned_turn = False
    strike_samples = None

    def release_move(self, reason):
        with self.lock:
            if self.held is not None:
                self.keys.key_up(self.bindings[self.held])
                self.press_row.update(release_time=self.clock(), release_reason=reason)
                self.held = self.active = None

    def check(self):
        with self.lock:
            if not super().check():
                return False
            if self.held and self.clock() >= self.until:
                self.release_move("expired")
            return True

    def halt(self, reason):
        with self.lock:
            try:
                self.release_move(reason)
            finally:
                super().halt(reason)
            return self.reason

    def publish(self, row, channel):
        with self.lock:
            marked = self.held and row.get("marked_walk") == self.held
            if self.held and (row["action"] != self.held or row["side"] != self.held
                              or row.get("supply") or (not marked and not row.get("platform"))):
                self.release_move(row["reason"])
            if self.held:
                ref = row.get("platform")
                if not marked and (abs(ref[self.held] - ref["x"]) <= self.cfg.margin
                                   or not ref["left"] < ref["x"] < ref["right"]):
                    self.release_move("edge")
                elif not 0 <= self.clock()-row["time"] < self.cfg.grace:
                    self.release_move("stale")
            super().publish(row, channel)

    def tap(self, action, duration, at):
        row = self.processing
        # SceneExecution.apply has armed pending. Keep its fresh-frame barrier
        # and all the normal eligibility, expiry and facing checks on the strike.
        if (self.skip_aligned_turn and row["action"] == "attack"
                and action in ("left", "right") and row.get("facing") == action):
            with self.lock:
                if not self.check():
                    return self.reason
                if self.latest is row and 0 <= self.clock()-at < self.cfg.grace:
                    return "aligned"
                self.pending = None
                return "superseded" if self.latest is not row else "discarded"
        if action == "attack":
            result = super().tap(action, duration, at)
            if self.last_press is not None and self.strike_samples is not None:
                self.strike_samples.append((row, self.last_press))
            return result
        if action not in ("left", "right") or row["action"] != action:
            return super().tap(action, duration, at)
        with self.lock:
            if not self.check():
                return self.reason
            if self.latest is not row:
                return "superseded"
            now = self.clock()
            if now < at:
                return self.halt("clock")
            row["move_checked_at"] = now
            row["move_remaining_ms"] = round((at + self.cfg.grace - now) * 1000, 2)
            if now >= at+self.cfg.grace:
                self.release_move("stale")
                self.pending = None
                if not self.expired:
                    self._expired_since = self._last_move_expiry = now
                # Allow a short burst of delayed frames, never a capture gap
                # or a sliding deadline. Neither timer extends a key lease.
                interval = now - getattr(self, "_last_move_expiry", float("-inf"))
                elapsed = now - getattr(self, "_expired_since", float("-inf"))
                self._last_move_expiry = now
                self.expired += 1
                row.update(rejected="expired", expiry_count=self.expired)
                if self.expired < self.max_expired:
                    return "discarded"
                # Only a fresh patrol decision can resume. No retry of this
                # intent, no extension of its lease or of the safety watchdog.
                if (getattr(self, "walk_smoothing", None)
                        and row.get("reason") in ("explore", "local_patrol_bias", "approach", "distant")
                        and not row.get("travel")
                        and 0 <= interval < self.cfg.gap and 0 <= elapsed < 2 * self.cfg.gap):
                    row["expiry_recovery_ms"] = round(elapsed * 1000, 2)
                    return "await_fresh"
                return self.halt("expired")
            self.expired = 0
            self.until = at+self.cfg.grace
            if self.held == action:
                return "hold_"+action
            self.release_move("turn")
            self.cancel.clear()
            self.active = self.held = action
            self.press_row = row
            self.last_press = now
            row["pressed_action"] = action
            self.keys.key_down(self.bindings[action])
            return action


if __name__ == "__main__":
    main(variant=(StablePlatform, ContinuousExecutor, TailImages), description=__doc__)
