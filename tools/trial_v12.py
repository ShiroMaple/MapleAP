"""V0.12 attended patrol with a visible-rope start and return after a fall."""
from time import monotonic

from benchmarks.mobs.v11.protocol import SECONDS
from src.decision.reset_v12 import AutoReset
from src.decision.v10 import V10Pipeline
from tools.trial_v11 import TrialExecutor
from tools.trial_v113 import EdgePlatform, EdgeExecutor, TailImages, main


class ResetPlatform(EdgePlatform):
    version = "0.12"

    def detect(self, frame):
        if self.route and self.route.phase != "combat":
            return dict(direct=[], partial_candidates=[])
        return super().detect(frame)

    def step(self, frame, captured, clock=monotonic):
        if self.route is None:
            self.route = AutoReset(self.cfg, self.v10_cfg, captured, SECONDS)
        self.scan = None
        # The single-platform wrapper intentionally rejects all travel.
        row = V10Pipeline.step(self, frame, captured, clock)
        if self.search.fault:
            self.stop(self.search.fault)
        ref = row.get("platform")
        dx, dy = self.scene.offset
        row.update(scan_x=self.scan, phase=self.route.phase, home_feet=self.route.home,
                   world_x=ref["x"]-dx if ref else None, world_feet=ref["feet"]-dy if ref else None,
                   camera=self.scene.camera.metrics, resets=self.route.switch_successes)
        if self.scene.pending_since is not None and not self.stop_reason:
            row.update(action="pause", reason="camera_recovery", supply=None,
                       side=None, eligible=False, target_dx=None)
        return row


class ResetExecutor(EdgeExecutor):
    def __init__(self, keys, bindings, *args, **kwargs):
        super().__init__(keys, bindings, *args, **kwargs)
        self.travel = {k: bindings[k] for k in ("jump", "up", "down")}
        bound = [*self.travel.values(), *self.bindings.values(),
                 *(kwargs["supply_keys"][k] for k in ("potion_hp", "potion_mp"))]
        if not all(bound) or len(set(bound)) != len(bound):
            raise ValueError("Missing or colliding travel keys")

    def publish(self, row, channel):
        if row.get("travel"):
            self.release_move("travel")
        super().publish(row, channel)

    def apply(self, row, at, hp):
        if row.get("travel"):
            return TrialExecutor.apply(self, row, at, hp)
        return super().apply(row, at, hp)

    def tap(self, action, duration, at):
        if self.processing.get("travel"):
            return TrialExecutor.tap(self, action, duration, at)
        return super().tap(action, duration, at)


if __name__ == "__main__":
    main(variant=(ResetPlatform, ResetExecutor, TailImages), description=__doc__)
