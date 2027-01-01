"""V0.12.6 attended single-platform crowd combat and recovery."""
from functools import partial
from queue import SimpleQueue
from time import monotonic

from src.decision.v126 import CrowdPolicy
from tools.trial_v125 import LabelPlatform, LabelExecutor, TailImages, main


class CrowdPlatform(LabelPlatform):
    version = "0.12.6"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        p = self.policy
        self.policy = CrowdPolicy(p.cfg, p.tracker, p.tolerance, p.bars, p.strikes,
                                  labels=p.labels, similarity=p.similarity)

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        if row.get("travel") or row.get("phase") != "combat":
            self.policy.memory = self.policy.facing = None
        else:
            self.policy.facing = row.get("facing")
        return row


class CrowdExecutor(LabelExecutor):
    candidate = None
    prepared_for = None

    def _preempted_by_supply(self, at):
        # Called under the same lock as yield_to_supply. A later map review
        # can replace the notice, even after key-up when cancel is not set.
        return at < getattr(self, "_supply_barrier", at)

    def apply(self, row, at, hp):
        side, ref = row.get("side"), row.get("platform")
        prev, self.candidate = self.candidate, None
        prepare = False
        now = self.clock()
        if (self.latest is row and ref and row.get("eligible") and side in ("left", "right")
                and row["action"] in ("wait", "attack") and not row.get("travel")
                and not row.get("supply") and 0 <= now-at < self.cfg.grace
                and ref["left"] < ref["x"] < ref["right"]):
            self.candidate = side, at
            stable = prev and prev[0] == side and 0 < at-prev[1] <= self.cfg.grace
            fresh = self.turn_done is None or at >= self.turn_done
            if (row.get("two_sided") and row["action"] == "attack"
                    and row.get("facing") != side and not stable):
                # Don't let the ordinary turn path act on a one-frame reversal.
                self.pending = None
                row.update(action="wait", reason="confirm_crowd_side")
            if stable and fresh and row.get("facing") == side and now >= self.ready:
                # The spell clock is authoritative even if the policy's last
                # attack intent was consumed by a potion or a lost frame.
                self.pending = prev
            elif (stable and fresh and row.get("facing") in ("left", "right")
                  and row["facing"] != side and row.get("focus_evidence") != "label"
                  and self.prepared_for != side
                  and self.ready-now <= self.cfg.grace
                  and abs(ref[side]-ref["x"]) > self.cfg.margin
                  and (self.turn_done is None or now-self.turn_done >= self.cfg.grace)):
                self.processing, self.pending, self.last_press = row, None, None
                self.previous = None
                if hp is None or not self.hp_min < hp <= 100:
                    return self.halt("health")
                prepare = True
        if prepare:
            result = self.tap(side, self.turn, at)
            if result == side:
                self.turn_done = self.clock()
                if self.last_cast is not None:
                    row["turn_lead_ms"] = round((self.ready-self.last_press)*1000)
        else:
            result = super().apply(row, at, hp)
        # Don't add repeated direction taps if a prepared turn failed. The
        # ordinary attack path can still retry on its next confirmed intent.
        with self.lock:
            if self._preempted_by_supply(at):
                self.pending = self.candidate = self.previous = self.prepared_for = None
            elif prepare:
                if result == side:
                    self.pending = side, at
                    self.prepared_for = side
            elif result == "attack" or row.get("travel") or row["action"] in ("left", "right"):
                self.prepared_for = None
            elif result in ("left", "right"):
                self.prepared_for = result
        return result


def variant():
    strikes = SimpleQueue()
    return partial(CrowdPlatform, strikes=strikes), partial(CrowdExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__)
