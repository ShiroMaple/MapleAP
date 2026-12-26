"""V0.12.2 attended patrol with interruptible sustained attacks."""
from math import isfinite

import yaml

from src.decision.v09 import ROOT
from tools.trial_v121 import FollowPlatform, ResetExecutor, TailImages, main


class EngagePlatform(FollowPlatform):
    version = "0.12.2"

    def __init__(self, profile, *args, **kwargs):
        super().__init__(profile, *args, **kwargs)
        name = profile["profile_name"]
        options = yaml.safe_load((ROOT/"config/profiles"/name/"v122.yaml").read_text())
        if (options["profile"] != name or not options["hold_species"]
                or not 0 < options["lost_target_sec"] < options["max_hold_sec"]
                or not isfinite(options["max_hold_sec"])):
            raise ValueError("Invalid sustained attack profile")
        self.cfg = dict(self.cfg, engage=options)


class EngageExecutor(ResetExecutor):
    def __init__(self, *args, cfg, **kwargs):
        super().__init__(*args, cfg=cfg, **kwargs)
        self.options = cfg["engage"]
        self.climb = cfg["follow"]["climb_pulse_sec"]

    def publish(self, row, channel):
        # The inherited interruptible tap runs on the execution thread.
        # Decisions and the safety monitor keep running while the key is down.
        with self.lock:
            if self.active == "attack" and self.processing.get("sustained") and not self.cancel.is_set():
                side = self.processing["side"]
                reason = None
                if row.get("supply") or row.get("travel") or not row.get("platform"):
                    reason = "interrupt"
                elif row["action"] not in ("wait", "attack"):
                    reason = row["reason"]
                elif row.get("side") not in (None, side) or row.get("facing") not in (None, side):
                    reason = "turn"
                elif not 0 <= self.clock()-row["time"] < self.cfg.grace:
                    reason = "stale"
                elif row.get("target_species") not in (None, self.processing["target_species"]):
                    reason = "target_changed"
                elif row["time"]-self.last_seen >= self.options["lost_target_sec"]:
                    reason = "target_lost"
                elif row.get("eligible") and row.get("target_species") == self.processing["target_species"]:
                    self.last_seen = row["time"]
                elif row.get("target_dx") is not None and abs(row["target_dx"]) > self.cfg.reach:
                    reason = "out_of_range"
                if reason:
                    self.processing["release_reason"] = reason
                    self.cancel.set()
                else:
                    row["engaged"] = True
            super().publish(row, channel)

    def tap(self, action, duration, at):
        row = self.processing
        if action == "up" and row["reason"] == "to_platform":
            duration = self.climb
        if action != "attack" or row.get("target_species") not in self.options["hold_species"]:
            return super().tap(action, duration, at)
        self.last_seen = at
        row["sustained"] = True
        result = super().tap(action, self.options["max_hold_sec"], at)
        if self.last_press is not None:
            row["release_time"] = self.clock()
            row.setdefault("release_reason", self.reason or "hold_limit")
            self.ready = max(self.ready, row["release_time"] + self.cfg.cooldown)
        return result


if __name__ == "__main__":
    main(variant=(EngagePlatform, EngageExecutor, TailImages), description=__doc__)
