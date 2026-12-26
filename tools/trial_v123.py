"""V0.12.3 attended combat with observed-target repeat taps."""
from math import isfinite

import yaml

from src.decision.v09 import ROOT
from tools.trial_v121 import FollowPlatform, ResetExecutor, TailImages, main


class RepeatPlatform(FollowPlatform):
    version = "0.12.3"

    def __init__(self, profile, *args, **kwargs):
        super().__init__(profile, *args, **kwargs)
        name = profile["profile_name"]
        options = yaml.safe_load((ROOT/"config/profiles"/name/"v123.yaml").read_text())
        if "loadout" in profile:
            options["repeat_sec"] = profile["loadout"]["job"]["repeat_sec"]
        gap = options["repeat_sec"]
        if options["profile"] != name or not isfinite(gap) or gap < self.policy.cfg.cooldown:
            raise ValueError("Invalid repeat interval")
        self.cfg = dict(self.cfg, repeat=options)


class RepeatExecutor(ResetExecutor):
    previous = None

    def __init__(self, *args, cfg, **kwargs):
        super().__init__(*args, cfg=cfg, **kwargs)
        self.follow = cfg["follow"]
        self.repeat_sec = cfg["repeat"]["repeat_sec"]

    def apply(self, row, at, hp):
        # Use two consecutive observations instead of waiting for a new policy
        # attack edge after a missed turn. Keep the post-turn capture barrier.
        previous, self.previous = self.previous, None
        species, side = row.get("target_species"), row.get("side")
        repeatable = self.follow["casts"].get(species, 1) > 1
        if (repeatable and row.get("eligible") and row.get("platform")
                and row["action"] in ("attack", "wait") and side in ("left", "right")
                and not row.get("supply") and not row.get("travel")
                and self.latest is row and 0 <= self.clock()-at < self.cfg.grace):
            self.previous = (species, side, at)
            if (previous and previous[:2] == (species, side)
                    and 0 < at-previous[2] <= self.cfg.grace and row.get("facing") == side
                    and self.clock() >= self.ready):
                self.pending = side, previous[2]
        result = super().apply(row, at, hp)
        if result == "attack" and repeatable:
            self.ready = self.last_press + self.repeat_sec
            row["repeat_sec"] = self.repeat_sec
        return result

    def tap(self, action, duration, at):
        if action == "up" and self.processing.get("reason") == "to_platform":
            duration = self.follow["climb_pulse_sec"]
        return super().tap(action, duration, at)


if __name__ == "__main__":
    main(variant=(RepeatPlatform, RepeatExecutor, TailImages), description=__doc__)
