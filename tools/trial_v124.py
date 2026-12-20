"""V0.12.4 attended patrol with strike feedback and target reacquisition."""
from functools import partial
from queue import SimpleQueue
from time import monotonic

import yaml

from src.decision.v09 import ROOT
from src.decision.v124 import FocusPolicy, Strike
from tools.trial_v123 import RepeatPlatform, RepeatExecutor, TailImages, main


class FocusPlatform(RepeatPlatform):
    version = "0.12.4"

    def __init__(self, profile, *args, strikes, **kwargs):
        super().__init__(profile, *args, **kwargs)
        name = profile["profile_name"]
        options = yaml.safe_load((ROOT/"config/profiles"/name/"v124.yaml").read_text())
        if options["profile"] != name:
            raise ValueError("Wrong combat bar profile")
        self.cfg = dict(self.cfg, focus=options)
        self.policy = FocusPolicy(self.policy.cfg, self.tracker, self.scene.density.floor_tolerance,
                                  options["bar"], strikes)

    def step(self, frame, captured, clock=monotonic):
        self.policy.image = frame
        row = super().step(frame, captured, clock)
        if row.get("travel") or row.get("phase") != "combat":
            self.policy.clear()
        return row


class FocusExecutor(RepeatExecutor):
    def __init__(self, *args, strikes, **kwargs):
        super().__init__(*args, **kwargs)
        self.strikes = strikes

    def apply(self, row, at, hp):
        result = super().apply(row, at, hp)
        if result == "attack" and row.get("repeat_sec") and self.last_press is not None:
            x = row["world_x"] + row["target_dx"]
            self.strikes.put(Strike(row["target_species"], x, row["world_feet"], self.last_press))
            row["focus_world_x"] = x
        return result


def variant():
    strikes = SimpleQueue()
    return partial(FocusPlatform, strikes=strikes), partial(FocusExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__)
