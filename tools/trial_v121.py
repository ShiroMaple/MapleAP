"""V0.12.1 attended patrol with confirmed follow-up strikes."""
from time import monotonic
import yaml

from src.decision.v09 import ROOT
from tools.trial_v12 import ResetExecutor, ResetPlatform, TailImages, main


class FollowPlatform(ResetPlatform):
    version = "0.12.1"

    def __init__(self, profile, *args, **kwargs):
        super().__init__(profile, *args, **kwargs)
        name = profile["profile_name"]
        options = yaml.safe_load((ROOT/"config/profiles"/name/"v121.yaml").read_text())
        if "loadout" in profile:
            options["followup_sec"] = profile["loadout"]["job"]["followup_sec"]
            options["casts"] = dict(profile["loadout"]["character"]["casts"])
        cfg = self.policy.cfg
        if (options["profile"] != name or not cfg.cooldown <= options["followup_sec"] < 4*cfg.cooldown
                or not 0 < options["climb_pulse_sec"] <= cfg.grace):
            raise ValueError("Invalid V0.12.1 timing profile")
        self.cfg = dict(self.cfg, follow=options)


    def detect(self, frame):
        result = super().detect(frame)
        self.direct = result["direct"]
        return result

    def step(self, frame, captured, clock=monotonic):
        self.direct = []
        row = super().step(frame, captured, clock)
        row["target_species"] = None
        if row.get("eligible") and row.get("target_dx") is not None and row.get("platform"):
            ref = row["platform"]
            x = ref["x"] + row["target_dx"]
            matches = [o for o in self.direct if o["box"][0] <= x <= o["box"][2]
                       and abs(o["box"][3]-ref["feet"]) <= self.scene.density.floor_tolerance]
            if len(matches) == 1:
                row["target_species"] = matches[0]["species"]
        return row


class FollowExecutor(ResetExecutor):
    previous_strike = last_observation = None
    remaining = 0

    def __init__(self, *args, cfg, **kwargs):
        super().__init__(*args, cfg=cfg, **kwargs)
        self.timing = cfg["follow"]

    def apply(self, row, at, hp):
        side = row.get("side")
        species = row.get("target_species")
        casts = self.timing["casts"].get(species, 1)
        if (self.last_observation is not None and at-self.last_observation > self.cfg.grace
                or species and species != getattr(self, "species", None)):
            self.previous_strike = None
        if (row.get("travel") or row.get("supply") or row["action"] not in ("attack", "wait")
                or not row.get("platform") or (side and side != self.previous_strike)):
            self.previous_strike = None
        observed = bool(casts > 1 and self.remaining and self.previous_strike and side == self.previous_strike and row.get("eligible"))
        if (observed and self.last_observation is not None
                and 0 < at-self.last_observation <= self.cfg.grace
                and row.get("facing") == side and self.clock() >= self.ready
                and self.clock()-at < self.cfg.grace and self.latest is row):
            # The last strike already established direction. Use the current
            # observation as confirmation through the existing execution gates.
            self.pending = side, self.last_observation
            self.turn_done = None
            row["followup"] = True
        if observed:
            self.last_observation = at
        result = super().apply(row, at, hp)
        if result == "attack":
            self.remaining = self.remaining-1 if row.get("followup") else casts-1
            self.species = species
            self.previous_strike = side if self.remaining else None
            self.last_observation = at
            if self.remaining:
                self.ready = self.last_press+self.timing["followup_sec"]
        return result

    def tap(self, action, duration, at):
        if action == "up" and self.processing.get("reason") == "to_platform":
            duration = self.timing["climb_pulse_sec"]
        return super().tap(action, duration, at)


if __name__ == "__main__":
    main(variant=(FollowPlatform, FollowExecutor, TailImages), description=__doc__)
