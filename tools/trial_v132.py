"""V0.13.2 attended trial: recover the player, climb visible ladders, prefer short drops."""
from dataclasses import asdict, replace
from functools import partial
from queue import SimpleQueue
from time import monotonic

from benchmarks.mobs.v11.protocol import SECONDS
from src.decision.recovery_v132 import RecoveringPlate, recovery_settings
from src.decision.v09 import command, locate, NameplateUnavailable
from src.decision.v112 import RecoveringScene
from src.decision.v10 import SupplyGuard
from src.decision.v132 import Ladder, PassageVision, passage_settings
from src.vision.mob_templates import with_candidate_templates
from tools.trial_v131 import DropExecutor, DropExploreTrip, DropPlatform, TailImages, main


class PassageTrip(DropExploreTrip):
    recover_drop = True

    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds)
        self.vision = PassageVision(cfg, v10_cfg["rope_fallback"])

    def _explore_rope(self, pipe, row, frame, at):
        super()._explore_rope(pipe, row, frame, at)
        row["ladders"] = len(self.vision.visible)

    def _mount(self, pipe, row, at, rope, dest, recovering=False):
        super()._mount(pipe, row, at, rope, dest, recovering)
        if isinstance(rope, Ladder):
            row.update(passage="ladder", ladder_step=self.switch_locked.step)
        else:
            row.update(passage="rope")

    def _step_switch(self, pipe, row, frame, at):
        ladder = self.switch_locked
        if not isinstance(ladder, Ladder):
            return super()._step_switch(pipe, row, frame, at)
        row.update(passage="ladder", ladder_step=ladder.step)
        if self.switch_stage == "step_wait":
            row.update(command("pause", "await_ladder_step"), travel=True,
                       valid_until=self.switch_until)
            ref = row["platform"]
            if not ref or row["facing"] not in ("left", "right"):
                self.count = 0
                return
            dx, dy = pipe.scene.offset
            level = ref["feet"] - dy
            if at >= self.step_until:
                self._abort_switch_to_combat(pipe, row, at, "ladder_step_missed")
            elif (abs(level-ladder.step) <= self.c["align"]
                  and self.vision.nearest([ladder.shift(dx, dy)], ref, pipe.policy.cfg.margin)):
                if self._stable(level):
                    self.switch_stage = "step_ready"
                    self.count = 0
                    row["reason"] = "ladder_step_landed"
            else:
                self.count = 0
            return

        super()._step_switch(pipe, row, frame, at)
        if row["reason"] != "mount_up":
            return
        feet = row["platform"]["feet"] - pipe.scene.offset[1]
        if feet - ladder.end <= self.c["max_grab_gap"]:
            return
        # Too high for a direct grab. Jump vertically once, then require a
        # measured intermediate landing before enabling the normal up+jump.
        if ladder.step is None or self.switch_stage != "mount":
            self._abort_switch_to_combat(pipe, row, at, "ladder_step_missed")
            return
        self.switch_stage = "step_wait"
        self.step_until = min(self.switch_until, at+self.options["hop_timeout_sec"])
        self.switch_jumps = self.count = 0
        self.switch_grab_until = self.switch_retry_at = float("-inf")
        row.update(command("grab", "ladder_step_jump"), valid_until=self.step_until)


class PassagePlatform(DropPlatform):
    route_class = PassageTrip
    background_discovery = True

    version = "0.13.2"

    def __init__(self, profile, *args, seconds=SECONDS, include_candidates=False,
                 hp_pct=None, mp_pct=None, **kwargs):
        if seconds <= 0:
            raise ValueError("Expected a positive duration in seconds")
        self.seconds = seconds
        if include_candidates:
            profile = with_candidate_templates(profile)
        super().__init__(profile, *args, **kwargs)
        options = passage_settings(profile)
        camera = options["camera"]
        recovery, landing = camera["recovery_sec"], camera["landing_recovery_sec"]
        if not 0 < recovery < landing <= self.cfg["drop_down"]["drop_timeout_sec"]:
            raise ValueError("Invalid camera recovery windows")
        self.scene.camera.cfg = replace(self.scene.camera.cfg, consensus=camera["consensus"])
        self.scene.options.update(recovery_sec=recovery, landing_recovery_sec=landing)
        self.v10_cfg["floor_switch"].update(options["floor_switch"])
        supply = self.v10_cfg["supply"]
        supply["hp_stop_pct"] = float(options["supply"]["hp_stop_pct"])
        if not 0 < supply["hp_stop_pct"] < 100:
            raise ValueError("Invalid trial health stop threshold")
        defaults = (profile["loadout"]["character"]["supply"] if "loadout" in profile
                    else options["supply"])
        for key, value in (("hp_heal_pct", hp_pct), ("mp_heal_pct", mp_pct)):
            threshold = float(defaults[key] if value is None else value)
            if not 0 <= threshold <= 100:
                raise ValueError(f"{key} must be between 0 and 100")
            supply[key] = threshold
        self.supply_guard = SupplyGuard(supply)
        self.cfg = dict(self.cfg, ladder=options["ladder"],
                        drop_down={**self.cfg["drop_down"], **options["drop"]})
        self.recovery = recovery_settings(profile)
        self.cfg["position_recovery"] = asdict(self.recovery)
        self.lost_at = None
        self.camera_profile = profile
        self.scene.relocalize = self._relocalize
        self.rebuilding = False

    def _relocalize(self, frame, now):
        if self.rebuilding or now >= self.route.deadline:
            return None
        try:
            center = locate(frame, self.camera_profile)
        except NameplateUnavailable:
            return None
        studio = self.camera_profile["vision"]["detection"]["sample_studio"]
        old = self.scene
        fresh = RecoveringScene(old, studio, old.options)
        fresh.seed = replace(old.seed, plate=center)
        fresh.camera.cfg = old.camera.cfg
        fresh.pending_since = now
        fresh.recoveries = old.recoveries
        fresh.relocalize = self._relocalize
        self.scene, self.center = fresh, center
        self.rebuilding = True
        self.lost_at = None
        self.search.reset()
        self.search.visited.clear()
        self.search.level = self.search.left = self.search.right = None
        self.search.direction = self.search.rest_until = None
        self.policy.clear()
        self.policy.memory = self.policy.facing = None
        self.route = self.route_class(self.cfg, self.v10_cfg, now, self.route.deadline-now)
        return fresh

    def step(self, frame, captured, clock=monotonic):
        if self.route is None:
            self.route = self.route_class(self.cfg, self.v10_cfg, captured, self.seconds)
        row = super().step(frame, captured, clock)
        if self.rebuilding:
            row["camera_rebuilding"] = True
            if self.scene.pending_since is None:
                self.rebuilding = False
        if self.scene.plate is not None and not isinstance(self.scene.plate, RecoveringPlate):
            self.scene.plate = RecoveringPlate(self.scene.plate, self.recovery)
            head = self.camera_profile.get("loadout", {}).get("character", {}).get("head_recovery")
            if head:
                self.scene.plate.configure_head(head, self.pose.samples)
        if getattr(self.scene.plate, "head_only", False):
            row["head_only"] = True
        if self.stop_reason or self.warning.waiting or self.scene.pending_since is not None:
            return row
        if row.get("position") is None:
            if self.lost_at is None:
                self.lost_at = captured
                self.policy.clear()
                self.policy.memory = self.policy.facing = None
                self.search.reset()
                self.scene.trackers.clear()
            elapsed = captured - self.lost_at
            row.update(command("pause", "position_recovery"), position_lost_s=round(elapsed, 3))
            if elapsed >= self.recovery.timeout_s and getattr(self, "position_fusion", None) is None:
                row.update(self.stop("position_lost"), supply=None)
        elif self.lost_at is not None:
            row["position_recovered_s"] = round(captured-self.lost_at, 3)
            self.lost_at = None
        return row


class PassageExecutor(DropExecutor):
    def key_sequence(self, action):
        if (self.processing.get("travel") and action == "grab"
                and self.processing.get("reason") == "ladder_step_jump"):
            return [self.travel["jump"]]
        return super().key_sequence(action)


def variant():
    strikes = SimpleQueue()
    return partial(PassagePlatform, strikes=strikes), partial(PassageExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__, custom_trial=True)
