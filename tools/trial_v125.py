"""V0.12.5 attended combat with label-confirmed follow-ups during hit effects."""
from functools import partial
from queue import SimpleQueue
from time import monotonic

from src.core.paths import asset_path
import yaml

from benchmarks.mobs.v11.protocol import SECONDS
from src.decision.reset_v12 import AutoReset
from src.decision.v09 import ROOT, Pose
from src.decision.v125 import Cast, LabelPolicy
from src.vision.mob_label import MobLabel
from tools.trial_v124 import FocusPlatform, RepeatExecutor, TailImages, main


class RopeStart(AutoReset):
    """Recover a partially hidden back pose only on a verified rope at startup."""

    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds)
        self.upper = Pose(cfg)
        height = cfg["labels"]["back_visible_rows"]
        self.upper.samples = {k: v[:height] for k, v in self.upper.samples.items()}

    def step(self, pipe, row, frame, at):
        pos = row.get("position")
        if (self.phase in ("observe", "depart") and pos and not row.get("platform")
                and row.get("facing") is None and pipe.scene.pending_since is None
                and self.upper.read(frame, pos) == "back"):
            x, y = pos
            feet = y - pipe.scene.support.cfg.plate_offset
            ropes = ([self.locked.shift(*pipe.scene.offset)] if self.locked else
                     self.vision.find(frame, pipe.scene.support, (x, feet)))
            for rope in ropes:
                if abs(rope.x-x) > self.c["align"] or not rope.top < feet <= rope.top+self.c["max_drop"]:
                    continue
                if rope.end is not None and feet > rope.end:
                    continue
                row.update(facing="back", partial_back=True)
                # A missing tail cannot establish a lower landing. Use the
                # supported knot above, then let the normal trip verify ascent.
                if (self.phase == "observe" and rope.end is None
                        and pipe.scene.support.span(frame, rope.x, rope.top)):
                    self.destination = rope.top - pipe.scene.offset[1]
                    self.depart_direction = "up"
                break
        super().step(pipe, row, frame, at)


class LabelPlatform(FocusPlatform):
    version = "0.12.5"

    def __init__(self, profile, *args, strikes, **kwargs):
        super().__init__(profile, *args, strikes=strikes, **kwargs)
        name = profile["profile_name"]
        options = yaml.safe_load((ROOT/"config/profiles"/name/"v125.yaml").read_text())
        if options["profile"] != name or not 0 < options["similarity"] <= 1:
            raise ValueError("Invalid monster label profile")
        root = asset_path("assets/templates/profiles", project_root=ROOT)/name/"mob_labels"
        labels = {s: MobLabel(root/v["template"], v) for s, v in options["labels"].items()}
        if "loadout" in profile:
            avatar = profile["loadout"]["character"]
            options.update(cast_region=avatar["cast_region"], back_visible_rows=avatar["back_visible_rows"],
                           casts=avatar["casts"])
        self.cfg = dict(self.cfg, labels=options)
        self.cast_pose = Pose(dict(self.cfg, pose=dict(self.cfg["pose"], region=options["cast_region"])))
        self.cfg["follow"]["casts"].update(options.get("casts", {}))
        self.policy = LabelPolicy(self.policy.cfg, self.tracker, self.policy.tolerance,
                                  self.policy.bars, strikes, labels=labels,
                                  similarity=options["similarity"])

    def step(self, frame, captured, clock=monotonic):
        if self.route is None:
            self.route = RopeStart(self.cfg, self.v10_cfg, captured, SECONDS)
        row = super().step(frame, captured, clock)
        if row.get("label_species") and row.get("eligible"):
            row["target_species"] = row["label_species"]
        if (row.get("eligible") and row.get("focus_evidence") in ("visible", "label")
                and row.get("facing") is None and row.get("phase") == "combat"
                and not row.get("travel") and not row.get("supply")):
            facing = self.cast_pose.read(frame, row["position"])
            if facing in ("left", "right") and facing == row["side"]:
                row.update(facing=facing, cast_pose=True)
        return row


class LabelExecutor(RepeatExecutor):
    def __init__(self, *args, strikes, **kwargs):
        super().__init__(*args, **kwargs)
        self.strikes = strikes
        self.last_cast = None

    def apply(self, row, at, hp):
        if self.last_cast is not None:
            row["cast_due_ms"] = round((self.last_cast+self.repeat_sec-self.clock())*1000)
        prior_turn = self.turn_done
        result = super().apply(row, at, hp)
        if result == "attack" and self.last_press is not None:
            # The skill cooldown also spans kills and changes of target.
            if self.last_cast is not None:
                row["cast_gap_ms"] = round((self.last_press-self.last_cast)*1000)
            self.last_cast = self.last_press
            self.ready = self.last_press + self.repeat_sec
        if result == "aligned":
            # No turn key was sent. Keep any earlier physical turn barrier.
            self.turn_done = prior_turn
        if result == "attack" and row.get("repeat_sec") and self.last_press is not None:
            x = row["world_x"] + row["target_dx"]
            self.strikes.put(Cast(row["target_species"], x, row["world_feet"], self.last_press,
                                  row["side"], row.get("bar_fraction") or 1.))
            row["focus_world_x"] = x
        return result


def variant():
    strikes = SimpleQueue()
    return partial(LabelPlatform, strikes=strikes), partial(LabelExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__)
