"""Follow a real strike through hit effects using current monster UI observations."""
from dataclasses import dataclass

from src.decision.v124 import FocusPolicy, Strike
from src.vision.combat_bars import find_bars


@dataclass
class Cast(Strike):
    side: str
    before: float


class LabelPolicy(FocusPolicy):
    def __init__(self, *args, labels, similarity, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels, self.similarity = labels, similarity

    def step(self, frame, stream):
        choice = super().step(frame, stream)
        # On first acquisition the monster may already be wounded. Record
        # its current level so a lingering label cannot mimic a new hit.
        if choice["eligible"] and choice.get("bar_fraction") is None:
            ref = frame["reference"]
            x = ref["x"] + choice["target_dx"]
            bars = find_bars(self.image, ref["feet"], self.bars)
            nearest = min(bars, key=lambda b: abs(b[0]-x), default=None)
            if nearest and abs(nearest[0]-x) <= self.cfg.step_px:
                choice["bar_fraction"] = nearest[1]
        return choice

    def _choose(self, frame, stream, points, evidence, bar):
        choice = super()._choose(frame, stream, points, evidence, bar)
        cast = self.focus
        if not cast or evidence != "bar" or choice["reason"] != "await_target":
            return choice
        # The old bar can survive the first frame of a killing blow. Require
        # a new, nonempty health level and matching text in this very frame.
        x, hp = bar
        if (cast.before-hp)*self.bars["width"] <= self.bars["size_slop"]:
            return choice
        ref = frame["reference"]
        dx = x-ref["x"]
        if not self.cfg.deadzone < abs(dx) <= self.cfg.reach-self.cfg.deadzone:
            return choice
        if ("left" if dx < 0 else "right") != cast.side:
            return choice
        label = self.labels.get(cast.species)
        if label is None:
            return choice
        score = label.score(self.image, x, ref["feet"])
        choice["label_score"] = round(score, 3)
        if score >= self.similarity:
            # Only permit a follow-up via the existing repeat executor. Never
            # initiate a turn, movement or a new engagement from a label.
            choice.update(reason="label_followup", focus_evidence="label", eligible=True,
                          side=cast.side, target_dx=dx, label_species=cast.species)
        return choice
