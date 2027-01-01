"""Narrow, non-authorizing edits applied by the decision thread between frames."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LiveSettings:
    hp_pct: float
    mp_pct: float
    skip_aligned_turn: bool
    one_shot: bool
    stationary_return_priority_px: int | None = None

    def __post_init__(self):
        if any(type(v) not in (int, float) or not 0 <= v <= 100 for v in (self.hp_pct, self.mp_pct)):
            raise ValueError("Invalid potion threshold")
        if type(self.skip_aligned_turn) is not bool or type(self.one_shot) is not bool:
            raise ValueError("Expected boolean patrol options")
        px = self.stationary_return_priority_px
        if px is not None and (type(px) is not int or px <= 0):
            raise ValueError("Invalid stationary return priority")

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    def apply(self, pipeline, executor):
        battle = getattr(pipeline, "local_battle", None)
        pose_missing = getattr(executor, "pose_missing", False) is True
        if self.one_shot and not pose_missing and (battle is None or not battle.allow_prediction):
            raise ValueError("One-shot requires active prediction")
        # Keep the existing guard, including its low-HP stop and last-use timestamps.
        guard = pipeline.supply_guard
        if self.stationary_return_priority_px is not None:
            home = getattr(pipeline, "return_policy", None)
            if not home or not home.persistent:
                raise ValueError("A live distance edit requires an already enabled stationary return")
            home.set_priority_px(self.stationary_return_priority_px)
        guard.hp_heal_pct, guard.mp_heal_pct = self.hp_pct, self.mp_pct
        executor.skip_aligned_turn = self.skip_aligned_turn and not pose_missing
        if battle is not None:
            battle.one_shot = self.one_shot and not pose_missing
