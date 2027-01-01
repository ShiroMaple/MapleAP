"""CN jump attacks. Each half of a combo needs an independent guarded frame."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class _Launch:
    height: str
    automatic: bool
    frame: int | None
    deadline: float
    start: float | None = None


class ClassicThrows:
    """Refine an approved direct attack or service an attended trigger.

    A proposal is never a jump. Only the actuator's actual receipt can arm the
    subsequent attack. The original frame's expiry also caps that authorization.
    """

    def __init__(self, profile, *, manual=False, stationary=False):
        controls = profile["classic_controls"]
        self.timing = controls["timing"]
        self.automatic = controls.get("jump_throw", False)
        self.manual, self.stationary = manual, stationary
        self.patrol = profile["classic_patrol"]
        self.combat = profile["classic_combat"]
        if self.automatic:
            self.rise = self.combat.get("jump_throw", {}).get("step_rise_px")
            if (type(self.rise) not in (int, float) or not isfinite(self.rise)
                    or not 0 < self.rise <= self.combat["layer_tolerance_px"]):
                raise ValueError("Invalid CN jump_throw.step_rise_px")
        self.last_cast = self.after_jump = float("-inf")
        self.cancel()

    def cancel(self):
        self.proposal = self.pending = self.trigger = self.deadline = None
        self.continuous = False
        self.anchor_y = None

    def _delay(self, mode):
        return self.timing[mode + "_delay_sec"]

    def _next_launch(self):
        if self.continuous and self.trigger == "low":
            interval = self.timing["manual_low_repeat_sec"] - self._delay("low")
        else:
            interval = self.timing["manual_repeat_sec"]
        return max(self.after_jump, self.last_cast + interval)

    def wake(self):
        """Wake for the next half of a combo without changing idle capture cadence."""
        if self.pending:
            return self.pending.start + self._delay(self.pending.height)
        if self.trigger:
            return self._next_launch()
        return None

    def _safe(self, point, bounds, fix, *, launching):
        if self.manual:
            return True
        # Partial localization can support a ground attack, never a jump.
        if point is None or not fix or fix.state != "confirmed":
            return False
        x, y = point.xy
        if bounds is None:
            # Unmarked stationary mode already checks the original map and
            # layer. Also require a stable marker before initiating a jump.
            old, self.anchor_y = self.anchor_y, y
            return self.stationary and (not launching or (
                old is not None and abs(old - y) <= self.patrol["start_y_tolerance_px"]))
        margin = self.patrol["turn_margin_px"]
        return (bounds.patrol_left + margin < x < bounds.patrol_right - margin
                and (not launching or abs(y - bounds.y) <= self.patrol["start_y_tolerance_px"]))

    @staticmethod
    def _describe(row, launch, phase):
        row.update(throw_mode="high" if launch.height == "high" else "normal",
                   throw_owner="auto" if launch.automatic else "manual",
                   throw_frame=launch.frame, throw_phase=phase)

    def _launch(self, at, height, row, *, automatic):
        self.deadline = at + self.timing["stale_frame_sec"]
        self.proposal = _Launch(height, automatic, row.get("frame"), self.deadline)
        self._describe(row, self.proposal, "jump")
        return "jump_" + height, "target_attack" if automatic else "manual_jump"

    def before(self, at, trigger, point, bounds, fix, row, buff_due):
        """Arbitrate a started jump or a held trigger before autonomous actions."""
        self.deadline = self.proposal = None
        if trigger != self.trigger:
            self.continuous = False
        self.trigger = trigger
        if self.pending:
            launch = self.pending
            if at >= launch.deadline or not self._safe(point, bounds, fix, launching=False):
                self._describe(row, launch, "cancel")
                self.cancel()
                return "wait", "macro_expired"
            if at < launch.start + self._delay(launch.height):
                self._describe(row, launch, "delay")
                return "wait", "attack_cooldown" if launch.automatic else "manual_jump_delay"
            self._describe(row, launch, "attack")
            self.deadline = launch.deadline
            self.pending = None
            return "attack", "target_attack" if launch.automatic else "manual_jump_attack"
        if trigger in ("low", "high"):
            if not self._safe(point, bounds, fix, launching=True):
                return "wait", "position_recovery"
            if at < max(self._next_launch(), buff_due):
                return "wait", "attack_cooldown"
            return self._launch(at, trigger, row, automatic=False)
        return None

    def refine(self, action, reason, at, point, bounds, fix, row, buff_due):
        if not self.automatic or action != "attack" or reason != "target_attack":
            return action, reason
        target = row.get("target")
        if not target or target.get("predicted") or not self._safe(point, bounds, fix, launching=True):
            return action, reason
        if at < max(self.after_jump, buff_due, self.last_cast + self.combat["attack_interval_sec"]):
            return "wait", "attack_cooldown"
        # The CN planner uses the mob's feet relative to the player's feet.
        # A tall sprite with feet on the same level must not cause a high jump.
        height = "high" if target["dy"] <= -self.rise else "low"
        return self._launch(at, height, row, automatic=True)

    def feedback(self, sent, at):
        token = sent.removeprefix("dry_")
        if self.proposal and token == "jump_" + self.proposal.height:
            self.pending = replace(self.proposal, start=at)
            self.continuous = self.trigger == self.proposal.height == "low"
            self.after_jump = at + self.timing["attack_cooldown_sec"]
        elif token == "attack":
            self.last_cast = at
        elif token != "wait" or self.proposal:
            self.cancel()
        self.proposal = None
