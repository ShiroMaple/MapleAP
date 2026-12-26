"""
Base classes for character job abilities, movements, and buff rotations.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import time
from typing import AbstractSet, Dict, List, Optional, Tuple, Type
from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput


@dataclass(frozen=True)
class JobFeatureSpec:
    """Declarative metadata for a job-specific toggleable combat feature."""

    key: str
    label_i18n: str
    default_enabled: bool = True
    command_name: Optional[str] = None
    tooltip_i18n: str = ""


@dataclass(frozen=True)
class BuffSpec:
    """Declarative metadata for a job buff affecting combat kinematics/timing."""

    key: str
    label_i18n: str
    keybinding_path: str
    fallback_key: str
    interval_seconds: float = 180.0
    duration_seconds: float = 200.0
    speed_bonus: float = 0.0
    jump_bonus: float = 0.0


class Command(ABC):
    """Abstract base command for in-game skills and movements."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller

    @abstractmethod
    def execute(self) -> None:
        pass


from src.combat.physics import PhysicsController, precise_sleep


class Move(Command):
    """Closed-loop horizontal, platform-jump, drop, and rope-climbing navigator."""

    def __init__(
        self,
        target_x: float,
        target_y: float,
        input_controller: Optional[BaseInput] = None,
        physics: Optional[PhysicsController] = None,
    ) -> None:
        super().__init__(input_controller)
        self.target_x = float(target_x)
        self.target_y = float(target_y)
        self.physics = physics or (PhysicsController(input_controller) if input_controller else None)

    def _sync_facing_from_context(self) -> None:
        if self.physics and self.physics.facing is None and context.facing_direction in ("left", "right"):
            self.physics.facing = context.facing_direction

    def _sync_facing_to_context(self) -> None:
        if self.physics and self.physics.facing in ("left", "right"):
            context.set_facing(self.physics.facing)

    @staticmethod
    def _find_climb_rope(curr_x: float, curr_y: float, target_x: float, target_y: float):
        reach_tol = float(config.get("navigation.rope_reach_tolerance", 12.0))
        if context.routine is not None and hasattr(context.routine, "find_best_rope"):
            return context.routine.find_best_rope(
                curr_x, curr_y, target_y, target_x=target_x, reach_tolerance=reach_tol
            )
        candidates = [
            r for r in getattr(context, "ropes", [])
            if r.spans_vertical_move(curr_y, target_y, reach_tolerance=reach_tol)
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda r: abs(r.x - curr_x) + 0.35 * abs(target_x - r.x))

    def _align_x(self, dest_x: float, tol: float, max_steps: int = 4) -> float:
        """Bounded closed-loop horizontal approach / micro-step alignment."""
        if not self.physics:
            return context.player_pos[0]

        speed = self.physics.effective_walk_speed_px_per_sec()
        for _ in range(max_steps):
            if getattr(context, "is_paused", False):
                break
            cur_x, _ = context.player_pos
            rem_dx = dest_x - cur_x
            if abs(rem_dx) <= tol:
                return cur_x

            direction = "right" if rem_dx > 0 else "left"
            if abs(rem_dx) <= 1.8:
                self.physics.micro_step(direction)
            else:
                duration_ms = min(420.0, (abs(rem_dx) / speed) * 1000.0)
                self.physics.walk(direction, duration_ms, release_after=True)

            precise_sleep(0.03)
            new_x, _ = context.player_pos
            if abs(new_x - cur_x) < 0.05:
                return new_x
        return context.player_pos[0]

    def _climb_rope(self, rope, align_tol: float) -> bool:
        """Align horizontally to `rope.x`, jump-grab, and climb closed-loop until target Y."""
        if not self.physics or not self.input_ctrl:
            return False

        cur_x = self._align_x(rope.x, tol=align_tol, max_steps=4)
        rem_dx = rope.x - cur_x
        if abs(rem_dx) > max(align_tol * 3.0, 3.0):
            return False

        if rope.require_jump:
            drift_dir = ("right" if rem_dx > 0 else "left") if abs(rem_dx) > align_tol else None
            drift_ms = 65.0 if drift_dir else 0.0
            grabbed = self.physics.jump_grab_rope(
                direction=drift_dir,
                air_drift_ms=drift_ms,
                y_sampler=lambda: context.player_pos[1],
            )
            if not grabbed:
                # Slope or tick offset fallback: gently nudge toward rope before next cycle
                if abs(rem_dx) > 0.2:
                    self.physics.micro_step("right" if rem_dx > 0 else "left")
                return False

        # Continue climbing upward until target_y or top of rope
        up_key = str(config.get("keybindings.up", "up"))
        goal_y = max(self.target_y, rope.y_top)
        climb_start = time.time()
        last_y = context.player_pos[1]
        stagnant_since = climb_start

        if context.player_pos[1] > goal_y + 1.0:
            self.input_ctrl.key_down(up_key)
            try:
                while (time.time() - climb_start) < 2.5:
                    if getattr(context, "is_paused", False):
                        break
                    precise_sleep(0.035)
                    cur_y = context.player_pos[1]
                    if cur_y <= goal_y + 1.0:
                        break
                    if abs(last_y - cur_y) >= 0.25:
                        last_y = cur_y
                        stagnant_since = time.time()
                    elif (time.time() - stagnant_since) >= 0.30:
                        break
            finally:
                self.input_ctrl.key_up(up_key)
        return True

    def execute(self, *, walk_budget_ms: float | None = None) -> None:
        if not self.input_ctrl or not self.physics:
            return

        self._sync_facing_from_context()
        curr_x, curr_y = context.player_pos
        dx = self.target_x - curr_x
        dy = self.target_y - curr_y

        tol = float(config.get("navigation.move_tolerance", 3.5))
        align_tol = float(config.get("physics.micro_step_tolerance_px", 0.8))
        v_tol = tol * 1.5
        single_platform_mode = bool(config.get("navigation.single_platform_mode", True))

        try:
            if walk_budget_ms is not None and single_platform_mode:
                # The trial samples the next frame between steps. Long legacy
                # alignment calls can outlast the observation they are acting on.
                if abs(dx) > tol:
                    direction = "right" if dx > 0 else "left"
                    duration_ms = abs(dx) / self.physics.effective_walk_speed_px_per_sec() * 1000.0
                    self.physics.walk(direction, min(walk_budget_ms, duration_ms), release_after=True)
                return

            # 1. Target is higher -> climb rope or ledge jump (blocked under strict single-platform mode)
            if dy < -v_tol:
                if single_platform_mode:
                    if abs(dx) > tol:
                        self._align_x(self.target_x, tol=max(align_tol, tol * 0.45), max_steps=3)
                    return

                rope = self._find_climb_rope(curr_x, curr_y, self.target_x, self.target_y)
                if rope is not None:
                    self._climb_rope(rope, align_tol=align_tol)
                    return

                # Ledge jump without rope (e.g. slight platform step)
                if abs(dx) <= tol:
                    self.physics.jump_vertical()
                else:
                    capped_dx = dx if abs(dx) <= 10.0 else (10.0 if dx > 0 else -10.0)
                    plan = self.physics.solve_jump_params(capped_dx, allow_approach_run=False)
                    self.physics.execute_plan(plan)
                return

            # 2. Target is lower -> align within overhead drop corridor and down-jump (blocked in single-platform mode)
            if dy > v_tol:
                if single_platform_mode:
                    if abs(dx) > tol:
                        self._align_x(self.target_x, tol=max(align_tol, tol * 0.45), max_steps=3)
                    return

                drop_corridor = max(tol * 2.5, 10.0)
                if abs(dx) > drop_corridor:
                    self._align_x(self.target_x, tol=tol, max_steps=3)
                else:
                    before_y = context.player_pos[1]
                    self.physics.down_jump()
                    precise_sleep(0.14)
                    # Verify Y drop; if blocked by slope/ledge lip, nudge horizontally toward target
                    if (context.player_pos[1] - before_y) < 1.5 and abs(dx) > align_tol:
                        self.physics.micro_step("right" if dx > 0 else "left")
                return

            # 3. Same vertical band -> walk only in single-platform mode or when horizontal jump disabled
            if abs(dx) > tol:
                base_dx = self.physics.effective_takeoff_base_dx()
                jump_thresh = max(tol * 1.7, base_dx - 1.2)
                use_jump = (not single_platform_mode) and bool(config.get("navigation.use_jump_for_horizontal", False))

                if use_jump and abs(dx) >= jump_thresh:
                    hop_dx = dx if abs(dx) <= 12.0 else (12.0 if dx > 0 else -12.0)
                    plan = self.physics.solve_jump_params(hop_dx, allow_approach_run=True)
                    before_x = curr_x
                    self.physics.execute_plan(plan)
                    precise_sleep(0.16)
                    after_x = context.player_pos[0]
                    # Closed-loop post-landing micro correction handles slopes & +/-1.4px tick quantization
                    if abs(after_x - before_x) >= 0.05:
                        rem_dx = self.target_x - after_x
                        if align_tol < abs(rem_dx) <= tol * 1.5:
                            self._align_x(self.target_x, tol=align_tol, max_steps=2)
                else:
                    self._align_x(self.target_x, tol=max(align_tol, tol * 0.45), max_steps=3)
        finally:
            self._sync_facing_to_context()


class Adjust(Command):
    """Fine-tuning micro-movement to land precisely on a platform or NPC."""

    def __init__(
        self,
        target_x: float,
        target_y: float,
        input_controller: Optional[BaseInput] = None,
        physics: Optional[PhysicsController] = None,
    ) -> None:
        super().__init__(input_controller)
        self.target_x = float(target_x)
        self.target_y = float(target_y)
        self.physics = physics or (PhysicsController(input_controller) if input_controller else None)

    def execute(self) -> None:
        if not self.input_ctrl or not self.physics:
            return

        if self.physics.facing is None and context.facing_direction in ("left", "right"):
            self.physics.facing = context.facing_direction

        curr_x, _ = context.player_pos
        dx = self.target_x - curr_x
        adj_tol = float(config.get("navigation.adjust_tolerance", 1.5))

        if abs(dx) > adj_tol:
            direction = "right" if dx > 0 else "left"
            self.physics.micro_step(direction)
            context.set_facing(self.physics.facing)


class Buff(Command):
    """Periodic buff management supporting both subclass hooks and declarative `BuffSpec`s."""

    BUFF_SPECS: Tuple[BuffSpec, ...] = ()

    def __init__(
        self,
        interval_seconds: float = 120.0,
        input_controller: Optional[BaseInput] = None,
        buff_specs: Optional[List[BuffSpec]] = None,
    ) -> None:
        super().__init__(input_controller)
        self.interval = interval_seconds
        self.last_cast = 0.0
        self.last_casts: Dict[str, float] = {}
        self.buff_specs: List[BuffSpec] = list(buff_specs) if buff_specs is not None else self.collect_buff_specs()

    @classmethod
    def collect_buff_specs(cls) -> List[BuffSpec]:
        """Collect `BUFF_SPECS` along the class MRO so 2nd/3rd job subclasses inherit parent buffs."""
        ordered: Dict[str, BuffSpec] = {}
        for base in reversed(cls.__mro__):
            for spec in getattr(base, "BUFF_SPECS", ()) or ():
                ordered[spec.key] = spec
        return list(ordered.values())

    def execute(
        self,
        skip_keys: Optional[AbstractSet[str]] = None,
        skip_hotkeys: Optional[AbstractSet[str]] = None,
    ) -> None:
        now = time.time()
        any_cast = False
        ignored_keys = {str(k).strip().lower() for k in (skip_keys or ())}
        ignored_hotkeys = {str(h).strip().lower() for h in (skip_hotkeys or ()) if h}

        for spec in self.buff_specs:
            if spec.key.strip().lower() in ignored_keys:
                continue
            key = str(config.get(spec.keybinding_path, spec.fallback_key) or "").strip()
            if key.lower() in ignored_hotkeys:
                continue
            last = self.last_casts.get(spec.key, 0.0)
            if now - last >= spec.interval_seconds:
                if self.input_ctrl and key:
                    self.input_ctrl.press(key)
                self.last_casts[spec.key] = now
                any_cast = True

        if now - self.last_cast >= self.interval:
            self.cast_buffs()
            self.last_cast = now
        elif any_cast:
            self.last_cast = now

    def cast_buffs(self) -> None:
        """Override in subclass to trigger custom buff hotkeys."""
        pass

    def get_active_stat_bonuses(
        self,
        now: Optional[float] = None,
        manual_overrides: Optional[Dict[str, bool]] = None,
    ) -> Tuple[float, float, List[str]]:
        """Sum `(speed_bonus, jump_bonus, active_keys)` for all currently active buffs."""
        cur = time.time() if now is None else now
        overrides = manual_overrides or {}
        speed_total = 0.0
        jump_total = 0.0
        active_names: List[str] = []

        for spec in self.buff_specs:
            last = self.last_casts.get(spec.key, 0.0)
            timer_active = last > 0.0 and (cur - last) < max(1.0, spec.duration_seconds)
            if timer_active or bool(overrides.get(spec.key, False)):
                speed_total += float(spec.speed_bonus)
                jump_total += float(spec.jump_bonus)
                active_names.append(spec.key)
        return speed_total, jump_total, active_names


class BaseJobDefinition:
    """
    Base class for job declarations supporting multi-advancement inheritance (1st -> 2nd -> 3rd job).
    Subclasses declare `JOB_FEATURES`, `BUFF_SPECS`, `DEFAULT_ATTACK_REACH`, `COMMANDS`, and
    strategy methods without duplicating parent job capabilities.
    """

    JOB_ID: str = ""
    DISPLAY_I18N: str = ""
    JOB_BRANCH: str = ""
    JOB_TIER: int = 0
    SORT_ORDER: int = 999
    IS_PLACEHOLDER: bool = False
    DEFAULT_ATTACK_REACH: Dict[str, float] = {
        "attack_reach_x": 135.0,
        "attack_reach_up": 90.0,
        "attack_reach_down": 55.0,
    }
    JOB_FEATURES: Tuple[JobFeatureSpec, ...] = ()
    BUFF_SPECS: Tuple[BuffSpec, ...] = ()
    COMMANDS: Dict[str, Type[Command]] = {}
    KEY_CONFIG_MAP: Dict[str, Tuple[str, str]] = {}

    @classmethod
    def is_placeholder(cls) -> bool:
        """True only when this concrete job class explicitly marks itself as an unverified skeleton."""
        return bool(cls.__dict__.get("IS_PLACEHOLDER", False))

    @classmethod
    def collect_features(cls) -> List[JobFeatureSpec]:
        ordered: Dict[str, JobFeatureSpec] = {}
        for base in reversed(cls.__mro__):
            for spec in getattr(base, "JOB_FEATURES", ()) or ():
                ordered[spec.key] = spec
        return list(ordered.values())

    @classmethod
    def collect_buff_specs(cls) -> List[BuffSpec]:
        ordered: Dict[str, BuffSpec] = {}
        for base in reversed(cls.__mro__):
            for spec in getattr(base, "BUFF_SPECS", ()) or ():
                ordered[spec.key] = spec
        return list(ordered.values())

    @classmethod
    def collect_commands(cls) -> Dict[str, Type[Command]]:
        merged: Dict[str, Type[Command]] = {}
        for base in reversed(cls.__mro__):
            cmds = getattr(base, "COMMANDS", None)
            if isinstance(cmds, dict):
                for name, cmd_cls in cmds.items():
                    merged[str(name).lower().strip().replace("_", "")] = cmd_cls
        return merged

    @classmethod
    def collect_key_map(cls) -> Dict[str, Tuple[str, str]]:
        merged: Dict[str, Tuple[str, str]] = {}
        for base in reversed(cls.__mro__):
            km = getattr(base, "KEY_CONFIG_MAP", None)
            if isinstance(km, dict):
                merged.update(km)
        return merged

    @classmethod
    def collect_default_attack_reach(cls) -> Dict[str, float]:
        merged: Dict[str, float] = {}
        for base in reversed(cls.__mro__):
            reach = getattr(base, "DEFAULT_ATTACK_REACH", None)
            if isinstance(reach, dict):
                for k, v in reach.items():
                    merged[k] = float(v)
        return merged

    @classmethod
    def resolve_attack_action(cls, feature_states: Dict[str, bool]) -> str:
        """Select primary attack command given current job feature states."""
        return "attack"
