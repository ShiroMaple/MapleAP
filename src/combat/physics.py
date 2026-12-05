"""
Physics-aware motion primitives & dynamic kinematics solver for MapleStory.

Empirically calibrated on MSCW 2D platforming physics:
- Discrete game tick quantization (~16.7-33ms poll interval) yields ~1.40 minimap px step plateaus.
- Ground walking speed: ~14.0 minimap px/s (~71.4 ms/px).
- Jump apex: ~400 ms after jump trigger; flat-ground total airtime: ~740 ms.
- Reliable horizontal takeoff requires pre_run >= 35 ms (avoids 0ms frame race);
  turning around before jumping adds ~30 ms (`turnaround_delay_ms`).
- Mid-air opposite-direction braking (`air_mode="brake"`) cleanly covers the
  [2.7, 6.6] minimap px span between pure air-nudge (~1.4 px) and coast jump (~7.0 px).
"""

from __future__ import annotations
from dataclasses import dataclass
import logging
import time
from typing import Callable, Optional

from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput
from src.input.humanizer import Humanizer

logger = logging.getLogger("MSAP.Combat.Physics")

try:
    from src.input.windows import precise_sleep
except ImportError:
    def precise_sleep(seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


@dataclass(frozen=True)
class JumpPlan:
    """Parameterized jump execution plan produced by the kinematics solver."""

    direction: Optional[str]
    pre_run_ms: float
    air_mode: str          # "vertical" | "air_only" | "coast" | "forward" | "brake"
    air_delay_ms: float
    air_hold_ms: float
    predicted_dx: float
    regime: str


class PhysicsController:
    """
    Executes foundational parameterized key-combo primitives and computes dynamic
    timing from active Profile physics constants (`physics.*`).
    """

    VALID_AIR_MODES = frozenset({"vertical", "air_only", "coast", "forward", "brake"})

    def __init__(self, input_ctrl: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_ctrl
        self.facing: Optional[str] = None

    @staticmethod
    def _key(name: str, default: str) -> str:
        return str(config.get(f"keybindings.{name}", default))

    @staticmethod
    def _param(name: str, default: float) -> float:
        return float(config.get(f"physics.{name}", default))

    @staticmethod
    def get_kinematic_scales() -> tuple[float, float]:
        """
        Compute live `(speed_scale, jump_scale)` ratios relative to the 100% baseline.

        Empirical constants in profile configs correspond to 100% Speed / 100% Jump.
        Active buffs + base stats scale effective kinematics dynamically at runtime.
        """
        eff_speed_pct, eff_jump_pct = context.get_effective_stats()
        speed_exp = float(config.get("physics.speed_scale_exponent", 1.0))
        jump_exp = float(config.get("physics.jump_scale_exponent", 1.0))
        speed_scale = max(0.25, (eff_speed_pct / 100.0) ** speed_exp)
        jump_scale = max(0.25, (eff_jump_pct / 100.0) ** jump_exp)
        return speed_scale, jump_scale

    def effective_walk_speed_px_per_sec(self) -> float:
        """Return effective ground walk speed (minimap px/s) scaled by live Speed%."""
        base_speed = max(1.0, self._param("walk_speed_minimap_px_per_sec", 14.0))
        speed_scale, _ = self.get_kinematic_scales()
        return max(1.0, base_speed * speed_scale)

    def effective_jump_apex_ms(self) -> float:
        """Return effective jump apex timing (ms) scaled linearly by Jump%."""
        _, jump_scale = self.get_kinematic_scales()
        return max(60.0, self._param("jump_apex_ms", 400.0) * jump_scale)

    def effective_jump_airtime_ms(self) -> float:
        """Return effective flat-ground jump airtime (ms) scaled linearly by Jump%."""
        _, jump_scale = self.get_kinematic_scales()
        return max(120.0, self._param("jump_total_airtime_ms", 740.0) * jump_scale)

    def effective_jump_height_scale(self) -> float:
        """Return peak jump height multiplier (~ jump_scale^2 under constant gravity)."""
        _, jump_scale = self.get_kinematic_scales()
        return jump_scale * jump_scale

    def effective_takeoff_base_dx(self) -> float:
        """Return effective base takeoff jump horizontal span (minimap px)."""
        speed_scale, jump_scale = self.get_kinematic_scales()
        return max(0.5, self._param("jump_takeoff_base_dx", 7.0) * speed_scale * jump_scale)

    def effective_kinematics_summary(self) -> dict[str, float]:
        """Return resolved effective kinematics parameters for UI display and diagnostics."""
        eff_speed_pct, eff_jump_pct = context.get_effective_stats()
        speed_scale, jump_scale = self.get_kinematic_scales()
        horiz_scale = speed_scale * jump_scale
        return {
            "effective_speed_pct": round(eff_speed_pct, 1),
            "effective_jump_pct": round(eff_jump_pct, 1),
            "speed_scale": round(speed_scale, 3),
            "jump_scale": round(jump_scale, 3),
            "walk_speed_px_s": round(self.effective_walk_speed_px_per_sec(), 2),
            "jump_apex_ms": round(self.effective_jump_apex_ms(), 1),
            "jump_airtime_ms": round(self.effective_jump_airtime_ms(), 1),
            "jump_height_scale": round(self.effective_jump_height_scale(), 3),
            "jump_takeoff_dx": round(self.effective_takeoff_base_dx(), 2),
            "jump_max_dx": round(
                (
                    self._param("jump_takeoff_base_dx", 7.0)
                    + self._param("jump_max_pre_run_bonus_dx", 1.4)
                    + self._param("jump_air_boost_max_dx", 1.4)
                )
                * horiz_scale,
                2,
            ),
        }

    @staticmethod
    def _wait_ms(ms: float, jitter_ms: float = 3.5) -> None:
        if ms <= 0:
            return
        sec = Humanizer.get_precise_duration(ms / 1000.0, jitter_ms / 1000.0)
        precise_sleep(sec)

    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    @staticmethod
    def _opposite(direction: str) -> str:
        return "left" if direction == "right" else "right"

    def release_movement_keys(self) -> None:
        """Ensure all directional and jump keys are released safely."""
        for name in ("left", "right", "up", "down", "jump"):
            default = "alt" if name == "jump" else name
            self.input_ctrl.key_up(self._key(name, default))

    def micro_step(self, direction: str, duration_ms: Optional[float] = None) -> None:
        """Short precision step to fine-tune alignment near ropes or ledge edges."""
        ms = duration_ms if duration_ms is not None else self._param("micro_step_ms", 55.0)
        key = self._key(direction, direction)
        self.input_ctrl.key_down(key)
        try:
            self._wait_ms(ms, jitter_ms=3.0)
        finally:
            self.input_ctrl.key_up(key)
        self.facing = direction

    def walk(self, direction: str, duration_ms: float, release_after: bool = True) -> None:
        """Hold horizontal movement key for a specified duration in milliseconds."""
        if duration_ms <= 0:
            return
        key = self._key(direction, direction)
        self.input_ctrl.key_down(key)
        try:
            self._wait_ms(duration_ms, jitter_ms=5.0)
        finally:
            if release_after:
                self.input_ctrl.key_up(key)
        self.facing = direction

    def walk_distance(self, direction: str, distance_minimap_px: float) -> float:
        """
        Walk a target distance in minimap pixels computed dynamically from effective walk speed.
        Returns planned duration in milliseconds.
        """
        speed = self.effective_walk_speed_px_per_sec()
        duration_ms = (abs(distance_minimap_px) / speed) * 1000.0
        self.walk(direction, duration_ms, release_after=True)
        return duration_ms

    def solve_jump_params(
        self,
        target_dx_minimap: float,
        is_same_facing: Optional[bool] = None,
        allow_approach_run: bool = False,
    ) -> JumpPlan:
        """
        Dynamically solve key-combo timings for a desired signed minimap horizontal jump span.

        Uses active profile physical parameters (`physics.*`) rather than rigid hardcoded
        macros, and inserts turnaround compensation when changing character facing.
        """
        dist = abs(target_dx_minimap)
        direction: Optional[str] = "right" if target_dx_minimap >= 0 else "left"

        if is_same_facing is None:
            same_facing = True if (self.facing is None or self.facing == direction) else False
        else:
            same_facing = is_same_facing

        turn_comp = 0.0 if same_facing else self._param("turnaround_delay_ms", 30.0)

        speed_scale, jump_scale = self.get_kinematic_scales()
        horiz_jump_scale = speed_scale * jump_scale

        min_pre_run = self._param("min_takeoff_pre_run_ms", 35.0)
        full_pre_run = self._param("full_run_pre_run_ms", 150.0)
        walk_speed = self.effective_walk_speed_px_per_sec()

        base_dx = self._param("jump_takeoff_base_dx", 7.0) * horiz_jump_scale
        run_bonus_dx = self._param("jump_max_pre_run_bonus_dx", 1.4) * horiz_jump_scale
        boost_max_dx = self._param("jump_air_boost_max_dx", 1.4) * horiz_jump_scale
        boost_window = self._param("jump_air_boost_window_ms", 400.0) * jump_scale
        brake_max_dx = self._param("jump_air_brake_max_dx", 2.9) * horiz_jump_scale
        brake_delay = self._param("jump_air_brake_delay_ms", 25.0)
        brake_window = self._param("jump_air_brake_window_ms", 320.0) * jump_scale
        nudge_dx = self._param("jump_air_nudge_dx", 1.4) * horiz_jump_scale
        nudge_delay = self._param("air_nudge_delay_ms", 60.0)
        nudge_hold = self._param("air_nudge_hold_ms", 380.0) * jump_scale

        # Regime 0: Pure vertical hop (no meaningful horizontal target)
        if dist <= 0.4:
            return JumpPlan(
                direction=None,
                pre_run_ms=0.0,
                air_mode="vertical",
                air_delay_ms=0.0,
                air_hold_ms=0.0,
                predicted_dx=0.0,
                regime="vertical",
            )

        min_brake_dx = max(nudge_dx + 0.5, base_dx - brake_max_dx)
        nudge_brake_split = (nudge_dx + min_brake_dx) * 0.5

        # Regime 1: Air-only nudge (jump straight up, tap direction mid-air)
        if dist <= nudge_brake_split:
            frac = self._clamp(dist / max(0.1, nudge_dx), 0.35, 1.0)
            return JumpPlan(
                direction=direction,
                pre_run_ms=0.0,
                air_mode="air_only",
                air_delay_ms=nudge_delay,
                air_hold_ms=round(frac * nudge_hold, 1),
                predicted_dx=round(frac * nudge_dx, 2),
                regime="air_nudge",
            )

        # Regime 2: Pre-run takeoff + mid-air opposite brake (covers ~2.7 - 6.6 px gap)
        if dist < base_dx - 0.35:
            needed_brake = self._clamp(base_dx - dist, 0.0, brake_max_dx)
            hold_ms = (needed_brake / max(0.1, brake_max_dx)) * brake_window
            predicted = base_dx - (hold_ms / max(1.0, brake_window)) * brake_max_dx
            return JumpPlan(
                direction=direction,
                pre_run_ms=round(min_pre_run + turn_comp, 1),
                air_mode="brake",
                air_delay_ms=brake_delay,
                air_hold_ms=round(hold_ms, 1),
                predicted_dx=round(predicted, 2),
                regime="air_brake",
            )

        # Regime 3: Minimal reliable takeoff + instant release coast (~7.0 px)
        if dist <= base_dx + 0.35:
            return JumpPlan(
                direction=direction,
                pre_run_ms=round(min_pre_run + turn_comp, 1),
                air_mode="coast",
                air_delay_ms=0.0,
                air_hold_ms=0.0,
                predicted_dx=round(base_dx, 2),
                regime="coast",
            )

        # Regime 4: Variable ground pre-run scaling + release coast (~7.4 - 8.4 px)
        max_coast_dx = base_dx + run_bonus_dx
        if dist <= max_coast_dx:
            frac = self._clamp((dist - base_dx) / max(0.1, run_bonus_dx), 0.0, 1.0)
            run_ms = min_pre_run + frac * (full_pre_run - min_pre_run)
            return JumpPlan(
                direction=direction,
                pre_run_ms=round(run_ms + turn_comp, 1),
                air_mode="coast",
                air_delay_ms=0.0,
                air_hold_ms=0.0,
                predicted_dx=round(dist, 2),
                regime="run_coast",
            )

        # Regime 5: Full run-up + sustained forward air boost (+ optional approach run)
        max_leap_dx = max_coast_dx + boost_max_dx
        boost_needed = self._clamp(dist - max_coast_dx, 0.0, boost_max_dx)
        air_hold_ms = (boost_needed / max(0.1, boost_max_dx)) * boost_window

        extra_run_ms = 0.0
        predicted = max_coast_dx + boost_needed
        if allow_approach_run and dist > max_leap_dx:
            excess_dx = dist - max_leap_dx
            extra_run_ms = (excess_dx / walk_speed) * 1000.0
            predicted = dist

        return JumpPlan(
            direction=direction,
            pre_run_ms=round(full_pre_run + extra_run_ms + turn_comp, 1),
            air_mode="forward",
            air_delay_ms=0.0,
            air_hold_ms=round(air_hold_ms, 1),
            predicted_dx=round(predicted, 2),
            regime="run_boost",
        )

    def execute_plan(self, plan: JumpPlan, hold_up: bool = False) -> bool:
        """Execute a solved `JumpPlan`."""
        return self.jump_combo(
            direction=plan.direction,
            pre_run_ms=plan.pre_run_ms,
            air_mode=plan.air_mode,
            air_delay_ms=plan.air_delay_ms,
            air_hold_ms=plan.air_hold_ms,
            hold_up=hold_up,
        )

    def jump_combo(
        self,
        direction: Optional[str] = None,
        pre_run_ms: float = 0.0,
        air_mode: str = "coast",
        air_delay_ms: float = 0.0,
        air_hold_ms: float = 0.0,
        hold_up: bool = False,
        jump_hold_ms: Optional[float] = None,
        up_hold_ms: Optional[float] = None,
        y_sampler: Optional[Callable[[], Optional[float]]] = None,
    ) -> bool:
        """
        Foundational parameterized jump key-combo primitive.

        Modes:
        - "vertical": trigger jump straight up cleanly (ignores direction).
        - "air_only": jump first, wait `air_delay_ms`, then press `direction` for `air_hold_ms`.
        - "coast":    hold `direction` for `pre_run_ms`, trigger jump, release `direction`.
        - "forward":  hold `direction` for `pre_run_ms`, trigger jump, keep `direction` for `air_hold_ms`.
        - "brake":    hold `direction` for `pre_run_ms`, trigger jump, release `direction`,
                      wait `air_delay_ms`, then hold opposite key for `air_hold_ms`.

        When `hold_up=True` and `y_sampler` is provided, confirms rope grab without false
        positives caused by the normal jump parabola. Returns True if grabbed (or when not climbing).
        """
        if air_mode not in self.VALID_AIR_MODES:
            raise ValueError(f"Unsupported air_mode '{air_mode}'. Expected one of {sorted(self.VALID_AIR_MODES)}")
        if air_mode != "vertical" and direction not in ("left", "right"):
            raise ValueError(f"Direction ('left'|'right') required for air_mode='{air_mode}'")

        jump_key = self._key("jump", "alt")
        up_key = self._key("up", "up")
        dir_key = self._key(direction, direction) if direction else None
        opp_dir = self._opposite(direction) if direction else None
        opp_key = self._key(opp_dir, opp_dir) if opp_dir else None
        tap_ms = jump_hold_ms if jump_hold_ms is not None else self._param("jump_tap_ms", 52.0)

        start_y = y_sampler() if (hold_up and y_sampler is not None) else None
        dir_held = False
        opp_held = False
        up_held = False
        elapsed_since_jump_ms = 0.0
        grabbed = False

        try:
            if air_mode in ("coast", "forward", "brake") and dir_key:
                self.input_ctrl.key_down(dir_key)
                dir_held = True
                if pre_run_ms > 0:
                    self._wait_ms(pre_run_ms, jitter_ms=4.0)

            self.input_ctrl.key_down(jump_key)
            try:
                self._wait_ms(tap_ms, jitter_ms=3.0)
            finally:
                self.input_ctrl.key_up(jump_key)
            elapsed_since_jump_ms += tap_ms

            if hold_up:
                self.input_ctrl.key_down(up_key)
                up_held = True

            if air_mode == "coast":
                if dir_held and dir_key:
                    self.input_ctrl.key_up(dir_key)
                    dir_held = False
            elif air_mode == "forward":
                if air_hold_ms > 0:
                    self._wait_ms(air_hold_ms, jitter_ms=5.0)
                    elapsed_since_jump_ms += air_hold_ms
                if dir_held and dir_key:
                    self.input_ctrl.key_up(dir_key)
                    dir_held = False
            elif air_mode == "brake":
                if dir_held and dir_key:
                    self.input_ctrl.key_up(dir_key)
                    dir_held = False
                if air_delay_ms > 0:
                    self._wait_ms(air_delay_ms, jitter_ms=3.0)
                    elapsed_since_jump_ms += air_delay_ms
                if air_hold_ms > 0 and opp_key:
                    self.input_ctrl.key_down(opp_key)
                    opp_held = True
                    self._wait_ms(air_hold_ms, jitter_ms=5.0)
                    elapsed_since_jump_ms += air_hold_ms
                    self.input_ctrl.key_up(opp_key)
                    opp_held = False
            elif air_mode == "air_only" and dir_key:
                if air_delay_ms > 0:
                    self._wait_ms(air_delay_ms, jitter_ms=3.0)
                    elapsed_since_jump_ms += air_delay_ms
                self.input_ctrl.key_down(dir_key)
                dir_held = True
                if air_hold_ms > 0:
                    self._wait_ms(air_hold_ms, jitter_ms=5.0)
                    elapsed_since_jump_ms += air_hold_ms
                self.input_ctrl.key_up(dir_key)
                dir_held = False

            if hold_up:
                target_up_ms = up_hold_ms if up_hold_ms is not None else self._param("rope_grab_up_hold_ms", 850.0)
                grabbed = self._monitor_rope_climb(
                    elapsed_ms=elapsed_since_jump_ms,
                    hold_ms=target_up_ms,
                    start_y=start_y,
                    y_sampler=y_sampler,
                )
        finally:
            if opp_held and opp_key:
                self.input_ctrl.key_up(opp_key)
            if dir_held and dir_key:
                self.input_ctrl.key_up(dir_key)
            if up_held:
                self.input_ctrl.key_up(up_key)

        if direction in ("left", "right"):
            self.facing = opp_dir if (air_mode == "brake" and air_hold_ms > 0) else direction

        if hold_up and y_sampler is not None:
            return grabbed
        return True

    def _monitor_rope_climb(
        self,
        elapsed_ms: float,
        hold_ms: float,
        start_y: Optional[float],
        y_sampler: Optional[Callable[[], Optional[float]]],
    ) -> bool:
        """
        Poll `y_sampler` while UP is held to verify genuine rope/ladder attachment.
        Evaluates upward climb strictly after normal jump apex (~450ms) or final airtime.
        """
        airtime_ms = self.effective_jump_airtime_ms()
        apex_gate_ms = max(450.0, self.effective_jump_apex_ms() + 50.0)
        poll_step_ms = 35.0
        prev_y = start_y
        consecutive_climb_ticks = 0

        while elapsed_ms < hold_ms:
            precise_sleep(poll_step_ms / 1000.0)
            elapsed_ms += poll_step_ms
            if y_sampler is None or start_y is None:
                continue

            cur_y = y_sampler()
            if cur_y is None:
                continue

            if elapsed_ms >= apex_gate_ms:
                if prev_y is not None and (prev_y - cur_y) >= 0.4:
                    consecutive_climb_ticks += 1
                elif (start_y - cur_y) <= 1.5:
                    consecutive_climb_ticks = 0

                if consecutive_climb_ticks >= 3 and (start_y - cur_y) >= 4.0:
                    return True

            prev_y = cur_y

        if y_sampler is not None and start_y is not None:
            if elapsed_ms < airtime_ms:
                precise_sleep((airtime_ms - elapsed_ms) / 1000.0)
            end_y = y_sampler()
            if end_y is not None and (start_y - end_y) >= 2.5:
                return True
            return False

        return True

    def smart_jump(
        self,
        direction: str,
        target_dx_minimap: float,
        is_same_facing: Optional[bool] = None,
        allow_approach_run: bool = False,
    ) -> str:
        """Solve jump parameters dynamically for distance and execute the jump."""
        signed_dx = abs(target_dx_minimap) if direction == "right" else -abs(target_dx_minimap)
        plan = self.solve_jump_params(
            signed_dx,
            is_same_facing=is_same_facing,
            allow_approach_run=allow_approach_run,
        )
        self.execute_plan(plan)
        return plan.regime

    # ---- Compatibility wrappers backed by jump_combo ----

    def jump_vertical(self) -> None:
        """Jump straight up cleanly without horizontal velocity."""
        self.jump_combo(direction=None, air_mode="vertical")

    def air_nudge_jump(
        self,
        direction: str,
        air_delay_ms: Optional[float] = None,
        air_hold_ms: Optional[float] = None,
    ) -> None:
        """Precision jump (~1.4 minimap px): jump first, apply air direction afterward."""
        delay_ms = air_delay_ms if air_delay_ms is not None else self._param("air_nudge_delay_ms", 60.0)
        hold_ms = air_hold_ms if air_hold_ms is not None else self._param("air_nudge_hold_ms", 380.0)
        self.jump_combo(direction=direction, air_mode="air_only", air_delay_ms=delay_ms, air_hold_ms=hold_ms)

    def short_hop(
        self,
        direction: str,
        overlap_ms: Optional[float] = None,
    ) -> None:
        """Short directional hop (simultaneous press & release)."""
        hold_ms = overlap_ms if overlap_ms is not None else self._param("short_hop_overlap_ms", 45.0)
        self.jump_combo(direction=direction, pre_run_ms=0.0, air_mode="coast", jump_hold_ms=hold_ms)

    def directional_jump(
        self,
        direction: str,
        pre_run_ms: Optional[float] = None,
        air_hold_ms: Optional[float] = None,
    ) -> None:
        """Medium/Long directional jump with ground run-up and forward air sustain."""
        run_ms = pre_run_ms if pre_run_ms is not None else self._param("long_jump_pre_run_ms", 150.0)
        hold_ms = air_hold_ms if air_hold_ms is not None else self._param("long_jump_air_hold_ms", 400.0)
        self.jump_combo(
            direction=direction,
            pre_run_ms=run_ms,
            air_mode="forward" if hold_ms > 0 else "coast",
            air_hold_ms=hold_ms,
        )

    def down_jump(self, pre_crouch_ms: Optional[float] = None) -> None:
        """
        Reliable drop-through platform jump.
        Holds down key long enough for the game engine to register crouch state before jumping.
        """
        down_key = self._key("down", "down")
        jump_key = self._key("jump", "alt")

        crouch_ms = pre_crouch_ms if pre_crouch_ms is not None else self._param("down_jump_crouch_ms", 65.0)
        jump_tap = self._param("jump_tap_ms", 52.0)

        for k_name in ("left", "right"):
            self.input_ctrl.key_up(self._key(k_name, k_name))

        self.input_ctrl.key_down(down_key)
        try:
            self._wait_ms(crouch_ms, jitter_ms=4.0)
            self.input_ctrl.key_down(jump_key)
            try:
                self._wait_ms(jump_tap, jitter_ms=3.0)
            finally:
                self.input_ctrl.key_up(jump_key)
            self._wait_ms(35.0, jitter_ms=3.0)
        finally:
            self.input_ctrl.key_up(down_key)

    def jump_grab_rope(
        self,
        direction: Optional[str] = None,
        air_drift_ms: float = 0.0,
        up_hold_ms: Optional[float] = None,
        y_sampler: Optional[Callable[[], Optional[float]]] = None,
        pre_run_ms: float = 0.0,
    ) -> bool:
        """
        Execute an airborne rope/ladder grab combo with false-positive-proof verification.
        """
        if direction and air_drift_ms > 0:
            mode = "forward" if pre_run_ms > 0 else "air_only"
            return self.jump_combo(
                direction=direction,
                pre_run_ms=pre_run_ms,
                air_mode=mode,
                air_delay_ms=15.0 if mode == "air_only" else 0.0,
                air_hold_ms=air_drift_ms,
                hold_up=True,
                up_hold_ms=up_hold_ms,
                y_sampler=y_sampler,
            )

        return self.jump_combo(
            direction=None,
            air_mode="vertical",
            hold_up=True,
            up_hold_ms=up_hold_ms,
            y_sampler=y_sampler,
        )
