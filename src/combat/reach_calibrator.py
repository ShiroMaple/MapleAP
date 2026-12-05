"""
Empirical in-game attack reach calibration helpers:
1. Instant boundary sampling against nearest detected mob (`sample_nearest_mob_reach`).
2. Active approach-and-attack empirical probe for horizontal reach (`auto_probe_reach_x`).
"""

from __future__ import annotations
from dataclasses import dataclass
import logging
import time
from typing import Callable, List, Optional, Tuple
import cv2
import numpy as np

from src.combat.loader import CommandBook, save_job_attack_reach
from src.combat.physics import PhysicsController
from src.core.config import config
from src.core.context import DetectionBox, context
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Combat.ReachCalibrator")


@dataclass(frozen=True)
class ReachSampleResult:
    """Outcome of a single boundary sample or active probe calibration."""

    success: bool
    axis: str
    measured_px: Optional[float] = None
    reason: str = ""
    probes_attempted: int = 0


def resolve_player_screen_anchor() -> Tuple[float, float]:
    """Return camera-estimated player screen position, falling back to configured screen ratio."""
    psx, psy = context.player_screen_pos
    if psx > 0.0 and psy > 0.0:
        return (float(psx), float(psy))
    screen_w = float(context.window_rect.get("width", 1280))
    screen_h = float(context.window_rect.get("height", 720))
    y_ratio = float(config.get("vision.camera.player_screen_y_ratio", 0.54))
    return (screen_w * 0.5, screen_h * y_ratio)


def compute_mob_edge_distances(mob: DetectionBox, anchor: Tuple[float, float]) -> Tuple[float, float, float]:
    """
    Compute horizontal edge gap (`dx_edge`), upward gap (`dy_up`), and downward gap (`dy_down`)
    between `anchor` and `mob.bbox` matching `DualModeNavigator._is_mob_in_reach` edge overlap geometry.
    """
    psx, psy = anchor
    x1, y1, x2, y2 = mob.bbox
    if x1 > psx:
        dx_edge = float(x1 - psx)
    elif x2 < psx:
        dx_edge = float(psx - x2)
    else:
        dx_edge = max(abs(float(mob.center[0] - psx)), 20.0)

    dy_up = float(max(0.0, psy - y2)) if y2 <= psy else float(max(0.0, psy - y1))
    dy_down = float(max(0.0, y1 - psy)) if y1 >= psy else float(max(0.0, y2 - psy))
    return dx_edge, dy_up, dy_down


def detect_attack_hit(
    pre_frame: Optional[np.ndarray],
    post_frames: List[np.ndarray],
    target_mob: DetectionBox,
    post_mobs: List[DetectionBox],
    player_anchor: Tuple[float, float],
    idle_roi_diff: float = 0.0,
) -> Tuple[bool, str]:
    """
    Detect whether an attack connected with `target_mob` using multi-signal verification
    independent of damage-number font/color skin:
      1. Target mob vanished (`kill` / displaced out of cluster)
      2. Nearest matching mob experienced significant outward knockback away from player
      3. Localized frame diff spike inside target mob + popup zone above idle jitter
    """
    psx, _ = player_anchor
    tx, ty = target_mob.center
    target_was_right = tx >= psx

    nearby_after = [
        m
        for m in post_mobs
        if abs(m.center[1] - ty) <= 65 and abs(m.center[0] - tx) <= 130
    ]
    if not nearby_after:
        return True, "mob_vanished"

    closest_after = min(nearby_after, key=lambda m: abs(m.center[0] - tx) + abs(m.center[1] - ty))
    dx_shift = closest_after.center[0] - tx
    if (target_was_right and dx_shift >= 12.0) or ((not target_was_right) and dx_shift <= -12.0):
        return True, "knockback"

    if pre_frame is not None and pre_frame.size > 0 and post_frames:
        h, w = pre_frame.shape[:2]
        x1, y1, x2, y2 = target_mob.bbox
        rx1 = max(0, x1 - 12)
        ry1 = max(0, y1 - 70)
        rx2 = min(w, x2 + 12)
        ry2 = min(h, y2 + 10)
        if rx2 > rx1 + 4 and ry2 > ry1 + 4:
            pre_roi = pre_frame[ry1:ry2, rx1:rx2]
            peak_diff = 0.0
            for pf in post_frames:
                if pf is None or pf.shape[:2] != pre_frame.shape[:2]:
                    continue
                diff = float(np.mean(cv2.absdiff(pre_roi, pf[ry1:ry2, rx1:rx2])))
                if diff > peak_diff:
                    peak_diff = diff
            threshold = max(10.0, idle_roi_diff * 2.2)
            if peak_diff >= threshold:
                return True, f"roi_spike:{peak_diff:.1f}"

    return False, "miss"


class AttackReachCalibrator:
    """Supports both instant boundary edge sampling and active walk-up trial probing."""

    def __init__(self, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self._sleep = sleep_fn

    @staticmethod
    def sample_nearest_mob_reach(
        axis: str,
        job_name: str,
        padding_px: float = 6.0,
        save: bool = True,
    ) -> ReachSampleResult:
        """
        Sample `x`, `up`, or `down` reach boundary from the closest matching detected mob.
        Intended to be clicked while the character is positioned at the edge where hits still connect.
        """
        mobs = list(context.detected_mobs)
        if not mobs:
            return ReachSampleResult(success=False, axis=axis, reason="no_mobs")

        anchor = resolve_player_screen_anchor()
        psx, psy = anchor
        reach_x = float(config.get("combat.attack_reach_x", 135.0))
        reach_up = float(config.get("combat.attack_reach_up", 90.0))
        reach_down = float(config.get("combat.attack_reach_down", 55.0))

        norm_axis = axis.lower().strip()
        if norm_axis == "x":
            same_level = [
                m for m in mobs if m.bbox[1] <= (psy + 24.0) and m.bbox[3] >= (psy - max(70.0, reach_up))
            ]
            pool = same_level or [m for m in mobs if abs(m.center[1] - psy) <= max(100.0, reach_up + 30.0)] or mobs
            target = min(pool, key=lambda m: (compute_mob_edge_distances(m, anchor)[0], abs(m.center[1] - psy)))
            edge_dx, _, _ = compute_mob_edge_distances(target, anchor)
            measured = round(max(25.0, edge_dx + padding_px), 1)
            if save:
                save_job_attack_reach(job_name, measured, reach_up, reach_down)
            return ReachSampleResult(success=True, axis="x", measured_px=measured, reason="sampled")

        if norm_axis == "up":
            above = [m for m in mobs if m.bbox[1] < psy]
            if not above:
                return ReachSampleResult(success=False, axis="up", reason="no_mob_above")
            target = min(above, key=lambda m: abs(m.center[0] - psx) + abs(psy - m.bbox[3]))
            _, dy_up, _ = compute_mob_edge_distances(target, anchor)
            measured = round(max(25.0, dy_up + padding_px), 1)
            if save:
                save_job_attack_reach(job_name, reach_x, measured, reach_down)
            return ReachSampleResult(success=True, axis="up", measured_px=measured, reason="sampled")

        if norm_axis == "down":
            below = [m for m in mobs if m.bbox[3] > psy]
            if not below:
                return ReachSampleResult(success=False, axis="down", reason="no_mob_below")
            target = min(below, key=lambda m: abs(m.center[0] - psx) + abs(m.bbox[1] - psy))
            _, _, dy_down = compute_mob_edge_distances(target, anchor)
            measured = round(max(25.0, dy_down + padding_px), 1)
            if save:
                save_job_attack_reach(job_name, reach_x, reach_up, measured)
            return ReachSampleResult(success=True, axis="down", measured_px=measured, reason="sampled")

        return ReachSampleResult(success=False, axis=norm_axis, reason="invalid_axis")

    def auto_probe_reach_x(
        self,
        job_name: str,
        input_ctrl: BaseInput,
        capturer=None,
        detector=None,
        minimap_tracker=None,
        command_book: Optional[CommandBook] = None,
        max_steps: int = 8,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> ReachSampleResult:
        """
        Walk incrementally toward nearest same-platform mob and fire standard attack probes until hit,
        recording the farthest confirmed hit distance into `attack_reach_x`.
        """
        if not context.detected_mobs:
            return ReachSampleResult(success=False, axis="x", reason="no_mobs")

        anchor = resolve_player_screen_anchor()
        psx, psy = anchor
        reach_up = float(config.get("combat.attack_reach_up", 90.0))
        reach_down = float(config.get("combat.attack_reach_down", 55.0))
        same_plat = [
            m
            for m in context.detected_mobs
            if m.bbox[1] <= (psy + 28.0) and m.bbox[3] >= (psy - max(80.0, reach_up))
        ] or [m for m in context.detected_mobs if abs(m.center[1] - psy) <= max(110.0, reach_up + reach_down)]
        if not same_plat:
            return ReachSampleResult(success=False, axis="x", reason="no_same_platform_mob")

        if capturer is not None:
            hwnd = capturer.window_handle or capturer.find_window()
            if hwnd:
                capturer.focus_window(hwnd)
                self._sleep(0.08)

        physics = PhysicsController(input_ctrl)
        attack_key = str(config.get("keybindings.attack", "ctrl"))
        cooldown = max(0.35, float(config.get("combat.attack_cooldown_sec", 0.45)))

        max_hit_dx: Optional[float] = None
        last_miss_dx: Optional[float] = None
        probes = 0

        try:
            for _ in range(max_steps):
                if abort_check and abort_check():
                    return ReachSampleResult(success=False, axis="x", reason="aborted", probes_attempted=probes)

                # Refresh perception if capturer provided and preview loop isn't pushing frames
                if capturer is not None and not context.is_capturing:
                    frame = capturer.grab()
                    if frame is not None and frame.size > 0:
                        context.update_frame(frame, context.window_rect)
                        if minimap_tracker is not None:
                            minimap_tracker.update(frame)
                        if detector is not None:
                            detector.detect(frame)

                anchor = resolve_player_screen_anchor()
                psx, psy = anchor
                candidates = [
                    m for m in context.detected_mobs if abs(m.center[1] - psy) <= max(110.0, reach_up + reach_down)
                ]
                if not candidates:
                    break

                target = min(candidates, key=lambda m: compute_mob_edge_distances(m, anchor)[0])
                edge_dx, _, _ = compute_mob_edge_distances(target, anchor)
                direction = "right" if target.center[0] >= psx else "left"

                # Face target before testing attack
                if context.facing_direction != direction:
                    input_ctrl.press(str(config.get(f"keybindings.{direction}", direction)), down_time=0.04)
                    context.set_facing(direction)
                    physics.facing = direction
                    self._sleep(0.06)

                # Sample idle frame baseline inside target ROI
                pre_frame = context.latest_frame.copy() if context.latest_frame is not None else None
                self._sleep(0.08)
                idle_frame = context.latest_frame.copy() if context.latest_frame is not None else None
                idle_diff = 0.0
                if pre_frame is not None and idle_frame is not None and pre_frame.shape == idle_frame.shape:
                    x1, y1, x2, y2 = target.bbox
                    rx1, ry1 = max(0, x1 - 12), max(0, y1 - 70)
                    rx2, ry2 = min(pre_frame.shape[1], x2 + 12), min(pre_frame.shape[0], y2 + 10)
                    if rx2 > rx1 + 4 and ry2 > ry1 + 4:
                        idle_diff = float(np.mean(cv2.absdiff(pre_frame[ry1:ry2, rx1:rx2], idle_frame[ry1:ry2, rx1:rx2])))

                probes += 1
                if command_book is not None:
                    if not command_book.execute("attack"):
                        input_ctrl.press(attack_key)
                else:
                    input_ctrl.press(attack_key)

                post_frames: List[np.ndarray] = []
                for _sample in range(4):
                    self._sleep(0.08)
                    if capturer is not None and not context.is_capturing:
                        pf = capturer.grab()
                        if pf is not None and pf.size > 0:
                            context.update_frame(pf, context.window_rect)
                            if detector is not None:
                                detector.detect(pf)
                    if context.latest_frame is not None:
                        post_frames.append(context.latest_frame.copy())

                hit, hit_reason = detect_attack_hit(
                    pre_frame=idle_frame if idle_frame is not None else pre_frame,
                    post_frames=post_frames,
                    target_mob=target,
                    post_mobs=list(context.detected_mobs),
                    player_anchor=anchor,
                    idle_roi_diff=idle_diff,
                )
                logger.info(f"[ReachProbe #{probes}] dx={edge_dx:.1f}px, hit={hit} ({hit_reason})")

                if hit:
                    if max_hit_dx is None or edge_dx > max_hit_dx:
                        max_hit_dx = edge_dx
                    break

                last_miss_dx = edge_dx
                # Step inward toward target before next test
                physics.walk(direction, duration_ms=145.0, release_after=True)
                self._sleep(max(0.12, cooldown - 0.15))

            if max_hit_dx is not None:
                # If we know both farthest hit and closest miss outside it, bisect with slight safety pad
                if last_miss_dx is not None and last_miss_dx > max_hit_dx:
                    calibrated = round(max(25.0, min(last_miss_dx - 2.0, max_hit_dx + 8.0)), 1)
                else:
                    calibrated = round(max(25.0, max_hit_dx + 6.0), 1)
                save_job_attack_reach(job_name, calibrated, reach_up, reach_down)
                return ReachSampleResult(
                    success=True,
                    axis="x",
                    measured_px=calibrated,
                    reason="probed_hit",
                    probes_attempted=probes,
                )

            return ReachSampleResult(success=False, axis="x", reason="no_hit_confirmed", probes_attempted=probes)
        finally:
            input_ctrl.release_all()
