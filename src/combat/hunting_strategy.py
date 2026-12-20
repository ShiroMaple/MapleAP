"""
Dual-mode navigation orchestrator: Routine route cruising with dynamic mob engagement hooks.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import logging
import math
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.combat.base import Adjust, Move
from src.combat.buff_scheduler import TimedBuffEntry, TimedBuffScheduler
from src.combat.loader import CommandBook
from src.combat.physics import PhysicsController
from src.combat.reach_calibrator import compute_mob_edge_distances, resolve_player_screen_anchor
from src.core.config import config
from src.core.context import DetectionBox, context
from src.core.event_bus import BotStatusChangedEvent, event_bus
from src.input.base import BaseInput
from src.navigation.components import Point
from src.navigation.routine import Routine
from src.vision.health import detect_mob_hp_ratio, scan_combat_zone_mob_hp_bars

logger = logging.getLogger("MSAP.Combat.Strategy")


def _check_same_platform_entity(
    entity: DetectionBox,
    psx: float,
    psy: float,
    px: float,
    has_pos: bool,
    span: Optional[Tuple[float, float, float]],
    safe_span: Optional[Tuple[float, float]],
    y_tol: float,
    world_scale: float,
    edge_reach_px: float,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """
    Check whether an out-of-reach entity (`mob` or `item`) shares the active platform
    without crossing cliff edges or vertical gaps. Returns `(walk_dir, None)` or `(None, skip_info)`.
    """
    dx_scr = float(entity.center[0] - psx)
    dy_scr = float(entity.center[1] - psy)
    if abs(dy_scr) > y_tol:
        return None, {
            "class_name": entity.class_name,
            "confidence": round(float(entity.confidence), 3),
            "bbox": list(entity.bbox),
            "reason": "off_platform_y",
            "detail": f"|dy|={abs(dy_scr):.0f} > {y_tol:.0f}px",
        }

    walk_dir = "left" if dx_scr < 0 else "right"
    if has_pos and safe_span is not None and span is not None:
        safe_left, safe_right = safe_span
        if (walk_dir == "left" and px <= safe_left) or (walk_dir == "right" and px >= safe_right):
            return None, {
                "class_name": entity.class_name,
                "confidence": round(float(entity.confidence), 3),
                "bbox": list(entity.bbox),
                "reason": "beyond_safe_edge",
                "detail": f"px={px:.1f} vs [{safe_left:.1f},{safe_right:.1f}]",
            }

        est_mm_x = px + (dx_scr / world_scale)
        reach_mm = edge_reach_px / world_scale
        if est_mm_x < (span[0] - reach_mm - 1.5) or est_mm_x > (span[1] + reach_mm + 1.5):
            return None, {
                "class_name": entity.class_name,
                "confidence": round(float(entity.confidence), 3),
                "bbox": list(entity.bbox),
                "reason": "across_platform_gap",
                "detail": f"est_x={est_mm_x:.1f} outside [{span[0]:.1f},{span[1]:.1f}]",
            }
    return walk_dir, None


class BasePatrolStrategy(ABC):
    """Strategy interface for pluggable hunting/patrol modes."""

    mode_id: str = "base"

    def reset(self) -> None:
        """Reset transient patrol state on capture stop or mode switch."""
        pass

    @abstractmethod
    def analyze(self, nav: DualModeNavigator, now: float, dry_run: bool) -> Dict[str, Any]:
        """Evaluate current state and return a structured decision snapshot without acting."""
        pass

    @abstractmethod
    def execute(self, nav: DualModeNavigator, now: float) -> None:
        """Execute one live control cycle."""
        pass


class GenericPatrolStrategy(BasePatrolStrategy):
    """
    Boundary-predicted same-platform patrol + active mob approach & in-reach combat.

    Design invariants:
    - Never emits jump keys during generic cruising or mob approach.
    - Turns around smoothly before reaching predicted minimap platform cliff edges (`cliff_margin_px`)
      or when horizontal displacement stalls against a wall.
    - Engages YOLO mobs whose screen Y lies within `same_platform_y_tolerance_px` and whose
      estimated minimap X remains safely within the active platform span.
    - Adapts seamlessly on accidental drops unless `navigation.single_platform_guard` is active.
    """

    mode_id = "generic"

    def __init__(self) -> None:
        self.patrol_dir: str = "right"
        self.anchor_platform_y: Optional[float] = None
        self._last_py: Optional[float] = None
        self._last_turn_time: float = 0.0
        self._progress_ref_x: Optional[float] = None
        self._progress_ref_time: float = 0.0
        self._attack_pause_until: float = 0.0

    def reset(self) -> None:
        self.anchor_platform_y = None
        self._last_py = None
        self._last_turn_time = 0.0
        self._progress_ref_x = None
        self._progress_ref_time = 0.0
        self._attack_pause_until = 0.0

    @staticmethod
    def _resolve_platform_span() -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float]], str]:
        """Resolve active platform span `(left, right, y)`, cliff-safe span `(safe_left, safe_right)`, and source."""
        cliff_margin = max(0.0, float(config.get("navigation.generic_patrol.cliff_margin_px", 4.5)))
        bounds = context.current_platform_bounds
        source = "none"
        span: Optional[Tuple[float, float, float]] = None

        if bounds is not None and bounds[1] > bounds[0]:
            span = (float(bounds[0]), float(bounds[1]), float(bounds[2]))
            source = "minimap_terrain"
        else:
            bx, _, bw, _ = context.minimap_content_bounds
            if bw > 0:
                _, py = context.player_pos
                span = (float(bx), float(bx + bw), float(py))
                source = "content_bounds_fallback"
            elif context.minimap_rect[2] > 0:
                _, _, mw, _ = context.minimap_rect
                _, py = context.player_pos
                span = (2.0, float(max(4, mw - 2)), float(py))
                source = "minimap_rect_fallback"

        if span is None:
            return None, None, source

        safe_left = span[0] + cliff_margin
        safe_right = span[1] - cliff_margin
        if safe_left > safe_right:
            mid = (span[0] + span[1]) * 0.5
            safe_left = mid
            safe_right = mid
        return span, (safe_left, safe_right), source

    def _evaluate_plan(self, nav: DualModeNavigator, now: float, dry_run: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Pure read-only evaluation shared identically between live execution and dry-run diagnostics."""
        px, py = context.player_pos
        has_pos = (px > 0.0 or py > 0.0)
        psx, psy = nav._get_player_screen_anchor()
        span, safe_span, bounds_source = self._resolve_platform_span()

        drop_tol = float(config.get("navigation.platform_drop_tolerance", 16.0))
        slope_tol = float(config.get("navigation.generic_patrol.slope_tolerance_px", 2.0))
        y_tol = float(config.get("navigation.generic_patrol.same_platform_y_tolerance_px", 42.0))
        world_scale = max(
            2.0,
            float(config.get("vision.minimap.world_scale", config.get("vision.camera.pixels_per_minimap_px", 12.0))),
        )
        reach_x = float(config.get("combat.attack_reach_x", 135.0))
        hunting_enabled = bool(config.get("navigation.enable_dynamic_hunting", True))
        guard_enabled = bool(config.get("navigation.single_platform_guard", True))
        adapt_on_drop = bool(config.get("navigation.generic_patrol.adapt_on_drop", True))
        auto_loot_on = bool(config.get("combat.auto_loot.enabled", False))
        loot_interval = max(0.25, float(config.get("combat.auto_loot.interval_sec", 1.8)))
        loot_key = str(config.get("keybindings.loot", "z"))

        # Check platform elevation change (gentle slope vs accidental drop)
        anchor_y = self.anchor_platform_y
        drop_event = "none"
        if has_pos:
            if anchor_y is None:
                anchor_y = py
            else:
                drop_delta = py - anchor_y
                tick_dy = (py - self._last_py) if self._last_py is not None else 0.0
                if drop_delta > drop_tol:
                    drop_event = "guard_pause" if guard_enabled else ("adapt_drop" if adapt_on_drop else "ignored_drop")
                elif py < anchor_y and abs(tick_dy) <= max(slope_tol * 1.5, 3.0):
                    anchor_y = py
                elif abs(drop_delta) <= slope_tol and abs(tick_dy) <= slope_tol:
                    anchor_y = py

        mobs = nav._resolve_active_mobs(psx, psy, now)
        hittable: List[DetectionBox] = []
        approachable: List[Tuple[float, str, DetectionBox]] = []
        skipped_mobs: List[Dict[str, Any]] = []

        for mob in mobs:
            dx_scr = float(mob.center[0] - psx)
            dy_scr = float(mob.center[1] - psy)
            if nav._is_mob_blacklisted_or_unresponsive(mob, now, allow_finisher_streak=False):
                skipped_mobs.append(
                    {
                        "class_name": mob.class_name,
                        "confidence": round(float(mob.confidence), 3),
                        "bbox": list(mob.bbox),
                        "reason": "unresponsive_stationary_item_or_decor",
                        "detail": f"dx={dx_scr:+.0f}, dy={dy_scr:+.0f}",
                    }
                )
                continue
            in_reach = nav._is_mob_in_reach(mob, (psx, psy))
            if in_reach:
                if hunting_enabled and now >= self._attack_pause_until:
                    hittable.append(mob)
                else:
                    skipped_mobs.append(
                        {
                            "class_name": mob.class_name,
                            "confidence": round(float(mob.confidence), 3),
                            "bbox": list(mob.bbox),
                            "reason": "hunting_disabled" if not hunting_enabled else "stationary_attack_pause",
                            "detail": f"dx={dx_scr:+.0f}, dy={dy_scr:+.0f}",
                        }
                    )
                continue

            if not hunting_enabled:
                skipped_mobs.append(
                    {
                        "class_name": mob.class_name,
                        "confidence": round(float(mob.confidence), 3),
                        "bbox": list(mob.bbox),
                        "reason": "hunting_disabled",
                        "detail": f"dx={dx_scr:+.0f}, dy={dy_scr:+.0f}",
                    }
                )
                continue

            walk_dir, skip_info = _check_same_platform_entity(
                mob, psx, psy, px, has_pos, span, safe_span, y_tol, world_scale, reach_x
            )
            if skip_info is not None:
                skipped_mobs.append(skip_info)
                continue

            approachable.append((abs(dx_scr), str(walk_dir), mob))

        lootable_items, approachable_items, _ = nav._collect_same_platform_items(
            psx, psy, px, has_pos, span, safe_span, y_tol, world_scale, now
        )

        plan: Dict[str, Any] = {
            "action": "patrol",
            "new_anchor_y": anchor_y,
            "drop_event": drop_event,
            "target_mob": None,
            "target_item": None,
            "walk_dir": self.patrol_dir,
            "flip_to": None,
            "flip_reason": "",
            "attack_kind": None,
            "periodic_loot": False,
        }
        state = "patrol_walk"
        selected_info: Optional[Dict[str, Any]] = None
        emitted: List[str] = []
        prefix = "[DRY-RUN] " if dry_run else ""

        if drop_event == "guard_pause":
            plan["action"] = "drop_guard"
            plan["walk_dir"] = None
            state = "drop_guard_paused"
            anchor_val = self.anchor_platform_y if self.anchor_platform_y is not None else py
            emitted.append(f"{prefix}RELEASE_ALL + PAUSE (drop py={py:.1f}, anchor={anchor_val:.1f})")
        elif hittable:
            target_mob = min(
                hittable,
                key=lambda m: (
                    0 if (m.hp_ratio is not None or m.status == "hp_bar_locked") else 1,
                    abs(m.center[0] - psx),
                ),
            )
            plan["target_mob"] = target_mob
            dx_scr = float(target_mob.center[0] - psx)
            dy_scr = float(target_mob.center[1] - psy)
            dx_edge, dy_up, dy_dn = compute_mob_edge_distances(target_mob, (psx, psy))
            selected_info = {
                "class_name": target_mob.class_name,
                "confidence": round(float(target_mob.confidence), 3),
                "status": target_mob.status,
                "hp_ratio": round(float(target_mob.hp_ratio), 3) if target_mob.hp_ratio is not None else None,
                "bbox": list(target_mob.bbox),
                "dx_screen": round(dx_scr, 1),
                "dy_screen": round(dy_scr, 1),
                "dx_edge": round(dx_edge, 1),
                "dy_up": round(dy_up, 1),
                "dy_dn": round(dy_dn, 1),
            }

            cooldown = float(config.get("combat.attack_cooldown_sec", 0.45))
            if now - nav.last_hunt_time < cooldown:
                plan["action"] = "wait_cooldown"
                plan["walk_dir"] = None
                state = "attack_cooldown"
                emitted.append(f"{prefix}WAIT cooldown ({cooldown - (now - nav.last_hunt_time):.2f}s)")
            else:
                use_finisher = nav._should_use_sub_attack_finisher(target_mob)
                plan["action"] = "attack"
                plan["walk_dir"] = None
                plan["attack_kind"] = "finisher" if use_finisher else "primary"
                state = "attack_finisher" if use_finisher else "attack_primary"

                desired_face = nav.resolve_attack_facing(dx_scr, target_mob=target_mob, record=False)
                if desired_face is not None and context.facing_direction != desired_face:
                    emitted.append(
                        f"{prefix}TAP {config.get(f'keybindings.{desired_face}', desired_face)} (face {desired_face})"
                    )

                if use_finisher:
                    key_name = config.get("keybindings.sub_attack", "c")
                    emitted.append(f"{prefix}PRESS {key_name} (finisher)")
                else:
                    key_name = config.get("keybindings.attack", "ctrl")
                    emitted.append(f"{prefix}PRESS {key_name} (primary)")
        elif any(item[2].hp_ratio is not None or item[2].status == "hp_bar_locked" for item in approachable):
            injured_list = [
                item for item in approachable if (item[2].hp_ratio is not None or item[2].status == "hp_bar_locked")
            ]
            _, walk_dir, target_mob = min(injured_list, key=lambda item: item[0])
            plan["action"] = "approach_mob"
            plan["walk_dir"] = walk_dir
            plan["target_mob"] = target_mob
            state = f"approach_{walk_dir}"
            dx_scr = float(target_mob.center[0] - psx)
            dy_scr = float(target_mob.center[1] - psy)
            dx_edge, dy_up, dy_dn = compute_mob_edge_distances(target_mob, (psx, psy))
            selected_info = {
                "class_name": target_mob.class_name,
                "confidence": round(float(target_mob.confidence), 3),
                "status": target_mob.status,
                "hp_ratio": round(float(target_mob.hp_ratio), 3) if target_mob.hp_ratio is not None else None,
                "bbox": list(target_mob.bbox),
                "dx_screen": round(dx_scr, 1),
                "dy_screen": round(dy_scr, 1),
                "dx_edge": round(dx_edge, 1),
                "dy_up": round(dy_up, 1),
                "dy_dn": round(dy_dn, 1),
            }
            dir_key = str(config.get(f"keybindings.{walk_dir}", walk_dir))
            emitted.append(f"{prefix}HOLD {dir_key} (pursue injured {target_mob.class_name}, dx={dx_scr:+.0f})")
        elif lootable_items:
            target_item = min(lootable_items, key=lambda it: abs(it.center[0] - psx))
            plan["action"] = "loot_pickup"
            plan["walk_dir"] = None
            plan["target_item"] = target_item
            state = "loot_pickup"
            dx_scr = float(target_item.center[0] - psx)
            dy_scr = float(target_item.center[1] - psy)
            selected_info = {
                "class_name": target_item.class_name,
                "confidence": round(float(target_item.confidence), 3),
                "status": target_item.status,
                "bbox": list(target_item.bbox),
                "dx_screen": round(dx_scr, 1),
                "dy_screen": round(dy_scr, 1),
                "dx_edge": round(abs(dx_scr), 1),
                "dy_up": 0.0,
                "dy_dn": 0.0,
            }
            emitted.append(f"{prefix}BURST {loot_key} (pickup item, dx={dx_scr:+.0f})")
        elif approachable_items:
            _, walk_dir, target_item = min(approachable_items, key=lambda it: it[0])
            plan["action"] = "approach_item"
            plan["walk_dir"] = walk_dir
            plan["target_item"] = target_item
            state = f"approach_item_{walk_dir}"
            dx_scr = float(target_item.center[0] - psx)
            dy_scr = float(target_item.center[1] - psy)
            selected_info = {
                "class_name": target_item.class_name,
                "confidence": round(float(target_item.confidence), 3),
                "status": target_item.status,
                "bbox": list(target_item.bbox),
                "dx_screen": round(dx_scr, 1),
                "dy_screen": round(dy_scr, 1),
                "dx_edge": round(abs(dx_scr), 1),
                "dy_up": 0.0,
                "dy_dn": 0.0,
            }
            dir_key = str(config.get(f"keybindings.{walk_dir}", walk_dir))
            emitted.append(f"{prefix}HOLD {dir_key} (seek item, dx={dx_scr:+.0f})")
        elif approachable:
            _, walk_dir, target_mob = min(approachable, key=lambda item: item[0])
            plan["action"] = "approach_mob"
            plan["walk_dir"] = walk_dir
            plan["target_mob"] = target_mob
            state = f"approach_{walk_dir}"
            dx_scr = float(target_mob.center[0] - psx)
            dy_scr = float(target_mob.center[1] - psy)
            dx_edge, dy_up, dy_dn = compute_mob_edge_distances(target_mob, (psx, psy))
            selected_info = {
                "class_name": target_mob.class_name,
                "confidence": round(float(target_mob.confidence), 3),
                "status": target_mob.status,
                "bbox": list(target_mob.bbox),
                "dx_screen": round(dx_scr, 1),
                "dy_screen": round(dy_scr, 1),
                "dx_edge": round(dx_edge, 1),
                "dy_up": round(dy_up, 1),
                "dy_dn": round(dy_dn, 1),
            }
            dir_key = str(config.get(f"keybindings.{walk_dir}", walk_dir))
            emitted.append(f"{prefix}HOLD {dir_key} (approach {target_mob.class_name}, dx={dx_scr:+.0f})")
        else:
            next_dir = self.patrol_dir
            flip_reason = ""
            if has_pos and safe_span is not None and (now - self._last_turn_time >= 0.45):
                safe_left, safe_right = safe_span
                if next_dir == "left" and px <= safe_left:
                    next_dir = "right"
                    flip_reason = "cliff_margin_left"
                elif next_dir == "right" and px >= safe_right:
                    next_dir = "left"
                    flip_reason = "cliff_margin_right"

            if (
                not flip_reason
                and has_pos
                and nav._held_dir == self.patrol_dir
                and self._progress_ref_x is not None
                and abs(px - self._progress_ref_x) < 1.2
                and (now - self._progress_ref_time) >= 0.95
                and (now - self._last_turn_time) >= 0.60
            ):
                next_dir = "right" if self.patrol_dir == "left" else "left"
                flip_reason = "wall_stall"

            if flip_reason:
                plan["flip_to"] = next_dir
                plan["flip_reason"] = flip_reason
                plan["walk_dir"] = next_dir
                state = f"turnaround_{flip_reason}"
            else:
                state = f"patrol_{next_dir}"

            if drop_event == "adapt_drop":
                state = f"drop_adapted->{state}"

            dir_key = str(config.get(f"keybindings.{next_dir}", next_dir))
            if flip_reason:
                emitted.append(f"{prefix}FLIP -> {dir_key} ({flip_reason})")
            else:
                emitted.append(f"{prefix}HOLD {dir_key} (cruise)")

        if (
            auto_loot_on
            and plan["action"] in ("patrol", "approach_mob", "approach_item")
            and (now - nav.last_loot_time) >= loot_interval
        ):
            plan["periodic_loot"] = True
            emitted.append(f"{prefix}TAP {loot_key} (periodic loot)")

        platform_list = [round(span[0], 1), round(span[1], 1), round(span[2], 1)] if span else None
        safe_list = [round(safe_span[0], 1), round(safe_span[1], 1)] if safe_span else None
        target_summary = (
            f"target={selected_info['class_name']}(dx={selected_info['dx_screen']:+.0f})"
            if selected_info is not None
            else f"dir={plan['walk_dir'] or '-'}"
        )
        span_txt = f"[{safe_list[0]}..{safe_list[1]}]" if safe_list else "[unknown]"
        summary = (
            f"mode=generic/{'DRY' if dry_run else 'LIVE'} state={state} "
            f"pos=({px:.1f},{py:.1f}) safe={span_txt} {target_summary} "
            f"mobs={len(mobs)}(reach={len(hittable)},skip={len(skipped_mobs)}) "
            f"act={' ; '.join(emitted)}"
        )

        analysis: Dict[str, Any] = {
            "timestamp": now,
            "patrol_mode": "generic",
            "execution_mode": "dry_run" if dry_run else "live",
            "state": state,
            "patrol_dir": plan["walk_dir"] or self.patrol_dir,
            "facing": context.facing_direction or "-",
            "player_pos": [round(px, 1), round(py, 1)],
            "player_screen_pos": [round(psx, 1), round(psy, 1)],
            "platform_bounds": platform_list,
            "safe_bounds": safe_list,
            "bounds_source": bounds_source,
            "raw_candidate_count": len(context.raw_yolo_detections),
            "valid_mob_count": len(mobs),
            "valid_item_count": len(context.detected_items),
            "in_reach_count": len(hittable),
            "same_platform_count": len(hittable) + len(approachable),
            "selected_target": selected_info,
            "skipped_mobs": skipped_mobs,
            "emitted_actions": emitted,
            "summary": summary,
        }
        return plan, analysis

    def analyze(self, nav: DualModeNavigator, now: float, dry_run: bool = True) -> Dict[str, Any]:
        _, analysis = self._evaluate_plan(nav, now, dry_run=dry_run)
        context.set_decision_analysis(analysis)
        return analysis

    def execute(self, nav: DualModeNavigator, now: float) -> None:
        plan, analysis = self._evaluate_plan(nav, now, dry_run=False)
        context.set_decision_analysis(analysis)

        px, py = context.player_pos
        has_pos = (px > 0.0 or py > 0.0)
        if has_pos:
            self._last_py = py

        drop_event = plan["drop_event"]
        if drop_event == "guard_pause":
            nav.release_movement()
            nav._trigger_platform_drop_guard(context.routine, py, float(self.anchor_platform_y or py))
            self.anchor_platform_y = py
            return

        if drop_event == "adapt_drop":
            self.anchor_platform_y = py
            self._progress_ref_x = px if has_pos else None
            self._progress_ref_time = now
            logger.info(f"Generic patrol adapted to new platform elevation py={py:.1f}")
        elif plan["new_anchor_y"] is not None:
            self.anchor_platform_y = plan["new_anchor_y"]

        action = plan["action"]
        if action == "wait_cooldown":
            nav.release_movement()
            self._progress_ref_x = None
            return

        if action == "attack":
            nav.release_movement()
            self._progress_ref_x = None
            target_mob: DetectionBox = plan["target_mob"]
            max_attacks = int(config.get("combat.max_stationary_attacks", 4))
            if max_attacks > 0 and nav._stationary_attack_count >= max_attacks:
                nav._stationary_attack_count = 0
                nav._consecutive_primary_hits = 0
                self._attack_pause_until = now + 0.35
                return
            nav._execute_attack_on_target(target_mob, now, use_finisher=(plan["attack_kind"] == "finisher"))
            return

        if action == "loot_pickup":
            nav.release_movement()
            self._progress_ref_x = None
            nav._stationary_attack_count = 0
            nav._perform_loot_burst(now, plan["target_item"])
            return

        if action == "approach_item":
            walk_dir = plan["walk_dir"]
            if walk_dir:
                self.patrol_dir = walk_dir
                nav._hold_direction(walk_dir)
                self._update_progress_tracker(px, now, has_pos)
            nav._stationary_attack_count = 0
            if plan.get("periodic_loot"):
                nav._maybe_periodic_loot(now)
            context.last_move_time = now
            return

        if action == "approach_mob":
            walk_dir = plan["walk_dir"]
            if walk_dir:
                self.patrol_dir = walk_dir
                nav._hold_direction(walk_dir)
                self._update_progress_tracker(px, now, has_pos)
            nav._stationary_attack_count = 0
            if plan.get("periodic_loot"):
                nav._maybe_periodic_loot(now)
            context.last_move_time = now
            return

        nav._stationary_attack_count = 0
        if plan["flip_to"]:
            nav.release_movement()
            self.patrol_dir = str(plan["flip_to"])
            self._last_turn_time = now
            self._progress_ref_x = px if has_pos else None
            self._progress_ref_time = now
        walk_dir = plan["walk_dir"] or self.patrol_dir
        nav._hold_direction(walk_dir)
        self._update_progress_tracker(px, now, has_pos)
        if plan.get("periodic_loot"):
            nav._maybe_periodic_loot(now)
        context.last_move_time = now

    def _update_progress_tracker(self, px: float, now: float, has_pos: bool) -> None:
        if not has_pos:
            self._progress_ref_x = None
            return
        if self._progress_ref_x is None or abs(px - self._progress_ref_x) >= 1.2:
            self._progress_ref_x = px
            self._progress_ref_time = now


class RoutinePatrolStrategy(BasePatrolStrategy):
    """Route-following strategy delegating waypoints to Routine & Move while allowing reach-only combat."""

    mode_id = "routine"

    def analyze(self, nav: DualModeNavigator, now: float, dry_run: bool = True) -> Dict[str, Any]:
        px, py = context.player_pos
        psx, psy = nav._get_player_screen_anchor()
        mobs = list(context.detected_mobs)
        hittable = [m for m in mobs if nav._is_mob_in_reach(m, (psx, psy))]
        routine: Optional[Routine] = context.routine
        wp_desc = "none"
        if routine and len(routine) > 0:
            elem = routine[routine.index]
            wp_desc = f"Point({elem.x:.1f}, {elem.y:.1f})" if isinstance(elem, Point) else type(elem).__name__

        hunting = bool(config.get("navigation.enable_dynamic_hunting", True))
        state = "routine_attack" if (hittable and hunting) else f"routine_{wp_desc}"
        prefix = "[DRY-RUN] " if dry_run else ""
        emitted = (
            [f"{prefix}ENGAGE in-reach mob ({hittable[0].class_name})"]
            if (hittable and hunting)
            else [f"{prefix}ROUTINE -> {wp_desc}"]
        )

        analysis: Dict[str, Any] = {
            "timestamp": now,
            "patrol_mode": "routine",
            "execution_mode": "dry_run" if dry_run else "live",
            "state": state,
            "patrol_dir": "-",
            "facing": context.facing_direction or "-",
            "player_pos": [round(px, 1), round(py, 1)],
            "player_screen_pos": [round(psx, 1), round(psy, 1)],
            "platform_bounds": list(context.current_platform_bounds) if context.current_platform_bounds else None,
            "safe_bounds": None,
            "bounds_source": "routine_script",
            "raw_candidate_count": len(context.raw_yolo_detections),
            "valid_mob_count": len(mobs),
            "valid_item_count": len(context.detected_items),
            "in_reach_count": len(hittable),
            "same_platform_count": len(hittable),
            "selected_target": (
                {
                    "class_name": hittable[0].class_name,
                    "confidence": round(float(hittable[0].confidence), 3),
                    "status": hittable[0].status,
                    "bbox": list(hittable[0].bbox),
                    "dx_screen": round(float(hittable[0].center[0] - psx), 1),
                    "dy_screen": round(float(hittable[0].center[1] - psy), 1),
                }
                if hittable
                else None
            ),
            "skipped_mobs": [],
            "emitted_actions": emitted,
            "summary": (
                f"mode=routine/{'DRY' if dry_run else 'LIVE'} wp={wp_desc} "
                f"pos=({px:.1f},{py:.1f}) mobs={len(mobs)}(reach={len(hittable)}) "
                f"act={' ; '.join(emitted)}"
            ),
        }
        context.set_decision_analysis(analysis)
        return analysis

    def execute(self, nav: DualModeNavigator, now: float) -> None:
        self.analyze(nav, now, dry_run=False)
        if config.get("navigation.enable_dynamic_hunting", True):
            if nav._try_engage_nearby_mobs():
                return
        if nav._try_auto_loot_routine(now):
            return
        nav._progress_routine()
        nav._maybe_periodic_loot(now)


class OffPatrolStrategy(BasePatrolStrategy):
    """Strictly assist-only mode: blocks all patrol, combat hunting, item seeking, and Watchdog."""

    mode_id = "off"

    def analyze(self, nav: DualModeNavigator, now: float, dry_run: bool = True) -> Dict[str, Any]:
        px, py = context.player_pos
        psx, psy = nav._get_player_screen_anchor()
        prefix = "[DRY-RUN] " if dry_run else ""
        mode_tag = "DRY" if dry_run else "LIVE"
        capturing_str = "CAP" if context.is_capturing else "NO-CAP"
        emitted = [f"{prefix}ASSIST-ONLY (patrol off · timed buffs / potions / safety only)"]
        analysis: Dict[str, Any] = {
            "timestamp": now,
            "patrol_mode": "off",
            "execution_mode": "dry_run" if dry_run else "live",
            "state": "patrol_off_assist_only",
            "patrol_dir": "-",
            "facing": context.facing_direction or "-",
            "player_pos": [round(px, 1), round(py, 1)],
            "player_screen_pos": [round(psx, 1), round(psy, 1)],
            "platform_bounds": list(context.current_platform_bounds) if context.current_platform_bounds else None,
            "safe_bounds": None,
            "bounds_source": "patrol_off",
            "raw_candidate_count": len(context.raw_yolo_detections),
            "valid_mob_count": len(context.detected_mobs),
            "valid_item_count": len(context.detected_items),
            "in_reach_count": 0,
            "same_platform_count": 0,
            "selected_target": None,
            "skipped_mobs": [],
            "emitted_actions": emitted,
            "summary": f"mode=off/{mode_tag}({capturing_str}) state=assist_only buffs={len(context.active_buff_names)}",
        }
        context.set_decision_analysis(analysis)
        return analysis

    def execute(self, nav: DualModeNavigator, now: float) -> None:
        nav.release_movement()
        self.analyze(nav, now, dry_run=False)


class DualModeNavigator:
    """Coordinates Routine, Generic Simple Patrol, or Assist-Only Off mode with live diagnostics."""

    def __init__(self, input_controller: BaseInput, command_book: Optional[CommandBook] = None) -> None:
        self.input_ctrl = input_controller
        self.command_book = command_book
        self.physics = PhysicsController(input_controller) if input_controller else None
        self.buff_scheduler = TimedBuffScheduler()
        self.last_hunt_time = 0.0
        self.last_loot_time = 0.0
        self._item_loot_cooldowns: Dict[Tuple[int, int], float] = {}
        self._ignored_mob_clusters: Dict[Tuple[int, int], float] = {}
        self._unresponsive_target_state: Dict[str, Any] = {
            "cluster": None,
            "origin_x": 0.0,
            "hits": 0,
            "confirmed_mob": False,
        }
        self._stationary_attack_count = 0
        self._consecutive_primary_hits = 0
        self._last_target_center: Optional[Tuple[float, float]] = None
        self._last_target_side: Dict[Tuple[int, int], str] = {}
        self._track_last_dx: Dict[int, float] = {}
        self._held_dir: Optional[str] = None
        self._held_direction_key: str | None = None
        self._last_mode: str = ""
        self._strategies: Dict[str, BasePatrolStrategy] = {
            "generic": GenericPatrolStrategy(),
            "routine": RoutinePatrolStrategy(),
            "off": OffPatrolStrategy(),
        }

    def _resolve_active_mobs(self, psx: float, psy: float, now: float) -> List[DetectionBox]:
        """
        Return active `detected_mobs` enriched with overhead monster HP bar ratios and any
        synthesized `hp_bar_locked` mobs when an injured monster overlaps the player character.
        """
        mobs = list(context.detected_mobs)
        # Detector already invokes `scan_combat_zone_mob_hp_bars()` once per scanned frame.
        # Only re-scan here when YOLO detection is disabled or has not yet scanned this frame.
        yolo_already_scanned = (
            bool(config.get("vision.detection.enabled", True))
            and context.latest_frame_seq > 0
            and context.yolo_scan_seq == context.latest_frame_seq
        )
        frame = context.latest_frame
        if (
            not yolo_already_scanned
            and frame is not None
            and frame.size > 0
            and bool(config.get("navigation.enable_dynamic_hunting", True))
        ):
            reach_x = float(config.get("combat.attack_reach_x", 135.0))
            reach_up = float(config.get("combat.attack_reach_up", 90.0))
            reach_down = float(config.get("combat.attack_reach_down", 55.0))
            synthesized = scan_combat_zone_mob_hp_bars(
                frame,
                (psx, psy),
                mobs,
                reach_x=reach_x,
                reach_up=reach_up,
                reach_down=reach_down,
            )
            for sm in synthesized:
                if not any(
                    abs(sm.center[0] - em.center[0]) <= 28 and abs(sm.center[1] - em.center[1]) <= 28 for em in mobs
                ):
                    mobs.append(sm)
        return mobs

    def _is_mob_blacklisted_or_unresponsive(
        self,
        mob: DetectionBox,
        now: float,
        allow_finisher_streak: bool = False,
    ) -> bool:
        """
        Check whether `mob` belongs to a stationary X cluster that failed to produce either
        horizontal movement or an overhead monster HP bar after `combat.unresponsive_mob_max_hits` attacks.
        """
        expired = [k for k, ts in self._ignored_mob_clusters.items() if ts <= now]
        for k in expired:
            self._ignored_mob_clusters.pop(k, None)

        cluster = self._item_cluster_key(mob)
        is_confirmed_real = (
            mob.hp_ratio is not None or mob.status == "hp_bar_locked" or bool(getattr(mob, "is_moving_x", False))
        )
        if is_confirmed_real:
            self._ignored_mob_clusters.pop(cluster, None)
            if self._unresponsive_target_state.get("cluster") == cluster:
                self._unresponsive_target_state["confirmed_mob"] = True
            return False

        if self._ignored_mob_clusters.get(cluster, 0.0) > now:
            return True

        st = self._unresponsive_target_state
        if st.get("cluster") == cluster:
            dx_origin = abs(float(mob.center[0]) - float(st.get("origin_x", mob.center[0])))
            same_track = (mob.track_id > 0 and mob.track_id == st.get("track_id", 0))
            if st.get("confirmed_mob", False):
                if same_track:
                    return False
                # Previous confirmed mob died/left; start fresh tracking for this unconfirmed stationary target
                self._unresponsive_target_state = {
                    "cluster": cluster,
                    "origin_x": float(mob.center[0]),
                    "hits": 0,
                    "confirmed_mob": False,
                    "track_id": int(mob.track_id),
                }
                return False
            if 5.0 <= dx_origin <= 20.0:
                st["confirmed_mob"] = True
                return False
            if dx_origin > 20.0:
                self._unresponsive_target_state = {
                    "cluster": cluster,
                    "origin_x": float(mob.center[0]),
                    "hits": 0,
                    "confirmed_mob": False,
                    "track_id": int(mob.track_id),
                }
                return False
            max_hits = max(1, int(config.get("combat.unresponsive_mob_max_hits", 2)))
            if allow_finisher_streak and bool(config.get("combat.finisher.enabled", False)):
                max_hits = max(max_hits, int(config.get("combat.finisher.after_primary_hits", 2)) + 1)
            if int(st.get("hits", 0)) >= max_hits:
                ignore_sec = max(1.0, float(config.get("combat.unresponsive_mob_ignore_sec", 8.0)))
                self._ignored_mob_clusters[cluster] = now + ignore_sec
                self._stationary_attack_count = 0
                self._consecutive_primary_hits = 0
                logger.info(
                    f"Blacklisted unresponsive stationary mob cluster {cluster} at {mob.center} for {ignore_sec:.1f}s"
                )
                return True

        return False

    @staticmethod
    def _item_cluster_key(item: DetectionBox) -> Tuple[int, int]:
        return (int(round(item.center[0] / 28.0)), int(round(item.center[1] / 28.0)))

    def _is_item_on_cooldown(self, item: DetectionBox, now: float) -> bool:
        expired = [k for k, ts in self._item_loot_cooldowns.items() if ts <= now]
        for k in expired:
            self._item_loot_cooldowns.pop(k, None)
        return self._item_loot_cooldowns.get(self._item_cluster_key(item), 0.0) > now

    def _collect_same_platform_items(
        self,
        psx: float,
        psy: float,
        px: float,
        has_pos: bool,
        span: Optional[Tuple[float, float, float]],
        safe_span: Optional[Tuple[float, float]],
        y_tol: float,
        world_scale: float,
        now: float,
    ) -> Tuple[List[DetectionBox], List[Tuple[float, str, DetectionBox]], List[Dict[str, Any]]]:
        """Partition YOLO-detected `item` drops into at-feet lootable vs safe same-platform approachable."""
        if not (
            bool(config.get("combat.auto_loot.enabled", False))
            and bool(config.get("combat.auto_loot.yolo_seek_enabled", True))
            and bool(config.get("vision.detection.enabled", True))
        ):
            return [], [], []

        items = list(context.detected_items)
        if not items:
            return [], [], []

        pickup_reach = max(16.0, float(config.get("combat.auto_loot.pickup_reach_x_px", 48.0)))
        max_seek = max(pickup_reach, float(config.get("combat.auto_loot.max_seek_distance_px", 320.0)))
        lootable_now: List[DetectionBox] = []
        approachable_items: List[Tuple[float, str, DetectionBox]] = []
        skipped_items: List[Dict[str, Any]] = []

        for it in items:
            if self._is_item_on_cooldown(it, now):
                continue
            dx_scr = float(it.center[0] - psx)
            dy_scr = float(it.center[1] - psy)
            if abs(dx_scr) <= pickup_reach and abs(dy_scr) <= y_tol:
                lootable_now.append(it)
                continue
            if abs(dx_scr) > max_seek:
                skipped_items.append({"class_name": it.class_name, "reason": "beyond_seek_dist"})
                continue
            walk_dir, skip_info = _check_same_platform_entity(
                it, psx, psy, px, has_pos, span, safe_span, y_tol, world_scale, pickup_reach
            )
            if skip_info is not None:
                skipped_items.append(skip_info)
                continue
            approachable_items.append((abs(dx_scr), str(walk_dir), it))

        return lootable_now, approachable_items, skipped_items

    def _perform_loot_burst(self, now: float, item_box: Optional[DetectionBox] = None) -> None:
        if self.input_ctrl is None:
            return
        loot_key = str(config.get("keybindings.loot", "z"))
        taps = max(1, min(10, int(config.get("combat.auto_loot.burst_taps", 3))))
        for idx in range(taps):
            if context.is_paused:
                break
            self.input_ctrl.press(loot_key, down_time=0.04)
            if idx + 1 < taps:
                time.sleep(0.05)
        self.last_loot_time = now
        context.last_move_time = now
        if item_box is not None:
            self._item_loot_cooldowns[self._item_cluster_key(item_box)] = now + 3.0

    def _maybe_periodic_loot(self, now: float) -> bool:
        if self.input_ctrl is None or not bool(config.get("combat.auto_loot.enabled", False)):
            return False
        interval = max(0.25, float(config.get("combat.auto_loot.interval_sec", 1.8)))
        if (now - self.last_loot_time) < interval:
            return False
        loot_key = str(config.get("keybindings.loot", "z"))
        self.input_ctrl.press(loot_key, down_time=0.04)
        self.last_loot_time = now
        context.last_move_time = now
        return True

    def _try_auto_loot_routine(self, now: float) -> bool:
        """Handle same-platform YOLO item pickup in Routine mode without jumping off waypoints."""
        if not bool(config.get("combat.auto_loot.enabled", False)):
            return False
        psx, psy = self._get_player_screen_anchor()
        px, py = context.player_pos
        has_pos = (px > 0.0 or py > 0.0)
        y_tol = float(config.get("navigation.generic_patrol.same_platform_y_tolerance_px", 65.0))
        world_scale = max(
            2.0,
            float(config.get("vision.minimap.world_scale", config.get("vision.camera.pixels_per_minimap_px", 12.0))),
        )
        span, safe_span, _ = GenericPatrolStrategy._resolve_platform_span()
        lootable_now, approachable_items, _ = self._collect_same_platform_items(
            psx, psy, px, has_pos, span, safe_span, y_tol, world_scale, now
        )
        if lootable_now:
            self.release_movement()
            self._perform_loot_burst(now, lootable_now[0])
            return True
        if approachable_items:
            _, walk_dir, _ = min(approachable_items, key=lambda it: it[0])
            self._hold_direction(walk_dir)
            context.last_move_time = now
            self._maybe_periodic_loot(now)
            return True
        return False

    def _active_mode(self) -> str:
        mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        return mode if mode in self._strategies else "generic"

    def _hold_direction(self, direction: Optional[str]) -> None:
        """Hold a horizontal movement key continuously without key chatter."""
        if self.input_ctrl is None:
            return
        if direction == self._held_dir:
            if direction is not None:
                context.set_facing(direction)
                if self.physics is not None:
                    self.physics.facing = direction
            return

        if self._held_dir is not None:
            self.release_movement()

        if direction in ("left", "right"):
            new_key = str(config.get(f"keybindings.{direction}", direction))
            self.input_ctrl.key_down(new_key)
            self._held_dir = direction
            self._held_direction_key = new_key
            context.set_facing(direction)
            if self.physics is not None:
                self.physics.facing = direction

    def release_movement(self) -> None:
        """Release any held directional key cleanly (e.g., on pause, stop, or mode change)."""
        if self._held_direction_key is not None and self.input_ctrl is not None:
            self.input_ctrl.key_up(self._held_direction_key)
        self._held_dir = None
        self._held_direction_key = None

    def reset_patrol_state(self) -> None:
        """Release held movement and reset internal patrol memory."""
        self.release_movement()
        for strat in self._strategies.values():
            strat.reset()
        self._stationary_attack_count = 0
        self._consecutive_primary_hits = 0
        self._last_target_center = None
        self._last_target_side.clear()
        self._track_last_dx.clear()
        self._item_loot_cooldowns.clear()
        self._ignored_mob_clusters.clear()
        self._unresponsive_target_state = {
            "cluster": None,
            "origin_x": 0.0,
            "hits": 0,
            "confirmed_mob": False,
        }
        self.last_loot_time = 0.0

    def _sync_buffs_and_bonuses(self) -> None:
        """Execute due buffs (planner + unmanaged CommandBook hooks) and refresh Speed/Jump bonuses."""
        now = time.time()
        buffs_on = bool(config.get("combat.buffs_enabled", True))
        managed_keys, managed_hotkeys = self.buff_scheduler.get_managed_keys_and_hotkeys()

        def _before_cast(_entry: TimedBuffEntry) -> None:
            self.release_movement()
            context.last_move_time = now

        buffs_allowed = (
            buffs_on
            and not context.focus_input_blocked
            and not context.buff_focus_blocked
        )
        if buffs_allowed and self.input_ctrl is not None:
            self.buff_scheduler.tick(
                self.input_ctrl,
                command_book=self.command_book,
                now=now,
                on_before_cast=_before_cast,
            )

        if self.command_book is not None:
            if buffs_allowed and self.command_book.buffs is not None:
                before_cast = self.command_book.buffs.last_cast
                self.command_book.buffs.execute(
                    skip_keys=managed_keys,
                    skip_hotkeys=managed_hotkeys,
                )
                if self.command_book.buffs.last_cast != before_cast:
                    self.release_movement()
                    context.last_move_time = now
            speed_b, jump_b, active_names = self.command_book.get_active_stat_bonuses(
                manual_overrides=context.manual_buff_overrides
            )
            spec_keys = {s.key.strip().lower() for s in (self.command_book.buff_specs or [])}
            extra_s, extra_j, extra_names = self.buff_scheduler.get_extra_active_bonuses(
                exclude_preset_keys=spec_keys,
                now=now,
            )
            context.set_active_buff_bonuses(
                speed_b + extra_s,
                jump_b + extra_j,
                active_names + [n for n in extra_names if n not in active_names],
            )
        else:
            extra_s, extra_j, extra_names = self.buff_scheduler.get_extra_active_bonuses(now=now)
            context.set_active_buff_bonuses(extra_s, extra_j, extra_names)

    def tick_buffs_only(self) -> None:
        """Execute non-vision scheduled & job buffs safely (used when screen capture is inactive)."""
        if not context.is_running or context.is_paused or context.focus_input_blocked:
            self.release_movement()
            return
        self._sync_buffs_and_bonuses()

    def _publish_lie_detector_analysis(self, mode: str, execution_mode: str, now: float) -> Dict[str, Any]:
        """Build and publish frozen decision telemetry when Lie Detector safeguard is active."""
        px, py = context.player_pos
        psx, psy = self._get_player_screen_anchor()
        tag = "DRY-RUN" if execution_mode == "dry_run" else "LIVE"
        mode_tag = "DRY" if execution_mode == "dry_run" else "LIVE"
        analysis: Dict[str, Any] = {
            "timestamp": now,
            "patrol_mode": mode,
            "execution_mode": execution_mode,
            "state": "lie_detector_alert_paused",
            "patrol_dir": "-",
            "facing": context.facing_direction or "-",
            "player_pos": [round(px, 1), round(py, 1)],
            "player_screen_pos": [round(psx, 1), round(psy, 1)],
            "platform_bounds": list(context.current_platform_bounds) if context.current_platform_bounds else None,
            "safe_bounds": None,
            "bounds_source": "lie_detector",
            "raw_candidate_count": len(context.raw_yolo_detections),
            "valid_mob_count": len(context.detected_mobs),
            "valid_item_count": len(context.detected_items),
            "in_reach_count": 0,
            "same_platform_count": 0,
            "selected_target": None,
            "skipped_mobs": [],
            "emitted_actions": [f"[{tag}] RELEASE_ALL + PAUSE (Lie Detector Alert)"],
            "summary": f"mode={mode}/{mode_tag} state=lie_detector_alert_paused",
        }
        context.set_decision_analysis(analysis)
        return analysis

    def analyze_dry_run(self) -> Dict[str, Any]:
        """Compute & publish non-acting decision diagnostics during capture-only or paused states."""
        now = time.time()
        mode = self._active_mode()
        if context.lie_detector_active and config.get("safety.lie_detector.enabled", True):
            return self._publish_lie_detector_analysis(mode, "dry_run", now)

        if context.rune_active and config.get("safety.rune_solver.enabled", False):
            px, py = context.player_pos
            psx, psy = self._get_player_screen_anchor()
            rx, ry = context.rune_pos
            analysis: Dict[str, Any] = {
                "timestamp": now,
                "patrol_mode": mode,
                "execution_mode": "dry_run",
                "state": "rune_priority",
                "patrol_dir": "-",
                "facing": context.facing_direction or "-",
                "player_pos": [round(px, 1), round(py, 1)],
                "player_screen_pos": [round(psx, 1), round(psy, 1)],
                "platform_bounds": list(context.current_platform_bounds) if context.current_platform_bounds else None,
                "safe_bounds": None,
                "bounds_source": "rune",
                "raw_candidate_count": len(context.raw_yolo_detections),
                "valid_mob_count": len(context.detected_mobs),
                "in_reach_count": 0,
                "same_platform_count": 0,
                "selected_target": None,
                "skipped_mobs": [],
                "emitted_actions": [f"[DRY-RUN] RUNE MOVE -> ({rx:.1f}, {ry:.1f})"],
                "summary": f"mode={mode}/DRY state=rune_priority rune=({rx:.1f},{ry:.1f})",
            }
            context.set_decision_analysis(analysis)
            return analysis

        return self._strategies[mode].analyze(self, now, dry_run=True)

    def cycle(self) -> None:
        """Single navigation/combat tick called by the main bot engine loop."""
        if not context.is_running or context.is_paused or context.focus_input_blocked:
            self.release_movement()
            return

        now = time.time()
        mode = self._active_mode()
        if self._last_mode and self._last_mode != mode:
            self.reset_patrol_state()
        self._last_mode = mode

        # 0. Safeguards & Scheduled Buff Maintenance
        if context.lie_detector_active and config.get("safety.lie_detector.enabled", True):
            self.release_movement()
            if bool(config.get("safety.lie_detector.pause_on_detect", True)):
                context.is_paused = True
            self._publish_lie_detector_analysis(mode, "live", now)
            return

        self._sync_buffs_and_bonuses()

        # 1. Check Legacy Rune Priority (if explicitly enabled and patrol active)
        if mode != "off" and context.rune_active and config.get("safety.rune_solver.enabled", False):
            self.release_movement()
            self._handle_rune_priority()
            return

        # 2. Active Strategy Execution (`generic`, `routine`, or `off`)
        self._strategies[mode].execute(self, now)

    def _trigger_platform_drop_guard(self, routine: Routine, py: float, ty: float) -> None:
        """Safely pause execution if player dropped off target platform without any bridging rope."""
        self.input_ctrl.release_all()
        context.is_paused = True
        self._stationary_attack_count = 0
        logger.warning(
            f"Single-platform guard triggered: player Y={py:.1f} dropped below target Y={ty:.1f} "
            f"without a bridging rope. Bot safely paused."
        )
        if config.get("safety.player_alert.alert_sound", True) and sys.platform == "win32":
            try:
                import winsound
                winsound.Beep(650, 350)
            except Exception:
                pass
        event_bus.publish(
            BotStatusChangedEvent(
                is_running=True,
                routine_name=getattr(routine, "name", "") if routine is not None else "",
                current_step=getattr(routine, "index", 0) if routine is not None else 0,
                status_text="Paused (Platform Drop Guard)",
            )
        )

    def _progress_routine(
        self,
        can_advance: Optional[Callable[[], bool]] = None,
        *,
        walk_budget_ms: float | None = None,
        hold_walk: Callable[[str | None, float], None] | None = None,
    ) -> None:
        routine: Routine = context.routine
        if not routine or len(routine) == 0:
            return

        # Record current position in layout quadtree
        if config.get("navigation.record_layout", True) and context.layout:
            context.layout.add(context.player_pos[0], context.player_pos[1])

        current_elem = routine[routine.index]

        if isinstance(current_elem, Point):
            px, py = context.player_pos
            tx, ty = current_elem.x, current_elem.y

            if config.get("navigation.single_platform_guard", True) and (px > 0.0 or py > 0.0):
                drop_tol = float(config.get("navigation.platform_drop_tolerance", 16.0))
                if (py - ty) > drop_tol and Move._find_climb_rope(px, py, tx, ty) is None:
                    self._trigger_platform_drop_guard(routine, py, ty)
                    return

            dist = math.hypot(px - tx, py - ty)
            tol = config.get("navigation.move_tolerance", 3.5)

            if dist <= tol:
                # Arrived at point
                if current_elem.adjust:
                    Adjust(tx, ty, self.input_ctrl, physics=self.physics).execute()

                # Execute bound skills/actions
                current_elem.execute()
                self._stationary_attack_count = 0
                context.last_move_time = time.time()

                if can_advance is None or can_advance():
                    reached = routine.index + 1
                    routine.step()
                    if can_advance is None and config.get("navigation.decision_preview.enabled", False):
                        logger.info("Routine reached waypoint %d at minimap position %s", reached, (px, py))
            else:
                # Move towards point
                if hold_walk is not None:
                    dx = tx - px
                    if abs(dx) > tol:
                        hold_walk("right" if dx > 0 else "left", abs(dx) - tol * 0.5)
                    else:
                        hold_walk(None, 0.0)
                    return
                move = Move(tx, ty, self.input_ctrl, physics=self.physics)
                if walk_budget_ms is None:
                    move.execute()
                else:
                    move.execute(walk_budget_ms=walk_budget_ms)
        else:
            # Control flow instruction (Jump, Label, Setting, Wait)
            current_elem.execute()
            routine.step()

    def _get_player_screen_anchor(self) -> Tuple[float, float]:
        """Return camera-estimated player screen position, falling back to configured screen ratio."""
        return resolve_player_screen_anchor()

    def _is_mob_in_reach(self, mob: DetectionBox, anchor: Tuple[float, float]) -> bool:
        """Check edge-to-edge overlap between mob bbox and player skill reach box."""
        psx, psy = anchor
        reach_x = float(config.get("combat.attack_reach_x", 135.0))
        reach_up = float(config.get("combat.attack_reach_up", 90.0))
        reach_down = float(config.get("combat.attack_reach_down", 55.0))
        x1, y1, x2, y2 = mob.bbox
        return (
            x2 >= (psx - reach_x)
            and x1 <= (psx + reach_x)
            and y2 >= (psy - reach_up)
            and y1 <= (psy + reach_down)
        )

    def _should_use_sub_attack_finisher(self, target_mob: DetectionBox) -> bool:
        """
        Decide whether to finish off `target_mob` with the secondary attack hotkey:
        1. Visual overhead mob HP bar ratio <= `combat.finisher.hp_threshold_pct`, OR
        2. Hit-count fallback after `combat.finisher.after_primary_hits` consecutive primary hits
           without an overhead bar readable.
        """
        if not bool(config.get("combat.finisher.enabled", False)):
            return False

        hp_ratio = detect_mob_hp_ratio(context.latest_frame, target_mob)
        if hp_ratio is not None:
            thresh_pct = float(config.get("combat.finisher.hp_threshold_pct", 25.0))
            return (hp_ratio * 100.0) <= thresh_pct

        after_hits = max(1, int(config.get("combat.finisher.after_primary_hits", 2)))
        return self._consecutive_primary_hits >= after_hits

    def resolve_attack_facing(
        self,
        dx_screen: float,
        target_mob: Optional[DetectionBox] = None,
        record: bool = True,
    ) -> Optional[str]:
        """
        Determine required horizontal facing direction ('left' or 'right') before attacking `target_mob`.
        Uses a tight `combat.facing_deadzone_px` (default 3px) outside which direct sign decides side,
        and falls back cleanly inside overlap using prior track/cluster side memory or current facing.
        """
        deadzone = max(0.0, float(config.get("combat.facing_deadzone_px", 3.0)))
        cluster = self._item_cluster_key(target_mob) if target_mob is not None else None
        track_id = int(getattr(target_mob, "track_id", 0)) if target_mob is not None else 0

        if dx_screen < -deadzone:
            desired = "left"
        elif dx_screen > deadzone:
            desired = "right"
        else:
            prev_side: Optional[str] = None
            if track_id > 0 and track_id in self._track_last_dx:
                prev_dx = self._track_last_dx[track_id]
                if abs(prev_dx) > 0.5:
                    prev_side = "right" if prev_dx > 0.0 else "left"
            if prev_side is None and cluster is not None:
                prev_side = self._last_target_side.get(cluster)
            if prev_side in ("left", "right"):
                desired = prev_side
            elif context.facing_direction in ("left", "right"):
                desired = context.facing_direction
            else:
                desired = "right" if dx_screen >= 0.0 else "left"

        if record and abs(dx_screen) > deadzone:
            if track_id > 0:
                if len(self._track_last_dx) > 64:
                    self._track_last_dx.clear()
                self._track_last_dx[track_id] = float(dx_screen)
            if cluster is not None:
                if len(self._last_target_side) > 64:
                    self._last_target_side.clear()
                self._last_target_side[cluster] = desired
        return desired

    def _execute_attack_on_target(self, target_mob: DetectionBox, now: float, use_finisher: bool) -> None:
        """Turn toward `target_mob` before attacking, wait settle delay on turn, and fire attack."""
        psx, _ = self._get_player_screen_anchor()
        if self._last_target_center is not None:
            shift = math.hypot(
                target_mob.center[0] - self._last_target_center[0],
                target_mob.center[1] - self._last_target_center[1],
            )
            if shift > 110.0:
                self._consecutive_primary_hits = 0
        self._last_target_center = target_mob.center

        dx_screen = float(target_mob.center[0] - psx)
        desired_dir = self.resolve_attack_facing(dx_screen, target_mob=target_mob, record=True)

        if desired_dir is not None and context.facing_direction != desired_dir:
            dir_key = str(config.get(f"keybindings.{desired_dir}", desired_dir))
            self.input_ctrl.press(dir_key, down_time=0.04)
            turn_delay_ms = max(0.0, float(config.get("combat.turn_before_attack_delay_ms", 45.0)))
            if turn_delay_ms > 0.0:
                time.sleep(turn_delay_ms / 1000.0)
            context.set_facing(desired_dir, source="input")
            if self.physics is not None:
                self.physics.facing = desired_dir

        executed = False
        if use_finisher:
            if self.command_book is not None:
                executed = self.command_book.execute("subattack")
            if not executed:
                sub_key = str(config.get("keybindings.sub_attack", "c"))
                self.input_ctrl.press(sub_key)
            self._consecutive_primary_hits = 0
        else:
            if self.command_book is not None:
                action_name = self.command_book.resolve_attack_action()
                executed = self.command_book.execute(action_name)
                if not executed and action_name != "attack":
                    executed = self.command_book.execute("attack")
            if not executed:
                attack_key = str(config.get("keybindings.attack", "ctrl"))
                self.input_ctrl.press(attack_key)
            self._consecutive_primary_hits += 1

        self.last_hunt_time = now
        self._stationary_attack_count += 1
        context.last_move_time = now

        cluster = self._item_cluster_key(target_mob)
        confirmed_mob = (
            target_mob.hp_ratio is not None
            or target_mob.status == "hp_bar_locked"
            or bool(getattr(target_mob, "is_moving_x", False))
        )
        st = self._unresponsive_target_state
        dx_origin = abs(float(target_mob.center[0]) - float(st.get("origin_x", target_mob.center[0])))
        if st.get("cluster") == cluster and dx_origin <= 20.0 and not (st.get("confirmed_mob", False) and not confirmed_mob):
            if dx_origin >= 5.0:
                confirmed_mob = True
            st["hits"] = int(st.get("hits", 0)) + 1
            st["confirmed_mob"] = bool(st.get("confirmed_mob", False)) or confirmed_mob
            st["track_id"] = int(target_mob.track_id)
        else:
            self._unresponsive_target_state = {
                "cluster": cluster,
                "origin_x": float(target_mob.center[0]),
                "hits": 1,
                "confirmed_mob": confirmed_mob,
                "track_id": int(target_mob.track_id),
            }

    def find_routine_combat_target(self, now: float) -> Optional[DetectionBox]:
        """Choose a reachable, responsive target or leave the tick to patrol."""
        anchor = self._get_player_screen_anchor()
        mobs = self._resolve_active_mobs(anchor[0], anchor[1], now)
        if not mobs:
            self._stationary_attack_count = 0
            self._consecutive_primary_hits = 0
            self._last_target_center = None
            return None

        hittable = [
            m
            for m in mobs
            if self._is_mob_in_reach(m, anchor)
            and not self._is_mob_blacklisted_or_unresponsive(m, now, allow_finisher_streak=True)
        ]
        if not hittable:
            self._stationary_attack_count = 0
            self._consecutive_primary_hits = 0
            self._last_target_center = None
            return None

        max_attacks = int(config.get("combat.max_stationary_attacks", 4))
        if max_attacks > 0 and self._stationary_attack_count >= max_attacks:
            self._stationary_attack_count = 0
            self._consecutive_primary_hits = 0
            return None

        psx, _ = anchor
        return min(
            hittable,
            key=lambda m: (
                0 if (m.hp_ratio is not None or m.status == "hp_bar_locked") else 1,
                abs(m.center[0] - psx),
            ),
        )

    def attack_routine_target(self, target: DetectionBox, now: float) -> bool:
        """Run an attack command if the cooldown has elapsed."""
        cooldown = float(config.get("combat.attack_cooldown_sec", 0.45))
        if now - self.last_hunt_time < cooldown:
            return False
        self._execute_attack_on_target(target, now, use_finisher=self._should_use_sub_attack_finisher(target))
        return True

    def _try_engage_nearby_mobs(self) -> bool:
        """Engage a mob only if its bbox intersects weapon reach; otherwise resume cruising."""
        now = time.time()
        target = self.find_routine_combat_target(now)
        if target is None:
            return False
        self.attack_routine_target(target, now)
        return True

    def _handle_rune_priority(self) -> None:
        """Move towards the rune position."""
        rx, ry = context.rune_pos
        px, py = context.player_pos
        dist = math.hypot(px - rx, py - ry)
        tol = config.get("navigation.move_tolerance", 3.5)

        if dist > tol:
            Move(rx, ry, self.input_ctrl, physics=self.physics).execute()
        else:
            # Reached rune -> trigger interact
            interact_key = config.get("keybindings.interact", "space")
            self.input_ctrl.press(interact_key, down_time=0.2)
            context.last_move_time = time.time()
            time.sleep(0.5)
