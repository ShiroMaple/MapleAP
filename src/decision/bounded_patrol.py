"""Minimap-bounded patrol policy for single-platform same-floor mode.

Keeps horizontal movement, patrol sweeps, drop pickups, occlusion probes,
turns, and autonomous ledge crossings inside the user-configured minimap bounds
while leaving central combat and jump-throws untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from math import isfinite
from typing import Any, Optional

from src.decision.ledge_move import LEDGE_HOP_REASONS, LEDGE_MOVE_REASONS
from src.decision.map_review import MapReview
from src.decision.minimap_scroll import TerrainReference, rejected
from src.decision.player_evidence import PlayerEvidence
from src.decision.v09 import command

logger = logging.getLogger("MSAP.Decision.BoundedPatrol")

_SIDES = ("left", "right")
_POSITIVE_SETTINGS = (
    "recover_timeout_sec",
    "lost_timeout_sec",
    "same_layer_y_px",
    "pixels_per_minimap_px",
)
_NON_NEG_SETTINGS = ("turn_margin_px",)
_OPTIONAL_POSITIVE = ("min_width_px", "editor_timeout_sec", "terrain_retry_sec")
_OPTIONAL_NON_NEG = ("start_y_tolerance_px", "default_tolerance_px", "max_tolerance_px", "jump_rise_px")

_CLEARED_MOVE_KEYS = ("step_side", "probe_room", "edge_turn", "drop_x")
_LEDGE_ROW_KEYS = (
    "ledge_token",
    "ledge_kind",
    "ledge_dest",
    "ledge_step_x",
    "ledge_landing",
    "ledge_sig",
    "ledge_distance",
    "ledge_need_turn",
)
_TURN_AROUND_REASONS = frozenset(("explore", "local_patrol_bias", "sweep", "distant"))
_OUTSIDE_STATES = frozenset(("outside_left", "outside_right", "exceeded_left", "exceeded_right"))
_SAFE_ZONE_STATES = frozenset(("inside", "near_left", "near_right"))
_MOVE_MEMORY_REASONS = frozenset((
    "explore",
    "local_patrol_bias",
    "approach",
    "distant",
    "sweep",
    "approach_drop",
    "bounds_return",
    "reposition",
    "knockback_step",
))
_MR_POSITIVE_KEYS = ("pulse_sec", "stuck_timeout_sec", "stuck_min_move_px")
_MR_NON_NEG_KEYS = ("move_memory_sec", "edge_margin_px")


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and isfinite(float(value))
    )


def _validate_xy(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{label} must be a 2-element (x, y) sequence")
    x, y = value
    if not (_is_finite_number(x) and _is_finite_number(y)):
        raise ValueError(f"{label} coordinates must be finite numbers")
    return float(x), float(y)


def validate_minimap_recovery_cfg(raw: Any) -> Optional[dict[str, Any]]:
    """Validate optional minimap_recovery profile settings; return None when absent/disabled."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("patrol_bounds.minimap_recovery must be a mapping")
    enabled = raw.get("enabled")
    if type(enabled) is not bool:
        raise ValueError("Invalid patrol_bounds.minimap_recovery.enabled")
    if not enabled:
        return None
    out: dict[str, Any] = {"enabled": True}
    for key in _MR_POSITIVE_KEYS:
        val = raw.get(key)
        if not _is_finite_number(val) or float(val) <= 0.0:
            raise ValueError(f"Invalid positive float patrol_bounds.minimap_recovery.{key}")
        out[key] = float(val)
    for key in _MR_NON_NEG_KEYS:
        val = raw.get(key)
        if not _is_finite_number(val) or float(val) < 0.0:
            raise ValueError(f"Invalid non-negative float patrol_bounds.minimap_recovery.{key}")
        out[key] = float(val)
    max_pulses = raw.get("max_pulses", 0)
    if type(max_pulses) is not int or max_pulses < 0:
        raise ValueError("Invalid non-negative int patrol_bounds.minimap_recovery.max_pulses")
    out["max_pulses"] = max_pulses
    return out


def _validate_settings(settings: dict) -> dict[str, Any]:
    if not isinstance(settings, dict):
        raise ValueError("patrol_bounds settings must be a mapping")
    if "enabled" in settings:
        if type(settings["enabled"]) is not bool:
            raise ValueError("Invalid patrol_bounds.enabled")
        if not settings["enabled"]:
            raise ValueError("patrol_bounds must be enabled")
    out: dict[str, Any] = {}
    for key in _POSITIVE_SETTINGS:
        val = settings.get(key)
        if not _is_finite_number(val) or float(val) <= 0.0:
            raise ValueError(f"Invalid positive float patrol_bounds.{key}")
        out[key] = float(val)
    for key in _NON_NEG_SETTINGS:
        val = settings.get(key)
        if not _is_finite_number(val) or float(val) < 0.0:
            raise ValueError(f"Invalid non-negative float patrol_bounds.{key}")
        out[key] = float(val)
    for key in _OPTIONAL_POSITIVE:
        if key in settings and settings[key] is not None:
            val = settings[key]
            if not _is_finite_number(val) or float(val) <= 0.0:
                raise ValueError(f"Invalid positive float patrol_bounds.{key}")
            out[key] = float(val)
    for key in _OPTIONAL_NON_NEG:
        if key in settings and settings[key] is not None:
            val = settings[key]
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ValueError(f"Invalid non-negative float patrol_bounds.{key}")
            out[key] = float(val)
    if "minimap_recovery" in settings:
        out["minimap_recovery"] = validate_minimap_recovery_cfg(settings["minimap_recovery"])
    if "enabled" in settings:
        out["enabled"] = True
    return out


def _validate_bounds(bounds: Any) -> tuple[float, float, float, float]:
    vals = []
    for attr in ("left", "right", "y", "tolerance"):
        if not hasattr(bounds, attr):
            raise ValueError(f"bounds missing required attribute: {attr}")
        val = getattr(bounds, attr)
        if not _is_finite_number(val):
            raise ValueError(f"bounds.{attr} must be a finite number")
        vals.append(float(val))
    left, right, y, tol = vals
    if not left < right:
        raise ValueError("bounds.left must be less than bounds.right")
    if tol < 0.0:
        raise ValueError("bounds.tolerance must be non-negative")
    return left, right, y, tol


def _opposite(side: str) -> str:
    return "right" if side == "left" else "left"


def _clear_combat_and_move_flags(row: dict) -> None:
    row.update(eligible=False, stationary=False, close_throw=False, combat_lock=False)
    for key in _CLEARED_MOVE_KEYS:
        row.pop(key, None)


def _is_home_return(pipe: Any, row: dict) -> tuple[bool, Optional[str]]:
    route = getattr(pipe, "route", None)
    hr = getattr(route, "home_return", None)
    hr_active = bool(hr is not None and getattr(hr, "active", False))
    hr_side = getattr(hr, "side", None) if hr_active else None
    reason = row.get("reason")
    hr_row = (
        row.get("home_return") is not None
        or row.get("phase") == "home_return"
        or (isinstance(reason, str) and reason.startswith("home_return_"))
    )
    return (hr_active or hr_row), (hr_side if hr_side in _SIDES else None)


def _deadline_expired(pipe: Any, captured: float) -> bool:
    route = getattr(pipe, "route", None)
    deadline = getattr(route, "deadline", None) if route is not None else None
    return deadline is not None and _is_finite_number(deadline) and captured >= float(deadline)


def _has_credible_footing(pipe: Any, row: dict, side: str, *, confirmed_return=False) -> bool:
    if side not in _SIDES:
        return False
    if row.get("position") is None or row.get("head_only") or row.get("camera_rebuilding"):
        return False
    # Returning toward a measured interior needs a direction of travel, not
    # the character's facing. A back-facing (rope) reading still vetoes it.
    if row.get("facing") not in _SIDES and not (confirmed_return and row.get("facing") is None):
        return False
    if getattr(pipe, "rebuilding", False):
        return False
    scene = getattr(pipe, "scene", None)
    if scene is not None and getattr(scene, "pending_since", None) is not None:
        return False
    cam_view = (row.get("camera") or {}).get("view")
    if cam_view not in ("stable", "shift"):
        return False
    ref = row.get("platform")
    if not isinstance(ref, dict):
        return False
    left, x, right = ref.get("left"), ref.get("x"), ref.get("right")
    if not (_is_finite_number(left) and _is_finite_number(x) and _is_finite_number(right)):
        return False
    if not (float(left) < float(x) < float(right)):
        return False
    policy = getattr(pipe, "policy", None)
    margin = float(getattr(getattr(policy, "cfg", None), "margin", 0.0))
    room = (float(x) - float(left)) if side == "left" else (float(right) - float(x))
    return room > margin


def _turn_search_inward(pipe: Any, bad_side: str, inward: str, *, clear_goal: bool = False) -> None:
    search = getattr(pipe, "search", None)
    if search is None:
        return
    if clear_goal and hasattr(search, "goal"):
        search.goal = None
    visited = getattr(search, "visited", None)
    if isinstance(visited, set) and bad_side in _SIDES:
        visited.add(bad_side)
    if hasattr(search, "direction"):
        search.direction = inward
    if hasattr(search, "edge_frames"):
        search.edge_frames = 0
    if hasattr(search, "leg"):
        search.leg = None
    reset_leg = getattr(search, "_reset_leg", None)
    if callable(reset_leg):
        reset_leg()


def _reset_search_for_return(pipe: Any, inward: str) -> None:
    search = getattr(pipe, "search", None)
    if search is None:
        return
    reset = getattr(search, "reset", None)
    if callable(reset):
        reset()
    if hasattr(search, "direction"):
        search.direction = inward


def _reset_pickup(pipe: Any) -> None:
    search = getattr(pipe, "search", None)
    pickup = getattr(search, "pickup", None) if search is not None else None
    reset = getattr(pickup, "reset", None) if pickup is not None else None
    if callable(reset):
        reset()


def _reset_occlusion_probe(pipe: Any) -> None:
    occ = getattr(pipe, "occlusion", None)
    reset = getattr(occ, "reset", None) if occ is not None else None
    if callable(reset):
        reset()
    if hasattr(pipe, "probing_until"):
        pipe.probing_until = float("-inf")


def _rollback_ledge(pipe: Any, row: dict, *, is_hop: bool) -> None:
    route = getattr(pipe, "route", None)
    ledge = getattr(route, "ledge", None) if route is not None else None
    fb = getattr(route, "ledge_feedback", None) if route is not None else None
    token = row.get("ledge_token")
    if is_hop:
        if fb is not None:
            pending = getattr(fb, "pending", None)
            if pending is not None and (token is None or getattr(pending, "token", None) == token):
                fb.pending = None
            clear_approaches = getattr(fb, "clear_approaches", None)
            if callable(clear_approaches):
                clear_approaches()
        if ledge is not None and getattr(ledge, "active", False):
            if hasattr(ledge, "attempts"):
                ledge.attempts = max(0, int(ledge.attempts) - 1)
            reset_active = getattr(ledge, "reset_active", None)
            if callable(reset_active):
                reset_active()
        if route is not None and getattr(route, "phase", None) == "ledge":
            route.phase = "combat"
        if row.get("phase") == "ledge":
            row["phase"] = "combat"
    else:
        if fb is not None:
            clear_approaches = getattr(fb, "clear_approaches", None)
            if callable(clear_approaches):
                clear_approaches()
        if ledge is not None:
            clear_pending = getattr(ledge, "_clear_pending", None)
            if callable(clear_pending):
                clear_pending()
    for key in _LEDGE_ROW_KEYS:
        row.pop(key, None)


def _keep_standing_attack(row: dict) -> None:
    row["stationary"] = True
    row["close_throw"] = False
    if row.get("reason") == "stationary":
        # Prevent PriorityExecutor.stationary_attack from reusing burst_anchor to jump.
        row["reason"] = "bounds_stationary"
    if row.get("action") == "attack" and not row.get("supply"):
        row["combat_lock"] = True


def _is_facing_eligible_attack(row: dict) -> bool:
    side = row.get("side")
    return (
        row.get("action") in ("attack", "wait")
        and row.get("eligible") is True
        and side in _SIDES
        and row.get("facing") == side
        and not row.get("travel")
        and not row.get("head_only")
    )


@dataclass(frozen=True)
class MinimapEvidence:
    """Single-source-of-truth read-only minimap classification against user bounds."""

    status: str
    evidence: str
    reason: str
    xy: Optional[tuple[float, float]] = None
    allowed: tuple[str, ...] = ()
    inward: Optional[str] = None
    off_layer: bool = False
    terrain: Optional[dict] = None

    def allows(self, side: Any) -> bool:
        return side in _SIDES and side in self.allowed

    def in_safe_zone(self, side: Any) -> bool:
        return (
            self.evidence == "direct"
            and self.status in _SAFE_ZONE_STATES
            and not self.off_layer
            and self.allows(side)
        )

    def to_log(self) -> dict[str, Any]:
        return {
            **({"minimap_terrain": self.terrain} if self.terrain is not None else {}),
            "status": self.status,
            "evidence": self.evidence,
            "reason": self.reason,
            "xy": [self.xy[0], self.xy[1]] if self.xy is not None else None,
            "allowed": list(self.allowed),
            "inward": self.inward,
        }


def classify_minimap_sample(
    reader: Any,
    ref_sample: Any,
    frame: Any,
    bounds_tuple: tuple[float, float, float, float],
    turn_margin: float,
    same_layer_y: float,
    *,
    terrain: Optional[TerrainReference] = None,
) -> MinimapEvidence:
    """Read and classify the minimap once without mutating any patrol or lease state."""
    sample = reader.read(frame)
    registered = getattr(reader, "is_route_map", False) is True
    if registered and sample is None:
        trace = dict(reader.trace)
        status = "map_mismatch" if trace["reason"] == "map_mismatch" else "terrain_uncertain"
        return MinimapEvidence(status, "hard_veto", trace["reason"], terrain=trace)
    if sample is None:
        if terrain is not None:
            return MinimapEvidence("terrain_uncertain", "hard_veto", "minimap_lost",
                                   terrain=rejected("minimap_lost"))
        return MinimapEvidence(status="lost", evidence="missing", reason="minimap_lost")
    raw_xy = getattr(sample, "xy", None)
    try:
        xy = _validate_xy(raw_xy, "sample.xy") if raw_xy is not None else None
    except ValueError:
        xy = None
    if not reader.same_map(ref_sample, sample):
        return MinimapEvidence(
            status="map_mismatch",
            evidence="hard_veto",
            reason="map_mismatch",
            xy=xy,
            terrain=rejected("map_mismatch", sample) if terrain is not None else None,
        )
    if xy is None:
        if terrain is not None:
            return MinimapEvidence("terrain_uncertain", "hard_veto", "minimap_lost",
                                   terrain=rejected("minimap_lost"))
        return MinimapEvidence(status="lost", evidence="missing", reason="minimap_lost")
    trace = dict(reader.trace) if registered else None
    if terrain is not None:
        trace = terrain.align(sample)
        if trace["corrected_x"] is None:
            return MinimapEvidence("terrain_uncertain", "hard_veto", trace["reason"], terrain=trace)
        xy = (trace["corrected_x"], xy[1])

    left, right, y, tol = bounds_tuple
    mx, my = xy
    inward = "right" if mx < left else ("left" if mx > right else None)
    if abs(my - y) > same_layer_y:
        return MinimapEvidence(
            status="off_layer",
            evidence="hard_veto",
            reason="off_layer",
            xy=xy,
            allowed=(),
            inward=inward,
            off_layer=True,
            terrain=trace,
        )
    result = _horizontal_evidence(xy, bounds_tuple, turn_margin)
    return replace(result, terrain=trace) if trace is not None else result


def _horizontal_evidence(xy, bounds, margin) -> MinimapEvidence:
    """One direction policy for fast checks and complete decisions."""
    x, _ = xy
    left, right, _, tol = bounds
    if x < left:
        status = "exceeded_left" if x < left - tol else "outside_left"
    elif x > right:
        status = "exceeded_right" if x > right + tol else "outside_right"
    elif x <= left + margin and x >= right - margin:
        return MinimapEvidence("narrow", "direct", "narrow_bounds", xy)
    elif x <= left + margin:
        status = "near_left"
    elif x >= right - margin:
        status = "near_right"
    else:
        return MinimapEvidence("inside", "direct", "ok", xy, _SIDES)
    inward = "right" if x <= left + margin and x <= right else "left"
    return MinimapEvidence(status, "direct", status, xy, (inward,), inward)


class MinimapRecovery:
    """Direct yellow-dot horizontal recovery while nameplate localization is lost."""

    def __init__(self, bounds_tuple: tuple[float, float, float, float], turn_margin: float, cfg: dict[str, Any]) -> None:
        self.left, self.right, self.y, self.tolerance = bounds_tuple
        self.turn_margin = float(turn_margin)
        self.cfg = dict(cfg)
        self.pulse_sec = float(cfg["pulse_sec"])
        self.move_memory_sec = float(cfg["move_memory_sec"])
        self.edge_margin = float(cfg["edge_margin_px"])
        self.stuck_timeout_sec = float(cfg["stuck_timeout_sec"])
        self.stuck_min_move_px = float(cfg["stuck_min_move_px"])
        self.max_pulses = int(cfg["max_pulses"])

        self._last_move_dir: Optional[str] = None
        self._last_move_at: Optional[float] = None
        self._edge_blocked: set[str] = set()
        self._edge_blocked_at: Optional[float] = None
        self._reset_episode()

    def _reset_episode(self) -> None:
        self._active = False
        self._side: Optional[str] = None
        self._pick_source: Optional[str] = None
        self._started_at: Optional[float] = None
        self._progress_x: Optional[float] = None
        self._progress_at: Optional[float] = None
        self._reversals = 0
        self._halted_reason: Optional[str] = None
        self._pulse_count = 0

    def _payload(
        self,
        status: str,
        evidence: str,
        source: str,
        reason: str,
        captured: float,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "status": status,
            "evidence": evidence,
            "source": source,
            "reason": reason,
            "side": self._side,
            "reversals": self._reversals,
            "pulse_count": self._pulse_count,
        }
        if self._started_at is not None:
            info["elapsed_sec"] = round(max(0.0, captured - self._started_at), 3)
        if self._progress_at is not None:
            info["stuck_sec"] = round(max(0.0, captured - self._progress_at), 3)
        return info

    def halt_episode(self, reason: str, captured: float) -> None:
        if self._active and self._halted_reason is None:
            self._halted_reason = reason
            logger.info(
                "minimap_recovery halt reason=%s evidence=hard_veto source=minimap side=%s elapsed=%.3f",
                reason,
                self._side,
                max(0.0, captured - (self._started_at if self._started_at is not None else captured)),
            )

    def pause_stuck_clock(self) -> None:
        self._progress_at = None

    def observe_frame(self, pipe: Any, row: dict, state: "_FrameState", captured: float) -> None:
        if row.get("position") is not None:
            if self._active:
                logger.info(
                    "minimap_recovery recovered side=%s pulses=%d reversals=%d elapsed=%.3f",
                    self._side,
                    self._pulse_count,
                    self._reversals,
                    max(0.0, captured - (self._started_at if self._started_at is not None else captured)),
                )
            # Even a refused first step ends when main localization returns.
            if self._active or self._halted_reason is not None:
                self._reset_episode()
            if not row.get("head_only") and not row.get("camera_rebuilding"):
                ref = row.get("platform")
                reason = row.get("reason")
                if isinstance(ref, dict) and all(_is_finite_number(ref.get(k)) for k in ("left", "x", "right")):
                    lx, x, rx = float(ref["left"]), float(ref["x"]), float(ref["right"])
                    if lx < x < rx:
                        blocked: set[str] = set()
                        margin = float(getattr(getattr(getattr(pipe, "policy", None), "cfg", None), "margin", 0.0))
                        if x - lx <= margin:
                            blocked.add("left")
                        if rx - x <= margin:
                            blocked.add("right")
                        if reason == "edge_guard" and row.get("side") in _SIDES:
                            blocked.add(row["side"])
                        self._edge_blocked = blocked
                        self._edge_blocked_at = captured if blocked else None
                elif reason == "edge_guard" and row.get("side") in _SIDES:
                    self._edge_blocked = {row["side"]}
                    self._edge_blocked_at = captured
                elif self._edge_blocked_at is not None and not (0.0 <= captured - self._edge_blocked_at <= self.move_memory_sec):
                    self._edge_blocked = set()
                    self._edge_blocked_at = None

                action = row.get("action")
                if (
                    row.get("phase") == "combat"
                    and not row.get("travel")
                    and not row.get("supply")
                    and action in _SIDES
                    and row.get("side") == action
                    and reason in _MOVE_MEMORY_REASONS
                    and action in state.allowed
                    and action not in self._edge_blocked
                ):
                    self._last_move_dir = action
                    self._last_move_at = captured
                elif reason == "edge_guard" and row.get("side") == self._last_move_dir:
                    self._last_move_dir = None
                    self._last_move_at = None
            return

        if row.get("supply"):
            self.pause_stuck_clock()
        elif state.stop_reason is not None:
            self.halt_episode(str(state.stop_reason), captured)
        elif state.state == "occluded":
            self.halt_episode("minimap_lost", captured)
        elif state.off_layer:
            self.halt_episode("off_layer", captured)

    def _pause_row(self, row: dict, pause_reason: str, status: str, evidence: str, source: str, reason: str, captured: float) -> dict[str, Any]:
        row.update(command("pause", pause_reason))
        _clear_combat_and_move_flags(row)
        row["travel"] = False
        return self._payload(status, evidence, source, reason, captured)

    def step(self, pipe: Any, row: dict, state: "_FrameState", captured: float) -> dict[str, Any]:
        if row.get("phase") != "combat" or row.get("travel") or row.get("head_only") or row.get("camera_rebuilding") or row.get("facing") == "back":
            self.pause_stuck_clock()
            return self._payload("blocked", "hard_veto", "guard", "non_combat_or_pose", captured)
        if getattr(pipe, "rebuilding", False):
            self.pause_stuck_clock()
            return self._payload("blocked", "hard_veto", "guard", "rebuilding", captured)
        scene = getattr(pipe, "scene", None)
        if scene is not None and getattr(scene, "pending_since", None) is not None:
            self.pause_stuck_clock()
            return self._payload("blocked", "missing", "guard", "camera_recovery", captured)
        cam_view = (row.get("camera") or {}).get("view")
        if cam_view not in ("stable", "shift"):
            self.pause_stuck_clock()
            return self._payload("blocked", "missing", "guard", f"camera_{cam_view or 'unknown'}", captured)
        if state.xy is None:
            self.halt_episode("minimap_lost", captured)
            return self._pause_row(row, "bounds_occluded", "stopped", "missing", "minimap", "minimap_lost", captured)

        if self._halted_reason is not None:
            pause_reason = "minimap_recovery_stuck" if self._halted_reason == "stuck" else "minimap_recovery_stopped"
            ev = "direct" if self._halted_reason == "stuck" else "hard_veto"
            return self._pause_row(row, pause_reason, "stopped", ev, "minimap_recovery", self._halted_reason, captured)

        if not self._active and self._edge_blocked_at is not None and not (0.0 <= captured - self._edge_blocked_at <= self.move_memory_sec):
            self._edge_blocked = set()
            self._edge_blocked_at = None

        mx, _ = state.xy
        eff_margin = max(self.turn_margin, self.edge_margin)
        left_room = mx - (self.left + eff_margin)
        right_room = (self.right - eff_margin) - mx
        if state.state in _OUTSIDE_STATES:
            allowed = [s for s in state.allowed if s not in self._edge_blocked]
        else:
            allowed = [
                s for s in state.allowed
                if s not in self._edge_blocked and ((left_room > 0.0) if s == "left" else (right_room > 0.0))
            ]

        if not self._active:
            if not allowed:
                self._halted_reason = "no_safe_side"
                logger.info("minimap_recovery stop reason=no_safe_side xy=%s edge_blocked=%s", state.xy, sorted(self._edge_blocked))
                return self._pause_row(row, "minimap_recovery_stopped", "stopped", "direct", "minimap_bounds", "no_safe_side", captured)
            if len(allowed) == 1:
                side, source = allowed[0], "inward_edge"
            elif (
                self._last_move_dir in allowed
                and self._last_move_at is not None
                and 0.0 <= captured - self._last_move_at <= self.move_memory_sec
            ):
                side, source = self._last_move_dir, "last_move_dir"
            else:
                side = "right" if right_room >= left_room else "left"
                source = "larger_space"
            self._active = True
            self._side = side
            self._pick_source = source
            self._started_at = captured
            self._progress_x = mx
            self._progress_at = captured
            self._reversals = 0
            self._pulse_count = 0
            logger.info(
                "minimap_recovery start side=%s source=%s evidence=direct xy=%s allowed=%s",
                side, source, state.xy, allowed,
            )
        else:
            if self._side not in allowed:
                inward_cand = (
                    state.inward
                    if state.inward in allowed and state.inward != self._side
                    else (allowed[0] if len(allowed) == 1 and allowed[0] != self._side else None)
                )
                if inward_cand is not None and self._reversals == 0:
                    self._side = inward_cand
                    self._pick_source = "boundary_turn_inward"
                    self._reversals += 1
                    self._progress_x = mx
                    self._progress_at = captured
                    logger.info(
                        "minimap_recovery turn_inward side=%s xy=%s reversals=%d",
                        inward_cand, state.xy, self._reversals,
                    )
                else:
                    reason = "reversal_limit" if self._reversals >= 1 and allowed else "no_safe_side"
                    self._halted_reason = reason
                    logger.info(
                        "minimap_recovery stop reason=%s side=%s xy=%s allowed=%s",
                        reason, self._side, state.xy, allowed,
                    )
                    return self._pause_row(row, "minimap_recovery_stopped", "stopped", "direct", "minimap_bounds", reason, captured)
            if self._progress_at is None or self._progress_x is None:
                self._progress_x = mx
                self._progress_at = captured
            else:
                sign = 1.0 if self._side == "right" else -1.0
                moved = (mx - self._progress_x) * sign
                if moved >= self.stuck_min_move_px:
                    self._progress_x = mx
                    self._progress_at = captured
                elif captured >= self._progress_at + self.stuck_timeout_sec:
                    self._halted_reason = "stuck"
                    logger.info(
                        "minimap_recovery stop reason=stuck side=%s xy=%s moved=%.2f elapsed=%.3f",
                        self._side, state.xy, moved, captured - self._progress_at,
                    )
                    return self._pause_row(row, "minimap_recovery_stuck", "stopped", "direct", "minimap_recovery", "stuck", captured)

        if self.max_pulses > 0 and self._pulse_count >= self.max_pulses:
            self._halted_reason = "max_pulses"
            logger.info("minimap_recovery stop reason=max_pulses side=%s pulses=%d", self._side, self._pulse_count)
            return self._pause_row(row, "minimap_recovery_stopped", "stopped", "direct", "minimap_recovery", "max_pulses", captured)

        grace = float(getattr(getattr(getattr(pipe, "policy", None), "cfg", None), "grace", 0.0))
        if grace <= 0.0:
            grace = self.pulse_sec
        route = getattr(pipe, "route", None)
        raw_deadline = getattr(route, "deadline", None) if route is not None else None
        deadline = float(raw_deadline) if _is_finite_number(raw_deadline) else float("inf")
        lost_at = getattr(pipe, "lost_at", None)
        rec_cfg = getattr(pipe, "recovery", None)
        rec_timeout = getattr(rec_cfg, "timeout_s", None)
        rec_deadline = (
            float(lost_at) + float(rec_timeout)
            if _is_finite_number(lost_at) and _is_finite_number(rec_timeout)
            else float("inf")
        )
        valid_until = min(captured + grace, deadline, rec_deadline)
        if valid_until <= captured:
            self._halted_reason = "recovery_timeout"
            return self._pause_row(row, "minimap_recovery_stopped", "stopped", "hard_veto", "timeout", "recovery_timeout", captured)

        # A long step can put the real glyphs outside the local search box.
        # Let the original multi-frame verifier finish before nudging the
        # player. This veto cannot extend the loss, stuck or input deadline.
        evidence = getattr(pipe, "_player_evidence", None)
        if isinstance(evidence, PlayerEvidence) and evidence.pending(scene, captured):
            return self._pause_row(row, "position_recovery", "blocked", "direct", "nameplate",
                                   "plate_pending", captured)

        self._pulse_count += 1
        row.update(command(self._side, "minimap_recovery", self._side), travel=True, valid_until=valid_until)
        _clear_combat_and_move_flags(row)
        return self._payload("moving", "direct", self._pick_source or "minimap", "ok", captured)


@dataclass
class _FrameState:
    captured: float
    xy: Optional[tuple[float, float]]
    state: str
    allowed: tuple[str, ...]
    reason: str
    stop_reason: Optional[str] = None
    inward: Optional[str] = None
    lost_sec: Optional[float] = None
    recover_sec: Optional[float] = None
    off_layer: bool = False
    hold_attack_ok: bool = False
    nameplate: bool = False
    bypass_safety: bool = False
    last_reason: Optional[str] = None
    recovery_done: bool = False
    recovery_info: Optional[dict[str, Any]] = None
    confirmed: bool = False
    return_side: Optional[str] = None

    def payload(self, bounds: tuple[float, float, float, float], reason: Optional[str] = None) -> dict[str, Any]:
        left, right, y, tol = bounds
        data: dict[str, Any] = {
            "xy": [self.xy[0], self.xy[1]] if self.xy is not None else None,
            "left": left,
            "right": right,
            "y": y,
            "tolerance": tol,
            "state": self.state,
            "allowed": list(self.allowed),
            "reason": self.reason if reason is None else reason,
        }
        if self.nameplate:
            data["source"] = "nameplate"
        if self.return_side:
            data["return_side"] = self.return_side
        if self.lost_sec is not None:
            data["lost_sec"] = self.lost_sec
        if self.recover_sec is not None:
            data["recover_sec"] = self.recover_sec
        if self.recovery_info is not None:
            data["minimap_recovery"] = self.recovery_info
        return data


class BoundedPatrol:
    """Enforce user-drawn minimap patrol bounds on each PriorityPlatform frame."""

    def __init__(self, reader: Any, sample: Any, bounds: Any, settings: dict, *, terrain=None) -> None:
        self.reader = reader
        self.sample = sample
        self.bounds = bounds
        self.settings = _validate_settings(settings)
        registered = getattr(reader, "is_route_map", False) is True
        self.terrain = None if registered else terrain or TerrainReference.capture(sample, settings.get("horizontal_scroll"))
        self.require_footing = registered or self.terrain is not None
        self.registered = registered
        self.review = MapReview(settings["map_review"]) if settings.get("map_review") else None
        self.platform_left, self.platform_right, self.y, self.tolerance = _validate_bounds(bounds)
        self.turn_margin = self.settings["turn_margin_px"]
        self.left, self.right = self.platform_left, self.platform_right
        inner = getattr(bounds, "patrol_left", None), getattr(bounds, "patrol_right", None)
        self.dual = inner != (None, None)
        if self.dual:
            self.left, self.right = _validate_xy(inner, "patrol interval")
            if not (self.platform_left < self.left < self.right < self.platform_right
                    and self.right - self.left > 2 * self.turn_margin):
                raise ValueError("Invalid nested patrol interval")
        self._bounds_tuple = self.left, self.right, self.y, self.tolerance
        self.same_layer_y = self.settings["same_layer_y_px"]
        height = getattr(bounds, "height_tolerance", None)
        if height is not None:
            if not _is_finite_number(height) or not 0 <= height <= settings["max_height_tolerance_px"]:
                raise ValueError("Invalid platform height tolerance")
            self.same_layer_y = height
        self.idle_width = settings.get("idle_width_px") if self.dual else None
        self.pickup_lock = settings.get("pickup_lock_sec", 0.0) if self.dual else 0.0
        self.recover_timeout = self.settings["recover_timeout_sec"]
        self.lost_timeout = self.settings["lost_timeout_sec"]
        self.lost_attack_timeout = settings.get("lost_attack_sec", self.lost_timeout)
        if not _is_finite_number(self.lost_attack_timeout) or self.lost_attack_timeout < 0:
            raise ValueError("Invalid lost_attack_sec")
        self.scale = self.settings["pixels_per_minimap_px"]

        if not hasattr(sample, "xy"):
            raise ValueError("sample missing required attribute: xy")
        sx, sy = _validate_xy(sample.xy, "sample.xy")
        from src.decision.platform_memory import PlatformMemory
        self.memory = PlatformMemory()
        self.endpoint = None
        if self.wait_when_clear is False:
            self.endpoint = "right" if self.right - sx >= sx - self.left else "left"
        self._support_y = sy
        self._last_off_layer = abs(sy - self.y) > self.same_layer_y
        self._last_in_bounds = (self.left <= sx <= self.right) and not self._last_off_layer
        self.lost_since: Optional[float] = None
        self._unlocated_since = None
        self._plate_anchor = None
        self.recover_since: Optional[float] = None
        self._prepared: Optional[_FrameState] = None
        self._return_side = None
        mr_cfg = self.settings.get("minimap_recovery")
        self.recovery: Optional[MinimapRecovery] = (
            MinimapRecovery(self._bounds_tuple, self.turn_margin, mr_cfg) if mr_cfg else None
        )

    @property
    def wait_when_clear(self):
        """None preserves the unmarked visible-floor policy."""
        if self.idle_width is None:
            return None
        return (self.right - self.left) * self.scale < self.idle_width

    @property
    def recovery_enabled(self) -> bool:
        return self.recovery is not None

    def assess_minimap(self, frame: Any, side: Any = None) -> MinimapEvidence:
        """Read-only minimap classification shared by lease checks and patrol policy."""
        return classify_minimap_sample(
            self.reader,
            self.sample,
            frame,
            self._bounds_tuple,
            self.turn_margin,
            self.same_layer_y,
            terrain=self.terrain,
        )

    def in_attack_jump(self, pipe, captured, y):
        # Only an executed attack jump can explain a brief upward excursion.
        # The opposite floor, horizontal edges and map identity remain binding.
        jump = getattr(getattr(pipe, "move_lease", None), "paired_jump", None)
        pair = getattr(pipe, "paired", None)
        if (jump and pair and jump[0] == pair.name and jump[1] <= captured <= jump[2]
                and 0 < self.y-y <= self.settings.get("jump_rise_px", 0)
                and not (pair.name == "lower" and
                         y <= pair.floors["upper"].y + pair.floors["upper"].height_tolerance)):
            return True
        return False

    def verify_lease(self, pipe, frame, side, captured):
        mm = self.assess_minimap(frame, side)
        if mm.off_layer and mm.xy and self.in_attack_jump(pipe, captured, mm.xy[1]):
            return _horizontal_evidence(mm.xy, self._bounds_tuple, self.turn_margin)
        return mm

    def allow_lease(self, frame: Any, side: str) -> bool:
        return self.assess_minimap(frame, side).allows(side)

    @staticmethod
    def permits(row: Any, side: Any) -> bool:
        """Gate horizontal movement or ledge hops against row['patrol_bounds'].

        Returns True when no patrol bounds are attached, keeping legacy behavior unchanged.
        """
        if side not in _SIDES:
            return True
        info = row.get("patrol_bounds") if isinstance(row, dict) else None
        if info is None:
            return True
        if not isinstance(info, dict):
            return False
        allowed = info.get("allowed")
        if not isinstance(allowed, (list, tuple, set, frozenset)):
            return False
        return side in allowed

    def _plate_inward(self, pipe, row, captured):
        """Escape a covered dot toward the patrol centre on measured footing only."""
        if (not self.endpoint or not self._plate_anchor or row.get("phase") != "combat"
                or row.get("travel") or row.get("local_reacquired")):
            return None
        at, xy, position, offset = self._plate_anchor
        if not 0 <= captured - at < self.lost_timeout:
            return None
        # Do not extrapolate across camera motion, scrolling, or a scene reset.
        if ((row.get("camera") or {}).get("view") != "stable"
                or tuple(pipe.scene.offset) != offset):
            self._plate_anchor = None
            return None
        px, py = row["position"]
        x = xy[0] + (px - position[0]) / self.scale
        y = xy[1] + (py - position[1]) / self.scale
        centre = (self.left + self.right) / 2
        if (not self.platform_left <= x <= self.platform_right
                or abs(y - self.y) > self.same_layer_y or abs(x - centre) <= self.turn_margin):
            return None
        side = "right" if x < centre else "left"
        return side if _has_credible_footing(pipe, row, side) else None

    def _classify(
        self,
        pipe: Any,
        row: dict,
        frame: Any,
        captured: float,
    ) -> _FrameState:
        existing_stop = getattr(pipe, "stop_reason", None)
        if existing_stop:
            return _FrameState(
                captured=captured,
                xy=None,
                state="stopped",
                allowed=(),
                reason=str(existing_stop),
                bypass_safety=True,
            )
        warning = getattr(pipe, "warning", None)
        if getattr(warning, "waiting", False):
            return _FrameState(
                captured=captured,
                xy=None,
                state="warning",
                allowed=(),
                reason="warning_startup",
                bypass_safety=True,
            )
        if _deadline_expired(pipe, captured):
            return _FrameState(
                captured=captured,
                xy=None,
                state="deadline",
                allowed=(),
                reason="deadline",
                bypass_safety=True,
            )

        evidence = self.assess_minimap(frame)
        if evidence.terrain is not None:
            row["minimap_terrain"] = evidence.terrain
        status, xy = evidence.status, evidence.xy
        tracker = getattr(pipe, "position_fusion", None)
        fix = tracker.bounded(pipe, frame, captured, row, self, evidence) if tracker else None
        if fix and fix.state == "conflict" and status not in ("map_mismatch", "terrain_uncertain"):
            self._plate_anchor = None
            if status != "lost":
                return _FrameState(captured, None, "terrain_uncertain", (), "position_recovery")
        # An occluded title can alternate with a lost terrain fix. Neither
        # authorizes a key or restarts an in-progress map change deadline.
        if self.registered and self.review and self.review.start is not None and status == "terrain_uncertain":
            status = "map_mismatch"
        if status == "terrain_uncertain":
            self._plate_anchor = None
            if (fix and fix.state == "screen" and evidence.reason == "minimap_lost"
                    and self.recover_since is None and not self._last_off_layer):
                self.lost_since = self._unlocated_since = None
                return _FrameState(captured, None, "occluded", (), "marker_hidden", nameplate=True,
                                   hold_attack_ok=self._last_in_bounds and fix.source != "plate_hud")
            if self.lost_since is None:
                self.lost_since = captured
            elapsed = captured - self.lost_since
            # Only a fresh dot under the same native title can buy more time.
            # No position, lease or attack is carried over during this wait.
            timeout = self.lost_timeout
            recovering = self.recover_since is not None
            shared_retry = False
            if (self.registered and not recovering and self._last_in_bounds
                    and evidence.reason == "low_confidence"
                    and evidence.terrain.get("raw_xy") is not None):
                timeout = max(timeout, self.settings.get("terrain_retry_sec", timeout))
                # The final pipeline checks tracker.fix.expired too. Share one
                # deadline without making a weak or projected point actionable.
                if fix and fix.state == "conflict":
                    self.lost_since = tracker.terrain_retry(captured, self.lost_since, timeout)
                    elapsed = captured - self.lost_since
                    shared_retry = True
            deadline = self.lost_since + timeout
            gate = "patrol_bounds"
            if (not shared_retry and fix and not fix.located and tracker.since is not None
                    and tracker.since + tracker.timeout < deadline):
                deadline, gate = tracker.since + tracker.timeout, "position_fusion"
            if recovering and self.recover_since + self.recover_timeout < deadline:
                deadline, gate = self.recover_since + self.recover_timeout, "bounds_recovery"
            row["minimap_terrain"].update(timeout_sec=timeout, deadline=deadline,
                                          retry_remaining_sec=max(0., deadline - captured), deadline_source=gate)
            recover_sec = max(0., captured - self.recover_since) if recovering else None
            stop = "patrol_bounds_lost" if elapsed >= timeout else None
            if recovering and recover_sec >= self.recover_timeout:
                stop = "patrol_bounds_off_layer" if self._last_off_layer else "patrol_bounds_timeout"
            return _FrameState(captured, None, status, (), stop or status, lost_sec=elapsed,
                               recover_sec=recover_sec, stop_reason=stop)
        same = getattr(pipe, "floor_strategy", None) == "same"
        pos = row.get("position")
        plate = (same and not row.get("head_only") and isinstance(pos, (tuple, list))
                 and len(pos) == 2 and all(_is_finite_number(n) for n in pos))
        header = None
        if status == "lost" and same and hasattr(self.reader, "header_matches"):
            header = self.reader.header_matches(frame, self.sample)
            if header is False:
                status = "map_mismatch"
        if status == "map_mismatch" or (row.get("camera") or {}).get("view") != "stable":
            self._plate_anchor = None
        if self.review and (status == "map_mismatch" or
                            (self.review.start is not None and status == "lost" and header is not True)):
            # The frozen canvas has no title bar. Only an exact new native
            # title AND a new terrain fix may end a registered map review.
            current = self.reader.read(frame) if not self.registered and self.review.start is None else None
            expired, row["map_review"] = self.review.check(
                self.sample.crop, getattr(current, "crop", None), captured)
            if not expired:
                return _FrameState(captured, xy, "map_review", (), "map_review")
            status = "map_mismatch"
        elif self.review:
            self.review.clear()
        if status == "map_mismatch":
            return _FrameState(
                captured=captured,
                xy=xy,
                state="map_mismatch",
                allowed=(),
                reason="map_mismatch",
                stop_reason="patrol_bounds_map_mismatch",
            )

        if status == "lost" or xy is None:
            if self.lost_since is None:
                self.lost_since = captured
            lost_sec = max(0.0, captured - self.lost_since)
            recover_sec = max(0.0, captured - self.recover_since) if self.recover_since is not None else None
            located = fix.state == "screen" if fix else plate and header is True
            if located:
                self._unlocated_since = None
            elif self._unlocated_since is None:
                self._unlocated_since = captured
            if not located and (fix.expired if fix else captured - self._unlocated_since >= self.lost_timeout):
                return _FrameState(
                    captured=captured,
                    xy=None,
                    state="lost",
                    allowed=(),
                    reason="lost_timeout",
                    stop_reason="patrol_bounds_lost",
                    lost_sec=lost_sec,
                    recover_sec=recover_sec,
                )
            if recover_sec is not None and recover_sec >= self.recover_timeout:
                stop = "patrol_bounds_off_layer" if self._last_off_layer else "patrol_bounds_timeout"
                return _FrameState(
                    captured=captured,
                    xy=None,
                    state="lost",
                    allowed=(),
                    reason=stop,
                    stop_reason=stop,
                    lost_sec=lost_sec,
                    recover_sec=recover_sec,
                )
            if located and self.recover_since is None and not self._last_off_layer:
                # Integrated runs never turn screen-only projections into route commands.
                side = self._plate_inward(pipe, row, captured) if not fix else None
                return _FrameState(captured, None, "occluded", (side,) if side else (),
                                   "marker_hidden", inward=side, nameplate=True,
                                   lost_sec=lost_sec, hold_attack_ok=header is True)
            return _FrameState(
                captured=captured,
                xy=None,
                state="occluded",
                allowed=(),
                reason="minimap_lost",
                lost_sec=lost_sec,
                recover_sec=recover_sec,
                hold_attack_ok=bool(self._last_in_bounds and self.recover_since is None
                                    and lost_sec < self.lost_attack_timeout),
            )

        x, y = xy
        self.lost_since = self._unlocated_since = None
        self._plate_anchor = None
        if (plate and not evidence.off_layer and self.platform_left <= x <= self.platform_right
                and (row.get("camera") or {}).get("view") == "stable"
                and not row.get("camera_rebuilding") and not row.get("local_reacquired")
                and not row.get("travel") and row.get("platform")):
            self._plate_anchor = captured, xy, tuple(pos), tuple(pipe.scene.offset)
        off_layer = evidence.off_layer
        if self.in_attack_jump(pipe, captured, y):
            row["paired_airborne"] = True
            off_layer = False
        # A jump above a known floor may move the marker further than a
        # connected step. Never expand the landing band or the lower limit.
        if not off_layer and not row.get("paired_airborne") and row.get("platform") and row.get("position") and not row.get("head_only"):
            self._support_y = y
        elif (off_layer and y < self.y and not row.get("platform")
              and not (self.recovery and row.get("reason") == "position_recovery")
              and self.recover_since is None and not self._last_off_layer
              and 0 < self._support_y - y <= self.settings.get("jump_rise_px", 0)):
            off_layer = False
        in_bounds_x = self.left <= x <= self.right
        outside_left = x < self.left
        outside_right = x > self.right
        # Crossing a patrol turn point requires a return, not a platform-loss timeout.
        exceeded_left = x < self.platform_left - self.tolerance
        exceeded_right = x > self.platform_right + self.tolerance
        self._last_off_layer = off_layer
        self._last_in_bounds = in_bounds_x and not off_layer

        if exceeded_left or exceeded_right or off_layer:
            if self.recover_since is None:
                self.recover_since = captured
        elif self.platform_left <= x <= self.platform_right and not off_layer:
            self.recover_since = None

        recover_sec = max(0.0, captured - self.recover_since) if self.recover_since is not None else None
        if recover_sec is not None and recover_sec >= self.recover_timeout:
            stop = "patrol_bounds_off_layer" if off_layer else "patrol_bounds_timeout"
            return _FrameState(
                captured=captured,
                xy=xy,
                state="off_layer" if off_layer else ("exceeded_left" if exceeded_left else "exceeded_right"),
                allowed=(),
                reason=stop,
                stop_reason=stop,
                inward=None,
                recover_sec=recover_sec,
                off_layer=off_layer,
            )

        hr_active, hr_side = _is_home_return(pipe, row)
        if off_layer:
            if outside_left:
                allowed, inward = ("right",), "right"
            elif outside_right:
                allowed, inward = ("left",), "left"
            elif hr_active and hr_side == "right" and x < self.right:
                allowed, inward = ("right",), "right"
            elif hr_active and hr_side == "left" and x > self.left:
                allowed, inward = ("left",), "left"
            else:
                allowed, inward = (), None
            return _FrameState(
                captured=captured,
                xy=xy,
                state="off_layer",
                allowed=allowed,
                reason="off_layer",
                inward=inward,
                recover_sec=recover_sec,
                off_layer=True,
            )

        # The existing jump allowance applies to tracked movement only.
        if evidence.off_layer:
            evidence = _horizontal_evidence(xy, self._bounds_tuple, self.turn_margin)
        return _FrameState(
            captured=captured, xy=xy, state=evidence.status, allowed=evidence.allowed,
            reason=evidence.reason, inward=evidence.inward, recover_sec=recover_sec,
            confirmed=fix is not None and fix.state == "confirmed",
        )

    def _stop_row(self, pipe: Any, row: dict, state: _FrameState) -> None:
        reason = row.get("reason")
        if reason in LEDGE_MOVE_REASONS:
            _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
        if reason == "occlusion_probe":
            _reset_occlusion_probe(pipe)
        stop = pipe.stop(state.stop_reason)
        if isinstance(stop, dict):
            row.update(stop)
        else:
            row.update(command("pause", state.stop_reason))
        _clear_combat_and_move_flags(row)
        row["travel"] = False
        row["patrol_bounds"] = state.payload(self._bounds_tuple, state.stop_reason)

    def can_land(self, row, candidate, min_landing_px):
        """Require usable floor inside the limits, in screen coordinates."""
        info = row["patrol_bounds"]
        if not info["xy"] or candidate.side not in info["allowed"]:
            return False
        x, y = info["xy"]
        origin = row["platform"]["x"]
        left = origin + (self.left + self.turn_margin - x) * self.scale
        right = origin + (self.right - self.turn_margin - x) * self.scale
        lo, hi = candidate.landing_span
        return (left <= candidate.step_x <= right
                and min(right, hi) - max(left, lo) >= min_landing_px
                and abs(y + candidate.dy / self.scale - self.y) <= self.same_layer_y)

    def _check_ledge_safe(self, pipe: Any, row: dict, state: _FrameState) -> tuple[bool, str]:
        if state.xy is None:
            return False, "ledge_unverified"
        x, y = state.xy
        side = row.get("action")
        if side not in _SIDES:
            side = row.get("side")
        if side not in state.allowed:
            return False, f"ledge_blocked_{side or 'unknown'}"
        ref = row.get("platform")
        step_x = row.get("ledge_step_x")
        if not isinstance(ref, dict) or not _is_finite_number(ref.get("x")) or not _is_finite_number(step_x):
            return False, "ledge_unverified"
        scene = getattr(pipe, "scene", None)
        offset = getattr(scene, "offset", (0.0, 0.0))
        if not isinstance(offset, (tuple, list)) or len(offset) != 2 or not (
            _is_finite_number(offset[0]) and _is_finite_number(offset[1])
        ):
            return False, "ledge_unverified"

        rx = float(ref["x"])
        wx = rx - float(offset[0])
        step_mm = x + (float(step_x) - wx) / self.scale
        limit_l = self.left + self.turn_margin
        limit_r = self.right - self.turn_margin

        landing = row.get("ledge_landing")
        land_mm: Optional[tuple[float, float]] = None
        if isinstance(landing, (tuple, list)) and len(landing) == 2 and (
            _is_finite_number(landing[0]) and _is_finite_number(landing[1])
        ):
            land_mm = (
                x + (float(landing[0]) - wx) / self.scale,
                x + (float(landing[1]) - wx) / self.scale,
            )
        else:
            cand = row.get("ledge_candidate")
            cand_land = cand.get("landing") if isinstance(cand, dict) else None
            if isinstance(cand_land, (tuple, list)) and len(cand_land) == 2 and (
                _is_finite_number(cand_land[0]) and _is_finite_number(cand_land[1])
            ):
                land_mm = (
                    x + (float(cand_land[0]) - rx) / self.scale,
                    x + (float(cand_land[1]) - rx) / self.scale,
                )

        if side == "right":
            if step_mm > limit_r:
                return False, "ledge_blocked_right"
            if land_mm is not None and not (land_mm[0] < land_mm[1] and min(land_mm[1], limit_r) > max(land_mm[0], step_mm)):
                return False, "ledge_blocked_right"
        else:
            if step_mm < limit_l:
                return False, "ledge_blocked_left"
            if land_mm is not None and not (land_mm[0] < land_mm[1] and min(land_mm[1], step_mm) > max(land_mm[0], limit_l)):
                return False, "ledge_blocked_left"

        dest = row.get("ledge_dest")
        feet = ref.get("feet")
        if _is_finite_number(dest) and _is_finite_number(feet):
            cur_feet_world = float(feet) - float(offset[1])
            dest_y_mm = y + (float(dest) - cur_feet_world) / self.scale
            if abs(dest_y_mm - self.y) > self.same_layer_y:
                return False, "ledge_off_layer"
        return True, "ledge_ok"

    def _apply_policy(self, pipe: Any, row: dict, state: _FrameState) -> str:
        if state.state == "map_review":
            row.update(command("pause", "map_review"), travel=False, supply=None, hungry=False)
            _clear_combat_and_move_flags(row)
            return state.reason
        if state.bypass_safety:
            return state.reason
        if state.stop_reason is not None:
            self._stop_row(pipe, row, state)
            return state.stop_reason
        if state.state == "terrain_uncertain":
            if row.get("reason") in LEDGE_MOVE_REASONS:
                _rollback_ledge(pipe, row, is_hop=row["reason"] in LEDGE_HOP_REASONS)
            row.update(command("pause", state.reason), travel=False)
            _clear_combat_and_move_flags(row)
            return state.reason

        # Trim any short-step proposal pointing outside allowed directions.
        step_side = row.get("step_side")
        if step_side is not None and step_side not in state.allowed:
            row.pop("step_side", None)
            row.pop("probe_room", None)
        edge_turn = row.get("edge_turn")
        if edge_turn is not None and edge_turn not in state.allowed:
            row.pop("edge_turn", None)

        # Preserve high-priority non-stop guards and supplies.
        if row.get("reason") == "late_scan":
            return "late_scan"
        if row.get("supply"):
            return "supply_preserved"

        action = row.get("action")
        reason = row.get("reason")
        if (self.require_footing and action in ("pause", "wait")
                and reason in ("narrow_support", "await_support", "edge_guard", "bounds_return_wait")):
            # The horizontal map can veto a step, not overturn a local edge or
            # missing support, even if the marker is outside the inner range.
            _clear_combat_and_move_flags(row)
            return reason
        hr_active, _ = _is_home_return(pipe, row)

        if hr_active:
            if action in _SIDES:
                if action in state.allowed:
                    return "home_return_inward"
                if reason in LEDGE_MOVE_REASONS:
                    _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
                row.update(command("pause", "bounds_home_return_blocked"))
                _clear_combat_and_move_flags(row)
                return "home_return_blocked"
            return "home_return_active"

        # Preserve active rope hang recovery unless it attempts forbidden horizontal movement.
        if isinstance(reason, str) and reason.startswith("hang_") and action in ("up", "pause"):
            return reason

        # Preserve mid-flight non-home_return ledge landing confirmation pauses.
        route = getattr(pipe, "route", None)
        if (
            getattr(route, "phase", None) == "ledge"
            and action in ("pause", "wait")
            and reason in ("await_ledge", "camera_recovery")
        ):
            return reason

        # A verified nameplate is independent of the marker. Never infer a
        # jump, crossing, or lease renewal from the last minimap coordinates.
        if state.state == "occluded":
            if state.hold_attack_ok and _is_facing_eligible_attack(row):
                _keep_standing_attack(row)
                return "nameplate_attack" if state.nameplate else "occluded_hold_attack"
            if (state.nameplate and state.inward and not row.get("eligible")
                    and not row.get("travel") and reason in (
                        "explore", "approach", "distant", "local_patrol_bias", "bounds_return",
                        "edge_guard", "narrow_support", "empty", "await_spawn")):
                row.update(command(state.inward, "bounds_return", state.inward))
                _clear_combat_and_move_flags(row)
                return "nameplate_inward"
            turn_blocked = (
                state.hold_attack_ok
                and row.get("eligible") is True
                and row.get("side") in _SIDES
                and row.get("facing") != row.get("side")
            )
            if reason in LEDGE_MOVE_REASONS:
                _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
            if reason == "occlusion_probe":
                _reset_occlusion_probe(pipe)
            row.update(command("pause", "bounds_occluded"))
            _clear_combat_and_move_flags(row)
            if reason in LEDGE_MOVE_REASONS or reason == "occlusion_probe":
                row["travel"] = False
            if turn_blocked:
                return "occluded_turn_blocked"
            return "marker_hidden" if state.nameplate else "minimap_lost"

        # Different vertical layer without active home_return: pause safely.
        if state.off_layer:
            if reason in LEDGE_MOVE_REASONS:
                _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
            if reason == "occlusion_probe":
                _reset_occlusion_probe(pipe)
            row.update(command("pause", "bounds_off_layer"))
            _clear_combat_and_move_flags(row)
            if reason in LEDGE_MOVE_REASONS or reason == "occlusion_probe":
                row["travel"] = False
            return "off_layer"

        # Direct minimap yellow-dot recovery when main nameplate position is lost.
        if self.recovery is not None and state.state in _SAFE_ZONE_STATES and row.get("position") is None and (
            reason == "position_recovery" or (state.recovery_done and reason in ("minimap_recovery", "minimap_recovery_stuck", "minimap_recovery_stopped"))
        ):
            if not state.recovery_done:
                state.recovery_done = True
                state.recovery_info = self.recovery.step(pipe, row, state, state.captured)
                info = state.recovery_info
                if info["status"] == "moving":
                    return f"minimap_recovery_{info['side']}"
                if info["status"] == "stopped":
                    return f"minimap_recovery_{info['reason']}"
                return f"minimap_recovery_{info['status']}"
            if row.get("reason") == "minimap_recovery" and row.get("action") not in state.allowed:
                self.recovery.halt_episode("bounds_veto", state.captured)
                state.recovery_info = self.recovery._pause_row(
                    row, "minimap_recovery_stopped", "stopped", "hard_veto", "minimap_bounds", "bounds_veto", state.captured
                )
                return "minimap_recovery_bounds_veto"
            info = state.recovery_info
            if info and info.get("status") == "moving":
                return f"minimap_recovery_{info['side']}"
            if info and info.get("status") == "stopped":
                return f"minimap_recovery_{info['reason']}"
            return state.last_reason or state.reason

        # Out of bounds horizontally: return inward whenever footing is credible, even with mobs.
        if (state.state in _OUTSIDE_STATES or state.return_side) and state.inward is not None:
            inward = state.inward
            returning = state.return_side == inward
            footing = _has_credible_footing(pipe, row, inward, confirmed_return=returning and state.confirmed)
            if returning:
                # Do not spend a cast or take off during a transient loss of
                # support. A fresh supported frame can resume the return.
                footing = (footing and not row.get("local_reacquired") and not row.get("paired_airborne")
                           and not row.get("travel") and row.get("phase") == "combat")
            elif self.dual and self.platform_left <= state.xy[0] <= self.platform_right and _is_facing_eligible_attack(row):
                if getattr(pipe, "floor_strategy", None) != "same":
                    if row.get("side") not in state.allowed:
                        _keep_standing_attack(row)
                    return "platform_combat"
                # The outer strip absorbs knockback. Even a cooldown proposal
                # can become a jump at execution time. Restore the inner margin
                # first, and never trade an attack for a marker-only walk.
                if not footing or row.get("local_reacquired"):
                    _keep_standing_attack(row)
                    return "buffer_ground_attack"
            already_returning = action == inward and reason == "bounds_return"
            if reason in LEDGE_MOVE_REASONS:
                _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
            if reason == "occlusion_probe":
                _reset_occlusion_probe(pipe)
            if reason == "approach_drop":
                _reset_pickup(pipe)
            if not already_returning:
                _reset_search_for_return(pipe, inward)
            if footing or (not self.require_footing and self._marked_layer(state)):
                row.update(command(inward, "bounds_return", inward))
                _clear_combat_and_move_flags(row)
                row["travel"] = False
                return f"{state.state}_return"
            row.update(command("pause", "bounds_return_wait"))
            _clear_combat_and_move_flags(row)
            row["travel"] = False
            return f"{state.state}_wait"

        # Inside bounds: enforce turn margin and verify ledge crossings.
        if state.state == "inside":
            if reason in LEDGE_MOVE_REASONS:
                ok, ledge_reason = self._check_ledge_safe(pipe, row, state)
                if not ok:
                    _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
                    row.update(command("pause", "bounds_ledge_blocked"))
                    _clear_combat_and_move_flags(row)
                    row["travel"] = False
                    return ledge_reason
                return ledge_reason
            return "ok"

        # Near edge or narrow bounds (left/right restricted).
        if reason in LEDGE_MOVE_REASONS:
            ok, ledge_reason = self._check_ledge_safe(pipe, row, state)
            if not ok:
                _rollback_ledge(pipe, row, is_hop=reason in LEDGE_HOP_REASONS)
                row.update(command("pause", "bounds_ledge_blocked"))
                _clear_combat_and_move_flags(row)
                row["travel"] = False
                return ledge_reason
            return ledge_reason

        if action in _SIDES and action not in state.allowed:
            inward = state.inward
            if reason == "occlusion_probe":
                _reset_occlusion_probe(pipe)
                row.update(command("pause", "bounds_probe_blocked"))
                _clear_combat_and_move_flags(row)
                row["travel"] = False
                return f"probe_blocked_{action}"
            if reason == "approach_drop":
                _reset_pickup(pipe)
                row.update(command("pause", "bounds_drop_blocked"))
                _clear_combat_and_move_flags(row)
                return f"drop_blocked_{action}"
            if reason in _TURN_AROUND_REASONS and inward is not None and inward in state.allowed:
                _turn_search_inward(pipe, action, inward, clear_goal=(reason == "distant"))
                if (self.require_footing or not self._marked_layer(state)) and not _has_credible_footing(pipe, row, inward):
                    row.update(command("pause", "bounds_turn_margin"))
                    _clear_combat_and_move_flags(row)
                    return "turn_await_support"
                row.update(command(inward, "explore", inward))
                _clear_combat_and_move_flags(row)
                return f"turn_around_{action}"
            if reason == "approach":
                row.update(command("pause", "bounds_approach_blocked"))
                _clear_combat_and_move_flags(row)
                return f"approach_blocked_{action}"
            row.update(command("pause", "bounds_turn_margin"))
            _clear_combat_and_move_flags(row)
            return f"move_blocked_{action}"

        # Allow standing outward attacks if already facing outward; block outward turns.
        side = row.get("side")
        if action in ("attack", "wait") and row.get("eligible") is True and side in _SIDES and side not in state.allowed:
            if row.get("facing") == side:
                _keep_standing_attack(row)
                return "standing_outward_attack"
            row.update(command("pause", "bounds_turn_blocked"))
            _clear_combat_and_move_flags(row)
            return f"turn_blocked_{side}"

        # Prevent next patrol cycle from walking outward.
        search = getattr(pipe, "search", None)
        if (
            search is not None
            and state.inward is not None
            and getattr(search, "direction", None) not in (None, state.inward)
            and getattr(search, "direction", None) not in state.allowed
        ):
            _turn_search_inward(pipe, _opposite(state.inward), state.inward)

        return state.reason

    def _marked_layer(self, state):
        return bool(self.endpoint and state.xy and not state.stop_reason and not state.off_layer
                    and state.allowed and self.platform_left <= state.xy[0] <= self.platform_right
                    and abs(state.xy[1] - self.y) <= self.same_layer_y)

    def _marked_walk(self, row, state):
        """Only the live marker authorizes walking. Never manufacture a firing platform."""
        if not self.endpoint or row.get("phase") != "combat" or state.bypass_safety:
            return
        xy = state.xy
        valid = self._marked_layer(state)
        reason = row.get("reason")
        blocked = reason in ("edge_guard", "narrow_support", "await_support", "bounds_return_wait")
        row["platform_memory"] = self.memory.observe(
            state.captured, xy if valid else None, steep=bool(row.get("steep_grade")), blocked=blocked)
        if self.require_footing:
            # Scrolling terrain proves horizontal location, never walkable
            # support. Keep the ordinary footing checks for both walk and renew.
            if valid and row.get("platform") and row.get("action") in state.allowed:
                row["patrol_progress_px"] = xy[0] * self.scale
            return
        if (not valid or row.get("travel") or row.get("supply")
                or row.get("eligible") or row.get("facing") == "back"):
            return
        if blocked and row.get("action") in ("pause", "wait"):
            row.pop("combat_lock", None)
            side = state.inward or self.endpoint
            if side not in state.allowed:
                return
            row["terrain_pause"] = reason
            for key in ("step_side", "probe_room", "edge_turn"):
                row.pop(key, None)
            row.update(command(side, "explore", side))
        if row.get("action") in state.allowed and row.get("side") == row["action"]:
            row["marked_walk"] = row["action"]
            row["patrol_progress_px"] = xy[0] * self.scale

    def _plan_return(self, pipe, row, state):
        # Retain only the intent across the turn margin. Both the direction
        # and permission to walk must come from this frame.
        if (self.dual and self.require_footing and getattr(pipe, "floor_strategy", None) == "same"
                and state.inward and state.inward in state.allowed and not state.off_layer
                and not state.stop_reason and not state.bypass_safety
                and (state.state in _OUTSIDE_STATES or
                     (state.state in ("near_left", "near_right") and state.inward == self._return_side))):
            state.return_side = state.inward
            row["return_intent"] = dict(side=state.inward, action=row.get("action"), reason=row.get("reason"))
        self._return_side = state.return_side

    def _redirect_local_edge(self, pipe, row, state, search):
        # local_edge is emitted only after the existing consecutive-edge
        # check. Brake now, then let the next frame revalidate the other leg.
        if (not self.require_footing or getattr(pipe, "floor_strategy", None) != "same"
                or state.state != "inside" or not self._marked_layer(state)
                or row.get("local_edge") != self.endpoint or row.get("reason") != "edge_guard"
                or row.get("action") != "pause" or row.get("phase") != "combat"
                or row.get("supply") or row.get("travel") or row.get("eligible") or row.get("mobs")
                or row.get("local_reacquired") or row.get("paired_airborne")):
            return
        other = _opposite(self.endpoint)
        if other not in state.allowed or not _has_credible_footing(pipe, row, other):
            return
        ref = row["platform"]
        buffer = getattr(search, "buffer", None)
        room = abs(ref[other] - ref["x"])
        if not _is_finite_number(buffer) or room <= buffer:
            return
        row["patrol_redirect"] = dict(blocked=self.endpoint, next_side=other, room_px=room)
        self.endpoint = other
        _reset_search_for_return(pipe, other)

    def prepare(self, pipe: Any, row: dict, frame: Any, captured: float) -> None:
        """Read minimap once and constrain row before ledge.step_idle runs."""
        state = self._classify(pipe, row, frame, captured)
        self._plan_return(pipe, row, state)
        if self.endpoint and not state.stop_reason and not state.off_layer:
            # Only a fresh same-layer marker in the endpoint margin completes a leg.
            search = getattr(pipe, "search", None)
            if self._marked_layer(state) and state.inward and state.inward != self.endpoint:
                row["patrol_reached"] = self.endpoint
                self.endpoint = state.inward
                if search is not None:
                    _turn_search_inward(pipe, row["patrol_reached"], self.endpoint)
            if search is not None:
                self._redirect_local_edge(pipe, row, state, search)
                search.sweep_target = self.endpoint
            row["patrol_target"] = self.endpoint
        reason = self._apply_policy(pipe, row, state)
        self._marked_walk(row, state)
        state.last_reason = reason
        self._prepared = state
        if self.dual:
            row["patrol_mode"] = "idle" if self.wait_when_clear else "sweep"
        row["patrol_bounds"] = state.payload(self._bounds_tuple, reason)

    def enforce(self, pipe: Any, row: dict, captured: float) -> None:
        """Enforce final bounds constraints and telemetry after ledge.step_idle and check_stall."""
        state = self._prepared
        self._prepared = None
        if getattr(pipe, "stop_reason", None):
            stop_reason = str(pipe.stop_reason)
            if state is not None and state.captured == captured and state.stop_reason == stop_reason:
                row["patrol_bounds"] = state.payload(self._bounds_tuple, stop_reason)
                return
            if state is not None and state.captured == captured:
                row["patrol_bounds"] = _FrameState(
                    captured=captured,
                    xy=state.xy,
                    state="stopped",
                    allowed=(),
                    reason=stop_reason,
                    lost_sec=state.lost_sec,
                    recover_sec=state.recover_sec,
                    bypass_safety=True,
                ).payload(self._bounds_tuple, stop_reason)
            else:
                row["patrol_bounds"] = _FrameState(
                    captured=captured,
                    xy=None,
                    state="stopped",
                    allowed=(),
                    reason=stop_reason,
                    bypass_safety=True,
                ).payload(self._bounds_tuple, stop_reason)
            return

        if state is None or state.captured != captured:
            state = _FrameState(
                captured=captured,
                xy=None,
                state="unprepared",
                allowed=(),
                reason="bounds_unprepared",
            )
            if row.get("reason") in LEDGE_MOVE_REASONS:
                _rollback_ledge(pipe, row, is_hop=row["reason"] in LEDGE_HOP_REASONS)
                row.update(command("pause", "bounds_unprepared"))
                _clear_combat_and_move_flags(row)
                row["travel"] = False
            elif row.get("action") in _SIDES:
                row.update(command("pause", "bounds_unprepared"))
                _clear_combat_and_move_flags(row)
            row["patrol_bounds"] = state.payload(self._bounds_tuple)
            return

        reason = self._apply_policy(pipe, row, state)
        if row.get("marked_walk") and (row["marked_walk"] != row.get("action") or row.get("travel")
                                       or row.get("action") not in state.allowed):
            row.pop("marked_walk")
        if reason == state.reason and state.last_reason is not None:
            reason = state.last_reason
        if self.recovery is not None:
            self.recovery.observe_frame(pipe, row, state, captured)
        row["patrol_bounds"] = state.payload(self._bounds_tuple, reason)

        self.mark_cast_space(row)

    def mark_cast_space(self, row):
        """Authorize only vertical casting, independently of monster tracking."""
        row.pop("marked_clearance_px", None)
        info = row.get("patrol_bounds") or {}
        xy = info.get("xy")
        if (not self.dual or not xy or info.get("state") != "inside"
                or not row.get("stationary") or row.get("paired_airborne")):
            return
        x, y = xy
        # Y increases downhill. Respect the marked slope; an ascent above
        # the last supported height may be the preceding jump.
        rise = self.settings.get("start_y_tolerance_px", 0)
        if (self.left < x < self.right and abs(y-self.y) <= self.same_layer_y
                and self._support_y-y <= rise):
            row["marked_clearance_px"] = min(x-self.platform_left, self.platform_right-x)*self.scale


def marked_low_throw(row, close):
    """The marked interior can authorize a vertical cast, never a chase."""
    if (row.get("phase") != "combat"
            or row.get("reason") not in ("stationary", "local_attack")
            or not row.get("eligible") or row.get("action") != "attack"
            or row.get("side") not in ("left", "right") or row["side"] != row.get("facing")
            or not row.get("position") or not row.get("stationary")
            or row.get("throw_mode") not in (None, "normal")
            or (row.get("camera") or {}).get("view") not in ("stable", "shift")
            or (row.get("patrol_bounds") or {}).get("state") != "inside"):
        return False
    blocked = ("supply", "travel", "camera_rebuilding", "local_reacquired", "head_only",
               "paired_airborne", "knockback_inward")
    if any(row.get(k) for k in blocked):
        return False
    inf = row.get("inference") or {}
    if inf.get("evidence") in ("predicted", "bar"):
        if inf["evidence"] == "bar":
            hp = inf.get("target_hp")
            if inf.get("target_hp_measured") is not True or not _is_finite_number(hp) or not 0 < hp <= 1:
                return False
        age, memory = inf.get("target_age_sec"), inf.get("memory_sec")
        if (row["reason"] != "local_attack" or not inf.get("adopted")
                or not _is_finite_number(age) or not _is_finite_number(memory)
                or not 0 <= age <= memory):
            return False
    elif inf.get("evidence") != "direct":
        return False
    dx, dy = row.get("target_dx"), row.get("target_dy")
    clearance = row.get("marked_clearance_px")
    return (_is_finite_number(dx) and _is_finite_number(dy) and _is_finite_number(clearance)
            and abs(dx) <= close["max_dx_px"] and abs(dy) <= close["floor_tolerance_px"]
            and clearance >= close["min_edge_margin_px"])
