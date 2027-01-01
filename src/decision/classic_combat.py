"""Pure single-platform targeting and combat decision for classic_cn.

All range, layer, timing, bias, deadband, and boundary margin settings come from
``profile['classic_combat']`` and ``profile['classic_patrol']``. No coordinates,
thresholds, template loading, or real input calls are hardcoded here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Any, Optional

_EPS = 1e-9
_VALID_ROUTE_ACTIONS = frozenset({"left", "right", "wait", "stop"})
_SIDES = frozenset({"left", "right"})


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _require_number(
    cfg: Mapping[str, Any],
    section: str,
    key: str,
    *,
    min_value: float = 0.0,
    strictly_greater: bool = False,
) -> float:
    if key not in cfg:
        raise ValueError(f"Missing {section} setting: {key}")
    raw = cfg[key]
    if not _is_finite_number(raw):
        raise ValueError(f"{section}.{key} must be a finite number")
    val = float(raw)
    if strictly_greater and val <= min_value:
        raise ValueError(f"{section}.{key} must be > {min_value}")
    if not strictly_greater and val < min_value:
        raise ValueError(f"{section}.{key} must be >= {min_value}")
    return val


def _normalize_range(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


@dataclass(frozen=True)
class _Candidate:
    species: str
    dx: float
    dy: float
    abs_dx: float
    score: float
    box: tuple[float, float, float, float]
    side: Optional[str]
    move_dir: str
    in_range: bool

    def to_target(self) -> dict[str, Any]:
        return {
            "species": self.species,
            "dx": self.dx,
            "dy": self.dy,
            "score": self.score,
            "box": [self.box[0], self.box[1], self.box[2], self.box[3]],
        }


@dataclass(frozen=True)
class _HeldTarget:
    species: str
    direction: str
    tier: str
    box: tuple[float, float, float, float]
    selected_at: float


class ClassicCombat:
    """Pure classic_cn combat decision layered over ``ClassicRoute.intent``."""

    def __init__(self, profile: Mapping[str, Any], job: str, range_px: int = 0) -> None:
        if not isinstance(profile, Mapping):
            raise ValueError("profile must be a mapping")
        combat_cfg = profile.get("classic_combat")
        if not isinstance(combat_cfg, Mapping):
            raise ValueError("profile.classic_combat must be a mapping")
        patrol_cfg = profile.get("classic_patrol")
        if not isinstance(patrol_cfg, Mapping):
            raise ValueError("profile.classic_patrol must be a mapping")

        max_range_px = _require_number(
            combat_cfg, "classic_combat", "max_range_px", min_value=0.0, strictly_greater=True
        )
        default_range_px = _require_number(
            combat_cfg, "classic_combat", "default_range_px", min_value=0.0, strictly_greater=True
        )
        if default_range_px > max_range_px + _EPS:
            raise ValueError("classic_combat.default_range_px must be <= max_range_px")

        raw_job_ranges = combat_cfg.get("job_ranges_px")
        if not isinstance(raw_job_ranges, Mapping):
            raise ValueError("classic_combat.job_ranges_px must be a mapping")
        job_ranges: dict[str, float] = {}
        for k, v in raw_job_ranges.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("classic_combat.job_ranges_px keys must be non-empty strings")
            if not _is_finite_number(v):
                raise ValueError(f"classic_combat.job_ranges_px.{k} must be a finite number")
            rv = float(v)
            if rv <= 0.0 or rv > max_range_px + _EPS:
                raise ValueError(
                    f"classic_combat.job_ranges_px.{k} must be in (0, {max_range_px}]"
                )
            job_ranges[k] = rv

        self._layer_tolerance_px = _require_number(
            combat_cfg, "classic_combat", "layer_tolerance_px", min_value=0.0
        )
        self._approach_limit_px = _require_number(
            combat_cfg, "classic_combat", "approach_limit_px", min_value=0.0
        )
        self._attack_interval_sec = _require_number(
            combat_cfg, "classic_combat", "attack_interval_sec", min_value=0.0, strictly_greater=True
        )
        self._direction_bias_px = _require_number(
            combat_cfg, "classic_combat", "direction_bias_px", min_value=0.0
        )
        self._center_deadband_px = _require_number(
            combat_cfg, "classic_combat", "center_deadband_px", min_value=0.0
        )
        self._target_hold_sec = _require_number(
            combat_cfg, "classic_combat", "target_hold_sec", min_value=0.0
        )
        self._turn_margin_px = _require_number(
            patrol_cfg, "classic_patrol", "turn_margin_px", min_value=0.0
        )
        self._scale = _require_number(
            patrol_cfg, "classic_patrol", "pixels_per_minimap_px", min_value=0.0, strictly_greater=True
        )

        if not _is_finite_number(range_px):
            raise ValueError("range_px must be a finite number")
        override_range = float(range_px)
        if override_range < 0.0 or override_range > max_range_px + _EPS:
            raise ValueError(f"range_px must be in [0, {max_range_px}]")

        if override_range > 0.0:
            resolved_range = override_range
        else:
            resolved_range = default_range_px
            if isinstance(job, str):
                job_key = job.strip()
                if job_key in job_ranges:
                    resolved_range = job_ranges[job_key]
                elif job_key:
                    lowered = job_key.casefold()
                    for k, v in job_ranges.items():
                        if k.strip().casefold() == lowered:
                            resolved_range = v
                            break

        self.range_px: int | float = _normalize_range(resolved_range)
        self._range_f = float(resolved_range)
        self._facing: Optional[str] = None
        self._last_attack_at: Optional[float] = None
        self._last_plan_at: Optional[float] = None
        self._held: Optional[_HeldTarget] = None

    def _clear_hold(self) -> None:
        self._held = None

    def ready(self, at: float) -> bool:
        return self._last_attack_at is None or at - self._last_attack_at >= self._attack_interval_sec - _EPS

    def reset_position(self) -> None:
        """Discard direction and target evidence after travel. Keep the real attack cooldown."""
        self._facing = None
        self._clear_hold()

    def feedback(self, sent: str, now: float) -> None:
        """Update confirmed facing and attack cooldown from the actually sent token."""
        if not isinstance(sent, str) or not _is_finite_number(now):
            return
        token = sent.strip().casefold()
        if token.startswith("dry_"):
            token = token[4:]
        t = float(now)
        if token in ("left", "face_left"):
            self._facing = "left"
        elif token in ("right", "face_right"):
            self._facing = "right"
        elif token == "attack":
            if self._last_attack_at is None or t >= self._last_attack_at:
                self._last_attack_at = t

    def _resolve_bound_limits(
        self, bounds: Any
    ) -> Optional[tuple[Optional[float], Optional[float], float, float]]:
        if bounds is None:
            return None
        raw_pl = getattr(bounds, "patrol_left", None)
        raw_pr = getattr(bounds, "patrol_right", None)
        if not (_is_finite_number(raw_pl) and _is_finite_number(raw_pr)):
            return None
        pl = float(raw_pl)
        pr = float(raw_pr)
        if pl >= pr:
            return None

        raw_ol = getattr(bounds, "left", None)
        raw_or = getattr(bounds, "right", None)
        if (raw_ol is None) != (raw_or is None):
            return None
        ol: Optional[float] = None
        or_: Optional[float] = None
        if raw_ol is not None:
            if not (_is_finite_number(raw_ol) and _is_finite_number(raw_or)):
                return None
            ol = float(raw_ol)
            or_ = float(raw_or)
            if ol >= or_ or pl < ol - _EPS or pr > or_ + _EPS:
                return None
        return (ol, or_, pl, pr)

    def _route_fallback(
        self,
        route_action: str,
        route_reason: str,
        allow_left: bool,
        allow_right: bool,
    ) -> tuple[str, str, Optional[dict[str, Any]]]:
        self._clear_hold()
        if route_action == "left" and not allow_left:
            return ("wait", "bound_left", None)
        if route_action == "right" and not allow_right:
            return ("wait", "bound_right", None)
        return (route_action, route_reason, None)

    def _target_side(
        self,
        dx: float,
        route_action: str,
        allow_left: bool,
        allow_right: bool,
        facing: str | None,
    ) -> Optional[str]:
        if abs(dx) <= self._center_deadband_px + _EPS:
            if facing in _SIDES:
                return facing
            if route_action == "left" and allow_left:
                return "left"
            if route_action == "right" and allow_right:
                return "right"
            if allow_right and not allow_left:
                return "right"
            if allow_left and not allow_right:
                return "left"
            if route_action == "wait" and dx and allow_left and allow_right:
                return "right" if dx > 0 else "left"
            return None
        return "right" if dx > 0.0 else "left"

    def _can_move(self, direction: str, allow_left: bool, allow_right: bool) -> bool:
        return allow_left if direction == "left" else allow_right

    def _collect_candidates(
        self,
        px: float,
        py: float,
        detections: Any,
        route_action: str,
        allow_left: bool,
        allow_right: bool,
        facing: str | None,
    ) -> tuple[list[_Candidate], list[_Candidate]]:
        if (
            detections is None
            or isinstance(detections, (str, bytes, Mapping))
            or not isinstance(detections, Iterable)
        ):
            return ([], [])

        in_range: list[_Candidate] = []
        approach: list[_Candidate] = []
        for det in detections:
            if not isinstance(det, Mapping):
                continue
            species = det.get("species")
            if not isinstance(species, str) or not species.strip():
                continue
            raw_score = det.get("score")
            if not _is_finite_number(raw_score):
                continue
            score = float(raw_score)
            if score < 0.0:
                continue
            raw_box = det.get("box")
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                continue
            if not all(_is_finite_number(v) for v in raw_box):
                continue
            x1, y1, x2, y2 = (float(v) for v in raw_box)
            if x2 <= x1 or y2 <= y1:
                continue
            width = x2 - x1
            if not math.isfinite(width):
                continue
            cx = x1 + 0.5 * width
            dx = cx - px
            dy = y2 - py
            if not (math.isfinite(cx) and math.isfinite(dx) and math.isfinite(dy)):
                continue
            if abs(dy) > self._layer_tolerance_px + _EPS:
                continue

            abs_dx = abs(dx)
            move_dir = "right" if dx > 0.0 else "left"
            if abs_dx <= self._range_f + _EPS:
                side = self._target_side(dx, route_action, allow_left, allow_right, facing)
                if side is None:
                    continue
                if side != facing and not self._can_move(side, allow_left, allow_right):
                    continue
                in_range.append(
                    _Candidate(
                        species=species,
                        dx=dx,
                        dy=dy,
                        abs_dx=abs_dx,
                        score=score,
                        box=(x1, y1, x2, y2),
                        side=side,
                        move_dir=move_dir,
                        in_range=True,
                    )
                )
            elif abs_dx <= self._approach_limit_px + _EPS:
                if not self._can_move(move_dir, allow_left, allow_right):
                    continue
                approach.append(
                    _Candidate(
                        species=species,
                        dx=dx,
                        dy=dy,
                        abs_dx=abs_dx,
                        score=score,
                        box=(x1, y1, x2, y2),
                        side=move_dir,
                        move_dir=move_dir,
                        in_range=False,
                    )
                )
        return (in_range, approach)

    def _select_candidate(
        self,
        candidates: list[_Candidate],
        tier: str,
        pref_dir: Optional[str],
        now: float,
    ) -> _Candidate:
        def sort_key(cand: _Candidate) -> tuple[float, float, float, str, tuple[float, float, float, float]]:
            cand_dir = cand.side if tier == "in_range" else cand.move_dir
            bias = self._direction_bias_px if (pref_dir is not None and cand_dir == pref_dir) else 0.0
            return (cand.abs_dx - bias, cand.abs_dx, -cand.score, cand.species, cand.box)

        held = self._held
        if (
            self._target_hold_sec > 0.0
            and held is not None
            and held.tier == tier
            and (now - held.selected_at) < self._target_hold_sec - _EPS
        ):
            matching = [
                cand
                for cand in candidates
                if cand.species == held.species
                and (cand.side if tier == "in_range" else cand.move_dir) == held.direction
                and _boxes_overlap(cand.box, held.box)
            ]
            if matching:
                chosen = min(matching, key=sort_key)
                self._held = _HeldTarget(
                    species=chosen.species,
                    direction=held.direction,
                    tier=tier,
                    box=chosen.box,
                    selected_at=held.selected_at,
                )
                return chosen

        chosen = min(candidates, key=sort_key)
        chosen_dir = chosen.side if tier == "in_range" else chosen.move_dir
        assert chosen_dir is not None
        self._held = _HeldTarget(
            species=chosen.species,
            direction=chosen_dir,
            tier=tier,
            box=chosen.box,
            selected_at=now,
        )
        return chosen

    def screen_attack(self, player, hits, facing, at):
        """A hidden marker cannot authorize a turn, approach or predictive shot."""
        if player is None or facing not in _SIDES or not self.ready(at):
            return "wait", "marker_missing", None
        targets, _ = self._collect_candidates(player.x, player.y, hits, "wait", False, False, facing)
        aligned = [hit for hit in targets if hit.side == facing]
        if not aligned:
            return "wait", "marker_missing", None
        chosen = self._select_candidate(aligned, "in_range", facing, at)
        return "attack", "target_attack", chosen.to_target()

    def plan(
        self,
        player: Any,
        detections: Any,
        route_action: str,
        route_reason: str,
        x: float,
        bounds: Any,
        now: float,
        *,
        stationary: bool = False,
        observed_facing: str | None = None,
        skip_aligned_turn: bool = False,
    ) -> tuple[str, str, Optional[dict[str, Any]]]:
        """Return ``(action, reason, target)`` without emitting any input."""
        if not isinstance(route_action, str) or not isinstance(route_reason, str):
            self._clear_hold()
            return ("stop", "route_invalid", None)
        r_action = route_action.strip()
        r_reason = route_reason
        if r_action not in _VALID_ROUTE_ACTIONS:
            self._clear_hold()
            return ("stop", "route_invalid", None)

        # Absolute priority for safety/route stops, waits, and inner-circle recovery.
        if r_action == "stop" or (r_action == "wait" and not (stationary and r_reason == "stationary")):
            self._clear_hold()
            return (r_action, r_reason, None)
        if stationary and r_action != "wait":
            return ("stop", "route_invalid", None)
        if r_reason.startswith("return_inner_"):
            if r_reason == "return_inner_left" and r_action != "left":
                self._clear_hold()
                return ("stop", "route_invalid", None)
            if r_reason == "return_inner_right" and r_action != "right":
                self._clear_hold()
                return ("stop", "route_invalid", None)
            self._clear_hold()
            return (r_action, r_reason, None)

        if not _is_finite_number(now):
            self._clear_hold()
            return ("stop", "invalid_time", None)
        t = float(now)
        if (self._last_plan_at is not None and t < self._last_plan_at) or (
            self._last_attack_at is not None and t < self._last_attack_at
        ):
            self._clear_hold()
            return ("stop", "time_went_backwards", None)
        self._last_plan_at = t

        limits = self._resolve_bound_limits(bounds)
        if limits is None and not (stationary and bounds is None):
            self._clear_hold()
            return ("stop", "bounds_invalid", None)
        if not _is_finite_number(x):
            self._clear_hold()
            return ("stop", "position_invalid", None)

        # Stationary mode never borrows patrol movement. With no known span,
        # only the normal short facing taps are available, never an approach.
        ol, or_, pl, pr = limits or (None, None, -math.inf, math.inf)
        if stationary and ol is not None:
            pl, pr = ol, or_
        mx = float(x)
        if ol is not None and mx < ol - _EPS:
            self._clear_hold()
            return ("stop", "outside_left", None)
        if or_ is not None and mx > or_ + _EPS:
            self._clear_hold()
            return ("stop", "outside_right", None)
        if mx < pl - _EPS:
            self._clear_hold()
            if ol is not None:
                return ("right", "return_inner_right", None)
            return ("stop", "outside_inner_left", None)
        if mx > pr + _EPS:
            self._clear_hold()
            if or_ is not None:
                return ("left", "return_inner_left", None)
            return ("stop", "outside_inner_right", None)

        turn_left = pl + self._turn_margin_px
        turn_right = pr - self._turn_margin_px
        allow_left = mx > turn_left + _EPS
        allow_right = mx < turn_right - _EPS

        if player is None:
            return self._route_fallback(r_action, r_reason, allow_left, allow_right)
        raw_px = getattr(player, "x", None)
        raw_py = getattr(player, "y", None)
        if not (_is_finite_number(raw_px) and _is_finite_number(raw_py)):
            return self._route_fallback(r_action, r_reason, allow_left, allow_right)
        px = float(raw_px)
        py = float(raw_py)

        # Visual alignment is valid for this frame only. A contradictory
        # observation always cancels stale directional feedback.
        if observed_facing in _SIDES and observed_facing != self._facing:
            self._facing = None
        facing = observed_facing if skip_aligned_turn and observed_facing in _SIDES else self._facing
        in_range, approach = self._collect_candidates(
            px, py, detections, r_action, allow_left, allow_right, facing
        )
        # Avoid bouncing out again immediately after turning at a boundary.
        # A target outside the patrol interval is fine if it can be hit from inside.
        reach = {"left": (mx - turn_left) * self._scale + self._range_f,
                 "right": (turn_right - mx) * self._scale + self._range_f}
        approach = [mob for mob in approach if mob.abs_dx <= reach[mob.move_dir]]
        pref_dir = facing if facing in _SIDES else r_action

        if in_range:
            chosen = self._select_candidate(in_range, "in_range", pref_dir, t)
            side = chosen.side
            assert side is not None
            if facing != side:
                if not self._can_move(side, allow_left, allow_right):
                    return self._route_fallback(r_action, r_reason, allow_left, allow_right)
                return (f"face_{side}", "target_face", chosen.to_target())
            if not self.ready(t):
                return ("wait", "attack_cooldown", chosen.to_target())
            return ("attack", "target_attack", chosen.to_target())

        if approach and not stationary:
            chosen = self._select_candidate(approach, "approach", pref_dir, t)
            move_dir = chosen.move_dir
            if not self._can_move(move_dir, allow_left, allow_right):
                return self._route_fallback(r_action, r_reason, allow_left, allow_right)
            return (move_dir, "approach", chosen.to_target())

        return self._route_fallback(r_action, r_reason, allow_left, allow_right)
