"""Stationary ground and jump attacks using only current-frame direct detections."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from typing import Any

from src.decision.attack_strategy import ConeAttackRange, RectAttackRange, create_strategy
from src.decision.throw_cone import ThrowCone


def _finite_real(value: object) -> float | None:
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def return_priority_limits(job: Mapping[str, Any], override: int | None = None) -> tuple[int, int, int]:
    """The priority boundary changes arbitration only, never the authorized travel range."""
    knockback, loot, anchor = (job.get(key, {}) for key in ("knockback", "stationary_loot", "stationary_anchor"))
    if not all(isinstance(cfg, Mapping) for cfg in (knockback, loot, anchor)):
        raise ValueError("Invalid stationary return settings")
    arrival = _finite_real(knockback.get("contact_px"))
    reach = _finite_real(loot.get("max_dx_px"))
    if arrival is None or reach is None or arrival <= 0 or reach <= arrival:
        raise ValueError("Invalid stationary return range")
    low, high = math.ceil(arrival), math.floor(reach)
    value = anchor.get("return_priority_px", low) if override is None else override
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"--stationary-return-priority-px must be between {low} and {high}")
    return low, high, value


def validate_stationary_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the stationary attack geometry specific to the resolved action set."""
    loadout = profile.get("loadout")
    if not isinstance(loadout, Mapping):
        raise ValueError("--stationary requires a resolved loadout")
    job = loadout.get("job")
    if not isinstance(job, Mapping):
        raise ValueError("--stationary requires a job configuration")
    strategy = create_strategy(profile)
    if not strategy.supports_stationary:
        raise ValueError("Selected action set does not support stationary combat")
    bindings = profile.get("keybindings")
    if strategy.name == "direct":
        if (loadout.get("attack_mode") not in ("skill", "basic") or not isinstance(bindings, Mapping)
                or not bindings.get("attack") or bindings.get("jump_combo")):
            raise ValueError("Stationary direct combat requires a ground attack binding")
        return {}
    if (loadout.get("attack_mode") != "jump_throw" or not isinstance(bindings, Mapping)
            or not bindings.get("jump_combo")):
        raise ValueError("--stationary requires a configured jump-throw attack key")
    cone = job.get("throw_cone")
    if not isinstance(cone, Mapping):
        raise ValueError("--stationary requires throw_cone settings")
    # Validate cone geometry immediately.
    ThrowCone(cone)
    trajectory = cone.get("trajectory")
    if not isinstance(trajectory, Mapping):
        raise ValueError("--stationary requires throw_cone.trajectory settings")
    for key in ("step_rise_px", "apex_lift_px"):
        value = _finite_real(trajectory.get(key))
        if value is None or value <= 0.0:
            raise ValueError(f"--stationary requires positive trajectory.{key}")
    high_jump = trajectory.get("high_jump")
    if not isinstance(high_jump, Mapping) or not all(
        _finite_real(high_jump.get(k)) is not None for k in ("delay_ms", "delay_jitter_ms", "timeout_ms")
    ):
        raise ValueError("--stationary requires trajectory.high_jump timing")
    return dict(cone)


def select_stationary_target(
    direct: Iterable[Mapping[str, Any]],
    position: tuple[float, float] | list[float] | None,
    facing: str | None,
    *,
    cone: ThrowCone | RectAttackRange,
    plate_offset: float,
    origin_offset: float,
    deadzone: float,
    reach: float,
    step_rise_px: float,
    apex_lift_px: float,
    allow_unknown_facing: bool = False,
) -> dict[str, Any] | None:
    """Pick a current-frame direct target and classify low vs high jump-throw by relative height.

    Never reads tracks, predictions, occlusion reviews, terrain spans, or weak candidates.
    Prefers targets on the currently faced side to avoid unnecessary turn taps.
    """
    if position is None or len(position) != 2 or (
        facing not in ("left", "right") and not (allow_unknown_facing and facing is None)
    ):
        return None
    px = _finite_real(position[0])
    py = _finite_real(position[1])
    if px is None or py is None:
        return None
    max_dx = reach - deadzone
    if max_dx <= deadzone or reach <= 0.0 or deadzone < 0.0:
        return None
    direct_ground = isinstance(cone, RectAttackRange)
    attack_range = cone if direct_ground else ConeAttackRange(
        cone,
        reach=reach,
        deadzone=deadzone,
        plate_offset=plate_offset,
        feet_offset=origin_offset - plate_offset,
        apex_lift_px=apex_lift_px,
    )

    origin_y = py - origin_offset
    player_feet = py - plate_offset
    best: tuple[tuple[bool, float, float], dict[str, Any]] | None = None
    for hit in direct:
        if not isinstance(hit, Mapping):
            continue
        species = hit.get("species")
        box = hit.get("box")
        if not isinstance(species, str) or not species or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        l, t, r, b = (_finite_real(v) for v in box)
        if l is None or t is None or r is None or b is None or not (l < r and t < b):
            continue
        tx = (l + r) / 2.0
        cy = (t + b) / 2.0
        feet = b
        dx = tx - px
        abs_dx = abs(dx)
        if not attack_range.in_horizontal(dx):
            continue
        dy = cy - origin_y
        if not math.isfinite(dy):
            continue
        if not attack_range.allows_floor(player_feet, feet):
            continue
        feet_rise = player_feet - feet
        center_rise = origin_y - cy
        is_upper = center_rise >= step_rise_px and feet_rise >= step_rise_px
        if direct_ground:
            if not attack_range.contains(dx, dy):
                continue
            mode = "ground"
        elif is_upper:
            if not attack_range.contains_apex(dx, dy, apex_lift_px):
                continue
            mode = "high"
        else:
            if not attack_range.contains(dx, dy, True):
                continue
            mode = "normal"
        side = "left" if dx < 0.0 else "right"
        key = (side != facing, abs_dx, abs(dy))
        if best is None or key < best[0]:
            best = (
                key,
                {
                    "side": side,
                    "throw_mode": mode,
                    "target_species": species,
                    "target_dx": dx,
                    "target_dy": dy,
                    "feet_rise": feet_rise,
                    "center_rise": center_rise,
                    "target_box": [l, t, r, b],
                },
            )
    return None if best is None else best[1]


def edge_plate(glyphs, name, side_cfg, margin):
    """Match at least half the calibrated name at a clipped screen edge."""
    import cv2
    import numpy as np

    h, w = name.shape
    half = w // 2
    width = glyphs.shape[1]
    candidates = []
    for left in (True, False):
        # Search only centers for which the full name extends outside the frame.
        patch = name[:, half:] if left else name[:, :half + 1]
        if np.count_nonzero(patch) < side_cfg["min_pixels"]:
            continue
        start = 0 if left else width - w + 1
        roi = glyphs[:, start:start + w - 1]
        scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        scores[max(0, y-h):y+h] = -1
        center = x if left else start + x + half
        candidates.append((best, float(scores.max()), (center, y + h//2)))
    if candidates:
        best, rival, point = max(candidates)
        if best >= side_cfg["min_score"] and best - rival >= margin and all(
            best - score >= margin for score, _, pos in candidates if pos != point
        ):
            return point
    return None

class StationaryForeground:
    """Use the calibrated foreground only at its observed screen edge and floor."""

    def __init__(self, profile):
        from src.decision.v09 import settings, template
        from src.scene.support import Support

        self.cfg = cfg = profile["loadout"]["job"].get("stationary_foreground")
        if not cfg:
            return
        self.tile = template(settings(profile), cfg["template"])
        detection = profile["vision"]["detection"]
        motion = detection["motion"]
        self.support = Support(dict(motion["support"], **cfg["support"]),
                               detection["sample_studio"]["ignore_rects"] + motion.get("ignore_rects", []))

    def span(self, frame, x, floor):
        import cv2

        if not self.cfg or x > self.cfg["max_x"]:
            return None
        h, w = self.tile.shape
        l, t = self.cfg["left"], floor + self.cfg["below_floor"]
        roi = frame[t:t+h, l:l+w]
        if roi.shape[:2] != (h, w):
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if cv2.matchTemplate(gray, self.tile, cv2.TM_CCOEFF_NORMED)[0, 0] < self.cfg["score"]:
            return None
        span = self.support.span(frame, x, floor)
        if span and span[0] <= l and span[1] >= l+w:
            return span[0], min(span[1], self.cfg["max_x"])
        return None
