"""Optional short-range same-layer knockback return check for stationary mode."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from src.core import frame_work
from src.decision import knockback
from src.decision.home_return import home_return_settings
from src.decision.v09 import settings as v09_settings
from src.decision.v10 import v10_settings
from src.decision.v112 import settings as v112_settings
from src.scene.motion import Camera, MotionSettings, PlayerMotion
from src.scene.support import Support


def _finite_real(value: object) -> float | None:
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive_real(value: object, name: str) -> float:
    number = _finite_real(value)
    if number is None or number <= 0.0:
        raise ValueError(f"Invalid {name}")
    return number


def _non_negative_real(value: object, name: str) -> float:
    number = _finite_real(value)
    if number is None or number < 0.0:
        raise ValueError(f"Invalid {name}")
    return number


def _valid_box(box: object) -> tuple[int, int, int, int] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    coords = [_finite_real(v) for v in box]
    if any(v is None for v in coords):
        return None
    l, t, r, b = coords  # type: ignore[misc]
    if not (l < r and t < b):
        return None
    return math.floor(l), math.floor(t), math.ceil(r), math.ceil(b)


_HARD_HAZARD_STATUSES = frozenset(("layer_changed", "too_far", "hanging", "map_mismatch", "map_changed"))


def _valid_span(span: object) -> tuple[int, int] | None:
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    left, right = _finite_real(span[0]), _finite_real(span[1])
    if left is None or right is None or not (left < right):
        return None
    lo, hi = math.ceil(left), math.floor(right)
    return (lo, hi) if lo < hi else None


class StationaryReturn:
    """Authorize short same-layer steps back to the initial anchor.

    All thresholds are read from a resolved profile (job.knockback, job.home_return,
    job.hp_animation, motion/support, sample_studio, v112, v10, and walk_smoothing/v09,
    plus job.stationary_loot.max_dx_px and abort_cooldown_sec in persistent or handover mode).
    The initial anchor and its camera reference frame never rebase.
    """

    def __init__(self, profile: Mapping[str, Any], *, persistent: bool = False,
                 priority_px: int | None = None) -> None:
        if not isinstance(profile, Mapping):
            raise ValueError("StationaryReturn requires a resolved profile mapping")
        loadout = profile.get("loadout")
        if not isinstance(loadout, Mapping):
            raise ValueError("StationaryReturn requires a resolved loadout")
        job = loadout.get("job")
        character = loadout.get("character")
        if not isinstance(job, Mapping) or not isinstance(character, Mapping):
            raise ValueError("StationaryReturn requires loadout job and character mappings")

        navigation = profile.get("navigation")
        local_target = navigation.get("local_target") if isinstance(navigation, Mapping) else None
        if not isinstance(local_target, Mapping):
            raise ValueError("StationaryReturn requires navigation.local_target")
        grace = _positive_real(local_target.get("max_age_sec"), "navigation.local_target.max_age_sec")

        kb = knockback.settings(dict(job), grace)
        if kb is None:
            raise ValueError("StationaryReturn requires job.knockback settings")
        hr = home_return_settings(dict(job))
        if hr is None:
            raise ValueError("StationaryReturn requires enabled job.home_return settings")

        hp_anim = job.get("hp_animation")
        if not isinstance(hp_anim, Mapping):
            raise ValueError("StationaryReturn requires job.hp_animation settings")
        self.hp_min_drop = _positive_real(hp_anim.get("min_drop"), "job.hp_animation.min_drop")
        # Validate hp_animation.max_gap_sec so malformed configs fail fast.
        _positive_real(hp_anim.get("max_gap_sec"), "job.hp_animation.max_gap_sec")

        vision = profile.get("vision")
        detection = vision.get("detection") if isinstance(vision, Mapping) else None
        if not isinstance(detection, Mapping):
            raise ValueError("StationaryReturn requires vision.detection settings")
        motion_raw = detection.get("motion")
        studio = detection.get("sample_studio")
        appearance = detection.get("mob_appearance")
        if not isinstance(motion_raw, Mapping) or not isinstance(studio, Mapping) or not isinstance(appearance, Mapping):
            raise ValueError("StationaryReturn requires motion, sample_studio, and mob_appearance settings")

        raw_size = appearance.get("frame_size")
        if (
            not isinstance(raw_size, (list, tuple))
            or len(raw_size) != 2
            or any(type(v) is not int or v <= 0 for v in raw_size)
        ):
            raise ValueError("Invalid mob_appearance.frame_size")
        self.frame_size = (int(raw_size[0]), int(raw_size[1]))

        self.motion = MotionSettings(**dict(motion_raw))
        if not self.motion.support:
            raise ValueError("StationaryReturn requires motion.support settings")
        self.plate_offset = int(self.motion.support["plate_offset"])
        self.origin_confirm_frames = int(self.motion.support["settle_frames"])

        pose_region = character.get("pose_region")
        if (
            not isinstance(pose_region, (list, tuple))
            or len(pose_region) != 4
            or any(type(v) is not int for v in pose_region)
            or pose_region[0] >= pose_region[2]
            or pose_region[1] >= pose_region[3]
        ):
            raise ValueError("Invalid character pose_region")
        self._pose_region = tuple(int(v) for v in pose_region)

        stability = v112_settings(profile)
        self.settle_confirm_frames = int(stability["confirm_frames"])
        runtime = v10_settings(profile)["runtime"]
        self.max_gap_sec = _positive_real(runtime.get("max_gap_sec"), "v10.runtime.max_gap_sec")

        walk_smoothing = job.get("walk_smoothing")
        if isinstance(walk_smoothing, Mapping) and "max_dy_px" in walk_smoothing:
            self.layer_tol_px = _non_negative_real(walk_smoothing["max_dy_px"], "job.walk_smoothing.max_dy_px")
        else:
            search_cfg = v09_settings(profile).get("search", {})
            self.layer_tol_px = _non_negative_real(search_cfg.get("floor_slop"), "v09.search.floor_slop")

        self.persistent = bool(persistent)
        loot_cfg = job.get("stationary_loot")
        if isinstance(loot_cfg, Mapping):
            self.loot_max_dx_px = _positive_real(loot_cfg.get("max_dx_px"), "job.stationary_loot.max_dx_px")
            self.cooldown_sec = _non_negative_real(
                loot_cfg.get("abort_cooldown_sec"), "job.stationary_loot.abort_cooldown_sec"
            )
        elif self.persistent:
            raise ValueError("StationaryReturn persistent mode requires job.stationary_loot settings")
        else:
            self.loot_max_dx_px = float(kb["reach_px"])
            self.cooldown_sec = 0.0

        self.max_dx_px = self.loot_max_dx_px if self.persistent else float(kb["reach_px"])
        self.arrival_px = float(kb["contact_px"])
        self.hit_window_sec = float(kb["lookahead_sec"])
        self.pulse_sec = float(kb["pulse_sec"])
        self.timeout_sec = float(hr["timeout_sec"])
        self.max_attempts = int(hr["max_attempts"])

        scene_cfg = detection.get("scene")
        if isinstance(scene_cfg, Mapping) and scene_cfg.get("partial_memory_sec") is not None:
            raw_occ = _positive_real(
                scene_cfg.get("partial_memory_sec"), "vision.detection.scene.partial_memory_sec"
            )
            self.occlusion_grace_sec = min(self.timeout_sec, raw_occ)
        else:
            self.occlusion_grace_sec = min(self.timeout_sec, self.hit_window_sec)
        self.no_progress_sec = min(self.timeout_sec, max(self.hit_window_sec, self.timeout_sec / 2.0))
        self.min_progress_px = max(
            self.motion.inlier_px * 2.0,
            self.motion.walk_px_sec * self.max_gap_sec,
        )

        studio_copy = {
            "area": list(studio["area"]),
            "ignore_rects": [list(r) for r in studio.get("ignore_rects", ())],
        }
        self.camera = Camera(self.motion, studio_copy)
        self.camera.ignore.extend(list(r) for r in stability["camera_exclusions"])
        from src.decision.stationary import StationaryForeground, return_priority_limits
        self._priority_limits = return_priority_limits(job, priority_px) if self.persistent else None
        self.priority_px = self._priority_limits[2] if self.persistent else None
        self._priority_since: float | None = None
        self.foreground = StationaryForeground(profile)
        from src.decision.stationary_anchor import StationaryAnchor
        self.anchor = StationaryAnchor(profile)
        self.support = Support(self.motion.support, self.camera.ignore)
        self.player_motion = PlayerMotion(self.motion)

        self._origin: tuple[int, int] | None = None
        self._origin_feet: int | None = None
        self._anchor_previous: tuple[np.ndarray, np.ndarray] | None = None
        self._cand_previous: tuple[np.ndarray, np.ndarray] | None = None
        self._cand_pos: tuple[int, int] | None = None
        self._origin_frames = 0

        self._last_at: float | None = None
        self._stable_count = 0
        self._last_world_dx: float | None = None
        self._hp_samples: deque[tuple[float, float]] = deque()
        self._hit_at: float | None = None

        self._active = False
        self._loot_handover = False
        self._at_origin = False
        self._abandoned = False
        self._attempts = 0
        self._return_started_at = float("-inf")
        self._return_deadline = float("-inf")
        self._cooldown_until = float("-inf")
        self._occluded_since: float | None = None
        self._best_abs_dx: float | None = None
        self._progress_at: float | None = None

    def inherit_origin(self, prior) -> None:
        """Keep the immutable home, never an in-flight return or a loot trip."""
        self.priority_px = prior.priority_px
        if prior.origin is not None:
            self._origin = prior.origin
            self._origin_feet = prior._origin_feet
            self._anchor_previous = prior._anchor_previous
            self.anchor = prior.anchor

    def set_priority_px(self, value: int) -> None:
        """A live edit never changes the anchor, travel limits or attempt budget."""
        limits = self._priority_limits
        if not limits or type(value) is not int or not limits[0] <= value <= limits[1]:
            raise ValueError("Invalid stationary return priority")
        self.priority_px = value

    @property
    def origin(self) -> tuple[int, int] | None:
        return self._origin

    @property
    def active(self) -> bool:
        return self._active

    @property
    def handover_active(self) -> bool:
        return self._loot_handover

    @property
    def at_origin(self) -> bool:
        return self._at_origin

    @property
    def _anchor_mode(self) -> bool:
        return self.persistent or self._loot_handover

    @property
    def _effective_max_dx_px(self) -> float:
        return self.loot_max_dx_px if self._anchor_mode else self.max_dx_px

    def _clear_attempt_tracking(self) -> None:
        self._priority_since = None
        self._occluded_since = None
        self._best_abs_dx = None
        self._progress_at = None

    def begin_loot_handover(self, at: float, hp: float | None = None) -> bool:
        """Accept a single return handover after StationaryLoot hits return_timeout."""
        now = _finite_real(at)
        if now is None or self._origin is None:
            return False
        self._last_at = now
        self._active = False
        self._loot_handover = True
        self._at_origin = False
        self._abandoned = False
        self._attempts = 0
        self._cooldown_until = float("-inf")
        self._clear_attempt_tracking()
        self._hit_at = None
        self._stable_count = 0
        self.player_motion.step(now, None, (0, 0))
        self._hp_samples.clear()
        hp_val = self._valid_hp(hp)
        if hp_val is not None:
            self._hp_samples.append((now, hp_val))
        return True

    def yield_to_loot(self, at: float, hp: float | None = None, *, arrived_origin: bool = False) -> None:
        """Keep anchor state synchronized while StationaryLoot owns movement."""
        now = _finite_real(at)
        if now is None:
            return
        self._last_at = now
        self._active = False
        self._hit_at = None
        self._stable_count = 0
        self._clear_attempt_tracking()
        self.player_motion.step(now, None, (0, 0))
        self._hp_samples.clear()
        hp_val = self._valid_hp(hp)
        if hp_val is not None:
            self._hp_samples.append((now, hp_val))
        if arrived_origin:
            self._loot_handover = False
            self._abandoned = False
            self._attempts = 0
            self._cooldown_until = float("-inf")

    def _done(
        self,
        row: dict[str, Any],
        status: str,
        side: str | None = None,
        *,
        dx: float | None = None,
        span: tuple[int, int] | None = None,
    ) -> str | None:
        row["return_status"] = status
        row["return_origin"] = self._origin
        if self.persistent:
            row["return_priority_px"] = self.priority_px
        if self._anchor_mode or dx is not None or span is not None:
            row["return_attempts"] = self._attempts
            if dx is not None:
                row["return_dx"] = round(float(dx), 1)
            if span is not None:
                row["return_span"] = [span[0], span[1]]
            if self._loot_handover:
                row["return_handover"] = True
        if side:
            if self._loot_handover:
                row["stationary_return_handover"] = True
            row["valid_until"] = min(row.get("valid_until", math.inf), self._return_deadline)
        return side

    def _boxes(self, row: Mapping[str, Any], position: tuple[int, int]) -> list[tuple[int, int, int, int]]:
        px, py = position
        l, t, r, b = self._pose_region
        boxes = [(px + l, py + t, px + r, py + b)]
        target = _valid_box(row.get("target_box"))
        if target is not None:
            boxes.append(target)
        return boxes

    def _valid_frame(self, frame: object) -> bool:
        w, h = self.frame_size
        return (
            isinstance(frame, np.ndarray)
            and frame.dtype == np.uint8
            and frame.shape == (h, w, 3)
        )

    def _valid_position(self, value: object) -> tuple[int, int] | None:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None
        fx, fy = _finite_real(value[0]), _finite_real(value[1])
        if fx is None or fy is None:
            return None
        px, py = round(fx), round(fy)
        w, h = self.frame_size
        if not (0 <= px < w and 0 <= py < h):
            return None
        return px, py

    def _valid_hp(self, hp: object) -> float | None:
        value = _finite_real(hp)
        if value is None or not (0.0 < value <= 100.0):
            return None
        return value

    def _record_hp(self, at: float, hp_val: float) -> None:
        cutoff = at - self.hit_window_sec
        while self._hp_samples and self._hp_samples[0][0] < cutoff:
            self._hp_samples.popleft()
        if self._hp_samples:
            peak = max(v for _, v in self._hp_samples)
            if peak - hp_val >= self.hp_min_drop:
                self._hit_at = at
                self._hp_samples.clear()
                self._hp_samples.append((at, hp_val))
                return
        self._hp_samples.append((at, hp_val))

    def _reset_tracking(self, at: float) -> None:
        self._stable_count = 0
        self._last_world_dx = None
        self.player_motion.step(at, None, (0, 0))
        if self._origin is None:
            self._cand_previous = None
            self._cand_pos = None
            self._origin_frames = 0

    def _finish_failed_attempt(self, now: float, hp_val: float | None) -> None:
        self._active = False
        self._abandoned = True
        self._hit_at = None
        self._clear_attempt_tracking()
        self._cooldown_until = now + self.cooldown_sec
        self._hp_samples.clear()
        if hp_val is not None:
            self._hp_samples.append((now, hp_val))
        if self._loot_handover and not self.persistent and self._attempts >= self.max_attempts:
            self._loot_handover = False

    def _handle_non_ok(
        self,
        row: dict[str, Any],
        status: str,
        now: float,
        hp_val: float | None,
        *,
        hard: bool,
        dx: float | None = None,
        span: tuple[int, int] | None = None,
    ) -> str | None:
        if self._active:
            if hard:
                self._finish_failed_attempt(now, hp_val)
                return self._done(row, status, dx=dx, span=span)
            if self._occluded_since is None:
                self._occluded_since = now
            if now - self._occluded_since >= self.occlusion_grace_sec:
                self._finish_failed_attempt(now, hp_val)
                row["return_cause"] = status
                return self._done(row, "occlusion_timeout", dx=dx, span=span)
            return self._done(row, status, dx=dx, span=span)
        if self._loot_handover:
            if not self.persistent and self._attempts >= self.max_attempts:
                self._loot_handover = False
                return self._done(row, "max_attempts", dx=dx, span=span)
            if now >= self._cooldown_until:
                if self._occluded_since is None:
                    self._occluded_since = now
                if now - self._occluded_since >= self.occlusion_grace_sec:
                    self._loot_handover = False
                    self._occluded_since = None
        return self._done(row, status, dx=dx, span=span)

    def _step_anchor(
        self,
        frame: np.ndarray,
        row: dict[str, Any],
        pos: tuple[int, int],
        view: str,
        delta: tuple[int, int],
        motion_state: str,
        hp_val: float,
        now: float,
    ) -> str | None:
        assert self._origin is not None
        options = {}
        scrolling = getattr(self.anchor, "terrain", None) is not None
        if scrolling:
            options["camera_frames"] = self._anchor_previous, self.camera.previous
        result = self.anchor.check(frame, pos, self._origin, view, delta, **options)
        if trace := getattr(self.anchor, "terrain_trace", None):
            row["minimap_terrain"] = dict(trace)
        # Keep measurements on rejected frames too. Only an OK result authorizes movement.
        row["return_observation"] = {
            "screen_dx": int(pos[0] - self._origin[0]),
            "screen_dy": int(pos[1] - self._origin[1]),
            "view": view, "camera_delta": [int(v) for v in delta],
            "motion": motion_state, "stable_frames": self._stable_count,
        }
        if ground := getattr(self.anchor, "ground_trace", None):
            row["return_observation"]["ground_match"] = dict(ground)
        if not isinstance(result, (tuple, list)) or len(result) != 3:
            return self._handle_non_ok(row, "anchor_invalid", now, hp_val, hard=False)
        status, raw_dx, raw_span = result
        row["return_observation"]["anchor_dx"] = _finite_real(raw_dx)
        if status != "ok":
            if scrolling:
                self._stable_count = 0
                self._last_world_dx = None
            reject = status if isinstance(status, str) and status else "anchor_rejected"
            return self._handle_non_ok(
                row, reject, now, hp_val, hard=reject in _HARD_HAZARD_STATUSES
            )
        dx = _finite_real(raw_dx)
        if dx is None:
            return self._handle_non_ok(row, "anchor_invalid_dx", now, hp_val, hard=False)
        if scrolling:
            # The camera can follow a knockback while the nameplate remains
            # stationary on screen. Require a settled world offset before starting.
            if self._last_world_dx is not None:
                step = dx - self._last_world_dx
                row["return_observation"]["world_step_px"] = step
                if not self._active and abs(step) > self.motion.inlier_px:
                    self._stable_count = 0
            elif not self._active:
                self._stable_count = min(self._stable_count, 1)
            self._last_world_dx = dx
            row["return_observation"]["stable_frames"] = self._stable_count
        span = _valid_span(raw_span)

        if abs(dx) <= self.arrival_px:
            was_active = self._active
            was_handover = self._loot_handover
            self._active = False
            self._loot_handover = False
            self._at_origin = True
            self._clear_attempt_tracking()
            self._abandoned = False
            self._attempts = 0
            self._cooldown_until = float("-inf")
            self._hit_at = None
            self._hp_samples.clear()
            self._hp_samples.append((now, hp_val))
            return self._done(
                row, "returned" if (was_active or was_handover) else "at_origin", dx=dx, span=span
            )

        if abs(dx) > self._effective_max_dx_px:
            return self._handle_non_ok(row, "too_far", now, hp_val, hard=True, dx=dx, span=span)

        if row.get("supply") or row.get("hungry"):
            self._occluded_since = None
            status = "supply_active" if row.get("supply") else "feed_active"
            return self._done(row, status, dx=dx, span=span)

        if span is None:
            return self._handle_non_ok(row, "no_support", now, hp_val, hard=False, dx=dx)

        px = pos[0]
        left, right = span
        if not (left <= px <= right):
            return self._handle_non_ok(row, "no_support", now, hp_val, hard=False, dx=dx, span=span)

        side = "left" if dx > 0 else "right"
        if (side == "left" and px <= left) or (side == "right" and px >= right):
            return self._handle_non_ok(row, "span_edge", now, hp_val, hard=False, dx=dx, span=span)

        self._occluded_since = None

        # Finish a started trip to the arrival band. A new target on the way
        # back must not oscillate ownership at the outer priority boundary.
        combat = row.get("action") == "attack" and row.get("eligible") is True
        if self.persistent and not self._active and not self._loot_handover:
            if abs(dx) <= self.priority_px and combat:
                self._priority_since = None
                return self._done(row, "attack_priority", dx=dx, span=span)

        if self._active:
            if motion_state == "abrupt":
                if self.persistent and combat:
                    row["return_hold_attack"] = True
                return self._done(row, "settling", dx=dx, span=span)
            abs_dx = abs(dx)
            if self._best_abs_dx is None or self._progress_at is None:
                self._best_abs_dx = abs_dx
                self._progress_at = now
            elif self._best_abs_dx - abs_dx >= self.min_progress_px:
                self._best_abs_dx = abs_dx
                self._progress_at = now
            elif now - self._progress_at >= self.no_progress_sec:
                self._finish_failed_attempt(now, hp_val)
                return self._done(row, "no_progress", dx=dx, span=span)
            return self._done(row, "returning", side, dx=dx, span=span)

        if self._attempts >= self.max_attempts:
            if self._loot_handover and not self.persistent:
                self._loot_handover = False
            return self._done(row, "max_attempts", dx=dx, span=span)

        if now < self._cooldown_until:
            return self._done(row, "cooldown", dx=dx, span=span)

        if motion_state == "abrupt" or self._stable_count < self.settle_confirm_frames:
            # Give a verified, out-of-band return a brief chance to settle
            # instead of restarting a jump on every landing. Never walk early.
            if self.persistent and abs(dx) > self.priority_px and combat:
                if self._priority_since is None:
                    self._priority_since = now
                if now - self._priority_since < self.occlusion_grace_sec:
                    row["return_hold_attack"] = True
            return self._done(row, "settling", dx=dx, span=span)

        self._active = True
        self._abandoned = False
        self._return_started_at = now
        self._return_deadline = now + self.timeout_sec
        self._best_abs_dx = abs(dx)
        self._progress_at = now
        self._occluded_since = None
        self._attempts += 1
        self._hit_at = None
        self._hp_samples.clear()
        self._hp_samples.append((now, hp_val))
        return self._done(row, "returning", side, dx=dx, span=span)

    def _expire_active(self, hp_val: float | None, at: float) -> None:
        self._active = False
        self._abandoned = True
        self._hit_at = None
        self._stable_count = 0
        self._hp_samples.clear()
        if hp_val is not None:
            self._hp_samples.append((at, hp_val))

    def _compare_anchor(
        self,
        reference: tuple[np.ndarray, np.ndarray],
        gray: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
    ) -> tuple[str, tuple[int, int]]:
        self.camera.previous = reference
        view, delta, _ = self.camera.inspect(gray, boxes, reset=False)
        return view, delta

    def _set_candidate(self, gray: np.ndarray, boxes: list[tuple[int, int, int, int]], pos: tuple[int, int]) -> None:
        self.camera.inspect(gray.copy(), boxes, reset=True)
        self._cand_previous = self.camera.previous
        self._cand_pos = pos
        self._origin_frames = 1

    def _lock_origin(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        row: dict[str, Any],
        pos: tuple[int, int],
        feet_y: int,
        motion_state: str,
        hp_val: float | None,
        at: float,
    ) -> str:
        px, py = pos
        if not (self.support.span(frame, px, feet_y) or self.foreground.span(frame, px, feet_y)):
            row["return_cause"] = "no_support"
            self._cand_previous = None
            self._cand_pos = None
            self._origin_frames = 0
            return "initializing"
        boxes = self._boxes(row, pos)
        if self._cand_previous is None or self._cand_pos is None:
            row["return_cause"] = "first_sample"
            self._set_candidate(gray, boxes, pos)
            return "initializing"
        view, delta = self._compare_anchor(self._cand_previous, gray, boxes)
        cand_feet = self._cand_pos[1] - self.plate_offset
        if (
            view != "stable"
            or delta != (0, 0)
            or motion_state != "still"
            or abs(px - self._cand_pos[0]) > self.arrival_px
            or abs(feet_y - cand_feet) > self.layer_tol_px
        ):
            row["return_cause"] = "camera_unstable" if view != "stable" or any(delta) else "player_unstable"
            self._set_candidate(gray, boxes, pos)
            return "initializing"
        self._origin_frames += 1
        if self._origin_frames < self.origin_confirm_frames:
            row["return_cause"] = "confirming"
            return "initializing"
        self._origin = pos
        self._origin_feet = feet_y
        self._anchor_previous = self._cand_previous
        self._cand_previous = None
        self._cand_pos = None
        self._hp_samples.clear()
        self._hit_at = None
        if hp_val is not None:
            self._hp_samples.append((at, hp_val))
        self.anchor.lock(frame, pos)
        self._at_origin = True
        return "at_origin"

    def observe_startup(self, frame: np.ndarray, row: dict[str, Any], at: float) -> None:
        """Measure the starting point before a first hit or jump can displace it."""
        if self._origin is not None or not self.persistent:
            return
        # Before the origin exists, step can only collect/lock it. No direction,
        # loot or combat request can be emitted during the warning interlock.
        self.step(frame, row, None, at)
        if self._origin is not None:
            self._reset_tracking(at)
            self._last_at = None

    def step(self, frame: np.ndarray | None, row: dict[str, Any], hp: float | None, at: float) -> str | None:
        now = _finite_real(at)
        if now is None or (self._last_at is not None and now <= self._last_at):
            self._at_origin = False
            return self._done(row, "invalid_time")
        self._at_origin = False
        gap = self._last_at is not None and now - self._last_at > self.max_gap_sec
        self._last_at = now
        hp_val = self._valid_hp(hp)

        if self._active and now >= self._return_deadline:
            if self._anchor_mode:
                self._finish_failed_attempt(now, hp_val)
            else:
                self._expire_active(hp_val, now)
            if gap:
                self._reset_tracking(now)
            return self._done(row, "timeout")

        if gap:
            self._hp_samples.clear()
            self._hit_at = None
            if self._anchor_mode and self._active:
                self._finish_failed_attempt(now, hp_val)
            elif self._active:
                self._active = False
            self._reset_tracking(now)
            return self._done(row, "capture_gap")

        if not self._valid_frame(frame):
            self._reset_tracking(now)
            if self._origin is not None and self._anchor_mode:
                return self._handle_non_ok(row, "frame_size", now, hp_val, hard=False)
            return self._done(row, "frame_size")

        if self._origin is not None and hp_val is not None:
            self._record_hp(now, hp_val)

        pos = self._valid_position(row.get("position"))
        if pos is None:
            self._reset_tracking(now)
            if self._origin is not None and self._anchor_mode:
                return self._handle_non_ok(row, "no_plate", now, hp_val, hard=False)
            return self._done(row, "no_plate")

        if row.get("head_only"):
            self._reset_tracking(now)
            if self._origin is not None and self._anchor_mode:
                return self._handle_non_ok(row, "head_only", now, hp_val, hard=False)
            return self._done(row, "head_only")

        facing = row.get("facing")
        if facing == "back":
            self._reset_tracking(now)
            if self._origin is not None and self._anchor_mode:
                return self._handle_non_ok(row, "hanging", now, hp_val, hard=True)
            return self._done(row, "hanging")
        if facing not in ("left", "right") and not (facing is None and row.get("pose_missing")):
            self._reset_tracking(now)
            if self._origin is not None and self._anchor_mode:
                return self._handle_non_ok(row, "face_unconfirmed", now, hp_val, hard=False)
            return self._done(row, "face_unconfirmed")

        px, py = pos
        feet_y = py - self.plate_offset
        gray = frame_work.grayscale(frame)
        motion = self.player_motion.step(now, pos, (0, 0))
        motion_state = motion["state"]

        if self._origin is None:
            status = self._lock_origin(frame, gray, row, pos, feet_y, motion_state, hp_val, now)
            return self._done(row, status)

        if motion_state == "still":
            self._stable_count += 1
        else:
            self._stable_count = 0

        if hp_val is None:
            if self._anchor_mode:
                return self._handle_non_ok(row, "hp_unavailable", now, None, hard=False)
            return self._done(row, "hp_unavailable")

        assert self._anchor_previous is not None and self._origin_feet is not None
        view, delta = self._compare_anchor(self._anchor_previous, gray, self._boxes(row, pos))
        if self._anchor_mode:
            return self._step_anchor(frame, row, pos, view, delta, motion_state, hp_val, now)
        if view == "shift" or delta != (0, 0):
            return self._done(row, "camera_shift")
        if view != "stable":
            return self._done(row, "camera_uncertain")

        if abs(feet_y - self._origin_feet) > self.layer_tol_px:
            return self._done(row, "layer_changed")

        dx = px - self._origin[0]
        if abs(dx) <= self.arrival_px:
            was_active = self._active
            self._active = False
            if was_active or self._abandoned or self._attempts:
                self._abandoned = False
                self._attempts = 0
                self._hit_at = None
                self._hp_samples.clear()
                self._hp_samples.append((now, hp_val))
            return self._done(row, "returned" if was_active else "at_origin")

        if abs(dx) > self.max_dx_px:
            return self._done(row, "too_far")

        if row.get("supply"):
            return self._done(row, "supply_active")

        span = self.support.span(frame, px, feet_y)
        if not span or not span[0] <= self._origin[0] <= span[1]:
            span = self.foreground.span(frame, px, feet_y) or span
        if span is None:
            return self._done(row, "no_support")
        left, right = span
        if not (left <= px <= right and left <= self._origin[0] <= right):
            return self._done(row, "origin_disconnected")

        side = "left" if dx > 0 else "right"
        if self._active:
            if motion_state == "abrupt":
                return self._done(row, "settling")
            return self._done(row, "returning", side)

        if self._hit_at is not None and now - self._hit_at > self.hit_window_sec:
            self._hit_at = None

        if self._attempts >= self.max_attempts:
            return self._done(row, "max_attempts")

        if self._hit_at is None:
            return self._done(row, "abandoned" if self._abandoned else "no_recent_hit")

        if self._stable_count < self.settle_confirm_frames:
            return self._done(row, "settling")

        self._active = True
        self._abandoned = False
        self._return_started_at = now
        self._return_deadline = now + self.timeout_sec
        self._attempts += 1
        self._hit_at = None
        self._hp_samples.clear()
        self._hp_samples.append((now, hp_val))
        return self._done(row, "returning", side)
