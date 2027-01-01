"""Optional periodic same-layer drop sweep and return for stationary mode."""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any
from queue import Empty

import cv2
import numpy as np

from src.decision import knockback
from src.decision.home_return import home_return_settings
from src.decision.stationary_return import StationaryReturn
from src.decision.v09 import drop_templates, settings as v09_settings, template
from src.scene.surface import Surface
from src.vision.floor_drops import FloorDrops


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


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Invalid {name}")
    return value


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {name}")
    return value


def stationary_loot_settings(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and assemble stationary loot settings from the resolved profile."""
    if not isinstance(profile, Mapping):
        raise ValueError("stationary_loot requires a resolved profile mapping")
    loadout = profile.get("loadout")
    job = loadout.get("job") if isinstance(loadout, Mapping) else None
    if not isinstance(job, Mapping):
        raise ValueError("stationary_loot requires loadout.job")
    raw = job.get("stationary_loot")
    if not isinstance(raw, Mapping):
        raise ValueError("stationary_loot requires job.stationary_loot settings")

    navigation = profile.get("navigation")
    local_target = navigation.get("local_target") if isinstance(navigation, Mapping) else None
    if not isinstance(local_target, Mapping):
        raise ValueError("stationary_loot requires navigation.local_target")
    grace = _positive_real(local_target.get("max_age_sec"), "navigation.local_target.max_age_sec")

    kb = knockback.settings(dict(job), grace)
    if kb is None:
        raise ValueError("stationary_loot requires job.knockback settings")
    hr = home_return_settings(dict(job))
    if hr is None:
        raise ValueError("stationary_loot requires enabled job.home_return settings")

    v09_cfg = v09_settings(dict(profile))
    drops_cfg = v09_cfg.get("floor_drops")
    if not isinstance(drops_cfg, Mapping):
        raise ValueError("stationary_loot requires v09.floor_drops settings")
    if not drops_cfg.get("templates"):
        raise ValueError("stationary_loot requires v09.floor_drops.templates")

    bindings = profile.get("keybindings")
    raw_loot_key = bindings.get("loot") if isinstance(bindings, Mapping) else None
    loot_key = raw_loot_key.strip().lower() if isinstance(raw_loot_key, str) else ""
    if not loot_key:
        raise ValueError("stationary_loot requires profile keybindings.loot")

    pulse_sec = _positive_real(kb.get("pulse_sec"), "job.knockback.pulse_sec")
    if pulse_sec >= grace:
        raise ValueError("stationary_loot pulse_sec must be smaller than max_age_sec")

    arrival_px = _positive_real(drops_cfg.get("arrival_px"), "floor_drops.arrival_px")
    merge_px = _positive_real(drops_cfg.get("merge_px"), "floor_drops.merge_px")
    approach_sec = _positive_real(drops_cfg.get("approach_sec"), "floor_drops.approach_sec")
    absent_sec = _positive_real(drops_cfg.get("absent_sec"), "floor_drops.absent_sec")
    if not (merge_px <= arrival_px and absent_sec < approach_sec):
        raise ValueError("Invalid floor_drops geometry or timing")

    return dict(
        loot_key=loot_key,
        interval_sec=_positive_real(raw.get("interval_sec"), "stationary_loot.interval_sec"),
        idle_delay_sec=_non_negative_real(raw.get("idle_delay_sec"), "stationary_loot.idle_delay_sec"),
        scan_interval_sec=_positive_real(raw.get("scan_interval_sec"), "stationary_loot.scan_interval_sec"),
        confirm_frames=_positive_int(raw.get("confirm_frames"), "stationary_loot.confirm_frames"),
        disappear_confirm_frames=_positive_int(
            raw.get("disappear_confirm_frames"), "stationary_loot.disappear_confirm_frames"
        ),
        max_dx_px=_positive_real(raw.get("max_dx_px"), "stationary_loot.max_dx_px"),
        edge_margin_px=_non_negative_real(raw.get("edge_margin_px"), "stationary_loot.edge_margin_px"),
        drop_edge_margin_px=_non_negative_real(raw.get("drop_edge_margin_px"), "stationary_loot.drop_edge_margin_px"),
        pet_wait_sec=_non_negative_real(raw.get("pet_wait_sec"), "stationary_loot.pet_wait_sec"),
        max_loot_presses=_non_negative_int(raw.get("max_loot_presses"), "stationary_loot.max_loot_presses"),
        loot_press_interval_sec=_positive_real(
            raw.get("loot_press_interval_sec"), "stationary_loot.loot_press_interval_sec"
        ),
        trip_timeout_sec=_positive_real(raw.get("trip_timeout_sec"), "stationary_loot.trip_timeout_sec"),
        abort_cooldown_sec=_non_negative_real(raw.get("abort_cooldown_sec"), "stationary_loot.abort_cooldown_sec"),
        recheck_drift_px=_non_negative_real(raw.get("recheck_drift_px"), "stationary_loot.recheck_drift_px"),
        pulse_sec=pulse_sec,
        return_arrival_px=_positive_real(kb.get("contact_px"), "job.knockback.contact_px"),
        return_timeout_sec=_positive_real(hr.get("timeout_sec"), "job.home_return.timeout_sec"),
        arrival_px=arrival_px,
        merge_px=merge_px,
        approach_sec=approach_sec,
        absent_sec=absent_sec,
    )


def _merge_if_overlapping(
    first: tuple[int, int],
    second: tuple[int, int],
    min_overlap: int,
) -> tuple[int, int] | None:
    overlap = min(first[1], second[1]) - max(first[0], second[0])
    if overlap >= min_overlap:
        return min(first[0], second[0]), max(first[1], second[1])
    return None


def connected_span(
    support: Any,
    foreground: Any,
    frame: np.ndarray,
    x: int,
    floor: int,
    anchor_x: int | None = None,
) -> tuple[tuple[int, int] | None, bool]:
    """Return a continuous current-frame floor span covering x.

    Connects a calibrated StationaryForeground segment only when an unoccluded
    normal Support.span genuinely overlaps it on the same frame and floor row.
    Never extends max_x blindly or bridges a gap.
    """
    min_overlap = int(support.cfg.window)
    base = support.span(frame, x, floor)
    fg = foreground.span(frame, x, floor) if foreground is not None else None
    merged = False

    if base is not None and fg is not None:
        joined = _merge_if_overlapping(base, fg, min_overlap)
        if joined is not None:
            span = joined
            merged = joined != base
        else:
            span = base
    elif base is not None:
        span = base
    elif fg is not None:
        span = fg
        fl, fr = fg
        probes: list[int] = []
        step = max(1, min_overlap)
        for px in (fr, max(fl, fr - step), fl, min(fr, fl + step), (fl + fr) // 2):
            if fl <= px <= fr and px not in probes:
                probes.append(px)
        for px in probes:
            neighbor = support.span(frame, px, floor)
            if neighbor is None:
                continue
            joined = _merge_if_overlapping(fg, neighbor, min_overlap)
            if joined is not None:
                span = joined
                merged = joined != fg
                break
    else:
        return None, False

    # On the return leg the player can stand right of foreground.max_x while
    # the anchor lies inside the left occluded rock; verify the rock template
    # on this exact frame and require real overlap with the current span.
    if (
        anchor_x is not None
        and foreground is not None
        and not (span[0] <= anchor_x <= span[1])
    ):
        anchor_fg = foreground.span(frame, anchor_x, floor)
        if anchor_fg is not None:
            joined = _merge_if_overlapping(span, anchor_fg, min_overlap)
            if joined is not None:
                span = joined
                merged = True
    return span, merged


class StationaryLoot:
    """Periodic same-layer drop sweep reusing StationaryReturn's anchor and safety checks."""

    def __init__(
        self,
        profile: Mapping[str, Any],
        return_policy: StationaryReturn,
        *,
        loot_events: Any = None,
        drops: FloorDrops | None = None,
    ) -> None:
        self.cfg = stationary_loot_settings(profile)
        self.return_policy = return_policy
        self.loot_events = loot_events
        if drops is None:
            v09_cfg = v09_settings(dict(profile))
            fd_cfg = v09_cfg["floor_drops"]
            drops = FloorDrops(fd_cfg, drop_templates(v09_cfg))
        self.drops = drops

        self.interval_sec = self.cfg["interval_sec"]
        self.idle_delay_sec = self.cfg["idle_delay_sec"]
        self.scan_interval_sec = self.cfg["scan_interval_sec"]
        self.confirm_frames = self.cfg["confirm_frames"]
        self.disappear_confirm_frames = self.cfg["disappear_confirm_frames"]
        self.max_dx_px = self.cfg["max_dx_px"]
        self.edge_margin_px = self.cfg["edge_margin_px"]
        self.drop_edge_margin_px = self.cfg["drop_edge_margin_px"]
        self.pet_wait_sec = self.cfg["pet_wait_sec"]
        self.max_loot_presses = self.cfg["max_loot_presses"]
        self.loot_press_interval_sec = self.cfg["loot_press_interval_sec"]
        self.trip_timeout_sec = self.cfg["trip_timeout_sec"]
        self.abort_cooldown_sec = self.cfg["abort_cooldown_sec"]
        self.recheck_drift_px = self.cfg["recheck_drift_px"]
        self.pulse_sec = self.cfg["pulse_sec"]
        self.return_arrival_px = self.cfg["return_arrival_px"]
        self.return_timeout_sec = self.cfg["return_timeout_sec"]
        self.arrival_px = self.cfg["arrival_px"]
        self.merge_px = self.cfg["merge_px"]
        self.approach_sec = self.cfg["approach_sec"]
        self.absent_sec = self.cfg["absent_sec"]

        self._stage = "idle"
        self._last_at: float | None = None
        self._next_scan_at = float("-inf")
        self._empty_since: float | None = None
        self._cooldown_until = float("-inf")
        self._cycle_due_at = None
        self._last_target_seen = float("-inf")

        # Drop tracking: list of dicts {x, first_at, last_at, hits}
        self._tracks: list[dict[str, float | int]] = []
        # Visited/suppressed piles stay suppressed while continuously visible.
        self._visited: dict[float, float] = {}
        self._first_drop_at: float | None = None
        self._last_detected: list[float] = []

        # Active trip state
        self._targets: list[float] = []
        self._target_x: float | None = None
        self._trigger_reason: str | None = None
        self._exit_reason: str | None = None
        self._trip_deadline = float("-inf")
        self._approach_deadline = float("-inf")
        self._return_deadline = float("-inf")
        self._absent_hits = 0
        self._loot_presses = 0
        self._next_recheck_at = float("-inf")
        self._last_loot_press_at = float("-inf")

    @property
    def active(self) -> bool:
        return self._stage != "idle"

    @property
    def stage(self) -> str:
        return self._stage

    def drain_events(self) -> None:
        if self.loot_events is None:
            return
        while True:
            try:
                item = self.loot_events.get_nowait()
            except Empty:
                break
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                continue
            sent_at, target_x = item
            at = _finite_real(sent_at)
            tx = _finite_real(target_x)
            if at is None or tx is None:
                continue
            if (
                self._stage == "recheck"
                and self._target_x is not None
                and abs(tx - self._target_x) <= self.merge_px
            ):
                self._loot_presses += 1
                self._last_loot_press_at = at
                self._next_recheck_at = at + self.loot_press_interval_sec

    def _record(
        self,
        row: dict[str, Any],
        status: str,
        *,
        span: tuple[int, int] | None = None,
        fg_merged: bool = False,
        detected: list[float] | None = None,
        confirmed: list[float] | None = None,
        exit_reason: str | None = None,
    ) -> None:
        if exit_reason is not None:
            self._exit_reason = exit_reason
        info: dict[str, Any] = dict(
            stage=self._stage,
            status=status,
            origin=list(self.return_policy.origin) if self.return_policy.origin is not None else None,
            span=list(span) if span is not None else None,
            fg_merged=bool(fg_merged),
            first_drop_at=None if self._first_drop_at is None else round(self._first_drop_at, 3),
            target_x=None if self._target_x is None else round(self._target_x, 1),
            targets=[round(x, 1) for x in self._targets],
            loot_presses=self._loot_presses,
            max_loot_presses=self.max_loot_presses,
            trigger=self._trigger_reason,
            exit_reason=self._exit_reason,
        )
        if detected is not None:
            info["drops"] = [round(x, 1) for x in detected]
        if confirmed is not None:
            info["confirmed"] = [round(x, 1) for x in confirmed]
        row["stationary_loot"] = info

    def _visit_pile(self, x: float, at: float) -> None:
        existing = next((q for q in self._visited if abs(q - x) <= self.merge_px), None)
        if existing is not None:
            self._visited[existing] = at
        else:
            self._visited[float(x)] = at

    def _is_visited(self, x: float) -> bool:
        return any(abs(q - x) <= self.merge_px for q in self._visited)

    def _update_drops(self, frame: np.ndarray, span: tuple[int, int], floor_y: int, at: float) -> tuple[list[float], list[float]]:
        surface = Surface(span[0], span[1], span[0], span[1], floor_y, 0)
        detected = self.drops.detect(frame, surface)
        self._last_detected = list(detected)
        self._visited = {q: seen for q, seen in self._visited.items() if at - seen <= self.absent_sec}
        for p in detected:
            matched_v = next((q for q in self._visited if abs(q - p) <= self.merge_px), None)
            if matched_v is not None:
                self._visited[matched_v] = at

        updated: list[dict[str, float | int]] = []
        used: set[int] = set()
        for p in detected:
            if self._is_visited(p):
                continue
            best_idx = None
            best_dist = math.inf
            for idx, tr in enumerate(self._tracks):
                if idx in used:
                    continue
                dist = abs(float(tr["x"]) - p)
                if dist <= self.merge_px and dist < best_dist:
                    best_idx = idx
                    best_dist = dist
            if best_idx is not None:
                used.add(best_idx)
                tr = self._tracks[best_idx]
                updated.append(
                    dict(
                        x=p,
                        first_at=float(tr["first_at"]),
                        last_at=at,
                        hits=int(tr["hits"]) + 1,
                    )
                )
            else:
                updated.append(dict(x=p, first_at=at, last_at=at, hits=1))

        # Keep already-confirmed tracks alive across brief occlusion up to absent_sec.
        # Unconfirmed 1-frame spikes must match on consecutive scans.
        for idx, tr in enumerate(self._tracks):
            if (
                idx not in used
                and int(tr["hits"]) >= self.confirm_frames
                and at - float(tr["last_at"]) <= self.absent_sec
            ):
                updated.append(tr)
        self._tracks = updated

        confirmed_tracks = [
            tr
            for tr in self._tracks
            if int(tr["hits"]) >= self.confirm_frames and float(tr["last_at"]) == at
        ]
        all_confirmed_tracks = [tr for tr in self._tracks if int(tr["hits"]) >= self.confirm_frames]
        if all_confirmed_tracks:
            self._first_drop_at = min(float(tr["first_at"]) for tr in all_confirmed_tracks)
        else:
            self._first_drop_at = None

        confirmed_xs = sorted(float(tr["x"]) for tr in confirmed_tracks)
        return detected, confirmed_xs

    def _reachable_drops(
        self,
        xs: list[float],
        span: tuple[int, int],
        origin_x: int,
    ) -> list[float]:
        left, right = span
        safe_l = left + self.edge_margin_px
        safe_r = right - self.edge_margin_px
        if safe_l > safe_r:
            return []
        result = []
        for x in xs:
            if not (left + self.drop_edge_margin_px <= x <= right - self.drop_edge_margin_px):
                continue
            if abs(x - origin_x) > self.max_dx_px:
                continue
            # Ensure a safe standing point exists within pet arrival distance.
            clamped = min(max(x, safe_l), safe_r)
            if abs(x - clamped) > self.arrival_px:
                continue
            result.append(x)
        result.sort(key=lambda p: (abs(p - origin_x), p))
        return result

    def _enter_returning(self, at: float, reason: str, *, visit_current: bool = False) -> None:
        if visit_current and self._target_x is not None:
            self._visit_pile(self._target_x, at)
        self._stage = "returning"
        self._target_x = None
        self._targets = []
        self._absent_hits = 0
        self._exit_reason = reason
        self._return_deadline = at + self.return_timeout_sec

    def _finish_trip(self, at: float, *, returned_home: bool, reason: str) -> None:
        self._stage = "idle"
        self._target_x = None
        self._targets = []
        self._absent_hits = 0
        self._loot_presses = 0
        self._trigger_reason = None
        self._exit_reason = reason
        self._empty_since = None
        self._next_scan_at = at + self.scan_interval_sec
        if not returned_home or reason not in ("cleared", "disappeared", "loot_exhausted"):
            self._cooldown_until = max(self._cooldown_until, at + self.abort_cooldown_sec)
        self._tracks = []
        self._first_drop_at = None

    def _select_next_target(
        self,
        detected: list[float],
        span: tuple[int, int],
        origin_x: int,
        at: float,
    ) -> bool:
        remaining = list(self._targets)
        self._targets = []
        for cand in remaining:
            if self._is_visited(cand):
                continue
            match = next((p for p in detected if abs(p - cand) <= self.merge_px), None)
            if match is None:
                continue
            if not self._reachable_drops([match], span, origin_x):
                continue
            self._targets.append(match)
        if not self._targets:
            return False
        self._target_x = self._targets.pop(0)
        self._last_target_seen = at
        self._absent_hits = 0
        self._loot_presses = 0
        self._next_recheck_at = float("-inf")
        self._approach_deadline = min(self._trip_deadline, at + self.approach_sec)
        self._stage = "approach"
        return True

    def _emit_move(self, row: dict[str, Any], side: str, at: float, limit: float) -> dict[str, Any]:
        row["stationary_loot_move"] = True
        row["loot_stage"] = self._stage
        row["loot_target_x"] = None if self._target_x is None else round(self._target_x, 1)
        row["valid_until"] = min(row.get("valid_until", math.inf), limit)
        return dict(action="wait", reason="stationary_loot", side=side, eligible=False, target_dx=None)

    def _emit_hold(self, row: dict[str, Any]) -> dict[str, Any]:
        row["loot_stage"] = self._stage
        row["loot_target_x"] = None if self._target_x is None else round(self._target_x, 1)
        return dict(action="wait", reason="stationary_loot_wait", side=None, eligible=False, target_dx=None)

    def _emit_pick(self, row: dict[str, Any], at: float) -> dict[str, Any]:
        row["stationary_loot_pick"] = True
        row["loot_stage"] = self._stage
        row["loot_target_x"] = None if self._target_x is None else round(self._target_x, 1)
        row["valid_until"] = min(row.get("valid_until", math.inf), self._trip_deadline)
        return dict(action="wait", reason="stationary_loot_pick", side=None, eligible=False, target_dx=None)

    def _check_anchor_camera(
        self,
        frame: np.ndarray,
        row: Mapping[str, Any],
        pos: tuple[int, int],
    ) -> str:
        ret = self.return_policy
        if ret._anchor_previous is None:
            return "camera_uncertain"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        view, delta = ret._compare_anchor(ret._anchor_previous, gray, ret._boxes(row, pos))
        if view == "shift" or delta != (0, 0):
            return "camera_shift"
        if view != "stable":
            return "camera_uncertain"
        if ret.anchor.sample is not None:
            status, map_dx = ret.anchor.map_offset(frame)
            if status != "ok":
                return status
            if abs(pos[0] - ret.origin[0] - map_dx) > ret.anchor.scale:
                return "anchor_mismatch"
        return "stable"

    def step(
        self,
        frame: np.ndarray | None,
        row: dict[str, Any],
        hp: float | None,
        at: float,
        *,
        combat_idle: bool = False,
        supply_active: bool = False,
        hungry_active: bool = False,
        return_active: bool = False,
    ) -> dict[str, Any] | None:
        self.drain_events()
        now = _finite_real(at)
        if now is None or (self._last_at is not None and now <= self._last_at):
            self._record(row, "invalid_time")
            return self._emit_hold(row) if self.active else None

        ret = self.return_policy
        gap = self._last_at is not None and now - self._last_at > ret.max_gap_sec
        self._last_at = now
        # Active return deadline check runs before capture-gap and early exits so timeout always hands over cleanly.
        if self._stage == "returning" and now >= self._return_deadline:
            self._empty_since = None
            self._finish_trip(now, returned_home=False, reason="return_timeout")
            self._record(row, "return_timeout", exit_reason="return_timeout")
            return None
        if gap:
            self._empty_since = None
            if self._stage in ("approach", "recheck"):
                self._enter_returning(now, "capture_gap")
                self._record(row, "capture_gap", exit_reason="capture_gap")
                return self._emit_hold(row)
            if self._stage == "returning":
                self._record(row, "capture_gap")
                return self._emit_hold(row)
            self._record(row, "capture_gap")
            return None

        if combat_idle:
            if self._empty_since is None:
                self._empty_since = now
        else:
            self._empty_since = None

        origin = ret.origin
        origin_feet = ret._origin_feet
        if origin is None or origin_feet is None:
            self._record(row, "initializing")
            return None

        if self._stage in ("approach", "recheck") and now >= self._trip_deadline:
            self._enter_returning(now, "trip_timeout", visit_current=True)

        if not ret._valid_frame(frame):
            self._record(row, "frame_size")
            return self._emit_hold(row) if self.active else None
        assert frame is not None

        if ret._valid_hp(hp) is None:
            self._record(row, "hp_unavailable")
            return self._emit_hold(row) if self.active else None

        pos = ret._valid_position(row.get("position"))
        if pos is None:
            self._record(row, "no_plate")
            return self._emit_hold(row) if self.active else None

        if row.get("head_only"):
            self._record(row, "head_only")
            return self._emit_hold(row) if self.active else None

        facing = row.get("facing")
        if facing == "back":
            self._record(row, "hanging")
            return self._emit_hold(row) if self.active else None
        if facing not in ("left", "right") and not (facing is None and row.get("pose_missing")):
            self._record(row, "face_unconfirmed")
            return self._emit_hold(row) if self.active else None

        if supply_active:
            self._record(row, "supply_active")
            return None
        if hungry_active:
            self._record(row, "hungry_active")
            return None

        if self._stage == "idle":
            if return_active:
                self._empty_since = None
                self._record(row, "return_active")
                return None
            if now < self._cooldown_until:
                self._record(row, "cooldown")
                return None
            if now < self._next_scan_at:
                return None
            cam_status = self._check_anchor_camera(frame, row, pos)
            if cam_status != "stable":
                self._record(row, cam_status)
                return None
            px, py = pos
            feet_y = py - ret.plate_offset
            if abs(feet_y - origin_feet) > ret.layer_tol_px:
                self._record(row, "layer_changed")
                return None
            if abs(px - origin[0]) > self.return_arrival_px:
                self._record(row, "away_from_origin")
                return None
            span, fg_merged = connected_span(ret.support, ret.foreground, frame, px, feet_y, anchor_x=origin[0])
            if span is None or not (span[0] <= px <= span[1]):
                self._record(row, "no_support", span=span, fg_merged=fg_merged)
                return None
            self._next_scan_at = now + self.scan_interval_sec
            detected, confirmed = self._update_drops(frame, span, origin_feet, now)
            reachable = self._reachable_drops(confirmed, span, origin[0])
            if not reachable:
                status = "watching" if self._first_drop_at is None else "no_reachable_drop"
                self._record(row, status, span=span, fg_merged=fg_merged, detected=detected, confirmed=confirmed)
                return None

            # Intermittent occlusion must not keep postponing the first sweep.
            # A due timer never authorizes movement without fresh confirmed drops.
            if self._cycle_due_at is None:
                self._cycle_due_at = self._first_drop_at + self.interval_sec
            cycle_due = now >= self._cycle_due_at
            idle_due = self._empty_since is not None and (now - self._empty_since) >= self.idle_delay_sec
            if not (cycle_due or idle_due):
                self._record(row, "waiting_due", span=span, fg_merged=fg_merged, detected=detected, confirmed=confirmed)
                return None

            self._stage = "approach"
            self._trigger_reason = "cycle" if cycle_due else "idle"
            # Even an idle character must not shuttle back to uncollectable loot.
            self._cycle_due_at = self._cooldown_until = now + self.interval_sec
            self._exit_reason = None
            self._targets = list(reachable)
            self._target_x = self._targets.pop(0)
            self._trip_deadline = now + self.trip_timeout_sec
            self._approach_deadline = min(self._trip_deadline, now + self.approach_sec)
            self._return_deadline = float("-inf")
            self._absent_hits = 0
            self._loot_presses = 0
            self._next_recheck_at = float("-inf")
            self._last_loot_press_at = float("-inf")
            # Emit first command immediately on this verified frame.

        px, py = pos
        feet_y = py - ret.plate_offset
        # On the return leg use the same map, camera and foreground evidence
        # as persistent recovery, including before its timeout handover.
        dx_origin = px - origin[0]
        if self._stage == "returning" and ret.anchor.sample is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            view, delta = ret._compare_anchor(ret._anchor_previous, gray, ret._boxes(row, pos))
            status, dx_origin, span = ret.anchor.check(frame, pos, origin, view, delta)
            if status != "ok":
                self._record(row, status)
                return self._emit_hold(row)
            fg_merged = False
        else:
            cam_status = self._check_anchor_camera(frame, row, pos)
            if cam_status != "stable":
                self._record(row, cam_status)
                return self._emit_hold(row)
            if abs(feet_y - origin_feet) > ret.layer_tol_px:
                if self._stage in ("approach", "recheck"):
                    self._enter_returning(now, "layer_changed", visit_current=False)
                self._record(row, "layer_changed", exit_reason="layer_changed")
                return self._emit_hold(row)
            span, fg_merged = connected_span(ret.support, ret.foreground, frame, px, feet_y, anchor_x=origin[0])

        if self._stage == "returning":
            if abs(dx_origin) <= self.return_arrival_px:
                exit_reason = self._exit_reason or "cleared"
                self._finish_trip(now, returned_home=True, reason=exit_reason)
                self._record(row, "returned", span=span, fg_merged=fg_merged, exit_reason=exit_reason)
                return None
            if abs(dx_origin) > self.max_dx_px:
                self._record(row, "too_far", span=span, fg_merged=fg_merged)
                return self._emit_hold(row)
            if span is None:
                self._record(row, "no_support", fg_merged=fg_merged)
                return self._emit_hold(row)
            if not (span[0] <= px <= span[1] and span[0] <= px - dx_origin <= span[1]):
                self._record(row, "origin_disconnected", span=span, fg_merged=fg_merged)
                return self._emit_hold(row)
            side = "left" if dx_origin > 0 else "right"
            self._record(row, "returning", span=span, fg_merged=fg_merged)
            return self._emit_move(row, side, now, self._return_deadline)

        # Active approach or recheck stages.
        if span is None or not (span[0] <= px <= span[1]):
            self._enter_returning(now, "hazard_no_support", visit_current=False)
            self._record(row, "no_support", span=span, fg_merged=fg_merged, exit_reason="hazard_no_support")
            return self._emit_hold(row)
        if not (span[0] <= origin[0] <= span[1]):
            self._enter_returning(now, "hazard_disconnected", visit_current=False)
            self._record(row, "origin_disconnected", span=span, fg_merged=fg_merged, exit_reason="hazard_disconnected")
            return self._emit_hold(row)

        assert self._target_x is not None
        if abs(px - origin[0]) > self.max_dx_px:
            self._enter_returning(now, "hazard_too_far", visit_current=False)
            self._record(row, "too_far", span=span, fg_merged=fg_merged, exit_reason="hazard_too_far")
            return self._emit_hold(row)

        surface = Surface(span[0], span[1], span[0], span[1], origin_feet, 0)
        detected = self.drops.detect(frame, surface)
        self._last_detected = list(detected)
        match = next((p for p in detected if abs(p - self._target_x) <= self.merge_px), None)
        if match is not None:
            self._target_x = match
            self._last_target_seen = now
            self._absent_hits = 0
        else:
            self._absent_hits += 1

        if (self._absent_hits >= self.disappear_confirm_frames
                and now - self._last_target_seen >= self.scan_interval_sec):
            gone_reason = "cleared" if self._stage == "recheck" else "disappeared"
            self._visit_pile(self._target_x, now)
            if self._select_next_target(detected, span, origin[0], now):
                self._record(row, "next_target", span=span, fg_merged=fg_merged, detected=detected, exit_reason=gone_reason)
                return self._emit_hold(row)
            self._enter_returning(now, gone_reason, visit_current=False)
            self._record(row, "target_disappeared", span=span, fg_merged=fg_merged, detected=detected, exit_reason=gone_reason)
            return self._emit_hold(row)

        safe_l = span[0] + self.edge_margin_px
        safe_r = span[1] - self.edge_margin_px
        if safe_l > safe_r:
            self._enter_returning(now, "hazard_edge_margin", visit_current=True)
            self._record(row, "edge_margin", span=span, fg_merged=fg_merged, detected=detected, exit_reason="hazard_edge_margin")
            return self._emit_hold(row)

        clamped_goal = min(max(self._target_x, safe_l), safe_r)
        if abs(self._target_x - clamped_goal) > self.arrival_px or not (
            span[0] + self.drop_edge_margin_px <= self._target_x <= span[1] - self.drop_edge_margin_px
        ):
            self._enter_returning(now, "hazard_edge_margin", visit_current=True)
            self._record(row, "edge_margin", span=span, fg_merged=fg_merged, detected=detected, exit_reason="hazard_edge_margin")
            return self._emit_hold(row)

        if self._stage == "approach":
            if now >= self._approach_deadline:
                self._visit_pile(self._target_x, now)
                if self._select_next_target(detected, span, origin[0], now):
                    self._record(row, "next_target", span=span, fg_merged=fg_merged, detected=detected, exit_reason="approach_timeout")
                    return self._emit_hold(row)
                self._enter_returning(now, "approach_timeout", visit_current=False)
                self._record(row, "approach_timeout", span=span, fg_merged=fg_merged, detected=detected, exit_reason="approach_timeout")
                return self._emit_hold(row)

            dist_drop = abs(px - self._target_x)
            if dist_drop <= self.arrival_px:
                self._stage = "recheck"
                self._next_recheck_at = now + self.pet_wait_sec
                self._record(row, "arrived_wait_pet", span=span, fg_merged=fg_merged, detected=detected)
                return self._emit_hold(row)

            side = "left" if clamped_goal < px else "right"
            if (side == "right" and span[1] - px <= self.edge_margin_px) or (
                side == "left" and px - span[0] <= self.edge_margin_px
            ):
                if dist_drop <= self.arrival_px:
                    self._stage = "recheck"
                    self._next_recheck_at = now + self.pet_wait_sec
                    self._record(row, "arrived_wait_pet", span=span, fg_merged=fg_merged, detected=detected)
                    return self._emit_hold(row)
                self._enter_returning(now, "hazard_edge_margin", visit_current=True)
                self._record(row, "edge_margin", span=span, fg_merged=fg_merged, detected=detected, exit_reason="hazard_edge_margin")
                return self._emit_hold(row)

            self._record(row, "approach", span=span, fg_merged=fg_merged, detected=detected)
            return self._emit_move(row, side, now, min(self._approach_deadline, self._trip_deadline))

        # self._stage == "recheck"
        if abs(px - self._target_x) > self.arrival_px + self.recheck_drift_px:
            self._stage = "approach"
            self._approach_deadline = min(self._trip_deadline, now + self.approach_sec)
            self._record(row, "reapproach", span=span, fg_merged=fg_merged, detected=detected)
            return self._emit_hold(row)

        if now < self._next_recheck_at:
            self._record(row, "arrived_wait_pet", span=span, fg_merged=fg_merged, detected=detected)
            return self._emit_hold(row)

        # Residual drop is still present after pet wait / previous loot presses.
        if match is not None and self._loot_presses < self.max_loot_presses:
            self._record(row, "recheck_pick", span=span, fg_merged=fg_merged, detected=detected)
            return self._emit_pick(row, now)

        # Bounded retries exhausted (or final absent confirmation pending).
        if match is None:
            self._record(row, "recheck_absent", span=span, fg_merged=fg_merged, detected=detected)
            return self._emit_hold(row)

        self._visit_pile(self._target_x, now)
        if self._select_next_target(detected, span, origin[0], now):
            self._record(row, "next_target", span=span, fg_merged=fg_merged, detected=detected, exit_reason="loot_exhausted")
            return self._emit_hold(row)
        self._enter_returning(now, "loot_exhausted", visit_current=False)
        self._record(row, "loot_exhausted", span=span, fg_merged=fg_merged, detected=detected, exit_reason="loot_exhausted")
        return self._emit_hold(row)
