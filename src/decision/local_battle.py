"""Lightweight local screen-space battlefield inference using MovingTracker and aggregate."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import logging
from math import hypot, isfinite
from typing import Any

from src.decision.attack_strategy import resolve_attack_range, validate_close_throw_cfg as validate_close_throw_cfg
from src.decision.damage_history import DamageHistory
from src.scene.aggregate import DensitySettings, aggregate
from src.scene.dynamic import MovingTracker
from src.scene.tracker import Settings
from src.vision.combat_bars import find_bars

_LOG = logging.getLogger(__name__)

_FLOAT_KEYS = (
    "memory_repeat_mult", "memory_pad_sec", "recovery_direct_min_score", "max_camera_delta_px",
    "horizon_sec", "near_multiple", "min_speed_px_sec", "duplicate_iou", "feet_offset_px",
    "floor_tolerance_px", "plate_offset_px", "up_px", "down_px", "hold_eta_sec",
    "patrol_switch_ratio", "exclude_memory_sec", "exclude_radius_px", "bar_radius_px",
    "bar_floor_slop_px", "bar_drop_min", "bar_feedback_sec", "bar_timeout_sec",
    "bar_lost_sec", "bar_max_chase_sec", "kill_hp_max", "predicted_drift_age_sec",
    "predicted_drift_px",
)
_INT_KEYS = ("max_predicted_attacks", "motion_window")
_PAUSE_OK = frozenset({"camera_recovery", "await_support", "narrow_support", "edge_guard"})
_WAIT_REASONS = frozenset({"empty", "unconfirmed", "await_target", "recheck_target"})
_PATROL_REASONS = frozenset({"explore", "distant", "approach"})


def _num(v: Any) -> float | None:
    if isinstance(v, (bool, str, bytes)):
        return None
    try:
        out = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if isfinite(out) else None


def _rfloat(v: Any, digits: int = 3) -> float | None:
    out = _num(v)
    return None if out is None else round(0.0 if out == 0.0 else out, digits)


def _pair(v: Any, *, non_neg: bool = False) -> tuple[float, float] | None:
    if not isinstance(v, Sequence) or isinstance(v, (str, bytes)) or len(v) != 2:
        return None
    x, y = _num(v[0]), _num(v[1])
    return None if x is None or y is None or (non_neg and (x < 0 or y < 0)) else (x, y)


def _sanitize_direct(items: Any) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        box, score = item.get("box"), _num(item.get("score"))
        if not isinstance(box, Sequence) or isinstance(box, (str, bytes)) or len(box) != 4:
            continue
        cs = [_num(x) for x in box]
        if score is None or not 0.0 <= score <= 1.0 or any(x is None for x in cs):
            continue
        l, t, r, b = cs  # type: ignore[misc]
        if 0.0 <= l < r and 0.0 <= t < b:
            sp = item.get("species", "mob")
            clean.append({"box": [l, t, r, b], "score": score, "species": sp if isinstance(sp, str) and sp else "mob"})
    return clean


def validate_battle_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(cfg, Mapping):
        raise ValueError("local_battle cfg must be a mapping")
    out: dict[str, Any] = {}
    for k in _FLOAT_KEYS:
        val = _num(cfg.get(k)) if k in cfg else None
        if val is None or val < 0.0:
            raise ValueError(f"Missing or invalid local_battle setting: {k}")
        out[k] = val
    for k in _INT_KEYS:
        if k not in cfg or type(cfg[k]) is not int:
            raise ValueError(f"Invalid local_battle int setting: {k}")
        out[k] = cfg[k]
    for k, default in (("allow_prediction", True), ("prediction_only", False)):
        if k in cfg:
            if type(cfg[k]) is not bool:
                raise ValueError(f"Invalid local_battle bool setting: {k}")
            out[k] = cfg[k]
        else:
            out[k] = default
    if (
        out["memory_repeat_mult"] <= 0 or out["max_predicted_attacks"] < 0
        or not 0 <= out["recovery_direct_min_score"] <= 1
        or out["max_camera_delta_px"] <= 0 or out["exclude_radius_px"] <= 0 or out["bar_radius_px"] <= 0
        or out["bar_feedback_sec"] <= 0 or out["bar_timeout_sec"] < out["bar_feedback_sec"]
        or out["bar_max_chase_sec"] < out["bar_feedback_sec"]
        or out["kill_hp_max"] > 1.0
    ):
        raise ValueError("Invalid local_battle parameter bounds")
    return out


@dataclass
class _TrackMeta:
    species: str
    x: float
    center_y: float
    feet: float
    seen_at: float | None = None
    hp: float | None = None
    last_bar_hp: float | None = None
    bar_at: float | None = None
    last_direct_x: float | None = None
    last_direct_cy: float | None = None
    predicted_shots: int = 0
    invalidated: str | None = None
    finish_at: float | None = None
    attacked: bool = False


@dataclass
class _Feedback:
    track_id: int | None
    species: str
    x: float
    feet: float
    center_y: float
    side: str
    at: float
    last_direct_at: float
    before_hp: float
    evidence: str
    last_bar_at: float | None = None
    last_drop_at: float | None = None
    last_hp: float | None = None
    hit_confirmed: bool = False
    bar_shots: int = 0
    low_hp_shot: bool = False
    gone_since: float | None = None
    learn_from: float | None = None


@dataclass
class _Exclusion:
    species: str
    x: float
    center_y: float
    mode: str
    seen_at: float


class LocalBattle:
    """Short-lived local screen-space inference surviving unstable cameras."""

    def __init__(self, tracker: Settings, cfg: Mapping[str, Any], policy: Any,
                 repeat_sec: float, bars: Mapping[str, Any] | None) -> None:
        if not isinstance(tracker, Settings):
            raise TypeError("tracker must be src.scene.tracker.Settings")
        rep = _num(repeat_sec)
        if rep is None or rep <= 0.0:
            raise ValueError("repeat_sec must be a positive finite number")
        self.cfg, self.policy, self.repeat_sec = validate_battle_settings(cfg), policy, rep
        self.allow_prediction = self.cfg["allow_prediction"]
        self.prediction_only = self.cfg["prediction_only"]
        self.one_shot = cfg.get("one_shot") is True
        self.overlap_px = _num(cfg.get("finish_overlap_px", 0))
        if self.overlap_px is None or self.overlap_px < 0:
            raise ValueError("finish_overlap_px must be nonnegative")
        self.damage = DamageHistory(cfg.get("damage_history"), self.cfg["kill_hp_max"])
        self.bars = dict(bars) if isinstance(bars, Mapping) else None
        self.memory_sec = rep * self.cfg["memory_repeat_mult"] + self.cfg["memory_pad_sec"]
        self._tracker_settings = replace(
            tracker, memory_sec=self.memory_sec,
            overlay_memory_sec=max(tracker.overlay_memory_sec, self.memory_sec),
            partial_memory_sec=max(tracker.partial_memory_sec, self.memory_sec + max(self.cfg["memory_pad_sec"], 0.05)),
        )
        rng = self._attack_range()
        is_rect = getattr(rng, "kind", None) == "rect"
        self._density_cfg = DensitySettings(
            horizon_sec=self.cfg["horizon_sec"], near_multiple=self.cfg["near_multiple"],
            min_speed_px_sec=self.cfg["min_speed_px_sec"], duplicate_iou=self.cfg["duplicate_iou"],
            reach=float(policy.cfg.reach),
            up=rng.up if is_rect and rng.up > 0 else self.cfg["up_px"],
            down=rng.down if is_rect and rng.down > 0 else self.cfg["down_px"],
            feet_offset=rng.feet_offset if is_rect and rng.feet_offset > 0 else self.cfg["feet_offset_px"],
            floor_tolerance=rng.floor_tolerance if is_rect and rng.floor_tolerance > 0 else self.cfg["floor_tolerance_px"],
            motion_window=self.cfg["motion_window"],
        )
        self._reset_state()

    def _attack_range(self):
        return resolve_attack_range(
            self.policy,
            plate_offset=self.cfg["plate_offset_px"],
            feet_offset=self.cfg["feet_offset_px"],
        )

    def _origin_offset(self) -> float:
        offset = getattr(self.policy, "origin_offset", None)
        return float(offset) if offset is not None else float(self._attack_range().origin_offset)

    def _floor_tolerance(self, attack_range: Any) -> float:
        if getattr(attack_range, "kind", None) == "rect" and attack_range.floor_tolerance > 0:
            return float(attack_range.floor_tolerance)
        return self.cfg["floor_tolerance_px"]

    def _platform_state(
        self,
        platform: Mapping[str, Any] | None,
        pos: tuple[float, float] | None,
        attack_range: Any,
    ) -> tuple[bool, bool, float | None, float | None, float | None]:
        pl = _num(platform.get("left")) if platform else None
        pr = _num(platform.get("right")) if platform else None
        px = _num(platform.get("x")) if platform else None
        plat_feet = _num(platform.get("feet")) if platform else None
        confirmed = (
            pl is not None and pr is not None and px is not None and plat_feet is not None
            and pl < px < pr
        )
        player_on = False
        if confirmed and pos is not None:
            floor_tol = self._floor_tolerance(attack_range)
            player_feet = pos[1] - self.cfg["plate_offset_px"]
            player_on = pl <= pos[0] <= pr and abs(player_feet - plat_feet) <= floor_tol  # type: ignore[operator]
        return confirmed, player_on, pl, pr, plat_feet

    def _reset_state(self) -> None:
        self._tracker = MovingTracker(self._tracker_settings)
        self._seq = 0
        self._last_now = self._last_offset = self._last_camera_view = self._last_direct_at = None
        self._last_player_x = None
        self._seen_combat = False
        self._meta: dict[int, _TrackMeta] = {}
        self._feedback: list[_Feedback] = []
        self._exclusions: list[_Exclusion] = []

    def _base_inf(self, *, events: list[str] | None = None, **kw: Any) -> dict[str, Any]:
        delta = kw.get("camera_delta", (0, 0))
        empty = lambda: {"direct": 0, "inferred": 0, "in_range_direct": 0, "in_range_inferred": 0,
                         "approaching": 0, "nearest_dx": None, "nearest_vx": None, "min_eta_sec": None}
        return {
            "direct_count": kw.get("direct_count", 0), "observed_count": 0, "inferred_count": 0,
            "predicted_count": 0, "memory_sec": round(self.memory_sec, 4),
            "camera_view": kw.get("camera_view"), "camera_delta": [int(delta[0]), int(delta[1])],
            "camera_compensated": bool(kw.get("camera_compensated", False)),
            "gap_reset": bool(kw.get("gap_reset", False)), "reset_reason": kw.get("reset_reason"),
            "adopted": False, "decision": "unchanged", "decision_source": "none", "evidence": "none",
            "reject_reason": kw.get("reject_reason"), "invalidations": list(kw.get("invalidations") or ()),
            "target_track_id": None, "target_species": None, "target_pos": None, "target_vel": None,
            "target_age_sec": None, "target_dx": None, "target_dy": None, "target_hp": None,
            "target_hp_measured": False,
            "predicted_shots_used": 0, "recommended_side": None, "hold_blocked_patrol": False,
            "sides": {"left": empty(), "right": empty()}, "tracks": [],
            "bars_seen": 0, "feedback_active": len(self._feedback),
            "feedback_events": [] if events is None else events,
        }

    def _camera_delta(self, view: str | None, cam: Mapping[str, Any] | None,
                      offset: tuple[float, float] | None) -> tuple[tuple[int, int], bool, str | None]:
        if view not in ("stable", "shift"):
            return (0, 0), False, None
        delta = _pair(cam.get("delta")) if cam else None
        if delta is None and view == "stable":
            delta = (0.0, 0.0)
        elif (delta is None and view == "shift" and offset is not None
              and self._last_offset is not None and self._last_camera_view in ("stable", "shift")):
            delta = (offset[0] - self._last_offset[0], offset[1] - self._last_offset[1])
        if delta is None:
            return (0, 0), False, None
        if hypot(delta[0], delta[1]) > self.cfg["max_camera_delta_px"]:
            return (0, 0), False, "camera_delta_clamped"
        return (int(round(delta[0])), int(round(delta[1]))), True, None

    def _shift_memory(self, dx: int, dy: int) -> None:
        for obj in (*self._meta.values(), *self._feedback, *self._exclusions):
            obj.x += dx
            obj.center_y += dy
            if hasattr(obj, "feet"):
                obj.feet += dy
            if isinstance(obj, _TrackMeta):
                if obj.last_direct_x is not None:
                    obj.last_direct_x += dx
                if obj.last_direct_cy is not None:
                    obj.last_direct_cy += dy

    def _scan_bars(self, image: Any, feet_values: Sequence[float]) -> tuple[dict[int, list[tuple[float, float]]], bool]:
        result: dict[int, list[tuple[float, float]]] = {}
        if image is None or not self.bars or getattr(image, "size", 0) == 0:
            return result, False
        slop, clusters = self.cfg["bar_floor_slop_px"], []
        for raw in feet_values:
            fi = int(round(raw))
            if any(abs(fi - prev) <= slop for prev in clusters):
                continue
            clusters.append(fi)
            try:
                result[fi] = find_bars(image, fi, self.bars)
            except Exception:
                # No measurement is different from observing an empty HP strip.
                return result, False
        return result, bool(result)

    def _assign_bars(self, bars_by_feet: Mapping[int, list[tuple[float, float]]],
                     pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[int, tuple[float, float]]:
        slop, radius = self.cfg["bar_floor_slop_px"], self.cfg["bar_radius_px"]
        chosen: dict[int, tuple[float, float, float]] = {}
        for rf, items in bars_by_feet.items():
            for bx, hp in items:
                matches = []
                for view, proj in pairs:
                    x, feet = float(proj["x"]), float(proj["feet"])
                    if abs(rf - feet) <= slop and abs(bx - x) <= radius:
                        matches.append((abs(bx - x), not bool(view["observed"]), abs(rf - feet), view["id"]))
                if not matches:
                    continue
                dist, _, _, tid = min(matches)
                prev = chosen.get(tid)
                if prev is None or dist < prev[0]:
                    chosen[tid] = (dist, float(bx), float(hp))
        return {tid: (bx, hp) for tid, (_, bx, hp) in chosen.items()}

    def _bar_owned_by_other(self, rf: int, bx: float, dist: float, track_id: int | None,
                            direct_by_track: Mapping[int, Mapping[str, Any]]) -> bool:
        slop, radius = self.cfg["bar_floor_slop_px"], self.cfg["bar_radius_px"]
        self_observed = track_id is not None and track_id in direct_by_track
        for other_tid, view in direct_by_track.items():
            if other_tid == track_id:
                continue
            l, t, r, b = view["box"]
            if abs(rf - b) > slop:
                continue
            other_dist = abs(bx - (l + r) / 2.0)
            if other_dist > radius:
                continue
            if self_observed:
                if (other_dist, other_tid) < (dist, track_id):
                    return True
            elif other_dist <= dist:
                return True
        return False

    def _feedback_bar(self, bars_by_feet: Mapping[int, list[tuple[float, float]]],
                      direct_by_track: Mapping[int, Mapping[str, Any]],
                      e: _Feedback) -> tuple[float, float] | None:
        slop, radius = self.cfg["bar_floor_slop_px"], self.cfg["bar_radius_px"]
        hits: list[tuple[float, float]] = []
        for rf, items in bars_by_feet.items():
            if abs(rf - e.feet) > slop:
                continue
            for bx, hp in items:
                dist = abs(bx - e.x)
                if dist > radius or self._bar_owned_by_other(rf, bx, dist, e.track_id, direct_by_track):
                    continue
                hits.append((float(bx), float(hp)))
        return min(hits, key=lambda item: abs(item[0] - e.x), default=None)

    def _is_drifted(self, meta: _TrackMeta, x: float, cy: float, age: float) -> bool:
        max_px = self.cfg["predicted_drift_px"]
        if max_px <= 0.0 or age <= self.cfg["predicted_drift_age_sec"]:
            return False
        if meta.last_direct_x is None or meta.last_direct_cy is None:
            return False
        return hypot(x - meta.last_direct_x, cy - meta.last_direct_cy) > max_px

    def _record_exclusions(self, row: Mapping[str, Any], pos: tuple[float, float] | None, now: float) -> None:
        self._exclusions = [e for e in self._exclusions if now - e.seen_at <= self.cfg["exclude_memory_sec"]]
        if pos is None:
            return
        origin_y, radius = pos[1] - self._origin_offset(), self.cfg["exclude_radius_px"]
        for item in (row.get("excluded") or getattr(self.policy, "rejected", None) or ()):
            if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) < 4:
                continue
            sp, dx, dy = item[0], _num(item[1]), _num(item[2])
            if not isinstance(sp, str) or dx is None or dy is None:
                continue
            tx, ty, mode = pos[0] + dx, origin_y + dy, str(item[3])
            hit = next((e for e in self._exclusions if e.species == sp and hypot(e.x - tx, e.center_y - ty) <= radius), None)
            if hit is not None:
                hit.x, hit.center_y, hit.mode, hit.seen_at = tx, ty, mode, now
            else:
                self._exclusions.append(_Exclusion(sp, tx, ty, mode, now))

    def _is_excluded(self, species: str, x: float, center_y: float) -> bool:
        r = self.cfg["exclude_radius_px"]
        return any(e.species == species and hypot(e.x - x, e.center_y - center_y) <= r for e in self._exclusions)

    def _update_feedback(self, now: float, bars_by_feet: Mapping[int, list[tuple[float, float]]],
                         direct_by_track: Mapping[int, Mapping[str, Any]],
                         invalidations: list[str], events: list[str],
                         *, bars_scanned: bool = False, camera_view: str | None = None) -> list[_Feedback]:
        drop_min, fb_sec = self.cfg["bar_drop_min"], self.cfg["bar_feedback_sec"]
        timeout_sec, lost_sec, max_chase = self.cfg["bar_timeout_sec"], self.cfg["bar_lost_sec"], self.cfg["bar_max_chase_sec"]
        kept, bar_targets = [], []
        for e in self._feedback:
            if now - e.at > timeout_sec:
                events.append(f"timeout:{e.species}")
                invalidations.append("feedback_timeout")
                continue
            if now - e.last_direct_at > max_chase:
                if e.track_id in self._meta:
                    self._meta[e.track_id].invalidated = "bar_chase_expired"
                events.append(f"chase_expired:{e.species}")
                invalidations.append("bar_chase_expired")
                continue
            observed = e.track_id is not None and e.track_id in direct_by_track
            if observed:
                l, t, r, b = direct_by_track[e.track_id]["box"]
                e.x, e.feet, e.center_y, e.last_direct_at = (l + r) / 2.0, float(b), (t + b) / 2.0, now
                e.gone_since = None
            bar = self._feedback_bar(bars_by_feet, direct_by_track, e)
            if bar is not None:
                e.x, hp = bar
                e.last_bar_at, e.last_hp = now, hp
                e.gone_since = None
                meta = self._meta.get(e.track_id)
                # One pixel of bar jitter can exceed the hit detector's
                # minimum. Require twice that drop for damage learning.
                meaningful = e.before_hp - hp > 2 * drop_min
                if hp > self.cfg["kill_hp_max"] or meaningful:
                    e.low_hp_shot = False
                if meta is not None and (hp > self.damage.threshold(e.species) or meaningful):
                    meta.finish_at = None
                if hp < e.before_hp - drop_min:
                    # One attributed drop per actual cast, never per frame.
                    if (e.learn_from is not None and 0 < now - e.at <= fb_sec
                            and bars_scanned and camera_view != "uncertain" and e.learn_from - hp > 2 * drop_min):
                        self.damage.observe(e.species, e.learn_from - hp)
                        events.append(f"damage_sample:{e.species}:{e.learn_from - hp:.3f}")
                        e.learn_from = None
                    e.before_hp, e.hit_confirmed, e.last_drop_at, e.bar_shots = hp, True, now, 0
                    events.append(f"hit_bar:{e.species}:{hp:.3f}")
                if e.hit_confirmed and e.last_drop_at is not None:
                    if now - e.last_drop_at <= fb_sec:
                        bar_targets.append(e)
                    elif not observed:
                        if e.track_id in self._meta:
                            self._meta[e.track_id].invalidated = "feedback_miss"
                        events.append(f"miss:{e.species}")
                        invalidations.append("feedback_miss")
                        continue
            elif e.hit_confirmed and not observed and now - (e.last_bar_at if e.last_bar_at is not None else e.at) >= lost_sec:
                if e.track_id in self._meta:
                    self._meta[e.track_id].invalidated = "target_gone"
                events.append(f"gone_after_hit:{e.species}")
                invalidations.append("target_gone")
                continue
            elif e.low_hp_shot and not observed:
                if bars_scanned and camera_view != "uncertain":
                    if e.gone_since is None:
                        e.gone_since = max(e.at, e.last_direct_at, e.last_bar_at if e.last_bar_at is not None else e.at)
                    gone_sec = now - e.gone_since
                    if gone_sec >= lost_sec:
                        if e.track_id in self._meta:
                            self._meta[e.track_id].invalidated = "possible_kill"
                        events.append(f"possible_kill:{e.species}")
                        invalidations.append("possible_kill")
                        _LOG.info("local_battle possible_kill track=%s species=%s hp=%.3f gone_sec=%.3f",
                                  e.track_id, e.species, e.before_hp, gone_sec)
                        continue
                else:
                    # Do not backdate a gap to the shot when the camera recovers.
                    e.gone_since = now
            # Disappearance alone is NOT miss evidence; never cut off attack cooldown prematurely.
            kept.append(e)
        self._feedback = kept
        return bar_targets

    def _match_radius(self) -> float:
        return max(self.cfg["exclude_radius_px"], self.cfg["bar_radius_px"], float(self.policy.cfg.step_px))

    @staticmethod
    def _match_projections(views: Sequence[dict[str, Any]], projections: Sequence[dict[str, Any]]):
        used, pairs = set(), []
        for proj in projections:
            for idx, v in enumerate(views):
                if idx in used:
                    continue
                l, t, r, b = v["box"]
                if (bool(v["observed"]) == bool(proj["observed"])
                        and abs((l + r) / 2.0 - proj["x"]) <= 1e-6 and abs(b - proj["feet"]) <= 1e-6
                        and abs((t + b) / 2.0 - proj["center_y"]) <= 1e-6
                        and abs(v["strength"] - proj["strength"]) <= 1e-6):
                    used.add(idx)
                    pairs.append((v, proj))
                    break
        return pairs

    @staticmethod
    def _record_side(bucket: dict[str, Any], c: Mapping[str, Any]) -> None:
        if c["observed"]:
            bucket["direct"] += 1
            bucket["in_range_direct"] += int(c["in_range"])
        else:
            bucket["inferred"] += 1
            bucket["in_range_inferred"] += int(c["in_range"])
        if c["approaching"]:
            bucket["approaching"] += 1
            eta = c["eta_sec"]
            if eta is not None and (bucket["min_eta_sec"] is None or eta < bucket["min_eta_sec"]):
                bucket["min_eta_sec"] = _rfloat(eta, 3)
        if bucket["nearest_dx"] is None or abs(c["dx"]) < abs(bucket["nearest_dx"]):
            bucket["nearest_dx"], bucket["nearest_vx"] = _rfloat(c["dx"], 2), _rfloat(c["vx"], 2)

    def _make_cand(self, *, tid: int | None, species: str, x: float, feet: float, cy: float,
                   vx: float, vy: float, age: float, dx: float, dy: float, hp: float | None,
                   observed: bool, confirmed_direct: bool, evidence: str, in_range: bool,
                   same_band: bool, on_platform: bool, excluded: bool, approaching: bool,
                   eta_sec: float | None, predicted_ok: bool, predicted_shots: int,
                   same_floor: bool = False) -> dict[str, Any]:
        return {
            "id": tid, "species": species, "x": x, "feet": feet, "center_y": cy, "vx": vx, "vy": vy,
            "age": age, "dx": dx, "dy": dy, "hp": hp, "side": "left" if dx < 0.0 else "right",
            "observed": observed, "confirmed_direct": confirmed_direct, "evidence": evidence,
            "in_range": in_range, "same_band": same_band, "on_platform": on_platform,
            "same_floor": same_floor,
            "excluded": excluded, "approaching": approaching, "eta_sec": eta_sec,
            "predicted_ok": predicted_ok, "predicted_shots": predicted_shots,
        }

    def _build_scene(self, row: Mapping[str, Any], image: Any, clean_direct: Sequence[dict[str, Any]],
                     now: float, delta: tuple[int, int], inf: dict[str, Any],
                     invalidations: list[str], events: list[str]):
        snapshot = self._tracker.advance(
            {"seq": self._seq, "captured": now, "overlays": ()},
            {"direct": clean_direct, "partial_candidates": ()}, delta, False,
        )
        views = snapshot["tracks"]
        direct_by_track, raw_scores = {}, {}
        for v in views:
            tid, (l, t, r, b) = v["id"], v["box"]
            cx, cy, bot = (l + r) / 2.0, (t + b) / 2.0, float(b)
            meta = self._meta.setdefault(tid, _TrackMeta(v["species"], cx, cy, bot))
            meta.species, meta.x, meta.center_y, meta.feet = v["species"], cx, cy, bot
            if v["observed"]:
                prev_inv = meta.invalidated
                meta.seen_at, meta.predicted_shots, meta.invalidated = now, 0, None
                meta.last_direct_x, meta.last_direct_cy = cx, cy
                if prev_inv:
                    _LOG.info("local_battle rediscovered track=%s species=%s cleared=%s", tid, v["species"], prev_inv)
                self._last_direct_at, direct_by_track[tid] = now, v
                d_hit = min((d for d in clean_direct if d["species"] == v["species"]), key=lambda d: abs((d["box"][0] + d["box"][2]) / 2.0 - cx) + abs(d["box"][3] - bot), default=None)
                if d_hit is not None:
                    raw_scores[tid] = d_hit["score"]
        active_ids = {v["id"] for v in views}
        expired = [tid for tid, m in self._meta.items() if tid not in active_ids
                   and m.seen_at is not None and now - m.seen_at > self.memory_sec]
        if expired:
            inf["expired_track_ids"] = expired
            invalidations.append("memory_expired")
        self._meta = {tid: m for tid, m in self._meta.items() if tid in active_ids}

        agg = aggregate(views, self._density_cfg, None)
        pairs = self._match_projections(views, agg["projections"])
        bars_by_feet, bars_scanned = self._scan_bars(image, [p["feet"] for _, p in pairs] + [e.feet for e in self._feedback])
        assigned_bars = self._assign_bars(bars_by_feet, pairs)
        pos = _pair(row.get("position"), non_neg=True)
        self._record_exclusions(row, pos, now)
        bar_targets = self._update_feedback(
            now, bars_by_feet, direct_by_track, invalidations, events,
            bars_scanned=bars_scanned, camera_view=inf["camera_view"],
        )

        inf["observed_count"] = int(agg["screen"]["observed"])
        inf["inferred_count"] = inf["predicted_count"] = int(agg["screen"]["inferred"])
        inf["bars_seen"] = sum(len(items) for items in bars_by_feet.values())
        inf["feedback_active"] = len(self._feedback)

        facing = row.get("facing") if row.get("facing") in ("left", "right") else None
        platform = row.get("platform") if isinstance(row.get("platform"), Mapping) else None
        attack_range = self._attack_range()
        origin_y = pos[1] - self._origin_offset() if pos is not None else None
        player_feet = pos[1] - self.cfg["plate_offset_px"] if pos is not None else None
        deadzone, reach = attack_range.deadzone, attack_range.reach
        max_dx, near_limit = attack_range.max_dx, reach * self.cfg["near_multiple"]
        min_speed, is_recovery = self.cfg["min_speed_px_sec"], row.get("reason") == "camera_recovery"
        floor_tol = self._floor_tolerance(attack_range)
        _, player_on_platform, pl, pr, plat_feet = self._platform_state(platform, pos, attack_range)
        has_span = pl is not None and pr is not None and pl < pr
        floor_ref = plat_feet if plat_feet is not None else player_feet

        candidates, summaries = [], []
        for view, proj in pairs:
            tid, meta = view["id"], self._meta[view["id"]]
            x, feet, cy = float(proj["x"]), float(proj["feet"]), float(proj["center_y"])
            vx, vy = float(proj["vx"]), float(view["velocity"][1])
            bar = assigned_bars.get(tid)
            meta.hp = hp = bar[1] if bar is not None else None
            if hp is not None:
                meta.last_bar_hp, meta.bar_at = hp, now
            dx = (x - pos[0]) if pos is not None else None
            dy = (cy - origin_y) if origin_y is not None else None
            excluded = self._is_excluded(view["species"], x, cy)
            range_ok = (dx is not None and dy is not None and player_feet is not None
                        and attack_range.allows_floor(player_feet, feet)
                        and attack_range.contains(dx, dy, False))
            same_band = floor_ref is not None and (abs(feet - floor_ref) <= floor_tol or range_ok)
            same_floor = (
                player_on_platform and plat_feet is not None
                and abs(feet - plat_feet) <= floor_tol
                and attack_range.allows_floor(plat_feet, feet)
            )
            summaries.append({
                "id": tid, "species": view["species"], "state": view["state"], "observed": bool(view["observed"]),
                "age": _rfloat(view["age"], 4), "pos": [_rfloat(x, 2), _rfloat(cy, 2)], "feet": _rfloat(feet, 2),
                "vel": [_rfloat(vx, 2), _rfloat(vy, 2)], "dx": _rfloat(dx, 2), "dy": _rfloat(dy, 2),
                "width_px": _rfloat(view["box"][2] - view["box"][0], 2),
                "strength": _rfloat(view["strength"], 3), "predicted_shots": meta.predicted_shots,
                "same_band": same_band, "excluded": excluded,
            })
            if pos is None or origin_y is None or dx is None or dy is None or abs(dx) <= deadzone:
                continue
            # An emitted shot spends this track's blind attack permission.
            # Live sprites and current bars still allow recovery from misses.
            if self.one_shot and meta.attacked and not view["observed"] and bar is None:
                invalidations.append("one_shot")
                events.append(f"one_shot:{tid}")
                continue
            # Keep the estimate on this track through a one-frame death
            # animation. A direct sighting or fresh bar always wins.
            overlapping = abs(dx) <= self.overlap_px and dx * vx < 0
            if (meta.finish_at is not None and not overlapping and bars_scanned and inf["camera_view"] != "uncertain"
                    and self.cfg["bar_feedback_sec"] <= now - meta.finish_at <= self.cfg["bar_timeout_sec"]
                    and not view["observed"] and bar is None):
                invalidations.append("finishing_guard")
                events.append(f"finishing_guard:{tid}")
                continue
            if excluded:
                invalidations.append("terrain_excluded")
            in_range = attack_range.in_horizontal(dx) and range_ok
            on_platform = (not has_span) or (pl <= x <= pr)  # type: ignore[operator]
            approaching = (not excluded and same_band and on_platform
                           and max_dx < abs(dx) <= near_limit and abs(vx) >= min_speed and dx * vx < 0.0)
            eta_sec = (abs(dx) - max_dx) / abs(vx) if approaching else None
            evidence = "direct" if view["observed"] else "predicted"
            confirmed = bool(view["observed"] and (view["state"] == "visible"
                             or (is_recovery and raw_scores.get(tid, 0.0) >= self.cfg["recovery_direct_min_score"])))
            pred_ok = False
            if not view["observed"]:
                bar_e = None if bar is None else next((
                    b for b in bar_targets
                    if b.track_id == tid or (b.species == view["species"]
                        and abs(b.x - x) <= self.cfg["bar_radius_px"]
                        and abs(b.feet - feet) <= self.cfg["bar_floor_slop_px"])
                ), None)
                if bar_e is not None:
                    evidence = "bar"
                    if bar_e.bar_shots >= 1:
                        invalidations.append("bar_shot_limit")
                    else:
                        pred_ok = not excluded
                elif not self.allow_prediction:
                    invalidations.append("prediction_disabled")
                elif meta.invalidated:
                    invalidations.append(meta.invalidated)
                elif meta.predicted_shots >= self.cfg["max_predicted_attacks"]:
                    invalidations.append("predicted_limit")
                elif view["age"] > self.memory_sec:
                    invalidations.append("memory_expired")
                elif self._is_drifted(meta, x, cy, float(view["age"])):
                    invalidations.append("predicted_drift")
                    _LOG.info(
                        "local_battle predicted_drift track=%s species=%s age=%.3f disp_px=%.1f",
                        tid, view["species"], float(view["age"]),
                        hypot(x - (meta.last_direct_x or x), cy - (meta.last_direct_cy or cy)),
                    )
                else:
                    pred_ok = not excluded
            cand = self._make_cand(
                tid=tid, species=view["species"], x=x, feet=feet, cy=cy, vx=vx, vy=vy,
                age=float(view["age"]), dx=dx, dy=dy, hp=hp, observed=bool(view["observed"]),
                confirmed_direct=confirmed, evidence=evidence, in_range=in_range, same_band=same_band,
                on_platform=on_platform, excluded=excluded, approaching=approaching,
                eta_sec=eta_sec, predicted_ok=pred_ok, predicted_shots=meta.predicted_shots,
                same_floor=same_floor,
            )
            candidates.append(cand)
            if not excluded and (in_range or (same_band and on_platform)):
                self._record_side(inf["sides"][cand["side"]], cand)

        seen_bar_tids = {c["id"] for c in candidates if c["evidence"] == "bar"}
        if pos is not None and origin_y is not None and player_feet is not None:
            for e in bar_targets:
                if e.track_id is not None and e.track_id in seen_bar_tids:
                    continue
                dx, dy = e.x - pos[0], e.center_y - origin_y
                if abs(dx) <= deadzone:
                    continue
                if self._is_excluded(e.species, e.x, e.center_y):
                    invalidations.append("terrain_excluded")
                    continue
                if not attack_range.in_range(dx, dy, player_feet, e.feet, jumping=False):
                    continue
                if e.bar_shots >= 1:
                    invalidations.append("bar_shot_limit")
                    continue
                cand = self._make_cand(
                    tid=e.track_id, species=e.species, x=e.x, feet=e.feet, cy=e.center_y, vx=0.0, vy=0.0,
                    age=float(now - e.last_direct_at), dx=dx, dy=dy, hp=e.last_hp, observed=False,
                    confirmed_direct=False, evidence="bar", in_range=True, same_band=True, on_platform=True,
                    excluded=False, approaching=False, eta_sec=None, predicted_ok=True,
                    predicted_shots=self._meta[e.track_id].predicted_shots if e.track_id in self._meta else 0,
                    same_floor=False,
                )
                candidates.append(cand)
                self._record_side(inf["sides"][cand["side"]], cand)

        inf["tracks"] = summaries
        return candidates, pos, facing, platform

    def _recommend_side(self, candidates: Sequence[dict[str, Any]], facing: str | None) -> str | None:
        step_px, reach = float(self.policy.cfg.step_px), float(self.policy.cfg.reach)
        scores: dict[str, tuple[int, float, int]] = {}
        for side in ("left", "right"):
            group = [c for c in candidates if c["side"] == side and not c["excluded"]
                     and (c["in_range"] or (c["same_band"] and c["on_platform"]))]
            picked = next(((t, p) for t, p in (
                (4, [c for c in group if c["observed"] and c["in_range"]]),
                (3, [c for c in group if c["evidence"] == "bar" and c["in_range"]]),
                (2, [c for c in group if not c["observed"] and c["in_range"] and c["predicted_ok"]]),
                (1, [c for c in group if c["observed"]]),
                (0, [c for c in group if c["approaching"]]),
            ) if p), None)
            if picked is not None:
                tier, pool = picked
                crowd = sum(1 for c in group if abs(c["dx"]) <= reach)
                eff = min(abs(c["dx"]) for c in pool) - step_px * (min(crowd - 1, 1) + int(side == facing))
                scores[side] = (tier, -eff, crowd)
        return max(scores, key=scores.__getitem__) if scores else None

    def _can_override(self, row: Mapping[str, Any]) -> tuple[bool, str | None]:
        for flag, why in (("supply", "supply_priority"), ("travel", "travel_active"), ("head_only", "head_only")):
            if row.get(flag):
                return False, why
        phase, reason = row.get("phase"), row.get("reason")
        if phase != "combat" and not (phase == "observe" and reason == "camera_recovery" and self._seen_combat):
            return False, "not_combat_phase"
        if row.get("action") == "attack" and row.get("eligible") and reason != "local_attack":
            return False, "existing_direct"
        if row.get("eligible") and reason == "cooldown":
            return False, "existing_cooldown"
        if self.prediction_only:
            if row.get("camera_rebuilding") or row.get("local_reacquired"):
                return False, "camera_recovery"
            camera = row.get("camera") if isinstance(row.get("camera"), Mapping) else None
            if (camera.get("view") if camera else None) not in ("stable", "shift"):
                return False, "camera_uncertain"
            if row.get("eligible") and row.get("reason") != "local_attack":
                return False, "existing_direct"
            if row.get("action") == "pause" and reason in ("camera_recovery", "await_support"):
                return False, f"safety_pause:{reason}"
        if row.get("action") == "pause" and reason not in _PAUSE_OK:
            return False, f"safety_pause:{reason}"
        return True, None

    def _match_existing(self, row: Mapping[str, Any], candidates: Sequence[dict[str, Any]]):
        row_dx, row_dy = _num(row.get("target_dx")), _num(row.get("target_dy"))
        if row_dx is None:
            return None
        sp, limit = row.get("target_species"), self._match_radius()
        want_sp = sp if isinstance(sp, str) and sp else None
        pool = [c for c in candidates if c["observed"] and (want_sp is None or c["species"] == want_sp)
                and abs(c["dx"] - row_dx) <= limit]
        return min(pool, key=lambda c: (abs(c["dx"] - row_dx), abs(c["dy"] - row_dy) if row_dy is not None else abs(c["dy"])),
                   default=None)

    @staticmethod
    def _populate_target(inf: dict[str, Any], c: Mapping[str, Any]) -> None:
        inf.update(
            target_track_id=c.get("id"), target_species=c.get("species"),
            target_pos=[_rfloat(c["x"], 2), _rfloat(c["center_y"], 2)],
            target_vel=[_rfloat(c["vx"], 2), _rfloat(c["vy"], 2)],
            target_age_sec=_rfloat(c.get("age"), 4), target_dx=_rfloat(c["dx"], 2),
            target_dy=_rfloat(c["dy"], 2), target_hp=_rfloat(c.get("hp"), 3),
            target_hp_measured=c.get("hp") is not None,
            evidence=c["evidence"], predicted_shots_used=int(c.get("predicted_shots", 0)),
        )

    def _choose_attack(self, candidates: Sequence[dict[str, Any]], facing: str):
        pool = [c for c in candidates if c["side"] == facing and c["in_range"] and not c["excluded"]]
        if self.prediction_only:
            groups = (
                [c for c in pool if not c["observed"] and c["evidence"] == "predicted"
                 and c["predicted_ok"] and self.allow_prediction
                 and c["on_platform"] and c["same_floor"] and c["age"] <= self.memory_sec],
            )
        else:
            # When a shot is already justified, associate it with a nearer live
            # detection ahead of an extrapolated target on the same bearing.
            forecast = [abs(c["dx"]) for c in pool if c["predicted_ok"]]
            groups = (
                [c for c in pool if c["confirmed_direct"]],
                [c for c in pool if c["observed"] and forecast and abs(c["dx"]) < min(forecast)],
                [c for c in pool if not c["observed"] and c["evidence"] == "bar" and c["predicted_ok"]],
                [c for c in pool if not c["observed"] and c["evidence"] == "predicted"
                 and c["predicted_ok"] and self.allow_prediction],
            )
        for group in groups:
            if group:
                return min(group, key=lambda c: (abs(c["dx"]), abs(c["dy"])))
        return None

    def _apply_patrol_or_side(self, row: dict[str, Any], inf: dict[str, Any], candidates: Sequence[dict[str, Any]],
                              platform: Mapping[str, Any] | None, rec_side: str | None) -> bool:
        action, reason, hungry = row.get("action"), row.get("reason"), bool(row.get("hungry"))
        if action in ("left", "right") and reason in _PATROL_REASONS:
            # Spending the single prediction shot does not mean the area is clear.
            # Keep position until the last visual observation expires or is disproved.
            in_range = [c for c in candidates if c["in_range"] and not c["excluded"]
                        and (c["confirmed_direct"] or c["predicted_ok"]
                             or (c["predicted_shots"] and c["age"] <= self.memory_sec
                                 and c["id"] in self._meta and not self._meta[c["id"]].invalidated))]
            closing = [c for c in candidates if c["approaching"] and c["eta_sec"] is not None
                       and c["eta_sec"] <= self.cfg["hold_eta_sec"] and (c["observed"] or c["predicted_ok"])]
            if in_range or closing:
                best = min(in_range or closing, key=lambda c: (not c["observed"], c["eta_sec"] or 0.0, abs(c["dx"])))
                if not best["observed"] and hungry:
                    inf["reject_reason"] = "hungry_no_direct"
                    return True
                row.update(action="wait", reason="local_hold", eligible=False, side=best["side"],
                           target_species=best["species"], target_dx=round(best["dx"], 2))
                if best["observed"] and not hungry:
                    row["combat_lock"] = True
                inf.update(adopted=True, decision="local_hold", hold_blocked_patrol=True,
                           decision_source="direct" if best["observed"] else ("approach" if best["approaching"] else best["evidence"]))
                self._populate_target(inf, best)
                return True
            if reason in ("explore", "distant") and platform and rec_side in ("left", "right") and rec_side != action:
                px, pl, pr = _num(platform.get("x")), _num(platform.get("left")), _num(platform.get("right"))
                if px is not None and pl is not None and pr is not None and pl < px < pr:
                    room = px - pl if rec_side == "left" else pr - px
                    margin, reach = float(self.policy.cfg.margin), float(self.policy.cfg.reach)
                    direct_same = [c for c in candidates if c["observed"] and not c["excluded"] and c["same_band"] and c["on_platform"]]
                    cur_d = sum(1 for c in direct_same if c["side"] == action)
                    opp = [c for c in direct_same if c["side"] == rec_side]
                    nearest_opp = min((abs(c["dx"]) for c in opp), default=float("inf"))
                    if (room > margin and opp and nearest_opp - reach <= room - margin
                            and len(opp) >= cur_d * self.cfg["patrol_switch_ratio"] and (cur_d == 0 or len(opp) > cur_d)):
                        row.update(action=rec_side, reason="local_patrol_bias", side=rec_side, eligible=False)
                        inf.update(adopted=True, decision="local_patrol_bias", decision_source="crowd", evidence="direct")
                        return True
        if action == "wait" and reason in _WAIT_REASONS and rec_side in ("left", "right"):
            if row.get("side") != rec_side:
                row["side"] = rec_side
                direct_on_rec = any(c["side"] == rec_side and c["observed"] and not c["excluded"]
                                    and c["same_band"] and c["on_platform"] for c in candidates)
                inf.update(adopted=True, decision="local_side", decision_source="direct" if direct_on_rec else "crowd")
            else:
                inf["reject_reason"] = "no_actionable_target"
            return True
        return False

    def step(self, row: dict[str, Any], image: Any, direct: Sequence[Mapping[str, Any]] | None,
             now: float, offset: Sequence[float] | None, *, reset: str | None = None) -> dict[str, Any]:
        if isinstance(reset, str):
            self._reset_state()
            row["inference"] = self._base_inf(reset_reason=reset, reject_reason=f"reset:{reset}", invalidations=[f"reset:{reset}"])
            return row
        camera = row.get("camera") if isinstance(row.get("camera"), Mapping) else None
        raw_view = camera.get("view") if camera else None
        camera_view = raw_view if raw_view is None or isinstance(raw_view, str) else str(raw_view)
        clean_direct, now_val = _sanitize_direct(direct), _num(now)
        if now_val is None or (self._last_now is not None and now_val <= self._last_now):
            self._reset_state()
            row["inference"] = self._base_inf(direct_count=len(clean_direct), camera_view=camera_view,
                                              reset_reason="invalid_clock", reject_reason="invalid_clock",
                                              invalidations=["invalid_clock"])
            return row

        invalidations: list[str] = []
        events: list[str] = []
        offset_pair = _pair(offset)
        delta, compensated, delta_note = self._camera_delta(camera_view, camera, offset_pair)
        if delta_note:
            invalidations.append(delta_note)
        gap_reset = self._last_now is not None and now_val - self._last_now > self._tracker_settings.max_gap_sec
        if gap_reset:
            self._meta.clear(); self._feedback.clear(); self._exclusions.clear()
            self._last_direct_at = self._last_offset = self._last_camera_view = None
            delta, compensated = (0, 0), False
            invalidations.append("gap_reset")
        elif compensated and (delta[0] or delta[1]):
            self._shift_memory(delta[0], delta[1])

        previous_at, self._last_now = self._last_now, now_val
        if compensated:
            self._last_offset, self._last_camera_view = offset_pair, camera_view
        self._seq += 1
        if row.get("phase") == "combat":
            self._seen_combat = True

        inf = self._base_inf(direct_count=len(clean_direct), camera_view=camera_view, camera_delta=delta,
                             camera_compensated=compensated, gap_reset=gap_reset, events=events)
        candidates, pos, facing, platform = self._build_scene(row, image, clean_direct, now_val, delta, inf, invalidations, events)
        # Same camera compensation and clock as monster velocity. Do not
        # bridge a missing plate, reacquisition, camera reset or long gap.
        previous_x, self._last_player_x = self._last_player_x, None
        if (pos and compensated and not row.get("head_only") and not row.get("camera_rebuilding")
                and not row.get("local_reacquired")):
            self._last_player_x = pos[0]
            if previous_x is not None and previous_at is not None:
                inf["player_vx"] = _rfloat((pos[0] - previous_x - delta[0]) / (now_val - previous_at), 2)
        inf["invalidations"] = sorted(set(invalidations))
        rec_side = inf["recommended_side"] = self._recommend_side(candidates, facing)

        can_override, blocked = self._can_override(row)
        if not can_override:
            inf["reject_reason"] = blocked
            if blocked in ("existing_direct", "existing_cooldown"):
                inf.update(decision_source="existing_direct", evidence="direct")
                matched = self._match_existing(row, candidates)
                if matched is not None:
                    self._populate_target(inf, matched)
                    inf["evidence"] = "direct"
                else:
                    inf.update(target_species=row.get("target_species"), target_dx=_rfloat(row.get("target_dx"), 2),
                               target_dy=_rfloat(row.get("target_dy"), 2))
                if inf["target_hp"] is None:
                    inf["target_hp"] = _rfloat(row.get("target_hp"), 3)
            row["inference"] = inf
            return row

        if pos is None:
            inf["reject_reason"] = "no_position"
        elif facing is None:
            inf["reject_reason"] = "no_facing"
        else:
            confirmed_plat, player_on_plat, _, _, _ = self._platform_state(platform, pos, self._attack_range())
            if self.prediction_only and not confirmed_plat:
                inf["reject_reason"] = "no_platform"
            elif self.prediction_only and not player_on_plat:
                inf["reject_reason"] = "cross_floor"
            else:
                # Allow stationary local_attack even when camera_view == "uncertain" if pos & facing are confirmed.
                chosen = self._choose_attack(candidates, facing)
                if chosen is not None:
                    row.update(action="attack", reason="local_attack", combat_lock=True, stationary=True,
                               eligible=True, side=facing, target_species=chosen["species"],
                               target_dx=round(chosen["dx"], 2), target_dy=round(chosen["dy"], 2))
                    inf.update(adopted=True, decision="local_attack", decision_source=chosen["evidence"])
                    self._populate_target(inf, chosen)
                elif camera_view == "uncertain":
                    inf["reject_reason"] = "camera_uncertain"
                elif self.prediction_only:
                    inf["reject_reason"] = inf["invalidations"][0] if inf["invalidations"] else "prediction_only"
                elif not self._apply_patrol_or_side(row, inf, candidates, platform, rec_side):
                    inf["reject_reason"] = inf["invalidations"][0] if inf["invalidations"] else "no_actionable_target"

        row["inference"] = inf
        return row

    def sent(self, row: Mapping[str, Any] | None, at: float) -> None:
        """Record an actually emitted attack (including wait/cooldown taps)."""
        if not isinstance(row, Mapping):
            return
        sent_at, side = _num(at), row.get("side") or row.get("facing")
        if sent_at is None or side not in ("left", "right"):
            return
        inf = row.get("inference") if isinstance(row.get("inference"), Mapping) else {}
        is_local = row.get("reason") == "local_attack"
        evidence = str(inf.get("evidence") or "direct") if is_local else "direct"
        raw_tid = inf.get("target_track_id")
        track_id = raw_tid if type(raw_tid) is int else None
        sp = row.get("target_species") or inf.get("target_species")
        want_sp = sp if isinstance(sp, str) and sp else None

        pos = _pair(row.get("position"), non_neg=True)
        dx, dy = _num(row.get("target_dx")), _num(row.get("target_dy"))
        target_x = pos[0] + dx if pos is not None and dx is not None else None
        target_y = pos[1] - self._origin_offset() + dy if pos is not None and dy is not None else None
        inf_pos = _pair(inf.get("target_pos"))
        if target_x is None and inf_pos is not None:
            target_x, target_y = inf_pos
        if track_id is None and target_x is not None:
            ref_feet = pos[1] - self.cfg["plate_offset_px"] if pos is not None else None
            limit = self._match_radius()
            hits = [(tid, m) for tid, m in self._meta.items()
                    if (want_sp is None or m.species == want_sp) and abs(m.x - target_x) <= limit
                    and (ref_feet is None or abs(m.feet - ref_feet) <= self.cfg["bar_floor_slop_px"] + self.cfg["floor_tolerance_px"])]
            if hits:
                track_id = min(hits, key=lambda item: abs(item[1].x - target_x))[0]

        meta = self._meta.get(track_id) if track_id is not None else None
        final_sp = want_sp or (meta.species if meta is not None else "mob")
        if target_x is None and meta is not None:
            target_x = meta.x
        feet = meta.feet if meta is not None else (pos[1] - self.cfg["plate_offset_px"] if pos is not None else None)
        if target_x is None or feet is None:
            return
        if target_y is None:
            target_y = meta.center_y if meta is not None else feet

        inf_hp = _num(inf.get("target_hp")) if inf.get("target_hp_measured") is True else None
        hp_measured = inf_hp is not None
        if hp_measured:
            measured_hp = inf_hp
        elif (meta is not None and meta.last_bar_hp is not None and meta.bar_at is not None
              and 0.0 <= sent_at - meta.bar_at <= self.cfg["bar_lost_sec"]):
            measured_hp = meta.last_bar_hp
            hp_measured = True
        else:
            measured_hp = None

        before_hp = measured_hp
        if before_hp is None:
            before_hp = _num(inf.get("target_hp"))
        if before_hp is None:
            before_hp = _num(row.get("target_hp"))
        if before_hp is None and meta is not None:
            before_hp = meta.hp
        before_hp = 1.0 if before_hp is None else before_hp

        # Anchor last_direct_at strictly to actual direct observation time (never self-refresh).
        if meta is not None and meta.seen_at is not None:
            last_direct_at = meta.seen_at
        elif evidence == "direct":
            last_direct_at = sent_at
        else:
            last_direct_at = self._last_direct_at if self._last_direct_at is not None else sent_at

        existing = next((
            e for e in self._feedback
            if (track_id is not None and e.track_id == track_id) or (
                (track_id is None or e.track_id is None)
                and e.species == final_sp and abs(e.x - target_x) <= self.cfg["bar_radius_px"]
                and abs(e.feet - feet) <= self.cfg["bar_floor_slop_px"])
        ), None)
        if existing is not None and sent_at < existing.at:
            _LOG.debug("local_battle ignore_stale_sent track=%s species=%s sent_at=%.3f existing_at=%.3f",
                       track_id, final_sp, sent_at, existing.at)
            return

        if is_local and evidence == "predicted" and meta is not None:
            meta.predicted_shots += 1

        row_time = _num(row.get("time"))
        shot_ref = sent_at if row_time is None else min(sent_at, row_time)
        is_stale_shot = self._last_now is not None and sent_at < self._last_now - self.cfg["bar_timeout_sec"]
        kill_threshold = self.damage.threshold(final_sp)
        newer_healthy_bar = (
            meta is not None and meta.bar_at is not None and meta.bar_at > shot_ref
            and meta.last_bar_hp is not None and meta.last_bar_hp > kill_threshold
        )
        likely_finish = bool(
            hp_measured and measured_hp is not None and 0 < measured_hp <= kill_threshold
            and not is_stale_shot and not newer_healthy_bar
        )
        # Only the original low-HP rule may invalidate a track. Learned
        # estimates suppress one short window of blind predictions only.
        low_hp_shot = likely_finish and measured_hp <= self.cfg["kill_hp_max"]
        if meta is not None and not is_stale_shot:
            meta.attacked = True
            meta.finish_at = sent_at if likely_finish else None
        # A newly revealed bar on a fresh direct opener gives an estimated
        # drop from full. Never infer a lethal shot from an unmeasured HP.
        learn_from = None
        if track_id is not None and not is_stale_shot and not newer_healthy_bar:
            if hp_measured:
                learn_from = measured_hp
            elif evidence == "direct" and existing is None and meta is not None and meta.bar_at is None:
                learn_from = 1.0
        meta_bar_at = (
            meta.bar_at if (meta is not None and meta.bar_at is not None and (hp_measured or meta.bar_at > sent_at))
            else None
        )

        if existing is not None:
            existing.x, existing.feet, existing.center_y, existing.side = target_x, feet, target_y, side
            existing.at, existing.evidence = sent_at, evidence
            existing.last_direct_at = last_direct_at if evidence == "direct" else min(existing.last_direct_at, last_direct_at)
            existing.before_hp = min(existing.before_hp, before_hp)
            existing.learn_from = learn_from
            existing.low_hp_shot = low_hp_shot
            existing.gone_since = None
            if meta_bar_at is not None and (existing.last_bar_at is None or meta_bar_at > existing.last_bar_at):
                existing.last_bar_at = meta_bar_at
            if is_local and evidence == "bar":
                existing.bar_shots += 1
        else:
            self._feedback.append(_Feedback(
                track_id=track_id, species=final_sp, x=target_x, feet=feet, center_y=target_y,
                side=side, at=sent_at, last_direct_at=last_direct_at, before_hp=before_hp,
                evidence=evidence, last_bar_at=meta_bar_at,
                bar_shots=1 if is_local and evidence == "bar" else 0,
                low_hp_shot=low_hp_shot, learn_from=learn_from,
            ))
