"""Bounded recovery back to the original platform after an unexpected drop onto an adjacent ledge."""
from dataclasses import dataclass
from math import isfinite
from queue import Empty
from typing import Optional, Tuple

from src.decision.ledge_move import detect_ledges
from src.decision.v09 import command
from src.decision.v13 import short_return
from src.scene.atlas_support import AtlasSupport
from src.scene.support import RampSupport

_MAX_PENDING_APPROACHES = 16


def home_return_settings(job: dict) -> Optional[dict]:
    """Return validated job-scoped home_return config, or None when absent/disabled."""
    raw = job.get("home_return")
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("home_return must be a mapping")
    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("Invalid home_return.enabled")
    if not enabled:
        return None
    timeout_sec = raw.get("timeout_sec")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or not isfinite(timeout_sec)
        or timeout_sec <= 0
    ):
        raise ValueError("Invalid home_return.timeout_sec")
    max_attempts = raw.get("max_attempts")
    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("Invalid home_return.max_attempts")
    return dict(
        enabled=True,
        timeout_sec=float(timeout_sec),
        max_attempts=int(max_attempts),
    )


@dataclass(frozen=True)
class _PendingApproach:
    token: int
    captured: float
    deadline: float
    distance: int
    need_turn: bool


@dataclass(frozen=True)
class _TargetCheck:
    edge_world: int
    method: str


class HomeReturn:
    """Recover to an adjacent higher origin platform using ledge_approach / ledge_hop_up."""

    def __init__(self, cfg: dict, ledge_cfg: dict) -> None:
        self.cfg = dict(cfg)
        self.ledge_cfg = ledge_cfg
        self._local_seq = 0
        self.total_starts = 0
        self.total_successes = 0
        self.total_stops = 0
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.stage: Optional[str] = None
        self.origin_span: Optional[Tuple[int, int, int]] = None
        self.origin_feet: Optional[int] = None
        self.origin_edge: Optional[int] = None
        self.ledge_feet: Optional[int] = None
        self.side: Optional[str] = None
        self.start_at = float("-inf")
        self.deadline = float("-inf")
        self.attempts = 0
        self.max_attempts = int(self.cfg["max_attempts"])
        self.missed_hop = False
        self.hop_confirmed = False
        self.hop_sent_at = float("-inf")
        self.hop_until = float("-inf")
        self.stable_level: Optional[int] = None
        self.stable_count = 0
        self.last_verify_ok = False
        self.last_verify_method: Optional[str] = None
        self.pending_approaches: dict[int, _PendingApproach] = {}
        self._reset_approach_tracker()

    def _reset_approach_tracker(self, facing: Optional[str] = None) -> None:
        self.approach_exec_count = 0
        self.approach_hold_sec = 0.0
        self.approach_reject_count = 0
        self.approach_last_reject: Optional[str] = None
        self.approach_exec_progress_at = float("-inf")
        self.approach_exec_best_dist: Optional[int] = None
        self.approach_exec_turn_side: Optional[str] = None
        self.approach_turned_side: Optional[str] = self.side if facing == self.side else None

    def _stable(self, level: int) -> bool:
        tol = int(self.ledge_cfg["match_tol_y"])
        if self.stable_level is not None and abs(level - self.stable_level) <= tol:
            self.stable_count += 1
        else:
            self.stable_level = level
            self.stable_count = 1
        return self.stable_count >= int(self.ledge_cfg["stable_frames"])

    def _distance_to_edge(self, wx: int, edge_world: int, side: str) -> int:
        return (wx - edge_world) if side == "left" else (edge_world - wx)

    def _support_masks(self, support) -> tuple:
        return (*getattr(support, "ignore", ()), *getattr(support, "options", {}).get("occlusions", ()))

    def _verify_target(
        self,
        pipe,
        frame,
        ref: dict,
        origin_span: Tuple[int, int, int],
        side: str,
        masks: tuple,
    ) -> Optional[_TargetCheck]:
        if frame is None or getattr(frame, "ndim", 0) != 3 or not ref:
            return None
        dx, dy = pipe.scene.offset
        prev_l, prev_r, origin_feet = origin_span
        origin_edge = prev_r if side == "left" else prev_l
        slop = int(pipe.search.options["floor_slop_px"])
        land_tol = max(slop, int(self.ledge_cfg["match_tol_y"]) * 2)
        tol_x = int(self.ledge_cfg["match_tol_x"])
        drop_dy = int(ref["feet"] - dy) - origin_feet
        if drop_dy < int(self.ledge_cfg["min_step_px"]) or drop_dy > int(self.ledge_cfg["max_up_px"]):
            return None

        cands = detect_ledges(frame, ref, masks, pipe.cfg.get("rock_path"), self.ledge_cfg, sides=(side,))
        for cand in cands:
            if cand.kind != "up" or cand.side != side:
                continue
            cand_feet = int(cand.landing_feet - dy)
            cand_edge = int(cand.step_x - dx)
            if abs(cand_feet - origin_feet) <= land_tol and abs(cand_edge - origin_edge) <= tol_x:
                return _TargetCheck(edge_world=cand_edge, method="detect_ledges")

        explore_cfg = pipe.cfg.get("explore_floors")
        if not explore_cfg or drop_dy > int(explore_cfg["max_hop_rise_px"]):
            return None
        if short_return(pipe, frame, ref, origin_span, explore_cfg) == side:
            return _TargetCheck(edge_world=int(origin_edge), method="short_return")

        # Fallback: verify the origin ledge directly in the current frame with bounded edge tolerance
        # to absorb transient mob/grass overhang jitter while still rejecting missing/moved terrain.
        sign = -1 if side == "left" else 1
        edge_screen = int(origin_edge + dx)
        y_screen = int(origin_feet + dy)
        margin = round(pipe.policy.cfg.margin)
        probe = edge_screen + sign * margin
        if not (
            0 <= y_screen < frame.shape[0]
            and 0 <= probe < frame.shape[1]
            and prev_l + dx <= probe <= prev_r + dx
        ):
            return None
        span = pipe.scene.support.span(frame, probe, y_screen)
        if not span or not (span[0] < probe < span[1]):
            return None
        if span[1] - span[0] < int(self.ledge_cfg["min_landing_px"]):
            return None
        boundary = span[1] if side == "left" else span[0]
        edge_tol = max(
            int(pipe.cfg["search"]["floor_slop"]),
            min(tol_x, slop),
        )
        if abs(boundary - edge_screen) <= edge_tol:
            return _TargetCheck(edge_world=int(origin_edge), method="span")
        return None

    @staticmethod
    def _camera_view(pipe, row):
        # Route.step runs before the final row receives the camera log.
        metrics = getattr(getattr(pipe.scene, "camera", None), "metrics", {})
        return (row.get("camera") or metrics).get("view")

    def _eligible_environment(self, pipe, route, row: dict) -> bool:
        support = pipe.scene.support
        if pipe.floor_strategy != "same" or isinstance(support, AtlasSupport):
            return False
        if pipe.stop_reason or pipe.warning.waiting or pipe.scene.pending_since is not None:
            return False
        return not (row.get("ramp") or row.get("ledge_same_layer"))

    def _adjacent_side(
        self,
        pipe,
        ref: dict,
        origin_span: Tuple[int, int, int],
        level: int,
    ) -> Optional[str]:
        dx, _ = pipe.scene.offset
        prev_l, prev_r, origin_feet = origin_span
        if prev_l >= prev_r or ref["left"] >= ref["right"]:
            return None
        if not (ref["left"] <= ref["x"] <= ref["right"]):
            return None
        drop_dy = int(level) - int(origin_feet)
        if drop_dy < int(self.ledge_cfg["min_step_px"]) or drop_dy > int(self.ledge_cfg["max_up_px"]):
            return None
        cur_l = int(ref["left"] - dx)
        cur_r = int(ref["right"] - dx)
        wx = int(ref["x"] - dx)
        overlap_tol = min(int(self.ledge_cfg["match_tol_x"]), int(pipe.cfg["search"]["floor_slop"]))
        max_gap = int(self.ledge_cfg["max_edge_gap_px"])
        max_dist = int(self.ledge_cfg["approach_max_px"])
        if cur_l >= prev_r - overlap_tol and cur_l - prev_r <= max_gap and 0 <= wx - prev_r <= max_dist:
            return "left"
        if cur_r <= prev_l + overlap_tol and prev_l - cur_r <= max_gap and 0 <= prev_l - wx <= max_dist:
            return "right"
        return None

    def _telemetry(self, extra: Optional[dict] = None) -> dict:
        data = dict(
            stage=self.stage,
            side=self.side,
            origin_feet=self.origin_feet,
            origin_span=list(self.origin_span) if self.origin_span is not None else None,
            ledge_feet=self.ledge_feet,
            attempts=self.attempts,
            max_attempts=self.max_attempts,
            verify=self.last_verify_method,
            approach_exec_count=self.approach_exec_count,
            approach_hold_ms=round(self.approach_hold_sec * 1000.0, 1),
            approach_reject_count=self.approach_reject_count,
        )
        if extra:
            data.update(extra)
        return data

    def _stop(self, pipe, route, row: dict, reason: str, extra: Optional[dict] = None) -> None:
        info = self._telemetry(dict(stop_reason=reason, **(extra or {})))
        self.total_stops += 1
        self.reset()
        route.phase = "combat"
        if getattr(route, "ledge_feedback", None) is not None:
            route.ledge_feedback.pending = None
        row.update(pipe.stop(reason), travel=False, phase="combat", home_return=info)

    def _finish_home(self, pipe, route, row: dict, at: float) -> None:
        side = self.side
        info = self._telemetry(dict(stage="landed", landed_at=at))
        self.total_successes += 1
        self.reset()
        if getattr(route, "ledge_feedback", None) is not None:
            route.ledge_feedback.pending = None
        route._adopt(pipe, row, at, "home_return_landed")
        if side in ("left", "right"):
            pipe.search.direction = side
        row["home_return"] = info

    def _alloc_token(self, route) -> int:
        fb = getattr(route, "ledge_feedback", None)
        if fb is not None:
            fb._seq += 1
            return int(fb._seq)
        self._local_seq += 1
        return self._local_seq

    def drain_approach_feedback(self, events, row: dict, at: float) -> None:
        """Consume executor receipts for active home_return ledge_approach tokens."""
        if events is None:
            return
        drained = []
        while True:
            try:
                event = events.get_nowait()
            except Empty:
                break
            kind, token = event[0], event[1]
            item = self.pending_approaches.pop(token, None)
            if item is None:
                continue
            if kind == "sent":
                sent_at, hold_sec = event[2], event[3]
                action_kind = event[5] if len(event) >= 6 else "ledge_approach"
                if action_kind not in (None, "ledge_approach"):
                    continue
                self.approach_exec_count += 1
                self.approach_hold_sec += max(0.0, float(hold_sec))
                if self.approach_exec_progress_at == float("-inf"):
                    self.approach_exec_progress_at = float(sent_at)
                    self.approach_exec_best_dist = item.distance
                if item.need_turn and self.approach_turned_side != self.side:
                    self.approach_exec_turn_side = self.side
                drained.append(dict(token=token, status="sent", hold_ms=round(max(0.0, float(hold_sec)) * 1000.0, 1)))
            elif kind == "aborted":
                reason = event[2]
                action_kind = event[4] if len(event) >= 5 else "ledge_approach"
                if action_kind not in (None, "ledge_approach"):
                    continue
                self.approach_reject_count += 1
                self.approach_last_reject = reason
                drained.append(dict(token=token, status="aborted", reason=reason))

        for tok, item in list(self.pending_approaches.items()):
            if at >= item.deadline:
                self.pending_approaches.pop(tok, None)
                self.approach_reject_count += 1
                self.approach_last_reject = "feedback_timeout"
                drained.append(dict(token=tok, status="aborted", reason="feedback_timeout"))
        if drained:
            row["ledge_approach_feedback"] = drained

    def _approach_stalled(
        self,
        pipe,
        dist: int,
        at: float,
        *,
        feedback_enabled: bool,
        facing: str,
    ) -> bool:
        min_prog = max(1, int(pipe.search.options["min_progress_px"]))
        if not feedback_enabled:
            if self.approach_exec_progress_at == float("-inf"):
                self.approach_exec_progress_at = at
                self.approach_exec_best_dist = dist
            elif self.approach_exec_best_dist is None or dist <= self.approach_exec_best_dist - min_prog:
                self.approach_exec_best_dist = dist
                self.approach_exec_progress_at = at
            return at - self.approach_exec_progress_at >= float(self.ledge_cfg["fail_detect_sec"])

        if self.approach_exec_count > 0:
            if self.approach_exec_turn_side is not None and facing == self.approach_exec_turn_side:
                self.approach_exec_turn_side = None
                self.approach_exec_best_dist = dist
                self.approach_exec_progress_at = at
                self.approach_hold_sec = 0.0
            elif self.approach_exec_best_dist is None or dist <= self.approach_exec_best_dist - min_prog:
                self.approach_exec_best_dist = dist
                self.approach_exec_progress_at = at
                self.approach_hold_sec = 0.0
        if facing == self.side:
            self.approach_turned_side = self.side
        min_hold = float(self.ledge_cfg["approach_pulse_sec"]) * int(self.ledge_cfg["confirm_frames"]) - 1e-6
        return (
            self.approach_hold_sec >= min_hold
            and at - self.approach_exec_progress_at >= float(self.ledge_cfg["fail_detect_sec"])
        )

    def _emit_approach(
        self,
        pipe,
        route,
        row: dict,
        at: float,
        *,
        edge_world: int,
        dy: int,
        dist: int,
        need_turn: bool,
        takeoff_max: int,
    ) -> None:
        grace = float(pipe.policy.cfg.grace)
        valid_until = min(route.deadline, self.deadline, at + grace)
        token = self._alloc_token(route)
        fb = getattr(route, "ledge_feedback", None)
        if fb is not None and getattr(fb, "events", None) is not None:
            for tok, item in list(self.pending_approaches.items()):
                if at >= item.deadline:
                    self.pending_approaches.pop(tok, None)
            while len(self.pending_approaches) >= _MAX_PENDING_APPROACHES:
                self.pending_approaches.pop(next(iter(self.pending_approaches)), None)
            self.pending_approaches[token] = _PendingApproach(
                token=token,
                captured=at,
                deadline=min(route.deadline, self.deadline, valid_until + grace),
                distance=int(dist),
                need_turn=bool(need_turn),
            )
        route.phase = "home_return"
        row.update(
            command(self.side, "ledge_approach", self.side),
            travel=True,
            phase="home_return",
            home_feet=self.origin_feet,
            valid_until=valid_until,
            ledge_token=token,
            ledge_kind="up",
            ledge_dest=self.origin_feet,
            ledge_step_x=int(edge_world),
            ledge_sig=["up", self.side, int(edge_world), int(dy)],
            ledge_distance=int(dist),
            ledge_need_turn=bool(need_turn),
            home_return=self._telemetry(dict(dist=int(dist), takeoff_max=int(takeoff_max), need_turn=bool(need_turn))),
        )

    def _emit_hop(
        self,
        pipe,
        route,
        row: dict,
        at: float,
        *,
        edge_world: int,
        dist: int,
        takeoff_max: int,
        wall_blocked: bool = False,
    ) -> None:
        grace = float(pipe.policy.cfg.grace)
        fb = getattr(route, "ledge_feedback", None)
        feedback_enabled = fb is not None and getattr(fb, "events", None) is not None
        self.pending_approaches.clear()
        self.stage = "hop_wait"
        self.hop_confirmed = not feedback_enabled
        self.hop_sent_at = at
        self.hop_until = min(route.deadline, self.deadline, at + float(self.ledge_cfg["hop_timeout_sec"]))
        self.stable_level = None
        self.stable_count = 0
        if not feedback_enabled:
            self.attempts += 1
        route.phase = "ledge"
        row.update(
            command(self.side, "ledge_hop_up", self.side),
            travel=True,
            phase="ledge",
            home_feet=self.origin_feet,
            valid_until=min(route.deadline, self.deadline, at + grace),
            ledge_kind="up",
            ledge_dest=self.origin_feet,
            ledge_step_x=int(edge_world),
            ledge_landing=[int(self.origin_span[0]), int(self.origin_span[1])],
            home_return=self._telemetry(dict(
                dist=int(dist),
                takeoff_max=int(takeoff_max),
                wall_blocked=bool(wall_blocked),
            )),
        )
        if feedback_enabled:
            fb.register_hop(row, at, min(route.deadline, self.deadline), grace)

    def try_start(self, pipe, route, row: dict, frame, at: float, level: int) -> bool:
        """Start recovery when an unplanned combat drop lands on an adjacent lower ledge."""
        if route.phase != "combat" or not self._eligible_environment(pipe, route, row):
            return False
        previous = route.last_span
        ref = row.get("platform")
        if (
            route.home is None
            or not previous
            or len(previous) != 3
            or not ref
            or row.get("position") is None
            or row.get("facing") not in ("left", "right")
        ):
            return False
        support = pipe.scene.support
        if isinstance(support, RampSupport) and support.levels:
            upper, lower = support.levels
            pad = support.options["tolerance"]
            if upper - pad <= route.home <= lower + pad and upper - pad <= level <= lower + pad:
                return False
        side = self._adjacent_side(pipe, ref, previous, int(level))
        if side is None:
            # A confirmed drop beyond the old edge with no reachable neighbour
            # cannot be silently adopted as a new patrol route.
            wx = ref["x"] - pipe.scene.offset[0]
            if (level - route.home > self.ledge_cfg["same_layer_max_dy_px"]
                    and (wx < previous[0] or wx > previous[1])):
                self._stop(pipe, route, row, "home_return_too_far")
                return True
            return False
        # Keep the original floor even if the first view of its lip is occluded.
        # Verification gates the actual approach and jump, not floor ownership.
        self.reset()
        self.active = True
        self.stage = "approach"
        self.origin_span = (int(previous[0]), int(previous[1]), int(route.home))
        self.origin_feet = int(route.home)
        self.origin_edge = int(previous[1] if side == "left" else previous[0])
        self.ledge_feet = int(level)
        self.side = side
        self.start_at = at
        self.deadline = min(route.deadline, at + float(self.cfg["timeout_sec"]))
        route.phase = "home_return"
        self._reset_approach_tracker(facing=row["facing"])
        self.total_starts += 1
        route.count = 0
        route.empty_since = None
        pipe.search.reset()
        pipe.policy.clear()
        if getattr(route, "ledge_feedback", None) is not None:
            route.ledge_feedback.clear_approaches()
        self.step_active(pipe, route, row, frame, at)
        return True

    def step_active(
        self,
        pipe,
        route,
        row: dict,
        frame,
        at: float,
    ) -> None:
        if not self.active:
            return
        if isinstance(pipe.scene.support, AtlasSupport) or pipe.floor_strategy != "same":
            self.reset()
            route.phase = "combat"
            if getattr(route, "ledge_feedback", None) is not None:
                route.ledge_feedback.pending = None
            row.update(command("pause", "home_return_cancelled"), travel=False, phase="combat")
            return
        if pipe.stop_reason or pipe.warning.waiting:
            self.reset()
            if getattr(route, "ledge_feedback", None) is not None:
                route.ledge_feedback.reset()
            return
        if at >= route.deadline:
            self._stop(pipe, route, row, "deadline")
            return
        if at >= self.deadline:
            reason = "home_return_unverified" if (self.stage == "approach" and not self.last_verify_ok) else "home_return_timeout"
            self._stop(pipe, route, row, reason)
            return

        # Consume each receipt exactly once, including on a potion or camera frame.
        if self.stage == "hop_wait":
            if row.get("ledge_unexecuted"):
                self.stage = "approach"
                self.hop_confirmed = False
                self.stable_count = 0
                route.phase = "home_return"
                row.update(
                    command("pause", "home_return_retry"),
                    travel=True,
                    phase="home_return",
                    home_feet=self.origin_feet,
                    valid_until=self.deadline,
                    home_return=self._telemetry(dict(unexecuted=row["ledge_unexecuted"])),
                )
                return
            if row.get("ledge_confirmed_press_at") is not None and not self.hop_confirmed:
                self.hop_confirmed = True
                self.hop_sent_at = float(row["ledge_confirmed_press_at"])
                self.hop_until = min(
                    route.deadline,
                    self.deadline,
                    self.hop_sent_at + float(self.ledge_cfg["hop_timeout_sec"]),
                )
                self.attempts += 1

        if pipe.scene.pending_since is not None or getattr(pipe, "rebuilding", False):
            self.stable_count = 0
            row.update(
                command("pause", "camera_recovery"),
                travel=True,
                phase="ledge" if self.stage == "hop_wait" else "home_return",
                home_feet=self.origin_feet,
                valid_until=self.deadline,
                home_return=self._telemetry(),
            )
            return

        ref = row.get("platform")
        dx, dy = pipe.scene.offset
        facing = row.get("facing")
        visible = row.get("position") is not None
        level = int(ref["feet"] - dy) if ref and visible else None
        slop = int(pipe.search.options["floor_slop_px"])

        if visible and facing == "back":
            self._stop(pipe, route, row, "home_return_caught_rope")
            return

        if (level is not None and facing in ("left", "right") and not row.get("head_only")
                and self._camera_view(pipe, row) in ("stable", "shift")):
            wx = int(ref["x"] - dx)
            if (
                abs(level - self.origin_feet) <= slop
                and self.origin_span[0] <= wx < self.origin_span[1]
            ):
                if self._stable(level):
                    self._finish_home(pipe, route, row, at)
                    return
                row.update(
                    command("pause", "await_ledge" if self.stage == "hop_wait" else "home_return_confirm"),
                    travel=True,
                    phase="ledge" if self.stage == "hop_wait" else "home_return",
                    home_feet=self.origin_feet,
                    valid_until=self.deadline,
                    home_return=self._telemetry(),
                )
                return

        if row.get("supply"):
            row.update(
                command("pause", "home_return_supply"),
                travel=True,
                phase="ledge" if self.stage == "hop_wait" else "home_return",
                home_feet=self.origin_feet,
                valid_until=self.deadline,
                home_return=self._telemetry(),
            )
            return

        if self.stage == "hop_wait":
            if level is not None and facing in ("left", "right"):
                if abs(level - self.ledge_feet) <= slop:
                    self.stable_count = 0
                    if self.hop_confirmed and (
                        at - self.hop_sent_at >= float(self.ledge_cfg["fail_detect_sec"])
                        or at >= self.hop_until
                    ):
                        if getattr(route, "ledge_feedback", None) is not None:
                            route.ledge_feedback.pending = None
                        if self.attempts >= self.max_attempts:
                            self._stop(pipe, route, row, "home_return_max_attempts")
                            return
                        self.stage = "approach"
                        self.hop_confirmed = False
                        self.missed_hop = True
                        self._reset_approach_tracker(facing=facing)
                        route.phase = "home_return"
                        row.update(
                            command("pause", "home_return_retry"),
                            travel=True,
                            phase="home_return",
                            home_feet=self.origin_feet,
                            valid_until=self.deadline,
                            home_return=self._telemetry(),
                        )
                        return
                elif abs(level - self.origin_feet) > slop and self._stable(level):
                    self._stop(pipe, route, row, "home_return_unexpected_landing", dict(landed_feet=level))
                    return
            else:
                self.stable_count = 0
            if self.hop_confirmed and at >= self.hop_until:
                if self.attempts >= self.max_attempts:
                    self._stop(pipe, route, row, "home_return_max_attempts")
                else:
                    self._stop(pipe, route, row, "home_return_hop_timeout")
                return
            row.update(
                command("pause", "await_ledge"),
                travel=True,
                phase="ledge",
                home_feet=self.origin_feet,
                valid_until=min(route.deadline, self.deadline, self.hop_until),
                ledge_kind="up",
                ledge_dest=self.origin_feet,
                home_return=self._telemetry(),
            )
            return

        # Pre-jump approach stage.
        if self.attempts >= self.max_attempts:
            self._stop(pipe, route, row, "home_return_max_attempts")
            return
        if (
            level is None
            or facing not in ("left", "right")
            or row.get("head_only")
            or row.get("camera_rebuilding")
            or self._camera_view(pipe, row) not in ("stable", "shift")
        ):
            self.stable_count = 0
            row.update(
                command("pause", "home_return_wait"),
                travel=True,
                phase="home_return",
                home_feet=self.origin_feet,
                valid_until=self.deadline,
                home_return=self._telemetry(),
            )
            return
        if abs(level - self.ledge_feet) > slop:
            if abs(level - self.origin_feet) > slop and self._stable(level):
                self._stop(pipe, route, row, "home_return_unexpected_landing", dict(landed_feet=level))
                return
            row.update(
                command("pause", "home_return_wait"),
                travel=True,
                phase="home_return",
                home_feet=self.origin_feet,
                valid_until=self.deadline,
                home_return=self._telemetry(),
            )
            return
        self.stable_count = 0

        masks = self._support_masks(pipe.scene.support)
        check = self._verify_target(pipe, frame, ref, self.origin_span, self.side, masks)
        if check is None:
            self.last_verify_ok = False
            self.last_verify_method = None
            row.update(
                command("pause", "home_return_verify"),
                travel=True,
                phase="home_return",
                home_feet=self.origin_feet,
                valid_until=self.deadline,
                home_return=self._telemetry(),
            )
            return
        self.last_verify_ok = True
        self.last_verify_method = check.method
        self.origin_edge = int(check.edge_world)

        wx = int(ref["x"] - dx)
        dist = self._distance_to_edge(wx, self.origin_edge, self.side)
        if dist > int(self.ledge_cfg["approach_max_px"]):
            self._stop(pipe, route, row, "home_return_too_far", dict(dist=dist))
            return
        if dist < 0:
            row.update(
                command("pause", "home_return_wait"),
                travel=True,
                phase="home_return",
                home_feet=self.origin_feet,
                valid_until=self.deadline,
                home_return=self._telemetry(dict(dist=dist)),
            )
            return

        drop_dy = level - self.origin_feet
        if drop_dy > int(self.ledge_cfg["same_layer_max_dy_px"]) or self.missed_hop:
            takeoff_max = int(self.ledge_cfg.get("tall_up_takeoff_px", self.ledge_cfg["up_takeoff_max_px"]))
        else:
            takeoff_max = int(self.ledge_cfg["up_takeoff_max_px"])
        need_approach = dist > takeoff_max
        need_turn = facing != self.side
        if need_approach or need_turn:
            fb = getattr(route, "ledge_feedback", None)
            feedback_enabled = fb is not None and getattr(fb, "events", None) is not None
            if self._approach_stalled(pipe, dist, at, feedback_enabled=feedback_enabled, facing=facing):
                explore_cfg = pipe.cfg.get("explore_floors")
                wall_hop_max = int(self.ledge_cfg["up_takeoff_max_px"])
                if explore_cfg:
                    wall_hop_max = min(wall_hop_max, int(explore_cfg["max_hop_dx_px"]))
                if not need_turn and dist <= wall_hop_max:
                    self._emit_hop(
                        pipe, route, row, at,
                        edge_world=self.origin_edge,
                        dist=dist,
                        takeoff_max=takeoff_max,
                        wall_blocked=True,
                    )
                    return
                self._stop(pipe, route, row, "home_return_approach_blocked", dict(dist=dist))
                return
            self._emit_approach(
                pipe, route, row, at,
                edge_world=self.origin_edge,
                dy=-drop_dy,
                dist=dist,
                need_turn=need_turn,
                takeoff_max=takeoff_max,
            )
            return

        self._emit_hop(
            pipe, route, row, at,
            edge_world=self.origin_edge,
            dist=dist,
            takeoff_max=takeoff_max,
        )
