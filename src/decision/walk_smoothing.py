"""Frame-verified movement lease renewal and ledge execution feedback gating."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from math import isfinite
from queue import Empty
from threading import RLock
from time import monotonic
from typing import Callable, Optional, Tuple
import weakref

import cv2
import numpy as np

from src.decision.ledge_move import LEDGE_HOP_REASONS
from src.decision.v09 import command
from src.scene.support import RampSupport

logger = logging.getLogger("MSAP.Decision.WalkSmoothing")

SMOOTH_MOVE_REASONS = frozenset(("explore", "local_patrol_bias", "approach"))
_PATROL_SMOOTH_REASONS = frozenset(("explore", "local_patrol_bias"))

_FLOAT_POS_KEYS = (
    "max_extend_sec",
    "min_hop_margin_sec",
    "min_approach_margin_sec",
)
_FLOAT_NON_NEG_KEYS = ("min_after_attack_sec",)
_INT_NON_NEG_KEYS = ("brake_pad_px", "approach_brake_px", "camera_shift_pad_px", "max_dy_px")


def walk_smoothing_settings(job: dict) -> Optional[dict]:
    """Return validated job-scoped walk_smoothing config, or None when absent/disabled."""
    raw = job.get("walk_smoothing")
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("walk_smoothing must be a mapping")
    if not raw.get("enabled", True):
        return None
    cfg = dict(raw)
    for key in _FLOAT_POS_KEYS:
        val = cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val <= 0:
            raise ValueError(f"Invalid positive float walk_smoothing.{key}")
        cfg[key] = float(val)
    for key in _FLOAT_NON_NEG_KEYS:
        val = cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val < 0:
            raise ValueError(f"Invalid non-negative float walk_smoothing.{key}")
        cfg[key] = float(val)
    for key in _INT_NON_NEG_KEYS:
        val = cfg.get(key)
        if type(val) is not int or val < 0:
            raise ValueError(f"Invalid non-negative int walk_smoothing.{key}")
    return cfg


def validate_walk_smoothing_runtime(cfg: dict, grace: float, ledge_cfg: Optional[dict]) -> None:
    """Validate walk_smoothing bounds against runtime grace and ledge hold durations."""
    if not 0 < cfg["max_extend_sec"] < grace:
        raise ValueError("walk_smoothing.max_extend_sec must be < grace")
    if not 0 < cfg["min_hop_margin_sec"] < grace:
        raise ValueError("walk_smoothing.min_hop_margin_sec must be < grace")
    if not 0 < cfg["min_approach_margin_sec"] < grace:
        raise ValueError("walk_smoothing.min_approach_margin_sec must be < grace")
    if ledge_cfg:
        hop_min = min(float(ledge_cfg["up_hold_sec"]), float(ledge_cfg["down_hold_sec"]))
        if cfg["min_hop_margin_sec"] > hop_min:
            raise ValueError("walk_smoothing.min_hop_margin_sec exceeds ledge hop hold")
        if cfg["min_approach_margin_sec"] > float(ledge_cfg["approach_pulse_sec"]):
            raise ValueError("walk_smoothing.min_approach_margin_sec exceeds ledge approach pulse")


def _unwrap_nameplate(plate):
    while plate is not None and not hasattr(plate, "template"):
        plate = getattr(plate, "plate", None)
    return plate


def match_plate_readonly(
    frame: np.ndarray,
    plate,
    anchor: Tuple[int, int],
    motion_cfg,
) -> Tuple[Optional[Tuple[int, int]], float]:
    """Read-only ROI nameplate match matching Nameplate.locate thresholds without mutation."""
    base = _unwrap_nameplate(plate)
    if base is None or getattr(base, "template", None) is None:
        return None, 0.0
    w, h = base.size
    radius = int(motion_cfg.search_px)
    px, py = int(anchor[0]), int(anchor[1])
    l, t = px - w // 2, py - h // 2
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, l - radius), max(0, t - radius)
    x1, y1 = min(fw, l + w + radius), min(fh, t + h + radius)
    if x1 - x0 < w or y1 - y0 < h:
        return None, 0.0
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    glyphs = cv2.inRange(gray, base.glyph_min, 255)
    scores = cv2.matchTemplate(glyphs, base.template, cv2.TM_CCOEFF_NORMED)
    if not np.all(np.isfinite(scores)):
        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    score = float(score)
    scores[max(0, v - h // 2):v + h // 2 + 1, max(0, u - w // 2):u + w // 2 + 1] = -1.0
    if score < motion_cfg.plate_score or score - float(scores.max()) < motion_cfg.plate_margin:
        return None, round(score, 3)
    return (x0 + u + w // 2, y0 + v + h // 2), round(score, 3)


def _conservative_span(row: dict) -> Tuple[int, int]:
    ref = row["platform"]
    lo, hi = int(ref["left"]), int(ref["right"])
    rock = row.get("rock_span")
    if rock and len(rock) == 2:
        lo = max(lo, int(rock[0]))
        hi = min(hi, int(rock[1]))
    return lo, hi


@dataclass(frozen=True)
class MarkedWalk:
    at: float
    side: str


@dataclass(frozen=True)
class MoveAuth:
    frame: Optional[int]
    at: float
    side: str
    reason: str
    pos: Tuple[int, int]
    feet: int
    span: Tuple[int, int]
    facing: Optional[str]
    auth_until: float
    max_until: float
    renew_room: float


@dataclass(frozen=True)
class MoveEvidence:
    at: float
    auth_at: float
    side: str
    valid_until: float
    cons_room: float
    raw_room: float
    pos: Tuple[int, int]
    facing: Optional[str]
    check_ms: float


class MoveLease:
    """Thread-safe handoff for single-frame-verified same-direction lease renewal."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._auth: Optional[MoveAuth | MarkedWalk] = None
        self._evidence: Optional[MoveEvidence] = None
        self._veto_at = float("-inf")
        self._veto_side: Optional[str] = None
        self._executor_ref: Optional[weakref.ReferenceType] = None
        self.last_trace: Optional[dict] = None
        self.paired_jump = None

    def attach_executor(self, executor) -> None:
        with self._lock:
            self._executor_ref = weakref.ref(executor)

    def reset(self) -> None:
        with self._lock:
            self._auth = None
            self._evidence = None
            self.paired_jump = None
            self._veto_at = float("-inf")
            self._veto_side = None
            self.last_trace = None

    def clear_auth(self) -> None:
        with self._lock:
            self._auth = None
            self._evidence = None

    def publish_auth(
        self,
        row: dict,
        *,
        cfg: Optional[dict],
        grace: float,
        margin: float,
        search_buffer: float,
    ) -> None:
        """Record or clear the single full-decision movement anchor on publish()."""
        if not cfg or row.get("supply"):
            self.clear_auth()
            return
        action, reason, side = row.get("action"), row.get("reason"), row.get("side")
        if action in ("left", "right") and action == row.get("marked_walk") == side:
            # Full decisions refresh the key. The fast path only revokes it at
            # a minimap limit, never extrapolates or extends a marked command.
            with self._lock:
                self._auth = MarkedWalk(float(row["time"]), action)
                self._evidence = None
            return
        ref = row.get("platform")
        pos = row.get("position")
        cam_view = (row.get("camera") or {}).get("view")
        if (
            action not in ("left", "right")
            or side != action
            or reason not in SMOOTH_MOVE_REASONS
            or row.get("supply")
            or row.get("travel")
            or row.get("phase") != "combat"
            or row.get("head_only")
            or row.get("camera_rebuilding")
            or not ref
            or not pos
            or cam_view not in ("stable", "shift")
        ):
            self.clear_auth()
            return
        lo, hi = _conservative_span(row)
        x = int(ref["x"])
        if not lo < x < hi:
            self.clear_auth()
            return
        room = (hi - x) if action == "right" else (x - lo)
        if room <= margin:
            self.clear_auth()
            return
        at = float(row["time"])
        auth_until = at + grace
        max_until = min(float(row.get("valid_until", float("inf"))), auth_until + cfg["max_extend_sec"])
        renew_room = (
            max(float(search_buffer) + cfg["brake_pad_px"], margin + cfg["camera_shift_pad_px"])
            if reason in _PATROL_SMOOTH_REASONS
            else margin + cfg["approach_brake_px"]
        )
        with self._lock:
            self._auth = MoveAuth(
                frame=row.get("frame"),
                at=at,
                side=action,
                reason=reason,
                pos=(int(pos[0]), int(pos[1])),
                feet=int(ref["feet"]),
                span=(lo, hi),
                facing=row.get("facing"),
                auth_until=auth_until,
                max_until=max_until,
                renew_room=renew_room,
            )
            self._evidence = None

    def fresh_evidence(self, auth_at: float, side: str, now: float) -> Optional[MoveEvidence]:
        with self._lock:
            ev = self._evidence
            if (
                ev is None
                or ev.auth_at != auth_at
                or ev.side != side
                or (ev.at <= self._veto_at and ev.side == self._veto_side)
                or not (now < ev.valid_until)
            ):
                return None
            return ev

    def is_vetoed(self, at: float, side: str) -> bool:
        with self._lock:
            return at < self._veto_at and side == self._veto_side

    def consume_trace(self) -> Optional[dict]:
        with self._lock:
            trace, self.last_trace = self.last_trace, None
            return trace

    def verify_and_renew(self, pipe, frame, at: Optional[float], clock: Callable[[], float] = monotonic) -> Optional[str]:
        """Verify fresh tracking evidence before detect() completes; never mutate scene state."""
        cfg = pipe.cfg.get("walk_smoothing")
        if not cfg or at is None:
            return None
        with self._lock:
            auth = self._auth
            ex = self._executor_ref() if self._executor_ref is not None else None
        if auth is None:
            return None

        def veto(
            reason: str,
            *,
            evidence: str = "hard_veto",
            source: str = "verify",
            detail: Optional[str] = None,
            minimap: Optional[dict] = None,
        ) -> str:
            with self._lock:
                if at >= self._veto_at:
                    self._veto_at = at
                    self._veto_side = auth.side
                self._auth = None
                self._evidence = None
                trace = dict(
                    status="veto",
                    reason=reason,
                    evidence=evidence,
                    source=source,
                    hard_veto=True,
                    at=at,
                    auth_at=auth.at,
                    side=auth.side,
                )
                if detail is not None:
                    trace["detail"] = detail
                if minimap is not None:
                    trace["minimap"] = minimap
                self.last_trace = trace
            logger.debug(
                "move_lease veto reason=%s evidence=%s source=%s detail=%s side=%s",
                reason, evidence, source, detail, auth.side,
            )
            if ex is not None:
                ex.release_move(reason)
            return reason

        if (
            pipe.stop_reason
            or pipe.warning.waiting
            or pipe.scene.pending_since is not None
            or getattr(pipe, "rebuilding", False)
            or pipe.route is None
            or pipe.route.phase != "combat"
            or getattr(pipe.scene.plate, "head_only", False)
        ):
            return veto("safety_state", source="guard")
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
            return veto("bad_frame", source="frame")
        if at <= auth.at:
            return None
        if at - auth.at > pipe.tracker.max_gap_sec:
            return veto("gap", source="timing")

        t0 = clock()
        grace = float(pipe.policy.cfg.grace)
        if not (0 <= t0 - at < grace):
            return veto("stale_frame", source="timing")

        pb = getattr(pipe, "patrol_bounds", None)
        pb_active = (
            pb is not None
            and getattr(pipe, "floor_strategy", None) in ("same", "paired")
            and callable(getattr(pb, "assess_minimap", None))
        )
        mm = None
        allow = getattr(pipe, "patrol_lease_allowed", None)
        if pb_active:
            mm = (pb.verify_lease(pipe, frame, auth.side, at)
                  if getattr(pipe, "paired", None) is not None else pb.assess_minimap(frame, auth.side))
            if not mm.allows(auth.side):
                return veto(
                    "patrol_limit",
                    evidence=mm.evidence if mm.evidence == "missing" else "hard_veto",
                    source="minimap",
                    detail=mm.reason,
                    minimap=mm.to_log(),
                )
        if allow is not None and (not pb_active or allow != pb.allow_lease):
            if not allow(frame, auth.side):
                return veto("patrol_limit", source="patrol_lease_allowed", detail="lease_denied")

        if isinstance(auth, MarkedWalk):
            if mm is None or not mm.xy or not pb.platform_left <= mm.xy[0] <= pb.platform_right:
                return veto("patrol_limit", source="minimap")
            return "marked_hold"
        pos, _ = match_plate_readonly(frame, pipe.scene.plate, auth.pos, pipe.motion)
        if pos is None:
            if mm is not None and pb.recovery_enabled and mm.in_safe_zone(auth.side):
                with self._lock:
                    if self._auth is not auth:
                        return None
                    self._evidence = None
                    self.last_trace = dict(
                        status="hold_only",
                        reason="lost_plate",
                        evidence="missing",
                        source="minimap_safe",
                        detail=mm.reason,
                        hard_veto=False,
                        at=at,
                        auth_at=auth.at,
                        side=auth.side,
                        minimap=mm.to_log(),
                    )
                logger.debug(
                    "move_lease hold_only reason=lost_plate evidence=missing source=minimap_safe "
                    "side=%s detail=%s xy=%s",
                    auth.side, mm.reason, mm.xy,
                )
                return "lost_plate_hold"
            return veto(
                "lost_plate",
                evidence="missing",
                source="minimap_not_safe" if mm is not None else "nameplate_required",
                detail=mm.reason if mm is not None else "no_patrol_bounds",
                minimap=mm.to_log() if mm is not None else None,
            )
        dx = pos[0] - auth.pos[0]
        feet = pos[1] - int(pipe.scene.support.cfg.plate_offset)
        dy = feet - auth.feet
        if abs(dx) > pipe.motion.max_step_px:
            return veto("jump_dx", source="nameplate")
        if abs(dy) > cfg["max_dy_px"]:
            return veto("jump_dy", source="nameplate")

        facing = pipe.pose.read(frame, pos)
        if facing == "back":
            return veto("facing_back", source="pose")
        if facing in ("left", "right") and facing != auth.side and auth.facing == auth.side:
            return veto("facing_reversal", source="pose")

        support = pipe.scene.support
        span = support.span(frame, pos[0], feet)
        span_source = "support"
        sign = 1 if auth.side == "right" else -1
        auth_room = (auth.span[1] - auth.pos[0]) if sign > 0 else (auth.pos[0] - auth.span[0])
        screen_toward = max(0, dx * sign)
        auth_cons = auth_room - screen_toward - cfg["camera_shift_pad_px"]
        margin = pipe.policy.cfg.margin

        def rooms(cur):
            raw = (cur[1] - pos[0]) if sign > 0 else (pos[0] - cur[0])
            return raw, min(raw, auth_cons)

        if span is None or not (span[0] < pos[0] < span[1]):
            raw_room = cons_room = None
        else:
            raw_room, cons_room = rooms(span)

        # Flat span() intentionally excludes inclines; re-check using shared read-only ramp evidence.
        if (
            isinstance(support, RampSupport)
            and (span is None or raw_room is None or raw_room <= margin or cons_room <= auth.renew_room)
        ):
            offset = getattr(pipe.scene, "offset", (0, 0))
            ramp = support.ramp_span(frame, pos[0], feet, offset)
            if ramp is not None and ramp[0] < pos[0] < ramp[1]:
                span = ramp
                raw_room, cons_room = rooms(ramp)
                span_source = "support_ramp"

        if span is None or raw_room is None:
            return veto("lost_support", source=span_source)
        if raw_room <= margin or cons_room <= margin:
            return veto("track_edge", source=span_source)

        now = clock()
        if not (0 <= now - at < grace):
            return veto("stale_frame", source="timing")
        if cons_room <= auth.renew_room:
            with self._lock:
                self.last_trace = dict(
                    status="hold_only", reason="track_margin", evidence="direct",
                    source="ramp_margin" if span_source == "support_ramp" else "support_margin",
                    hard_veto=False, at=at, auth_at=auth.at,
                    side=auth.side, cons_room=cons_room, raw_room=raw_room,
                )
            return "track_margin"

        new_until = min(at + grace, auth.max_until, pipe.route.deadline)
        if new_until <= now:
            return veto("stale_frame", source="timing")
        ev = MoveEvidence(
            at=at,
            auth_at=auth.at,
            side=auth.side,
            valid_until=new_until,
            cons_room=float(cons_room),
            raw_room=float(raw_room),
            pos=pos,
            facing=facing,
            check_ms=round((now - t0) * 1000, 2),
        )
        with self._lock:
            # Guard against a concurrent clear_auth/veto while checking the frame.
            if self._auth is not auth or (at <= self._veto_at and auth.side == self._veto_side):
                return None
            self._evidence = ev
            trace = dict(
                status="renewed", evidence="direct",
                source="nameplate_and_ramp" if span_source == "support_ramp" else "nameplate_and_support",
                at=at, auth_at=auth.at, side=ev.side,
                until=ev.valid_until, cons_room=ev.cons_room, raw_room=ev.raw_room,
                check_ms=ev.check_ms,
            )
            if mm is not None:
                trace["minimap"] = mm.to_log()
            self.last_trace = trace
        if ex is not None:
            ex.renew_move_lease(ev)
        return "renewed"


@dataclass
class PendingLedgeHop:
    token: int
    captured: float
    valid_until: float
    deadline: float
    kind: str
    side: str
    dest: int
    confirmed: bool = False


@dataclass
class PendingLedgeApproach:
    token: int
    captured: float
    valid_until: float
    deadline: float
    kind: str
    side: str
    dest: int
    sig: Optional[Tuple[str, str, int, int]] = None
    distance: Optional[int] = None
    need_turn: bool = False


class LedgeFeedback:
    """Track unique-token executor feedback for ledge hops and ledge_approach pulses."""

    _MAX_PENDING_APPROACHES = 16

    def __init__(self, events) -> None:
        self.events = events
        self._seq = 0
        self.pending: Optional[PendingLedgeHop] = None
        self.pending_approaches: dict[int, PendingLedgeApproach] = {}

    @property
    def pending_approach(self) -> Optional[PendingLedgeApproach]:
        if not self.pending_approaches:
            return None
        return next(reversed(self.pending_approaches.values()))

    def clear_approaches(self) -> None:
        self.pending_approaches.clear()

    def reset(self) -> None:
        self.pending = None
        self.pending_approaches.clear()
        if self.events is None:
            return
        while True:
            try:
                self.events.get_nowait()
            except Empty:
                break

    def register(self, row: dict, captured: float, route_deadline: float, grace: float) -> None:
        reason = row.get("reason")
        if reason in LEDGE_HOP_REASONS:
            self.register_hop(row, captured, route_deadline, grace)
        elif reason == "ledge_approach":
            self.register_approach(row, captured, route_deadline, grace)

    def register_hop(self, row: dict, captured: float, route_deadline: float, grace: float) -> None:
        if self.events is None or row.get("reason") not in LEDGE_HOP_REASONS:
            return
        self.pending_approaches.clear()
        self._seq += 1
        token = self._seq
        valid_until = float(row.get("valid_until", captured + grace))
        row["ledge_token"] = token
        self.pending = PendingLedgeHop(
            token=token,
            captured=captured,
            valid_until=valid_until,
            deadline=min(route_deadline, valid_until + grace),
            kind=row["ledge_kind"],
            side=row["side"],
            dest=int(row["ledge_dest"]),
            confirmed=False,
        )

    def register_approach(self, row: dict, captured: float, route_deadline: float, grace: float) -> None:
        if self.events is None or row.get("reason") != "ledge_approach":
            return
        for tok, item in list(self.pending_approaches.items()):
            if captured >= item.deadline:
                self.pending_approaches.pop(tok, None)
        while len(self.pending_approaches) >= self._MAX_PENDING_APPROACHES:
            oldest = next(iter(self.pending_approaches))
            self.pending_approaches.pop(oldest, None)
        self._seq += 1
        token = self._seq
        valid_until = float(row.get("valid_until", captured + grace))
        raw_sig = row.get("ledge_sig")
        sig = (str(raw_sig[0]), str(raw_sig[1]), int(raw_sig[2]), int(raw_sig[3])) if raw_sig is not None else None
        raw_dist = row.get("ledge_distance")
        row["ledge_token"] = token
        self.pending_approaches[token] = PendingLedgeApproach(
            token=token,
            captured=captured,
            valid_until=valid_until,
            deadline=min(route_deadline, valid_until + grace),
            kind=row["ledge_kind"],
            side=row["side"],
            dest=int(row["ledge_dest"]),
            sig=sig,
            distance=int(raw_dist) if raw_dist is not None else None,
            need_turn=bool(row.get("ledge_need_turn", False)),
        )

    def _rollback(self, route, row: dict, reason: str) -> None:
        ledge = route.ledge
        if ledge is not None:
            ledge.reset_active()
            ledge.attempts = max(0, ledge.attempts - 1)
            row["ledge_stats"] = ledge.stats()
        route.phase = "combat"
        row["ledge_unexecuted"] = reason
        self.pending = None

    def drain(self, route, row: dict, at: float) -> bool:
        """Process executor feedback. Returns True if caller should stay in await_ledge_confirm."""
        if self.events is None:
            return False
        ledge = route.ledge
        drained_approaches = []
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            kind = event[0]
            token = event[1]
            if self.pending is not None and self.pending.token == token:
                if kind == "sent":
                    sent_at, hold_sec = event[2], event[3]
                    release_at = event[4] if len(event) >= 5 and event[4] is not None else sent_at + hold_sec
                    action_kind = event[5] if len(event) >= 6 else "ledge_hop"
                    if action_kind not in (None, "ledge_hop"):
                        continue
                    self.pending.confirmed = True
                    if ledge is not None:
                        ledge.hop_sent_at = sent_at
                        ledge.hop_until = min(route.deadline, sent_at + float(ledge.cfg["hop_timeout_sec"]))
                    row["ledge_confirmed_hold_ms"] = round(hold_sec * 1000, 1)
                    row["ledge_confirmed_press_at"] = sent_at
                    row["ledge_confirmed_release_at"] = release_at
                elif kind == "aborted":
                    reason = event[2]
                    action_kind = event[4] if len(event) >= 5 else "ledge_hop"
                    if action_kind not in (None, "ledge_hop"):
                        continue
                    meta = event[5] if len(event) >= 6 and isinstance(event[5], dict) else None
                    if meta:
                        for src_k, dst_k in (
                            ("check_at", "ledge_reject_check_at"),
                            ("rem_ms", "ledge_reject_rem_ms"),
                            ("need_ms", "ledge_reject_need_ms"),
                        ):
                            if meta.get(src_k) is not None:
                                row[dst_k] = meta[src_k]
                    if drained_approaches:
                        row["ledge_approach_feedback"] = drained_approaches
                    self._rollback(route, row, reason)
                    return False
                continue

            item = self.pending_approaches.get(token)
            if item is None:
                continue
            if kind == "sent":
                sent_at, hold_sec = event[2], event[3]
                release_at = event[4] if len(event) >= 5 and event[4] is not None else sent_at + hold_sec
                action_kind = event[5] if len(event) >= 6 else "ledge_approach"
                if action_kind not in (None, "ledge_approach"):
                    continue
                self.pending_approaches.pop(token, None)
                meta = event[6] if len(event) >= 7 and isinstance(event[6], dict) else {}
                applied = (
                    ledge.record_approach_feedback(item, "sent", None, sent_at, release_at, hold_sec)
                    if ledge is not None else False
                )
                drained_approaches.append(dict(
                    token=token,
                    status="sent",
                    reason=None,
                    press_at=sent_at,
                    release_at=release_at,
                    hold_ms=round(max(0.0, float(hold_sec)) * 1000, 1),
                    check_at=meta.get("check_at"),
                    rem_ms=meta.get("rem_ms"),
                    need_ms=meta.get("need_ms"),
                    applied=applied,
                ))
            elif kind == "aborted":
                reason, event_at = event[2], event[3]
                action_kind = event[4] if len(event) >= 5 else "ledge_approach"
                if action_kind not in (None, "ledge_approach"):
                    continue
                self.pending_approaches.pop(token, None)
                meta = event[5] if len(event) >= 6 and isinstance(event[5], dict) else {}
                hold_ms = meta.get("hold_ms")
                hold_sec = (float(hold_ms) / 1000.0) if hold_ms is not None else 0.0
                applied = (
                    ledge.record_approach_feedback(
                        item, "aborted", reason, event_at, meta.get("release_at"), hold_sec
                    )
                    if ledge is not None else False
                )
                drained_approaches.append(dict(
                    token=token,
                    status="aborted",
                    reason=reason,
                    press_at=meta.get("press_at"),
                    release_at=meta.get("release_at"),
                    hold_ms=hold_ms,
                    check_at=meta.get("check_at"),
                    rem_ms=meta.get("rem_ms"),
                    need_ms=meta.get("need_ms"),
                    applied=applied,
                ))

        for tok, item in list(self.pending_approaches.items()):
            if at >= item.deadline:
                self.pending_approaches.pop(tok, None)
                applied = (
                    ledge.record_approach_feedback(item, "aborted", "feedback_timeout", at, None, 0.0)
                    if ledge is not None else False
                )
                drained_approaches.append(dict(
                    token=tok,
                    status="aborted",
                    reason="feedback_timeout",
                    press_at=None,
                    release_at=None,
                    hold_ms=None,
                    check_at=None,
                    rem_ms=None,
                    need_ms=None,
                    applied=applied,
                ))
        if drained_approaches:
            row["ledge_approach_feedback"] = drained_approaches

        if self.pending is None:
            return False
        if self.pending.confirmed:
            if route.phase != "ledge":
                self.pending = None
            return False
        if at >= self.pending.deadline:
            self._rollback(route, row, "feedback_timeout")
            return False
        row.update(
            command("pause", "await_ledge_confirm"),
            travel=True,
            phase="ledge",
            valid_until=self.pending.valid_until,
            ledge_token=self.pending.token,
            ledge_kind=self.pending.kind,
            ledge_dest=self.pending.dest,
        )
        return True
