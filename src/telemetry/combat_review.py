"""Bounded, read-only review of actual attacks and independently measured bars.

No detection, commands or decisions originate here. A lower bar is an observation
on the same track after a key press. It cannot identify the source of damage.
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass, replace
import os
from pathlib import Path
from threading import Lock

from .schema import number
from .intent import recorded_intent


_JOIN_FRAMES = 32
_MAX_TRACKS = 32
_MAX_CAPACITY = 4096
_MAX_ID = 2**53 - 1
_BAR_FIELDS = ("bar_feedback_sec", "bar_drop_min", "bar_radius_px", "bar_floor_slop_px", "bar_lost_sec")
_OUTCOMES = ("hp_drop", "action_only", "occluded", "ambiguous", "pending")
_COUNTS = ("planned", "sent", *_OUTCOMES, "omitted")
_REASONS = {
    "hp_drop": ("measured_drop",),
    "pending": ("awaiting_feedback",),
    "action_only": ("unsupported_profile", "unknown_time", "no_baseline", "no_followup",
                    "no_post_bar", "no_measured_drop"),
    "occluded": ("track_unseen", "track_lost"),
    "ambiguous": ("unpaired_receipt", "clock_conflict", "stale_baseline", "tracker_reset",
                  "camera_uncertain", "no_tracking", "missing_target", "target_conflict",
                  "crowded_target", "concurrent_press", "earlier_change"),
}


def _id(n):
    return n if type(n) is int and 0 < n <= _MAX_ID else None


def _species(value):
    # Transient equality check only. Never retain or export source text.
    return hash(value) if type(value) is str and 0 < len(value) <= 128 else None


@dataclass(frozen=True)
class _Limits:
    horizon: float
    drop: float
    radius: float
    slop: float
    baseline_age: float

    @classmethod
    def parse(cls, profile, config):
        if (profile not in ("mscw_classic", "classic_cn") or not isinstance(config, dict)
                or config.get("profile", profile) != profile
                or config.get("enabled", True) is not True):
            return None
        values = [number(config.get(k)) for k in _BAR_FIELDS]
        if any(v is None or v <= 0 for v in values) or values[1] >= 1:
            return None
        return cls(*values)


@dataclass(frozen=True)
class _Track:
    seen: bool
    species: int | None
    x: float
    feet: float


@dataclass(frozen=True)
class _Decision:
    time: float | None
    intent: str
    target: int | None
    tracks: dict[int, _Track]
    hp: float | None = None
    issue: str | None = None


def _decision(row):
    intent = row.get("action")
    intent = intent if intent in ("attack", "wait") else "other"
    at = number(row.get("time"))
    info = row.get("inference")
    if not isinstance(info, dict):
        return _Decision(at, intent, None, {}, issue="no_tracking")
    target = _id(info.get("target_track_id"))
    if info.get("gap_reset") or info.get("reset_reason"):
        return _Decision(at, intent, target, {}, issue="tracker_reset")
    view = info.get("camera_view")
    if view not in ("stable", "shift") or info.get("camera_compensated") is not True:
        return _Decision(at, intent, target, {}, issue="camera_uncertain")
    source = info.get("tracks")
    if not isinstance(source, (list, tuple)) or len(source) > _MAX_TRACKS:
        return _Decision(at, intent, target, {}, issue="no_tracking")
    tracks = {}
    for item in source:
        if not isinstance(item, dict):
            return _Decision(at, intent, target, {}, issue="no_tracking")
        key = _id(item.get("id"))
        pos = item.get("pos")
        x = number(pos[0], low=-1e6) if isinstance(pos, (list, tuple)) and len(pos) == 2 else None
        feet = number(item.get("feet"), low=-1e6)
        if key is None or key in tracks or x is None or feet is None:
            return _Decision(at, intent, target, {}, issue="target_conflict")
        seen = item.get("observed") is True and number(item.get("age")) == 0
        tracks[key] = _Track(seen, _species(item.get("species")), x, feet)
    selected = tracks.get(target)
    hp = None
    if selected and selected.seen:
        for value in (info.get("target_species"), row.get("target_species")):
            if value and _species(value) != selected.species:
                return _Decision(at, intent, target, {}, issue="target_conflict")
        pos = info.get("target_pos")
        if pos is not None and (not isinstance(pos, (list, tuple)) or len(pos) != 2
                                or number(pos[0], low=-1e6) != selected.x):
            return _Decision(at, intent, target, {}, issue="target_conflict")
        if any(row.get(k) is not None and info.get(k) is not None and row[k] != info[k]
               for k in ("target_dx", "target_dy")):
            return _Decision(at, intent, target, {}, issue="target_conflict")
        # LocalBattle fills missing HP with an estimate in some branches.
        # Only the explicit measurement flag can attest to an assigned bar.
        if (info.get("target_hp_measured") is True and info.get("evidence") == "direct"
                and _id(info.get("bars_seen")) is not None):
            # find_bars requires visible filled and unfilled pixels.
            value = number(info.get("target_hp"), high=1)
            hp = value if value is not None and 0 < value < 1 else None
    return _Decision(at, intent, target, tracks, hp)


@dataclass(frozen=True)
class _Press:
    time: float | None


def _receipt(row):
    sent = row.get("sent")
    if (type(sent) is not str or not sent or sent.startswith("dry_") or row.get("attack_pressed") is False
            or sent in ("discarded", "superseded", "supply_discarded", "potion_hp", "potion_mp")):
        return None
    if row.get("attack_press_time") is not None:
        stamp = number(row["attack_press_time"])
        if sent != "attack" and stamp is None:
            return None
    elif sent == "attack":
        # Never use the earlier jump key as an attack timestamp.
        plain = row.get("jump_press_time") is None and row.get("pressed_action", "attack") == "attack"
        stamp = number(row.get("press_time")) if plain else None
    else:
        return None
    if stamp is not None and (
            "execute_at" in row and number(row.get("execute_at"), high=stamp) is None
            or "execute_done" in row and number(row.get("execute_done"), low=stamp) is None):
        stamp = None
    return _Press(stamp)


@dataclass
class _Shot:
    frame: int
    intent: str
    track: int | None
    press: float | None
    species: int | None = None
    before: float | None = None
    after: float | None = None
    evidence_frame: int | None = None
    elapsed_ms: float | None = None
    followed: bool = False

    def entry(self, status, reason):
        entry = dict(frame=self.frame, intent=self.intent, status=status, reason=reason)
        for key, value in (("track_id", self.track), ("hp_before", self.before), ("hp_after", self.after),
                           ("evidence_frame", self.evidence_frame), ("elapsed_ms", self.elapsed_ms)):
            if value is not None:
                entry[key] = value
        return entry


def _target(decision, track, limits):
    if decision.issue:
        return "ambiguous", decision.issue
    if track is None:
        return "ambiguous", "missing_target"
    target = decision.tracks.get(track)
    if not target:
        return "occluded", "track_lost"
    if not target.seen:
        return "occluded", "track_unseen"
    if target.species is None:
        return "ambiguous", "target_conflict"
    # A bar can be assigned to more than one candidate if their search
    # rectangles overlap. The nearest-neighbour tie break is not proof.
    if any(k != track and abs(t.x-target.x) <= 2 * limits.radius
           and abs(t.feet-target.feet) <= 2 * limits.slop for k, t in decision.tracks.items()):
        return "ambiguous", "crowded_target"
    return None


class _State:
    def __init__(self, limits, capacity):
        self.limits = limits
        self.counts = dict.fromkeys(_COUNTS, 0)
        self.recent = deque(maxlen=capacity)
        self.shot = self.last_time = self.last_press = None

    def clone(self):
        other = copy(self)
        other.counts = self.counts.copy()
        other.recent = self.recent.copy()
        other.shot = copy(self.shot)
        return other

    def _close(self, status, reason):
        self.counts[status] += 1
        self.recent.append(self.shot.entry(status, reason))
        self.shot = None

    def settle(self):
        shot = self.shot
        if shot:
            reason = ("no_baseline" if shot.before is None else "no_followup" if not shot.followed
                      else "no_post_bar" if shot.after is None else "no_measured_drop")
            self._close("action_only", reason)

    def _follow(self, frame, decision):
        shot, limits = self.shot, self.limits
        if decision is None:
            return self._close("ambiguous", "unpaired_receipt")
        if decision.time is None or decision.time <= self.last_time:
            return self._close("ambiguous", "clock_conflict")
        elapsed = round(decision.time - shot.press, 9)
        if elapsed > limits.horizon:
            return self.settle()
        problem = _target(decision, shot.track, limits)
        if not problem and decision.tracks[shot.track].species != shot.species:
            problem = ("ambiguous", "target_conflict")
        if problem:
            if elapsed > 0:
                shot.after, shot.evidence_frame, shot.elapsed_ms = None, frame, round(elapsed*1000, 3)
            return self._close(*problem)
        hp = decision.hp if decision.target == shot.track else None
        if elapsed <= 0:
            if hp is not None and shot.before is not None and abs(hp-shot.before) > limits.drop:
                self._close("ambiguous", "earlier_change")
            return
        shot.followed = True
        if hp is None:
            return
        shot.after, shot.evidence_frame, shot.elapsed_ms = hp, frame, round(elapsed*1000, 3)
        if shot.before is None:
            return
        # Same jitter guard as LocalBattle's measured damage samples.
        drop = round(shot.before - hp, 6)
        if drop > 2 * limits.drop:
            self._close("hp_drop", "measured_drop")
        elif drop < -2 * limits.drop:
            self._close("ambiguous", "target_conflict")

    def frame(self, frame, decision, receipt):
        if self.shot:
            self._follow(frame, decision)
        at = decision.time if decision else None
        conflict = at is None or self.last_time is not None and at <= self.last_time
        if not conflict:
            self.last_time = at
        if decision and decision.intent == "attack":
            self.counts["planned"] += 1
        if receipt is None:
            return
        if self.shot:
            self._close("ambiguous", "concurrent_press")
        self.counts["sent"] += 1
        press, previous = receipt.time, self.last_press
        self.last_press = press
        shot = self.shot = _Shot(frame, decision.intent if decision else "unknown",
                                 decision.target if decision else None, press)
        if not self.limits:
            return self._close("action_only", "unsupported_profile")
        if decision is None:
            return self._close("ambiguous", "unpaired_receipt")
        if press is None:
            return self._close("action_only", "unknown_time")
        if conflict or press < at:
            return self._close("ambiguous", "clock_conflict")
        if round(press - at, 9) > self.limits.baseline_age:
            return self._close("ambiguous", "stale_baseline")
        if previous is not None and round(press - previous, 9) <= self.limits.horizon:
            return self._close("ambiguous", "concurrent_press")
        if decision.intent == "other":
            return self._close("ambiguous", "unpaired_receipt")
        if problem := _target(decision, shot.track, self.limits):
            return self._close(*problem)
        shot.species = decision.tracks[shot.track].species
        shot.before = decision.hp

    def snapshot(self):
        entries = self.recent.copy()
        if self.shot:
            entries.append(self.shot.entry("pending", "awaiting_feedback"))
        summary = dict(self.counts, pending=int(self.shot is not None),
                       omitted=self.counts["sent"]-len(entries))
        return {"summary": summary, "attacks": [dict(e) for e in entries]}


def _defaults(profile):
    if profile == "classic_cn":
        from src.core.config import config
        return _resolved(config.profile_data(profile))[1]
    if profile != "mscw_classic":
        return None
    import yaml

    path = Path(__file__).resolve().parents[2] / "config" / "profiles" / profile / "loadouts.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf8"))
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if isinstance(data, dict) and data.get("profile") == profile:
        return data.get("battle_evidence")
    return None


def _resolved(profile):
    name = profile.get("profile_name")
    if name == "classic_cn" and profile.get("game_version") == name:
        return name, profile.get("classic_combat", {}).get("battle_evidence")
    loadout = profile.get("loadout")
    job = loadout.get("job") if isinstance(loadout, dict) else None
    config = job.get("local_battle") if isinstance(job, dict) else None
    # A Modern layout only replaces the bindings. Require the resolved MSCW
    # job (not a free-standing set of thresholds from another selection).
    layout = profile.get("keyboard_layout")
    same_hud = (layout == "modern" and name == "mscw_classic" and isinstance(job, dict)
                and job.get("profile") == name and profile.get("game_version") == "mscw")
    if ((layout != "classic" and not same_hud) or profile.get("game_version", "mscw") != "mscw"
            or isinstance(job, dict) and job.get("profile", name) != name):
        config = None
    return name, config


def journal_limits(profile):
    """Freeze only the five effective thresholds, including explicit disabled state."""
    name, config = _resolved(profile)
    if _Limits.parse(name, config) is None:
        return {"enabled": False}
    result = dict(enabled=True, profile=name, **{k: config[k] for k in _BAR_FIELDS})
    if profile.get("keyboard_layout") == "modern":
        result["keyboard_layout"] = "modern"
    return result


class CombatReview:
    """One instance per run segment. All four public operations are thread-safe.

    Coalesce decision and execution notifications by frame, in either order.
    Only the bounded scalar projection reaches the lock. File access is confined
    to construction by profile ID and to the standalone journal reader.
    """

    def __init__(self, profile: str, *, execute: bool, config: dict | None, capacity: int = 256):
        if type(capacity) is not int or not 0 <= capacity <= _MAX_CAPACITY:
            raise ValueError("Invalid combat review capacity")
        self._lock = Lock()
        self._profile = profile
        self._execute = execute is True
        self._state = _State(_Limits.parse(profile, config), capacity)
        self._tail = {}
        self._committed = 0
        self._closed = False

    @classmethod
    def from_profile(cls, profile: str | dict, *, execute: bool, capacity: int = 256):
        """Use a resolved run profile, or load only the named profile's bar limits."""
        if isinstance(profile, dict):
            name, config = _resolved(profile)
        else:
            name, config = profile, _defaults(profile)
        return cls(name, execute=execute, config=config, capacity=capacity)

    def _commit(self):
        self._committed = min(self._tail)
        self._state.frame(self._committed, *self._tail.pop(self._committed))

    def _accept(self, frame, decision, receipt):
        with self._lock:
            if self._closed or frame <= self._committed:
                return
            prev, sent = self._tail.get(frame, (None, None))
            if prev and decision and prev != decision:
                prev = replace(prev, issue="target_conflict", hp=None)
            if sent and receipt and sent != receipt:
                sent = _Press(None)
            # A replayed, finalized row can also arrive as a decision. Only
            # explicit execution packets attest to a live press.
            self._tail[frame] = (prev or decision, sent or receipt)
            if len(self._tail) > _JOIN_FRAMES:
                self._commit()

    def _intent(self, row):
        info = row.get("inference")
        if isinstance(info, dict) and (info.get("profile", "mscw_classic") != self._profile):
            return _decision(dict(row, inference=None))
        return _decision(row)

    def accept(self, kind: str, row: dict):
        """Feed original producer packets, not the public telemetry projection."""
        if not isinstance(row, dict) or (frame := _id(row.get("frame"))) is None:
            return
        if kind == "decision":
            self._accept(frame, self._intent(row), None)
        elif kind == "execution" and self._execute and (receipt := _receipt(row)):
            self._accept(frame, None, receipt)

    def add(self, row: dict):
        """Feed one finalized journal row containing both intent and receipt."""
        if isinstance(row, dict) and (frame := _id(row.get("frame"))) is not None:
            self._accept(frame, self._intent(recorded_intent(row)), _receipt(row) if self._execute else None)

    def snapshot(self):
        """Return a detached provisional view without committing late receipts."""
        with self._lock:
            state, tail = self._state.clone(), self._tail.copy()
        for frame in sorted(tail):
            state.frame(frame, *tail[frame])
        return state.snapshot()

    def finish(self):
        """Freeze the review after producers stop. An incomplete window stays unknown."""
        with self._lock:
            self._closed = True
            while self._tail:
                self._commit()
            self._state.settle()
        return self._state.snapshot()


def review_combat(rows, *, profile, execute, config, capacity=256):
    review = CombatReview(profile, execute=execute, config=config, capacity=capacity)
    for row in rows:
        review.add(row)
    return review.finish()


def _location(source, directory):
    # Check the spelling before stat/resolve, including mixed-slash UNC paths.
    raw = os.fspath(directory)
    if (type(raw) is not str or not raw or raw.replace("\\", "/").startswith("//")
            or "://" in raw or "\0" in raw or ":" in raw[2:]):
        raise ValueError("Invalid local recording path")
    path = Path(raw)
    name = path.name if path.name in ("trial.json", "trial.jsonl") else None
    root = source._folder(path.parent if name else path)
    if root is None:
        raise ValueError("Invalid local recording folder")
    return root, name


def _files(source, root, log):
    """Preflight every member before reading any journal data."""
    classic = log is None
    parts = [{"file": "trial.jsonl"}] if classic else log.get("row_shards", [])
    if not isinstance(parts, list) or len(parts) > source._MAX_SHARDS:
        raise ValueError("Invalid journal table")
    if parts and not classic and not source._regular(root / "rows", directory=True):
        raise ValueError("Invalid journal directory")
    known = set()
    total = declared = 0
    for part in parts:
        name = part.get("file") if isinstance(part, dict) else None
        if (type(name) is not str or name in known or not classic and not source._SHARD.fullmatch(name)
                or not source._regular(root / name)):
            raise ValueError("Invalid journal member")
        known.add(name)
        count = part.get("count", 0)
        if type(count) is not int or count < 0:
            raise ValueError("Invalid journal count")
        declared += count
        total += (root / name).stat().st_size
        if total > source._MAX_JOURNAL or declared > source._MAX_FRAMES:
            raise ValueError("Recording exceeds journal budget")
    return parts


def _stream(source, root, log):
    """Same local file and object budgets as ReviewSource. Fail on truncation."""
    inline = [] if log is None else log.get("rows", [])
    if not isinstance(inline, list) or len(inline) > source._MAX_FRAMES:
        raise ValueError("Invalid inline journal")
    remaining, lines = source._MAX_JOURNAL, source._MAX_LINES
    total = 0
    for part in _files(source, root, log):
        path = root / part["file"]
        if source._folder(path.parent) is None or not source._regular(path):
            raise ValueError("Recording path changed")
        first = last = None
        count = 0
        with path.open("rb") as stream:
            while True:
                limit = min(remaining, source._MAX_LINE)
                raw = stream.readline(limit+1)
                if not raw:
                    break
                if len(raw) > limit or not lines:
                    raise ValueError("Recording exceeds journal budget")
                remaining -= len(raw)
                lines -= 1
                if raw.isspace():
                    continue
                row = source._object(raw)
                last = row.get("frame")
                if not count:
                    first = last
                count += 1
                yield source._classic(row) if log is None else row
        if (count != part.get("count", count) or first != part.get("first_frame", first)
                or last != part.get("last_frame", last)):
            raise ValueError("Inconsistent journal shard")
        total += count
    if log and "row_shards" in log and log.get("row_count", total) != total:
        raise ValueError("Inconsistent journal count")
    yield from inline


def _header(source, root, name):
    manifest = root / "trial.json"
    if name == "trial.json" or name is None and os.path.lexists(manifest):
        log = source._object(source._bounded(manifest, source._MAX_MANIFEST))
        stats = log.get("stats", {})
        if not isinstance(stats, dict):
            raise ValueError("Invalid journal metadata")
        from src.core.game_profiles import calibration_id, layout_for
        profile = log.get("profile")
        if (isinstance(profile, str) and layout_for(profile) in ("classic", "modern")
                and layout_for(profile) == log.get("keyboard_layout", "classic")
                and log.get("game_version", "mscw") == "mscw"):
            profile = calibration_id(profile)
        else:
            profile = None
        execute = stats.get("mode") == "execute" and log.get("execute", True) is True
        return log, stats, profile, execute
    summary = root / "summary.json"
    stats = source._object(source._bounded(summary, source._MAX_MANIFEST)) if os.path.lexists(summary) else {}
    if stats.get("profile", "classic_cn") != "classic_cn":
        raise ValueError("Wrong classic profile")
    return None, stats, "classic_cn", stats.get("execute") is True


def review_recording(directory: Path, *, capacity: int = 256) -> dict:
    """Read local trial.json (inline or sharded) or classic summary/trial.jsonl.

    Require explicit original execution mode. Older records without it may
    provide intent counts only. Never open images, personal files or URLs.
    """
    from src.replay import review_source as source

    try:
        root, name = _location(source, directory)
        log, stats, profile, execute = _header(source, root, name)
        expected = stats.get("frames")
        if expected is not None and (type(expected) is not int or not 0 < expected <= source._MAX_FRAMES):
            raise ValueError("Invalid journal frame count")
        metadata = log if log is not None else stats
        if "combat_review" in metadata:
            config = metadata["combat_review"]
            if (not isinstance(config, dict) or config.get("enabled") is not True
                    or config.get("profile") != profile
                    or (log is not None and log.get("keyboard_layout") != config.get("keyboard_layout", "classic"))):
                config = None
            review = CombatReview(profile, execute=execute, config=config, capacity=capacity)
        else:
            review = CombatReview.from_profile(profile, execute=execute, capacity=capacity)
        previous, count = 0, 0
        for row in _stream(source, root, log):
            frame = _id(row.get("frame")) if isinstance(row, dict) else None
            if (frame is None or frame <= previous or count >= source._MAX_FRAMES
                    or expected is not None and count >= expected):
                raise ValueError("Invalid or unordered combat review frame")
            review.add(row)
            previous, count = frame, count + 1
        if not count or expected is not None and expected != count:
            raise ValueError("Incomplete recording")
        return review.finish()
    except (OSError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid combat review recording") from exc


def clean_combat_review(data):
    """Allowlist a detached GUI/MCP payload from an untrusted snapshot."""
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        return None
    summary = {k: data["summary"].get(k) for k in _COUNTS}
    if any(type(n) is not int or not 0 <= n <= _MAX_ID for n in summary.values()):
        return None
    rows = data.get("attacks")
    if (not isinstance(rows, list) or len(rows) > _MAX_CAPACITY
            or summary["sent"] != sum(summary[k] for k in _OUTCOMES)
            or len(rows) + summary["omitted"] != summary["sent"]):
        return None
    attacks = []
    remaining = summary.copy()
    for item in rows:
        if not isinstance(item, dict) or _id(item.get("frame")) is None:
            return None
        status, reason, intent = item.get("status"), item.get("reason"), item.get("intent")
        if (status not in _OUTCOMES or type(reason) is not str or reason not in _REASONS[status]
                or not remaining[status] or attacks and attacks[-1]["frame"] >= item["frame"]
                or intent not in ("attack", "wait", "other", "unknown")):
            return None
        remaining[status] -= 1
        entry = dict(frame=item["frame"], intent=intent, status=status, reason=reason)
        for key in ("track_id", "evidence_frame"):
            if _id(item.get(key)) is not None:
                entry[key] = item[key]
        for key in ("hp_before", "hp_after", "elapsed_ms"):
            if number(item.get(key), high=1 if key != "elapsed_ms" else 1e15) is not None:
                entry[key] = item[key]
        if status == "hp_drop" and not (
                reason == "measured_drop" and "track_id" in entry
                and entry.get("evidence_frame", 0) > entry["frame"]
                and 1 > entry.get("hp_before", 0) > entry.get("hp_after", 1) > 0
                and entry.get("elapsed_ms", 0) > 0):
            return None
        attacks.append(entry)
    return dict(summary=summary, attacks=attacks)
