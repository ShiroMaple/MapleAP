"""Rebuild evidence from completed runs. Does not attach to a live session."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from src.telemetry.model import RunModel
from src.telemetry.schema import PROFILES, VERSION, clean_row, code, number
from src.telemetry.intent import has_receipt, recorded_intent
from src.version import __version__
from tools.patrol_journal import iter_trial_rows


def _read(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing regular recording file")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Invalid recording object")
    return value


def _classic(directory):
    rows = directory / "trial.jsonl"
    if not rows.is_file() or rows.is_symlink():
        raise ValueError("Missing classic record")
    with rows.open(encoding="utf8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError("Missing classic timestamp")
            timing = dict(raw.get("timing") or {})
            # Older CN logs have age_ms measured after capture. Do not compare
            # it as if it were the client's age at dispatch.
            if "decision_ms" in timing:
                timing["combat_ms"] = timing.pop("decision_ms")
            age = number(timing.get("frame_age_ms"))
            if age is not None:
                timing["decision_age_ms"] = age
            at = number(raw.get("frame_time"))
            if at is None:
                if number(raw.get("elapsed")) is None:
                    raise ValueError("Missing classic timestamp")
                at = raw["elapsed"] + (number(timing.get("lookup_ms")) or 0.) / 1000
            done = number(raw.get("decided"), low=at)
            if done is None:
                done = at + (age or 0.) / 1000
            timing["apply_ms"] = timing.get("actuator_ms")
            finished = number(raw.get("execute_done"), low=done)
            if finished is None:
                finished = done + (number(timing.get("apply_ms")) or 0.) / 1000
            row = dict(raw, time=at, decided=done, decision_ms=age,
                       execute_done=finished,
                       position=raw.get("player"), minimap=raw.get("xy"),
                       mobs=raw.get("detected"), timing=timing)
            if raw.get("detected") is None:
                del row["position"]
            if raw.get("action") in ("potion_hp", "potion_mp"):
                row["supply"] = raw["action"]
            yield row


def _source(directory):
    if (directory / "trial.json").exists():
        log = _read(directory / "trial.json")
        stats = log.get("stats")
        if not isinstance(stats, dict) or log.get("profile") not in PROFILES - {"classic_cn"}:
            raise ValueError("Unsupported MSCW recording")
        execute = stats.get("mode")
        if execute not in ("execute", "read_only"):
            raise ValueError("Missing original recording permission")
        if log.get("manual") is True:
            mode = "manual"
        else:
            mode = "stationary" if log.get("stationary") or "stationary_loot" in stats else "patrol"
        return (log, stats, log["profile"], mode, execute == "execute",
                iter_trial_rows(log, base_dir=directory))
    summary = _read(directory / "summary.json")
    if type(summary.get("execute")) is not bool or summary.get("profile", "classic_cn") != "classic_cn":
        raise ValueError("Unsupported classic recording")
    route = summary.get("route_mode")
    mode = route if route in ("manual", "stationary") else "patrol" if route in ("same", "paired", "auto") else "classic"
    return summary, summary, "classic_cn", mode, summary["execute"], _classic(directory)


def _end_time(stats, log, last):
    incident = log.get("incident")
    stop = stats.get("stop_timing")
    if isinstance(incident, dict) and isinstance(stop, dict):
        request = number(incident.get("time"))
        if request is not None:
            return max(last, request+(number(stop.get("age_ms")) or 0.)/1000)
    return last


def _thresholds(log, directory, mode):
    """Final settings cannot be projected back over earlier live edits."""
    keys = ("hp_pct", "mp_pct")
    initial = log.get("initial_settings")
    if not isinstance(initial, dict):
        initial = {}
    result = {key: initial[key] for key in keys if number(initial.get(key), high=100) is not None}
    fallback = {key: log[key] for key in keys if key not in result and number(log.get(key), high=100) is not None}
    if fallback:
        # Old MSCW journals recorded top-level thresholds only. Check legacy
        # shards without retaining them if their edit history is ambiguous.
        if mode == "classic" or "route_mode" in log or not any(isinstance(r, dict) and "settings_applied" in r
                                        for r in iter_trial_rows(log, base_dir=directory)):
            result.update(fallback)
    return result


def summarize(directory: Path) -> dict:
    """Stream both journal formats through the same counters as live monitoring.

    This is an isolated reconstruction. Never publish the replay in the live
    snapshot directory, and never infer timestamps for unrecorded captures.
    """
    directory = Path(directory).resolve(strict=True)
    log, stats, profile, mode, execute, rows = _source(directory)
    version = log.get("version")
    if type(version) is not str or not VERSION.fullmatch(version):
        version = "unknown"
    model = None
    previous_frame, previous_at, last = 0, -1., 0.
    count = 0
    longest_late = late = longest_hp = hp = 0
    reasons = Counter()
    first = {}
    unknown_receipts = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid row")
        frame, at = row.get("frame"), number(row.get("time"))
        if type(frame) is not int or frame <= previous_frame or at is None or at < previous_at:
            raise ValueError("Invalid frame order or missing timestamp")
        if model is None:
            model = RunModel(run_id="0"*32, console_id="0"*32, segment_id=1, profile=profile,
                             mode=mode, execute=execute, started=at, version=version)
            model.accept("running", at, _thresholds(log, directory, mode))
        previous_frame, previous_at = frame, at
        count += 1
        age = number(row.get("decision_ms"))
        decision_at = number(row.get("decided"), low=at)
        if decision_at is None:
            decision_at = at + (age or 0.)/1000
        if age is None and row.get("decided") is not None and profile != "classic_cn":
            row["decision_ms"] = round((decision_at-at)*1000, 3)
        receipt_at = number(row.get("execute_done"), low=decision_at)
        if receipt_at is None:
            # An exact key-down marker is still evidence when an older log
            # did not record key-up/completion. Never invent a key-down time.
            receipt_at = max(decision_at, number(row.get("attack_press_time")) or 0.,
                             number(row.get("press_time")) or 0.)
        last = max(last, receipt_at)
        if isinstance(row.get("settings_applied"), dict):
            model.accept("settings_applied", decision_at, {**row["settings_applied"], "frame": frame})
        intent = recorded_intent(row)
        model.accept("decision", decision_at, intent)
        if has_receipt(row, preserve_legacy=True):
            model.accept("execution", receipt_at, row)
        else:
            unknown_receipts += 1
        reason = code(intent.get("reason"))
        reasons[reason] += 1
        for key, event_at in ((reason, decision_at), (code(row.get("sent")), receipt_at)):
            if key in ("late_scan", "supply_discarded", "potion_hp", "potion_mp", "attack",
                       "position_recovery", "camera_recovery", "await_fresh") and key not in first:
                first[key] = dict(frame=frame, elapsed_sec=round(event_at-model.started, 4))
        late = late + 1 if reason == "late_scan" else 0
        hp = hp + 1 if row.get("sent") == "supply_discarded" and row.get("supply") == "potion_hp" else 0
        longest_late, longest_hp = max(longest_late, late), max(longest_hp, hp)
    if model is None:
        raise ValueError("No completed decisions in recording")
    if "frames" in stats and stats["frames"] != count:
        raise ValueError("The recording is missing decision rows")
    last = _end_time(stats, log, last)
    stop_timing = stats.get("stop_timing")
    model.stop(stats.get("stop"), last, stop_timing)
    metrics = model.metrics.summary(last)
    captures = stats.get("captured")
    if type(captures) is not int or captures < count:
        captures = None
    metrics["captures"] = captures
    metrics["capture_hz"] = None
    return dict(format=1, kind="recorded", version=version, analyzer_version=__version__,
                profile=profile, mode=mode, execute=execute, stop=model.stop_reason,
                total=metrics, reasons=dict(sorted(reasons.items())), first=first,
                consecutive_late=longest_late, consecutive_hp_discarded=longest_hp,
                missing_receipts=unknown_receipts, terminal=clean_row(model.events[-1]),
                events=list(model.events), omitted_events=model.seq-len(model.events),
                limitations=["historical_receipts_only", "no_hit_inference", "capture_times_incomplete"])
