"""Separate field observations from same-recording planner regressions."""
from __future__ import annotations

import json
from pathlib import Path
import re

from .records import summarize
from src.telemetry.schema import number


def _report(path):
    if path.is_dir():
        return summarize(path)
    data = json.loads(path.read_bytes())
    if (not isinstance(data, dict) or data.get("format") != 1
            or data.get("kind") not in ("recorded", "pixels")):
        raise ValueError("Expected a run directory or a versioned replay report")
    return data


def _change(before, after):
    before, after = number(before), number(after)
    if before is None or after is None:
        return None
    result = dict(before=before, after=after, delta=round(after-before, 3))
    if before > 0:
        result["percent"] = round((after/before-1)*100, 2)
    return result


_DECISION_KEYS = ("published", "action", "side", "reason", "supply", "position", "facing", "hp", "mp", "mobs")
_EVIDENCE_KEYS = ("eligible", "player_evidence", "minimap", "target_dx", "target_dy", "target_evidence")


def pixel_changed(report):
    if report.get("kind") != "pixel_comparison":
        raise ValueError("Exact comparison requires identical replay inputs")
    return bool(report["changed"] or report["stop_changed"] or not report["same_calibration"])


def _decisions(report, keys):
    result = {}
    for row in report["rows"]:
        frame = row["frame"]
        if type(frame) is not int or frame <= 0 or frame in result:
            raise ValueError("Invalid replay frame")
        result[frame] = tuple(row.get(k) for k in keys)
    if not result or len(result) != report["frames"]:
        raise ValueError("Empty or truncated replay")
    return result


def compare(before_path: Path, after_path: Path) -> dict:
    before, after = _report(before_path), _report(after_path)
    if any(before.get(k) != after.get(k) for k in ("kind", "profile", "mode", "execute")):
        raise ValueError("Incompatible recording types, clients, modes or input permissions")
    if before["kind"] == "pixels":
        if (not re.fullmatch("[a-f0-9]{64}", str(before.get("recording_id", "")))
                or before["recording_id"] != after.get("recording_id")
                or before.get("source") != after.get("source")):
            raise ValueError("Replay segments have different inputs or coverage")
        if before.get("cadence", "saved") != after.get("cadence", "saved"):
            raise ValueError("Replay frame selection differs")
        # Old reports did not retain all the evidence. Missing fields in an
        # older schema cannot demonstrate a change in the planner.
        evidence = all("cadence" in report for report in (before, after))
        fields = _DECISION_KEYS + (_EVIDENCE_KEYS if evidence else ())
        a, b = _decisions(before, fields), _decisions(after, fields)
        if a.keys() != b.keys():
            raise ValueError("Different replay frames")
        changes = [frame for frame in sorted(a) if a[frame] != b[frame]]
        changed_fields = {name: count for i, name in enumerate(fields)
                          if (count := sum(a[frame][i] != b[frame][i] for frame in changes))}
        timings = {
            key: _change(before["performance"]["decision_work_ms"].get(key),
                         after["performance"]["decision_work_ms"].get(key)) for key in ("p50", "p95", "p99", "max")
        }
        return dict(format=1, kind="pixel_comparison", same_recording=True,
                    same_calibration=bool(before.get("calibration_id")
                                          and before["calibration_id"] == after.get("calibration_id")),
                    frames=len(a), changed=len(changes), first_changes=changes[:20],
                    compared_evidence=evidence, changed_fields=changed_fields,
                    stop_changed=before["stop"] != after["stop"], decision_work_ms=timings)

    # Two field runs differ in duration, scene, timing and user actions. Their
    # ratios are useful for investigation, not for a pass/fail claim.
    def values(report):
        total = report["total"]
        n, requests = total["decisions"], total["hp_requests"]
        effects = total.get("effectiveness") or {}
        attack = effects.get("attack", {})
        counts = {name: total.get(name) for name in (
            "attack_planned", "attack_sent", "hp_requests", "hp_sent", "hp_discarded",
            "mp_requests", "mp_sent", "mp_discarded",
        )}
        counts["missing_receipts"] = report.get("missing_receipts")
        counts["attack_sent_while_waiting"] = attack.get("sent_while_waiting")
        counts["turn_sent"] = attack.get("turn_sent")
        counts["same_side_turns"] = attack.get("same_side_turns")
        assessed = attack.get("assessed_frames")
        counts["attack_assessed_frames"] = assessed
        for key in ("eligible_frames", "eligible_episodes", "review_wait_frames"):
            counts["attack_"+key] = attack.get(key) if assessed else None
        for key in ("eligible_ms", "review_wait_ms", "cooldown_ms", "facing_wait_ms"):
            counts["attack_"+key+"_sum"] = (attack.get(key) or {}).get("sum")
        for resource in ("hp", "mp"):
            for key in ("observed_rise", "no_rise_observed", "unknown"):
                counts[resource+"_"+key] = effects.get(resource, {}).get(key)
        latency = {}
        for group, names in (
            ("hp", ("below_to_request_ms", "below_to_press_ms", "rejection_to_press_ms", "press_to_rise_ms")),
            ("mp", ("below_to_press_ms", "press_to_rise_ms")),
            ("attack", ("first_press_ms", "interval_ms")),
            ("position", ("recovery_ms",)),
        ):
            for name in names:
                values = effects.get(group, {}).get(name) or {}
                latency[group+"_"+name+"_p95"] = values.get("p95")
                latency[group+"_"+name+"_n"] = values.get("n")
        return dict(decisions=n, coverage_sec=total["coverage_sec"],
                    late_fraction=total["late_scans"]/n if n else None,
                    hp_discard_fraction=total["hp_discarded"]/requests if requests else None,
                    consecutive_late=report["consecutive_late"],
                    consecutive_hp_discarded=report["consecutive_hp_discarded"],
                    decision_hz=total["decision_hz"], **counts, **latency, **{
                        name+"_p95": total["stages"].get(name, {}).get("p95")
                        for name in ("capture_ms", "wait_ms", "decision_work_ms", "decision_ms", "apply_ms",
                                     "supply_check_age_ms", "support_ms", "appearance_ms", "camera_ms")
                    })
    a, b = values(before), values(after)
    return dict(format=1, kind="field_comparison", same_recording=False,
                measurements={key: _change(a[key], b[key]) for key in a},
                limitation="uncontrolled_scene_and_duration")
