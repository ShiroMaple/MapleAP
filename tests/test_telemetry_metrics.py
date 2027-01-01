"""Offline checks for the patrol monitor. No GUI, game or platform adapters."""
import json
import math
import random

import pytest

from src.telemetry import metrics
from src.telemetry.metrics import Metrics


def test_no_samples_and_manual_capture_only():
    m = Metrics(started=35, execute=True)
    initial = m.summary(35, 10)
    assert initial["coverage_sec"] == 0
    assert initial["capture_hz"] is initial["decision_hz"] is None
    assert initial["stages"] == {}
    assert not any(initial[name] for name in metrics.COUNTERS)
    m.capture(35)
    m.capture(36)
    live = m.summary(37)
    assert live["captures"] == 2
    assert live["capture_hz"] == 1.0
    assert live["decisions"] == 0
    assert live["decision_hz"] is None
    assert live["window_sec"] is None


def test_finalized_log_does_not_turn_plans_into_actions_or_double_count_timings():
    m = Metrics(started=0, execute=True)
    row = dict(action="attack", supply="potion_hp", sent="potion_hp",
               decision_ms=234, age_ms=219, queue_ms=1.5, timing={
                   "frame_age_ms": 233.5, "decision_age_ms": 234, "skipped": 3,
                   "capture_ms": 42.7, "wait_ms": 31.5, "apply_ms": 61.9, "dispatch_ms": 1.5,
               })
    m.decision(row, 1)
    before = m.summary(1)
    assert before["attack_planned"] == before["hp_requests"] == 1
    assert before["hp_sent"] == before["attack_sent"] == before["executions"] == 0
    assert before["skipped_frames"] == 3 and before["captures"] == 0
    assert "apply_ms" not in before["stages"]
    m.execution(row, 2)
    after = m.summary(2)
    assert after["hp_sent"] == after["executions"] == 1
    assert after["attack_sent"] == 0
    assert after["stages"]["frame_age_ms"]["p95"] == 233.5
    assert after["stages"]["decision_age_ms"]["max"] == 234
    assert after["stages"]["age_ms"]["max"] == 219
    assert after["stages"]["queue_ms"]["p99"] == 1.5
    assert after["stages"]["apply_ms"]["max"] == 61.9
    assert all(stage["n"] == 1 for stage in after["stages"].values())
    # Execution can still be in the rolling interval after its decision expires.
    later = m.summary(11, 10)
    assert later["hp_requests"] == later["decisions"] == 0
    assert later["hp_sent"] == later["executions"] == 1
    assert set(later["stages"]) == {"queue_ms", "dispatch_ms", "apply_ms"}
    assert later["decision_hz"] == 0.0


def test_request_rejections_supersession_and_late_scan_are_independent():
    m = Metrics(started=0, execute=True)
    for n in range(4):
        row = dict(frame=n, action="pause", reason="late_scan", supply="potion_hp",
                   sent="superseded")
        m.decision(row, 1)
        row["sent"] = "supply_discarded"
        m.execution(row, 1)
    m.decision({"action": "potion_mp"}, 2)
    m.execution({"action": "potion_mp", "sent": "supply_discarded"}, 2)
    m.execution({"sent": "discarded"}, 3)
    m.decision({"action": "left", "sent": "superseded"}, 4)
    stats = m.summary(4, 10)
    assert stats["hp_requests"] == stats["hp_discarded"] == stats["late_scans"] == 4
    assert stats["mp_requests"] == stats["mp_discarded"] == 1
    assert stats["supply_discarded"] == 5
    assert stats["discarded"] == 1
    assert stats["hp_sent"] == stats["mp_sent"] == stats["superseded"] == 0
    m.execution({"sent": "superseded"}, 5)
    assert m.summary(5)["superseded"] == 1


@pytest.mark.parametrize("execute,prefix", [(False, ""), (True, "dry_"), (False, "dry_")])
def test_read_only_modes_are_never_reported_as_key_presses(execute, prefix):
    m = Metrics(started=0, execute=execute)
    for action in ("attack", "potion_hp", "potion_mp"):
        m.decision({"action": action}, 0.5)
        m.execution({"sent": prefix + action}, 0.6)
    s = m.summary(1)
    assert s["dry_attack"] == s["dry_potion_hp"] == s["dry_potion_mp"] == 1
    assert s["attack_sent"] == s["hp_sent"] == s["mp_sent"] == 0
    assert s["attack_planned"] == s["hp_requests"] == s["mp_requests"] == 1


def test_only_independent_attack_receipts_or_press_markers_count():
    m = Metrics(started=0, execute=True)
    m.execution({"action": "attack", "sent": "left"}, 1)
    m.execution({"sent": "macro_cancelled", "jump_press_time": 1}, 1.2)
    m.execution({"sent": "idle", "attack_press_time": float("nan")}, 1.3)
    m.execution({"action": "wait", "sent": "attack"}, 2)
    m.execution({"sent": "attack", "attack_press_time": 2.5}, 3)
    m.execution({"sent": "macro_high", "attack_press_time": 3.1}, 4)
    assert m.summary(4)["attack_sent"] == 3


def test_no_private_keys_arbitrary_stage_names_invalid_samples_or_live_references():
    m = Metrics(started=0, execute=True)
    row = {"private": "do not publish", "decision_ms": 0, "reason": "user provided",
           "timing": {"untrusted_ms": 7, "detect_ms": 10, "backend": "do not publish",
                      "lookup_ms": -1, "age_ms": True, "wait_ms": 10**500,
                      "queue_ms": math.inf, "apply_ms": math.nan, "skipped": True}}
    m.decision(row, 1)
    m.execution({**row, "sent": "user provided"}, 1)
    row["timing"]["detect_ms"] = 2
    m.capture(math.inf)
    m.decision(None, 2)
    m.decision(row, float("nan"))
    m.execution({}, 2)
    m.execution(None, 2)
    for window in (None, *metrics.WINDOWS):
        s = m.summary(3, window)
        assert not s["skipped_frames"] and not s["captures"]
        assert s["decisions"] == s["executions"] == 1
        assert set(s["stages"]) == {"decision_ms", "detect_ms"}
        assert s["stages"]["decision_ms"]["n"] == 1
        assert s["stages"]["decision_ms"]["p50"] == 0.0
        serialized = json.dumps(s, allow_nan=False)
        assert "user provided" not in serialized and "do not publish" not in serialized
        s["decisions"] = 0
        s["stages"]["detect_ms"]["max"] = 0
        fresh = m.summary(3, window)
        assert fresh["decisions"] == 1 and fresh["stages"]["detect_ms"]["max"] == 10


def test_out_of_order_and_equal_timestamps_match_brute_force_windows():
    m = Metrics(started=0, execute=True)
    rng = random.Random(3)
    samples = []
    for second in range(1, 92):
        for _ in range(3):
            # Occasionally delayed by more than one rolling interval.
            t = max(0, second - rng.randrange(15))
            ms = rng.choice((0, 1, 3, 10, 40, 65, 100))
            m.decision({"decision_ms": ms}, t)
            samples.append((t, ms))
        for width in (None, *metrics.WINDOWS):
            s = m.summary(second, width)
            values = sorted(ms for t, ms in samples if width is None or second-width < t)
            assert s["coverage_sec"] == min(width or second, second)
            assert s["decisions"] == len(values) and not s["truncated"]
            if values:
                stage = s["stages"]["decision_ms"]
                assert stage["n"] == stage["sampled"] == len(values)
                for p in (50, 95, 99):
                    assert stage[f"p{p}"] == values[math.ceil(len(values) * p/100) - 1]
                assert stage["max"] == values[-1]
            else:
                assert not s["stages"]


def test_rolling_overflow_is_visible_recovers_and_does_not_affect_totals(monkeypatch):
    monkeypatch.setattr(metrics, "_MAX_EVENTS", 3)
    m = Metrics(started=0, execute=True)
    for t in (1, 2, 4, 3, .5):
        m.decision({"decision_ms": t}, t)
    short = m.summary(4, 10)
    assert short["truncated"] and short["decisions"] == 3 and short["coverage_sec"] == 3
    assert short["decision_hz"] is None
    assert short["stages"]["decision_ms"]["p50"] == 3
    assert m.summary(4)["decisions"] == 5
    assert not m.summary(11, 10)["truncated"]
    assert m.summary(11, 30)["truncated"]
    assert m.summary(15, 10)["stages"] == {}
    assert m.summary(70)["decisions"] == 5


def test_bounded_cumulative_quantiles_still_have_exact_count_and_peak(monkeypatch):
    monkeypatch.setattr(metrics, "_SAMPLE_LIMIT", 5)
    summaries = []
    for _ in range(2):
        m = Metrics(started=0, execute=True)
        for t in range(1, 101):
            m.decision({"decision_ms": t}, t)
        s = m.summary(100)
        stage = s["stages"]["decision_ms"]
        assert stage["n"] == 100 and stage["sampled"] == 5 and stage["max"] == 100
        assert 0 < stage["p50"] <= stage["p95"] <= stage["p99"] <= 100
        assert m.summary(100, 60)["stages"]["decision_ms"]["sampled"] == 60
        summaries.append(s)
    assert summaries[0] == summaries[1]


@pytest.mark.parametrize("window", [0, -10, 15, "60", True, 10.0])
def test_invalid_windows(window):
    with pytest.raises(ValueError):
        Metrics(started=0, execute=True).summary(1, window)
