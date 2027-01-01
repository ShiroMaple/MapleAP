"""Local-only accounting. All observations, rows and inventories are synthetic."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import stat
from threading import Event
from types import SimpleNamespace

import pytest

from src.earnings.activity import Activity, clean_activity, review_activity
from src.telemetry.effectiveness import Effectiveness, JOIN_FRAMES
from src.telemetry.metrics import _SAMPLE_LIMIT


def row(frame, at, **changes):
    data = dict(frame=frame, time=at, decided=at+.05, execute_at=at+.06, execute_done=at+.15,
                action="wait", reason="grace", supply=None, eligible=False, sent="idle")
    data.update(changes)
    return data


def feed(act, *packets):
    for packet in packets:
        act.accept("decision", packet)
        act.accept("execution", packet)
    return act.snapshot()


def test_fused_position_takes_precedence_over_visible_screen_point():
    s = feed(Activity(execute=True),
             row(1, 1, position=[1, 2], localization=dict(state="conflict")),
             row(2, 2, position=None, localization=dict(state="map")),
             row(3, 3, position=[1, 2], localization=dict(state="estimated")))
    assert s["position_frames"] == 3 and s["located_frames"] == 1


def test_same_decisions_use_monitor_first_press_and_review_wait_definitions():
    records = [
        row(1, 1, eligible=True, position=[0, 9]),
        row(2, 1.5, eligible=True, position=None, reason="cooldown"),
        row(3, 2.5, eligible=True, position=[0, 9], reason="cooldown", sent="attack",
            press_time=2.565, attack_press_time=2.59),
        row(4, 3, eligible=False, reason="late_scan"),
        row(5, 4, eligible=True, sent="macro_high", jump_press_time=4.06, attack_press_time=4.08),
        row(6, 4.5, eligible=True, action="attack", sent="attack", press_time=4.58),
    ]
    monitor = Effectiveness(started=0, execute=True)
    for r in records:
        monitor.accept("decision", r["decided"], r)
        monitor.accept("execution", r["execute_done"], r)
    same = monitor.summary(6)["attack"]
    s = feed(Activity(execute=True), *records)
    assert s == clean_activity(s)
    assert s["decisions"] == s["executions"] == 6
    assert s["eligible_frames"] == same["eligible_frames"] == 5
    assert s["eligible_episodes"] == same["eligible_episodes"] == 2
    assert s["first_press_n"] == s["first_press_sampled"] == same["first_press_ms"]["n"] == 2
    assert s["first_press_p50_ms"] == same["first_press_ms"]["p50"] == 80
    assert s["first_press_p95_ms"] == same["first_press_ms"]["p95"] == 1590
    assert s["wait_frames"] == same["review_wait_frames"] == 1
    assert s["target_wait_sec"] == same["review_wait_ms"]["sum"] / 1000 == .5
    assert s["wait_assessed_sec"] == same["eligible_ms"]["sum"] / 1000 == 2.5
    assert s["wait_pct"] == 20
    assert s["position_frames"] == 3 and s["located_frames"] == 2 and s["located_pct"] == pytest.approx(66.6667)
    assert s["scan_frames"] == 6 and s["late_scans"] == 1 and s["late_scan_pct"] == pytest.approx(16.6667)


def test_time_buckets_exclusive_no_last_frame_extrapolation_and_no_dry_presses():
    packets = [
        row(1, 0, action="attack", supply="potion_hp", sent="supply_discarded"),
        row(2, .1, action="left", reason="minimap_recovery"),
        row(3, .3, action="attack", sent="discarded"),
        row(4, .6, action="right", reason="explore"),
        row(5, 1, action="pause", reason="late_scan"),
        row(6, 1.5, action="buff_haste", sent="buff_haste"),
        row(7, 2.1, sent="attack", press_time=2.18),
        row(8, 3.1, action="attack", sent="attack", press_time=3.18),
    ]
    a = Activity(execute=True)
    s = feed(a, *packets)
    assert s["observed_sec"] == 3.1
    for key, seconds in dict(supply=.1, recovery=.2, combat=1.3, patrol=.4, wait=.5, other=.6).items():
        assert s[key + "_sec"] == seconds
    assert s == a.snapshot()
    dry = feed(Activity(execute=False), *packets)
    assert dry["combat_sec"] == .3 and dry["wait_sec"] == 1.5
    assert not dry["hp_sent"] and not dry["mp_sent"]


def test_decision_only_finalized_or_placeholder_sent_is_never_receipt():
    a = Activity(execute=True)
    a.accept("decision", row(1, 1, eligible=True, sent="attack", attack_press_time=1.08))
    a.accept("decision", row(2, 2, eligible=True, sent="superseded"))
    a.accept("decision", row(3, 3, supply="potion_hp", sent="potion_hp", press_time=3.07))
    s = a.snapshot()
    assert s["unpaired_decisions"] == 3 and not s["executions"]
    assert s["first_press_n"] is s["wait_pct"] is s["hp_sent"] is None
    a.accept("execution", dict(frame=3, sent="potion_hp", press_time=3.07))
    reopened = a.snapshot()
    assert reopened["hp_sent"] == 1 and reopened["hp_request_to_press_p50_ms"] == 20
    assert reopened["unpaired_decisions"] == 2
    assert s["hp_sent"] is None


@pytest.mark.parametrize("execute,attack,potion", [
    (True, "dry_attack", "dry_potion_hp"), (False, "attack", "potion_hp"), (False, "dry_attack", "dry_potion_hp"),
])
def test_only_real_receipts_can_explain_stock_or_attacks(execute, attack, potion):
    s = feed(Activity(execute=execute),
             row(1, 1, eligible=True, sent=attack, press_time=1.08),
             row(2, 2, stock_hp=4, supply="potion_hp", sent=potion, press_time=2.08),
             row(3, 3, stock_hp=3))
    assert s["hp_requests"] == 1 and not s["hp_sent"]
    for key in ("first_press_n", "first_press_p50_ms", "hp_stock_compared", "hp_consumed", "wait_pct"):
        assert s[key] is None


def test_early_stop_retains_exactly_one_supply_receipt():
    packet = row(1, 1, supply="potion_mp", sent="global_stop", stock_mp=5,
                 supply_pressed="potion_mp", supply_press_time=1.09)
    actual = feed(Activity(execute=True), packet)
    assert packet["sent"] == "global_stop"
    assert actual["mp_sent"] == actual["mp_requests"] == 1
    assert actual["mp_request_to_press_p50_ms"] == 40
    assert actual["mp_consumed"] is None
    assert not feed(Activity(execute=False), packet)["mp_sent"]
    assert not feed(Activity(execute=True), dict(packet, supply_press_time=1.20))["mp_sent"]


def test_both_supply_slots_visible_decrease_time_and_stale_values_are_independent():
    a = Activity(execute=True)
    feed(a, row(1, 1, stock={"hp": 10}, supply="potion_hp", sent="potion_hp", press_time=1.1),
         row(2, 1.07, stock_hp=9))  # Captured before the press.
    assert a.snapshot()["hp_stock_compared"] is None
    s = feed(a, row(3, 1.2, stock_hp=10, stock_mp=4, action="potion_mp", sent="potion_mp", press_time=1.28),
             row(4, 1.4, stock={"hp": 8, "mp": 4}),
             row(5, 1.5, stock_hp=7, stock_mp=4),
             row(6, 1.7, supply="potion_hp", sent="supply_cooldown"),
             row(7, 1.8, stock_hp=7, supply="potion_hp", sent="potion_hp", press_time=1.86),
             row(8, 2, stock={"hp": 6, "mp": 4}))
    assert s["hp_requests"] == 3 and s["hp_sent"] == 2
    assert s["hp_stock_compared"] == s["hp_stock_decreased"] == 2 and s["hp_consumed"] == 3
    assert s["hp_request_to_press_n"] == 2 and s["hp_request_to_press_p50_ms"] == 10
    assert s["hp_request_to_press_p95_ms"] == 50
    assert s["mp_requests"] == s["mp_sent"] == s["mp_stock_compared"] == 1
    assert s["mp_stock_decreased"] == s["mp_consumed"] == 0 and s["mp_request_to_press_p50_ms"] == 30


@pytest.mark.parametrize("method", ["no_stock", "no_press", "overlap", "lost", "timestamp", "expired",
                                   "conflicting_slots", "no_receipt"])
def test_no_inventory_charge_through_missing_or_overlapping_evidence(method):
    a = Activity(execute=True)
    first = row(1, 1, stock_hp=9, supply="potion_hp", sent="potion_hp", press_time=1.08)
    last = row(2, 1.4, stock_hp=8)
    if method == "no_stock":
        first.pop("stock_hp")
    elif method == "no_press":
        first.pop("press_time")
    elif method == "timestamp":
        first["press_time"] = 1.04
    elif method == "lost":
        last["frame"] = 3
    elif method == "conflicting_slots":
        first["stock"] = dict(hp=8)
    feed(a, first)
    if method == "overlap":
        feed(a, row(2, 1.05, stock_hp=9, supply="potion_hp", sent="potion_hp", press_time=1.14))
        last["frame"] = 3
    elif method == "no_receipt":
        a.accept("decision", row(2, 1.2, supply="potion_hp"))
        last["frame"] = 3
    elif method == "expired":
        feed(a, row(2, 2.7))
        last = row(3, 3.2, stock_hp=8)
    s = feed(a, last)
    assert s["hp_sent"] in (1, 2)
    assert s["hp_stock_compared"] is s["hp_stock_decreased"] is s["hp_consumed"] is None


def test_no_cross_gap_duration_and_restock_does_not_turn_into_consumption():
    a = Activity(execute=True)
    s = feed(a, row(1, 1, stock_hp=4, supply="potion_hp", sent="potion_hp", press_time=1.08),
             row(2, 1.2, stock_hp=9), row(3, 1.4, stock_hp=3, eligible=True),
             row(7, 1.7, timing={"skipped": 3}, eligible=True, sent="attack", press_time=1.78),
             row(8, 4.5))
    assert s["hp_stock_compared"] == 1 and s["hp_stock_decreased"] == s["hp_consumed"] == 0
    assert s["missing_frames"] == 3 and s["interruptions"] == 2
    assert s["first_press_p50_ms"] == 80 and s["observed_sec"] == .4
    assert s["wait_pct"] is None
    a.accept("manual", {"focused": False})
    a.accept("manual", {"focused": True})
    s = feed(a, row(9, 4.6))
    assert s["interruptions"] == 3 and s["observed_sec"] == .4


@pytest.mark.parametrize("bad", [None, math.inf, math.nan, False, -1, .5, 1])
def test_unsafe_or_backwards_clocks_are_not_intervals(bad):
    a = Activity(execute=True)
    invalid = row(2, 1.1, eligible=True, sent="attack", press_time=1.17)
    invalid["time"] = bad
    s = feed(a, row(1, 1, eligible=True), invalid, row(3, 1.4))
    assert s["invalid_time"] and not s["observed_sec"] and s["first_press_n"] is None


def test_unpaired_receipts_count_confirmed_doses_but_reject_ambiguous_first_press():
    a = Activity(execute=True)
    a.accept("execution", row(1, 1, supply="potion_mp", sent="potion_mp", press_time=1.07, stock_mp=8))
    s = feed(a, row(2, 1.2, stock_mp=7, eligible=True, sent="attack", jump_press_time=1.27, press_time=1.27),
             row(3, 1.5, eligible=True, sent="attack", press_time=1.57))
    assert s["unpaired_receipts"] == s["mp_sent"] == 1 and not s["mp_requests"]
    assert s["mp_consumed"] is s["mp_request_to_press_n"] is s["first_press_n"] is None


def test_missing_invalid_values_and_extra_user_content_not_republished():
    secret = "do-not-store"
    a = Activity(execute=True)
    a.accept("decision", {"frame": True})
    a.accept("decision", dict(frame=1, time=0, action=secret, reason=secret, name=secret, position=[True, 1]))
    a.accept("execution", {"frame": 1, "sent": secret})
    s = a.snapshot()
    assert s["unframed"] == 1 and secret not in repr(a._tail)
    for key in ("first_press_p50_ms", "late_scans", "located_pct", "wait_pct", "hp_requests", "hp_sent"):
        assert s[key] is None
    clean = clean_activity(dict(s, hp_sent=secret, mp_consumed=-1, late_scan_pct=101, decisions=True,
                                observed_sec=float("nan"), other={"name": secret}))
    assert secret not in json.dumps(clean, allow_nan=False)
    assert "other" not in clean and set(clean) == set(s)
    assert all(clean[k] is None for k in ("hp_sent", "mp_consumed", "late_scan_pct", "decisions", "observed_sec"))
    assert clean_activity(None) is clean_activity({"version": True}) is clean_activity({"version": 2}) is None


def test_interleaving_duplicates_retention_and_conflicts():
    a = Activity(execute=True)
    base = [row(i, i * .2, eligible=True, sent="attack", press_time=i*.2+.08) for i in range(1, 90)]
    normal = feed(Activity(execute=True), *base)
    for i in range(0, len(base), 10):
        group = base[i:i+10]
        for packet in reversed(group):
            a.accept("execution", packet)
            a.accept("execution", packet)
        for packet in group:
            a.accept("decision", packet)
            packet.clear()  # Producer mutation after publication must be harmless.
        a.snapshot()
    a.accept("execution", row(1, 1, sent="attack", press_time=1.07))
    assert a.snapshot() == dict(normal, duplicates=len(base), late_packets=1)
    assert len(a._tail) <= JOIN_FRAMES
    b = Activity(execute=True)
    feed(b, row(1, 1, eligible=True, sent="attack", press_time=1.08))
    b.accept("execution", row(1, 1, sent="idle"))
    damaged = b.snapshot()
    assert damaged["duplicates"] == damaged["conflicts"] == 1 and damaged["first_press_n"] is None
    c = Activity(execute=True)
    c.accept("decision", row(1, 1, eligible=True))
    c.accept("execution", row(1, 2, sent="attack", press_time=2.08))
    assert c.snapshot()["conflicts"] == 1 and c.snapshot()["first_press_n"] is None


def test_concurrent_producers_and_polling_are_stable():
    a = Activity(execute=True)
    rows = [row(i, i, stock_hp=5, supply="potion_hp", sent="potion_hp", press_time=i+.08)
            for i in range(1, JOIN_FRAMES + 1)]

    def submit(kind):
        for packet in reversed(rows) if kind == "execution" else rows:
            a.accept(kind, packet)
            a.snapshot()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(submit, kind) for kind in ("execution", "decision", "decision")]
        for future in futures:
            future.result(timeout=5)
    result = a.snapshot()
    assert result == dict(feed(Activity(execute=True), *rows), duplicates=len(rows))
    assert result["hp_sent"] == result["hp_request_to_press_n"] == len(rows)


def test_long_run_bounded_reservoir_and_unchanged_percentiles_when_polled():
    a, b = Activity(execute=True), Activity(execute=True)
    for i in range(1, _SAMPLE_LIMIT + JOIN_FRAMES + 80):
        packet = row(i, i, action="potion_hp", sent="potion_hp", press_time=i+.06+(i % 85) / 1000)
        for reducer in (a, b):
            reducer.accept("decision", packet)
            reducer.accept("execution", packet)
        if i > _SAMPLE_LIMIT - JOIN_FRAMES:
            a.snapshot()
    s = a.snapshot()
    assert s == b.snapshot() == a.snapshot()
    assert s["hp_request_to_press_n"] == i and s["hp_request_to_press_sampled"] == _SAMPLE_LIMIT
    assert len(a._tail) == JOIN_FRAMES


def _journal(root, rows, *, mode="execute", shards=False):
    manifest = root / "trial.json"
    info = dict(stats=dict(frames=len(rows), mode=mode), profile="mscw_classic")
    if shards:
        name = "rows/part-000001.jsonl"
        (root / "rows").mkdir()
        (root / name).write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        info.update(row_shards=[dict(file=name, count=len(rows), first_frame=1, last_frame=len(rows))])
    else:
        info.update(rows=rows)
    manifest.write_text(json.dumps(info), encoding="utf8")
    return manifest


@pytest.mark.parametrize("shards", [False, True])
def test_recording_stream_respects_original_execution_mode_and_cancellation(tmp_path, shards):
    packets = [row(1, 1, supply="potion_hp", sent="potion_hp", press_time=1.08, stock_hp=6),
               row(2, 1.2, stock_hp=5, eligible=True, sent="attack", press_time=1.27)]
    manifest = _journal(tmp_path, packets, shards=shards)
    expected = feed(Activity(execute=True), *packets)
    assert review_activity(manifest, execute=True) == review_activity(tmp_path, execute=True) == expected
    assert review_activity(tmp_path, execute=False)["hp_sent"] is None
    cancel = Event()
    cancel.set()
    with pytest.raises(ValueError, match="^cancelled$"):
        review_activity(tmp_path, execute=True, cancel=cancel)
    info = json.loads(manifest.read_text(encoding="utf8"))
    for stats in ({}, {"mode": "read_only"}, {"mode": True}):
        manifest.write_text(json.dumps(dict(info, stats=stats)), encoding="utf8")
        safe = review_activity(tmp_path, execute=True)
        assert safe["hp_sent"] is safe["first_press_n"] is safe["hp_consumed"] is None
    manifest.write_text(json.dumps(dict(info, execute=False)), encoding="utf8")
    assert review_activity(manifest, execute=True)["hp_sent"] is None


def test_classic_journal_uses_its_own_clock_and_never_infers_position_from_dot(tmp_path):
    c = tmp_path / "trial.jsonl"
    packet = dict(frame=1, elapsed=2, frame_time=2.07, decided=2.12, action="potion_mp",
                  sent="potion_mp", press_time=2.16, execute_done=2.17, xy=[0, 8], detected=None)
    c.write_text(json.dumps(packet), encoding="utf8")
    assert review_activity(c, execute=True)["mp_sent"] is None
    (tmp_path / "summary.json").write_text(json.dumps({"profile": "classic_cn", "execute": True}), encoding="utf8")
    s = review_activity(c, execute=True)
    assert s["mp_requests"] == s["mp_sent"] == 1 and s["mp_request_to_press_p50_ms"] == 40
    assert s["located_pct"] is None and s["position_frames"] is None


def test_superseded_without_historical_receipt_cannot_explain_wait(tmp_path):
    packet = row(1, 1, sent="superseded", eligible=True)
    packet.pop("execute_done")
    _journal(tmp_path, [packet, row(2, 2)])
    s = review_activity(tmp_path, execute=True)
    assert s["unpaired_decisions"] == 1 and s["wait_pct"] is None and s["executions"] == 1


@pytest.mark.parametrize("case", ["oversized", "unordered", "truncated", "link", "bad_member", "mismatch", "huge"])
def test_stream_rejects_damaged_or_unsafe_records(tmp_path, case, monkeypatch):
    from src.replay import review_source as source
    manifest = _journal(tmp_path, [row(1, 1), row(2, 2)], shards=True)
    info = json.loads(manifest.read_text(encoding="utf8"))
    part = info["row_shards"][0]
    path = tmp_path / part["file"]
    if case == "oversized":
        monkeypatch.setattr(source, "_MAX_JOURNAL", 1)
    elif case == "huge":
        monkeypatch.setattr(source, "_MAX_FRAMES", 1)
    elif case == "unordered":
        path.write_bytes(b"\n".join(reversed(path.read_bytes().splitlines())))
    elif case == "truncated":
        path.write_bytes(path.read_bytes().splitlines()[0])
    elif case == "link":
        original = Path.lstat
        attr = SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        monkeypatch.setattr(Path, "lstat", lambda p: attr if p == path else original(p))
    elif case == "bad_member":
        part["file"] = "../other.jsonl"
    elif case == "mismatch":
        info["stats"]["frames"] = 3
    manifest.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="^recording$"):
        review_activity(tmp_path, execute=True)


def test_unc_and_urls_never_reach_a_path_stat(monkeypatch):
    from src.replay import review_source as source
    monkeypatch.setattr(source, "_folder", lambda *args: pytest.fail("Unexpected path lookup"))
    for invalid in ("https://example.invalid/log", "//example.invalid/share", "/\\example.invalid/share"):
        with pytest.raises(ValueError, match="^recording$"):
            review_activity(invalid, execute=True)
