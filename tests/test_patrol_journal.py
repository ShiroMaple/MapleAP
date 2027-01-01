"""Bounded decision journal, replay, deferred input receipts and terrain references."""
from __future__ import annotations

from collections import deque
import json
from threading import enumerate as enum_threads
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.decision.exit_hide import last_attack_time
from tools.patrol_journal import (
    PatrolJournal,
    ROWS_STORAGE_FORMAT,
    UNBOUNDED_SECONDS,
    iter_trial_rows,
    load_trial_rows,
)


def _assert_no_journal_threads():
    alive = [t.name for t in enum_threads() if t.name == "PatrolJournalWriter" and t.is_alive()]
    assert alive == []


def test_journal_small_window_deferred_mutations_stats_and_exit_hide(tmp_path):
    strikes = deque()
    fake_ex = SimpleNamespace(held=None, press_row=None, processing=None, latest=None)
    errors = []
    journal = PatrolJournal(
        tmp_path,
        keep_recent=4,
        batch_size=5,
        executor=fake_ex,
        strike_samples=strikes,
        include_jump_combo=True,
        include_loot=True,
        latency_sample_limit=20,
        sample_seed=7,
        on_error=errors.append,
        strike_wait_sec=2.0,
    )
    journal.start()

    # Row 1: held movement row that receives delayed renew + release_move writes.
    held_row = {
        "frame": 1, "time": 10.0, "action": "right", "reason": "explore",
        "sent": "right", "valid_until": UNBOUNDED_SECONDS,
        "execute_at": 10.01, "execute_done": 10.02, "capture_ms": 2.0, "age_ms": 5.0,
    }
    fake_ex.held = "right"
    fake_ex.press_row = held_row
    journal.append(held_row)

    # Append 20 more rows while held_row stays pinned; it must NOT serialize early.
    for i in range(2, 22):
        r = {
            "frame": i, "time": 10.0 + i * 0.1, "action": "wait", "reason": "empty",
            "sent": "idle", "valid_until": UNBOUNDED_SECONDS if i % 2 == 0 else 10.0 + i * 0.1 + 0.4,
            "capture_ms": float(i), "detect_ms": 1.0 + i * 0.2, "age_ms": 2.0 + i * 0.5,
        }
        journal.append(r)
    time.sleep(0.15)
    assert journal.shards == []  # Strictly ordered: held_row at front prevents premature flush.

    # Mutate held_row (simulating renew_move_lease + release_move) and clear held.
    held_row["lease_renewed"] = True
    held_row["renew_count"] = 3
    held_row["renew_until"] = 11.2
    held_row["release_time"] = 11.5
    held_row["release_reason"] = "edge"
    fake_ex.held = None

    # Wait for background writer to flush held_row and earlier rows.
    deadline = time.monotonic() + 2.0
    while not journal.shards and time.monotonic() < deadline:
        time.sleep(0.02)
    assert journal.shards

    # Row 22: confirmed attack row older than keep_recent with pending strike_samples.
    atk_row = {
        "frame": 22, "time": 12.2, "action": "attack", "reason": "stationary_normal",
        "sent": "attack", "pressed_action": "attack", "press_time": 12.21,
        "throw_mode": "normal", "jump_press_time": 12.2, "attack_press_time": 12.21,
        "execute_at": 12.2, "execute_done": 12.22, "capture_ms": 99.5,
    }
    strikes.append((atk_row, 12.21))
    journal.append(atk_row)

    # Row 23: in-flight execution (execute_at present, execute_done absent).
    inflight_row = {
        "frame": 23, "time": 12.3, "action": "attack", "reason": "local_attack",
        "sent": "superseded", "throw_mode": "high", "jump_press_time": 12.3,
        "execute_at": 12.3, "capture_ms": 3.0,
    }
    journal.append(inflight_row)

    # Append enough rows to cross multiple batches and push atk_row beyond keep_recent.
    for i in range(24, 65):
        r = {
            "frame": i, "time": 10.0 + i * 0.1, "action": "wait", "reason": "empty",
            "sent": "loot_pick" if i == 40 else "idle",
            "stationary_loot": {"stage": "approach", "trigger": "drop"} if i == 39 else (
                {"stage": "idle", "exit_reason": "picked"} if i == 41 else None
            ),
            "loot_reject_reason": "cast_cooldown" if i == 42 else None,
            "capture_ms": 1.0 + (i % 7), "age_ms": 3.0 + (i % 5),
        }
        journal.append(r)
    time.sleep(0.12)
    # atk_row should not have flushed yet because it is in strikes.
    assert any(item[0] is atk_row for item in strikes)
    # Complete strike sample and in-flight execution before finish.
    atk_row["samples"] = [{"file": "strike_22_22.jpg", "frame": 22, "offset_ms": 0}]
    strikes.clear()
    inflight_row["sent"] = "discarded"
    inflight_row["combo_cancel_reason"] = "timeout"
    inflight_row["execute_done"] = 12.34

    # Wait until atk_row is flushed to shards, then check exit_hide still sees its press_time.
    deadline = time.monotonic() + 2.0
    while len(journal._pending) > 10 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert last_attack_time(SimpleNamespace(last_cast=None), journal) == pytest.approx(12.21)

    meta = journal.finish()
    _assert_no_journal_threads()
    assert errors == []
    assert meta["errors"] == []
    assert meta["dropped_rows"] == 0
    assert meta["pending_rows"] == 0
    assert meta["total_rows"] == 64
    assert meta["persisted_rows"] == 64
    assert meta["shard_count"] >= 5

    # Build trial.json and read back with iter_trial_rows / load_trial_rows.
    trial_path = tmp_path / "trial.json"
    record = dict(
        seconds=None,
        unlimited=True,
        rows=[],
        rows_storage=ROWS_STORAGE_FORMAT,
        row_count=meta["persisted_rows"],
        row_shards=journal.shards,
        journal=meta,
        stats={**journal.stats, "sent": journal.sent},
    )
    trial_path.write_text(json.dumps(record, allow_nan=False), encoding="utf8")

    read_back = list(iter_trial_rows(trial_path))
    assert len(read_back) == 64
    assert [r["frame"] for r in read_back] == list(range(1, 65))
    assert read_back[0]["release_time"] == 11.5
    assert read_back[0]["release_reason"] == "edge"
    assert read_back[0]["renew_count"] == 3
    assert read_back[0]["valid_until"] is None
    assert held_row["valid_until"] == UNBOUNDED_SECONDS  # Live dict untouched
    assert read_back[2]["valid_until"] == pytest.approx(10.7)  # Finite sub-deadline preserved
    assert read_back[21]["samples"] == [{"file": "strike_22_22.jpg", "frame": 22, "offset_ms": 0}]
    assert read_back[22]["combo_cancel_reason"] == "timeout"

    stats = journal.stats
    assert stats["frames"] == 64
    assert stats["actions"] == {"right": 1, "attack": 2, "wait": 61}
    assert stats["jump_combo"] == {"normal_jump": 1, "normal_attack": 1, "high_jump": 1, "cancel_timeout": 1}
    assert stats["stationary_loot"] == {
        "sent": {"loot_pick": 1},
        "rejects": {"cast_cooldown": 1},
        "triggers": {"drop": 1},
        "exits": {"picked": 1},
    }
    assert stats["first_time"] == pytest.approx(10.0)
    assert stats["last_time"] == pytest.approx(16.4)
    assert stats["elapsed_sec"] == pytest.approx(6.4)
    assert stats["fps"] == round(63 / 6.4, 2)
    assert stats["capture_ms"]["max"] == 99.5  # Exact max even with reservoir sampling
    cap_sampling = stats["latency_sampling"]["metrics"]["capture_ms"]
    assert cap_sampling == {"count": 64, "sampled": 20, "exact": False}
    det_sampling = stats["latency_sampling"]["metrics"]["detect_ms"]
    assert det_sampling == {"count": 20, "sampled": 20, "exact": True}


def test_old_completed_executor_row_does_not_pin_an_unlimited_run(tmp_path):
    first = {"frame": 1, "time": 1., "execute_at": 1., "execute_done": 1.2}
    actor = SimpleNamespace(processing=first)
    journal = PatrolJournal(tmp_path, executor=actor, keep_recent=3, batch_size=7)
    journal.append(first)
    for frame in range(2, 94):
        journal.append(dict(frame=frame, time=float(frame)))
    deadline = time.monotonic() + 2.
    while not journal.shards and time.monotonic() < deadline:
        time.sleep(.01)
    streamed = bool(journal.shards)
    info = journal.finish()
    assert streamed and info["persisted_rows"] == 93
    assert all(s["count"] <= 7 for s in journal.shards)


@pytest.mark.parametrize("sharded", [False, True])
def test_recent_map_memory_can_read_both_log_formats(tmp_path, sharded):
    import cv2
    from tools.patrol_setup import PatrolSetup

    folder = tmp_path / "record_1"
    folder.mkdir()
    assert cv2.imwrite(str(folder / "1.jpg"), np.zeros((10, 10, 3), np.uint8))
    rows = [dict(frame=1, reason="explore", patrol_bounds={"state": "inside", "xy": [39, 55]}),
            dict(frame=2, reason="direct", patrol_bounds={"state": "inside", "xy": [52, 50]})]
    meta = dict(patrol_bounds=dict(profile="p", character="c", bounds={"y": 54}), rows=rows)
    if sharded:
        journal = PatrolJournal(folder)
        for row in rows:
            journal.append(row)
        journal.finish()
        meta.update(rows_storage=ROWS_STORAGE_FORMAT, row_shards=journal.shards, rows=[], row_count=2)
    (folder / "trial.json").write_text(json.dumps(meta))
    setup = SimpleNamespace(profile="p", character="c", sample=object(), marks=None, terrain=None,
                            bounds=SimpleNamespace(y=53, height_tolerance=3, left=21, right=58),
                            reader=Mock(same_map=Mock(return_value=True)))
    assert PatrolSetup.load_reference(setup, tmp_path) == dict(record=folder.name, samples=1)
    assert setup.reference == [(39, 55)]


def test_journal_reader_validation_errors(tmp_path):
    shard_dir = tmp_path / "rows"
    shard_dir.mkdir()
    shard = shard_dir / "part-000001.jsonl"
    shard.write_text('{"frame":1}\n', encoding="utf8")

    bad_count = tmp_path / "bad_count.json"
    bad_count.write_text(json.dumps({
        "rows_storage": ROWS_STORAGE_FORMAT,
        "row_count": 2,
        "row_shards": [{"file": "rows/part-000001.jsonl", "count": 2}],
        "rows": [],
    }), encoding="utf8")
    with pytest.raises(ValueError, match="count mismatch"):
        load_trial_rows(bad_count)

    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({
        "rows_storage": ROWS_STORAGE_FORMAT,
        "row_count": 1,
        "row_shards": [{"file": "rows/nope.jsonl", "count": 1}],
        "rows": [],
    }), encoding="utf8")
    with pytest.raises(FileNotFoundError):
        load_trial_rows(missing)

    escape = tmp_path / "escape.json"
    escape.write_text(json.dumps({
        "rows_storage": ROWS_STORAGE_FORMAT,
        "row_count": 1,
        "row_shards": [{"file": "../outside.jsonl", "count": 1}],
        "rows": [],
    }), encoding="utf8")
    with pytest.raises(ValueError, match="escapes base directory"):
        load_trial_rows(escape)

    nan_shard = shard_dir / "nan.jsonl"
    nan_shard.write_text('{"frame":1,"x":NaN}\n', encoding="utf8")
    nan_trial = tmp_path / "nan.json"
    nan_trial.write_text(json.dumps({
        "rows_storage": ROWS_STORAGE_FORMAT,
        "row_count": 1,
        "row_shards": [{"file": "rows/nan.jsonl", "count": 1}],
        "rows": [],
    }), encoding="utf8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        load_trial_rows(nan_trial)
