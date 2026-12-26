"""Offline unit tests for short-term per-platform minimap terrain memory."""
import ast
import json
from pathlib import Path

import pytest

from src.decision.platform_memory import PlatformMemory

MODULE_PATH = Path(__file__).resolve().parents[1] / "src/decision/platform_memory.py"


def _assert_json_safe(out):
    assert json.loads(json.dumps(out)) == out
    assert out["authorized"] is False
    assert isinstance(out["verified"], bool)
    assert out["kind"] in ("unknown", "flat", "slope", "blocked")


def test_instances_are_independent_and_no_disk_io():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned = {"open", "io", "os", "pathlib", "sqlite3", "pickle", "shelve", "shutil"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(alias.name.split(".")[0] in banned for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open"

    a = PlatformMemory()
    b = PlatformMemory()
    a.seed([(50, 100), (54, 96)])
    assert a.observe(1.0, (50, 100))["kind"] == "slope"
    assert a.observe(1.0, (50, 100))["verified"] is False
    out_b = b.observe(1.0, (50, 100))
    _assert_json_safe(out_b)
    assert out_b["kind"] == "unknown"
    assert out_b["verified"] is False


def test_invalid_settings_and_missing_dot_or_bad_time():
    with pytest.raises(ValueError):
        PlatformMemory(ttl_sec=0)
    with pytest.raises(ValueError):
        PlatformMemory(max_segments=0)

    mem = PlatformMemory()
    out = mem.observe(0.0, None, steep=True, blocked=True)
    _assert_json_safe(out)
    assert out["kind"] == "unknown"
    assert out["verified"] is False
    assert out["steep"] is True and out["blocked"] is True

    bad = mem.observe(float("nan"), (50, 100))
    _assert_json_safe(bad)
    assert bad["kind"] == "unknown" and bad["verified"] is False


def test_visual_and_blocked_alone_never_verify_nor_jitter_or_in_place_jump():
    mem = PlatformMemory(ttl_sec=10.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        out = mem.observe(t, (50.0, 100.0), steep=True, blocked=True)
        _assert_json_safe(out)
        assert out["kind"] == "slope"
        assert out["verified"] is False
        assert out["hits"] == 0

    # Sub-pixel horizontal jitter and vertical hop in place must not verify.
    out = mem.observe(2.0, (50.4, 96.0), steep=True)
    assert out["verified"] is False and out["hits"] == 0

    # Blocked without steep stays unverified blocked.
    mem2 = PlatformMemory()
    out2 = mem2.observe(0.0, (20.0, 100.0), blocked=True)
    _assert_json_safe(out2)
    assert out2["kind"] == "blocked" and out2["verified"] is False and out2["blocked"] is True


def test_live_motion_infers_then_verifies_slope_and_accumulates_subpixel_steps():
    mem = PlatformMemory(ttl_sec=15.0)
    assert mem.observe(0.0, (50.0, 100.0))["kind"] == "unknown"
    # Sub-pixel steps accumulate until anchor displacement reaches min_dx.
    assert mem.observe(0.1, (50.5, 99.5))["kind"] == "unknown"
    first = mem.observe(0.2, (51.0, 99.0))
    _assert_json_safe(first)
    assert first["kind"] == "slope"
    assert first["verified"] is False
    assert first["hits"] == 1
    assert first["dy"] == -1.0

    # Reverse traversal confirms the same normalized slope segment.
    second = mem.observe(0.4, (50.0, 100.0))
    _assert_json_safe(second)
    assert second["kind"] == "slope"
    assert second["verified"] is True
    assert second["hits"] == 2
    assert second["dy"] == -1.0
    assert second["span"] == [50.0, 51.0]


def test_visual_hint_confirmed_by_actual_height_change():
    mem = PlatformMemory(ttl_sec=15.0)
    hint = mem.observe(0.0, (50.0, 100.0), steep=True)
    assert hint["kind"] == "slope" and hint["verified"] is False and hint["source"] == "visual"
    confirmed = mem.observe(0.4, (53.0, 97.0))
    _assert_json_safe(confirmed)
    assert confirmed["kind"] == "slope"
    assert confirmed["verified"] is True
    assert confirmed["source"] == "mixed"
    assert confirmed["span"] == [50.0, 53.0]
    assert confirmed["dy"] == -3.0


def test_seed_is_unverified_partial_verification_only_covers_walked_span_and_rejects_noise():
    mem = PlatformMemory(ttl_sec=20.0)
    mem.seed([
        (58, 92), (50, 100), (50, 100.2), (54, 96),
        (float("nan"), 100), (True, 100), ("bad", 1), None,
        (90, 100), (92, 130),  # vertical cliff jump must be ignored
    ])
    ref = mem.observe(1.0, (50.0, 100.0))
    _assert_json_safe(ref)
    assert ref["kind"] == "slope"
    assert ref["verified"] is False
    assert ref["source"] == "seed"

    # Walking [50, 54] verifies ONLY [50, 54], not the unwalked [54, 58] tail.
    walked = mem.observe(1.5, (54.0, 96.0))
    _assert_json_safe(walked)
    assert walked["kind"] == "slope"
    assert walked["verified"] is True
    assert walked["source"] == "mixed"
    assert walked["span"] == [50.0, 54.0]

    tail = mem.observe(1.6, (58.0, 92.0))
    assert tail["kind"] == "slope" and tail["verified"] is True

    # Reset and verify querying unwalked tail directly (via gap jump, no walk) stays unverified.
    mem2 = PlatformMemory(ttl_sec=20.0)
    mem2.seed([(50, 100), (54, 96), (58, 92)])
    assert mem2.observe(1.0, (50.0, 100.0))["verified"] is False
    assert mem2.observe(1.5, (54.0, 96.0))["verified"] is True
    # Jumping past max_gap_sec to unwalked x=58 must not verify [54, 58].
    tail_unwalked = mem2.observe(8.0, (58.0, 92.0))
    _assert_json_safe(tail_unwalked)
    assert tail_unwalked["kind"] == "slope"
    assert tail_unwalked["verified"] is False
    assert tail_unwalked["source"] == "seed"


def test_contradicting_live_movement_invalidates_seed_and_old_slope():
    mem = PlatformMemory(ttl_sec=20.0)
    mem.seed([(50, 100), (54, 96)])
    assert mem.observe(0.0, (50.0, 100.0))["kind"] == "slope"
    flat1 = mem.observe(0.5, (54.0, 100.0))
    _assert_json_safe(flat1)
    assert flat1["kind"] == "flat" and flat1["verified"] is False
    flat2 = mem.observe(1.0, (50.0, 100.0))
    assert flat2["kind"] == "flat" and flat2["verified"] is True

    # Opposite slope replaces prior verified slope as unverified until repeated.
    mem2 = PlatformMemory(ttl_sec=20.0)
    mem2.observe(0.0, (50.0, 100.0))
    mem2.observe(0.5, (54.0, 96.0))
    assert mem2.observe(1.0, (50.0, 100.0))["verified"] is True
    opp = mem2.observe(1.5, (54.0, 104.0))
    _assert_json_safe(opp)
    assert opp["kind"] == "slope" and opp["verified"] is False and opp["dy"] == 4.0


def test_timeout_clears_live_visual_and_seed_and_standing_does_not_renew():
    mem = PlatformMemory(ttl_sec=10.0)
    mem.seed([(60, 100), (64, 96)])
    mem.observe(0.0, (50.0, 100.0))
    mem.observe(0.5, (54.0, 96.0))
    assert mem.observe(1.0, (50.0, 100.0))["verified"] is True

    # Standing still at t=9.0 must NOT extend TTL beyond 1.0 + 10.0 = 11.0.
    still = mem.observe(9.0, (50.0, 100.0))
    assert still["verified"] is True and still["age_sec"] == 8.0

    expired = mem.observe(11.1, (50.0, 100.0))
    _assert_json_safe(expired)
    assert expired["kind"] == "unknown" and expired["verified"] is False

    # Break anchor before probing the old seed position so movement is not synthesized.
    assert mem.observe(11.2, None)["kind"] == "unknown"
    seed_expired = mem.observe(11.3, (60.0, 100.0))
    assert seed_expired["kind"] == "unknown" and seed_expired["verified"] is False

    # Visual steep hint also expires after ttl_sec without re-observation.
    arrived_steep = mem.observe(12.0, (70.0, 100.0), steep=True)
    assert arrived_steep["kind"] == "slope" and arrived_steep["verified"] is False
    assert mem.observe(22.1, (70.0, 100.0))["kind"] == "unknown"

    # Backward clock jump clears stale memory.
    mem.observe(23.0, (50.0, 100.0))
    mem.observe(23.5, (54.0, 96.0))
    assert mem.observe(24.0, (50.0, 100.0))["verified"] is True
    reset = mem.observe(1.0, (50.0, 100.0))
    assert reset["kind"] == "unknown" and reset["verified"] is False


def test_large_jumps_and_height_mismatch_do_not_create_or_match_slope():
    mem = PlatformMemory(ttl_sec=15.0)
    mem.observe(0.0, (50.0, 100.0))
    # Too large vertical jump (different floor) must not create a slope.
    assert mem.observe(0.5, (52.0, 120.0))["kind"] == "unknown"
    # Too large horizontal jump must not bridge across a gap.
    assert mem.observe(1.0, (80.0, 118.0))["kind"] == "unknown"
    # Verified slope at y=100..96 must not match dot at y=130.
    mem.observe(2.0, (30.0, 100.0))
    mem.observe(2.5, (34.0, 96.0))
    assert mem.observe(3.0, (30.0, 100.0))["verified"] is True
    other_floor = mem.observe(3.5, (32.0, 130.0))
    assert other_floor["kind"] == "unknown" and other_floor["verified"] is False
