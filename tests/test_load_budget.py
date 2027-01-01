"""Offline pressure, preview and background roster scheduling checks."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.load_budget import LoadBudget
from src.vision.map_species import MapSpeciesProbe
from tools.patrol_worker import PatrolObserver


@pytest.fixture(autouse=True)
def normal_environment(monkeypatch):
    monkeypatch.delenv("MAPLEAP_LOAD_BUDGET", raising=False)


@pytest.mark.parametrize("grace", [100., 250., 500.])
def test_pressure_is_relative_with_hysteresis_and_gradual_recovery(grace):
    budget = LoadBudget()

    def feed(*fractions):
        return [budget.observe(f * grace, grace) for f in fractions]

    assert feed(.81, .5, .81, .85) == [0, 0, 0, 1]
    assert feed(.72, .73, .92, .97) == [1, 1, 1, 2]
    assert feed(*([.85] * 10)) == [2] * 10
    # A single busy frame interrupts the relief streak, including across levels.
    assert feed(.5, .5, .85, *([.6] * 6)) == [2] * 8 + [1]
    assert feed(*([.5] * 6)) == [1] * 5 + [0]
    assert feed(1.01) == [2]
    budget.reset()
    assert feed(.81) == [0]


@pytest.mark.parametrize("age,grace", [
    (None, 1), (float("inf"), 1), (-1, 1), (True, 1), (3, 0), (1, float("nan")),
])
def test_missing_or_invalid_timing_restores_default_scheduling(age, grace):
    budget = LoadBudget()
    assert budget.observe(100, 100) == 2
    assert budget.observe(age, grace) == 0


def test_budget_can_be_disabled_for_comparisons(monkeypatch):
    assert LoadBudget(enabled=False).observe(999, 100) == 0
    monkeypatch.setenv("MAPLEAP_LOAD_BUDGET", "0")
    disabled = LoadBudget()
    monkeypatch.delenv("MAPLEAP_LOAD_BUDGET")
    assert disabled.observe(999, 100) == 0
    assert LoadBudget().observe(999, 100) == 2


def test_preview_replaces_pending_frame_and_resumes_immediately_at_normal_rate():
    # There is no writer. Observe the encoder's one-slot output directly.
    checked = Event()
    now = 0.

    def clock():
        checked.set()
        return now

    obs = PatrolObserver(clock=clock, preview_interval=1., encoder=str)

    def take(expected):
        with obs._tx_cv:
            assert obs._tx_cv.wait_for(lambda: obs._preview_msg is not None, timeout=2.)
            assert obs._preview_msg == {"kind": "preview", "jpeg": expected}
            obs._preview_msg = None

    obs.start()
    try:
        obs.decision({"frame": 1}, "first")
        take("first")
        now = 1.
        checked.clear()
        obs.decision({"frame": 2, "timing": {"load_level": 2}}, "drop")
        assert checked.wait(2.)
        with obs._preview_cv:
            assert obs._pending_frame == "drop" and obs._preview_period == 4.
        now = 2.
        obs.decision({"frame": 3, "timing": {"load_level": 1}}, "newer")
        take("newer")
        now = 3.
        obs.decision({"frame": 4, "timing": {"load_level": 0}}, "normal")
        take("normal")
        assert [m["row"] for m in obs._decisions] == [{"frame": i} for i in range(1, 5)]
    finally:
        obs.close()
    assert not obs._previewer.is_alive()


def test_preview_pressure_does_not_affect_heartbeat_stop_or_execution():
    now = 0.
    obs = PatrolObserver(clock=lambda: now, heartbeat_timeout=1.)
    assert obs._handle_line(b"ping")
    row = {"frame": 2, "timing": {"load_level": 2}, "sent": "idle"}
    obs.decision(row, "image")
    obs.executed(row)
    assert obs._executions.pop() == {"kind": "execution", "row": {"frame": 2, "sent": "idle"}}
    for timing in (None, {"load_level": True}, {"load_level": 99}, "bad"):
        obs.decision({"timing": timing}, "other")
        assert obs._preview_period == obs._preview_interval
    now = 2.
    assert obs.stop_reason() == "interlock"
    assert obs._handle_line(b"ping") and obs.stop_reason() == "interlock"
    obs.close()


def _scanner(*, mixed=False, ttl=20., verified=1.5, batches=6):
    bg = []
    resident, watch = ("resident",), ("verified",)
    rotating = [(f"candidate_{i}",) for i in range(batches)]

    def match(image, poses, minimum):
        if image == "foreground":
            return [{"species": resident[0]}], []
        bg.append((image, [p[0] for p in poses]))
        return ([{"species": resident[0]}] if resident in poses else []), []

    names = {p[0] for p in rotating}
    probe = SimpleNamespace(
        poses=[resident, watch, *rotating], candidates=rotating, rotating_species=names,
        candidate_species=names - {"candidate_0"} if mixed else names,
        settings={"candidate_batch": 1, "min_fraction": .5}, identity=None,
        iou=.5, match_poses=match,
    )
    scanner = MapSpeciesProbe(probe, dict(discovery_interval_sec=.125, verified_interval_sec=verified,
                                          roster_ttl_sec=ttl))
    return scanner, bg


def _drive(level=None, *, foreground=True, cadence=.125, **kwargs):
    scanner, bg = _scanner(**kwargs)
    if level is not None:
        scanner.set_load_level(level)
    for i in range(120):
        scanner.begin_frame(i, i * cadence)
        if foreground:
            scanner.detect("foreground")
        assert scanner.scan_one() == scanner.interval
    return scanner, bg


@pytest.mark.parametrize("level", [1, 2])
def test_deferral_keeps_verified_schedule_and_round_robin_order(level):
    baseline, full = _drive()
    scanner, reduced = _drive(level)
    verify = [i for i, names in full if "verified" in names]
    assert verify == [i for i, names in reduced if "verified" in names]
    expected = [names for i, names in full if i not in verify]
    actual = [names for i, names in reduced if i not in verify]
    assert len(expected) > len(actual) > len(expected) // 2
    assert actual == expected[:len(actual)]
    assert scanner.stats()["candidate_deferrals"] == len(expected) - len(actual)
    assert baseline.stats()["active_species"] == scanner.stats()["active_species"] == ["resident"]
    assert scanner.calls == baseline.calls
    # Deferral may not advance the cursor or displace two eligible slots in a row.
    scanned = {i for i, _ in reduced}
    slots = [i in scanned for i, _ in full if i not in verify]
    assert all(a or b for a, b in zip(slots, slots[1:]))


@pytest.mark.parametrize("options", [
    {"foreground": False}, {"mixed": True}, {"ttl": 2.}, {"cadence": .5},
])
def test_no_deferral_without_live_evidence_or_rotation_headroom(options):
    baseline, full = _drive(**options)
    reduced, actual = _drive(2, **options)
    assert reduced.stats() == baseline.stats()
    assert actual == full


def test_recovery_and_stale_roster_restore_scanning_without_extending_ttl():
    scanner, bg = _scanner()
    scanner.set_load_level(2)
    for i in range(24):
        scanner.begin_frame(i, i * scanner.interval)
        scanner.detect("foreground")
        scanner.scan_one()
    assert scanner.candidate_deferrals > 0
    before = scanner.candidate_deferrals
    scanner.set_load_level(0)
    for i in range(24, 48):
        scanner.begin_frame(i, i * scanner.interval)
        scanner.scan_one()
    scanner.set_load_level(2)
    for i in range(48, 64):
        scanner.begin_frame(i, i * scanner.interval)
        scanner.scan_one()
    assert scanner.candidate_deferrals == before
    assert [i for i, _ in bg if i >= 24] == list(range(24, 64))
    scanner.begin_frame("expired", 23 * scanner.interval + scanner.ttl)
    assert not scanner.active_poses
    stopped = Event()
    stopped.set()
    assert scanner.scan_one(stopped) is None and bg[-1][0] == 63


@pytest.mark.parametrize("enabled,expected", [(True, 2), (False, 0)])
def test_scene_loop_only_sheds_optional_work_and_keeps_alerts_and_recording(monkeypatch, enabled, expected):
    from src.decision import scene_loop

    now = 0.
    monkeypatch.setattr(scene_loop, "monotonic", lambda: now)
    scanner, _ = _scanner()
    obs = PatrolObserver()
    actor = SimpleNamespace(
        stopped=Event(), hp_min=0., cfg=SimpleNamespace(grace=.2), halt=Mock(),
        publish=lambda row, queue: queue.publish(row),
    )
    prior_levels = []

    def step(image, at):
        nonlocal now
        prior_levels.append(scanner._load_level)
        now = at + actor.cfg.grace * 1.01
        loop.frames.publish((image + 1, at + 1., image + 1))
        return {"action": "pause", "reason": "late_scan"}

    health = Mock(return_value=100.)
    watch = SimpleNamespace(poll=Mock(side_effect=[False, False, True]))
    pipe = SimpleNamespace(stop_reason=None, step=step)
    loop = scene_loop.SceneLoop(actor, pipe, health, Mock(), appearance=watch, discovery=scanner, observer=obs)
    loop.load_budget = LoadBudget(enabled=enabled)
    loop.frames.publish((1, 1., 1))
    loop.decide()
    assert prior_levels == [0, expected]
    assert [row["timing"]["load_level"] for row in loop.rows] == [expected, expected]
    assert obs._preview_period == obs._preview_interval * 2 ** expected
    assert obs._pending_frame == 2 and len(obs._decisions) == 2
    assert loop.intents.get_nowait()["action"] == "pause"
    assert [loop.images.get_nowait(), loop.images.get_nowait()] == [(1, 1), (2, 2)]
    assert health.call_count == watch.poll.call_count == 3
    actor.halt.assert_called_once_with("appearance_alert")
    assert loop.stop_timing["frame"] == 3
    obs.close()
