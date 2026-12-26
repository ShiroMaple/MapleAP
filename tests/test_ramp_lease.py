"""Offline cross-module regressions for ramp lease renewal and short-release conflicts."""
from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.patrol_bounds import Bounds
from src.decision.v09 import ROOT, command, locate
from src.scene.support import RampSupport, Support
from tools import patrol_setup, trial_v14

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)
TAIL_DIR = ROOT / "tests/fixtures/recordings_assassin/run_20261223_161528"


def _assassin_profile():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)


def _sample(x=41.5, y=105.5, map_id="grass_ramp"):
    from types import SimpleNamespace

    return SimpleNamespace(crop=np.zeros((220, 167, 3), np.uint8), xy=(x, y), signature=map_id)


class _FakeReader:
    def __init__(self, sample=None):
        self.sample = _sample() if sample is None else sample

    def read(self, frame):
        return self.sample

    def same_map(self, ref, other):
        return ref is not None and other is not None and ref.signature == other.signature


def _make_pair(*, clock_fn=None, bind_bounds=False, start_xy=(41.5, 105.5)):
    profile = _assassin_profile()
    profile["keybindings"] = dict(profile["keybindings"])
    profile["keybindings"].pop("timed_buffs", None)
    pipe_cls, ex_cls, _ = trial_v14.variant()
    pipe = pipe_cls(
        profile,
        (600, 616),
        Mock(waiting=False),
        executing=True,
        floor_strategy="same",
    )
    pipe.discovery.active_poses = pipe.probe.poses
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 300.0)
    pipe.route.phase, pipe.route.home = "combat", 574
    keys = Mock()
    clock = clock_fn if clock_fn is not None else Mock(return_value=0.0)
    ex = ex_cls(
        keys,
        profile["keybindings"],
        TIMING,
        pipe.policy.cfg,
        lambda: None,
        500.0,
        25.0,
        clock=clock,
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    reader = None
    if bind_bounds:
        pb_opts = patrol_setup.settings(profile, "same")
        reader = _FakeReader(_sample(*start_xy))
        setup = patrol_setup.PatrolSetup.__new__(patrol_setup.PatrolSetup)
        setup.profile = profile["profile_name"]
        setup.character = profile["loadout"]["character"]["character"]
        setup.options = pb_opts
        setup.reader = reader
        setup.sample = _sample(*start_xy)
        setup.bounds = Bounds(6.0, 62.0, 105.5, 2.0)
        setup._patrol = None
        setup.bind(pipe, np.zeros((796, 1366, 3), np.uint8))
    return pipe, ex, keys, reader, profile


def _synthetic_ramp():
    base = Support(
        dict(
            plate_offset=10, contrast=28, window=11, votes=7, bridge=8,
            min_span=48, settle_frames=2, history=5,
        ),
        (),
    )
    tile = np.random.default_rng(7).integers(1, 255, (64, 80), dtype=np.uint8)
    options = dict(
        score=0.8, occluded_score=0.25, detail_gain=8,
        top=0, rise=48, tolerance=4, run=[0, 80], anchors=[-35, 115],
    )
    detector = RampSupport(base, options, tile)
    frame = np.zeros((210, 800, 3), np.uint8)
    frame[80:, 40:360] = 200
    frame[128:, 440:760] = 200
    frame[80:144, 360:440] = tile[:, :, None]
    return detector, frame


def _move_row(frame_no, at, x, feet, *, left=96, right=950, side="left", reason="explore", facing="left", **extra):
    row = dict(
        frame=frame_no,
        time=at,
        phase="combat",
        position=(x, feet + 10),
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet),
        camera=dict(view="stable"),
        travel=False,
        supply=None,
        ramp=True,
        **command(side, reason, side),
    )
    row.update(extra)
    return row


def test_ramp_span_is_readonly_and_preserves_flat_span_semantics():
    detector, frame = _synthetic_ramp()
    # Flat-only probe stays isolated (never merges across the ramp into 40..760).
    assert detector.span(frame, 400, 104) == detector.original.span(frame, 400, 104)
    assert detector.span(frame, 400, 104) != (40, 760)
    assert detector.span(frame, 455, 128) == detector.original.span(frame, 455, 128)
    before_bounds = list(detector.bounds)
    before_level = detector.level
    expected = (detector.original.span(frame, 100, 80)[0], detector.original.span(frame, 455, 128)[1])
    assert expected == (42, 760)
    assert detector.ramp_span(frame, 400, 104) == expected
    assert detector.ramp_span(frame, 455, 128) == expected
    # Read-only: no mutation of support state.
    assert list(detector.bounds) == before_bounds
    assert detector.level == before_level
    assert detector.surface is None
    assert detector.levels is None
    # Occlusion clamps visible ramp span; missing anchor returns None.
    detector.options["occlusions"] = [[0, 75, 180, 140]]
    assert detector.ramp_span(frame, 400, 104) == (180, expected[1])
    broken = frame.copy()
    broken[:, 40:360] = 0
    assert detector.ramp_span(broken, 400, 104) is None
    # Partially occluded ramp tile requires matching world offset.
    occluded = frame.copy()
    occluded[80:124, 360:440] = 0
    detector.options["occlusions"] = []
    assert detector.ramp_span(occluded, 400, 104) is None
    for _ in range(2):
        detector.update(frame, dict(state="moving", screen=(455, 138)), (0, 0))
    assert detector.ramp_span(occluded, 400, 104, (0, 0)) == expected
    assert detector.ramp_span(occluded, 400, 104, (10, 0)) is None


@pytest.mark.parametrize("tail_name", ["tail_2751.jpg", "tail_2756.jpg", "tail_2772.jpg", "tail_2791.jpg"])
def test_tail_frames_renew_left_lease_without_relaxing_flat_probe(monkeypatch, tail_name):
    path = TAIL_DIR / tail_name
    if not path.is_file():
        pytest.skip(f"Missing tail frame: {path}")
    img = cv2.imread(str(path))
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _, profile = _make_pair(clock_fn=clock, bind_bounds=True)
    channel = Mock()
    sup = pipe.scene.support
    pos = locate(img, profile)
    feet = pos[1] - sup.cfg.plate_offset
    # Rope/landing flat span() retains original behavior: truncated at 451 or None on incline.
    flat = sup.span(img, pos[0], feet)
    if tail_name == "tail_2751.jpg":
        assert flat is not None and flat[0] > 400
    else:
        assert flat is None
    before_bounds, before_level = list(sup.bounds), sup.level
    assert sup.ramp_span(img, pos[0], feet, (0, 0)) == (95, 950)
    assert list(sup.bounds) == before_bounds and sup.level == before_level

    pipe.scene.plate = Mock(head_only=False)
    pipe.pose.read = Mock(return_value="left")
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (pos, 0.99))

    r1 = _move_row(1, 1.000, pos[0], feet, left=96, right=950, side="left")
    clock.return_value = 1.040
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.000, 90.0) == "left"
    assert ex.held == "left"
    clock.return_value = 1.090
    res = pipe.move_lease.verify_and_renew(pipe, img, 1.050, clock=clock)
    assert res == "renewed"
    assert ex.held == "left"
    assert ex.until == pytest.approx(1.050 + pipe.policy.cfg.grace)
    trace = pipe.move_lease.consume_trace()
    assert trace["status"] == "renewed"
    assert trace["source"] == "nameplate_and_ramp"
    keys.key_up.assert_not_called()


def test_tail_frame_preserves_edge_cliff_stale_and_minimap_vetoes(monkeypatch):
    path = TAIL_DIR / "tail_2756.jpg"
    if not path.is_file():
        pytest.skip(f"Missing tail frame: {path}")
    img = cv2.imread(str(path))
    channel = Mock()

    # 1. Broken upper flat (real cliff/missing ramp anchor) -> lost_support veto.
    clock = Mock(return_value=0.0)
    pipe, ex, keys, reader, profile = _make_pair(clock_fn=clock, bind_bounds=True)
    pos = locate(img, profile)
    feet = pos[1] - pipe.scene.support.cfg.plate_offset
    pipe.scene.plate = Mock(head_only=False)
    pipe.pose.read = Mock(return_value="left")
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (pos, 0.99))
    r1 = _move_row(1, 1.000, pos[0], feet)
    clock.return_value = 1.040
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.000, 90.0) == "left"
    broken = img.copy()
    broken[500:540, 100:400] = 0
    clock.return_value = 1.090
    assert pipe.move_lease.verify_and_renew(pipe, broken, 1.050, clock=clock) == "lost_support"
    assert ex.held is None
    keys.key_up.assert_called_once()

    # 2. Stale frame -> stale_frame veto.
    clock = Mock(return_value=0.0)
    pipe2, ex2, keys2, _, _ = _make_pair(clock_fn=clock, bind_bounds=True)
    pipe2.scene.plate = Mock(head_only=False)
    pipe2.pose.read = Mock(return_value="left")
    clock.return_value = 1.040
    ex2.publish(r1, channel)
    assert ex2.apply(r1, 1.000, 90.0) == "left"
    clock.return_value = 1.350
    assert pipe2.move_lease.verify_and_renew(pipe2, img, 1.050, clock=clock) == "stale_frame"
    assert ex2.held is None
    keys2.key_up.assert_called_once()

    # 3. Minimap yellow dot out of bounds / lost -> patrol_limit veto.
    clock = Mock(return_value=0.0)
    pipe3, ex3, keys3, reader3, _ = _make_pair(clock_fn=clock, bind_bounds=True)
    pipe3.scene.plate = Mock(head_only=False)
    pipe3.pose.read = Mock(return_value="left")
    clock.return_value = 1.040
    ex3.publish(r1, channel)
    assert ex3.apply(r1, 1.000, 90.0) == "left"
    reader3.sample = None
    clock.return_value = 1.090
    assert pipe3.move_lease.verify_and_renew(pipe3, img, 1.050, clock=clock) == "patrol_limit"
    assert ex3.held is None
    keys3.key_up.assert_called_once()


def test_real_ramp_edge_and_narrow_auth_span_and_late_ramp_check(monkeypatch):
    detector, frame = _synthetic_ramp()

    # 1. Near the real left edge of the ramp (x=80, left=40 -> 40px <= margin 64) -> track_edge.
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _, _ = _make_pair(clock_fn=clock)
    pipe.scene.support = detector
    pipe.scene.plate = Mock(head_only=False)
    pipe.pose.read = Mock(return_value="left")
    channel = Mock()
    r_edge = _move_row(1, 1.000, 120, 80, left=40, right=760)
    clock.return_value = 1.040
    ex.publish(r_edge, channel)
    assert ex.apply(r_edge, 1.000, 90.0) == "left"
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: ((95, 90), 0.99))
    clock.return_value = 1.090
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.050, clock=clock) == "track_edge"
    assert ex.held is None
    keys.key_up.assert_called_once()

    # 2. Narrower auth.span (e.g. rock_span cut right at 360) cannot be expanded by ramp_span (40..760).
    clock = Mock(return_value=0.0)
    pipe2, ex2, keys2, _, _ = _make_pair(clock_fn=clock)
    pipe2.scene.support = detector
    pipe2.scene.plate = Mock(head_only=False)
    pipe2.pose.read = Mock(return_value="left")
    r_rock = _move_row(1, 1.000, 430, 118, left=40, right=760, rock_span=(360, 760))
    clock.return_value = 1.040
    ex2.publish(r_rock, channel)
    assert ex2.apply(r_rock, 1.000, 90.0) == "left"
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: ((422, 128), 0.99))
    clock.return_value = 1.090
    assert pipe2.move_lease.verify_and_renew(pipe2, frame, 1.050, clock=clock) == "track_edge"
    assert ex2.held is None
    keys2.key_up.assert_called_once()

    # 3. Clock advancing past grace during ramp_span still vetos stale_frame.
    now = [1.040]
    pipe3, ex3, keys3, _, _ = _make_pair(clock_fn=lambda: now[0])
    pipe3.scene.support = detector
    pipe3.scene.plate = Mock(head_only=False)
    pipe3.pose.read = Mock(return_value="left")
    orig_ramp_span = detector.ramp_span

    def slow_ramp_span(*args, **kwargs):
        res = orig_ramp_span(*args, **kwargs)
        now[0] = 1.350
        return res

    monkeypatch.setattr(detector, "ramp_span", slow_ramp_span)
    r_ok = _move_row(1, 1.000, 460, 128, left=40, right=760)
    ex3.publish(r_ok, channel)
    assert ex3.apply(r_ok, 1.000, 90.0) == "left"
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: ((452, 138), 0.99))
    now[0] = 1.090
    assert pipe3.move_lease.verify_and_renew(pipe3, frame, 1.050, clock=lambda: now[0]) == "stale_frame"
    assert ex3.held is None
    keys3.key_up.assert_called_once()


def test_short_release_conflict_reevaluates_logs_and_caps_stall(caplog):
    caplog.set_level(logging.WARNING, logger="MSAP.TrialV14")
    pipe, ex, _, _, _ = _make_pair(clock_fn=Mock(return_value=0.0))
    pipe.search.leg = ("left", 466, 0.0)
    pipe.search._leg_side = "left"
    pipe.search._leg_anchor = 466
    pipe.search._leg_started_at = 0.0
    pipe.search._leg_closed = 0.25
    pipe.search._progress_closed = 0.25

    def emit_short(seq, t, reason="lost_support", side="left", hold=0.008):
        pipe.explore_events.put(("start", seq, side, t, "explore"))
        pipe.explore_events.put(("stop", seq, side, t + hold, reason))

    def tick(t, x=466, side="left", review=None, reason="explore", action=None):
        row = _move_row(int(t * 100), t, x, 565, side=side, reason=reason, facing=side)
        if action is not None:
            row["action"] = action
        if review is not None:
            row["track_renew"] = review
        stalled = pipe.search.check_stall(row, t, (0, 0))
        if stalled:
            pipe.stop(pipe.search.fault)
        if row.get("reason") == "move_conflict_recheck" and pipe.move_lease is not None:
            pipe.move_lease.clear_auth()
        return row, stalled

    # Seed an active MoveAuth so we verify re-evaluation clears stale auth.
    pipe.move_lease.publish_auth(
        _move_row(0, 0.95, 466, 565),
        cfg=pipe.cfg["walk_smoothing"],
        grace=pipe.policy.cfg.grace,
        margin=pipe.policy.cfg.margin,
        search_buffer=pipe.search.buffer,
    )
    assert pipe.move_lease._auth is not None

    # First 2 short veto releases do not trigger yet.
    for i in range(1, 3):
        emit_short(i, 1.0 + i * 0.05)
        r, stalled = tick(1.0 + i * 0.05 + 0.02)
        assert not stalled and r["action"] == "left" and "move_conflict" not in r

    # 3rd consecutive short veto release with no displacement triggers re-eval,
    # clears auth, logs correlation, and keeps stall timers intact.
    pipe.search.next_scan = 999.0
    emit_short(3, 1.15, reason="track_edge", hold=0.011)
    review = dict(status="veto", reason="track_edge", evidence="hard_veto", source="support", at=1.16, auth_at=1.15)
    r3, stalled3 = tick(1.17, review=review)
    assert not stalled3
    assert r3["action"] == "pause" and r3["reason"] == "move_conflict_recheck"
    assert pipe.move_lease._auth is None
    assert pipe.search.next_scan == float("-inf")
    assert pipe.search._leg_closed == pytest.approx(0.25 + 0.008 + 0.008 + 0.011)
    assert pipe.search._progress_closed == pytest.approx(0.25 + 0.008 + 0.008 + 0.011)
    assert r3["move_conflict"]["action"] == "reevaluate"
    assert r3["move_conflict"]["rechecks"] == 1
    assert r3["move_conflict"]["review"]["reason"] == "track_edge"
    assert "move_conflict action=reevaluate" in caplog.text

    # 2nd streak (recheck 2/2) also re-evaluates; direction flip without progress does NOT reset cap.
    for i, seq in enumerate((4, 5, 6)):
        emit_short(seq, 1.25 + i * 0.05, side="right", reason="lost_support")
        r, stalled = tick(1.25 + i * 0.05 + 0.02, x=464, side="right")
    assert not stalled and r["move_conflict"]["rechecks"] == 2 and r["action"] == "pause"

    assert pipe.search.direction == "left"
    # A third streak cannot manufacture a stall from a few milliseconds of input.
    for i, seq in enumerate((7, 8, 9)):
        emit_short(seq, 1.45 + i * 0.05, side="left", reason="lost_support")
        r, stalled = tick(1.45 + i * 0.05 + 0.02, x=464, side="left")
    assert not stalled and not pipe.stop_reason
    assert r["move_conflict"]["action"] == "defer_to_stall_timer"
    pipe.explore_events.put(("start", 10, "left", 1.7, "explore"))
    _, stalled = tick(1.7 + pipe.search.options["stalled_sec"] + .01)
    assert stalled and pipe.stop_reason == "exploration_stalled"


def test_short_release_conflict_resets_on_progress_long_hold_and_ignores_safety_utility():
    pipe, _, _, _, _ = _make_pair()

    # Non-conflict stop reasons (buff, local_attack, focus) never trigger conflict re-eval.
    for seq, why in enumerate(("buff", "local_attack", "focus"), start=1):
        pipe.explore_events.put(("start", seq, "left", 1.0 + seq * 0.05, "explore"))
        pipe.explore_events.put(("stop", seq, "left", 1.0 + seq * 0.05 + 0.005, why))
        r = _move_row(seq, 1.0 + seq * 0.05 + 0.02, 466, 565)
        assert not pipe.search.check_stall(r, 1.0 + seq * 0.05 + 0.02, (0, 0))
        assert "move_conflict" not in r

    # 2 short veto releases followed by a real long hold reset the streak.
    for seq in (4, 5):
        pipe.explore_events.put(("start", seq, "left", 2.0 + seq * 0.05, "explore"))
        pipe.explore_events.put(("stop", seq, "left", 2.0 + seq * 0.05 + 0.006, "lost_support"))
        pipe.search.check_stall(_move_row(seq, 2.0 + seq * 0.05 + 0.02, 466, 565), 2.0 + seq * 0.05 + 0.02, (0, 0))
    pipe.explore_events.put(("start", 6, "left", 2.40, "explore"))
    pipe.explore_events.put(("stop", 6, "left", 2.52, "track_edge"))
    r = _move_row(6, 2.55, 466, 565)
    assert not pipe.search.check_stall(r, 2.55, (0, 0))
    assert pipe.search._conflict_count == 0

    # Trigger 1 recheck, then move >= min_progress_px (12px) -> clears recheck counter.
    for seq in (7, 8, 9):
        pipe.explore_events.put(("start", seq, "left", 3.0 + seq * 0.05, "explore"))
        pipe.explore_events.put(("stop", seq, "left", 3.0 + seq * 0.05 + 0.006, "lost_support"))
        pipe.search.check_stall(_move_row(seq, 3.0 + seq * 0.05 + 0.02, 466, 565), 3.0 + seq * 0.05 + 0.02, (0, 0))
    assert pipe.search._conflict_rechecks == 1
    assert not pipe.search.check_stall(_move_row(10, 3.60, 450, 565), 3.60, (0, 0))
    assert pipe.search._conflict_rechecks == 0

    # Supply frames are never overridden by conflict handling.
    for seq in (11, 12, 13):
        pipe.explore_events.put(("start", seq, "left", 4.0 + seq * 0.05, "explore"))
        pipe.explore_events.put(("stop", seq, "left", 4.0 + seq * 0.05 + 0.006, "lost_support"))
    sup_row = _move_row(14, 4.80, 450, 565, supply="potion_hp")
    assert not pipe.search.check_stall(sup_row, 4.80, (0, 0))
    assert sup_row["supply"] == "potion_hp" and "move_conflict" not in sup_row
