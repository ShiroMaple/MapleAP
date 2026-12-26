"""Offline regressions for unexpected drop-off-platform recovery (home_return)."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.home_return import HomeReturn, home_return_settings
from src.decision.loadout import resolve
from src.decision.v09 import ROOT, command
from src.decision.walk_smoothing import LedgeFeedback
from src.scene.atlas_support import AtlasSupport
from src.scene.support import RampSupport
from tools import trial_v14

RECORD_020549 = ROOT / "tests/fixtures/recordings_assassin/record_20261223_020549"
HOME_CFG = {"enabled": True, "timeout_sec": 4.0, "max_attempts": 2}
SKY = (35, 30, 28)
BODY = (65, 110, 150)
LIP = (145, 200, 240)
WALL_CRACK = (38, 66, 95)


def _draw_floor(img, x0, x1, y_top, y_bot=720):
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    y_top, y_bot = max(0, y_top), min(img.shape[0], y_bot)
    img[y_top:y_bot, x0:x1] = BODY
    for x in range(x0, x1, 14):
        img[y_top + 4:y_bot, x:min(x1, x + 2)] = WALL_CRACK
    img[y_top:min(y_bot, y_top + 4), x0:x1] = LIP


def _make_pair(
    *,
    job="assassin",
    character="assassin_main",
    floor_strategy="same",
    home_return=HOME_CFG,
    ledge_enabled=True,
    clock_fn=None,
    with_executor=True,
):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(base, job, character, attack_key="jump+a" if job == "assassin" else None, execute=True)
    job_cfg = dict(profile["loadout"]["job"])
    if home_return is None:
        job_cfg.pop("home_return", None)
    else:
        job_cfg["home_return"] = dict(home_return)
    if not ledge_enabled and "ledge_move" in job_cfg:
        job_cfg["ledge_move"] = dict(job_cfg["ledge_move"], enabled=False)
    profile = dict(profile, loadout=dict(profile["loadout"], job=job_cfg))

    pipe_cls, ex_cls, _ = trial_v14.variant()
    clock = clock_fn or Mock(return_value=1.0)
    pipe = pipe_cls(profile, (579, 373), Mock(waiting=False), executing=False, floor_strategy=floor_strategy)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 300.0)
    pipe.route.phase = "combat"
    pipe.route.until = 300.0
    pipe.route.home = 363
    pipe.route.last_span = (58, 683, 363)
    pipe.route.deadline = 300.0
    pipe.route.ledge_feedback = LedgeFeedback(pipe.ledge_events)
    if not with_executor:
        return pipe, None, None
    keys = Mock()
    ex = ex_cls(
        keys,
        profile["keybindings"],
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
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
    return pipe, ex, keys


def _row(x=772, left=687, right=803, feet=423, facing="left", view="stable", at=1.0, frame=1644, **extra):
    row = dict(
        frame=frame,
        time=at,
        phase="combat",
        position=(x, feet + 10) if x is not None else None,
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet) if (x is not None and left is not None) else None,
        camera=dict(view=view),
        **command("wait", "cooldown", facing if facing in ("left", "right") else None),
    )
    row.update(extra)
    return row


def _drain_and_step(pipe, frame, row, at):
    pipe.route.step(pipe, row, frame, at)
    return row


# ---------------------------------------------------------------------------
# 1. Config loading, validation, and gating
# ---------------------------------------------------------------------------


def test_home_return_settings_validation():
    assert home_return_settings({}) is None
    assert home_return_settings({"home_return": None}) is None
    assert home_return_settings({"home_return": {"enabled": False, "timeout_sec": -1, "max_attempts": 0}}) is None
    assert home_return_settings({"home_return": HOME_CFG}) == {"enabled": True, "timeout_sec": 4.0, "max_attempts": 2}
    assert home_return_settings({"home_return": {"timeout_sec": 3, "max_attempts": 1}}) == {
        "enabled": True,
        "timeout_sec": 3.0,
        "max_attempts": 1,
    }
    for bad in (
        True,
        "yes",
        {"enabled": 1, "timeout_sec": 4.0, "max_attempts": 2},
        {"enabled": True, "timeout_sec": 0.0, "max_attempts": 2},
        {"enabled": True, "timeout_sec": -1.0, "max_attempts": 2},
        {"enabled": True, "timeout_sec": float("nan"), "max_attempts": 2},
        {"enabled": True, "timeout_sec": float("inf"), "max_attempts": 2},
        {"enabled": True, "timeout_sec": True, "max_attempts": 2},
        {"enabled": True, "timeout_sec": 4.0, "max_attempts": 0},
        {"enabled": True, "timeout_sec": 4.0, "max_attempts": -2},
        {"enabled": True, "timeout_sec": 4.0, "max_attempts": 1.5},
        {"enabled": True, "timeout_sec": 4.0, "max_attempts": True},
    ):
        with pytest.raises(ValueError):
            home_return_settings({"home_return": bad})


def test_home_return_gating_same_ledge_and_switch_only():
    pipe_on, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG, ledge_enabled=True)
    assert pipe_on.cfg.get("home_return") == HOME_CFG
    assert pipe_on.route.home_return is not None

    pipe_auto, _, _ = _make_pair(floor_strategy="auto", home_return=HOME_CFG, ledge_enabled=True)
    assert "home_return" not in pipe_auto.cfg
    assert pipe_auto.route.home_return is None

    pipe_no_ledge, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG, ledge_enabled=False)
    assert "home_return" not in pipe_no_ledge.cfg
    assert pipe_no_ledge.route.home_return is None

    pipe_off, _, _ = _make_pair(floor_strategy="same", home_return={"enabled": False, "timeout_sec": 4.0, "max_attempts": 2})
    assert "home_return" not in pipe_off.cfg
    assert pipe_off.route.home_return is None

    pipe_absent, _, _ = _make_pair(floor_strategy="same", home_return=None)
    assert "home_return" not in pipe_absent.cfg
    assert pipe_absent.route.home_return is None


def test_other_job_without_home_return_keeps_legacy_rebase():
    pipe, _, _ = _make_pair(job="magician", character="shiftgolf", floor_strategy="same", home_return=None)
    assert pipe.route.home_return is None
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.support.span = Mock(return_value=(60, 683))
    pipe.targets = Mock(return_value=[660])
    row = None
    for i, x in enumerate((771, 772, 772)):
        row = _row(x=x, left=687, right=803, feet=423, at=1.0 + i * 0.05, frame=1642 + i)
        _drain_and_step(pipe, frame, row, 1.0 + i * 0.05)
    assert row["reason"] == "occupied_landing"
    assert pipe.route.home == 423


def test_symmetric_left_edge_drop_returns_right():
    pipe, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG)
    pipe.route.last_span = (200, 825, 363)
    pipe.scene.support.span = Mock(return_value=(200, 825))
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, frame, _row(x=115, left=80, right=196, feet=423, facing="right", at=t, frame=i + 1), t)
    r = _drain_and_step(pipe, frame, _row(x=115, left=80, right=196, feet=423, facing="right", at=1.10, frame=3), 1.10)
    assert r["reason"] == "ledge_approach"
    assert r["action"] == "right"
    assert r["ledge_distance"] == 85
    pipe.ledge_events.put(("sent", r["ledge_token"], 1.12, 0.08, 1.20, "ledge_approach", {}))
    r_hop = _drain_and_step(pipe, frame, _row(x=150, left=80, right=196, feet=423, facing="right", at=1.25, frame=4), 1.25)
    assert r_hop["reason"] == "ledge_hop_up"
    assert r_hop["action"] == "right"
    pipe.ledge_events.put(("sent", r_hop["ledge_token"], 1.27, 0.18, 1.45, "ledge_hop", {}))
    _drain_and_step(pipe, frame, _row(x=240, left=200, right=825, feet=363, facing="right", at=1.50, frame=5), 1.50)
    r_ok = _drain_and_step(pipe, frame, _row(x=245, left=200, right=825, feet=363, facing="right", at=1.55, frame=6), 1.55)
    assert r_ok["reason"] == "home_return_landed"
    assert pipe.route.home == 363
    assert pipe.search.direction == "right"


# ---------------------------------------------------------------------------
# 2. Replay on record_20261223_020549 frames 1642-1644
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (RECORD_020549 / "1644.jpg").exists(), reason="local recording missing")
def test_record_020549_keeps_home_approaches_hops_and_returns_with_mobs():
    f1642 = cv2.imread(str(RECORD_020549 / "1642.jpg"))
    f1643 = cv2.imread(str(RECORD_020549 / "1643.jpg"))
    f1644 = cv2.imread(str(RECORD_020549 / "1644.jpg"))
    pipe, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG)
    pipe.targets = Mock(return_value=[660])  # monsters present!

    # Frames 1642 -> 1643 -> 1644 settle on the adjacent small ledge (687, 803, 423)
    r1642 = _drain_and_step(pipe, f1642, _row(x=771, left=687, right=799, feet=423, at=1.00, frame=1642), 1.00)
    r1643 = _drain_and_step(pipe, f1643, _row(x=772, left=687, right=801, feet=423, at=1.05, frame=1643), 1.05)
    assert r1642["reason"] == "confirm_landing"
    assert r1643["reason"] == "confirm_landing"

    r1644 = _drain_and_step(pipe, f1644, _row(x=772, left=687, right=803, feet=423, at=1.10, frame=1644), 1.10)
    assert pipe.stop_reason is None
    assert r1644["reason"] == "ledge_approach"
    assert r1644["action"] == "left"
    assert r1644["travel"] is True
    assert r1644["phase"] == "home_return"
    assert r1644["home_feet"] == 363
    assert r1644["ledge_distance"] == 89
    assert r1644["home_return"]["verify"] == "span"
    assert pipe.route.home == 363
    assert pipe.route.last_span == (58, 683, 363)

    # Executor sends the inward approach pulse.
    pipe.ledge_events.put(("sent", r1644["ledge_token"], 1.12, 0.08, 1.20, "ledge_approach", {}))

    # Character moved inward to x=735 (dist=52 <= tall_up_takeoff_px=56) -> ledge_hop_up!
    r_hop = _drain_and_step(pipe, f1644, _row(x=735, left=687, right=803, feet=423, at=1.25, frame=1645), 1.25)
    assert r_hop["reason"] == "ledge_hop_up"
    assert r_hop["action"] == "left"
    assert r_hop["phase"] == "ledge"
    assert r_hop["travel"] is True
    assert r_hop["ledge_dest"] == 363
    assert r_hop["ledge_token"] == r1644["ledge_token"] + 1
    assert r_hop["ledge_approach_feedback"][0]["status"] == "sent"

    # Await hop confirm until executor reports sent.
    r_wait = _drain_and_step(pipe, f1644, _row(x=735, left=687, right=803, feet=423, at=1.28, frame=1646), 1.28)
    assert r_wait["reason"] == "await_ledge_confirm"

    pipe.ledge_events.put(("sent", r_hop["ledge_token"], 1.30, 0.18, 1.48, "ledge_hop", {}))
    r_air = _drain_and_step(pipe, f1644, _row(x=None, left=None, right=None, feet=None, facing=None, at=1.35, frame=1647), 1.35)
    assert r_air["reason"] == "await_ledge"
    assert pipe.route.home_return.attempts == 1

    # Stable landing back on the original platform (58, 683, 363) restores combat & patrol.
    r_land1 = _drain_and_step(pipe, f1644, _row(x=650, left=58, right=683, feet=363, at=1.55, frame=1648), 1.55)
    assert r_land1["reason"] == "await_ledge"
    r_land2 = _drain_and_step(pipe, f1644, _row(x=646, left=58, right=683, feet=363, at=1.60, frame=1649), 1.60)
    assert r_land2["reason"] == "home_return_landed"
    assert r_land2["travel"] is False
    assert r_land2["phase"] == "combat"
    assert pipe.route.home == 363
    assert pipe.route.phase == "combat"
    assert pipe.route.home_return.active is False
    assert pipe.search.direction == "left"
    assert pipe.stop_reason is None


@pytest.mark.skipif(not (RECORD_020549 / "1644.jpg").exists(), reason="local recording missing")
def test_record_020549_disabled_falls_back_to_rebase_landing():
    f1642 = cv2.imread(str(RECORD_020549 / "1642.jpg"))
    f1643 = cv2.imread(str(RECORD_020549 / "1643.jpg"))
    f1644 = cv2.imread(str(RECORD_020549 / "1644.jpg"))
    pipe, _, _ = _make_pair(floor_strategy="same", home_return={"enabled": False, "timeout_sec": 4.0, "max_attempts": 2})
    _drain_and_step(pipe, f1642, _row(x=771, left=687, right=799, feet=423, at=1.00, frame=1642), 1.00)
    _drain_and_step(pipe, f1643, _row(x=772, left=687, right=801, feet=423, at=1.05, frame=1643), 1.05)
    r1644 = _drain_and_step(pipe, f1644, _row(x=772, left=687, right=803, feet=423, at=1.10, frame=1644), 1.10)
    assert r1644["reason"] == "rebase_landing"
    assert pipe.route.home == 423


# ---------------------------------------------------------------------------
# 3. detect_ledges verification, turn-around, and executor integration
# ---------------------------------------------------------------------------


def test_detect_ledges_verification_and_turn_before_hop():
    img = np.full((796, 1366, 3), SKY, dtype=np.uint8)
    _draw_floor(img, 200, 683, 360)
    _draw_floor(img, 683, 810, 420)
    pipe, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG)
    pipe.scene.support.span = Mock(return_value=None)  # force detect_ledges path

    for i, at in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, img, _row(x=772, left=683, right=810, feet=422, facing="right", at=at, frame=i + 1), at)
    r = _drain_and_step(pipe, img, _row(x=772, left=683, right=810, feet=422, facing="right", at=1.10, frame=3), 1.10)
    assert r["reason"] == "ledge_approach"
    assert r["action"] == "left"
    assert r["ledge_need_turn"] is True
    assert r["home_return"]["verify"] == "detect_ledges"


def test_executor_roundtrip_unexecuted_hop_and_approach_starvation():
    now = [1.00]
    pipe, ex, keys = _make_pair(floor_strategy="same", home_return=HOME_CFG, clock_fn=lambda: now[0])
    pipe.scene.support.span = Mock(return_value=(60, 683))
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # Settle on ledge at x=735 (already inside tall_up_takeoff_px=56) and emit ledge_hop_up.
    for i, t in enumerate((1.00, 1.05)):
        now[0] = t
        _drain_and_step(pipe, frame, _row(x=735, at=t, frame=i + 1), t)
    now[0] = 1.10
    r_hop = _drain_and_step(pipe, frame, _row(x=735, at=1.10, frame=3), 1.10)
    assert r_hop["reason"] == "ledge_hop_up"

    # Simulate executor rejecting hop due to recent cast recovery -> must NOT count attempt or lose home!
    ex.last_cast = 1.05
    ex.latest = r_hop
    now[0] = 1.12
    assert ex.apply(r_hop, 1.10, 80.0) == "ledge_cast_wait"
    assert keys.key_down.call_count == 0

    now[0] = 1.15
    r_retry = _drain_and_step(pipe, frame, _row(x=735, at=1.15, frame=4), 1.15)
    assert r_retry["reason"] == "home_return_retry"
    assert r_retry["ledge_unexecuted"] == "cast_recovery"
    assert pipe.route.home == 363
    assert pipe.route.last_span == (58, 683, 363)
    assert pipe.route.home_return.attempts == 0

    # Once cast recovery passes, executor actually sends left + jump and emits sent feedback.
    now[0] = 1.80
    r_hop2 = _drain_and_step(pipe, frame, _row(x=735, at=1.80, frame=5), 1.80)
    assert r_hop2["reason"] == "ledge_hop_up"
    ex.latest = r_hop2
    now[0] = 1.82
    assert ex.apply(r_hop2, 1.80, 80.0) == "left"
    assert keys.key_down.call_count == 2  # left + jump

    now[0] = 1.88
    r_air = _drain_and_step(pipe, frame, _row(x=None, left=None, right=None, feet=None, facing=None, at=1.88, frame=6), 1.88)
    assert r_air["reason"] == "await_ledge"
    assert pipe.route.home_return.attempts == 1


def test_rejected_approaches_never_trigger_wall_blocked_hop():
    pipe, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG)
    pipe.scene.support.span = Mock(return_value=(60, 683))
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, frame, _row(x=772, at=t, frame=i + 1), t)
    r = _drain_and_step(pipe, frame, _row(x=772, at=1.10, frame=3), 1.10)
    assert r["reason"] == "ledge_approach"

    # Reject every approach command for over fail_detect_sec -> must NOT assume wall and jump!
    for step_idx in range(1, 12):
        t = 1.10 + step_idx * 0.12
        pipe.ledge_events.put(("aborted", r["ledge_token"], "insufficient_margin", t - 0.02, "ledge_approach", {}))
        r = _drain_and_step(pipe, frame, _row(x=772, at=t, frame=3 + step_idx), t)
        assert r["reason"] == "ledge_approach"
        assert pipe.route.home_return.attempts == 0


def test_executed_approach_blocked_at_wall_hops_in_range_and_stops_out_of_range():
    pipe, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG)
    pipe.scene.support.span = Mock(return_value=(60, 683))
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # dist=62 (blocked at wall just beyond tall=56, inside max_hop_dx_px=95) -> allowed 1 verified hop.
    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, frame, _row(x=745, at=t, frame=i + 1), t)
    r = _drain_and_step(pipe, frame, _row(x=745, at=1.10, frame=3), 1.10)
    assert r["reason"] == "ledge_approach"
    pipe.ledge_events.put(("sent", r["ledge_token"], 1.12, 0.08, 1.20, "ledge_approach", {}))
    r2 = _drain_and_step(pipe, frame, _row(x=745, at=1.25, frame=4), 1.25)
    assert r2["reason"] == "ledge_approach"
    pipe.ledge_events.put(("sent", r2["ledge_token"], 1.27, 0.08, 1.35, "ledge_approach", {}))
    r3 = _drain_and_step(pipe, frame, _row(x=745, at=2.10, frame=5), 2.10)
    assert r3["reason"] == "ledge_hop_up"
    assert r3["home_return"]["wall_blocked"] is True

    # dist=140 (outside jumpable range) -> must STOP rather than blind-jump!
    pipe2, _, _ = _make_pair(floor_strategy="same", home_return=HOME_CFG)
    pipe2.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe2, frame, _row(x=823, left=687, right=900, at=t, frame=i + 1), t)
    r = _drain_and_step(pipe2, frame, _row(x=823, left=687, right=900, at=1.10, frame=3), 1.10)
    pipe2.ledge_events.put(("sent", r["ledge_token"], 1.12, 0.08, 1.20, "ledge_approach", {}))
    r2 = _drain_and_step(pipe2, frame, _row(x=823, left=687, right=900, at=1.25, frame=4), 1.25)
    pipe2.ledge_events.put(("sent", r2["ledge_token"], 1.27, 0.08, 1.35, "ledge_approach", {}))
    r3 = _drain_and_step(pipe2, frame, _row(x=823, left=687, right=900, at=2.10, frame=5), 2.10)
    assert pipe2.stop_reason == "home_return_approach_blocked"
    assert r3["action"] == "pause"


# ---------------------------------------------------------------------------
# 4. Exclusions: no blind jump, slopes, planned transitions, atlas, non-adjacent
# ---------------------------------------------------------------------------


def test_exclusions_do_not_trigger_home_return():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # Unverified terrain (span returns None) -> preserve home without authorizing movement.
    p_unv, _, _ = _make_pair()
    p_unv.scene.support.span = Mock(return_value=None)
    for i, t in enumerate((1.00, 1.05, 1.10)):
        r = _drain_and_step(p_unv, frame, _row(x=772, at=t, frame=i + 1), t)
    assert r["reason"] == "home_return_verify"
    assert p_unv.route.home == 363

    # Edge moved too far away (> edge_tol) -> rejected.
    p_far_edge, _, _ = _make_pair()
    p_far_edge.scene.support.span = Mock(return_value=(60, 740))  # 57px from 683!
    for i, t in enumerate((1.00, 1.05, 1.10)):
        r = _drain_and_step(p_far_edge, frame, _row(x=772, at=t, frame=i + 1), t)
    assert r["reason"] == "home_return_verify"
    assert p_far_edge.route.home == 363

    # Overlapping floor (e.g. continuous slope or floor directly beneath) -> rejected.
    p_under, _, _ = _make_pair()
    p_under.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05, 1.10)):
        r = _drain_and_step(p_under, frame, _row(x=400, left=200, right=600, feet=423, at=t, frame=i + 1), t)
    assert r["reason"] == "rebase_landing"

    # RampSupport whose levels cover both home and landed feet -> rejected.
    p_ramp, _, _ = _make_pair()
    ramp = Mock(spec=RampSupport)
    ramp.levels = (350, 440)
    ramp.options = {"tolerance": 10}
    ramp.ignore = ()
    ramp.span = Mock(return_value=(60, 683))
    p_ramp.scene.support = ramp
    hr = p_ramp.route.home_return
    assert hr.try_start(p_ramp, p_ramp.route, _row(x=772), frame, 1.10, 423) is False

    # AtlasSupport -> rejected.
    p_atlas, _, _ = _make_pair()
    atlas = Mock(spec=AtlasSupport)
    atlas.ignore = ()
    atlas.options = {}
    p_atlas.scene.support = atlas
    assert p_atlas.route.home_return.try_start(p_atlas, p_atlas.route, _row(x=772), frame, 1.10, 423) is False

    # Planned transition phases ("ledge", "drop", "switch") -> rejected.
    for phase in ("ledge", "drop", "switch"):
        p_plan, _, _ = _make_pair()
        p_plan.scene.support.span = Mock(return_value=(60, 683))
        p_plan.route.phase = phase
        assert p_plan.route.home_return.try_start(p_plan, p_plan.route, _row(x=772), frame, 1.10, 423) is False


# ---------------------------------------------------------------------------
# 5. Finite retries, timeout, supply priority, stop/warning, rope, unexpected floor
# ---------------------------------------------------------------------------


def test_max_attempts_and_timeout_stop_with_explicit_reason():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe, _, _ = _make_pair(home_return={"enabled": True, "timeout_sec": 4.0, "max_attempts": 2})
    pipe.scene.support.span = Mock(return_value=(60, 683))

    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, frame, _row(x=735, at=t, frame=i + 1), t)
    # Attempt 1 fails back onto ledge.
    h1 = _drain_and_step(pipe, frame, _row(x=735, at=1.10, frame=3), 1.10)
    assert h1["reason"] == "ledge_hop_up"
    pipe.ledge_events.put(("sent", h1["ledge_token"], 1.12, 0.18, 1.30, "ledge_hop", {}))
    r_fail1 = _drain_and_step(pipe, frame, _row(x=735, at=2.05, frame=4), 2.05)
    assert r_fail1["reason"] == "home_return_retry"
    assert pipe.route.home_return.attempts == 1

    # Attempt 2 fails back onto ledge -> stops with home_return_max_attempts!
    h2 = _drain_and_step(pipe, frame, _row(x=735, at=2.10, frame=5), 2.10)
    assert h2["reason"] == "ledge_hop_up"
    pipe.ledge_events.put(("sent", h2["ledge_token"], 2.12, 0.18, 2.30, "ledge_hop", {}))
    r_stop = _drain_and_step(pipe, frame, _row(x=735, at=3.05, frame=6), 3.05)
    assert pipe.stop_reason == "home_return_max_attempts"
    assert r_stop["action"] == "pause"

    # Timeout with unverified terrain stops with home_return_unverified.
    p_to, _, _ = _make_pair(home_return={"enabled": True, "timeout_sec": 1.0, "max_attempts": 2})
    p_to.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(p_to, frame, _row(x=772, at=t, frame=i + 1), t)
    _drain_and_step(p_to, frame, _row(x=772, at=1.10, frame=3), 1.10)
    p_to.scene.support.span = Mock(return_value=None)
    _drain_and_step(p_to, frame, _row(x=772, at=1.50, frame=4), 1.50)
    _drain_and_step(p_to, frame, _row(x=772, at=2.15, frame=5), 2.15)
    assert p_to.stop_reason == "home_return_unverified"


def test_supply_priority_warning_rope_and_unexpected_floor():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # Supply row pauses recovery without overwriting supply or counting attempt.
    pipe, _, _ = _make_pair()
    pipe.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, frame, _row(x=772, at=t, frame=i + 1), t)
    _drain_and_step(pipe, frame, _row(x=772, at=1.10, frame=3), 1.10)
    r_sup = _drain_and_step(pipe, frame, _row(x=772, at=1.15, frame=4, supply="potion_hp"), 1.15)
    assert r_sup["supply"] == "potion_hp"
    assert r_sup["action"] == "pause"
    assert pipe.route.home_return.attempts == 0

    # Warning waiting cancels recovery cleanly without emitting movement.
    pipe.warning.waiting = True
    r_warn = _drain_and_step(pipe, frame, _row(x=772, at=1.20, frame=5), 1.20)
    assert pipe.route.home_return.active is False
    assert r_warn["action"] == "wait"

    # Caught rope stops explicitly.
    p_rope, _, _ = _make_pair()
    p_rope.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05, 1.10)):
        _drain_and_step(p_rope, frame, _row(x=772, at=t, frame=i + 1), t)
    _drain_and_step(p_rope, frame, _row(x=772, facing="back", at=1.15, frame=4), 1.15)
    assert p_rope.stop_reason == "home_return_caught_rope"

    # Landed on a third floor far below stops explicitly.
    p_third, _, _ = _make_pair()
    p_third.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05, 1.10)):
        _drain_and_step(p_third, frame, _row(x=772, at=t, frame=i + 1), t)
    _drain_and_step(p_third, frame, _row(x=772, feet=560, at=1.15, frame=4), 1.15)
    _drain_and_step(p_third, frame, _row(x=772, feet=560, at=1.20, frame=5), 1.20)
    assert p_third.stop_reason == "home_return_unexpected_landing"


def test_timeout_while_waiting_hop_confirm_stops():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe, _, _ = _make_pair(home_return={"enabled": True, "timeout_sec": 0.4, "max_attempts": 2})
    pipe.scene.support.span = Mock(return_value=(60, 683))
    for i, t in enumerate((1.00, 1.05)):
        _drain_and_step(pipe, frame, _row(x=735, at=t, frame=i + 1), t)
    r_hop = _drain_and_step(pipe, frame, _row(x=735, at=1.10, frame=3), 1.10)
    assert r_hop["reason"] == "ledge_hop_up"
    r_end = _drain_and_step(pipe, frame, _row(x=735, at=1.55, frame=4), 1.55)
    assert pipe.stop_reason == "home_return_timeout"
    assert r_end["action"] == "pause"


def test_route_uses_camera_metrics_before_row_log_and_retains_unreachable_home():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe, _, _ = _make_pair()
    pipe.scene.camera.metrics["view"] = "stable"
    pipe.scene.support.span = Mock(return_value=(60, 683))
    for t in (1., 1.05, 1.10):
        r = _row(at=t)
        r.pop("camera")
        _drain_and_step(pipe, frame, r, t)
    assert r["reason"] == "ledge_approach"
    assert pipe.route.home == 363

    pipe, _, _ = _make_pair()
    for t in (1., 1.05, 1.10):
        r = _drain_and_step(pipe, frame, _row(feet=603, at=t), t)
    assert pipe.stop_reason == "home_return_too_far"
    assert pipe.route.home == 363
