"""Offline regression tests for the independent Assassin --stationary strategy."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
import yaml

from src.version import __version__ as APP_VERSION
from src.decision.exit_hide import last_attack_time
from src.decision.loadout import resolve
from src.decision.stationary import select_stationary_target, validate_stationary_profile
from src.decision.throw_cone import ThrowCone
from src.decision.v09 import ROOT, command
from tools import trial_v111 as runner, trial_v132, trial_v14, trial_v15

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


def _profile(attack_key="jump+a", job="assassin", character="assassin_main"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, job, character, attack_key=attack_key, execute=(attack_key == "jump+a"))


def _make_stationary(attack_key="jump+a", *, buffs=True, pet_food=True, profile=None):
    profile = profile or _profile(attack_key=attack_key)
    pipe_cls, ex_cls, _ = trial_v14.stationary_variant()
    pipe = pipe_cls(profile, (500, 373), Mock(waiting=False, poll=Mock(return_value=(False, 0.0))), executing=False)
    bindings = deepcopy(profile["keybindings"])
    if not buffs:
        bindings.pop("timed_buffs", None)
    if not pet_food:
        bindings.pop("pet_food", None)
    keys = Mock()
    ex = ex_cls(
        keys,
        bindings,
        TIMING,
        pipe.policy.cfg,
        lambda: None,
        500.0,
        25.0,
        clock=Mock(return_value=1.0),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys, profile


def _mob(cx, feet, *, w=40.0, h=40.0, species="echopus", score=0.95):
    return {"box": [cx - w / 2, feet - h, cx + w / 2, feet], "species": species, "score": score}


def _row(at=1.0, *, action="attack", reason="stationary_normal", side="right", facing="right",
         pos=(500, 373), throw_mode="normal", eligible=True, **extra):
    base = dict(
        time=at,
        phase="combat",
        travel=False,
        platform=None,
        position=pos,
        facing=facing,
        head_only=False,
        stationary_mode=True,
        stationary=False,
        throw_mode=throw_mode,
        supply=None,
        valid_until=500.0,
        **command(action, reason, side),
    )
    base["eligible"] = eligible
    base.update(extra)
    return base


def _select(direct, *, pos=(500, 373), facing="right"):
    profile = _profile()
    cone_cfg = profile["loadout"]["job"]["throw_cone"]
    traj = cone_cfg["trajectory"]
    return select_stationary_target(
        direct,
        pos,
        facing,
        cone=ThrowCone(cone_cfg),
        plate_offset=10.0,
        origin_offset=44.0,
        deadzone=3.0,
        reach=400.0,
        step_rise_px=traj["step_rise_px"],
        apex_lift_px=traj["apex_lift_px"],
    )


def test_select_stationary_target_height_modes_and_facing_preference():
    # Same floor -> low jump-throw ("normal").
    same = _select([_mob(700, 363)])
    assert same is not None and same["throw_mode"] == "normal" and same["side"] == "right"

    # Tall mob on the same floor (feet_rise = 0 < 38) -> still low jump-throw.
    tall = _select([_mob(700, 363, h=110)])
    assert tall is not None and tall["throw_mode"] == "normal"

    # Raised platform (both center_rise and feet_rise >= 38) -> high jump-throw.
    high = _select([_mob(700, 300)])
    assert high is not None and high["throw_mode"] == "high" and high["feet_rise"] == pytest.approx(63.0)

    # Distant raised platform stays "high" (low cone must not override upper step).
    distant_high = _select([_mob(850, 310)])
    assert distant_high is not None and distant_high["throw_mode"] == "high"

    # Upper step whose apex cone misses is skipped rather than flat-shot.
    missed_apex = _select([_mob(580, 310)])
    assert missed_apex is None

    # Way too high or too low or out of horizontal range/deadzone -> None.
    assert _select([_mob(700, 140)]) is None
    assert _select([_mob(700, 520)]) is None
    assert _select([_mob(502, 363)]) is None
    assert _select([_mob(910, 363)]) is None

    # Prefer target on current facing side to minimize turn taps.
    chosen = _select([_mob(350, 363, species="left_mob"), _mob(700, 363, species="right_mob")], facing="right")
    assert chosen["side"] == "right" and chosen["target_species"] == "right_mob"

    # No target on current facing side -> pick opposite side for short turn tap.
    opp = _select([_mob(350, 363, species="left_mob")], facing="right")
    assert opp["side"] == "left" and opp["target_species"] == "left_mob"

    # Unconfirmed pose or empty direct list -> None.
    assert _select([_mob(700, 363)], facing=None) is None
    assert _select([_mob(700, 363)], facing="back") is None
    assert _select([_mob(700, 363)], pos=None) is None
    assert _select([]) is None


def test_stationary_platform_bypasses_patrol_terrain_and_uses_direct_only(monkeypatch):
    pipe, _, _, _ = _make_stationary()
    # Confirm patrol/terrain/local-battle/pickup/ledge machinery is completely absent.
    for attr in ("patrol_bounds", "local_battle", "occlusion_review", "close_throw", "ledge", "home_return"):
        assert getattr(pipe, attr, None) is None
    for key in ("ledge_move", "home_return", "walk_smoothing", "combat_recovery", "floor_drops",
                "local_battle", "occlusion_review", "close_throw", "knockback", "minimap_recovery"):
        assert key not in pipe.cfg
    assert pipe.cfg["stationary"] is True
    assert json.loads(json.dumps(pipe.cfg))["stationary"] is True

    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    monkeypatch.setattr(pipe, "_locate_plate", lambda _f: (500, 373))
    monkeypatch.setattr(pipe.pose, "read", lambda _f, _p: "right")
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (90.0, 90.0))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    pipe.discovery.active_poses = (("echopus",),)

    # Weak/partial candidates alone must NEVER authorize an attack.
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[], partial_candidates=[_mob(700, 363)]))
    r_weak = pipe.step(frame, 1.00, clock=lambda: 1.01)
    assert r_weak["action"] == "wait" and r_weak["reason"] == "empty" and r_weak["platform"] is None
    assert not r_weak.get("combat_lock") and r_weak["travel"] is False

    # Same-floor direct target -> stationary_normal jump-throw (stationary=False so JumpSequence runs).
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[_mob(700, 363)], partial_candidates=[]))
    r_low = pipe.step(frame, 1.05, clock=lambda: 1.06)
    assert r_low["action"] == "attack" and r_low["reason"] == "stationary_normal"
    assert r_low["throw_mode"] == "normal" and r_low["stationary"] is False
    assert r_low["stationary_mode"] is True and r_low["platform"] is None and not r_low.get("combat_lock")

    # Raised direct target -> stationary_high jump-throw.
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[_mob(700, 300)], partial_candidates=[]))
    r_high = pipe.step(frame, 1.10, clock=lambda: 1.11)
    assert r_high["action"] == "attack" and r_high["reason"] == "stationary_high"
    assert r_high["throw_mode"] == "high" and r_high["stationary"] is False

    # Unconfirmed facing waits without issuing pause (keeps in-flight jump-throw safe).
    monkeypatch.setattr(pipe.pose, "read", lambda _f, _p: None)
    r_face = pipe.step(frame, 1.15, clock=lambda: 1.16)
    assert r_face["action"] == "wait" and r_face["reason"] == "face_unconfirmed"

    # Back pose (rope/ladder) pauses safely.
    monkeypatch.setattr(pipe.pose, "read", lambda _f, _p: "back")
    r_back = pipe.step(frame, 1.20, clock=lambda: 1.21)
    assert r_back["action"] == "pause" and r_back["reason"] == "hanging"

    # Low HP hard stop runs even with platform=None and lost pose.
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (20.0, 90.0))
    r_hp = pipe.step(frame, 1.25, clock=lambda: 1.26)
    assert r_hp["action"] == "pause" and r_hp["reason"] == "health" and pipe.stop_reason == "health"


def test_stationary_platform_position_loss_and_timeout(monkeypatch):
    pipe, _, _, _ = _make_stationary()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    monkeypatch.setattr(pipe, "_locate_plate", lambda _f: None)
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (85.0, 85.0))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    pipe.recovery = SimpleNamespace(timeout_s=0.3)

    r1 = pipe.step(frame, 1.0, clock=lambda: 1.01)
    assert r1["action"] == "pause" and r1["reason"] == "position_recovery"
    r2 = pipe.step(frame, 1.2, clock=lambda: 1.21)
    assert r2["action"] == "pause" and r2["reason"] == "position_recovery"
    r3 = pipe.step(frame, 1.35, clock=lambda: 1.36)
    assert r3["reason"] == "position_lost" and r3["supply"] is None and pipe.stop_reason == "position_lost"


def test_stationary_executor_low_high_turn_and_no_walk():
    _, ex, keys, _ = _make_stationary(buffs=False, pet_food=False)

    # Opposite-side target: single short tap turn, NO jump on stale pre-turn frame, jump on fresh aligned frame.
    turn_row = _row(1.0, side="left", facing="right", throw_mode="normal")
    ex.latest = turn_row
    ex.clock.return_value = 1.01
    assert ex.apply(turn_row, 1.0, 90.0) == "left"
    assert turn_row["stationary_turn"] is True
    assert ex.held is None
    assert keys.mock_calls == [call.key_down("left"), call.key_up("left")]
    assert ex.turn_done == pytest.approx(1.01)

    unchanged = _row(1.03, side="left", facing="right", throw_mode="normal")
    ex.latest = unchanged
    ex.clock.return_value = 1.04
    assert ex.apply(unchanged, 1.03, 90.0) == "await_turn"
    assert len(keys.mock_calls) == 2

    # Frame captured before turn_done cannot jump.
    stale_post_turn = _row(1.005, side="left", facing="left", throw_mode="normal")
    ex.latest = stale_post_turn
    ex.clock.return_value = 1.02
    assert ex.apply(stale_post_turn, 1.005, 90.0) == "await_fresh"

    # Fresh frame already facing target -> low jump-throw, NEVER presses left/right.
    keys.reset_mock()
    low_row = _row(1.05, side="left", facing="left", throw_mode="normal")
    ex.latest = low_row
    ex.clock.return_value = 1.06

    def advance_low(dt):
        ex.clock.return_value += dt

    ex.cancel.wait.side_effect = advance_low
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=25.0):
        assert ex.apply(low_row, 1.05, 90.0) == "attack"
    assert keys.mock_calls == [call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt")]
    assert low_row["jump_press_time"] == pytest.approx(1.06)
    assert low_row["attack_press_time"] == pytest.approx(1.085)
    assert ex.last_cast == pytest.approx(1.085)
    assert ex.ready == pytest.approx(1.085 + ex.repeat_sec)
    assert last_attack_time(ex, [dict(low_row, sent="attack", press_time=low_row["attack_press_time"])]) == pytest.approx(1.085)

    # Cooldown prevents immediate second jump-throw.
    keys.reset_mock()
    too_soon = _row(1.5, side="left", facing="left", throw_mode="high")
    ex.latest = too_soon
    ex.clock.return_value = 1.51
    assert ex.apply(too_soon, 1.5, 90.0) == "idle"
    assert not keys.mock_calls

    # High jump-throw waits for high_jump delay and checks fresh frame at apex.
    high_row = _row(2.0, side="left", facing="left", throw_mode="high")
    ex.latest = high_row
    ex.clock.return_value = 2.01
    apex_waits = []

    def advance_high(dt):
        apex_waits.append(dt)
        ex.clock.return_value += dt
        if len(apex_waits) == 1:
            ex.publish(_row(2.25, side="left", facing="left", throw_mode="high"), Mock())

    ex.cancel.wait.side_effect = advance_high
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.0):
        assert ex.apply(high_row, 2.0, 90.0) == "attack"
    assert keys.mock_calls == [call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt")]
    assert high_row["apex_elapsed_ms"] == 325
    assert high_row["attack_press_time"] == pytest.approx(2.335)
    assert ex.ready == pytest.approx(2.335 + ex.repeat_sec)

    # High jump with no fresh frame at apex cancels cleanly without pressing attack or advancing cooldown.
    keys.reset_mock()
    prev_ready = ex.ready
    stale_high = _row(3.2, side="left", facing="left", throw_mode="high")
    ex.latest = stale_high
    ex.clock.return_value = 3.21
    ex.cancel.wait.side_effect = lambda dt: setattr(ex.clock, "return_value", ex.clock.return_value + dt)
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.0):
        assert ex.apply(stale_high, 3.2, 90.0) == "discarded"
    assert stale_high["combo_cancel_reason"] == "stale_frame"
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]
    assert ex.ready == prev_ready

    # High jump interrupted by supply releases jump without pressing attack or advancing cooldown.
    keys.reset_mock()
    prev_ready = ex.ready
    abort_row = _row(3.5, side="left", facing="left", throw_mode="high")
    ex.latest = abort_row
    ex.clock.return_value = 3.51

    def interrupt_with_supply(_dt):
        ex.publish(dict(phase="combat", action="pause", reason="empty", supply="potion_hp",
                        side=None, eligible=False, time=3.52), Mock())

    ex.cancel.wait.side_effect = interrupt_with_supply
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.0):
        assert ex.apply(abort_row, 3.5, 90.0) == "discarded"
    assert abort_row["combo_cancel_reason"] == "potion_hp"
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]
    assert ex.ready == prev_ready

    # Any walking/travel action or oversized turn tap is strictly blocked.
    keys.reset_mock()
    walk_row = _row(4.5, action="right", reason="explore", side="right", facing="right", eligible=False)
    ex.latest = walk_row
    ex.clock.return_value = 4.51
    assert ex.apply(walk_row, 4.5, 90.0) == "stationary_move_blocked"
    ex.processing = _row(4.5, action="attack", side="right", facing="left", stationary_turn=True)
    assert ex.tap("right", ex.move, 4.5) == "stationary_move_blocked"
    assert not keys.mock_calls


def test_stationary_executor_reuses_buffs_pet_food_supply_and_safety():
    pipe, ex, keys, _ = _make_stationary(buffs=True, pet_food=True)

    def run(now, **changes):
        ex.clock.return_value = now
        row = _row(now, **changes)
        ex.latest = row
        return ex.apply(row, now, 90.0)

    # Without facing/position or during head_only, buffs wait for valid ground pose.
    assert run(0.0, facing=None) == "buff_wait_ground"
    assert run(0.1, head_only=True) == "buff_wait_ground"
    assert run(0.2, position=None) == "buff_wait_ground"
    assert not keys.mock_calls

    # Buffs execute cleanly even with platform=None and a live monster on screen.
    assert run(0.3) == "buff_haste"
    assert run(0.9) == "buff_recovery"
    assert run(1.1) == "buff_booster"
    assert keys.mock_calls == [call.key_down("1"), call.key_up("1"), call.key_down("2"), call.key_up("2")]

    # Pet food runs with platform=None and emits feed_events.
    keys.reset_mock()
    assert run(2.0, hungry=True) == "pet_food"
    assert keys.mock_calls == [call.key_down("5"), call.key_up("5")]
    assert pipe.feed_events.get_nowait() == pytest.approx(2.0)

    # Supply preempts combat and buffs; attack enforces after_attack_sec before buff refresh.
    keys.reset_mock()
    assert run(100.5, supply="potion_hp") == "potion_hp"
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift")]

    keys.reset_mock()
    assert run(100.8) == "attack"
    keys.reset_mock()
    assert run(101.11) == "buff_wait_attack"
    assert not keys.mock_calls
    assert run(101.61) == "buff_booster"
    assert keys.mock_calls == [call.key_down("2"), call.key_up("2")]

    # Guard failure halts and releases all keys.
    ex.guard = lambda: "focus"
    assert run(102.0) == "focus"
    keys.release_all.assert_called_once()


@pytest.mark.parametrize("poses_ready", [True, False])
def test_direct_target_stationary_ground_skill(monkeypatch, poses_ready):
    profile = _profile(None, "magician", "shiftgolf")
    profile["loadout"]["character"]["poses_ready"] = poses_ready
    pipe, ex, keys, _ = _make_stationary(profile=profile, buffs=False, pet_food=False)
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    monkeypatch.setattr(pipe, "_locate_plate", lambda _f: (500, 373))
    if poses_ready:
        monkeypatch.setattr(pipe.pose, "read", lambda _f, _p: "right")
    else:
        assert not pipe.pose.samples
        assert pipe._stationary_facing(frame, (1, 373)) is None
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (90.0, 90.0))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    pipe.discovery.active_poses = (("echopus",),)
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[_mob(630, 220)]))
    assert pipe.step(frame, .90, clock=lambda: .91)["action"] != "attack"
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[_mob(630, 363)]))
    ex.latest = initial = pipe.step(frame, 1.0, clock=lambda: 1.01)
    ex.clock.return_value = 1.01
    assert initial["reason"] == "stationary_ground"
    expected = []
    if not poses_ready:
        assert ex.apply(initial, 1., 90.) == "right"
        expected = [call.key_down("right"), call.key_up("right")]
        assert keys.mock_calls == expected
        assert ex.apply(initial, 1., 90.) == "await_fresh"
    ex.latest = final = pipe.step(frame, 1.1, clock=lambda: 1.11)
    ex.clock.return_value = 1.11
    assert ex.apply(final, 1.1, 90.) == "attack"
    assert keys.mock_calls == expected + [call.key_down("a"), call.key_up("a")]
    if not poses_ready:
        assert final["facing"] is None and final["facing_source"] == "turn_receipt"
        assert not ex._can_follow_turn(final, 1.1)


def test_validate_stationary_profile_rejects_invalid_loadouts():
    assert validate_stationary_profile(_profile("jump+a"))["trajectory"]["step_rise_px"] == 38
    assert validate_stationary_profile(_profile(attack_key=None, job="magician", character="shiftgolf")) == {}
    with pytest.raises(ValueError, match="jump-throw"):
        validate_stationary_profile(_profile(attack_key="ctrl"))
    with pytest.raises(ValueError, match="jump-throw"):
        validate_stationary_profile(_profile(attack_key="jump+ctrl"))
    missing_traj = deepcopy(_profile("jump+a"))
    missing_traj["loadout"]["job"]["throw_cone"].pop("trajectory")
    with pytest.raises(ValueError, match="trajectory"):
        validate_stationary_profile(missing_traj)


@pytest.mark.parametrize("args,baseline", [
    (("--stationary",), True),
    (("--stationary-return",), False),
    (("--stationary", "--stationary-return-priority-px", "60"), False),
    (("--stationary", "--stationary-return", "--stationary-return-priority-px", "0",
      "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a"), False),
    (("--stationary", "--edit-bounds", "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a"), False),
    (("--stationary", "--platform-atlas", "dummy.json", "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a"), False),
    (("--stationary", "--job", "magician", "--character", "shiftgolf", "--attack-key", "jump+a"), False),
    (("--stationary", "--job", "assassin", "--character", "assassin_main", "--attack-key", "ctrl"), False),
])
def test_cli_rejects_incompatible_stationary_flags(trial_cli, args, baseline):
    with pytest.raises(SystemExit) as exc:
        trial_cli("bad", *args, baseline=baseline)
    assert exc.value.code in (1, 2)


@pytest.mark.parametrize("trial_cli", ["0.14", APP_VERSION], indirect=True)
@pytest.mark.parametrize("record_flags", [(), ("--final-only", "--no-tail")])
def test_cli_stationary_check_loadout_and_bypasses_patrol_bounds(trial_cli, monkeypatch, record_flags):
    # --check-loadout passes offline without touching capture or patrol bounds.
    assert trial_cli(
        "check",
        "--stationary", "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a",
        extra_flags=("--check-loadout",),
    ) is None

    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = object()
    for name, attrs in {
        "Quartz": dict(CGPreflightScreenCaptureAccess=lambda: True),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(window_by_id=lambda _: SimpleNamespace(pid=10),
                                         is_window_focused=None, visible_windows=None),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (0.0, None, (500, 373)))
    monkeypatch.setattr(trial_v14.StationaryPlatform, "warmup_frame", lambda *_: None)
    monkeypatch.setattr(trial_v132.PassagePlatform, "warmup_frame", lambda *_: None)

    from tools import patrol_setup
    monkeypatch.setattr(patrol_setup, "PatrolSetup", Mock(side_effect=AssertionError("PatrolSetup must not run")))
    seen = []
    def inspect_segment(loop, frames):
        # None of these ordinary read-only modes can arm physical triggers.
        assert getattr(loop.executor, "macro", None) is None
        if getattr(loop.pipeline, "return_enabled", False):
            assert loop.pipeline.return_policy.priority_px == 93
        seen.append((type(loop.pipeline), type(loop.executor)))

    monkeypatch.setattr(runner.SceneLoop, "run", inspect_segment)

    stat = trial_cli("stat", "--stationary", *record_flags, "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a")
    returning = trial_cli("return", "--stationary", "--stationary-return", "--stationary-return-priority-px", "93", *record_flags,
                    "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a")
    assert returning["stationary_return"] and not stat["stationary_return"]
    assert returning["stationary_return_priority_px"] == 93
    auto = trial_cli("auto", "--floor-strategy", "auto", *record_flags, "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a")
    integrated = trial_cli.version == APP_VERSION
    stationary = trial_v15.StationaryPlatform if integrated else trial_v14.StationaryPlatform
    patrol = trial_v15.Platform if integrated else trial_v14.PriorityPlatform
    stationary_actor = trial_v15.StationaryExecutor if integrated else trial_v14.StationaryExecutor
    patrol_actor = trial_v15.PatrolExecutor if integrated else trial_v14.PriorityExecutor
    assert issubclass(stationary_actor, trial_v14.StationaryExecutor)
    assert issubclass(patrol_actor, trial_v14.PriorityExecutor)
    assert seen == [
        (stationary, stationary_actor),
        (stationary, stationary_actor),
        (patrol, patrol_actor),
    ]
    assert stat["stationary"] is True and stat["floor_strategy"] == "stationary"
    assert "stationary" not in auto and auto["floor_strategy"] == "auto"
    assert stat["settings_sha256"] != auto["settings_sha256"]
    assert stat["base_sha256"] != auto["base_sha256"]


@pytest.mark.parametrize("left", [True, False])
def test_stationary_clipped_plate_startup_and_tracking(left):
    from src.decision.v09 import NameplateUnavailable, locate, settings, template

    pipe, _, _, profile = _make_stationary()
    cfg = settings(profile)
    plate = template(cfg, cfg["plate"])
    h, w = plate.shape
    frame = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
    y = frame.shape[0] // 2
    visible = w // 2 + 1
    if left:
        frame[y:y+h, :visible] = plate[:, -visible:, None]
        x = 0
    else:
        frame[y:y+h, -visible:] = plate[:, :visible, None]
        x = frame.shape[1] - 1
    with pytest.raises(NameplateUnavailable):
        locate(frame, profile)
    profile = dict(profile, stationary_edge_plate=True)
    assert locate(frame, profile) == (x, y+h//2)
    assert runner.seed_first_frame(pipe, frame, profile) == (x, y+h//2)
    for _ in range(2):
        assert pipe._locate_plate(frame) == (x, y+h//2)
        assert pipe._stationary_facing(frame, (x, y+h//2)) is None
    frame[y*3//2:y*3//2+h] = frame[y:y+h]
    with pytest.raises(NameplateUnavailable):
        locate(frame, profile)
    assert pipe._locate_plate(frame) is None
    assert pipe._locate_plate(np.zeros_like(frame)) is None


def test_optional_return_tap_and_interrupt():
    _, ex, keys, _ = _make_stationary(buffs=False)
    r = _row(action="wait", side="left", reason="stationary_return", eligible=False)
    ex.latest = r
    assert ex.apply(r, 1., 90.) == "return_blocked"
    assert not keys.mock_calls
    ex.return_pulse = .095

    def interrupt(duration):
        assert 0 < duration <= ex.return_pulse
        ex.publish(_row(1.02, action="wait", side=None, reason="empty"), Mock())
        assert ex.cancel.is_set()

    ex.cancel.wait.side_effect = interrupt
    assert ex.apply(r, 1., 90.) == "return_left"
    assert keys.mock_calls == [call.key_down("left"), call.key_up("left")]
    assert not ex.held
    keys.reset_mock()
    assert ex.apply(r, 1., 90.) == "return_blocked"
    assert not keys.mock_calls
