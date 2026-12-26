"""Offline tests for Assassin close-range same-layer low jump-throw policy."""
from copy import deepcopy
import json
from unittest.mock import Mock, call, patch

import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.local_battle import validate_close_throw_cfg
from src.decision.v09 import ROOT, command
from src.scene.surface import Surface
from tools import trial_v14


def _load_profile(attack_key="jump+a", job="assassin", character="assassin_main"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, job, character, attack_key=attack_key)


def _make_pipe(attack_key="jump+a", job="assassin", character="assassin_main"):
    profile = _load_profile(attack_key=attack_key, job=job, character=character)
    pipe_cls, ex_cls, _ = trial_v14.variant()
    pipe = pipe_cls(profile, (500, 373), Mock(waiting=False), executing=False)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase = "combat"
    pipe.route.home = 363
    return pipe, ex_cls, profile


def _make_executor(ex_cls, pipe, profile, *, clock=1.0, buffs=False):
    keys = Mock()
    bindings = deepcopy(profile["keybindings"])
    if not buffs:
        bindings.pop("timed_buffs", None)
    ex = ex_cls(
        keys,
        bindings,
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
        pipe.policy.cfg,
        lambda: None,
        500.0,
        25.0,
        clock=Mock(return_value=clock),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return ex, keys


def _mob(cx=555.0, feet=363.0, *, w=40.0, h=40.0, species="echopus", score=0.95):
    return {
        "box": [cx - w / 2, feet - h, cx + w / 2, feet],
        "species": species,
        "score": score,
    }


def _row(at=1.0, *, action="wait", reason="empty", side=None, facing="right",
         pos=(500, 373), platform=None, age_ms=20.0, camera_view="stable", **extra):
    plat = dict(left=58, right=683, x=pos[0], feet=363) if platform is ... or platform is None else platform
    base = dict(
        time=at,
        phase="combat",
        position=pos,
        facing=facing,
        camera=dict(view=camera_view),
        platform=plat,
        supply=None,
        travel=False,
        age_ms=age_ms,
        process_ms=age_ms,
        **command(action, reason, side),
    )
    base.update(extra)
    return base


def _run_promote(pipe, row, direct, *, now=1.02, captured=1.0):
    pipe.direct = list(direct)
    pipe._promote_close_throw(row, captured, lambda: now)
    return row


def test_assassin_yaml_loads_and_validates_close_throw():
    pipe, _, _ = _make_pipe(attack_key="jump+a")
    assert pipe.close_throw is not None
    assert pipe.cfg["close_throw"] == pipe.close_throw
    assert pipe.close_throw["max_dx_px"] == 90.0
    assert pipe.close_throw["min_frame_margin_sec"] == 0.087

    # Disabled in non-jump basic mode and on jobs without close_throw.
    pipe_ctrl, _, _ = _make_pipe(attack_key="ctrl")
    assert pipe_ctrl.close_throw is None
    assert "close_throw" not in pipe_ctrl.cfg

    pipe_mag, _, _ = _make_pipe(attack_key=None, job="magician", character="shiftgolf")
    assert pipe_mag.close_throw is None
    assert "close_throw" not in pipe_mag.cfg

    assert validate_close_throw_cfg(None) is None
    assert validate_close_throw_cfg({"enabled": False}) is None
    for bad in (
        "bad",
        {"enabled": 1},
        {"max_dx_px": 0, "floor_tolerance_px": 22, "min_edge_margin_px": 64, "min_frame_margin_sec": 0.08},
        {"max_dx_px": 90, "floor_tolerance_px": -1, "min_edge_margin_px": 64, "min_frame_margin_sec": 0.08},
        {"max_dx_px": 90, "floor_tolerance_px": 22, "min_edge_margin_px": -5, "min_frame_margin_sec": 0.08},
        {"max_dx_px": 90, "floor_tolerance_px": 22, "min_edge_margin_px": 64, "min_frame_margin_sec": True},
    ):
        with pytest.raises(ValueError):
            validate_close_throw_cfg(bad)

    bad_job = dict(close_throw=dict(pipe.close_throw, min_frame_margin_sec=pipe.policy.cfg.grace))
    with pytest.raises(ValueError, match="min_frame_margin_sec"):
        trial_v14._close_throw_cfg(bad_job, pipe.policy)


@pytest.mark.parametrize("side,sign", [("right", 1), ("left", -1)])
@pytest.mark.parametrize("reason,action", [
    ("cooldown", "wait"),
    ("direct", "attack"),
    ("local_attack", "attack"),
])
def test_direct_close_target_promotes_and_executes_low_jump_throw(side, sign, reason, action):
    pipe, ex_cls, profile = _make_pipe()
    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.02)
    ex.candidate = None  # Mirrors f=742 right after stationary_attack cleared candidate.
    ex.held = side
    ex.until = 1.5
    ex.press_row = {}

    dx = 55.0 * sign
    hit = _mob(cx=500.0 + dx, feet=363.0)
    origin = 373.0 - pipe.policy.origin_offset
    dy = (363.0 - 20.0) - origin
    row = _row(
        at=1.0, action=action, reason=reason, side=side, facing=side,
        eligible=True, target_species="echopus", target_dx=dx, target_dy=dy,
        stationary=(reason == "local_attack"), throw_mode=("normal" if reason != "local_attack" else None),
        inference={"evidence": "direct", "target_track_id": 7} if reason == "local_attack" else {"evidence": "direct"},
    )
    _run_promote(pipe, row, [hit], now=1.02, captured=1.0)
    assert row["close_throw"] is True
    assert row["stationary"] is False
    assert row["throw_mode"] == "normal"
    assert row["combat_lock"] is True

    ex.latest = row
    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 1.045
        # Mid-air loss of support after authorized takeoff must still press attack.
        ex.publish(dict(phase="combat", action="pause", reason="await_support",
                        eligible=False, facing=None, platform=None, side=None, time=1.01), Mock())

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=25.0):
        result = ex.apply(row, 1.0, 90.0)

    assert result == "attack"
    assert keys.mock_calls == [
        call.key_up(side),
        call.key_down("alt"),
        call.key_down("a"),
        call.key_up("a"),
        call.key_up("alt"),
    ]
    assert row["jump_press_time"] == pytest.approx(1.02)
    assert row["attack_press_time"] == pytest.approx(1.045)
    assert ex.ready == pytest.approx(1.045 + ex.repeat_sec)
    assert ex.last_cast == pytest.approx(1.045)
    assert ex.held is None
    sent_row, sent_at = pipe.local_events.get_nowait()
    assert sent_row is row and sent_at == pytest.approx(1.045)


def test_cooldown_switches_far_target_to_close_direct_without_stale_track_id():
    pipe, _, _ = _make_pipe()
    hit = _mob(cx=555.0, feet=363.0)
    row = _row(
        at=1.0, action="wait", reason="cooldown", side="right", facing="right",
        eligible=True, target_species="echopus", target_dx=220.0, target_dy=-13.0,
        throw_mode="normal", aim=("echopus", 720.0, 363.0), target_hp=0.5,
        inference={"evidence": "direct", "target_track_id": 99, "target_dx": 220.0},
    )
    _run_promote(pipe, row, [hit], now=1.02, captured=1.0)
    assert row["close_throw"] is True
    assert row["target_dx"] == pytest.approx(55.0)
    assert row["inference"]["target_track_id"] is None
    assert "aim" not in row and "target_hp" not in row


def test_missing_preconditions_never_promote_or_jump():
    pipe, ex_cls, profile = _make_pipe()
    origin = 373.0 - pipe.policy.origin_offset
    dy = (363.0 - 20.0) - origin
    hit = _mob(cx=555.0, feet=363.0)

    cases = [
        dict(platform=None),
        dict(position=None),
        dict(facing="left"),
        dict(head_only=True),
        dict(camera_rebuilding=True),
        dict(local_reacquired=True),
        dict(camera=dict(view="uncertain")),
        dict(platform=dict(left=58, right=560, x=500, feet=363)),  # room = 60 <= 64
        dict(age_ms=170.0),  # remaining = 70ms < 87ms
        dict(inference={"evidence": "predicted"}),
        dict(inference={"evidence": "bar"}),
        dict(inference={"evidence": "occluded"}),
        dict(supply="potion_hp"),
        dict(travel=True),
    ]
    for override in cases:
        row = _row(
            at=1.0, action="attack", reason="local_attack", side="right", facing="right",
            eligible=True, target_species="echopus", target_dx=55.0, target_dy=dy,
            stationary=True, inference={"evidence": "direct"},
        )
        row.update(override)
        _run_promote(pipe, row, [hit], now=1.02, captured=1.0)
        assert not row.get("close_throw"), f"Unexpected promotion for {override}"
        assert row["stationary"] is True

    # Execution-time checks: edge, margin, cooldown, turn barrier, stale, superseded.
    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.02)

    base = dict(
        at=1.0, action="wait", reason="cooldown", side="right", facing="right",
        eligible=True, target_species="echopus", target_dx=55.0, target_dy=dy,
        close_throw=True, stationary=False, throw_mode="normal", combat_lock=True,
    )

    edge_row = _row(**dict(base, platform=dict(left=58, right=560, x=500, feet=363)))
    ex.latest = edge_row
    assert ex.apply(edge_row, 1.0, 90.0) == "edge"

    margin_row = _row(**base)
    ex.latest = margin_row
    ex.clock.return_value = 1.18  # remaining = 60ms < 87ms
    assert ex.apply(margin_row, 1.0, 90.0) == "close_throw_margin"
    assert margin_row["close_throw_reject"] == "insufficient_margin"

    cd_row = _row(**base)
    ex.latest = cd_row
    ex.clock.return_value = 1.02
    ex.ready = 1.50
    assert ex.apply(cd_row, 1.0, 90.0) == "idle"
    ex.ready = float("-inf")

    turn_row = _row(**base)
    ex.latest = turn_row
    ex.turn_done = 1.05
    assert ex.apply(turn_row, 1.0, 90.0) == "await_fresh"
    ex.turn_done = None

    stale_row = _row(**base)
    ex.latest = stale_row
    ex.clock.return_value = 1.30
    assert ex.apply(stale_row, 1.0, 90.0) == "discarded"

    sup_row = _row(**base)
    ex.latest = object()
    ex.clock.return_value = 1.02
    assert ex.apply(sup_row, 1.0, 90.0) == "superseded"
    keys.key_down.assert_not_called()


def test_high_jump_terrain_supply_focus_and_health_protections_preserved():
    pipe, ex_cls, profile = _make_pipe()
    origin = 373.0 - pipe.policy.origin_offset
    upper_dy = (300.0 - 20.0) - origin
    upper_hit = _mob(cx=560.0, feet=300.0)

    # High throw is never downgraded.
    high_row = _row(
        at=1.0, action="attack", reason="direct", side="right", facing="right",
        eligible=True, target_species="echopus", target_dx=60.0, target_dy=upper_dy,
        throw_mode="high", stationary=False,
    )
    _run_promote(pipe, high_row, [upper_hit], now=1.02, captured=1.0)
    assert high_row["throw_mode"] == "high"
    assert not high_row.get("close_throw")

    # Terrain rejection blocks low jump throw promotion.
    low_hit = _mob(cx=555.0, feet=363.0)
    low_dy = (363.0 - 20.0) - origin
    pipe.policy.rejected = [("echopus", 55.0, low_dy, "blocked")]
    rej_row = _row(
        at=1.0, action="wait", reason="cooldown", side="right", facing="right",
        eligible=True, target_species="echopus", target_dx=55.0, target_dy=low_dy,
        throw_mode="normal",
    )
    _run_promote(pipe, rej_row, [low_hit], now=1.02, captured=1.0)
    assert not rej_row.get("close_throw")
    pipe.policy.rejected = []

    # Blocking surface blocks low jump throw promotion.
    pipe.policy.surface = Surface(0, 1000, 520, 520, 363, -80)
    surf_row = _row(
        at=1.0, action="wait", reason="cooldown", side="right", facing="right",
        eligible=True, target_species="echopus", target_dx=55.0, target_dy=low_dy,
        throw_mode="normal",
    )
    _run_promote(pipe, surf_row, [low_hit], now=1.02, captured=1.0)
    assert not surf_row.get("close_throw")
    pipe.policy.surface = None

    # Executor honors supply, focus, health, and mid-jump safety interrupts.
    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.02)
    ct_row = _row(
        at=1.0, action="wait", reason="cooldown", side="right", facing="right",
        eligible=True, target_species="echopus", target_dx=55.0, target_dy=low_dy,
        close_throw=True, stationary=False, throw_mode="normal", combat_lock=True,
    )
    ex.latest = ct_row
    # Supply overrides.
    sup_row = dict(ct_row, supply="potion_hp")
    ex.latest = sup_row
    assert ex.apply(sup_row, 1.0, 50.0) == "potion_hp"
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift")]

    # Low HP halts and releases all keys.
    keys.reset_mock()
    ex.latest = ct_row
    assert ex.apply(ct_row, 1.0, 20.0) == "health"
    keys.release_all.assert_called_once()

    # Focus loss during takeoff delay aborts jump without pressing attack.
    ex2, keys2 = _make_executor(ex_cls, pipe, profile, clock=1.02)
    ex2.latest = ct_row

    def focus_abort(duration):
        ex2.clock.return_value = 1.045
        ex2.guard = lambda: "focus"

    ex2.cancel.wait.side_effect = focus_abort
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=25.0):
        assert ex2.apply(ct_row, 1.0, 90.0) == "focus"
    assert call.key_down("alt") in keys2.mock_calls
    assert call.key_up("alt") in keys2.mock_calls
    assert call.key_down("a") not in keys2.mock_calls


def test_recorded_011635_close_echopus_policy_checks():
    path = ROOT / "tests/fixtures/recordings_assassin/record_20261223_011635/trial.json"
    if not path.is_file():
        pytest.skip("record_20261223_011635 not present")
    data = json.loads(path.read_text())
    rows = data["rows"]

    close_pb_sent = [
        r for r in rows
        if r.get("sent") == "attack"
        and r.get("target_species") == "echopus"
        and (r.get("inference") or {}).get("evidence") in ("predicted", "bar")
        and abs((r.get("inference") or {}).get("target_dx") or 999.0) <= 90.0
    ]
    assert len(close_pb_sent) == 25

    # Verify direct close platformed cooldown frame (f=742) promotes when direct hit is present.
    f742 = next(r for r in rows if r["frame"] == 742)
    pipe, _, _ = _make_pipe()
    px, py = f742["position"]
    dx = f742["target_dx"]
    row = _row(
        at=f742["time"], action=f742["action"], reason=f742["reason"],
        side=f742["side"], facing=f742["facing"], eligible=f742["eligible"],
        position=tuple(f742["position"]), platform=dict(f742["platform"]),
        target_species=f742["target_species"], target_dx=dx, target_dy=-13.0,
        throw_mode="normal", age_ms=40.0,
    )
    feet = f742["platform"]["feet"]
    _run_promote(pipe, row, [_mob(cx=px + dx, feet=feet)], now=f742["time"] + 0.04, captured=f742["time"])
    assert row["close_throw"] is True and row["stationary"] is False and row["throw_mode"] == "normal"

@pytest.mark.parametrize("evidence", ["direct", "predicted", "bar"])
def test_close_without_platform_attacks_immediately_without_jump(evidence):
    pipe, cls, profile = _make_pipe()
    ex, keys = _make_executor(cls, pipe, profile, clock=1.03)
    row = _row(action="attack", reason="stationary", side="right", eligible=True,
               stationary=True, target_dx=62., target_dy=-13., combat_lock=True,
               inference={"evidence": evidence})
    row["platform"] = None
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 90.) == "attack"
    assert keys.key_down.call_args_list == [call(ex.bindings["attack"])]


def test_close_prediction_keeps_immediate_attack():
    pipe, _, _ = _make_pipe()
    battle = pipe.local_battle
    for at in (1., 1.06):
        battle.step(_row(at), None, [_mob()], at, (0, 0))
    row = _row(1.18, action="right", reason="explore", side="right")
    battle.step(row, None, [], 1.18, (0, 0))
    assert row["action"] == "attack" and row["stationary"]
    assert row["inference"]["evidence"] == "predicted"


def test_nearby_level_mob_cannot_flatten_selected_upper_shot():
    """A valid low throw candidate must not silently replace a planned apex shot."""
    pipe, _, _ = _make_pipe()
    upper = _mob(cx=580., feet=300.)
    level = _mob(cx=555., feet=363.)
    aim = ("echopus", 580., 300.)
    row = _row(action="attack", reason="direct", side="right", eligible=True,
               target_species="echopus", target_dx=80.,
               target_dy=280. - (373. - pipe.policy.origin_offset),
               throw_mode="high", aim=aim)
    _run_promote(pipe, row, [level, upper])
    assert (row["throw_mode"], row["target_dx"], row["aim"]) == ("high", 80., aim)
    assert not row.get("close_throw")
