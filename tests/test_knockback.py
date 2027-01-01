"""Assassin on the upper Shallow Passage platform. No live input."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from src.decision import knockback
from src.decision.bounded_patrol import BoundedPatrol
from src.decision.v09 import ROOT
from tests.test_bounded_patrol import SETTINGS, _FakeReader, _make_pipe, _run_frame, _sample
from tests.test_close_throw import _load_profile, _make_executor, _row
from tools import trial_v15
from tools.trial_v14 import variant


def executor():
    cls, ex, _ = variant()
    profile = _load_profile()
    pipe = cls(profile, (579, 373), Mock(waiting=False), executing=False, floor_strategy="same")
    return _make_executor(ex, pipe, profile, clock=1.1)


def scene(x=579, dx=-48, vx=123, **extra):
    side = "left" if dx < 0 else "right"
    mob = dict(dx=dx, vel=[vx, 0], observed=True, excluded=False, same_band=True, feet=359)
    row = _row(action="wait", reason="cooldown", eligible=True, side=side, facing=side,
               pos=(x, 373), combat_lock=True, close_throw=True, throw_mode="normal",
               target_dx=dx, target_dy=-13, inference=dict(tracks=[mob], evidence="direct"))
    row.update(extra)
    return row


@pytest.mark.parametrize("x,dx,vx,side", [(579, -48, 123, "left"), (162, 48, -123, "right")])
def test_imminent_contact_steps_inward_once_then_fires(x, dx, vx, side):
    ex, keys = executor()
    row = scene(x, dx, vx)
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 75.) == side
    assert keys.key_down.call_args_list == [call(ex.bindings[side])]
    keys.key_up.assert_called_once_with(ex.bindings[side])
    assert ex.held is None and row["knockback_inward"] == side
    fresh = scene(x, dx, vx, time=1.15)
    ex.clock.return_value = 1.25
    ex.publish(fresh, Mock())
    assert ex.apply(fresh, 1.15, 75.) == "attack"
    assert keys.key_down.call_args_list[-1] == call(ex.bindings["attack"])
    assert "jump_press_time" not in fresh


@pytest.mark.parametrize("row", [scene(x=316), scene(dx=48, vx=-120), scene(vx=-120),
                                 scene(dx=-150), scene(throw_mode="high"), scene(head_only=True)])
def test_not_a_general_edge_ban(row):
    ex, _ = executor()
    assert ex._avoid_knockback(row, 1., 80.) is None


@pytest.mark.parametrize("field,value", [("observed", False), ("same_band", False),
                                         ("excluded", True), ("feet", 420)])
def test_prediction_or_other_floor_never_authorizes_movement(field, value):
    ex, _ = executor()
    row = scene()
    row["inference"]["tracks"][0][field] = value
    ex.latest = row
    assert ex._avoid_knockback(row, 1., 80.) is None


def test_stale_and_supply_before_step():
    ex, keys = executor()
    row = scene()
    ex.latest = row
    ex.clock.return_value = 1.4
    assert ex.apply(row, 1., 80.) == "discarded"
    keys.key_down.assert_not_called()
    ex.clock.return_value = 1.1
    row.update(supply="potion_hp")
    assert ex.apply(row, 1., 50.) == "potion_hp"
    keys.key_down.assert_called_once_with(_load_profile()["keybindings"]["potion_hp"])


def test_invalid_guard():
    with pytest.raises(ValueError):
        knockback.settings({"knockback": {"reach_px": -1}}, .24)


def test_recorded_mid_platform_and_edge_actual_cast_decisions():
    path = ROOT / "tests/fixtures/recordings_assassin/record_20261223_020549/trial.json"
    if not path.exists():
        pytest.skip("optional local recording")
    rows = {r["frame"]: r for r in json.loads(path.read_text())["rows"]}
    for frame, result in [(1486, "attack"), (1621, "left")]:
        row = rows[frame]
        ex, keys = executor()
        at = row["time"]
        row["time"] = 1.
        ex.clock.return_value = 1. + row["execute_at"] - at
        ex.latest = row
        for key in ("attack_press_time", "jump_press_time", "press_time", "pressed_action"):
            row.pop(key, None)
        assert ex.apply(row, 1., row["hp"]) == result
        assert ("jump_press_time" in row) == (frame == 1486)


def test_threat_can_veto_a_repeat_but_never_step_on_remembered_platform():
    ex, keys = executor()
    first = scene(dx=-80, vx=0)
    ex.publish(first, Mock())
    assert ex.apply(first, 1., 80.) == "attack"
    assert ex.burst_anchor
    keys.reset_mock()
    now = ex.ready + .01
    ex.clock.return_value = now
    row = scene(time=now-.1, action="attack", reason="stationary",
                stationary=True, close_throw=False)
    row["platform"] = None
    ex.publish(row, Mock())
    assert ex.apply(row, row["time"], 80.) == "attack"
    assert row.get("knockback_inward") == "left"
    assert not row.get("continued_throw")
    keys.key_down.assert_called_once_with(ex.bindings["attack"])


def marked_platform(*, buffs=False):
    """Replay the nested Forbidden Entrance intervals using registered map coordinates."""
    start = _sample(119.5, 33.5)
    reader = _FakeReader([start])
    reader.is_route_map = True
    reader.trace = {"reason": "ok"}
    bounds = SimpleNamespace(left=103., right=160.5, y=33.5, tolerance=2.,
                             patrol_left=115.5, patrol_right=148., height_tolerance=10.)
    patrol = BoundedPatrol(reader, start, bounds, dict(SETTINGS, max_height_tolerance_px=20, idle_width_px=400))
    pipe = _make_pipe()
    pipe.floor_strategy = "same"
    profile = _load_profile()
    platform, actuator, _ = trial_v15.variant()
    runtime = platform(profile, (620, 584), Mock(waiting=False), executing=False, floor_strategy="same")
    ex, keys = _make_executor(actuator, runtime, profile, clock=1.1, buffs=buffs)
    return patrol, pipe, ex, keys


@pytest.mark.parametrize("x,side,mode", [
    (110.5, "right", "normal"), (105.5, "right", "high"), (158., "left", "high"),
])
def test_marked_buffer_returns_instead_of_attacking_from_the_edge(x, side, mode):
    # Mac frames 3691 and 3755 had a fresh plate, support and a cooldown proposal.
    # The executor could turn the latter into a high jump just before another hit.
    patrol, pipe, ex, keys = marked_platform()
    patrol.reader.set_next(_sample(x, 34.5))
    row = scene(x=620, dx=47 if side == "right" else -47, throw_mode=mode,
                camera=dict(view="shift"), platform=dict(left=542, x=620, right=1351, feet=574),
                position=(620, 584), close_throw=mode == "normal")
    _run_frame(patrol, pipe, row, None, 1.)
    assert (row["action"], row["reason"]) == (side, "bounds_return")
    assert not row["eligible"] and not row["combat_lock"] and not row["close_throw"]
    assert row["patrol_bounds"]["allowed"] == [side]
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 75.) in (side, "hold_" + side)
    keys.key_down.assert_called_once_with(ex.bindings[side])
    ex.release_move("test")
    keys.key_up.assert_called_once_with(ex.bindings[side])


@pytest.mark.parametrize("missing", ["platform", "pending", "inward_room"])
def test_marked_buffer_waits_for_safe_return_without_reusing_a_cast(missing):
    patrol, pipe, ex, keys = marked_platform()
    patrol.reader.set_next(_sample(158., 34.5))
    row = scene(action="attack", reason="stationary", stationary=True)
    if missing == "platform":
        row["platform"] = None
    elif missing == "pending":
        pipe.scene.pending_since = .95
    else:
        row["platform"]["left"] = row["position"][0] - 1
    ex.burst_anchor = ("left", row["position"], 1.2, (58, 683, 363))
    _run_frame(patrol, pipe, row, None, 1.)
    assert row["reason"] == "bounds_return_wait"
    assert row["return_intent"] == dict(side="left", action="attack", reason="stationary")
    assert not row["stationary"] and not row["close_throw"]
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 75.) == "idle"
    keys.key_down.assert_not_called()
    assert ex.burst_anchor is None
    assert "jump_press_time" not in row
    pipe.scene.pending_since = None
    clear = _run_frame(patrol, pipe, scene(time=1.1), None, 1.1)
    ex.publish(clear, Mock())
    assert ex.apply(clear, 1.1, 75.) == "left"
    keys.key_down.assert_called_once_with(ex.bindings["left"])
    # Losing support again must release the held key immediately.
    ex.clock.return_value = 1.24
    patrol.reader.set_next(_sample(158., 34.5))
    lost = _run_frame(patrol, pipe, scene(time=1.2, platform=None), None, 1.2)
    assert lost["reason"] == "bounds_return_wait"
    ex.publish(lost, Mock())
    assert ex.apply(lost, 1.2, 75.) == "idle"
    assert ex.held is None
    assert keys.mock_calls == [call.key_down(ex.bindings["left"]), call.key_up(ex.bindings["left"])]


@pytest.mark.parametrize("kind,expected", [
    ("confirmed", "right"), ("map", "idle"), ("conflict", "idle"),
    ("back", "idle"), ("head_only", "idle"), ("local_reacquired", "idle"),
])
def test_inward_return_with_unknown_facing_needs_two_current_measurements(kind, expected):
    # Forbidden Entrance frame 3557: the plate and map agreed during camera
    # movement, while the facing was temporarily obscured by monsters.
    patrol, pipe, ex, keys = marked_platform()
    patrol.reader.set_next(_sample(106.5, 34.5))
    pipe.position_fusion = Mock()
    pipe.position_fusion.bounded.return_value.state = kind if kind in ("map", "conflict") else "confirmed"
    row = scene(position=(594, 584), platform=dict(left=499, x=594, right=1308, feet=574),
                camera=dict(view="shift"), facing="back" if kind == "back" else None,
                head_only=kind == "head_only", local_reacquired=kind == "local_reacquired")
    _run_frame(patrol, pipe, row, None, 1.)
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 75.) == expected
    if expected == "right":
        keys.key_down.assert_called_once_with(ex.bindings["right"])
        ex.release_move("test")
    else:
        keys.key_down.assert_not_called()


def test_retreat_clears_turn_margin_before_resuming_buffs_and_combat():
    patrol, pipe, ex, keys = marked_platform(buffs=True)
    for i, x in enumerate((110.5, 115.5, 116.5, 117.5)):
        at = 1. + i * .1
        ex.clock.return_value = at + .04
        patrol.reader.set_next(_sample(x, 34.5))
        row = _run_frame(patrol, pipe, scene(time=at, action="wait", reason="empty",
                                            eligible=False, combat_lock=False, close_throw=False, side=None), None, at)
        ex.publish(row, Mock())
        result = ex.apply(row, at, 75.)
        if x < 117.5:
            assert row["patrol_bounds"]["return_side"] == "right"
            assert result in ("right", "hold_right")
            keys.key_down.assert_called_once_with(ex.bindings["right"])
        else:
            assert "return_side" not in row["patrol_bounds"]
            assert result == "buff_haste"
            assert call.key_up(ex.bindings["right"]) in keys.mock_calls
    fresh = _run_frame(patrol, pipe, scene(time=3.), None, 3.)
    assert fresh["combat_lock"] and fresh["eligible"] and not fresh.get("return_intent")


@pytest.mark.parametrize("unsafe,reason,expected", [
    ("late", "bounds_return", "discarded"),
    ("focus_lost", "bounds_return", "focus_lost"),
    ("health", "bounds_return", "health"),
    ("missing", "terrain_uncertain", "idle"),
    ("wrong_map", "patrol_bounds_map_mismatch", "idle"),
])
def test_retreat_still_requires_fresh_safe_input(unsafe, reason, expected):
    patrol, pipe, ex, keys = marked_platform()
    patrol.reader.set_next(None if unsafe == "missing" else _sample(109., 34.5))
    if unsafe == "wrong_map":
        patrol.reader.default_same_map = False
    if unsafe == "focus_lost":
        ex.guard = lambda: "focus_lost"
    row = _run_frame(patrol, pipe, scene(), None, 1.)
    if unsafe == "late":
        ex.clock.return_value = 1. + ex.cfg.grace + .01
    ex.publish(row, Mock())
    result = ex.apply(row, 1., 10. if unsafe == "health" else 75.)
    assert (row["reason"], result) == (reason, expected)
    keys.key_down.assert_not_called()


def test_marked_buffer_respects_supply_off_layer_and_interior():
    patrol, pipe, ex, keys = marked_platform()
    patrol.reader.set_next(_sample(105.5, 34.5))
    potion = _run_frame(patrol, pipe, scene(supply="potion_hp"), None, 1.)
    ex.publish(potion, Mock())
    assert ex.apply(potion, 1., 50.) == "potion_hp"
    keys.key_down.assert_called_once_with(_load_profile()["keybindings"]["potion_hp"])
    patrol.reader.set_next(_sample(105.5, 44.5))
    assert _run_frame(patrol, pipe, scene(), None, 2.)["reason"] == "bounds_off_layer"
    patrol.reader.set_next(_sample(119.5, 33.5))
    interior = _run_frame(patrol, pipe, scene(), None, 3.)
    assert interior["close_throw"] and interior["reason"] == "cooldown"
