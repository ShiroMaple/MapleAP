"""Assassin on the upper Shallow Passage platform. No live input."""
import json
from unittest.mock import Mock, call

import pytest

from src.decision import knockback
from src.decision.v09 import ROOT
from tests.test_close_throw import _load_profile, _make_executor, _row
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
