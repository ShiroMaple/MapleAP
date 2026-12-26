from unittest.mock import call

import pytest

from tests.test_trial_buffs import make_actor, tick


def target(room, **changes):
    row = dict(position=(640, 584), platform=dict(left=493, x=640, right=640+room, feet=574),
               facing="left", side="right", combat_lock=True, target_dx=291)
    row.update(changes)
    return row


def test_turn_at_short_clearance_then_require_fresh_facing():
    ex, keys = make_actor("jump+a")
    view = target(53)
    assert tick(ex, 0, **view) == "edge"
    assert tick(ex, .1, **view) == "right"
    assert ex.latest["edge_turn"] == "right" and ex.held is None
    ex.cancel.wait.assert_called_once_with(ex.recovery_options["turn_sec"])
    assert tick(ex, .2, **view) == "edge"
    assert keys.mock_calls == [call.key_down("right"), call.key_up("right")]
    view.update(facing="right")
    assert tick(ex, .3, **view) == "attack"
    assert call.key_down("a") in keys.mock_calls


@pytest.mark.parametrize("change", [dict(head_only=True), dict(position=None), dict(facing=None),
                                    dict(turn_room=10), dict(focus_evidence="label"), dict(eligible=False)])
def test_uncertain_turn_has_no_input(change):
    ex, keys = make_actor("ctrl")
    for t in (0, .1, .2):
        tick(ex, t, **target(33, **change))
    assert not keys.mock_calls


def test_unproductive_lock_yields_to_utilities_without_walking():
    ex, keys = make_actor("ctrl")
    view = target(14, hungry=True)
    for i in range(17):
        assert tick(ex, i/10, **view) == "edge"
    assert not keys.mock_calls
    assert tick(ex, 1.7, **view) == "pet_food"
    assert ex.latest["combat_recheck"]
    view["hungry"] = False
    for i in range(18, 35):
        tick(ex, i/10, **view)
    assert tick(ex, 3.5, **view) == "buff_haste"
    assert keys.key_down.call_args_list == [call("5"), call("1")]


@pytest.mark.parametrize("reason", ["edge_guard", "narrow_support"])
def test_walk_veto_permits_stationary_utilities(reason):
    ex, keys = make_actor("jump+a")
    idle = target(40, side=None, reason=reason, combat_lock=False, eligible=False, action="pause")
    assert tick(ex, 0, hungry=True, supply="potion_hp", **idle) == "potion_hp"
    assert tick(ex, .4, hungry=True, **idle) == "pet_food"
    assert tick(ex, 1.3, **idle) == "buff_haste"
    assert tick(ex, 2.2, **idle) == "buff_booster"
    assert keys.key_down.call_args_list == [call("shift"), call("5"), call("1"), call("2")]


@pytest.mark.parametrize("reason", ["position_recovery", "camera_recovery", "late_scan",
                                    "confirm_landing", "warning_startup", "confirm_start"])
def test_safety_pause_never_feeds(reason):
    ex, keys = make_actor("ctrl")
    assert tick(ex, 0, **target(43, side=None, reason=reason, action="pause", eligible=False,
                                combat_lock=False, hungry=True)) == "idle"
    assert not keys.mock_calls


def test_narrow_step_is_pulsed_spaced_and_yields_to_food():
    ex, keys = make_actor("ctrl")
    view = target(35, side=None, step_side="left", action="pause", reason="narrow_support",
                  eligible=False, combat_lock=False)
    assert tick(ex, 0, **view) == "buff_haste"
    assert tick(ex, 1, **view) == "buff_booster"
    assert tick(ex, 1.9, **dict(view, step_side="right")) == "idle"
    assert tick(ex, 2, **view) == "left"
    assert ex.held is None
    ex.cancel.wait.assert_called_with(ex.recovery_options["step_sec"])
    assert tick(ex, 2.1, **view) == "idle"
    assert tick(ex, 3, hungry=True, **view) == "pet_food"
    assert keys.key_down.call_args_list == [call("1"), call("2"), call("left"), call("5")]


def test_successful_attacks_keep_priority_over_hungry_pet():
    ex, keys = make_actor("ctrl")
    for i in range(30):
        tick(ex, i/10, **target(31, facing="right", hungry=True))
    assert keys.key_down.call_count >= 3
    assert all(k == call("ctrl") for k in keys.key_down.call_args_list)
