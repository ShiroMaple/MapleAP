"""A cast can continue a short jump burst without navigation support."""
from unittest.mock import Mock, call
import pytest
from tests.test_close_throw import _make_pipe, _make_executor, _row


def setup_burst():
    pipe, cls, profile = _make_pipe()
    ex, keys = _make_executor(cls, pipe, profile, clock=1.02)
    row = _row(1., action="attack", reason="direct", side="right", eligible=True,
               close_throw=True, throw_mode="normal", combat_lock=True)
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 90.) == "attack"
    assert ex.burst_anchor
    keys.reset_mock()
    return ex, keys


def fire(ex, **changes):
    at = ex.ready - .08
    ex.clock.return_value = ex.ready + .01
    row = _row(at, action="attack", reason="stationary", side="right", eligible=True,
               stationary=True, throw_mode="normal", target_dx=52., target_dy=-13.,
               combat_lock=True, inference={"evidence": "direct"})
    row.update(platform=None)
    row.update(changes)
    ex.publish(row, Mock())
    assert ex.apply(row, at, 90.) == "attack"
    return row


def test_repeat_at_cooldown_without_waiting_for_support():
    ex, keys = setup_burst()
    for _ in range(3):
        due = ex.ready
        row = fire(ex)
        assert row["continued_throw"] and not row["platform"]
        assert row["jump_press_time"] == pytest.approx(due + .01)
    assert keys.key_down.call_args_list == [call(ex.travel["jump"]), call(ex.bindings["attack"])] * 3


@pytest.mark.parametrize("change", [
    dict(position=(712, 545)), dict(target_dy=-63.), dict(side="left", facing="left"),
    dict(camera={"view": "shift"}), dict(inference={"evidence": "bar"}),
    dict(inference={"evidence": "predicted"}),
])
def test_do_not_repeat_after_displacement_or_changed_target(change):
    ex, keys = setup_burst()
    assert not fire(ex, **change).get("continued_throw")
    assert keys.key_down.call_args_list == [call(ex.bindings["attack"])]
    assert ex.burst_anchor is None


def test_expired_burst_does_not_authorize_a_later_jump():
    ex, keys = setup_burst()
    ex.ready += ex.cfg.grace
    assert not fire(ex).get("continued_throw")
    assert keys.key_down.call_args_list == [call(ex.bindings["attack"])]


def test_burst_cannot_drift_or_restart_from_edge():
    ex, keys = setup_burst()
    assert fire(ex, position=(515, 373))["continued_throw"]
    assert not fire(ex, position=(530, 373)).get("continued_throw")
    ex._remember_low_throw(_row(throw_mode="normal", jump_press_time=1., attack_press_time=1.02,
                                side="right", platform=dict(left=490, right=680, x=500)))
    assert ex.burst_anchor is None
