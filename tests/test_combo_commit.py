"""Tests for bounded jump-combo commitment after authorized takeoff."""
from unittest.mock import Mock, call, patch

import pytest

from tests.test_trial_buffs import make_actor


def _combat_row(at=0.0, **changes):
    row = dict(
        phase="combat",
        action="attack",
        reason="direct",
        facing="right",
        side="right",
        time=at,
        eligible=True,
        platform=dict(left=0, right=1000, x=500),
        throw_mode="normal",
    )
    row.update(changes)
    return row


@pytest.mark.parametrize("start_age,delay_ms,airborne_frame", [
    (0.215, 30.8, False),  # Mirrors trial.json 78.16s: frame expires during delay.
    (0.222, 22.2, False),  # Mirrors trial.json 81.48s: frame expires during delay.
    (0.215, 30.8, True),   # Takeoff frame expires AND mid-air await_support arrives.
    (0.220, 25.0, True),   # Same with airborne facing/platform lost.
])
def test_short_jump_completes_after_takeoff_despite_stale_frame_or_lost_support(
    start_age, delay_ms, airborne_frame
):
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=10.0)
    ex.latest = ex.processing = row
    ex.clock.return_value = 10.0 + start_age

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 10.0 + start_age + delay_ms / 1000
        if airborne_frame:
            fresh = dict(
                phase="combat",
                action="pause",
                reason="await_support",
                eligible=False,
                facing=None,
                platform=None,
                side=None,
                time=ex.clock.return_value - 0.05,
            )
            ex.publish(fresh, Mock())

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=delay_ms):
        result = ex.tap("attack", 0.05, 10.0)

    assert result == "attack"
    assert not ex.timing_jump
    assert keys.mock_calls == [
        call.key_down("alt"),
        call.key_down("a"),
        call.key_up("a"),
        call.key_up("alt"),
    ]
    assert row["jump_press_time"] == pytest.approx(10.0 + start_age)
    assert row["attack_press_time"] == pytest.approx(10.0 + start_age + delay_ms / 1000)
    assert ex.last_press == pytest.approx(row["attack_press_time"])
    assert "combo_cancel_reason" not in row
    assert "apex_elapsed_ms" not in row


def test_short_jump_allows_non_pause_airborne_frame_after_takeoff():
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=5.0)
    ex.latest = ex.processing = row
    ex.clock.return_value = 5.21

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 5.25
        # Airborne stationary/cooldown frame without support or facing.
        fresh = dict(
            phase="combat",
            action="wait",
            reason="cooldown",
            eligible=False,
            facing=None,
            platform=None,
            side=None,
            time=5.20,
        )
        ex.publish(fresh, Mock())

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=25.0):
        result = ex.tap("attack", 0.05, 5.0)

    assert result == "attack"
    assert keys.mock_calls == [
        call.key_down("alt"),
        call.key_down("a"),
        call.key_up("a"),
        call.key_up("alt"),
    ]
    assert row["jump_press_time"] == pytest.approx(5.21)
    assert row["attack_press_time"] == pytest.approx(5.25)
    assert "combo_cancel_reason" not in row


def test_high_jump_records_actual_press_times_and_completes_when_takeoff_stale():
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=0.0, throw_mode="high")
    ex.latest = ex.processing = row
    ex.clock.return_value = 0.20  # Still fresh at takeoff (<= grace 0.24).

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 0.525  # Takeoff frame is now 525ms old (> grace).
        fresh = dict(
            phase="combat",
            action="pause",
            reason="await_support",
            eligible=False,
            facing=None,
            platform=None,
            side=None,
            time=0.47,
        )
        ex.publish(fresh, Mock())

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.0):
        result = ex.tap("attack", 0.05, 0.0)

    assert result == "attack"
    assert not ex.timing_jump
    assert keys.mock_calls == [
        call.key_down("alt"),
        call.key_down("a"),
        call.key_up("a"),
        call.key_up("alt"),
    ]
    assert row["jump_press_time"] == pytest.approx(0.20)
    assert row["attack_press_time"] == pytest.approx(0.525)
    assert row["apex_elapsed_ms"] == 325
    assert "combo_cancel_reason" not in row


@pytest.mark.parametrize("mode", ["normal", "high"])
def test_never_starts_jump_on_stale_frame(mode):
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=1.0, throw_mode=mode)
    ex.latest = ex.processing = row
    ex.clock.return_value = 1.0 + ex.cfg.grace + 0.005

    assert ex.tap("attack", 0.05, 1.0) == "discarded"
    assert keys.mock_calls == []
    assert "jump_press_time" not in row
    assert "attack_press_time" not in row
    assert not ex.timing_jump

    # Repeated stale commands still halt with expired.
    ex.expired = ex.max_expired - 1
    assert ex.tap("attack", 0.05, 1.0) == "expired"
    assert ex.stopped.is_set()
    assert keys.mock_calls == [call.release_all()]


@pytest.mark.parametrize("elapsed,expected_ok", [(0.080, True), (0.090, False)])
def test_short_jump_respects_own_bounded_timeout(elapsed, expected_ok):
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=2.0)
    ex.latest = ex.processing = row
    ex.clock.return_value = 2.05

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 2.05 + elapsed

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=25.0):
        result = ex.tap("attack", 0.05, 2.0)

    assert not ex.timing_jump
    if expected_ok:
        assert result == "attack"
        assert row["attack_press_time"] == pytest.approx(2.05 + elapsed)
        assert "combo_cancel_reason" not in row
    else:
        assert result == "discarded"
        assert row["jump_press_time"] == pytest.approx(2.05)
        assert "attack_press_time" not in row
        assert row["combo_cancel_reason"] == "timeout"
        assert ex.last_press is None
        assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]


def test_short_jump_respects_explicit_combo_timeout():
    ex, keys = make_actor("jump+a")
    ex.jump_combo["timeout_ms"] = 45
    row = _combat_row(at=0.0)
    ex.latest = ex.processing = row
    ex.clock.return_value = 0.0

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 0.05

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=25.0):
        result = ex.tap("attack", 0.05, 0.0)

    assert result == "discarded"
    assert row["combo_cancel_reason"] == "timeout"
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]


@pytest.mark.parametrize("mode", ["normal", "high"])
@pytest.mark.parametrize("kind,expected_result,expected_reason", [
    ("focus", "focus", "focus"),
    ("hotkey", "hotkey", "hotkey"),
    ("lie_detector_halt", "lie_detector", "lie_detector"),
    ("health", "health", "health"),
    ("potion_hp", "discarded", "potion_hp"),
    ("potion_mp", "discarded", "potion_mp"),
    ("travel", "discarded", "travel"),
    ("phase", "discarded", "phase_changed"),
    ("hanging", "discarded", "hanging"),
    ("late_scan", "discarded", "late_scan"),
    ("direct_pause", "discarded", "lie_detector"),
    ("direct_travel", "discarded", "travel"),
    ("clock_back", "clock", "clock"),
    ("valid_until_row", "discarded", "phase_end"),
    ("valid_until_fresh", "discarded", "phase_end"),
])
def test_forced_interrupts_abort_combo_and_record_reason(
    mode, kind, expected_result, expected_reason
):
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=0.0, throw_mode=mode)
    if kind == "valid_until_row":
        row["valid_until"] = 0.12 if mode == "normal" else 0.40
    ex.latest = ex.processing = row
    ex.clock.return_value = 0.10
    delay_ms = 25.0 if mode == "normal" else 325.0

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        now = 0.05 if kind == "clock_back" else 0.10 + delay_ms / 1000
        ex.clock.return_value = now
        fresh = dict(
            phase="combat",
            action="pause",
            reason="await_support",
            eligible=False,
            facing=None,
            platform=None,
            side=None,
            time=now - 0.05,
        )
        if kind in ("focus", "hotkey"):
            ex.guard = lambda: kind
        elif kind == "lie_detector_halt":
            ex.halt("lie_detector")
        elif kind == "health":
            ex.halt("health")
        elif kind in ("potion_hp", "potion_mp"):
            fresh["supply"] = kind
            ex.publish(fresh, Mock())
        elif kind == "travel":
            fresh["travel"] = True
            ex.publish(fresh, Mock())
        elif kind == "phase":
            fresh["phase"] = "ledge"
            ex.publish(fresh, Mock())
        elif kind in ("hanging", "late_scan"):
            fresh["reason"] = kind
            ex.publish(fresh, Mock())
        elif kind == "direct_pause":
            ex.latest = dict(phase="combat", action="pause", reason="lie_detector", time=now - 0.02)
        elif kind == "direct_travel":
            ex.latest = dict(phase="combat", action="wait", travel=True, time=now - 0.02)
        elif kind == "valid_until_fresh":
            fresh["valid_until"] = now - 0.01
            ex.publish(fresh, Mock())
        else:
            ex.publish(fresh, Mock())

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=delay_ms):
        result = ex.tap("attack", 0.05, 0.0)

    assert result == expected_result
    assert not ex.timing_jump
    assert ex.last_press is None
    assert row["jump_press_time"] == pytest.approx(0.10)
    assert "attack_press_time" not in row
    assert row["combo_cancel_reason"] == expected_reason
    assert call.key_down("alt") in keys.mock_calls
    assert call.key_up("alt") in keys.mock_calls
    assert call.key_down("a") not in keys.mock_calls


def test_high_jump_stale_perception_records_reason():
    ex, keys = make_actor("jump+a")
    row = _combat_row(at=0.0, throw_mode="high")
    ex.latest = ex.processing = row
    ex.clock.return_value = 0.0

    waited = []

    def advance(duration):
        if waited:
            return
        waited.append(duration)
        ex.clock.return_value = 0.325

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.0):
        result = ex.tap("attack", 0.05, 0.0)

    assert result == "discarded"
    assert row["jump_press_time"] == pytest.approx(0.0)
    assert "attack_press_time" not in row
    assert row["combo_cancel_reason"] == "stale_frame"
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]


@pytest.mark.parametrize("with_selection", [False, True])
def test_non_combo_behavior_and_expired_walk_unchanged(with_selection):
    ex, keys = make_actor("jump+a")
    if not with_selection:
        ex.throw_selection = None
    stationary = _combat_row(at=3.0, stationary=True)
    ex.latest = ex.processing = stationary
    ex.clock.return_value = 3.05

    assert ex.tap("attack", 0.05, 3.0) == "attack"
    assert keys.mock_calls == [call.key_down("a"), call.key_up("a")]
    assert "jump_press_time" not in stationary
    if with_selection:
        assert stationary["throw_choice"]["pressed"] == "attack"
        assert stationary["attack_press_time"] == ex.last_press == 3.05
    else:
        assert "throw_choice" not in stationary
        assert "attack_press_time" not in stationary
    assert "combo_cancel_reason" not in stationary
    assert "jump_delay_ms" not in stationary

    keys.reset_mock()
    stale_walk = _combat_row(at=4.0, action="left", eligible=False)
    ex.latest = ex.processing = stale_walk
    ex.clock.return_value = 4.0 + ex.cfg.grace + 0.01
    assert ex.tap("left", 0.05, 4.0) == "discarded"
    assert keys.mock_calls == []


@pytest.mark.parametrize("supply, expected", [(None, "attack"), ("potion_hp", "discarded")])
def test_high_combo_can_use_next_frame_before_own_timeout(supply, expected):
    ex, keys = make_actor("jump+a")
    row = _combat_row(throw_mode="high")
    ex.latest = ex.processing = row
    ex.cancel.wait.side_effect = lambda dt: setattr(ex.clock, "return_value", ex.clock.return_value + dt)

    def refresh(predicate, timeout):
        assert timeout == pytest.approx(.065)
        ex.clock.return_value = .353
        ex.publish(_combat_row(at=.210, action="pause", reason="await_support",
                               platform=None, supply=supply), Mock())
        return predicate()

    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.), \
            patch.object(ex._combo_frame, "wait_for", side_effect=refresh):
        assert ex.tap("attack", .05, 0.) == expected
    assert (call.key_down("a") in keys.mock_calls) == (supply is None)


def test_pausing_a_flat_followup_does_not_cancel_a_committed_apex_throw():
    ex, keys = make_actor("jump+a")
    row = _combat_row(throw_mode="high")
    ex.latest = ex.processing = row

    def observe(dt):
        if ex.clock.return_value == 0:
            ex.clock.return_value = dt
            ex.publish(_combat_row(at=.2, action="pause", reason="await_apex_target",
                                   eligible=False, platform=None, side=None), Mock())

    ex.cancel.wait.side_effect = observe
    assert ex.tap("attack", .05, 0.) == "attack"
    assert call.key_down("a") in keys.mock_calls
