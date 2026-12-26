"""Recorded stale walk streaks must not replay a key or inherit its timestamp."""
from queue import SimpleQueue
from unittest.mock import Mock

from src.decision.scene_loop import SceneLoop
from tests.test_walk36 import _make_pair, _move_row


def test_recorded_end_streak_waits_for_new_frame_and_still_halts_on_sustained_expiry():
    for recover in (True, False):
        clock = Mock(return_value=0.)
        _, ex, keys = _make_pair(clock_fn=clock)
        now = 0.
        for frame, captured, result in [(3929, .336, 'discarded'), (3931, .450, 'discarded'),
                                        (3933, .585, 'await_fresh')]:
            row = _move_row(frame, captured, 500)
            now = captured + ex.cfg.grace + .002
            clock.return_value = now
            ex.latest = row
            assert ex.apply(row, captured, 94) == result
            assert row["rejected"] == "expired" and row["move_remaining_ms"] < 0
            assert not keys.key_down.called and ex.held is None
        at = now + (.01 if recover else ex.cfg.gap)
        row = _move_row(3936, at, 500)
        clock.return_value = at + (.14 if recover else ex.cfg.grace + .02)
        ex.latest = row
        if recover:
            assert ex.apply(row, at, 94) == "right"
            assert ex.expired == 0 and keys.key_down.call_count == 1
        else:
            assert ex.apply(row, at, 94) == "expired"
            assert not keys.key_down.called and ex.stopped.is_set()


def test_rejection_does_not_copy_last_press():
    ex = Mock(last_press=1.0)
    ex.stopped.is_set.return_value = False
    ex.apply.return_value = "ledge_margin"
    loop = SceneLoop(ex, None, None, None)
    row = dict(time=2., decided=2.18, hp=85.)
    loop.intents = SimpleQueue()
    loop.intents.put(row)
    loop.intents.put(None)
    loop.execute()
    assert "press_time" not in row and "queue_ms" in row


def test_two_stale_walk_bursts_release_old_key_and_replan_from_fresh_frame():
    # Offsets between move_checked_at timestamps, not simulated key presses.
    for side, reason, times, late_ms in (
        ("right", "explore", (0., .311, .481, .618), (5.49, 13.26, 2.99, 21.28)),
        ("left", "local_patrol_bias", (0., .151, .453, .597), (19.35, 5.95, 19.65, 1.59)),
    ):
        clock = Mock(return_value=.60)
        _, ex, keys = _make_pair(clock_fn=clock)
        first = _move_row(1, .58, 500, side=side)
        ex.latest = first
        assert ex.apply(first, .58, 90) == side
        for i, (offset, late) in enumerate(zip(times, late_ms)):
            clock.return_value = 1. + offset
            at = clock.return_value - ex.cfg.grace - late / 1000
            row = _move_row(i + 2, at, 500, side=side, reason=reason)
            ex.latest = row
            assert ex.apply(row, at, 90) == ("discarded" if i < 2 else "await_fresh")
            assert row["expiry_count"] == i + 1 and ex.held is None
            keys.key_down.assert_called_once_with(ex.bindings[side])
            keys.key_up.assert_called_once_with(ex.bindings[side])
        assert not ex.stopped.is_set()
        fresh_side = "right" if side == "left" else "left"
        fresh = _move_row(6, 1.64, 500, side=fresh_side)
        clock.return_value = 1.72
        ex.latest = fresh
        assert ex.apply(fresh, 1.64, 90) == fresh_side
        assert ex.expired == 0 and keys.key_down.call_count == 2
        keys.key_down.assert_called_with(ex.bindings[fresh_side])


def test_regular_stale_stream_cannot_slide_the_recovery_deadline():
    clock = Mock(return_value=0.)
    _, ex, keys = _make_pair(clock_fn=clock)
    for i in range(6):
        at = 1. + i * .23
        clock.return_value = at + ex.cfg.grace + .01
        row = _move_row(i, at, 500)
        ex.latest = row
        result = ex.apply(row, at, 94)
        if i < 5:
            assert result in ("discarded", "await_fresh")
    assert result == "expired" and ex.stopped.is_set()
    keys.key_down.assert_not_called()
