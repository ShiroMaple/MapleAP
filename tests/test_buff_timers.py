from src.decision.buff_timers import BuffTimers


def test_delayed_cast_does_not_burst_or_reset_other_timers():
    timers = BuffTimers({"first": 30, "second": 10})
    assert timers.due(0) == "first"
    timers.sent("first", 0, 1)
    assert timers.due(.99) is None
    assert timers.due(1) == "second"
    timers.sent("second", 1, 1)
    assert timers.due(29) == "second"
    timers.sent("second", 29, 1)
    assert timers.due(30) == "first"
    timers.sent("first", 30, 1)
    assert timers.due(38) is None
    assert timers.due(39) == "second"
