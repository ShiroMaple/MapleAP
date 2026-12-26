import pytest

from src.decision.occlusion_probe import OcclusionProbe


CFG = {
    "delay_sec": 0.25,
    "interval_sec": 0.5,
    "pulse_px": 30,
    "margin_px": 20,
    "max_age_sec": 2.0,
}


def make_ref(left=100, right=340, x=200, feet=400):
    return {"left": left, "right": right, "x": x, "feet": feet}


def test_invalid_config_rejected():
    for key, bad in (
        ("delay_sec", -0.1),
        ("interval_sec", -0.1),
        ("pulse_px", 0),
        ("margin_px", -1),
        ("max_age_sec", 0),
    ):
        cfg = dict(CFG)
        cfg[key] = bad
        with pytest.raises(ValueError):
            OcclusionProbe(cfg)


def test_anchor_and_reset():
    probe = OcclusionProbe(CFG)
    assert probe.anchor is None
    assert probe.next_side(1.0, (0, 0), (100, 340)) is None

    probe.remember(make_ref(left=110, right=350, x=210, feet=420), (10, 20), 1.0)
    assert probe.anchor == (200, 400)

    probe.reset()
    assert probe.anchor is None
    assert probe.next_side(2.0, (10, 20), (110, 350)) is None


def test_delay_interval_max_age_and_two_probe_limit():
    probe = OcclusionProbe(CFG)
    probe.remember(make_ref(left=100, right=340, x=200, feet=400), (0, 0), 10.0)

    assert probe.next_side(9.9, (0, 0), (100, 340)) is None
    assert probe.next_side(10.2, (0, 0), (100, 340)) is None

    # Right room (140) > left room (100): probe right first, then left.
    assert probe.next_side(10.25, (0, 0), (100, 340)) == "right"
    assert probe.next_side(10.7, (0, 0), (100, 340)) is None
    assert probe.next_side(10.75, (0, 0), (100, 340)) == "left"
    assert probe.next_side(11.5, (0, 0), (100, 340)) is None

    # Max age blocks even the first probe once exceeded.
    probe.remember(make_ref(left=100, right=340, x=200, feet=400), (0, 0), 20.0)
    assert probe.next_side(22.01, (0, 0), (100, 340)) is None

    # Max age also blocks the second probe if interval expires too late.
    tight = dict(CFG, delay_sec=1.0, interval_sec=1.5, max_age_sec=2.0)
    probe = OcclusionProbe(tight)
    probe.remember(make_ref(left=100, right=340, x=200, feet=400), (0, 0), 30.0)
    assert probe.next_side(31.0, (0, 0), (100, 340)) == "right"
    assert probe.next_side(32.5, (0, 0), (100, 340)) is None


def test_camera_offset_and_span_intersection():
    probe = OcclusionProbe(CFG)
    # World span [100, 300], world anchor (200, 380).
    probe.remember(make_ref(left=110, right=310, x=210, feet=400), (10, 20), 1.0)
    assert probe.anchor == (200, 380)

    assert probe.next_side(1.5, (60, 20), None) is None
    # Reversed or disjoint current span.
    assert probe.next_side(1.5, (60, 20), (360, 160)) is None
    assert probe.next_side(1.5, (60, 20), (370, 500)) is None

    # Wider current span is clipped to historical [100, 300]; left side cut off in screen.
    # Screen (200, 500) with dx=60 -> world (140, 440), intersection [140, 300].
    # Left room = 60, right room = 100 -> right.
    assert probe.next_side(1.5, (60, 20), (200, 500)) == "right"

    # With camera shifted back, left room after uncertainty=30 is (200-30)-100=70 >= 50.
    assert probe.next_side(2.0, (10, 20), (0, 400)) == "left"


def test_intersection_can_flip_preferred_side():
    probe = OcclusionProbe(CFG)
    probe.remember(make_ref(left=100, right=360, x=200, feet=400), (0, 0), 0.0)
    # Current span clips right edge to 230: left room=100, right room=30 -> left.
    assert probe.next_side(0.5, (0, 0), (100, 230)) == "left"
    # Second probe must try opposite side (right), which fails margin+pulse.
    assert probe.next_side(1.0, (0, 0), (100, 230)) is None


def test_cumulative_uncertainty_skips_unsafe_second_probe():
    probe = OcclusionProbe(CFG)
    # Left room = 79, right room = 140. Need = pulse(30) + margin(20) = 50.
    # Probe 1 goes right (uncertainty -> 30). Probe 2 needs left room >= 80, so skipped.
    probe.remember(make_ref(left=121, right=340, x=200, feet=400), (0, 0), 0.0)
    assert probe.next_side(0.25, (0, 0), (121, 340)) == "right"
    assert probe.next_side(0.75, (0, 0), (121, 340)) is None

    # Exact boundary (left room = 80) allows the second probe.
    probe.remember(make_ref(left=120, right=340, x=200, feet=400), (0, 0), 2.0)
    assert probe.next_side(2.25, (0, 0), (120, 340)) == "right"
    assert probe.next_side(2.75, (0, 0), (120, 340)) == "left"


def test_insufficient_safety_skips_without_consuming_probe():
    probe = OcclusionProbe(CFG)
    probe.remember(make_ref(left=100, right=340, x=200, feet=400), (0, 0), 0.0)

    # Narrow span keeps both sides below margin+pulse (50).
    assert probe.next_side(0.5, (0, 0), (160, 240)) is None
    # Support does not contain anchor.
    assert probe.next_side(0.6, (0, 0), (210, 340)) is None
    # Once reliable support covers the span again within max_age_sec, probe still runs.
    assert probe.next_side(0.7, (0, 0), (100, 340)) == "right"

    # Shrinking support past accumulated uncertainty interval [170, 230] blocks probe 2.
    assert probe.next_side(1.2, (0, 0), (100, 220)) is None
    assert probe.next_side(1.3, (0, 0), (100, 340)) == "left"
