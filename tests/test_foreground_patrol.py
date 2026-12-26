from unittest.mock import Mock, call

import numpy as np
import pytest

from src.decision.v09 import command
from src.scene.foreground import ForegroundSupport
from src.scene.support import Support
from tests.test_v14 import make_pipe
from tests.test_trial_buffs import make_actor


def strip():
    image = np.zeros((796, 1366, 3), np.uint8)
    image[600:, 300:1080] = 190
    return image


@pytest.mark.parametrize("side", ["left", "right"])
def test_foreground_break_does_not_prove_endpoint(side):
    pipe = make_pipe("same")
    ref = dict(x=600, feet=600, left=300, right=1080)
    image = strip()
    assert pipe.visible_floor(image, ref)
    if side == "left":
        image[600:, :260] = 190
    else:
        image[600:, 1120:] = 190
    assert pipe.visible_floor(image, ref) is None


def test_stitch_requires_recognized_prop_and_both_spans():
    pipe = make_pipe("same")
    base = Support(vars(pipe.scene.support.cfg), [])
    tile = np.random.default_rng(1).integers(0, 255, (30, 30), dtype=np.uint8)
    support = ForegroundSupport(base, [(tile, dict(offset=15, slop=2, score=.9, half_gap=28))])
    image = strip()
    image[:, 576:624] = 0
    assert support.span(image, 460, 600)[1] < 600
    image[585:615, 585:615] = tile[:, :, None]
    assert support.span(image, 460, 600)[1] > 1000
    assert support.span(image, 600, 600)[0] < 400
    image[:, 624:] = 0
    assert support.span(image, 460, 600) == base.span(image, 460, 600)


def lost(at, **extra):
    return dict(phase="combat", position=None, platform=None, time=at,
                camera=dict(view="stable"), **command("pause", "position_recovery"), **extra)


def test_probe_both_sides_then_stop_and_release():
    pipe = make_pipe("same")
    pipe.occlusion.remember(dict(left=300, right=1080, feet=600, x=600), (0, 0), 0)
    ex, keys = make_actor("jump+a")
    for at, expected in [(.1, "idle"), (.5, "right"), (.56, "idle"), (1.5, "left"), (2.5, "idle")]:
        row = lost(at)
        pipe.recover_position(strip(), row, at)
        ex.clock.return_value = at
        ex.publish(row, Mock())
        assert ex.apply(row, at, 80) == expected
        assert not row["eligible"] and ex.held is None
    assert keys.mock_calls == [call.key_down("right"), call.key_up("right"),
                               call.key_down("left"), call.key_up("left")]


def test_probe_requires_fresh_support_and_quiet_camera():
    pipe = make_pipe("same")
    pipe.occlusion.remember(dict(left=300, right=1080, feet=600, x=600), (0, 0), 0)
    for row, frame in [(lost(.5), np.zeros_like(strip())), (lost(.6, supply="potion_hp"), strip()),
                       (lost(.7), strip()), (lost(.8, travel=True), strip()), (lost(.9), strip())]:
        if row["time"] == .7:
            row["camera"]["view"] = "shift"
        pipe.recover_position(frame, row, row["time"])
        assert row["action"] == "pause"


def test_reacquired_even_on_same_heading_interrupts_probe():
    pipe = make_pipe("same")
    ref = dict(left=300, right=1080, feet=600, x=600)
    pipe.occlusion.remember(ref, (0, 0), 0)
    row = lost(.5)
    pipe.recover_position(strip(), row, .5)
    ex, keys = make_actor("jump+a")
    ex.clock.return_value = .5
    ex.publish(row, Mock())

    def reacquire(duration):
        assert duration == pytest.approx(pipe.cfg["occlusion_probe"]["pulse_sec"])
        seen = dict(time=.55, phase="combat", position=(620, 610), platform=dict(ref, x=620),
                    **command("right", "explore", "right"))
        pipe.recover_position(strip(), seen, .55)
        ex.publish(seen, Mock())
        assert ex.cancel.is_set()
        assert pipe.occlusion.anchor == (620, 600)
        return True

    ex.cancel.wait.side_effect = reacquire
    ex.apply(row, .5, 80)
    assert keys.mock_calls == [call.key_down("right"), call.key_up("right")]
