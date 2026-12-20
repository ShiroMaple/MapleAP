from unittest.mock import Mock

import numpy as np
import pytest

from tools.trial_v113 import EdgeExecutor, EdgePlatform
from src.decision.scene_policy import Policy
from src.decision.v09 import ROOT, settings as v09
from src.decision.v10 import SupplyGuard, v10_settings
import yaml


@pytest.fixture
def profile():
    return yaml.safe_load((ROOT/"config/profiles/mscw_classic.yaml").read_text())


@pytest.fixture
def actor(profile):
    v10 = v10_settings(profile)
    now = [1.]
    e = EdgeExecutor(Mock(), profile["keybindings"],
        dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        Policy(.45, 3, .24, .55, 135, 64, 42), lambda: None, 20., 45,
        clock=lambda: now[0], cfg=v09(profile), supply_keys=v10["keybindings"],
        supply_guard=SupplyGuard(v10["supply"]), supply_pulse=.001)
    e.now = now
    return e


def send(e, action, **extra):
    row = dict(action=action, reason=action, side=action, eligible=False,
               platform=dict(left=0, x=500, right=1000), time=e.clock())
    row.update(extra)
    e.publish(row, Mock())
    return row, e.apply(row, row["time"], 90)


@pytest.mark.parametrize("side", ["left", "right"])
def test_stationary_only(actor, side):
    args = dict(side=side, facing=side, eligible=True, platform=dict(left=0, x=1, right=2))
    assert send(actor, side, **args)[1] == "edge"
    assert send(actor, "attack", **args)[1] == "aligned"
    actor.keys.key_down.assert_not_called()
    actor.now[0] += .05
    assert send(actor, "wait", **args)[1] == "attack"
    actor.keys.key_down.assert_called_once_with(actor.bindings["attack"])
    assert send(actor, "attack", **args)[1] == "edge"


@pytest.mark.parametrize("change", [dict(facing=None), dict(eligible=False), dict(facing="right")])
def test_cancel_edge_attack(actor, change):
    args = dict(side="left", facing="left", eligible=True, platform=dict(left=0, x=1, right=200))
    send(actor, "attack", **args)
    actor.now[0] += .05
    send(actor, "wait", **(args | change))
    actor.keys.key_down.assert_not_called()


def test_clip_only_real_screen_edge():
    scene = EdgePlatform.__new__(EdgePlatform)
    scene.radius = scene.above = scene.below = 10
    scene.probe = Mock(poses=[(None, None, None, 6)])
    scene.minimum = .5
    frame = np.ones((20, 40, 3), dtype=np.uint8)
    scene.center = 10, 10
    scene.probe.detect_with_support.return_value = ([dict(box=[4, 1, 10, 8])], [])
    assert scene.detect(frame)["direct"][0]["box"] == [0, 1, 4, 8]
    assert scene.probe.detect_with_support.call_args.args[0].shape[1] == 26
    scene.center = 20, 10
    scene.probe.detect_with_support.return_value = ([], [])
    scene.detect(frame)
    assert scene.probe.detect_with_support.call_args.args[0].shape[1] == 20
