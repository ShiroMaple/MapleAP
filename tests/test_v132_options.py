"""Regression tests for trial_v132 duration and candidate-species options."""
from copy import deepcopy
from unittest.mock import Mock

import pytest
import yaml

from src.decision.v09 import ROOT, command
from tools.trial_v131 import DropPlatform
from tools.trial_v132 import PassageTrip, variant


@pytest.mark.parametrize(
    ("options", "expected_seconds", "expected_species"),
    [
        ({}, 120, 8),
        ({"seconds": 300, "include_candidates": True}, 300, 58),
    ],
)
def test_trial_v132_options_and_profile_immutability(
    monkeypatch, options, expected_seconds, expected_species
):
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    snapshot = deepcopy(profile)
    monkeypatch.setattr(
        DropPlatform,
        "step",
        lambda *a, **kw: dict(position=(300, 610), **command("pause", "observe")),
    )

    pipe = variant()[0](
        profile, (300, 610), Mock(waiting=False), executing=False, **options
    )
    assert len(pipe.probe.poses_by_species) == expected_species
    assert pipe.route is None

    captured = 12.5
    pipe.step(None, captured)
    assert isinstance(pipe.route, PassageTrip)
    assert pipe.route.deadline == captured + expected_seconds
    assert not pipe.stop_reason

    pipe.step(None, captured + 5)
    assert pipe.route.deadline == captured + expected_seconds
    assert profile == snapshot


@pytest.mark.parametrize("flags", [
    ["--hp-pct", "-1"], ["--hp-pct", "nan"], ["--mp-pct", "100.1"], ["--mp-pct", "inf"],
    ["--seconds", "0"], ["--seconds", "-1"], ["--seconds", "1.5"],
    ["--no-tail"], ["--no-tail", "--final-only", "--strike-samples"],
])
def test_invalid_trial_flags_rejected_before_capture(monkeypatch, flags):
    from tools import trial_v111 as runner
    import sys

    run = Mock()
    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(runner.config, "user_path", runner.config.user_path)
    monkeypatch.setattr(sys, "argv", [
        "trial_v132", "--profile", "mscw_classic", "--execute", "--output", "unused", *flags,
    ])
    with pytest.raises(SystemExit) as exc:
        runner.main(variant=variant(), custom_trial=True)
    assert exc.value.code == 2
    run.assert_not_called()

@pytest.mark.parametrize(("options", "hp", "mp", "action"), [
    ({}, 50, 50, None),
    ({}, 49, 10, "potion_hp"),
    ({}, 60, 49, "potion_mp"),
    ({"hp_pct": 0, "mp_pct": 0}, 46, 0, None),
    ({"hp_pct": 0, "mp_pct": 100}, 46, 99, "potion_mp"),
    ({"hp_pct": 100, "mp_pct": 0}, 99, 0, "potion_hp"),
    ({"hp_pct": 100, "mp_pct": 100}, 100, 100, None),
    ({"hp_pct": 65.5, "mp_pct": 25}, 65, 20, "potion_hp"),
    ({"hp_pct": 40, "mp_pct": 25}, 46, 25, None),
    ({"hp_pct": 40}, 35, 100, "potion_hp"),
    ({}, 45, 100, "potion_hp"),
    ({}, 25.1, 100, "potion_hp"),
])
def test_trial_supply_percentages(options, hp, mp, action):
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    pipe = variant()[0](profile, (300, 610), Mock(waiting=False), executing=False, **options)
    guard = pipe.supply_guard
    assert guard.hp_heal_pct == options.get("hp_pct", 50)
    assert guard.mp_heal_pct == options.get("mp_pct", 50)
    assert guard.evaluate(hp, mp, None, 0) == (None, action)
    assert guard.hp_stop_pct == 25
    assert guard.evaluate(25, mp, None, 0) == ("health", None)
    assert guard.evaluate(24.9, mp, None, 0) == ("health", None)


def test_v132_camera_and_late_floor_switch():
    from src.decision.v10 import V10Trip

    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    pipe = variant()[0](profile, (300, 610), Mock(waiting=False), executing=False)
    assert pipe.scene.camera.cfg.consensus == 0.55
    assert pipe.scene.options["recovery_sec"] == 1.2
    assert pipe.scene.options["landing_recovery_sec"] == 1.6
    route = PassageTrip(pipe.cfg, pipe.v10_cfg, 0, 120)
    route.phase, route.until = "combat", route.deadline
    route.last_landed_at = 117
    route.switch_times.extend(range(90, 96))
    assert not V10Trip._can_consider_switch(route, 118)
    assert V10Trip._can_consider_switch(route, 119.9)
    assert not V10Trip._can_consider_switch(route, 120)
    route.switch_times.extend(range(96, 102))
    assert not V10Trip._can_consider_switch(route, 119.9)
    loop = Mock()
    route.step(loop, {}, None, 120)
    loop.stop.assert_called_once_with("deadline")


@pytest.mark.parametrize("lower", [True, False])
def test_empty_minimap_drop_without_lower_mobs(monkeypatch, lower):
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    pipe = variant()[0](profile, (300, 610), Mock(waiting=False), executing=False)
    route = PassageTrip(pipe.cfg, pipe.v10_cfg, 0, 120)
    route.phase, route.until, route.home = "combat", 120, 300
    route.empty_since = 1
    pipe.search.scan.goal = None
    pipe.targets = Mock(return_value=[])
    route._explore_rope = Mock()
    monkeypatch.setattr("src.decision.v132.lower_floor_hint", lambda *_: lower)
    row = dict(reason="empty", action="wait", facing="right", position=(200, 300),
               platform=dict(x=200, feet=300, left=100, right=450))
    route._explore(pipe, row, None, 10)
    if not lower:
        route._explore_rope.assert_called_once()
        assert route.drop_attempts == 0
        return
    assert row["reason"] == "drop_jump" and row["action"] == "down"
    assert route.drop_dest is None
    row["platform"]["feet"] = 420
    for i in range(1, 9):
        route._step_drop(pipe, row, None, 10+i/10)
        if route.phase == "combat":
            break
    assert route.drop_successes == 1 and route.home == 420


def test_camera_rebase_after_gap_keeps_deadline(monkeypatch):
    import numpy as np
    from src.decision.v112 import LostTranslation
    from tools import trial_v132

    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    pipe = variant()[0](profile, (300, 610), Mock(waiting=False), executing=False)
    pipe.route = PassageTrip(pipe.cfg, pipe.v10_cfg, 1, 120)
    old = pipe.scene
    old.last = 1
    old.camera.inspect = Mock(side_effect=LostTranslation("consensus"))
    monkeypatch.setattr(trial_v132, "locate", lambda *_: (350, 610))
    image = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
    image[608:612, 345:355] = 255
    for i in range(1, 15):
        frame = dict(seq=i, captured=1+i/10, overlays=[],
                     streams={"external": dict(direct=[], partial_candidates=[])})
        result = pipe.scene.step(image, frame)
        assert result["registered"] and not result["reference"]
        if pipe.scene is old:
            assert old.last == frame["captured"]
    assert pipe.scene is not old and pipe.center == (350, 610)
    assert pipe.route.deadline == 121 and pipe.rebuilding
    assert pipe._relocalize(image, 3) is None
