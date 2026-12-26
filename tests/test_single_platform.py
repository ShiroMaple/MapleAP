"""Offline desktop combat checks. No capture, OS input, or saved user settings."""
from queue import SimpleQueue
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

from src.core.config import ConfigManager
from src.decision.single_platform import (
    MODE, PlatformCombat, PlatformExecutor, PlatformSession, SameFloor, calibrated_frame,
)
from src.decision.v09 import command
from tools.trial_v127 import BundledPlatform


@pytest.fixture
def profile(tmp_path):
    cfg = ConfigManager(user_path=str(tmp_path / "unused.yaml"))
    assert cfg.switch_profile("mscw_classic", persist=False)
    cfg.set("navigation.patrol_mode", MODE)
    return cfg.raw


def test_windows_client_alignment_keeps_pixels(profile):
    sizes = profile["navigation"][MODE]["capture_sizes"]
    w, h = sizes["win32"][0]
    client = np.full((h, w, 3), 173, np.uint8)
    frame = calibrated_frame(client, profile, "win32")
    assert frame.shape[:2] == tuple(reversed(sizes["darwin"][0]))
    assert not frame[:-h].any() and np.array_equal(frame[-h:], client)
    assert calibrated_frame(frame, profile, "darwin") is frame
    with pytest.raises(ValueError, match="Unsupported"):
        calibrated_frame(client[:, :-1], profile, "win32")


def test_session_detects_live_strategy_changes(profile, monkeypatch, tmp_path):
    cfg = ConfigManager(user_path=str(tmp_path / "state.yaml"))
    assert cfg.switch_profile("mscw_classic", persist=False)
    cfg.set("navigation.patrol_mode", MODE)
    monkeypatch.setattr("src.decision.single_platform.config", cfg)
    session = PlatformSession(deepcopy(profile), 1, Mock())
    assert not session.changed()
    cfg.set("navigation.single_platform.enabled", False)
    assert session.changed()


def test_frozen_combat_and_gui_supplies(profile, monkeypatch):
    profile["navigation"]["enable_dynamic_hunting"] = False
    profile["safety"]["health_monitor"].update(enabled=True, hp_enabled=False, mp_enabled=True)
    p = PlatformCombat(profile, None, Mock(), 1, SimpleQueue())
    assert isinstance(p.route, SameFloor)
    assert p.policy.cfg.reach == profile["navigation"][MODE]["attack_reach_px"]
    assert p.potion_keys == tuple(profile["keybindings"][k] for k in ("potion_hp", "potion_mp"))
    assert p.supply_guard.evaluate(50, 10, None, 1) == (None, "potion_mp")
    assert p.supply_guard.evaluate(10, 10, None, 1) == ("health", None)
    monkeypatch.setattr(BundledPlatform, "step", lambda *args: dict(
        action="attack", side="left", eligible=True, target_dx=10))
    row = p.step(None, 1)
    assert row["action"] == "wait" and not row["eligible"] and row["side"] is None
    monkeypatch.setattr(BundledPlatform, "step", lambda *args: dict(action="down", travel=True))
    assert p.step(None, 2)["reason"] == "unexpected_travel"


def test_floor_reference_follows_camera_and_rejects_drop(profile):
    p = PlatformCombat(profile, None, Mock(), 1, SimpleQueue())
    row = dict(platform=dict(feet=400), position=(500, 410), facing="right",
               **command("right", "explore", "right"))
    p.route.step(p, row, None, 1)
    p.scene.offset = (0, 90)
    row["platform"]["feet"] += 90
    p.route.step(p, row, None, 2)
    assert row["action"] == "right" and p.stop_reason is None
    row["platform"]["feet"] += 100
    p.route.step(p, row, None, 3)
    assert row["action"] == "pause" and p.stop_reason == "platform_changed"


def test_no_support_never_climbs(profile):
    p = PlatformCombat(profile, None, Mock(), 1, SimpleQueue())
    row = dict(platform=None, position=(500, 410), facing="back",
               **command("right", "explore", "right"))
    p.route.step(p, row, None, 1)
    assert row["action"] == "pause" and not row.get("travel")
    p.route.step(p, row, None, 1+p.route.timeout)
    assert p.stop_reason == "platform_lost"


def test_desktop_executor_rejects_travel_and_stale_intents(profile):
    strikes = SimpleQueue()
    p = PlatformCombat(profile, None, Mock(), 1, strikes)
    keys = Mock()
    e = PlatformExecutor(keys, profile["keybindings"], profile["input"]["humanizer"],
                         p.policy.cfg, lambda: None, 120, p.supply_guard.hp_stop_pct, clock=lambda: 1.,
                         cfg=p.cfg, strikes=strikes, supply_keys=profile["keybindings"],
                         supply_guard=p.supply_guard, supply_pulse=.001)
    row = dict(time=1., platform=dict(left=0, x=500, right=900), **command("left", "sweep", "left"))
    e.publish(row, Mock())
    assert e.apply(row.copy(), 1., 100) == "superseded"
    keys.key_down.assert_not_called()
    e.apply(row, 1., 100)
    assert e.held == "left" and e.dispatcher is None
    assert e.apply(dict(travel=True, action="grab"), 1., 100) == "unexpected_travel"
    assert e.held is None and e.stopped.is_set()
    keys.release_all.assert_called_once()


@pytest.mark.parametrize("change", ["focus_guard", "lie_detector", "profile", "keys"])
def test_guard_prerequisites(profile, change):
    if change == "profile":
        profile["navigation"][MODE]["enabled"] = False
    elif change == "keys":
        profile["keybindings"]["attack"] = profile["keybindings"]["left"]
    else:
        profile["safety"][change]["enabled"] = False
    with pytest.raises(ValueError):
        PlatformSession(profile, 1, Mock())


def test_candidate_coverage_and_detection(profile):
    import cv2
    from src.vision.mob_templates import pose_directory

    options = profile["navigation"][MODE]
    assert options["include_candidates"] is False
    baseline = PlatformCombat(profile, None, Mock(), 1, SimpleQueue())
    options["include_candidates"] = True
    enabled = PlatformCombat(profile, None, Mock(), 1, SimpleQueue())
    assert len(baseline.probe.poses_by_species) == 16
    assert len(enabled.probe.poses_by_species) == 58
    assert enabled.probe.identity["files"] == 550
    assert len(profile["vision"]["detection"]["template_benchmark"]["folders"]) == 8
    probe = enabled.probe._probe
    batch = probe.settings["candidate_batch"]
    cycle = (len(probe.candidates) + batch - 1) // batch
    seen = {id(p) for _ in range(cycle) for p in probe._scan_poses()}
    assert seen == {id(p) for p in enabled.probe.poses}
    folder = pose_directory(options["candidate_directory"]) / "ribbon_pig"
    image = cv2.imread(str(sorted(folder.glob("*.png"))[0]))
    assert not baseline.probe.detect(image)
    for _ in range(cycle):
        if any(h["species"] == folder.name for h in probe.detect(image)):
            break
    else:
        pytest.fail("Candidate never visited")
    assert any(h["species"] == folder.name for h in probe.detect(image))
    assert enabled.probe.detect(image) == []  # No foreground fallback before discovery
    options["candidate_directory"] = ""
    with pytest.raises(ValueError, match="directory"):
        PlatformCombat(profile, None, Mock(), 1, SimpleQueue())
