"""Offline mock wiring tests for opt-in LocalBattle integration in trial_v14."""
import json
import sys
from copy import deepcopy
from queue import SimpleQueue
from types import ModuleType
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.throw_policy import ThrowPolicy
from src.decision.v09 import ROOT, NameplateUnavailable, command
from src.decision.v112 import LostTranslation, RecoveringScene
from tools import trial_v14


LOCAL_CFG = {"enabled": True, "horizon_sec": 0.4}


def _install_fake_local_battle(monkeypatch, step_impl=None):
    instances = []

    class FakeLocalBattle:
        def __init__(self, tracker, cfg, policy, repeat_sec, bars):
            self.tracker = tracker
            self.cfg = cfg
            self.policy = policy
            self.repeat_sec = repeat_sec
            self.bars = bars
            self.calls = []
            self.sents = []
            self.step_impl = step_impl
            instances.append(self)

        def step(self, row, image, direct, now, offset, *, reset=None):
            self.calls.append(dict(
                row=dict(row),
                has_image=image is not None,
                direct=list(direct),
                now=now,
                offset=offset,
                reset=reset,
            ))
            if reset is not None:
                row["inference"] = {"reset": reset}
                return
            if self.step_impl is not None:
                self.step_impl(self, row, image, direct, now, offset)
            else:
                row["inference"] = {"state": "idle", "tracks": len(direct)}

        def sent(self, row, at):
            self.sents.append((row, at))

    mod = ModuleType("src.decision.local_battle")
    mod.LocalBattle = FakeLocalBattle
    monkeypatch.setitem(sys.modules, "src.decision.local_battle", mod)
    return instances


def _load_profile(job="assassin", character="assassin_main", attack_key="jump+a", local_cfg=None):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(base, job, character, attack_key=attack_key)
    if local_cfg is not None:
        profile["loadout"]["job"]["local_battle"] = deepcopy(local_cfg)
    return profile


def _make_pipe(monkeypatch, *, local_cfg=LOCAL_CFG, job="assassin", character="assassin_main",
               attack_key="jump+a", step_impl=None, local_events=None, with_variant=False):
    instances = _install_fake_local_battle(monkeypatch, step_impl=step_impl)
    profile = _load_profile(job, character, attack_key, local_cfg=local_cfg)
    if with_variant:
        pipe_cls, ex_cls, _ = trial_v14.variant()
        pipe = pipe_cls(profile, (500, 610), Mock(waiting=False), executing=False)
        return pipe, ex_cls, profile, instances
    pipe = trial_v14.PriorityPlatform(
        profile, (500, 610), Mock(waiting=False),
        executing=False, strikes=SimpleQueue(), local_events=local_events,
    )
    return pipe, None, profile, instances


def _make_executor(ex_cls, pipe, profile, *, clock=0.0):
    keys = Mock()
    ex = ex_cls(
        keys,
        profile["keybindings"],
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
        pipe.policy.cfg,
        lambda: None,
        500.0,
        25.0,
        clock=Mock(return_value=clock),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return ex, keys


def _patch_super_step(monkeypatch, fn):
    monkeypatch.setattr(trial_v14.PassagePlatform, "step", fn)


def _blank_frame():
    return np.zeros((796, 1366, 3), dtype=np.uint8)


def _combat_row(**overrides):
    row = dict(
        phase="combat",
        position=(500, 610),
        facing="right",
        camera=dict(view="stable"),
        platform=dict(left=0, right=1000, feet=600, x=500),
        world_x=500,
        world_feet=600,
        supply=None,
        travel=False,
        age_ms=10.0,
        process_ms=10.0,
        **command("wait", "empty"),
    )
    row.update(overrides)
    return row


def test_only_enabled_jobs_construct_local_battle(monkeypatch):
    pipe_off, _, _, instances = _make_pipe(monkeypatch, local_cfg=None, job="magician", character="shiftgolf", attack_key=None)
    assert pipe_off.local_battle is None
    assert "local_battle" not in pipe_off.cfg
    assert not instances

    pipe_false, _, _, instances = _make_pipe(monkeypatch, local_cfg={"enabled": False})
    assert pipe_false.local_battle is None
    assert "local_battle" not in pipe_false.cfg
    assert not instances

    with pytest.raises(ValueError, match="ThrowPolicy"):
        _make_pipe(monkeypatch, local_cfg=LOCAL_CFG, job="magician", character="shiftgolf", attack_key=None)

    pipe_on, _, _, instances = _make_pipe(monkeypatch, local_cfg=LOCAL_CFG)
    assert len(instances) == 1
    battle = instances[0]
    assert pipe_on.local_battle is battle
    assert isinstance(battle.policy, ThrowPolicy)
    assert battle.tracker is pipe_on.tracker
    assert battle.cfg == LOCAL_CFG
    assert battle.repeat_sec == pipe_on.cfg["repeat"]["repeat_sec"]
    assert battle.bars is pipe_on.policy.bars
    assert pipe_on.cfg["local_battle"] == LOCAL_CFG


def test_local_battle_isolated_from_world_tracker_clear_and_camera_recovery(monkeypatch):
    pipe, _, _, instances = _make_pipe(monkeypatch)
    battle = instances[0]
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600
    frame = _blank_frame()
    hit = dict(box=[600, 560, 640, 600], species="mob", score=0.9)

    def step1(self, f, at, clock):
        self.direct = [hit]
        self.scene.trackers["external"] = object()
        return _combat_row()

    _patch_super_step(monkeypatch, step1)
    row1 = pipe.step(frame, 1.0, clock=lambda: 1.01)
    assert battle.calls[-1]["reset"] is None
    assert battle.calls[-1]["direct"] == [hit]
    assert json.dumps(row1["inference"])

    # LostTranslation / camera_recovery clears world trackers, must NOT reset LocalBattle.
    def step2(self, f, at, clock):
        self.direct = [hit]
        self.scene.pending_since = at
        self.scene.trackers.clear()
        return _combat_row(
            position=None, facing=None, platform=None, world_x=None, world_feet=None,
            camera=dict(view="uncertain"), **command("pause", "camera_recovery"),
        )

    monkeypatch.setattr(trial_v14, "locate", Mock(side_effect=NameplateUnavailable(0.2, 0.1, dict(plate_score=0.7, plate_margin=0.1))))
    _patch_super_step(monkeypatch, step2)
    row2 = pipe.step(frame, 1.1, clock=lambda: 1.11)
    assert battle.calls[-1]["reset"] is None
    assert battle.calls[-1]["direct"] == [hit]
    assert row2["local_reacquired"] is False
    assert row2["action"] == "pause" and row2["reason"] == "camera_recovery"


def test_camera_recovery_detect_retains_last_active_poses_temporarily(monkeypatch):
    pipe, _, _, instances = _make_pipe(monkeypatch)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase = "combat"
    frame = _blank_frame()
    pose = ("mob", None, None, 40, 40)
    seen_active = []

    def fake_super_detect(self, f):
        seen_active.append(tuple(self.discovery.active_poses))
        return dict(direct=[dict(box=[600, 560, 640, 600], species="mob", score=0.9)] if self.discovery.active_poses else [],
                    partial_candidates=[])

    monkeypatch.setattr(trial_v14.PassagePlatform, "detect", fake_super_detect)
    pipe.corner = None
    pipe.discovery.active_poses = (pose,)
    pipe._detect_at = 10.0
    assert len(pipe.detect(frame)["direct"]) == 1

    # Active poses briefly disappear right before/during camera_recovery.
    pipe.discovery.active_poses = ()
    pipe._detect_at = 10.5
    assert len(pipe.detect(frame)["direct"]) == 1
    assert pipe.discovery.active_poses == ()
    assert seen_active[-1] == (pose,)

    # Past the bounded hold window, detection stops scanning stale poses.
    hold = max(pipe.tracker.overlay_memory_sec, pipe.scene.options["landing_recovery_sec"])
    pipe._detect_at = 10.5 + hold + 1.0
    assert pipe.detect(frame)["direct"] == []
    assert seen_active[-1] == ()


def test_camera_recovery_reacquires_plate_for_stationary_local_attack_without_polluting_world(monkeypatch):
    def emit_local(battle, row, image, direct, now, offset):
        row.update(
            command("attack", "local_attack", "left"),
            eligible=True, target_dx=-180, target_dy=0, target_species="mob",
            inference={"state": "predicted", "source": "local"},
        )

    pipe, ex_cls, profile, instances = _make_pipe(monkeypatch, step_impl=emit_local, with_variant=True)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600
    original_center = pipe.center
    original_offset = pipe.scene.offset
    pipe.scene.pending_since = 1.0
    pipe.pose = Mock(read=Mock(return_value="left"))
    monkeypatch.setattr(trial_v14, "locate", Mock(return_value=(420, 610)))

    def fake_super_step(self, f, at, clock):
        self.direct = []
        return _combat_row(
            position=None, facing=None, platform=None, world_x=None, world_feet=None,
            camera=dict(view="uncertain"), **command("pause", "camera_recovery"),
        )

    _patch_super_step(monkeypatch, fake_super_step)
    row = pipe.step(_blank_frame(), 1.0, clock=lambda: 1.02)
    assert row["local_reacquired"] is True
    assert row["action"] == "attack" and row["reason"] == "local_attack"
    assert row["eligible"] is True and row["stationary"] is True and row["combat_lock"] is True
    assert row["position"] == (420, 610) and row["facing"] == "left" and row["side"] == "left"
    assert row["platform"] is None and row["world_x"] is None and row["world_feet"] is None
    assert pipe.center == original_center and pipe.scene.offset == original_offset
    assert row["inference"] == {"state": "predicted", "source": "local"}

    # Executes via stationary_attack: attack key only, NO jump, NO turn, NO move.
    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.02)
    row["time"] = 1.0
    ex.latest = row
    assert ex.apply(row, 1.0, 90.0) == "attack"
    assert keys.mock_calls == [call.key_down("a"), call.key_up("a")]
    sent_row, sent_at = pipe.local_events.get_nowait()
    assert sent_row is row and sent_at == 1.02


def test_camera_recovery_preserves_supply_and_blocks_local_attack(monkeypatch):
    def emit_local(battle, row, image, direct, now, offset):
        row.update(
            command("attack", "local_attack", "right"),
            eligible=True, inference={"state": "predicted"},
        )

    pipe, ex_cls, profile, instances = _make_pipe(monkeypatch, step_impl=emit_local, with_variant=True)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600
    pipe.scene.pending_since = 1.0
    pipe.pose = Mock(read=Mock(return_value="right"))
    monkeypatch.setattr(trial_v14, "locate", Mock(return_value=(420, 610)))

    def fake_super_step(self, f, at, clock):
        self.supply_guard.evaluate(50.0, 90.0, None, at)
        self.direct = []
        # Simulate StablePlatform/ResetPlatform clearing supply on camera_recovery.
        return _combat_row(
            position=None, facing=None, platform=None, supply=None,
            camera=dict(view="uncertain"), **command("pause", "camera_recovery"),
        )

    _patch_super_step(monkeypatch, fake_super_step)
    row = pipe.step(_blank_frame(), 1.0, clock=lambda: 1.02)
    assert row["supply"] == "potion_hp"
    assert row["action"] == "pause" and row["reason"] == "camera_recovery"
    assert row["position"] is None and row["facing"] is None
    assert row["local_reacquired"] is True
    assert row["inference"] == {"state": "predicted"}

    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.02)
    row["time"] = 1.0
    ex.latest = row
    assert ex.apply(row, 1.0, 50.0) == "potion_hp"
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift")]
    assert pipe.local_events.empty()


def test_inference_pause_prevents_short_step_penetration(monkeypatch):
    def emit_pause(battle, row, image, direct, now, offset):
        row.update(command("pause", "local_pause"), inference={"state": "paused"})

    pipe, ex_cls, profile, _ = _make_pipe(monkeypatch, step_impl=emit_pause, with_variant=True)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600

    def fake_super_step(self, f, at, clock):
        self.direct = []
        return _combat_row(
            step_side="right", probe_room=50, edge_turn="right",
            **command("pause", "narrow_support"),
        )

    _patch_super_step(monkeypatch, fake_super_step)
    row = pipe.step(_blank_frame(), 1.0, clock=lambda: 1.01)
    assert row["action"] == "pause" and row["reason"] == "local_pause"
    assert "step_side" not in row and "probe_room" not in row and "edge_turn" not in row

    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.01)
    ex.recovery_options = dict(step_clearance_px=30, turn_clearance_px=5, step_sec=0.05,
                               turn_sec=0.02, retry_sec=0.2, unlock_sec=1.0)
    row["time"] = 1.0
    ex.latest = row
    assert ex.apply(row, 1.0, 90.0) != "right"
    keys.key_down.assert_not_called()


def test_direct_attack_priority_and_expiry_and_facing_protections(monkeypatch):
    def emit_local(battle, row, image, direct, now, offset):
        row.update(command("attack", "local_attack", "left"), eligible=True,
                   inference={"state": "predicted"})

    pipe, _, _, _ = _make_pipe(monkeypatch, step_impl=emit_local)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600

    # Fresh direct attack must win over local_attack.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(
        **{**command("attack", "direct", "right"), "eligible": True},
    ))
    row = pipe.step(_blank_frame(), 1.0, clock=lambda: 1.01)
    assert row["action"] == "attack" and row["reason"] == "direct" and row["side"] == "right"

    # head_only must block local_attack.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(
        facing="left", head_only=True,
    ))
    row = pipe.step(_blank_frame(), 1.05, clock=lambda: 1.06)
    assert row["action"] == "wait" and row["reason"] == "empty"

    # Expired scan must not become local_attack.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(
        facing="left", age_ms=pipe.policy.cfg.grace * 1000 + 50, **command("pause", "late_scan"),
    ))
    row = pipe.step(_blank_frame(), 1.1, clock=lambda: 1.11)
    assert row["action"] == "pause" and row["reason"] == "late_scan"

    # Facing mismatch must block local_attack.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(facing="right"))
    row = pipe.step(_blank_frame(), 1.2, clock=lambda: 1.21)
    assert row["action"] == "wait" and row["reason"] == "empty"

    # Predicted/back facing during reacquisition cannot authorize attack.
    pipe.scene.pending_since = 1.3
    pipe.pose = Mock(read=Mock(return_value="back"))
    monkeypatch.setattr(trial_v14, "locate", Mock(return_value=(420, 610)))
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(
        position=None, facing=None, platform=None, camera=dict(view="uncertain"),
        **command("pause", "camera_recovery"),
    ))
    row = pipe.step(_blank_frame(), 1.3, clock=lambda: 1.31)
    assert row["action"] == "pause" and row["reason"] == "camera_recovery"
    assert row["position"] is None and row["facing"] is None and row["local_reacquired"] is True


def test_sent_queue_feedback_for_normal_and_stationary_independent_of_casts_and_trials(monkeypatch):
    pipe, ex_cls, profile, instances = _make_pipe(monkeypatch, with_variant=True)
    battle = instances[0]
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600
    ex, keys = _make_executor(ex_cls, pipe, profile, clock=1.0)
    ex.buffs = None

    # Normal attack on species with casts=1 (not queued into strikes) still feeds local_events.
    normal_row = _combat_row(
        time=1.0, target_species="one_shot_mob",
        **{**command("attack", "direct", "right"), "eligible": True},
    )
    ex.latest = normal_row
    ex.pending = ("right", 0.95)
    assert ex.apply(normal_row, 1.0, 90.0) == "attack"
    assert ex.strikes.empty()
    assert not pipe.local_events.empty()

    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row())
    pipe.step(_blank_frame(), 1.05, clock=lambda: 1.06)
    assert battle.sents == [(normal_row, 1.0)]

    # Stationary attack also feeds local_events (keep frame gap <= max_gap_sec).
    pipe.step(_blank_frame(), 1.45, clock=lambda: 1.46)
    ex.clock.return_value = 1.85
    stat_row = _combat_row(
        time=1.85, platform=None, combat_lock=True, stationary=True,
        **{**command("attack", "local_attack", "right"), "eligible": True},
    )
    ex.latest = stat_row
    assert ex.apply(stat_row, 1.85, 90.0) == "attack"
    pipe.step(_blank_frame(), 1.90, clock=lambda: 1.91)
    assert battle.sents[-1] == (stat_row, 1.85)

    # Expired/low-HP/unfocused local_attack must NOT fire or emit sent feedback.
    ex.clock.return_value = 5.0
    stale_attack = _combat_row(
        time=3.0, platform=None, combat_lock=True, stationary=True,
        **{**command("attack", "local_attack", "right"), "eligible": True},
    )
    ex.latest = stale_attack
    assert ex.apply(stale_attack, 3.0, 90.0) == "discarded"
    assert pipe.local_events.empty()

    ex.clock.return_value = 5.1
    low_hp_attack = _combat_row(
        time=5.1, platform=None, combat_lock=True, stationary=True,
        **{**command("attack", "local_attack", "right"), "eligible": True},
    )
    ex.latest = low_hp_attack
    assert ex.apply(low_hp_attack, 5.1, 20.0) == "health"
    assert pipe.local_events.empty()
    ex.stopped.clear()
    ex.reason = None

    ex.guard = lambda: "focus"
    ex.clock.return_value = 6.0
    unfocused_attack = _combat_row(
        time=6.0, platform=None, combat_lock=True, stationary=True,
        **{**command("attack", "local_attack", "right"), "eligible": True},
    )
    ex.latest = unfocused_attack
    assert ex.apply(unfocused_attack, 6.0, 90.0) == "focus"
    assert pipe.local_events.empty()

    # New trial reusing the same queue must drain leftovers from the previous run.
    stale_row = dict(time=0.5, reason="old_trial")
    pipe.local_events.put((stale_row, 0.5))
    pipe2, _, _, instances2 = _make_pipe(monkeypatch, local_events=pipe.local_events)
    pipe2.route = pipe2.route_class(pipe2.cfg, pipe2.v10_cfg, 0.0, 120.0)
    pipe2.route.phase, pipe2.route.home = "combat", 600
    pipe2.step(_blank_frame(), 3.0, clock=lambda: 3.01)
    assert instances2[0].sents == []

    # Pre-reset attack delivered right after reset must be ignored.
    pipe2.local_events.put((dict(time=3.0), 3.01))
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(phase="drop"))
    pipe2.step(_blank_frame(), 3.1, clock=lambda: 3.11)
    pipe2.local_events.put((dict(time=3.05), 3.12))
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row())
    pipe2.step(_blank_frame(), 3.2, clock=lambda: 3.21)
    assert instances2[0].sents == []

    # Two independent variant() calls use independent queues.
    p_a, e_a, _ = trial_v14.variant()
    assert p_a.keywords["local_events"] is e_a.keywords["local_events"]
    p_b, _, _ = trial_v14.variant()
    assert p_a.keywords["local_events"] is not p_b.keywords["local_events"]


def test_reset_reasons_for_phase_floor_relocalize_gap_and_stop(monkeypatch):
    pipe, _, _, instances = _make_pipe(monkeypatch)
    battle = instances[0]
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600

    # Baseline combat frame.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row())
    pipe.step(_blank_frame(), 1.0, clock=lambda: 1.01)
    assert battle.calls[-1]["reset"] is None

    # Non-combat phase resets.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(phase="drop"))
    row = pipe.step(_blank_frame(), 1.1, clock=lambda: 1.11)
    assert battle.calls[-1]["reset"] == "phase_drop"
    assert row["inference"] == {"reset": "phase_drop"}

    # Travel during combat resets.
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(travel=True, reason="hang_climb"))
    pipe.step(_blank_frame(), 1.2, clock=lambda: 1.21)
    assert battle.calls[-1]["reset"] == "hang_climb"

    # Floor landing resets.
    pipe.route.home = 720
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row(reason="drop_landed"))
    pipe.step(_blank_frame(), 1.3, clock=lambda: 1.31)
    assert battle.calls[-1]["reset"] == "drop_landed"

    # Relocalize (new scene) resets and clears cached poses.
    pipe._last_active_poses = (("mob", None, None, 40, 40),)
    pipe._local_relocalized = True
    _patch_super_step(monkeypatch, lambda self, f, at, clock: _combat_row())
    pipe.step(_blank_frame(), 1.4, clock=lambda: 1.41)
    assert battle.calls[-1]["reset"] == "relocalize"
    assert pipe._last_active_poses == ()

    # Large capture gap resets.
    pipe.step(_blank_frame(), 1.4 + pipe.tracker.max_gap_sec + 0.5, clock=lambda: 5.0)
    assert battle.calls[-1]["reset"] == "gap"

    # Safety stop resets.
    pipe.stop("human_required")
    row = pipe.step(_blank_frame(), 2.6, clock=lambda: 2.61)
    assert battle.calls[-1]["reset"] == "human_required"
    assert row["inference"] == {"reset": "human_required"}


def test_real_lost_translation_keeps_local_battle_alive_without_reset(monkeypatch):
    def emit_local(battle, row, image, direct, now, offset):
        row.update(
            command("attack", "local_attack", "left"),
            eligible=True, target_dx=-150, target_dy=0, target_species="mob",
            inference={"state": "predicted", "direct": len(direct)},
        )

    pipe, _, _, instances = _make_pipe(monkeypatch, step_impl=emit_local)
    battle = instances[0]
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600
    pipe.scene.registered = True
    pipe.scene.trackers["external"] = object()
    hit = dict(box=[250, 560, 290, 600], species="mob", score=0.92)

    monkeypatch.setattr(pipe.warning, "poll", lambda frame: (False, None))
    monkeypatch.setattr(pipe, "read_vitals", lambda frame: (90.0, 90.0))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    monkeypatch.setattr(pipe, "detect", lambda frame: _set_direct(pipe, [hit]))
    monkeypatch.setattr(RecoveringScene.__bases__[0], "step",
                        Mock(side_effect=LostTranslation("tracks")))
    monkeypatch.setattr(trial_v14, "locate", Mock(return_value=(420, 610)))
    pipe.pose = Mock(read=Mock(return_value="left"))

    row = pipe.step(_blank_frame(), 1.0, clock=lambda: 1.01)
    assert pipe.scene.pending_since == 1.0
    assert pipe.scene.trackers == {}
    assert battle.calls[-1]["reset"] is None
    assert battle.calls[-1]["direct"] == [hit]
    assert row["local_reacquired"] is True
    assert row["action"] == "attack" and row["reason"] == "local_attack"
    assert row["stationary"] is True and row["platform"] is None
    assert row["inference"] == {"state": "predicted", "direct": 1}


def _set_direct(pipe, hits):
    pipe.direct = hits
    return dict(direct=list(hits), partial_candidates=[])
