"""End-to-end offline checks of the V0.15 planner, shared feedback channels and mock keys."""
from copy import deepcopy
from unittest.mock import Mock, call

import pytest
import yaml

from src.version import __version__ as APP_VERSION
from src.decision.loadout import input_timing, resolve, with_identity_job
from src.decision.patrol_options import configure_run
from src.decision.v09 import ROOT
from src.decision.v112 import trial_profile
from tests.test_close_throw import _make_executor, _row as attack_row
from tests.test_local_battle import _mob, _row
from tests.test_repeat_throw import fire
from tests.test_step_throw import sample
from tests.test_trial_buffs import tick
from tools import trial_v14, trial_v141, trial_v15


@pytest.fixture
def base():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def run_pair(profile, *, floor="same"):
    pipe_cls, actor, _ = trial_v15.variant()
    pipe = pipe_cls(profile, (500, 373), Mock(waiting=False), executing=False, floor_strategy=floor)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase = "combat"
    pipe.route.home = 363
    ex, keys = _make_executor(actor, pipe, profile, clock=1.02)
    assert ex.local_events is (pipe.local_events if pipe.local_battle is not None else None)
    assert isinstance(pipe.route, trial_v141.MemoryTrip)
    return pipe, ex, keys


def test_threshold_edits_never_reenable_pose_dependent_actions():
    from src.decision.live_settings import LiveSettings
    pipe, actor = Mock(local_battle=None), Mock(pose_missing=True)
    LiveSettings(52, 47, True, True).apply(pipe, actor)
    assert pipe.supply_guard.hp_heal_pct == 52
    assert pipe.supply_guard.mp_heal_pct == 47
    assert not actor.skip_aligned_turn


@pytest.mark.parametrize("mode", ["walk", "timed"])
def test_route_only_modes_keep_cooldown_and_returns(base, mode):
    profile = resolve(base, "assassin", attack_key="jump+a")
    profile["loadout"]["combat_mode"] = mode
    pipe, ex, keys = run_pair(profile)
    assert pipe.local_battle is None
    assert pipe.detect(None)["direct"] == [] and pipe.targets(None, None) == []
    move = dict(action="right", reason="explore", combat_mode=mode, eligible=False, position=(500, 363))
    assert tick(ex, 1., **move) == "right"
    assert tick(ex, 1.15, **move) == ("attack" if mode == "timed" else "hold_right")
    for t in (1.3, 1.5):
        assert tick(ex, t, **move) in ("right", "hold_right")
    assert tick(ex, 1.97, **dict(move, reason="bounds_return")) != "attack"
    for t, kw in enumerate((dict(facing=None), dict(platform=None), dict(hungry=True),
                            dict(reason="bounds_return"), dict(action="pause", reason="edge_guard")), 2):
        tick(ex, t, **move)
        assert tick(ex, t+.2, **dict(move, **kw)) != "attack"
        ex._last_patrol_move = None
    tick(ex, 10., **move)
    ex.guard = lambda: "focus"
    assert tick(ex, 10.1, **move) == "focus"
    attack = profile["keybindings"]["attack"]
    assert keys.key_down.call_args_list.count(call(attack)) == int(mode == "timed")
    assert keys.key_up.call_args_list.count(call(attack)) == int(mode == "timed")
    assert {event.args[0] for event in keys.key_down.call_args_list} == {
        profile["keybindings"]["right"], ex.bindings["pet_food"]} | ({attack} if mode == "timed" else set())


@pytest.mark.parametrize("job,trigger,kind,reach,repeat", [
    ("assassin", "jump+a", "cone", 400, .8),
    ("magician", None, "rect", 300, .85),
])
def test_job_and_run_boundaries(base, job, trigger, kind, reach, repeat):
    prof = resolve(base, job, attack_key=trigger)
    saved = deepcopy(prof)
    first, actor, _ = run_pair(prof)
    assert first.version == APP_VERSION
    assert first.policy.attack_range.kind == kind
    assert first.policy.attack_range.reach == reach == first.scene.density.reach
    assert actor.repeat_sec == repeat
    assert first.scene.support.cfg.settle_frames == (3 if job == "magician" else 2)
    assert first.scene.support.cfg.settle_frames == prof["loadout"]["job"]["patrol_settle_frames"]
    assert prof["vision"]["detection"]["motion"]["support"]["settle_frames"] == 3
    assert first.local_battle is None or not first.local_battle.allow_prediction
    opt = configure_run(trial_profile(prof, 240), predict_attacks=True, one_shot=True)
    second, other, _ = run_pair(opt)
    assert second.policy.attack_range.reach == 240 == second.scene.density.reach
    assert second.local_battle.allow_prediction and second.local_battle.one_shot
    assert actor.local_events is not other.local_events and actor.move_lease is not other.move_lease
    assert first.policy.attack_range.reach == reach
    assert prof == saved
    third, _, _ = run_pair(configure_run(opt))
    assert third.local_battle is None or not third.local_battle.allow_prediction
    assert third.local_battle is None or not third.local_battle.one_shot
    if job == "magician":
        assert second.local_battle.prediction_only and third.local_battle is None
        assert not other.jump_combo and not other.close_throw
    else:
        legacy = trial_v14.variant()[0](prof, (500, 373), Mock(waiting=False), executing=False)
        assert legacy.local_battle.allow_prediction  # Legacy defaults are frozen.


@pytest.mark.parametrize("job", ["magician", "assassin"])
@pytest.mark.parametrize("allow", [False, True])
def test_predict_attacks_gate_reaches_planner_and_keys(base, job, allow):
    prof = configure_run(resolve(base, job, attack_key="jump+a" if job == "assassin" else None),
                         predict_attacks=allow)
    pipe, actor, keys = run_pair(prof)
    # Use an observed target in each of two frames, followed by a flicker.
    for i in range(3):
        at = 1. + i * .06
        pipe.direct = [_mob(650, feet=363)] if i < 2 else []
        row = attack_row(at, action="wait", reason="empty")
        if pipe.local_battle is not None:
            pipe._step_local_battle(None, row, at, lambda: at + .01)
    if not allow:
        assert row["action"] != "attack"
        if pipe.local_battle is not None:
            assert "prediction_disabled" in row["inference"]["invalidations"]
        return
    assert row["action"] == "attack" and row["inference"]["evidence"] == "predicted"
    assert row["stationary"] and row["facing"] == row["side"]
    actor.clock.return_value = at + .02
    actor.publish(row, Mock())
    assert actor.apply(row, at, 90.) == "attack"
    assert keys.key_down.call_args_list == [call(prof["keybindings"]["attack"])]
    assert not pipe.local_events.empty()
    # Only actual emission spends this track's permission.
    pipe.direct = []
    missed = attack_row(at + .08)
    pipe._step_local_battle(None, missed, at + .08, lambda: at + .09)
    assert missed["action"] != "attack"
    assert "predicted_limit" in missed["inference"]["invalidations"]


@pytest.mark.parametrize("job", ["magician", "assassin"])
def test_prediction_does_not_authorize_turn_or_move(base, job):
    prof = configure_run(resolve(base, job, attack_key="jump+a" if job == "assassin" else None),
                         predict_attacks=True)
    pipe, _, _ = run_pair(prof)
    for i in range(3):
        row = _row(action="wait", reason="empty", facing="left",
                   platform=dict(x=700, left=40, right=1220, feet=570))
        pipe.local_battle.step(row, None, [_mob(860, feet=570)] if i < 2 else [], 1 + .06 * i, (0, 0))
    assert row["action"] in ("pause", "wait")
    assert not row.get("eligible")


def test_same_floor_burst_and_upper_terrace_share_one_throw_strategy(base):
    prof = configure_run(resolve(base, "assassin", attack_key="jump+a"), predict_attacks=True)
    pipe, ex, keys = run_pair(prof)
    row = attack_row(1., action="attack", reason="direct", side="right", eligible=True,
                     close_throw=True, throw_mode="normal", combat_lock=True)
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 90.) == "attack"
    for _ in range(3):
        assert fire(ex)["continued_throw"]
    assert keys.key_down.call_args_list == [call("alt"), call("a")] * 4

    frame = sample(pipe, True, x=820, dy=-63)
    pipe.policy.step(frame, "external")
    high = dict(phase="combat", platform=frame["reference"], eligible=True, target_dx=220,
                facing="right", action="attack")
    pipe.attack_strategy.prioritize(high, 1., policy=pipe.policy)
    assert high["throw_mode"] == "high"
    assert not pipe.policy.attack_range.allows_floor(580, 359)


@pytest.mark.parametrize("job,key,keys", [
    ("magician", "a", ["a"]), ("assassin", "ctrl", ["ctrl"]),
    ("assassin", "jump+ctrl", ["alt", "ctrl"]), ("assassin", "jump+a", ["alt", "a"]),
])
def test_real_executor_uses_resolved_attack_keys(base, job, key, keys):
    prof = resolve(base, job, attack_key=key)
    _, ex, keyboard = run_pair(prof)
    # The command requests a turn before the attack. Keep this input distinct from the skill.
    tick(ex, 1.)
    assert keyboard.key_down.call_args_list == [call(prof["keybindings"]["right"])]
    keyboard.reset_mock()
    assert tick(ex, 1.08) == "attack"
    assert keyboard.key_down.call_args_list == [call(k) for k in keys]
    ex.guard = lambda: "focus"
    assert tick(ex, 3.) == "focus"
    assert keyboard.key_down.call_args_list == [call(k) for k in keys]
    keyboard.release_all.assert_called_once()


@pytest.mark.parametrize("layout", ["mscw_classic", "mscw_modern"])
def test_direct_presets_share_capabilities_with_cn_but_require_a_real_identity(layout):
    from src.core.config import config
    from src.gui.patrol_options import load_profile_spec
    desktop = load_profile_spec(layout)
    classic = load_profile_spec("classic_cn")
    raw = config.profile_data(layout)
    assert len(desktop.jobs) == len(classic.jobs) == 22
    assert {j.job for j in desktop.jobs} == set(raw["vision"]["player_identity"]["job_labels"])
    for job in desktop.jobs:
        cn = classic.find_job(job.job)
        assert cn and not cn.error and not job.error
        for feature in ("supports_stationary", "supports_same", "supports_paired", "supports_auto",
                        "supports_edit_bounds", "supports_platform_atlas", "supports_predict_attacks",
                        "has_high_jump", "has_stationary_loot", "has_jump_macros", "has_pet_food"):
            assert getattr(job.capabilities, feature) == getattr(cn.capabilities, feature), (job.job, feature)
        if job.job in ("magician", "assassin"):
            assert not job.local_preset
            continue
        assert job.local_preset and job.calibration_status == "pending"
        with pytest.raises(ValueError, match="名牌"):
            resolve(raw, job.job, job.character, execute=True)
        with pytest.raises(ValueError, match="mismatch"):
            resolve(raw, job.job, "assassin_main", execute=True)
        borrowed = resolve(with_identity_job(raw, "assassin"), job.job, "assassin_main", execute=True)
        resolved = configure_run(trial_profile(borrowed), predict_attacks=True, one_shot=True)
        ld = resolved["loadout"]
        assert ld["job"]["job"] == job.job and ld["character"]["job"] == ld["identity_job"] == "assassin"
        assert ld["attack_strategy"] == "direct" and ld["mode_status"] == "trial"
        assert ld["templates"]["plate"] and ld["exit_strategy"] == "release"
        assert "exit_hide" not in resolved["keybindings"] and "jump_combo" not in resolved["keybindings"]


@pytest.mark.parametrize("job", ["thief", "magician", "assassin"])
def test_no_pose_needs_stable_support_then_one_turn_and_fresh_target(base, job):
    if job == "thief":
        raw = resolve(with_identity_job(base, "assassin"), job, "assassin_main", execute=True)
    else:
        raw = resolve(base, job, attack_key="jump+a" if job == "assassin" else None, execute=True)
    raw["loadout"]["character"]["poses_ready"] = False
    profile = configure_run(raw, predict_attacks=True, one_shot=True)
    assert not profile["loadout"]["predict_attacks"] and not profile["loadout"]["one_shot"]
    pipe, ex, keyboard = run_pair(profile)
    assert not pipe.pose.samples and ex.pose_missing
    route = pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0., 120.)
    pipe.scene.pending_since = None
    pipe.scene.offset = (0, 0)
    row = dict(position=(500, 373), facing=None, platform=dict(x=500, feet=363, left=0, right=1000))
    for idx in range(route.c["stable_frames"]):
        route.step(pipe, dict(row, head_only=True), None, idx*.03)
    assert route.phase == "observe"
    for idx in range(route.c["stable_frames"]):
        route.step(pipe, dict(row), None, .4 + idx*.03)
    assert route.phase == "combat" and route.home == 363
    assert tick(ex, 1., **row, target_dx=80) == "right"
    assert tick(ex, 1.08, **row, action="wait", reason="cooldown", target_dx=75) == "attack"
    assert ex.latest["facing_source"] == "turn_receipt" and ex.latest["facing"] is None
    assert keyboard.key_down.call_args_list == [call("right"), call("a")]
    assert tick(ex, 3., **row, target_dx=80) == "right"
    assert tick(ex, 3.08, **row, target_dx=75, inference=dict(evidence="predicted")) != "attack"
    ex.guard = lambda: "focus"
    assert tick(ex, 5., **row, target_dx=80) == "focus"
    assert keyboard.key_down.call_args_list == [call("right"), call("a"), call("right")]


def test_timing_override_is_job_local_and_preserves_scene_limit(base):
    first = resolve(base, "magician")
    second = resolve(first, "assassin", attack_key="jump+a")
    original = input_timing(second, {})
    first["loadout"]["job"]["input_timing"].update(turn_sec=.024, attack_hold_sec=.051, move_sec=.11)
    assert input_timing(first, {}) != original and input_timing(second, {}) == original
    first["loadout"]["job"]["input_timing"]["move_sec"] = first["navigation"]["local_target"]["max_age_sec"]
    with pytest.raises(ValueError, match="move_sec"):
        input_timing(first, {})


@pytest.mark.parametrize("options", [
    dict(one_shot=True), dict(stationary=True, predict_attacks=True), dict(predict_attacks=1),
])
def test_invalid_run_permission_rejected(base, options):
    with pytest.raises(ValueError):
        configure_run(resolve(base, "assassin", attack_key="jump+a"), **options)
