"""Offline tests for V0.15 run-local timed buff and pet-food disable options."""
from copy import deepcopy
from queue import SimpleQueue
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.version import __version__ as APP_VERSION
from src.decision.loadout import exit_plan, resolve
from src.decision.patrol_options import apply_support_options, executor_bindings
from src.decision.v09 import ROOT, command
from tools import trial_v111 as runner, trial_v14, trial_v15

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


def _resolved(job="assassin", character="assassin_main", attack_key="jump+a"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, job, character, execute=True, attack_key=attack_key)


class _Keys:
    def __init__(self):
        self.down = []
        self.up = []
        self.released = 0

    def key_down(self, key):
        self.down.append(key)

    def key_up(self, key):
        self.up.append(key)

    def release_all(self):
        self.released += 1


def _make_executor(profile, *, stationary=False, clock_val=10.0, hp_min=25.0):
    factory = trial_v15.stationary_variant() if stationary else trial_v15.variant()
    pipe_cls, ex_cls, _ = factory
    feeds = SimpleQueue()
    loots = SimpleQueue()
    extra_pipe = dict(feed_events=feeds, loot_events=loots) if stationary else dict(feed_events=feeds)
    extra_ex = dict(feed_events=feeds, loot_events=loots) if stationary else dict(feed_events=feeds)
    pipe = pipe_cls(
        profile,
        (300, 610),
        Mock(waiting=False, poll=Mock(return_value=(False, 0.0))),
        **extra_pipe,
    )
    keys = _Keys()
    ex = ex_cls(
        keys,
        executor_bindings(profile),
        TIMING,
        pipe.policy.cfg,
        lambda: None,
        500.0,
        hp_min,
        clock=Mock(return_value=clock_val),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
        **extra_ex,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys, feeds


def _combat_row(*, hungry=False, supply=None):
    return dict(
        **command("wait", "empty"),
        phase="combat",
        travel=False,
        platform=dict(x=300, feet=580, left=100, right=500),
        position=(300, 610),
        facing="right",
        head_only=False,
        supply=supply,
        hungry=hungry,
        valid_until=500.0,
    )


def test_defaults_and_calibration_isolation():
    assassin = _resolved()
    snapshot = deepcopy(assassin)
    configured = apply_support_options(assassin)
    assert assassin == snapshot
    assert configured["loadout"]["disabled_buffs"] == []
    assert configured["loadout"]["no_pet_food"] is False
    assert configured["keybindings"] == snapshot["keybindings"]

    bindings = executor_bindings(configured)
    assert bindings == snapshot["keybindings"]
    bindings["timed_buffs"]["keys"]["haste"] = "9"
    bindings["jump_combo"]["delay_ms"] = 99
    configured["loadout"]["disabled_buffs"].append("haste")
    assert assassin == snapshot

    magician = _resolved("magician", "shiftgolf", None)
    mag_snap = deepcopy(magician)
    mag_cfg = apply_support_options(magician)
    assert mag_cfg["loadout"]["disabled_buffs"] == []
    assert mag_cfg["loadout"]["no_pet_food"] is False
    assert executor_bindings(mag_cfg) == mag_snap["keybindings"]
    assert magician == mag_snap


@pytest.mark.parametrize(
    "disabled,no_pet_food,expected_buffs,keeps_pet",
    [
        (("haste",), False, {"booster": "2"}, True),
        (("haste", "booster"), False, None, True),
        ((), True, {"haste": "1", "booster": "2"}, False),
        (("booster",), True, {"haste": "1"}, False),
        (("haste", "booster"), True, None, False),
    ],
)
def test_mixed_disable_preserves_original_and_exit_plan(disabled, no_pet_food, expected_buffs, keeps_pet):
    original = _resolved()
    snapshot = deepcopy(original)
    prepared = apply_support_options(original, disabled_buffs=disabled, no_pet_food=no_pet_food)
    assert prepared["keybindings"] == snapshot["keybindings"]
    assert prepared["loadout"]["job"]["timed_buffs"] == snapshot["loadout"]["job"]["timed_buffs"]
    assert prepared["loadout"]["character"]["buff_keys"] == snapshot["loadout"]["character"]["buff_keys"]
    assert prepared["loadout"]["character"]["pet_food"] == snapshot["loadout"]["character"]["pet_food"]
    assert exit_plan(prepared) == exit_plan(original)

    bindings = executor_bindings(prepared)
    assert original == snapshot
    assert prepared["keybindings"] == snapshot["keybindings"]
    assert bindings["exit_hide"] == snapshot["keybindings"]["exit_hide"]
    if expected_buffs is None:
        assert "timed_buffs" not in bindings
    else:
        assert bindings["timed_buffs"]["keys"] == expected_buffs
        assert set(bindings["timed_buffs"]["intervals_sec"]) == set(expected_buffs)
        assert bindings["timed_buffs"]["after_attack_sec"] == snapshot["keybindings"]["timed_buffs"]["after_attack_sec"]
        assert bindings["timed_buffs"]["after_buff_sec"] == snapshot["keybindings"]["timed_buffs"]["after_buff_sec"]
    assert ("pet_food" in bindings) is keeps_pet


def test_generic_custom_job_without_job_name_branching():
    profile = _resolved("magician", "shiftgolf", None)
    profile["loadout"]["job"]["job"] = "custom_job"
    profile["loadout"]["character"]["job"] = "custom_job"
    profile["loadout"]["character"]["pet_food"] = {"key": "f3", "radius": [10, 10]}
    profile["keybindings"]["pet_food"] = "f3"
    profile["keybindings"]["timed_buffs"] = {
        "after_attack_sec": 0.5,
        "after_buff_sec": 0.5,
        "intervals_sec": {"alpha": 60, "beta": 90},
        "keys": {"alpha": "f1", "beta": "f2"},
    }
    prepared = apply_support_options(profile, disabled_buffs=["alpha"], no_pet_food=True)
    bindings = executor_bindings(prepared)
    assert bindings["timed_buffs"]["keys"] == {"beta": "f2"}
    assert bindings["timed_buffs"]["intervals_sec"] == {"beta": 90}
    assert "pet_food" not in bindings
    assert "alpha" in profile["keybindings"]["timed_buffs"]["keys"]
    assert profile["keybindings"]["pet_food"] == "f3"


@pytest.mark.parametrize(
    "factory,kwargs",
    [
        (lambda: _resolved(), dict(no_pet_food=1)),
        (lambda: _resolved(), dict(no_pet_food="true")),
        (lambda: _resolved(), dict(no_pet_food=None)),
        (lambda: _resolved(), dict(disabled_buffs="haste")),
        (lambda: _resolved(), dict(disabled_buffs={"haste"})),
        (lambda: _resolved(), dict(disabled_buffs=None)),
        (lambda: _resolved(), dict(disabled_buffs=[""])),
        (lambda: _resolved(), dict(disabled_buffs=[" haste"])),
        (lambda: _resolved(), dict(disabled_buffs=[123])),
        (lambda: _resolved(), dict(disabled_buffs=["haste", "haste"])),
        (lambda: _resolved(), dict(disabled_buffs=["unknown"])),
        (lambda: _resolved(), dict(disabled_buffs=["Haste"])),
        (lambda: _resolved("magician", "shiftgolf", None), dict(disabled_buffs=["haste"])),
        (lambda: _resolved("magician", "shiftgolf", None), dict(no_pet_food=True)),
    ],
)
def test_invalid_support_options_rejected(factory, kwargs):
    with pytest.raises(ValueError):
        apply_support_options(factory(), **kwargs)


def test_half_bound_support_rejected():
    missing_pet_cfg = _resolved()
    missing_pet_cfg["loadout"]["character"].pop("pet_food")
    with pytest.raises(ValueError):
        apply_support_options(missing_pet_cfg, no_pet_food=True)

    missing_pet_key = _resolved()
    missing_pet_key["keybindings"].pop("pet_food")
    with pytest.raises(ValueError):
        apply_support_options(missing_pet_key, no_pet_food=True)

    mismatched_buff = _resolved()
    mismatched_buff["keybindings"]["timed_buffs"]["intervals_sec"].pop("haste")
    with pytest.raises(ValueError):
        apply_support_options(mismatched_buff, disabled_buffs=["haste"])


@pytest.mark.parametrize("stationary", [False, True])
def test_run_options_disables_pet_feed_detection_on_private_copy_only(stationary, monkeypatch):
    profile = _resolved()
    configured = apply_support_options(profile, disabled_buffs=["haste"], no_pet_food=True)
    snap = deepcopy(configured)
    orig_imread = cv2.imread

    def fail_on_hungry(path, *args, **kwargs):
        if str(path).endswith("hungry.png"):
            raise AssertionError("hungry.png must not be loaded when no_pet_food is enabled")
        return orig_imread(path, *args, **kwargs)

    monkeypatch.setattr(cv2, "imread", fail_on_hungry)
    pipe_cls, _, _ = trial_v15.stationary_variant() if stationary else trial_v15.variant()
    pipe = pipe_cls(configured, (300, 610), Mock(waiting=False))
    assert pipe.food is None
    assert not hasattr(pipe, "pet")
    assert configured == snap
    assert configured["loadout"]["character"]["pet_food"] == snap["loadout"]["character"]["pet_food"]


def test_executor_skips_disabled_buffs_and_pet_food_keeps_safety():
    # PriorityExecutor: haste disabled, booster enabled, pet food disabled.
    partial = apply_support_options(_resolved(), disabled_buffs=["haste"], no_pet_food=True)
    _, ex, keys, _ = _make_executor(partial, stationary=False, clock_val=10.0)
    row = _combat_row(hungry=True)
    ex.latest = row
    assert ex.apply(row, 10.0, 90.0) == "buff_booster"
    assert keys.down == ["2"] and keys.up == ["2"]
    assert "5" not in keys.down and "1" not in keys.down

    # Low HP halt remains active even with all support features disabled.
    disabled_all = apply_support_options(_resolved(), disabled_buffs=["haste", "booster"], no_pet_food=True)
    _, ex_all, keys_all, _ = _make_executor(disabled_all, stationary=False, clock_val=10.0)
    row_all = _combat_row(hungry=True)
    ex_all.latest = row_all
    assert ex_all.apply(row_all, 10.0, 90.0) == "idle"
    assert keys_all.down == []
    assert ex_all.apply(row_all, 10.0, 10.0) == "health"
    assert ex_all.reason == "health"

    # StationaryExecutor: mixed disable keeps booster and pet feeding, skips haste.
    mixed = apply_support_options(_resolved(), disabled_buffs=["haste"], no_pet_food=False)
    _, st_mixed, st_keys, _ = _make_executor(mixed, stationary=True, clock_val=10.0)
    st_row = _combat_row(hungry=True)
    st_mixed.latest = st_row
    assert st_mixed.apply(st_row, 10.0, 90.0) == "pet_food"
    assert st_keys.down == ["5"]
    st_next = _combat_row(hungry=False)
    st_mixed.latest = st_next
    st_mixed.food_ready = 0.0
    assert st_mixed.apply(st_next, 10.0, 90.0) == "buff_booster"
    assert st_keys.down == ["5", "2"] and "1" not in st_keys.down

    # StationaryExecutor: all disabled never presses buff or pet food keys, low HP still stops.
    _, st_all, st_all_keys, _ = _make_executor(disabled_all, stationary=True, clock_val=10.0)
    st_all_row = _combat_row(hungry=True)
    st_all.latest = st_all_row
    assert st_all.apply(st_all_row, 10.0, 90.0) == "idle"
    assert st_all_keys.down == []
    assert st_all.apply(st_all_row, 10.0, 10.0) == "health"
    assert st_all.reason == "health"


def _patch_simulated_runtime(monkeypatch, tmp_path):
    from src.decision import patrol_bounds as pb
    from tools import paired_editor, patrol_bounds_editor

    # Route to the simulated capture backend below on every host.
    monkeypatch.setattr("tools.patrol_platform.is_windows", lambda: False)
    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = object()
    for name, attrs in {
        "Quartz": dict(CGPreflightScreenCaptureAccess=lambda: True),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(
            window_by_id=lambda _: SimpleNamespace(pid=10),
            is_window_focused=None,
            visible_windows=None,
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (0.0, None, (300, 610)))
    monkeypatch.setattr(trial_v15.Platform, "warmup_frame", lambda *_: None)
    monkeypatch.setattr(trial_v15.StationaryPlatform, "warmup_frame", lambda *_: None)
    sample = pb.MiniSample(np.zeros((150, 160, 3), np.uint8), (54.0, 91.0), np.ones((3, 5)))
    monkeypatch.setattr(pb.MinimapReader, "read", lambda self, frame: sample)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    def _edit_bounds(profile, character, snapshot, options):
        bounds = pb.Bounds(30.0, 120.0, 91.0, 2.0)
        pb.save_bounds(profile, character, snapshot, bounds, options, replace_current=True)
        return bounds

    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", _edit_bounds)
    pair = dict(
        upper=dict(left=32.0, right=78.0, patrol_left=42.0, patrol_right=66.0, height_tolerance=4.0, tolerance=2.0, y=72.0),
        lower=dict(left=20.0, right=110.0, patrol_left=32.0, patrol_right=98.0, height_tolerance=4.0, tolerance=2.0, y=91.0),
        rope_x=36.0,
    )

    def _edit_pair(frame, s, plate, options, previous, save):
        save(pair)
        return pair

    monkeypatch.setattr(paired_editor, "edit_pair", _edit_pair)


def test_v15_cli_check_loadout_and_v14_unchanged(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setattr(runner, "wait_for_plate", Mock(side_effect=AssertionError("offline check")))
    output = tmp_path / "unused"

    def run_v15(flags, code=None):
        monkeypatch.setattr(sys, "argv", ["trial", "--profile", "mscw_classic", *flags, "--check-loadout", "--output", str(output)])
        if code is None:
            trial_v15.main()
        else:
            with pytest.raises(SystemExit) as exc:
                trial_v15.main()
            assert exc.value.code == code
        return capsys.readouterr()

    out = run_v15(["--job", "assassin", "--attack-key", "jump+a", "--disable-buff", "haste", "--disable-buff", "booster", "--no-pet-food"]).out
    assert "禁用增益 haste, booster" in out and "禁用喂宠" in out
    for bad in (
        ["--job", "magician", "--disable-buff", "haste"],
        ["--job", "magician", "--no-pet-food"],
        ["--job", "assassin", "--attack-key", "jump+a", "--disable-buff", "haste", "--disable-buff", "haste"],
        ["--job", "assassin", "--attack-key", "jump+a", "--disable-buff", "unknown"],
        ["--job", "assassin", "--attack-key", "jump+a", "--stationary", "--disable-buff", "unknown"],
    ):
        assert run_v15(bad, code=1).err.strip()

    for flag in (["--disable-buff", "haste"], ["--no-pet-food"]):
        monkeypatch.setattr(sys, "argv", ["trial", "--profile", "mscw_classic", "--job", "assassin", *flag, "--check-loadout"])
        with pytest.raises(SystemExit) as exc:
            runner.main(variant=trial_v14.variant(), stationary_variant=trial_v14.stationary_variant(),
                        custom_trial=True, floor_strategy=True, default_seconds=trial_v14.DEFAULT_SECONDS)
        assert exc.value.code == 2


@pytest.mark.parametrize("trial_cli", [APP_VERSION], indirect=True)
@pytest.mark.parametrize(
    "mode_flags",
    [
        ("--floor-strategy", "auto"),
        ("--floor-strategy", "same"),
        ("--floor-strategy", "paired"),
        ("--stationary",),
    ],
)
def test_v15_records_flags_and_passes_isolated_bindings(trial_cli, mode_flags, monkeypatch, tmp_path):
    _patch_simulated_runtime(monkeypatch, tmp_path)
    seen = []

    def capture_loop(loop, _frames):
        seen.append((
            loop.pipeline.food,
            deepcopy(loop.executor.bindings),
            loop.executor.buffs,
            deepcopy(loop.pipeline.camera_profile["keybindings"]),
        ))

    monkeypatch.setattr(runner.SceneLoop, "run", capture_loop)
    common = ("--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", *mode_flags)
    default = trial_cli(f"def_{mode_flags[-1]}", *common)
    toggled = trial_cli(f"off_{mode_flags[-1]}", *common, "--disable-buff", "haste", "--no-pet-food")

    assert default["disabled_buffs"] == [] and default["no_pet_food"] is False
    assert toggled["disabled_buffs"] == ["haste"] and toggled["no_pet_food"] is True
    assert toggled["settings_sha256"] != default["settings_sha256"]
    assert toggled["base_sha256"] != default["base_sha256"]

    (def_food, def_bind, def_buffs, def_profile_kb), (off_food, off_bind, off_buffs, off_profile_kb) = seen
    assert def_food is not None and "pet_food" in def_bind and set(def_buffs["keys"]) == {"haste", "booster"}
    assert off_food is None and "pet_food" not in off_bind
    assert off_buffs["keys"] == {"booster": "2"}
    assert set(off_buffs["intervals_sec"]) == {"booster"}
    assert off_profile_kb == def_profile_kb
    assert off_profile_kb["pet_food"] == "5"
    assert set(off_profile_kb["timed_buffs"]["keys"]) == {"haste", "booster"}
    assert off_profile_kb["exit_hide"]["key"] == "4"


@pytest.mark.parametrize("colliding_key", ["1", "5"])
def test_loot_key_collision_with_disabled_support_still_rejected(colliding_key, monkeypatch, tmp_path):
    _patch_simulated_runtime(monkeypatch, tmp_path)
    orig_resolve = resolve

    def resolve_with_colliding_loot(*args, **kwargs):
        profile = orig_resolve(*args, **kwargs)
        profile["keybindings"]["loot"] = colliding_key
        return profile

    monkeypatch.setattr("src.decision.loadout.resolve", resolve_with_colliding_loot)
    args = SimpleNamespace(
        profile="mscw_classic",
        job="assassin",
        character="assassin_main",
        attack_key="jump+a",
        execute=False,
        predict_attacks=False,
        one_shot=False,
        disable_buff=["haste"],
        no_pet_food=True,
        stationary=True,
        stationary_return=False,
        stationary_loot=True,
        floor_strategy="auto",
        platform_atlas=None,
        edit_bounds=False,
        check_loadout=False,
        check_startup=False,
        scene="collision",
        output=tmp_path / f"loot_{colliding_key}",
        seconds=10,
        include_candidates=False,
        hp_pct=None,
        mp_pct=None,
        final_only=True,
        no_tail=True,
        baseline=False,
        skip_aligned_turn=False,
        strike_samples=False,
    )
    with runner._trial_settings(), pytest.raises(ValueError, match="loot"):
        runner.run(args, variant=trial_v15.variant(), stationary_variant=trial_v15.stationary_variant(), integrated=True)
