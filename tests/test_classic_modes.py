"""Offline CN worker, with prerecorded pixels or synthetic inputs only."""
from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.template_library import TemplateLibrary
from src.decision import patrol_bounds as pb
from src.decision.classic_patrol import ClassicRoute
from src.decision.classic_stationary import ClassicReturn, FixedPosition
from src.vision import classic_support
from src.vision.classic_player import PlayerPosition
from src.vision.player_identity import PlayerIdentity
from tests.test_classic_actuator import (FakeObserver, RecordingInput, _confirm_ocr, _make_actuator,
                                        _merged_profile, _wait_until)
from tests.test_classic_patrol import _make_cn_client
from tests.test_classic_session_v19 import _fixture
from tests.test_pet_feed_templates import _activate
from tools import classic_session as session


def _args(*options, execute=True):
    return ["--execute" if execute else "--read-only", "--window", "21", "--pid", "17",
            "--identity", "test", "--seconds", "0", *options]


TARGET = ("--combat", "target", "--attack", "a", "--range-px", "150")
SPAN = pb.Bounds(32, 120, 60, 1, 46, 102, 3)


def test_hot_update_commits_between_frames_without_resetting_cooldowns(monkeypatch):
    from src.decision.live_settings import LiveSettings
    from src.decision.classic_live import apply_frame_settings
    _, policy, choose = _policy(monkeypatch, "--predict-attacks", "--standby-hp-key", "insert")
    updates = iter([LiveSettings(95, 0, True, True), LiveSettings(90, 100, False, False)])
    receipts = []
    observer = SimpleNamespace(take_settings=lambda: next(updates), settings_applied=lambda *a: receipts.append(a))
    policy.due["potion_hp"] = 55.
    row = dict(frame=1)
    apply_frame_settings(policy, observer, None, row)
    assert policy.prediction.one_shot and policy.facing and policy.skip_turn
    assert choose(54.)[0] != "potion_hp" and choose(56.)[0] == "potion_hp"
    assert receipts == [(1, row["settings_applied"])]
    with pytest.raises(ValueError):
        apply_frame_settings(policy, observer, None, dict(frame=2))
    assert policy.thresholds == {"hp": 95, "mp": 0} and policy.skip_turn


@pytest.mark.parametrize("options", [
    ("--manual", "--stationary"), ("--stationary", "--floor-strategy", "paired"),
    ("--manual", "--seconds", "30"), ("--manual", "--pet-food-key", "5"),
    ("--manual", "--hp-key", "shift", "--hp-pct", "50"), ("--stationary", "--attack", "a"),
    ("--manual", *TARGET), ("--manual", "--predict-attacks"), ("--manual", "--low-trigger", "f8"),
    ("--manual", "--low-trigger", "v", "--high-trigger", "v"),
    ("--high-trigger", "v"), ("--stationary-return",), ("--stationary-loot",),
    ("--stationary", "--stationary-return-priority-px", "5"),
    ("--stationary", "--stationary-return", "--stationary-return-priority-px", "129"),
    ("--stationary", *TARGET, "--predict-attacks"), (*TARGET, "--one-shot"),
    ("--buff-key", "1"), ("--buff-key", "a", "--buff-interval-sec", "10"),
    ("--buff-key", "3", "--buff-interval-sec", "nan"),
    ("--buff-key", "3", "--buff-interval-sec", "0"),
    ("--buff-key", "f12", "--buff-interval-sec", "5"),
    ("--floor-strategy", "paired", "--jump-key", "up"),
    ("--floor-strategy", "auto", "--jump-key", "left"),
    ("--record-mode", "final_only", "--incident-clips"),
])
def test_unsafe_or_incompatible_options_fail_before_capture(options):
    with pytest.raises(ValueError):
        session.validate_options(_args(*options), _merged_profile())


def _policy(monkeypatch, *options):
    args, profile = session.validate_options(_args(*TARGET, *options), _merged_profile())
    player = PlayerPosition(500, 400, .98)
    mob = dict(species="slime", score=.95, box=[540, 372, 580, 400])
    state = SimpleNamespace(player=player, hits=[mob], facing="right", point=SimpleNamespace(xy=(72, 60)))
    monkeypatch.setattr(session, "ClassicScene", lambda *_: SimpleNamespace(read=lambda _: (state.player, state.hits)))
    monkeypatch.setattr(session, "ClassicFacing", lambda *_: SimpleNamespace(
        read=lambda *_: state.facing, available=True))
    policy = session._RunPolicy(args, profile, "thief", None, None)

    def choose(at, action=None, reason=None):
        if not action:
            action, reason = ("wait", "stationary") if args.stationary else ("right", "patrol_right")
        row = dict(target=None)
        result = policy.choose(action, reason, 90., 80., at, None, state.point, SPAN, row)
        return *result, row

    return state, policy, choose


@pytest.mark.parametrize("one_shot,sent,expected", [
    (False, "attack", True), (True, "attack", False), (True, "attack_cooldown", True),
])
def test_predictions_need_actual_receipt_for_one_shot_and_preserve_reappearance(monkeypatch, one_shot, sent, expected):
    options = ("--one-shot",) if one_shot else ()
    state, policy, choose = _policy(monkeypatch, "--predict-attacks", "--skip-aligned-turn", *options)
    direct = state.hits
    assert choose(10.)[:2] == ("attack", "target_attack")
    policy.feedback(sent, 10.)
    for at in (10.1, 10.3, 10.5):
        assert choose(at)[2]["target"]["track_id"] == 1
        policy.feedback("wait", at)
    state.hits = []
    action, reason, row = choose(10.7)
    if expected:
        assert (action, reason) == ("attack", "predicted_attack")
        assert row["target"]["predicted"] and row["target"]["track_id"] == 1
    else:
        assert (action, reason, row["target"]) == ("right", "no_target", None)
    state.hits = direct
    assert choose(10.8)[:2] == ("attack", "target_attack")


@pytest.mark.parametrize("lost", ["player", "facing", "opposite", "marker", "camera", "pause", "transfer"])
def test_predictions_never_authorize_walking_turning_or_firing_from_stale_evidence(monkeypatch, lost):
    state, policy, choose = _policy(monkeypatch, "--predict-attacks", "--skip-aligned-turn")
    for at in (1., 1.1):
        choose(at)
        policy.feedback("wait", at)
    state.hits = []
    if lost == "player":
        state.player = None
    if lost == "facing":
        state.facing = None
    if lost == "opposite":
        state.facing = "left"
    if lost == "marker":
        state.point.xy = (70, 60)
    if lost == "camera":
        state.player = PlayerPosition(515, 400, .95)
    if lost == "transfer":
        assert choose(1.15, "climb", "transfer_up")[:2] == ("climb", "transfer_up")
    expected = "player_missing" if lost == "player" else "no_target"
    assert choose(2.0 if lost == "pause" else 1.2, "left", "patrol_left")[:2] == ("left", expected)


def test_skip_turn_is_frame_local_and_stationary_never_approaches(monkeypatch):
    state, policy, choose = _policy(monkeypatch, "--stationary", "--skip-aligned-turn")
    assert choose(1.)[:2] == ("attack", "target_attack")
    state.facing = None
    assert choose(1.1)[:2] == ("face_right", "target_face")
    policy.feedback("face_right", 1.1)
    assert choose(1.2)[0] == "attack"
    state.facing = "left"
    assert choose(1.3)[0] == "face_right"
    state.hits[0]["box"] = [710, 372, 740, 400]
    assert choose(1.4)[:2] == ("wait", "no_target")
    state.hits = []
    assert choose(1.5)[:2] == ("wait", "no_target")


@pytest.mark.parametrize("one_shot,count", [(False, 2), (True, 1)])
def test_real_receipt_and_one_shot_change_the_actual_number_of_guarded_taps(monkeypatch, one_shot, count):
    options = ("--one-shot",) if one_shot else ()
    state, policy, choose = _policy(monkeypatch, "--predict-attacks", "--skip-aligned-turn", *options)
    frame = _make_cn_client(policy.profile)
    act, _, clock, keys = _make_actuator(profile=policy.profile)
    with act:
        _confirm_ocr(act, clock, frame)
        for index, delay in enumerate((.05, .2, .2, .2, .1)):
            if index == 4:
                state.hits = []
            at = clock.advance(delay)
            action, _, _ = choose(at)
            sent, halt = act.step(frame, at, action, 90., 80.)
            assert not halt
            policy.feedback(sent, at)
    assert keys.events.count(("down", "a")) == count
    assert ("down", "left") not in keys.events and not keys.held


def test_return_needs_two_sources_and_never_releases_a_walk_lease():
    profile = _merged_profile()
    home = ClassicReturn(profile, 48)
    idle = "wait", "no_target"
    hit = "attack", "target_attack"

    def propose(at, marker, x, *, seen=False):
        player = PlayerPosition(x, 400, .95) if x else None
        point = SimpleNamespace(xy=(marker, 60))
        return home.choose(player, point, SPAN, hit if seen else idle, at, {"target": {} if seen else None})

    assert propose(1., 72, 500) == ("wait", "stationary_confirm")
    assert propose(1.1, 72, 500) == idle
    assert propose(1.2, 77, None) == ("wait", "player_missing")
    assert propose(1.3, 77, 500) == idle
    assert propose(1.4, 74, 532, seen=True) == hit
    assert propose(1.5, 77, 580, seen=True) == ("face_left", "stationary_return")
    assert propose(1.55, 77, 580) == ("wait", "stationary_settle")
    assert propose(1.7, 72, 500, seen=True) == hit
    assert propose(1.9, 69, 452) == ("face_right", "stationary_return")
    assert propose(6., 69, 452) == ("stop", "stationary_return_timeout")


def test_fixed_position_preserves_map_identity_and_current_layer():
    profile = _merged_profile()
    route = FixedPosition(ClassicRoute(profile), profile)
    sample = route.read(_make_cn_client(profile))
    route.reset(sample)
    assert route.intent(sample, None, 0.) == ("wait", "stationary")
    assert route.intent(route.read(_make_cn_client(profile, title_variant=1)), None, .1) == ("stop", "map_changed")
    assert route.intent(route.read(_make_cn_client(profile, marker_xy=(72, 78))), None, .2) == ("stop", "height_mismatch")


def test_stationary_correction_is_a_short_tap_and_returns_to_combat(monkeypatch):
    state, policy, choose = _policy(monkeypatch, "--stationary", "--stationary-return", "--skip-aligned-turn")
    frame = _make_cn_client(policy.profile)
    act, _, clock, keys = _make_actuator(profile=policy.profile)
    with act:
        _confirm_ocr(act, clock, frame)
        mobs, state.hits = state.hits, []
        for i, (dot, player, expected) in enumerate(((72, 500, "wait"), (72, 500, "wait"),
                                                     (77, 500, "wait"), (77, 580, "face_left"),
                                                     (72, 500, "attack"))):
            if i == 4:
                state.hits = mobs
            state.point.xy = (dot, 60)
            state.player = PlayerPosition(player, 400, .98)
            at = clock.advance(.1)
            action, _, _ = choose(at)
            sent, halt = act.step(frame, at, action, 90., 80.)
            assert (sent, halt) == (expected, None)
            assert not keys.held and act.walk_valid_until is None
            policy.feedback(sent, at)
        assert keys.events == [("down", "left"), ("up", "left"), ("down", "a"), ("up", "a")]


def test_two_buffs_and_stationary_supplies_use_actual_keys_and_separate_cooldowns():
    original = _merged_profile()
    args, profile = session.validate_options(_args("--stationary", "--buff-key", "1", "--buff-interval-sec", "80",
                                                  "--buff-key", "2", "--buff-interval-sec", "100",
                                                  "--hp-key", "shift", "--hp-pct", "55"), original)
    assert "buff_1" not in original["classic_controls"]["keybindings"]
    policy = session._RunPolicy(args, profile, "thief", None, None)
    act, _, clock, keys = _make_actuator(profile=profile)
    frame = _make_cn_client(profile)
    with act:
        _confirm_ocr(act, clock, frame)
        for delay, hp, expected in ((.1, 45., "potion_hp"), (.1, 90., "buff_1"),
                                    (.1, 90., "wait"), (.8, 90., "buff_2"), (.2, 90., "wait")):
            at = clock.advance(delay)
            action, _ = policy.choose("wait", "stationary", hp, 80., at, frame, object(), None, {})
            assert action == expected
            sent, halt = act.step(frame, at, action, hp, 80.)
            assert (sent, halt) == (expected, None)
            policy.feedback(sent, at)
    assert [key for event, key in keys.events if event == "down"] == ["shift", "1", "2"]
    assert not keys.held


def test_resume_carries_only_actual_cooldowns_and_never_other_windows_or_timers():
    profile = _merged_profile()
    flags = ("--buff-key", "1", "--buff-interval-sec", "180", "--buff-key", "2", "--buff-interval-sec", "100")
    args, runtime = session.validate_options(_args("--manual", *flags), profile)
    policy = session._RunPolicy(args, runtime, "thief", None, None)
    at = session.time.monotonic()
    policy.feedback("dry_buff_1", at)
    policy.feedback("buff_2", at)
    policy.feedback("face_left", at)
    state = policy.snapshot(args)
    assert len(state["times"]) == 1
    assert set(state) == {"window", "pid", "identity", "times"}
    resume = ("--classic-resume", json.dumps(state))
    # Removing row one must not double-cast a still active buff now numbered one.
    rest, updated = session.validate_options(_args("--stationary", *flags[4:], *resume), profile)
    fresh = session._RunPolicy(rest, updated, "thief", None, None)
    assert fresh.choose("wait", "stationary", 90., 40., at+1., None, object(), None, {}) == ("wait", "stationary")
    assert fresh.choose("wait", "stationary", 90., 40., at+101., None, object(), None, {}) == ("buff_1", "timed_buff")
    for bad in (dict(state, window=4), dict(state, pid=True), dict(state, identity="another"),
                dict(state, action="attack"), dict(state, times={"bad": 1.}),
                dict(state, times={"0"*64: float("nan")}), dict(state, times={"0"*64: at+99})):
        with pytest.raises(ValueError):
            session.validate_options(_args("--manual", "--classic-resume", json.dumps(bad)), profile)
    with pytest.raises(ValueError):
        session.validate_options(_args("--manual", *resume, execute=False), profile)
    with pytest.raises(ValueError):
        session.validate_options(_args("--manual", "--classic-resume", " " * 4097), profile)


@pytest.mark.parametrize("scope", ["paired", "auto"])
def test_rope_holds_and_chord_have_real_receipts_guarded_by_focus_and_cooldown(scope):
    _, profile = session.validate_options(_args("--floor-strategy", scope), _merged_profile())
    frame = _make_cn_client(profile)
    state = {"focused": True}
    act, _, clock, keys = _make_actuator(profile=profile, front_probe=lambda *_: state["focused"])
    with act:
        _confirm_ocr(act, clock, frame)
        assert act.step(frame, clock.advance(.1), "rope_jump", 90., 80.) == ("rope_jump", None)
        assert keys.events == [("down", "up"), ("down", "alt"), ("up", "alt"), ("up", "up")]
        assert act.step(frame, clock.advance(.1), "rope_jump", 90., 80.) == ("rope_jump_cooldown", None)
        assert act.step(frame, clock.advance(.1), "climb", 90., 80.) == ("climb", None)
        assert keys.held == {"up"}
        assert act.step(frame, clock.advance(.1), "descend", 90., 80.) == ("descend", None)
        assert keys.held == {"down"}
        state["focused"] = False
        assert act.step(frame, clock.advance(.1), "climb", 90., 80.) == ("stop", "focus")
        assert not keys.held


def test_emergency_during_first_key_of_rope_jump_cancels_second_key():
    _, profile = session.validate_options(_args("--floor-strategy", "paired"), _merged_profile())
    frame = _make_cn_client(profile)
    observer, keys = FakeObserver(), RecordingInput()

    def first(key):
        keys.key_down(key)
        observer.set_reason("global_stop")
        return True

    keys.try_key_down = first
    act, _, clock, _ = _make_actuator(profile=profile, input_ctrl=keys, observer=observer)
    with act:
        _confirm_ocr(act, clock, frame)
        assert act.step(frame, clock.advance(.1), "rope_jump", 90., 80.) == ("stop", "global_stop")
        assert ("down", "alt") not in keys.events and not keys.held


def test_manual_trigger_requires_release_and_second_fresh_health_checked_frame():
    args, profile = session.validate_options(_args("--manual", "--attack", "a", "--low-trigger", "c",
                                                  "--high-trigger", "v"), _merged_profile())
    frame = _make_cn_client(profile)
    held = {"v"}
    act, _, clock, keys = _make_actuator(profile=profile, hotkey_probe=lambda key: key in held)
    policy = session._RunPolicy(args, profile, "thief", frame, None)
    with act:
        assert act.step(frame, clock(), "wait", 90., 80.) == ("wait_ocr", None)
        assert _wait_until(lambda: act.warning_confirmed)
        assert act.manual_trigger() is None
        held.clear()
        assert act.manual_trigger() is None
        held.add("v")
        for delay, expected in ((.05, "jump_high"), (.12, "wait"), (.15, "attack")):
            at = clock.advance(delay)
            action, _ = policy.choose("wait", "manual", 90., 40., at, frame, object(), None, {},
                                      trigger=act.manual_trigger())
            assert action == expected
            if action == "attack":
                # A healthy fresh capture can still arrive too late for this particular jump.
                clock.advance(.2)
            sent, halt = act.step(frame, at, action, 90., 40., valid_until=policy.macro_deadline)
            assert not halt
            policy.feedback(sent, at)
        assert sent == "macro_expired"
        assert ("down", "alt") in keys.events and ("down", "a") not in keys.events
        assert act.step(frame, clock.advance(.1), "jump_low", 1., 80.) == ("stop", "health")
        assert not keys.held


def test_modern_mode_only_changes_run_keys_and_manual_actions_require_an_explicit_trigger():
    source = _merged_profile()
    args, profile = session.validate_options(
        _args("--manual", "--keyboard-layout", "modern", "--low-trigger", "c",
              "--buff-key", "1", "--buff-interval-sec", "80"), source)
    assert source["keyboard_layout"] == "classic" and source["keybindings"]["attack"] == "a"
    assert profile["vision"] == source["vision"] and profile["classic_controls"]["keybindings"]["left"] == "a"
    assert profile["classic_controls"]["keybindings"]["jump"] == "space"
    frame = _make_cn_client(profile)
    held = {"q"}
    act, _, clock, keys = _make_actuator(profile=profile, hotkey_probe=lambda key: key in held)
    policy = session._RunPolicy(args, profile, "thief", frame, None)
    with act:
        assert act.step(frame, clock(), "wait", 90., 80.) == ("wait_ocr", None)
        assert _wait_until(lambda: act.warning_confirmed)
        assert act.step(frame, clock.advance(.1), "buff_1", 90., 80.) == ("buff_wait", None)
        held.clear()
        assert act.manual_trigger() is None
        held.add("c")
        for expected in ("jump_low", "attack"):
            at = clock.advance(.1)
            action, _ = policy.choose("wait", "manual", 90., 40., at, frame, object(), None, {},
                                      trigger=act.manual_trigger())
            assert action == expected
            sent, halt = act.step(frame, at, action, 90., 40., valid_until=policy.macro_deadline)
            assert (sent, halt) == (expected, None)
            policy.feedback(sent, at)
        assert [key for event, key in keys.events if event == "down"] == ["space", "q"]
        assert act.step(frame, clock.advance(.1), "left", 90., 80.) == ("stop", "invalid_action")
        assert not keys.held


def test_only_verified_local_cn_support_can_feed_or_pick_at_current_feet(tmp_path, monkeypatch):
    lib = TemplateLibrary(root=tmp_path / "release", user_root=tmp_path / "local")
    monkeypatch.setattr(classic_support, "TemplateLibrary", lambda: lib)
    _activate(lib, "mscw")
    profile = _merged_profile()
    with pytest.raises(ValueError, match="饥饿"):
        session.validate_options(_args("--stationary", "--pet-food-key", "5"), profile)
    hunger, _ = _activate(lib, "classic_cn")
    loot = np.random.default_rng(81).integers(0, 256, (15, 13, 3), dtype=np.uint8)
    lib.add_pose("classic_cn", "item", "ore", "ore.png", cv2.imencode(".png", loot)[1].tobytes())
    flags = _args("--stationary", "--stationary-loot", "--pet-food-key", "5")
    with pytest.raises(ValueError, match="掉落物"):
        session.validate_options(flags, profile)
    lib.set_status("classic_cn", "item", "ore", "verified", evidence="simulated")
    args, runtime = session.validate_options(flags, profile)
    make = _fixture(runtime)
    frame = make(72)
    policy = session._RunPolicy(args, runtime, "thief", frame, None)
    player = policy.locator.locate(frame)
    x, y = player.x, player.y
    frame[y-65:y-65+hunger.shape[0], x+70:x+70+hunger.shape[1]] = hunger[..., None]
    frame[y-22:y-7, x+90:x+103] = loot  # visible, beyond the feet
    point = SimpleNamespace(xy=(72, 60))
    act, _, clock, keys = _make_actuator(profile=runtime)
    with act:
        _confirm_ocr(act, clock, frame)
        for delay, expected in ((.1, "wait"), (.51, "pet_food"), (.1, "loot"), (.5, "wait")):
            if expected == "loot":
                frame[y-22:y-7, x+4:x+17] = loot
            at = clock.advance(delay)
            row = {}
            action, _ = policy.choose("wait", "stationary", 90., 40., at, frame, point, None, row)
            assert action == expected
            sent, halt = act.step(frame, at, action, 90., 40.)
            assert (sent, halt) == (expected, None)
            policy.feedback(sent, at)
        assert [key for event, key in keys.events if event == "down"] == ["5", "z"]
        assert not keys.held


def test_stationary_without_bounds_records_live_native_review_and_halts_on_map_change(tmp_path, monkeypatch):
    profile = _merged_profile()
    make = _fixture(profile)
    frame = make(72, mob=590)
    # A cold first detection may legitimately be rejected as stale. Exercise
    # recovery, facing and an actual dry attack before the simulated map change.
    source = iter([frame] * 7 + [make(72, mob=590, title_variant=1)])
    who = PlayerIdentity("火枪手", "Test9", "gunslinger")
    observer = FakeObserver()
    live = []

    def bind(clips, show):
        observer.show_evidence = show
        assert clips.mark()

    observer.bind_review = bind
    observer.decision = lambda row, **kw: live.append(row.get("_review"))
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "identify_player", lambda *_: who)
    monkeypatch.setattr(session, "_open_source", lambda *_: (SimpleNamespace(grab_frame=lambda: next(source)), frame))
    from tools.classic_actuator import ClassicActuator
    monkeypatch.setattr(session, "ClassicActuator", lambda *a, **kw: ClassicActuator(
        *a, **kw, window_finder=lambda: (21, 17), hotkey_probe=lambda _: False, ocr_runner=lambda _: []))
    argv = _args("--stationary", *TARGET, "--show-evidence", "--incident-clips", execute=False)
    argv[argv.index("--identity")+1] = session.identity_key(who)
    session.run_classic(argv, observer=observer)
    folder = next(tmp_path.rglob("trial.jsonl")).parent
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "trial.jsonl").read_text().splitlines()]
    assert summary["route_mode"] == "stationary" and summary["outer"] is None
    assert summary["incidents"]["clips"] and summary["incidents"]["errors"] == 0
    assert summary["stop"] == "map_changed" and "dry_attack" in summary["sent"]
    assert not any(row["action"] in ("left", "right") for row in rows)
    view = next(r for r in live if r["decision"].get("overlay", {}).get("targets"))
    assert view["size"] == list(frame.shape[1::-1])
    marks = view["decision"]["overlay"]
    assert marks["position"] == marks["origin"] and marks["target"]
    assert marks["reach"][0] == 150 and "floor" not in marks


@pytest.mark.parametrize("manual", [True, False])
def test_unbound_start_requires_identity_and_locks_first_stationary_map(tmp_path, monkeypatch, manual):
    profile = _merged_profile()
    make = _fixture(profile)
    first = make(72, mob=590)
    l, t, w, h = profile["vision"]["minimap"]["manual_bounds"]
    first[t:t+h, l:l+w] = 0
    assert ClassicRoute(profile).read(first) is None
    marker = make(72, mob=590)
    source = iter([first, marker, make(72, mob=590, title_variant=1)])
    who = PlayerIdentity("火枪手", "Test9", "gunslinger")
    observer = FakeObserver()
    observer.decision = lambda *_a, **_kw: None
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "identify_player", lambda *_: who)
    cap = SimpleNamespace(grab_frame=lambda: next(source, None))
    monkeypatch.setattr(session, "_open_source", lambda *_: (cap, first))
    monkeypatch.setattr(session, "_read_start", lambda *_: pytest.fail("unexpected route requirement"))
    from tools.classic_actuator import ClassicActuator
    monkeypatch.setattr(session, "ClassicActuator", lambda *a, **kw: ClassicActuator(
        *a, **kw, window_finder=lambda: (21, 17), hotkey_probe=lambda _: False, ocr_runner=lambda _: []))
    argv = _args("--manual", execute=False) if manual else _args("--stationary", *TARGET, execute=False)
    with pytest.raises(ValueError, match="角色已变化"):
        session.run_classic(argv, observer=observer)
    argv[argv.index("--identity")+1] = session.identity_key(who)
    session.run_classic(argv, observer=observer)
    folder = next(tmp_path.rglob("summary.json")).parent
    stats = json.loads((folder / "summary.json").read_text())
    live = [json.loads(line) for line in (folder / "trial.jsonl").read_text().splitlines()]
    assert stats["anchor_y"] is None and live[0]["xy"] is None
    assert not any(row["action"] in ("left", "right") for row in live)
    if manual:
        assert stats["stop"] == "capture" and len(live) == 3
        assert all(row["xy"] is None for row in live)
    else:
        assert live[1]["xy"] is not None and stats["stop"] == "map_changed"
