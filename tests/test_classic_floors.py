"""CN native editing, two-floor decisions and the final guarded input path, offline."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.config import config
from src.core.map_survey import MapSurvey
from src.decision import patrol_bounds as pb
from src.decision.classic_patrol import ClassicRoute
from src.vision.classic_player import ClassicPlayerLocator
from tests.test_classic_actuator import FakeObserver, _confirm_ocr, _make_actuator
from tests.test_classic_patrol import _make_cn_client
from tests.test_classic_player import _draw_hud_name, _draw_name, _wrap_native_window
from tests.test_native_routes import OfflineEditor
from tests.test_route_map import cn
from tools import classic_session as session
from tools.classic_floors import ClassicFloors, prepare
from tools.paired_setup import PairedSetup
from tools.patrol_bounds_editor import EditorCancelled
from tools.route_channel import bind_channel


def _options(mode="paired", edit=False):
    return SimpleNamespace(floor_strategy=mode, edit=edit)


@pytest.fixture(autouse=True)
def _local(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)
    monkeypatch.setattr("src.decision.route_map.get_runtime_root", lambda: tmp_path)
    monkeypatch.setattr("tools.paired_setup.MinimapReader", lambda *_: pytest.fail("wrong reader"))


def test_native_editor_uses_cn_feet_and_auto_requires_registered_pair(cn, tmp_path, qapp):
    profile, native, observer, frame = cn
    image = frame()
    sample = native.read(image)
    survey = MapSurvey(profile, root=tmp_path, enabled=True)
    assert survey._collect(observer.read(image), 0)["reason"] == "ok"
    editor = OfflineEditor()
    events = FakeObserver()
    with bind_channel(editor):
        with pytest.raises(ValueError, match="名牌"):
            prepare(_options(edit=True), profile, "demo", native, sample, events, image)
        assert not editor.models
        _draw_hud_name(image, profile, "HeroCN")
        _draw_name(image, "HeroCN", 510, 360, pill_bg=(55, 55, 55))
        full = _wrap_native_window(image, profile)
        assert prepare(_options(edit=True), profile, "demo", native, sample, events, full) is None
        saved = editor.saved[0]["lower"]
        assert events.events[-1] == ("final", dict(stop="saved", left=saved["patrol_left"],
                                                  right=saved["patrol_right"]))
        model = editor.models[0]
        player = ClassicPlayerLocator(full, profile).locate(full)
        assert model["frame_width"] == image.shape[1] and model["frame_height"] == image.shape[0]
        assert model["plate"]["x"] == player.x
        assert model["plate"]["y"] - model["options"]["plate_offset"] == player.y
        plan = prepare(_options("auto"), profile, "demo", native, sample, events, full)
        route, bound, bounds, source, marks = plan
        assert isinstance(route, ClassicFloors) and route.floor == "lower"
        assert vars(bounds) == saved and source == "paired_library"
        assert marks.mode == "paired" and route.read(full).xy == bound.xy
        with pytest.raises(ValueError, match="尚未标注"):
            prepare(_options(), profile, "another", native, sample, events, image)
        marks.save(dict(editor.saved[0], rope_x=-1), lambda: None)
        with pytest.raises(ValueError):
            prepare(_options(), profile, "demo", native, sample, events, image)
        # A malformed pair does not grant permission to improvise a rope.
        with pytest.raises(ValueError, match="单平台"):
            prepare(_options("auto"), profile, "demo", native, sample, events, image)


def test_cancelled_native_editor_has_no_side_effects(cn, tmp_path):
    profile, native, _, frame = cn
    image = frame()
    _draw_hud_name(image, profile, "HeroCN")
    _draw_name(image, "HeroCN", 510, 360, pill_bg=(55, 55, 55))
    events = FakeObserver()

    def cancel(*args, **kwargs):
        raise EditorCancelled()

    with bind_channel(SimpleNamespace(edit_route=cancel)):
        assert prepare(_options(edit=True), profile, "demo", native, native.read(image), events, image) is None
    assert events.events == [("final", {"stop": "cancelled"})]
    assert not list(tmp_path.rglob("*.json"))


@pytest.fixture
def plan():
    profile = config.profile_data("classic_cn")
    native = ClassicRoute(profile)
    frame = _make_cn_client(profile)
    setup = PairedSetup("classic_cn", "demo", native.options, None, reader=native)
    setup.sample = native.read(frame)
    upper = pb.Bounds(30, 100, 30, 2, 45, 94, 3)
    lower = pb.Bounds(28, 116, 60, 2, 40, 104, 3)
    setup.save(dict(upper=vars(upper), lower=vars(lower), rope_x=72))
    route, sample, bounds, source, marks = prepare(_options(), profile, "demo", native, setup.sample,
                                                   FakeObserver(), frame)
    assert source == "paired_saved" and marks is None
    return profile, frame, route, sample, bounds


def test_auto_falls_back_to_same_without_atlas_and_pairs_are_map_local(plan):
    profile, image, route, sample, bounds = plan
    pb.save_bounds("classic_cn", "demo", sample, bounds, route.options)
    result = prepare(_options("auto"), profile, "demo", route.route, sample, FakeObserver(), image)
    assert result[0] is route.route and result[2:] == (bounds, "saved", None)
    other = _make_cn_client(profile, title_variant=1)
    with pytest.raises(ValueError, match="尚未标注"):
        prepare(_options(), profile, "demo", route.route, route.read(other), FakeObserver(), other)
    with pytest.raises(ValueError, match="上层或下层"):
        prepare(_options(), profile, "demo", route.route, replace(sample, xy=(72, 45)), FakeObserver(), image)


def _mount(plan):
    _, _, route, sample, bounds = plan
    def command(xy, at):
        return route.intent(replace(sample, xy=xy), bounds, at)

    assert command((40, 60), 0)[0] == "right"
    assert command((104, 60), .1) == ("left", "transfer_align")
    assert command((72, 60), .2) == ("wait", "transfer_settle")
    route.suspend_progress()
    for i in range(route.settings["stable_frames"]):
        at = .3 + .1 * i
        result = command((72, 60), at)
    assert result == ("rope_jump", "transfer_mount")
    return command, at


def test_missing_or_stale_alignment_cannot_trigger_a_jump(plan):
    profile, _, route, sample, bounds = plan
    step = profile["classic_patrol"]["frame_interval_sec"]
    assert route.intent(replace(sample, xy=(40, 60)), bounds, 0)[0] == "right"
    assert route.intent(replace(sample, xy=(104, 60)), bounds, step)[1] == "transfer_align"
    for i in range(1, route.settings["stable_frames"]):
        assert route.intent(sample, bounds, step * (i + 1)) == ("wait", "transfer_settle")
    delayed = step * route.settings["stable_frames"] + route.settings["stale_after"] + step
    assert route.intent(sample, bounds, delayed) == ("wait", "transfer_settle")
    assert route.intent(sample, bounds, route.deadline) == ("stop", "transfer_timeout")


def test_unsafe_outer_edge_and_changed_or_missing_bounds_stop(plan):
    _, _, route, sample, bounds = plan
    for requested, reason in ((None, "bounds_missing"), (replace(bounds, left=0), "bounds_invalid")):
        route.reset(sample)
        assert route.intent(sample, requested, 0) == ("stop", reason)
    route.reset(sample)
    assert route.intent(replace(sample, xy=(bounds.left-1, bounds.y)), bounds, 0) == ("stop", "outside_left")


@pytest.mark.parametrize("sent", ["wait_ocr", "await_fresh", "dry_rope_jump", "rope_jump_cooldown", "potion_hp"])
def test_refused_or_simulated_mount_never_authorizes_travel(plan, sent):
    command, at = _mount(plan)
    route = plan[2]
    route.feedback(sent, at)
    route.feedback("rope_jump", at)  # late duplicate cannot revive an expired command
    assert command((72, 60), at+.1) == ("wait", "transfer_settle")
    assert command((72, 50), at+.2) == ("stop", "height_mismatch")


@pytest.mark.parametrize("risk,reason", [
    ("clock", "time_went_backwards"), ("lost", "marker_missing"), ("map", "map_changed"),
    ("rope", "transfer_off_rope"), ("reverse", "transfer_reversed"), ("expired", "transfer_timeout"),
    ("overshoot", "height_mismatch"),
])
def test_approved_mount_stops_on_missing_or_inconsistent_evidence(plan, risk, reason):
    _, _, route, sample, bounds = plan
    command, at = _mount(plan)
    route.feedback("rope_jump", at)
    assert command((72, 47), at+.1) == ("climb", "transfer_up")
    point = replace(sample, xy=(72, 40))
    now = at+.2
    if risk == "clock":
        now = at
    elif risk == "lost":
        point = None
    elif risk == "map":
        point = replace(point, signature=np.roll(sample.signature, 1, axis=1))
    elif risk == "rope":
        point = replace(point, xy=(75, 40))
    elif risk == "reverse":
        point = replace(point, xy=(72, 54))
    elif risk == "expired":
        now = at + route.settings["travel_timeout_sec"]
    elif risk == "overshoot":
        point = replace(point, xy=(72, 19))
    assert route.intent(point, bounds, now) == ("stop", reason)
    assert command((72, 45), now+1) == ("stop", reason)


def test_offline_session_climbs_once_changes_bounds_and_releases_on_drift(plan, tmp_path, monkeypatch):
    profile, start, route, sample, bounds = plan
    args, profile = session.validate_options(["--execute", "--window", "21", "--pid", "17", "--identity", "demo",
                                              "--floor-strategy", "paired", "--combat", "walk", "--seconds", "0"],
                                             profile)
    n = profile["classic_patrol"]["transfer"]["stable_frames"]
    path = ([(40, 60), (104, 60)] + [(72, 60)]*n + [(72, 50), (72, 40)] + [(72, 30)]*n
            + [(45, 30), (94, 30)] + [(72, 30)]*n + [(72, 45), (76, 45)])
    frames = iter(_make_cn_client(profile, marker_xy=xy) for xy in path)
    cap = SimpleNamespace(grab_frame=lambda: next(frames))
    act, observer, clock, keys = _make_actuator(profile=profile)
    observer.decision = lambda *a, **k: None
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))
    with act:
        _confirm_ocr(act, clock, start)
        clock.advance(.1)
        reason, count = session._loop(args, observer, cap, route, sample, bounds, act, tmp_path)
        assert (reason, count) == ("transfer_off_rope", len(path)) and not keys.held
    rows = [json.loads(row) for row in (tmp_path / "trial.jsonl").read_text().splitlines()]
    assert [r["sent"] for r in rows].count("rope_jump") == 1
    assert [r["sent"] for r in rows].count("climb") == 2
    assert any(r["sent"] == "descend" for r in rows)
    assert rows[-1]["sent"] == "stop" and rows[-1]["reason"] == "transfer_off_rope"
    assert route.current_bounds.y == rows[-1]["floor_y"] == 30
    presses = [key for event, key in keys.events if event == "down"]
    bindings = profile["classic_controls"]["keybindings"]
    assert presses.count(bindings["jump"]) == 1
    assert presses.count(bindings["up"]) >= 2 and presses.count(bindings["down"]) == 1


def test_recover_only_on_the_same_map_and_one_known_floor(plan):
    profile, _, route, sample, bounds = plan
    _mount(plan)
    route.stopped = "transfer_timeout"
    assert route.recovery_floor(replace(sample, xy=(72, 44))) is None
    assert route.recovery_floor(replace(sample, xy=(3, 30))) is None
    other = route.read(_make_cn_client(profile, marker_xy=(72, 30), title_variant=1))
    assert route.recovery_floor(other) is None
    on_upper = replace(sample, xy=(72, 30))
    assert route.recovery_floor(on_upper) == "upper"
    route.resume_floor(on_upper)
    assert route.floor == "upper" and not route.riding and route.pending is None
    assert not route.stopped and not route.deadline


def test_confirmations_on_different_floors_do_not_combine(plan, monkeypatch):
    _, frame, route, sample, bounds = plan
    monkeypatch.setattr(session, "_identity_ink", lambda *_: b"role")
    policy = SimpleNamespace(identity_ink=b"role", profile={})
    recovery = session._Recovery(None, None, policy, route, sample, bounds, None)
    upper = replace(sample, xy=(72, 30))
    lower = replace(sample, xy=(72, 60))
    assert recovery.ready(frame, upper)
    assert not recovery.ready(frame, lower)
    assert not recovery.ready(frame, upper)
    assert recovery.ready(frame, upper)
