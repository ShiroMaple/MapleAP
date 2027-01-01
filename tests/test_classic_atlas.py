"""Offline checks of the optional CN platform JSON from annotation to guarded input."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.decision import patrol_bounds as pb
from src.decision.classic_patrol import ClassicRoute
from src.scene.platform_atlas import encode_png_b64
from src.vision.classic_player import ClassicPlayerLocator
from src.vision.map_observation import MapObserver
from src.vision.player_identity import PlayerIdentity
from tests.test_classic_actuator import FakeObserver, RecordingInput
from tests.test_classic_patrol import _make_cn_client
from tests.test_classic_player import _draw_hud_name, _draw_name, _wrap_native_window
from tools import classic_atlas, classic_session, platform_atlas
from tools.classic_actuator import ClassicActuator


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)
    monkeypatch.setattr(classic_session, "get_runtime_root", lambda: tmp_path)
    profile = config.profile_data("classic_cn")
    native = ClassicRoute(profile)
    rng = np.random.default_rng(2026)
    textures = [(x, rng.integers(0, 130, (35, 47, 3), dtype=np.uint8)) for x in (310, 930)]

    def frame(*, dx=0, landmarks=2, marker=72, **kwargs):
        image = _make_cn_client(profile, marker_xy=(marker, 60), **kwargs)
        _draw_hud_name(image, profile, "HeroCN")
        _draw_name(image, "HeroCN", 620 + dx, 390, pill_bg=(55, 55, 55))
        for x, texture in textures[:landmarks]:
            image[230:265, x:x+47] = texture
        return image

    image = frame()
    sample = native.read(image)
    player = ClassicPlayerLocator(image, profile).locate(image)
    raw = dict(schema_version=1, profile="classic_cn", map_id=MapObserver.map_id(sample.signature),
               size=image.shape[1::-1], canvas_size=image.shape[1::-1],
               landmarks=[dict(id=str(x), x=x, y=230, w=47, h=35, template_b64=encode_png_b64(t))
                          for x, t in textures],
               platforms=[dict(id="platform", left=player.x-320, right=player.x+320, feet=player.y)], links=[])
    path = tmp_path / "训练场.json"
    path.write_text(json.dumps(raw), encoding="utf8")
    return SimpleNamespace(profile=profile, native=native, frame=frame, sample=sample, raw=raw,
                           path=path, bounds=pb.Bounds(30, 111, 60, 2, 45, 96, 3))


def _bind(s):
    return classic_atlas.bind(classic_atlas.load(s.path, s.profile), s.profile, s.native, s.sample,
                              s.bounds, s.frame())


def test_cn_full_window_annotator_uses_native_map_identity_and_size(scene, tmp_path):
    full = _wrap_native_window(scene.frame(), scene.profile)
    path = tmp_path / "原图.png"
    path.write_bytes(cv2.imencode(".png", full)[1].tobytes())
    page = tmp_path / "标注.html"
    args = ["html", "--profile", "classic_cn", "--map-id", "auto", "--image", str(path), "--out", str(page)]
    assert platform_atlas.main(args) == 0
    html = page.read_text(encoding="utf8")
    assert scene.raw["map_id"] in html and json.dumps(scene.raw["size"]) in html
    size = "x".join(map(str, scene.raw["size"]))
    assert platform_atlas.main(["check", "--profile", "classic_cn", "--size", size,
                                "--atlas", str(scene.path), "--images", str(path)]) == 0
    path.write_bytes(cv2.imencode(".png", scene.frame(with_marker=False))[1].tobytes())
    with pytest.raises(ValueError, match="黄点"):
        platform_atlas.main(args)


@pytest.mark.parametrize("problem", ["profile", "size", "map_id", "missing", "links", "height", "overlap", "few"])
def test_cn_rejects_foreign_or_inconsistent_atlas(scene, problem):
    raw = scene.raw
    floor = raw["platforms"][0]
    if problem == "profile":
        raw["profile"] = "mscw_classic"
    elif problem == "size":
        raw["size"] = config.profile_data("mscw_classic")["vision"]["detection"]["mob_appearance"]["frame_size"]
    elif problem == "map_id":
        raw["map_id"] = "a" * 64
    elif problem == "missing":
        scene.path.unlink()
    elif problem == "links":
        raw["platforms"].append(dict(floor, id="upper", feet=floor["feet"] - 40))
        raw["links"].append(dict(lower="platform", upper="upper", side="left"))
    elif problem == "height":
        floor["feet"] += 60
    elif problem == "overlap":
        raw["platforms"].append(dict(floor, id="other"))
    else:
        raw["landmarks"].pop()
    if problem != "missing":
        scene.path.write_text(json.dumps(raw), encoding="utf8")
    with pytest.raises(ValueError):
        _bind(scene)


def test_cn_validation_only_for_explicit_same_mode(scene, monkeypatch):
    args = ["--read-only", "--window", "21", "--pid", "17", "--identity", "demo", "--seconds", "0"]
    option = ["--platform-atlas", str(scene.path)]
    parsed, _ = classic_session.validate_options(args + option, scene.profile)
    assert parsed.atlas.map_id == scene.raw["map_id"]
    for mode in (["--floor-strategy", "paired"], ["--floor-strategy", "auto"], ["--stationary"], ["--manual"]):
        with pytest.raises(ValueError):
            classic_session.validate_options(args + mode + option, scene.profile)
    with pytest.raises(ValueError):
        classic_session.validate_options(["--edit", "--image", "a.png"] + option, scene.profile)
    monkeypatch.setattr(classic_atlas, "load", lambda *_: pytest.fail("unrequested atlas read"))
    assert classic_session.validate_options(args, scene.profile)[0].platform_atlas is None


def test_narrow_only_recheck_projection_and_never_inherit_a_permit(scene):
    route, bounds = _bind(scene)
    assert scene.bounds.left < bounds.left < bounds.patrol_left
    assert bounds.patrol_right < bounds.right < scene.bounds.right
    assert bounds.patrol_left > scene.bounds.patrol_left and bounds.patrol_right < scene.bounds.patrol_right
    route.reset(scene.sample)
    point = route.read(scene.frame())
    assert route.intent(point, bounds, 0)[0] == "right"
    assert route.intent(point, bounds, .1) == ("stop", "atlas_conflict")
    point = route.read(scene.frame(marker=73, dx=int(route.options["pixels_per_minimap_px"])))
    assert route.atlas_status == "ok" and route.intent(point, bounds, .2)[0] == "right"
    point = route.read(scene.frame(landmarks=1))
    assert route.atlas_status == "atlas_unconfirmed" and route.intent(point, bounds, .3)[0] == "right"
    point = route.read(scene.frame(landmarks=0, marker=50))
    assert route.intent(point, bounds, .4) == ("stop", "outside_left")
    point = route.read(scene.frame(title_variant=1))
    assert route.intent(point, bounds, .5) == ("stop", "map_changed")
    point = route.read(scene.frame(dx=60))
    assert route.intent(point, bounds, .6) == ("stop", "atlas_conflict")


def test_worker_stops_and_releases_on_atlas_geometry_conflict(scene, tmp_path, monkeypatch):
    observer = FakeObserver()
    observer.decision = lambda *_a, **_kw: None
    keys = RecordingInput()
    who = PlayerIdentity("飞侠", "HeroCN", "thief")
    key = classic_session.identity_key(who)
    pb.save_bounds("classic_cn", key, scene.sample, scene.bounds, scene.native.options)
    frames = iter([scene.frame(), scene.frame(), scene.frame(landmarks=1), scene.frame(dx=60)])
    cap = SimpleNamespace(grab_frame=lambda: next(frames))
    monkeypatch.setattr(classic_session, "identify_player", lambda *_: who)
    monkeypatch.setattr(classic_session, "_open_source", lambda *_: (cap, scene.frame()))

    def actuator(*args, **kwargs):
        return ClassicActuator(*args, **kwargs, window_finder=lambda: (21, 17), hotkey_probe=lambda _: False,
                               front_probe=lambda *_: True, ocr_runner=lambda _: [], input_controller=keys)

    monkeypatch.setattr(classic_session, "ClassicActuator", actuator)
    classic_session.run_classic(["--execute", "--window", "21", "--pid", "17", "--identity", key,
                                 "--seconds", "0", "--platform-atlas", str(scene.path)], observer=observer)
    folder = next(tmp_path.rglob("trial.jsonl")).parent
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["stop"] == "atlas_conflict" and summary["bounds_source"] == "platform_atlas"
    assert summary["left"] > scene.bounds.patrol_left and summary["right"] < scene.bounds.patrol_right
    assert ("down", "right") in keys.events and ("up", "right") in keys.events and not keys.held
