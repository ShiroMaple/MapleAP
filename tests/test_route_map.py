"""Offline tests for binding a native minimap reader to one frozen route canvas."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from src.core.config import config
from src.core.map_store import MapStore
from src.decision.classic_patrol import ClassicRoute
from src.decision.patrol_bounds import MiniSample, MinimapReader
from src.decision.route_map import bind_map
from src.vision.map_mosaic import MapMosaic
from src.vision.map_observation import MapObservation, MapObserver
from tests.test_map_observation import _client, _widget


def _save(root, profile, samples):
    cfg = profile["vision"]["minimap"]["mosaic"]
    atlas = MapMosaic(cfg)
    for obs in samples:
        assert atlas.add(obs.image, obs.mask, obs.player)["reason"] == "ok"
    store = MapStore(root, profile["game_version"], cfg)
    assert store.save(samples[0], atlas, 0)
    return store, atlas


@pytest.fixture
def cn():
    profile = config.profile_data("classic_cn")
    reader = ClassicRoute(profile)
    observer = MapObserver(profile)
    field = np.random.default_rng(88).integers(0, 100, (280, 350, 3), np.uint8)

    def frame(x=0, y=0, pos=(72, 48)):
        image, canvas, _ = _client(profile)
        h, w = canvas.shape[:2]
        canvas[:] = field[80+y:80+y+h, 105+x:105+x+w]
        px, py = pos
        canvas[py-2:py+3, px-2:px+3] = (0, 255, 255)
        return image

    return profile, reader, observer, frame


def test_no_library_no_matching_title_and_rebuild_are_distinct(cn, tmp_path):
    profile, reader, observer, frame = cn
    first = frame()
    native = reader.read(first)
    assert bind_map("classic_cn", reader, native, root=tmp_path) is None
    assert not list(tmp_path.iterdir())
    sample = observer.read(first)
    store, atlas = _save(tmp_path, profile, [sample])
    other = replace(native, signature=np.roll(native.signature, 1, axis=1))
    assert bind_map("classic_cn", reader, other, root=tmp_path) is None
    store.change(sample.map_id, "rebuild")
    with pytest.raises(ValueError, match="重建"):
        bind_map("classic_cn", reader, native, root=tmp_path)


def test_bad_library_cannot_be_treated_as_unmarked(cn, tmp_path):
    profile, reader, observer, frame = cn
    store = MapStore(tmp_path, profile["game_version"], profile["vision"]["minimap"]["mosaic"])
    store.path.parent.mkdir(parents=True)
    store.path.write_bytes(b"invalid map archive")
    with pytest.raises(ValueError):
        bind_map("classic_cn", reader, reader.read(frame()), root=tmp_path)
    assert store.path.read_bytes() == b"invalid map archive"


def test_native_to_canvas_signed_origin_and_read_only_lifetime(cn, tmp_path):
    profile, reader, observer, frame = cn
    first = frame()
    obs = observer.read(first)
    store, atlas = _save(tmp_path, profile, [obs, observer.read(frame(-26, -14)), observer.read(frame(16, 7))])
    store.change(obs.map_id, "alias", "测试图")
    revision = store.state(obs.map_id)
    native = reader.read(first)
    used = Mock(wraps=reader)
    route = bind_map("classic_cn", used, native, root=tmp_path)
    assert route.is_route_map and route.map_id == obs.map_id and route.alias == "测试图"
    assert route.native_offset == (26, 14) and route.origin == (-26, -14)
    assert route.viewport == (26, 14, *atlas.viewport)
    assert route.sample.xy == (98, 62)
    np.testing.assert_array_equal(route.image[:, :, 3], atlas.known * 255)
    np.testing.assert_array_equal(route.sample.crop, atlas.image)
    with pytest.raises(ValueError):
        route.sample.crop[0, 0] = 255
    nxt = route.read(frame(-16, 3, (51, 72)))
    assert used.read.call_count == 1
    assert nxt.xy == (61, 89) and route.same_map(route.sample, nxt)
    assert route.trace["offset"] == [-16, 3] and route.trace["corrected_xy"] == [61, 89]
    assert not route.trace["changed"] and store.state(obs.map_id) == revision
    assert route.viewport == (26, 14, *atlas.viewport)
    store.change(obs.map_id, "rebuild")
    assert route.project(native).xy == route.sample.xy
    np.testing.assert_array_equal(route.sample.crop, atlas.image)


def test_partial_view_accepted_but_must_not_project_outside_frozen_canvas(cn, tmp_path):
    profile, reader, observer, frame = cn
    _, atlas = _save(tmp_path, profile, [observer.read(frame())])
    route = bind_map("classic_cn", reader, reader.read(frame()), root=tmp_path)
    assert route.read(frame(-20, -10)).xy == (52, 38)
    assert route.read(frame(-20, -10, (12, 30))) is None
    assert route.trace["reason"] == "outside_canvas" and route.trace["corrected_xy"] is None
    assert route.read(frame(90)) is None
    assert route.trace["reason"] != "ok"
    assert route.read(frame()).xy == (72, 48)
    np.testing.assert_array_equal(route.sample.crop, atlas.image)


def test_lease_evidence_is_corrected_or_a_hard_veto(cn, tmp_path):
    from src.decision.bounded_patrol import classify_minimap_sample
    profile, reader, observer, frame = cn
    _save(tmp_path, profile, [observer.read(frame())])
    route = bind_map("classic_cn", reader, reader.read(frame()), root=tmp_path)

    def evidence(image):
        return classify_minimap_sample(route, route.sample, image, (55, 97, 48, 2), 2, 3)

    near_left = evidence(frame(-16))
    assert near_left.xy == (56, 48)
    assert not near_left.allows("left") and near_left.allows("right")
    assert near_left.terrain["raw_xy"] == [72, 48]
    bad = evidence(frame(-16, 0, (9, 48)))
    assert bad.evidence == "hard_veto" and not bad.allowed and bad.xy is None
    assert bad.terrain["reason"] == "outside_canvas"
    wrong = frame()
    x, y, _, _ = profile["vision"]["minimap"]["map_title"]["box"]
    wrong[y + 1, x + 1] = 255
    assert evidence(wrong).status == "map_mismatch"


def test_route_projection_title_and_calibration_changes_do_not_fall_back(cn, tmp_path):
    profile, reader, observer, frame = cn
    _save(tmp_path, profile, [observer.read(frame())])
    native = reader.read(frame())
    route = bind_map("classic_cn", reader, native, root=tmp_path)
    assert route.project(native).xy == (72, 48) and route.trace["cached"]
    wrong_title = replace(native, signature=native.signature.copy())
    wrong_title.signature[0, 0] += 1
    assert route.project(wrong_title) is None and route.trace["reason"] == "map_mismatch"
    assert route.header_matches(frame(), route.sample) is False
    assert not route.same_map(route.sample, wrong_title)
    assert route.project(replace(native, crop=native.crop[:-1])) is None
    assert route.trace["reason"] == "viewport_changed"
    assert route.project(None) is None and route.trace["corrected_xy"] is None
    native.crop.fill(0)
    assert route.project(native) is None and route.trace["reason"] == "insufficient_texture"
    assert route.header_matches(frame(), route.sample) is None
    with pytest.raises(ValueError):
        bind_map("classic_cn", reader, native, root=tmp_path)


def test_ambiguous_library_cannot_authorize_even_a_matching_title(cn, tmp_path):
    profile, reader, observer, frame = cn
    image, canvas, _ = _client(profile)
    tile = np.random.default_rng(22).integers(0, 120, (7, 9, 3), np.uint8)
    h, w = canvas.shape[:2]
    canvas[:] = np.tile(tile, (h // 7 + 1, w // 9 + 1, 1))[:h, :w]
    canvas[22:27, 62:67] = (0, 255, 255)
    _save(tmp_path, profile, [observer.read(image)])
    with pytest.raises(ValueError, match="ambiguous_translation"):
        bind_map("classic_cn", reader, reader.read(image), root=tmp_path)


def test_native_widget_reuses_identical_terrain_selection_on_both_layouts(tmp_path):
    profile = config.profile_data("mscw_classic")
    reader = MinimapReader("mscw_classic")
    image = _widget("sunset_sky")
    obs = MapObserver(profile).read(image)
    native = reader.read(image)
    terrain, mask, player = MapObserver.terrain_from_sample(profile, native)
    np.testing.assert_array_equal(obs.image, terrain)
    np.testing.assert_array_equal(obs.mask, mask)
    assert obs.player == player
    _save(tmp_path, profile, [obs])
    route = bind_map("mscw_modern", reader, native, root=tmp_path)
    assert route.map_id == obs.map_id and route.sample.xy == obs.player
    assert route.header_matches(image, route.sample)
    assert route.read(_widget("sunset_sky_left_edge")).xy[0] < obs.player[0]
    assert route.read(_widget("sunset_sky_right_edge")).xy[0] > obs.player[0]
    assert route.read(_widget("window_screenshot")) is None
    assert route.trace["reason"] == "map_mismatch"


def test_independent_scroll_confirmation_with_sign_and_out_of_range(tmp_path, monkeypatch):
    profile = config.profile_data("mscw_classic")
    scroll = profile["vision"]["minimap"]["horizontal_scroll"]
    signature = np.ones((34, 142), np.float32)
    key = scroll["title_sha256"] = MapObserver.map_id(signature)
    monkeypatch.setattr(config, "profile_data", lambda _: profile)
    w, h = scroll["widget_size"]
    field = np.random.default_rng(7).integers(0, 76, (h+20, w+120, 3), np.uint8)

    def sample(x, y=0):
        crop = field[y:y+h, 60+x:60+x+w].copy()
        return MiniSample(crop, (110.5, 135.5), signature)

    initial = sample(0)
    image, mask, pos = MapObserver.terrain_from_sample(profile, initial)
    _save(tmp_path, profile, [MapObservation(key, image, mask, pos, initial.crop[:10, :20])])
    route = bind_map("mscw_classic", Mock(), initial, root=tmp_path)
    assert route.project(sample(-5)).xy == (pos[0]-5, pos[1])
    assert route.trace["offset"] == [-5, 0] and route.trace["shift_x"] == 5
    assert route.project(sample(54)) is None
    assert route.project(sample(2, 1)) is None
    # A high-confidence atlas match is not permission to ignore the independent strip check.
    monkeypatch.setattr(type(route._terrain), "align", lambda *a: dict(shift_x=0, confidence=1.0, reason="ok"))
    assert route.project(sample(5)) is None and route.trace["reason"] == "terrain_disagreement"


def test_locate_does_not_consume_or_overwrite_collectors_next_update(cn):
    profile, reader, observer, frame = cn
    m = MapMosaic(profile["vision"]["minimap"]["mosaic"])
    first, second = observer.read(frame()), observer.read(frame(-18))
    assert m.locate(first.image, first.mask, first.player)["reason"] == "empty_mosaic"
    m.add(first.image, first.mask, first.player)
    before = m.export_arrays()
    for _ in range(2):
        result = m.locate(second.image, second.mask, second.player)
        assert result["offset"] == [-18, 0] and not result["changed"]
    for key, a in m.export_arrays().items():
        np.testing.assert_array_equal(a, before[key])
    assert m.add(second.image, second.mask, second.player)["changed"]
    assert m.origin == (-18, 0)
