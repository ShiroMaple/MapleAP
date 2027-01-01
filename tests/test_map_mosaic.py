"""No live capture: test the two-dimensional minimap independently of marker detection."""
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.map_mosaic import MapMosaic


@pytest.fixture
def landscape():
    terrain = np.random.default_rng(2026).integers(0, 180, (208, 260, 3), np.uint8)

    def read(x=0, y=0, player=(44.5, 32.5)):
        image = terrain[70+y:134+y, 80+x:176+x].copy()
        rows, cols = np.indices(image.shape[:2])
        mask = (cols - player[0])**2 + (rows - player[1])**2 <= 25
        image[mask] = (0, 255, 255)
        return image, mask, player

    return read, terrain


def _unchanged(mosaic, before):
    after = mosaic.export_arrays()
    for key, old in before.items():
        np.testing.assert_array_equal(after[key], old)


def test_player_can_move_to_edge_without_terrain_motion(landscape):
    read, world = landscape
    m = MapMosaic({})
    image, mask, player = read()
    first = m.add(image, mask, player)
    assert first["offset"] == [0, 0] and first["world_xy"] == list(player)
    assert first["changed"] and first["added_pixels"] == (~mask).sum()
    np.testing.assert_array_equal(m.known, ~mask)
    assert not m.image[mask].any()
    image.fill(255)
    edge = (0.5, 48.5)
    result = m.add(*read(player=edge))
    assert result["offset"] == [0, 0] and result["world_xy"] == list(edge)
    assert result["added_pixels"] == mask.sum()
    assert m.known.all()
    np.testing.assert_array_equal(m.image, world[70:134, 80:176])
    again = m.add(*read())
    assert again["reason"] == "ok" and not again["changed"]
    assert again["added_pixels"] == 0


def test_scroll_four_directions_loop_closure_and_unknown_corners(landscape):
    read, world = landscape
    m = MapMosaic({})
    path = [(0, 0), (35, 0), (68, 0), (68, 26), (35, 26), (0, 26),
            (-22, 16), (-45, 0), (-45, -25), (-8, -25), (0, 0)]
    for x, y in path + path[::-1]:
        result = m.add(*read(x, y))
        assert result["reason"] == "ok" and result["offset"] == [x, y]
        assert result["world_xy"] == [x + 44.5, y + 32.5]
    assert m.origin == (-45, -25) and m.known.shape == (115, 209)
    assert not m.known[0, -1]  # Entirely unseen upper-right area.
    assert not m.image[~m.known].any()
    truth = world[45:160, 35:244]
    np.testing.assert_array_equal(m.image[m.known], truth[m.known])


def test_known_pixels_are_never_repainted_or_averaged(landscape):
    read, _ = landscape
    m = MapMosaic({})
    m.add(*read())
    before = m.export_arrays()
    image, mask, player = read()
    image[~mask] += 1
    assert m.add(image, mask, player)["reason"] == "ok"
    _unchanged(m, before)


def test_low_overlap_unrelated_terrain_and_invalid_input_leave_map_untouched(landscape):
    read, _ = landscape
    m = MapMosaic({})
    image, mask, player = read()
    assert m.add(np.zeros_like(image), mask, player)["reason"] == "insufficient_texture"
    assert not m.known.size
    m.add(*read())
    before = m.export_arrays()
    for observation in (
        read(75, 0), read(-76, -45), read(66, 37),
        (image, np.ones_like(mask), player),
        (image, mask.astype(np.uint8), player),
        (image[:, 1:], mask[:, 1:], player),
        (image[1:], mask, player),
        (image[:, :, :2], mask, player),
        (image.astype(float), mask, player),
        (image, mask, (0, np.nan)), (image, mask, (-3, 4)),
    ):
        result = m.add(*observation)
        assert result["reason"] != "ok"
        assert result["world_xy"] is None and result["offset"] is None
        assert not result["changed"] and not result["added_pixels"]
        _unchanged(m, before)
    assert m.add(*read(-3, 15))["offset"] == [-3, 15]


def test_moving_holes_and_repeated_terrain_cannot_authorize_translation():
    tile = np.random.default_rng(300).integers(0, 200, (8, 12, 3), np.uint8)
    image = np.tile(tile, (8, 8, 1))
    m = MapMosaic({})
    mask = np.zeros(image.shape[:2], bool)
    mask[22:34, 12:50] = True
    assert m.add(image, mask, (20, 31))["offset"] == [0, 0]
    before = m.export_arrays()
    moving = np.roll(mask, 27, axis=1)
    other = np.roll(image, -4, axis=0)
    other[moving] = 255
    result = m.add(other, moving, (47, 27))
    assert result["reason"] == "ambiguous_translation"
    _unchanged(m, before)


@pytest.mark.parametrize("y,x", [(3, 6), (26, 38)])
def test_a_single_visible_landmark_is_insufficient(y, x):
    sparse = np.zeros((64, 96, 3), np.uint8)
    sparse[y:y+10, x:x+14] = np.random.default_rng(7).integers(0, 250, (10, 14, 3), np.uint8)
    m, mask = MapMosaic({}), np.zeros(sparse.shape[:2], bool)
    m.add(sparse, mask, (17, 33))
    result = m.add(np.roll(sparse, 4, axis=1), mask, (17, 33))
    assert result["reason"] != "ok" and result["offset"] is None


def test_masked_edge_keeps_world_extent_until_reobserved(landscape):
    read, world = landscape
    m = MapMosaic({})
    _, mask, player = read()
    m.add(world[70:134, 80:176], np.zeros_like(mask), player)
    edge, blocked, player = read(-2, 0, (0.5, 32))
    blocked[:, :2] = True
    result = m.add(edge, blocked, player)
    assert result["offset"] == [-2, 0] and result["world_xy"] == [-1.5, 32.0]
    assert result["changed"] and result["added_pixels"] == 0
    assert m.origin == (-2, 0) and not m.known[:, :2].any()
    truth = world[70:134, 78:174]
    assert m.add(truth, np.zeros_like(mask), (40, 22))["added_pixels"] == 128
    np.testing.assert_array_equal(m.image[:, :96], truth)


def test_snapshot_and_resume_with_negative_coordinates(landscape):
    read, _ = landscape
    m = MapMosaic({})
    m.add(*read())
    m.add(*read(-23, -13))
    data = m.export_arrays()
    assert set(data) == {"image", "known", "viewport", "origin"}
    assert data["origin"].dtype == data["viewport"].dtype == np.int32
    assert data["origin"].tolist() == [-23, -13] and data["viewport"].tolist() == [96, 64]
    assert data["known"].dtype == np.bool_ and data["image"].dtype == np.uint8
    stream = BytesIO()
    np.savez_compressed(stream, **data)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as archive:
        resumed = MapMosaic.from_arrays({}, archive)
    assert resumed.add(*read(-36, -9))["offset"] == [-36, -9]
    _unchanged(m, data)
    detached = MapMosaic.from_arrays({}, data)
    data["image"].fill(255)
    data["known"].fill(True)
    _unchanged(detached, m.export_arrays())


def test_archive_integrity_and_resource_limits(landscape):
    read, _ = landscape
    m = MapMosaic(dict(max_pixels=96 * 64))
    m.add(*read())
    data = m.export_arrays()
    assert m.add(*read(1, 0))["reason"] == "mosaic_limit"
    _unchanged(m, data)
    assert MapMosaic(dict(max_side=90)).add(*read())["reason"] == "viewport_limit"
    for change in (
        dict(image=data["image"].astype(float)), dict(known=np.ones((3, 4), bool)),
        dict(known=np.zeros_like(data["known"])), dict(origin=np.array([1, 0], np.int32)),
        dict(origin=np.array([-99, -8], np.int32)), dict(viewport=np.array([200, 3], np.int32)),
        dict(image=np.full_like(data["image"], 255)),
    ):
        with pytest.raises(ValueError):
            MapMosaic.from_arrays({}, {**data, **change})
    for cfg in (dict(min_overlap=0), dict(min_score=np.nan), dict(min_separation=1.1),
                dict(max_view_pixels=True), dict(max_side=-1), dict(max_pixels=0)):
        with pytest.raises(ValueError):
            MapMosaic(cfg)


def test_cache_needs_a_unique_match_on_unchanged_map(landscape, monkeypatch):
    read, _ = landscape
    m = MapMosaic({})
    searches = []
    locate = m._locate

    def counted(*args, **kwargs):
        searches.append(1)
        return locate(*args, **kwargs)

    monkeypatch.setattr(m, "_locate", counted)
    a = read()
    assert m.add(*a)["changed"]
    fresh = m.add(*a)
    assert len(searches) == 1 and not fresh["changed"]
    fresh["offset"][0] = 123  # The cached result must not alias the caller's list.
    assert m.add(*a)["offset"] == [0, 0]
    assert m.add(*a)["cached"] and len(searches) == 1
    new_view = read(-14, -3)
    assert m.add(*new_view)["changed"] and len(searches) == 2
    assert not m.add(*new_view)["changed"] and len(searches) == 3
    assert m.add(*new_view)["cached"]
    restored = MapMosaic.from_arrays({}, m.export_arrays())
    assert not restored.add(*new_view).get("cached")
    # Identical pixels with a different mask can have different ambiguity.
    new_view[1][0, 0] = True
    m.add(*new_view)
    assert len(searches) == 4
    assert m.add(*new_view)["cached"]
    new_view[0][1, 1] += 1
    m.add(*new_view)
    assert len(searches) == 5
    assert m.add(*new_view)["cached"]
    assert m.add(None, None, None)["reason"] == "invalid_image"
    assert not m.add(*new_view).get("cached")
    assert len(searches) == 6


def test_exact_repetition_does_not_bypass_ambiguity():
    tile = np.random.default_rng(77).integers(0, 255, (8, 12, 3), np.uint8)
    image = np.tile(tile, (8, 8, 1))
    frame = image, np.zeros(image.shape[:2], bool), (32, 31)
    m = MapMosaic({})
    assert m.add(*frame)["reason"] == "ok"
    for _ in range(3):
        assert m.add(*frame)["reason"] == "ambiguous_translation"


def test_large_atlas_revisit_must_remain_globally_unique():
    h, w = 79, 208
    terrain = np.random.default_rng(91).integers(0, 210, (384, 992, 3), np.uint8)
    data = dict(image=terrain, known=np.ones(terrain.shape[:2], bool),
                origin=np.array([-170, -91], np.int32), viewport=np.array([w, h], np.int32))
    image = terrain[203:203+h, 646:646+w].copy()
    view = image, np.zeros((h, w), bool), (43, 61)
    atlas = MapMosaic.from_arrays({}, data)
    assert atlas.add(*view)["offset"] == [476, 112]
    assert atlas.add(*view)["cached"]
    terrain[40:40+h, 49:49+w] = image
    duplicate = MapMosaic.from_arrays({}, data)
    assert duplicate.add(*view)["reason"] == "ambiguous_translation"


def test_native_sunset_sky_clipped_markers_leave_the_viewport_still():
    from src.core.config import ConfigManager
    from src.vision.map_observation import MapObserver

    profile = ConfigManager().profile_data("mscw_classic")
    observer = MapObserver(profile)
    mosaic = MapMosaic(profile["vision"]["minimap"]["mosaic"])
    folder = Path(__file__).parent / "fixtures" / "minimap"
    samples = []
    for suffix in ("", "_left_edge", "_right_edge"):
        raw = (folder / f"mscw_classic_sunset_sky{suffix}.png").read_bytes()
        sample = observer.read(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
        assert sample is not None
        samples.append(sample)
        result = mosaic.add(sample.image, sample.mask, sample.player)
        assert result["offset"] == [0, 0]
        assert result["world_xy"] == list(sample.player)
    assert len({s.map_id for s in samples}) == 1
    assert samples[1].player[0] < samples[0].player[0] < samples[2].player[0]
    np.testing.assert_array_equal(mosaic.known, ~np.logical_and.reduce([s.mask for s in samples]))


@pytest.fixture
def translucent():
    """A fixed, textured map over a broad light gradient under the minimap."""
    from src.core.config import ConfigManager
    cfg = ConfigManager().profile_data("mscw_classic")["vision"]["minimap"]["mosaic"]
    h, w = 80, 132
    mask = np.zeros((h, w), bool)
    mask[30:47, 40:54] = True

    def scene(amplitude=32, *, noise=0, conflict=False):
        rng = np.random.default_rng(121)
        base = rng.integers(-45, 46, (h, w), np.int16)
        if conflict:
            base[:h//2, :w//2] //= 4
        observed = base.copy()
        if conflict:
            observed[:h//2, :w//2] *= -1
        glow = np.rint(amplitude * np.sin(np.arange(w)*2*np.pi/w + np.pi/4)).astype(np.int16)
        observed += rng.integers(-noise, noise+1, (h, w)).astype(np.int16)

        def bgr(plane):
            return cv2.cvtColor((128 + plane).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        return bgr(base), bgr(observed + glow), bgr(observed - glow)

    return cfg, scene, mask, (47, 37)


def test_detail_check_is_opt_in_and_shared_by_collection_and_localization(translucent):
    cfg, scene, mask, pos = translucent
    base, view, _ = scene()
    view[mask] = (0, 255, 255)
    legacy = MapMosaic({k: v for k, v in cfg.items() if k != "detail_match"})
    legacy.add(base, mask, pos)
    original = legacy.locate(view, mask, pos)
    assert original["reason"] == "low_confidence"
    before = legacy.export_arrays()
    m = MapMosaic.from_arrays(cfg, before)
    strong = m.locate(base, mask, pos)
    assert strong["reason"] == "ok" and "detail_confidence" not in strong
    for operation in (m.locate, m.add):
        result = operation(view, mask, pos)
        assert result["offset"] == [0, 0] and result["world_xy"] == list(pos)
        assert result["confidence"] == original["confidence"] < cfg["min_score"]
        assert result["detail_confidence"] > .99 and result["detail_separation"] > .9
    _unchanged(m, before)
    # Neither marker may leak through the blur into nearby terrain evidence.
    new_mask = np.roll(mask, 20, axis=1)
    _, clean, _ = scene()
    assert m.add(clean, new_mask, pos)["changed"]
    assert m.locate(view, mask, pos)["offset"] == [0, 0]
    assert m.locate(np.flipud(view), mask, pos)["reason"] != "ok"


def test_retry_never_turns_one_weak_peak_into_a_measured_coordinate(translucent):
    cfg, scene, mask, pos = translucent
    base, view, _ = scene(amplitude=40)
    m = MapMosaic(cfg)
    m.add(base, mask, pos)
    before = m.export_arrays()
    for image in (view, view.copy()):
        result = m.locate(image, mask, pos, review=True)
        assert result["candidate_offset"] == [0, 0] and result["detail_confidence"] > .95
        assert result["reason"] == "low_confidence" and result["world_xy"] is None
        assert not result.get("cached")
        assert "candidate_offset" not in m.locate(image, mask, pos)
        assert "candidate_offset" not in m.add(image, mask, pos)
    dark = scene(amplitude=50)[1]
    assert "candidate_offset" not in m.locate(dark, mask, pos, review=True)
    hidden = mask.copy()
    hidden[:, :30] = True
    assert "candidate_offset" not in m.locate(view, hidden, pos, review=True)
    _unchanged(m, before)


def test_registered_weak_retry_needs_two_distinct_views_and_independent_strips(translucent, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock
    from src.core.config import config
    from src.decision.patrol_bounds import MiniSample
    from src.decision.route_map import RouteMap
    from src.vision.map_observation import MapObserver
    import src.decision.route_map as route_module

    cfg, scene, mask, pos = translucent
    base, a, _ = scene(amplitude=40)
    b = scene(amplitude=42)[1]
    atlas = MapMosaic(cfg)
    atlas.add(base, mask, pos)
    profile = config.profile_data("mscw_classic")
    seed = MiniSample(base, pos, np.ones((34, 142), np.float32))
    monkeypatch.setattr(route_module, "scroll_calibration", lambda *_: None)
    monkeypatch.setattr(MapObserver, "terrain_from_sample", lambda p,s: (s.crop, mask, s.xy))
    at = [0.]
    monkeypatch.setattr(route_module, "perf_counter", lambda: at[0])
    route = RouteMap(None, "test", 1, "", profile, None, seed, atlas)
    first, second = replace(seed, crop=a), replace(seed, crop=b)
    assert route.project(first) is None and route.project(second) is None
    route._terrain = Mock()
    route._terrain.align.return_value = dict(shift_x=0, confidence=.91, reason="ok")
    assert route.project(first) is None
    at[0] += .08
    changed_marker = a.copy()
    changed_marker[mask] = (0,255,255)
    assert route.project(replace(first, crop=changed_marker)) is None
    at[0] += 1.
    assert route.project(second) is None
    at[0] += .08
    assert route.project(first).xy == pos and route.trace["detail_retry"] == "confirmed"
    assert route.project(first) is None
    assert route.project(replace(second, signature=seed.signature+1)) is None
    assert route.trace["reason"] == "map_mismatch"
    at[0] += .08
    assert route.project(second) is None
    route._terrain.align.return_value["shift_x"] = 1
    at[0] += .08
    assert route.project(first) is None and route.trace["reason"] == "terrain_disagreement"


def test_detail_match_preserves_scroll_sign_and_rebuilds_search_on_growth(translucent):
    cfg, scene, mask, pos = translucent
    base, view, _ = scene()
    m = MapMosaic(cfg)
    m.add(base, mask, pos)
    shifted = np.roll(view, shift=(1, 2), axis=(0, 1))
    for operation in (m.locate, m.add, m.locate):
        result = operation(shifted, mask, pos)
        assert result["offset"] == [-2, -1] and result["world_xy"] == [45, 36]
        assert result["detail_confidence"] > .99
    assert m.origin == (-2, -1)


def test_blank_quadrant_cannot_hide_contradictory_terrain(translucent):
    cfg, scene, mask, pos = translucent
    base, view, _ = scene(30, conflict=True)
    view[:40, :66] = 128
    m = MapMosaic(cfg)
    m.add(base, mask, pos)
    result = m.locate(view, mask, pos)
    assert result["detail_confidence"] > .95
    assert result["reason"] == "inconsistent_terrain"


@pytest.mark.parametrize("mode", ["duplicate_raw", "duplicate_detail", "different_winner"])
def test_detail_search_needs_unique_and_agreeing_global_peaks(translucent, mode):
    cfg, scene, mask, pos = translucent
    base, view, other = scene(26, noise=22) if mode == "different_winner" else scene()
    h, w = mask.shape
    atlas = np.concatenate([base, base if mode == "duplicate_raw" else other], axis=1)
    m = MapMosaic.from_arrays(cfg, dict(image=atlas, known=np.ones(atlas.shape[:2], bool),
                                       origin=np.zeros(2, np.int32), viewport=np.array([w, h], np.int32)))
    before = m.export_arrays()
    for operation in (m.add, m.locate):
        result = operation(view, mask, pos)
        assert result["offset"] is None and result["world_xy"] is None
        if mode == "different_winner":
            assert result["reason"] == "inconsistent_terrain"
            assert result["detail_separation"] >= cfg["min_separation"]
        else:
            assert result["reason"] == "ambiguous_translation"
            metric = "detail_separation" if mode == "duplicate_detail" else "separation"
            assert result[metric] < cfg["min_separation"]
    _unchanged(m, before)


def test_global_detail_score_never_overrides_contradictory_region_or_missing_signal(translucent):
    cfg, scene, mask, pos = translucent
    for kwargs, reason in ((dict(amplitude=26, conflict=True), "inconsistent_terrain"),
                           (dict(amplitude=26, noise=30), "low_confidence"),
                           (dict(amplitude=40), "low_confidence")):
        base, view, _ = scene(**kwargs)
        m = MapMosaic(cfg)
        m.add(base, mask, pos)
        before = m.export_arrays()
        result = m.add(view, mask, pos)
        assert result["reason"] == reason and result["offset"] is None
        if kwargs.get("conflict"):
            assert result["detail_confidence"] > .95
        elif kwargs.get("noise"):
            assert result["detail_confidence"] < cfg["detail_match"]["min_score"]
        else:
            assert "detail_confidence" not in result
        _unchanged(m, before)


@pytest.mark.parametrize("bad", [dict(kernel_size=4), dict(min_raw_score=.9),
                                  dict(min_region_texture=float("nan")), dict(min_score=.5)])
def test_detail_configuration_validation(translucent, bad):
    cfg = translucent[0]
    with pytest.raises(ValueError):
        MapMosaic(dict(cfg, detail_match={**cfg["detail_match"], **bad}))


@pytest.mark.parametrize("w,h", [(100, 80), (97, 67)])
@pytest.mark.parametrize("sx,sy", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_extreme_partial_overlap_has_no_opposite_edge_ghost(w, h, sx, sy):
    field = np.random.default_rng(17).integers(0, 190, (3*h, 3*w, 3), np.uint8)
    mask = np.zeros((h, w), bool)
    px, py = int(w * .55), int(h * .55)
    for extra in (0, 1):
        m = MapMosaic(dict(min_overlap=.45))
        m.add(field[h:2*h, w:2*w], mask, (3, 2))
        dx, dy = sx * (px + extra), sy * (py + extra)
        result = m.add(field[h+dy:2*h+dy, w+dx:2*w+dx], mask, (3, 2))
        if extra:
            assert result["offset"] is None and not result["changed"]
        else:
            assert result["offset"] == [dx, dy]
            assert result["overlap"] >= .45


def test_masked_spectral_peak_and_runner_up_equal_direct_nonwrapping_search():
    rng = np.random.default_rng(61)
    h, w, rows, cols = 19, 31, 39, 57
    field = rng.integers(0, 240, (rows + 2*h, cols + 2*w, 3), np.uint8)
    atlas = field[h:h+rows, w:w+cols].copy()
    known = rng.random((rows, cols)) > .05
    atlas[~known] = 0
    frame = field[h+1:2*h+1, w-11:2*w-11]
    mask = rng.random((h, w)) < .12
    m = MapMosaic.from_arrays({}, dict(image=atlas, known=known, origin=np.zeros(2, np.int32),
                                       viewport=np.array([w, h], np.int32)))
    result = m.add(frame, mask, (19, 9))
    a = cv2.cvtColor(atlas, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    for y in range(1-h, rows):
        for x in range(1-w, cols):
            # Explicitly intersect two rectangles. No padding, wrap or DFT.
            ix, iy = max(0, x), max(0, y)
            ex, ey = min(cols, x+w), min(rows, y+h)
            old = np.s_[iy:ey, ix:ex]
            new = np.s_[iy-y:ey-y, ix-x:ex-x]
            valid = known[old] & ~mask[new]
            if valid.sum() >= m.min_overlap * h * w:
                score = np.corrcoef(a[old][valid], b[new][valid])[0, 1]
                candidates.append((score, [x, y]))
    best, second = sorted(candidates, reverse=True)[:2]
    assert result["offset"] == best[1] == [-11, 1]
    assert result["confidence"] == pytest.approx(best[0], abs=1e-4)
    assert result["separation"] == pytest.approx(best[0] - second[0], abs=1e-4)
