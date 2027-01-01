"""The compact and expanded markers are observations from classic_cn only."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.config import config
from src.decision.classic_patrol import ClassicRoute
from src.telemetry.startup import classify
from src.vision import classic_hud as hud
from src.vision.classic_player import ClassicPlayerLocator
from src.vision.map_observation import MapObserver
from tests.test_classic_patrol import _make_cn_client
from tests.test_classic_player import _draw_hud_name
from tools.classic_session import _read_start


@pytest.fixture
def profile():
    return config.profile_data("classic_cn")


def _dot(frame, profile, x, y, *, big=False):
    # Independent fixture, no user screenshot or name stored in the repository.
    rows = (["..sy..", ".syys.", "syccys", "yyccyy", ".syys.", "..sy.."]
            if big else [".sy.", "sccs", "yccy", ".sy."])
    colors = dict(s=(15, 205, 218), y=(0, 255, 255), c=(136, 255, 255))
    ox, oy = profile["vision"]["minimap"]["canvas_detect"]["origin"]
    for dy, row in enumerate(rows):
        for dx, kind in enumerate(row):
            if kind in colors:
                frame[oy+y+dy-len(rows)//2, ox+x+dx-len(row)//2] = colors[kind]


def _scene(profile, **kw):
    return _make_cn_client(profile, with_marker=False, canvas_size=(194, 114), **kw)


@pytest.mark.parametrize("big,point", [(False, (111, 58)), (True, (76, 44)), (True, (102, 62))])
def test_native_marker_and_library_agree(profile, big, point):
    frame = _scene(profile)
    _dot(frame, profile, *point, big=big)
    mm = profile["vision"]["minimap"]
    box = hud._detect_minimap_canvas(frame, mm)
    assert hud._find_player_marker(frame, box, mm) == point
    assert ClassicRoute(profile).read(frame).xy == point
    obs = MapObserver(profile).read(frame)
    assert obs.player == point and obs.mask[point[1], point[0]]
    if not big:
        del mm["player_marker"]["compact_diamond"]
        assert ClassicRoute(profile).read(frame) is None


@pytest.mark.parametrize("big", [False, True])
def test_rejects_second_diamond_even_across_sizes(profile, big):
    frame = _scene(profile)
    _dot(frame, profile, 111, 58)
    _dot(frame, profile, 76, 44, big=big)
    route = ClassicRoute(profile)
    assert route.inspect(frame) == (None, "marker_ambiguous")
    assert MapObserver(profile).read(frame) is None
    assert hud._find_player_marker(frame, hud._detect_minimap_canvas(
        frame, profile["vision"]["minimap"]), profile["vision"]["minimap"]) is None
    with pytest.raises(ValueError, match="marker_ambiguous"):
        _read_start(route, SimpleNamespace(grab_frame=lambda: pytest.fail("ambiguous")),
                    frame, profile, SimpleNamespace(stop_reason=lambda: None))


@pytest.mark.parametrize("rel", [(-1, -1), (0, -2), (-2, -1), (1, 0), (-1, 1)])
def test_compact_requires_the_whole_pattern(profile, rel):
    frame = _scene(profile)
    _dot(frame, profile, 111, 58)
    x, y = profile["vision"]["minimap"]["canvas_detect"]["origin"]
    frame[y+58+rel[1], x+111+rel[0]] = 0
    assert ClassicRoute(profile).inspect(frame) == (None, "marker_missing")


@pytest.mark.parametrize("fault", ["marker_missing", "title_missing", "canvas_missing",
                                   "invalid_frame", "capture_none"])
def test_preflight_error_code_is_available_to_mcp(profile, fault):
    frame = _scene(profile, with_title=fault != "title_missing")
    if fault == "title_missing":
        _dot(frame, profile, 111, 58)
    elif fault == "canvas_missing":
        frame[:] = 0
    elif fault == "invalid_frame":
        frame = frame[:-1]
    elif fault == "capture_none":
        frame = None
    route = ClassicRoute(profile)
    assert route.inspect(frame) == (None, fault)
    with pytest.raises(ValueError, match=fault) as exc:
        _read_start(route, None, frame, profile, SimpleNamespace(stop_reason=lambda: None))
    phase = "capture" if fault in {"invalid_frame", "capture_none"} else "minimap"
    assert classify(str(exc.value), None) == (phase, fault)


def test_bounded_recheck_only_uses_new_frame_and_honors_stop(profile, monkeypatch):
    a = _scene(profile)
    b = a.copy()
    _dot(b, profile, 111, 58)
    queue = iter([b])
    halted = False
    cap = SimpleNamespace(grab_frame=lambda: next(queue))
    observer = SimpleNamespace(stop_reason=lambda: halted)
    route = ClassicRoute(profile)
    frame, sample = _read_start(route, cap, a, profile, observer)
    assert frame is b and sample.xy == (111, 58)

    def cancel(_):
        nonlocal halted
        halted = True

    monkeypatch.setattr("tools.classic_session.time.sleep", cancel)
    assert _read_start(route, cap, a, profile, observer) == (None, None)


def test_smooth_sky_next_to_pill_does_not_count_as_a_longer_name(profile):
    frame = _scene(profile)
    _draw_hud_name(frame, profile, "TestCN")
    loc = ClassicPlayerLocator(frame, profile)
    assert loc.ready
    scene = np.zeros((32, 320, 3), np.uint8)
    a = scene[:, 300:305]  # Outside the minimap exclusion mask.
    a[:, :3] = np.linspace(30, 250, len(a), dtype=np.uint8)[:, None, None]

    def count():
        return loc._count_side_text_pixels(scene, 10, 21, 300, 305)

    assert count() == 0
    a[14:16, :3] = 255
    assert count() > 3
    a[:] = 22
    a[16:19, 1:4] = 220
    assert count() > 3
