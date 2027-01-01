"""Native fixture tests and synthetic cases for read-only atlas collection."""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.config import ConfigManager
from src.decision.classic_patrol import ClassicRoute
from src.decision.patrol_bounds import MinimapReader
from src.vision.map_observation import MapObserver


def _profile(name):
    return ConfigManager().profile_data(name)


def _widget(name="screen_capture_kit"):
    path = Path(__file__).parent / "fixtures" / "minimap" / f"mscw_classic_{name}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _client(profile):
    vision = profile["vision"]
    w, h = vision["detection"]["mob_appearance"]["frame_size"]
    frame = np.full((h, w, 3), 36, dtype=np.uint8)
    x, y, width, height = vision["minimap"]["manual_bounds"]
    frame[y-1:y+height+1, x-1:x+width+1] = 255
    canvas = frame[y:y+height, x:x+width]
    canvas[:] = (23, 32, 28)
    canvas[78:83, 100:105] = (0, 255, 255)
    x, y, width, height = vision["minimap"]["map_title"]["box"]
    title = frame[y:y+height, x:x+width]
    title[6:15, 10:65] = 255
    title[20:30, 10:76] = 255
    return frame, canvas, title


def _dot(image, center, bgr):
    cv2.circle(image, center, 5, (50, 50, 50), -1)
    cv2.circle(image, center, 4, (195, 195, 195), 1)
    cv2.circle(image, center, 2, bgr, -1)


def test_mscw_patrol_identity_detached_crops_and_static_landmarks():
    frame = _widget()
    original = frame.copy()
    observer = MapObserver(_profile("mscw"))
    obs = observer.read(frame)
    ref = MinimapReader("mscw_classic").read(frame)
    assert obs.map_id == sha256(ref.signature.astype("<f4").tobytes()).hexdigest()
    assert obs.player == (ref.xy[0]-6, ref.xy[1]-73)
    assert np.array_equal(obs.title, frame[26:60, 48:190])
    assert np.array_equal(obs.image, frame[73:-15, 6:-6])
    assert not np.shares_memory(obs.title, frame)
    assert not np.shares_memory(obs.image, frame)
    assert np.array_equal(frame, original)
    assert obs.mask.dtype == np.bool_ and obs.mask.shape == obs.image.shape[:2]
    # Both moving red dots, the player and their rims are excluded.
    for x, y in ((105, 38), (154, 81), (113, 68)):
        assert obs.mask[y-4:y+5, x].all()
    # Preserve both portal rings, the NPC and orange mushroom caps.
    for x, y in ((15, 79), (165, 79), (43, 62), (103, 67), (32, 76)):
        assert not obs.mask[y-2:y+3, x-2:x+3].any()
    jpeg = cv2.imdecode(cv2.imencode(".jpg", frame)[1], cv2.IMREAD_COLOR)
    assert observer.read(jpeg).map_id == obs.map_id
    assert observer.read(_widget("window_screenshot")).map_id == obs.map_id
    assert observer.read(_widget("sunset_sky")).map_id != obs.map_id


@pytest.mark.parametrize("side", ["left", "right"])
def test_mscw_edge_player_and_narrow_title(side):
    frame = _widget(f"sunset_sky_{side}_edge")
    obs = MapObserver(_profile("mscw_modern")).read(frame)
    assert np.array_equal(obs.title, frame[26:60, 48:-4])
    px, py = map(int, obs.player)
    assert 0 <= px < obs.image.shape[1]
    assert obs.mask[py, px]
    assert obs.mask[py, 0 if side == "left" else -1]


@pytest.mark.parametrize("version", ["classic_cn", "mscw"])
def test_compact_rimmed_candidates_not_portals_triangles_or_terrain(version):
    profile = _profile(version)
    if version == "mscw":
        frame = _widget()
        canvas = frame[73:-15, 6:-6]
    else:
        frame, canvas, _ = _client(profile)
    canvas[:44, :] = 20
    # Simulated candidates, including a half-visible light blue marker.
    for x, color in [(0, (255, 207, 64)), (20, (0, 10, 242)),
                     (45, (0, 135, 255)), (70, (255, 210, 64))]:
        _dot(canvas, (x, 14), color)
    _dot(canvas, (94, 14), (0, 255, 0))
    _dot(canvas, (115, 14), (20, 20, 20))
    cv2.circle(canvas, (115, 14), 3, (255, 210, 64), 1)
    _dot(canvas, (135, 14), (20, 20, 20))
    for dy, span in enumerate((2, 2, 1, 1, 0, 0)):
        canvas[dy+11, 135-span:136+span] = (220, 255, 0)
    canvas[27:31, 10:100] = (0, 0, 255)
    cv2.circle(canvas, (120, 32), 2, (0, 116, 255), -1)
    mask = MapObserver(profile).read(frame).mask
    for x in (0, 20, 45, 70):
        assert mask[9:20, x].all()
    assert not mask[5:43, 85:].any()
    assert not mask[26:40, :].any()


def test_classic_native_and_client_agree_without_ocr(monkeypatch):
    from src.vision import classic_hud

    monkeypatch.setattr(classic_hud, "_run_ocr", lambda *a, **kw: pytest.fail("unexpected OCR"))
    profile = _profile("classic_cn")
    frame, canvas, title = _client(profile)
    vision = profile["vision"]
    w, h = vision["player_identity"]["native_window_size"]
    x, y = vision["player_identity"]["client_offset"]
    native = np.zeros((h, w, 3), dtype=np.uint8)
    native[y:y+frame.shape[0], x:x+frame.shape[1]] = frame
    observer = MapObserver(profile)
    signature = ClassicRoute(profile).read(frame).signature
    for image in (frame, native):
        obs = observer.read(image)
        assert obs.map_id == sha256(signature.astype("<f4").tobytes()).hexdigest()
        assert obs.player == (102., 80.) and obs.mask[80, 102]
        assert np.array_equal(obs.title, title)
        assert np.array_equal(obs.image, canvas)
        assert not np.shares_memory(obs.image, image)
        assert not np.shares_memory(obs.title, image)
    canvas[10:15, 40:45] = (0, 255, 255)
    assert observer.read(frame) is None  # ambiguous
    canvas[:] = 0
    assert observer.read(frame) is None  # missing
    canvas[10:15, 40:45] = (0, 255, 255)
    title[:] = 0
    assert observer.read(frame) is None


def test_no_archive_if_title_pixels_disagree_with_patrol_signature():
    profile = _profile("mscw")
    profile["vision"]["minimap"]["map_title"]["box"][0] -= 1
    assert MapObserver(profile).read(_widget()) is None


def test_mscw_nearly_departed_blue_dot_and_nearby_static_ring():
    frame = _widget()
    canvas = frame[73:-15, 6:-6]
    canvas[:30] = 20
    # The last visible column of the dot and its rim, as it leaves the viewport.
    canvas[12:15, 0] = (227, 196, 84)
    canvas[10, 1] = canvas[16, 1] = (182, 181, 185)
    canvas[11:16, 2] = (153, 157, 158)
    cv2.circle(canvas, (19, 13), 5, (215, 215, 215), 1)
    cv2.circle(canvas, (19, 13), 3, (236, 171, 22), 2)
    mask = MapObserver(_profile("mscw")).read(frame).mask
    assert mask[10:17, :3].all()
    assert not mask[8:19, 14:25].any()


def test_fail_closed_on_wrong_profile_or_missing_mscw_marker():
    cn = _profile("classic_cn")
    widget = _widget()
    assert MapObserver(cn).read(widget) is None
    observer = MapObserver(_profile("mscw"))
    widget[124:157, 108:130] = 0
    for frame in (widget, None, widget[:, :, 0], widget.astype(np.float32),
                  _client(cn)[0], np.zeros((1, 1, 3), np.uint8)):
        assert observer.read(frame) is None
    cn["vision"]["minimap"]["atlas"] = _profile("mscw")["vision"]["minimap"]["atlas"]
    with pytest.raises(ValueError, match="Unsupported"):
        MapObserver(cn)
