"""Offline geometry checks. No native window, screen, user files or input backend."""
from dataclasses import dataclass, replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.capture.macos_geometry import normalize_frame
from src.core.config import config
from src.decision.scene_loop import SceneLoop
from src.decision.stationary_pipeline import StationaryPlatform
from src.vision.health import HealthBarReader


@pytest.fixture
def profile(monkeypatch):
    selected = config.profile_data("mscw_classic")
    monkeypatch.setattr(config, "_config", dict(selected, active_profile="mscw_classic"))
    return selected


def _native(profile, hp=60, mp=60):
    width, height = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    frame = np.zeros((height, width, 3), np.uint8)
    cfg = profile["vision"]["macos_geometry"]
    for label in ("top_left", "bottom_left", "bottom_right"):
        anchor = cfg[label]
        x, y, w, h = anchor["box"]
        for j, row in enumerate(anchor["rows"]):
            for k, bit in enumerate(f"{row:0{w}b}"):
                if bit == "1":
                    frame[y+j, x+k] = 255
    reader = HealthBarReader()
    boxes = reader._resolve_boxes_from_config(width, height)
    for (x, y, w, h), fill, channel in zip(boxes, (hp, mp), (2, 0)):
        frame[y:y+h, x:x+round(w * fill / 100), channel] = 255
    return frame


def _resize(frame, dx=1, dy=0):
    h, w = frame.shape[:2]
    return cv2.resize(frame, (w+dx, h+dy), interpolation=cv2.INTER_LINEAR)


def _reader(profile):
    return SimpleNamespace(size=tuple(profile["vision"]["detection"]["mob_appearance"]["frame_size"]),
                           hp_reader=HealthBarReader())


@pytest.mark.parametrize("dx,dy", [(1, 0), (-1, 0), (0, 1), (0, -1), (-1, 1), (1, -1)])
def test_small_verified_drift_recovers_readings(profile, dx, dy):
    native = _native(profile)
    assert normalize_frame(native, profile) is native
    raw = _resize(native, dx, dy)
    original = raw.copy()
    actor = _reader(profile)
    assert StationaryPlatform.read_vitals(actor, raw) == (None, None)
    fixed = normalize_frame(raw, config)
    assert fixed.shape == native.shape
    assert np.array_equal(fixed, normalize_frame(raw, profile))
    assert np.array_equal(original, raw)
    hp, mp = StationaryPlatform.read_vitals(actor, fixed)
    assert hp == pytest.approx(60., abs=2) and mp == pytest.approx(60., abs=2)


@pytest.mark.parametrize("dx", [1, -1])
@pytest.mark.parametrize("hp,mp,status", [(9, 65, "health_low"), (4, 65, "health_low"), (0, 65, "health_low"),
                                          (0, 0, "health_unreadable")])
def test_hp_guards_still_stop_on_corrected_frame(profile, hp, mp, status, dx):
    actor = _reader(profile)
    native = _native(profile, hp, mp)
    frame = normalize_frame(_resize(native, dx), profile)
    assert frame.shape[:2] == actor.size[::-1]
    assert StationaryPlatform.read_vitals(actor, frame)[0] == StationaryPlatform.read_vitals(actor, native)[0]
    stopped = Event()
    reasons = []

    def halt(reason):
        reasons.append(reason)
        stopped.set()

    executor = SimpleNamespace(stopped=stopped, hp_min=10, halt=halt)
    loop = SceneLoop(executor, actor, lambda f: StationaryPlatform.read_vitals(actor, f)[0], None)
    loop.frames.publish((1, 10., frame))
    loop.decide()
    assert reasons == ["health"]
    assert loop.stop_timing["status"] == status
    assert loop.stop_timing["hp"] == (pytest.approx(hp, abs=1) if mp else None)
    assert loop.intents.empty()


def test_full_hud_required_and_bad_frames_stay_unreadable(profile):
    native = _native(profile)
    frames = [_resize(native, 2), _resize(native, 0, -2),
              cv2.copyMakeBorder(native, 0, 0, 0, 1, cv2.BORDER_CONSTANT),
              cv2.copyMakeBorder(native, 0, 0, 1, 0, cv2.BORDER_CONSTANT)]
    for label in ("bottom_left", "bottom_right", "top_left"):
        damage = native.copy()
        x, y, w, h = profile["vision"]["macos_geometry"][label]["box"]
        damage[y:y+h, x:x+w] = 0
        frames.append(_resize(damage))
    for raw in frames:
        assert normalize_frame(raw, profile) is raw
        assert StationaryPlatform.read_vitals(_reader(profile), raw) == (None, None)
    raw = _resize(native)
    for other in (dict(profile, game_version="classic_cn"), dict(profile, profile_name="classic_cn"),
                  config.profile_data("classic_cn"), {}):
        assert normalize_frame(raw, other) is raw
    assert normalize_frame(raw, config.profile_data("mscw_modern")).shape == native.shape
    profile["vision"]["macos_geometry"]["top_left"]["rows"] = []
    assert normalize_frame(raw, profile) is raw


@dataclass(frozen=True)
class _Window:
    window_id: int
    pid: int
    width: int
    height: int
    title: str = "offline"

    def rect(self):
        return dict(width=self.width, height=self.height)


def test_macos_capture_rechecks_window_before_sharing_corrected_frame(profile, monkeypatch):
    """Load the real Mac adapter against deterministic native API substitutes on any OS."""
    raw = _resize(_native(profile))
    original = _Window(1, 2, raw.shape[1], raw.shape[0])
    live = [original]
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: True))
    manager = SimpleNamespace(captureImageWithFilter_configuration_completionHandler_=lambda a, b, done: done(raw, None))
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", SimpleNamespace(SCScreenshotManager=manager))
    windows = SimpleNamespace(MacWindow=_Window, activate_window=None, find_visible_window=lambda *_: original,
                              window_by_id=lambda _: live[0])
    monkeypatch.setitem(sys.modules, "src.capture.macos_window", windows)
    spec = spec_from_file_location("offline_capture", Path(__file__).parents[1] / "src/capture/macos.py")
    capture = module_from_spec(spec)
    spec.loader.exec_module(capture)
    capture._image_to_bgr = lambda image: image
    offered = []
    capture.game_view = SimpleNamespace(offer=lambda frame, *_: offered.append(frame))
    for changed in (None, replace(original, pid=3), replace(original, window_id=5), original):
        live[0] = changed
        adapter = capture.MacOSCapturer()
        adapter._prepare_capture = lambda _: None
        frame = adapter.grab_frame()
        if changed != original:
            assert frame is None and not offered
        else:
            assert frame is offered[0] and frame.shape[:2] == _reader(profile).size[::-1]
