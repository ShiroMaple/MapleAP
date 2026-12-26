import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.v09 import ROOT, settings, template
from src.scene.dynamic import Seed
from tools import trial_v111


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.waits = []

    def __call__(self):
        return self.now

    def pump(self, seconds):
        self.waits.append(seconds)
        self.now += max(seconds, 0.0)


@pytest.fixture
def profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def frames(profile):
    cfg = settings(profile)
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    name = template(cfg, cfg["plate"])
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    good = blank.copy()
    x, y = w // 2, h // 2
    good[y : y + name.shape[0], x : x + name.shape[1]] = cv2.cvtColor(name, cv2.COLOR_GRAY2BGR)
    return blank, good, (x + name.shape[1] // 2, y + name.shape[0] // 2)


def test_returns_tuple_without_rt(monkeypatch, profile, frames):
    _, good, expected = frames
    cap = Mock(hwnd=1)
    cap.grab_frame.return_value = good
    appearance = Mock(**{"poll.return_value": False})
    seed = Mock(wraps=trial_v111.seed_first_frame)
    monkeypatch.setattr(trial_v111, "seed_first_frame", seed)
    clock = FakeClock()

    at, image, plate = trial_v111.wait_for_plate(
        cap, 1, lambda: None, profile, appearance, 1.0, clock=clock, pump=clock.pump
    )

    assert at == clock.now
    assert image is good
    assert plate == expected
    cap.grab_frame.assert_called_once()
    cap.focus_window.assert_not_called()
    seed.assert_not_called()
    assert not clock.waits


def test_retry_after_missing_plate_and_seed_rt(monkeypatch, profile, frames):
    blank, good, expected = frames
    cap = Mock(hwnd=1)
    cap.grab_frame.side_effect = [blank, good]
    appearance = Mock(**{"poll.return_value": False})
    scene = SimpleNamespace(last=None, seed=Seed((0, 0), auto_floor=True))
    rt = SimpleNamespace(center=None, scene=scene)
    seed = Mock(wraps=trial_v111.seed_first_frame)
    monkeypatch.setattr(trial_v111, "seed_first_frame", seed)
    clock = FakeClock()

    at, image, plate = trial_v111.wait_for_plate(
        cap, 1, lambda: None, profile, appearance, 1.0, rt=rt, clock=clock, pump=clock.pump
    )

    assert at == clock.now
    assert image is good
    assert plate == expected
    assert cap.grab_frame.call_count == 2
    assert clock.waits
    seed.assert_called_with(rt, good, profile)
    assert rt.center == scene.seed.plate == expected
    assert scene.seed.auto_floor


def test_window_change_aborts(profile, frames):
    _, good, _ = frames
    cap = Mock(hwnd=2)
    cap.grab_frame.return_value = good
    appearance = Mock(**{"poll.return_value": False})
    clock = FakeClock()

    with pytest.raises(RuntimeError):
        trial_v111.wait_for_plate(
            cap, 1, lambda: None, profile, appearance, 1.0, clock=clock, pump=clock.pump
        )

    cap.grab_frame.assert_called_once()
    assert not clock.waits


def test_timeout_saves_startup_artifacts(profile, frames, tmp_path):
    blank, _, _ = frames
    cap = Mock(hwnd=1)
    cap.grab_frame.return_value = blank
    appearance = Mock(**{"poll.return_value": False})
    output = tmp_path / "startup"
    clock = FakeClock()

    with pytest.raises(RuntimeError):
        trial_v111.wait_for_plate(
            cap, 1, lambda: None, profile, appearance, 0.1, output=output, clock=clock, pump=clock.pump
        )

    jpg = output / "startup.jpg"
    meta = output / "startup.json"
    assert jpg.is_file() and meta.is_file()
    saved = cv2.imread(str(jpg))
    assert saved is not None and saved.shape == blank.shape
    data = json.loads(meta.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data
    assert cap.grab_frame.call_count >= 1
    assert clock.waits


def test_guard_hotkey_aborts_immediately(profile, frames):
    _, good, _ = frames
    cap = Mock(hwnd=1)
    cap.grab_frame.return_value = good
    appearance = Mock(**{"poll.return_value": False})
    clock = FakeClock()

    with pytest.raises(RuntimeError, match="hotkey"):
        trial_v111.wait_for_plate(
            cap, 1, lambda: "hotkey", profile, appearance, 1.0, clock=clock, pump=clock.pump
        )

    cap.grab_frame.assert_not_called()
    cap.focus_window.assert_not_called()
    assert not clock.waits
