from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.safety.appearance import AppearanceWatch

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "config/profiles/mscw.yaml"
TEMPLATE_PATH = REPO_ROOT / "assets/templates/profiles/mscw_classic/player_alert/blue_m_cap.png"


def _load_profile() -> dict:
    return yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))


def _paste(patch: np.ndarray, x: int = 40, y: int = 30) -> np.ndarray:
    canvas = np.full((120, 160, 3), 24, dtype=np.uint8)
    h, w = patch.shape[:2]
    canvas[y : y + h, x : x + w] = patch
    return canvas


def _load_template() -> np.ndarray:
    template = cv2.imread(str(TEMPLATE_PATH), cv2.IMREAD_COLOR)
    assert template is not None
    return template


def test_unconfigured_profile_disables_watch() -> None:
    watch = AppearanceWatch({"profile_name": "mscw_classic"})
    assert not watch.enabled
    assert not watch.poll(_paste(_load_template()), 1.0)
    assert watch.hit is None

    profile = _load_profile()
    profile["safety"]["player_alert"]["appearance"] = None
    assert not AppearanceWatch(profile).enabled


def test_normal_match_latches_json_hit() -> None:
    profile = _load_profile()
    template = _load_template()
    h, w = template.shape[:2]
    watch = AppearanceWatch(profile)

    assert watch.poll(_paste(template, x=44, y=28), 1.0)
    hit = watch.hit
    assert hit is not None
    assert json.loads(json.dumps(hit)) == hit
    assert hit["template"] == "player_alert/blue_m_cap.png"
    assert hit["box"] == [44, 28, w, h]
    assert hit["mirrored"] is False
    assert hit["score"] >= 0.99

    hit["box"][0] = 0
    assert watch.poll(np.zeros((120, 160, 3), dtype=np.uint8), 10.0)
    assert watch.hit["box"] == [44, 28, w, h]


def test_mirrored_match_beats_recolored_distractor() -> None:
    profile = _load_profile()
    template = _load_template()
    mirrored = cv2.flip(template, 1)
    recolored = template[:, :, ::-1].copy()
    h, w = template.shape[:2]

    frame = _paste(recolored, x=12, y=18)
    frame[52 : 52 + h, 96 : 96 + w] = mirrored

    watch = AppearanceWatch(profile)
    assert watch.poll(frame, 0.5)
    assert watch.hit is not None
    assert watch.hit["mirrored"] is True
    assert watch.hit["box"] == [96, 52, w, h]


def test_non_matching_blank_small_and_recolored_frames() -> None:
    profile = _load_profile()
    template = _load_template()
    recolored = template[:, :, ::-1].copy()
    watch = AppearanceWatch(profile)

    assert not watch.poll(None, 0.0)
    assert not watch.poll(np.zeros((10, 10, 3), dtype=np.uint8), 0.1)
    assert not watch.poll(np.full((120, 160, 3), 80, dtype=np.uint8), 0.2)
    assert not watch.poll(_paste(recolored, x=40, y=30), 1.0)
    assert watch.hit is None


def test_rate_limit_by_interval_sec() -> None:
    profile = _load_profile()
    interval = float(profile["safety"]["player_alert"]["appearance"]["interval_sec"])
    blank = np.full((120, 160, 3), 24, dtype=np.uint8)
    matched = _paste(_load_template(), x=32, y=24)

    watch = AppearanceWatch(profile)
    assert not watch.poll(blank, 1.0)
    assert not watch.poll(matched, 1.0 + interval * 0.5)
    assert watch.hit is None
    assert watch.poll(matched, 1.0 + interval)
    assert watch.hit is not None


def test_profile_isolation_and_parameter_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _load_profile()

    other = copy.deepcopy(base)
    other["profile_name"] = "other_profile"
    with pytest.raises(ValueError):
        AppearanceWatch(other)

    traversal = copy.deepcopy(base)
    traversal["profile_name"] = "other_profile"
    traversal["safety"]["player_alert"]["appearance"]["template"] = "../mscw_classic/player_alert/blue_m_cap.png"
    with pytest.raises(ValueError):
        AppearanceWatch(traversal)

    win_traversal = copy.deepcopy(traversal)
    win_traversal["safety"]["player_alert"]["appearance"]["template"] = r"..\mscw_classic\player_alert\blue_m_cap.png"
    with pytest.raises(ValueError):
        AppearanceWatch(win_traversal)

    absolute = copy.deepcopy(base)
    absolute["safety"]["player_alert"]["appearance"]["template"] = str(TEMPLATE_PATH)
    with pytest.raises(ValueError):
        AppearanceWatch(absolute)

    symlink_dir = tmp_path / "assets/templates/profiles/other_profile/player_alert"
    symlink_dir.mkdir(parents=True)
    (symlink_dir / "blue_m_cap.png").symlink_to(TEMPLATE_PATH)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        AppearanceWatch(other)

    for patch_fn in (
        lambda cfg: cfg.pop("max_color_error"),
        lambda cfg: cfg.__setitem__("max_color_error", -1),
        lambda cfg: cfg.__setitem__("max_color_error", 256),
        lambda cfg: cfg.__setitem__("min_similarity", 0),
        lambda cfg: cfg.__setitem__("min_similarity", 1.1),
        lambda cfg: cfg.__setitem__("interval_sec", 0),
        lambda cfg: cfg.__setitem__("interval_sec", True),
    ):
        bad = copy.deepcopy(base)
        patch_fn(bad["safety"]["player_alert"]["appearance"])
        with pytest.raises(ValueError):
            AppearanceWatch(bad)

    flat_dir = tmp_path / "assets/templates/profiles/flat_profile/player_alert"
    flat_dir.mkdir(parents=True)
    cv2.imwrite(str(flat_dir / "flat.png"), np.full((12, 12, 3), 100, dtype=np.uint8))
    flat_profile = copy.deepcopy(base)
    flat_profile["profile_name"] = "flat_profile"
    flat_profile["safety"]["player_alert"]["appearance"]["template"] = "player_alert/flat.png"
    with pytest.raises(ValueError):
        AppearanceWatch(flat_profile)
