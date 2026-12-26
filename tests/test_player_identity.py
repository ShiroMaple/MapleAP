"""Test HUD reading in isolation, without game capture or drawing from any other profile."""
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.vision.player_identity import identify_player

ROOT = Path(__file__).resolve().parents[1]
JOBS = (("magician", "shiftgolf"), ("assassin", "assassin_main"))
ASSASSIN = "mscw_classic_assassin.png"
MAGE = "mscw_classic_magician.png"


def _profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def _shot(path=ASSASSIN):
    # Keep only the two native HUD lines. A clean checkout needs no recordings.
    crop = cv2.imread(str(ROOT / "tests/fixtures/player_identity" / path))
    vision = _profile()["vision"]
    w, h = vision["detection"]["mob_appearance"]["frame_size"]
    x, y, width, _ = vision["player_identity"]["job_box"]
    image = np.zeros((h, w, 3), np.uint8)
    image[y:y+crop.shape[0], x:x+width] = crop
    return image


@pytest.mark.parametrize("sample, job_id, character", [
    (ASSASSIN, "assassin", "assassin_main"), (MAGE, "magician", "shiftgolf")
])
def test_hud_name_does_not_depend_on_config_identifier(sample, job_id, character):
    image, profile = _shot(sample), _profile()
    # Both the name and case are read from pixels, never the config filename.
    hit = identify_player(image, profile, JOBS)
    assert (hit.job, hit.character) == (job_id, character) and hit.matched and hit.score >= .98
    assert hit.name and hit.name != hit.character
    assert hit.job_text.casefold() == job_id
    # No text-to-ID table: even when OCR text changes, match calibrated glyphs.
    reader = Mock(side_effect=[job_id.title(), "User42"])
    hit = identify_player(image, profile, JOBS, read_line=reader)
    assert hit.name == "User42" and hit.character == character


def test_absent_wrong_ambiguous_or_foreign_identity_does_not_select_a_character():
    profile, shot = _profile(), _shot()
    assert identify_player(shot[:100], profile, JOBS) is None
    assert identify_player(shot, {"profile_name": "other"}, JOBS) is None
    assert not identify_player(shot, profile, JOBS * 2, read_line=lambda *_: "").matched
    assert not identify_player(shot, profile, JOBS, read_line=Mock(side_effect=["Magician", "Test"])).matched
    # A duplicate elsewhere on the screen cannot replace a missing HUD name.
    x, y, w, h = profile["vision"]["player_identity"]["name_box"]
    shot[:h, -w:] = shot[y:y+h, x:x+w]
    shot[y:y+h, x:x+w] = 0
    assert identify_player(shot, profile, JOBS) is None
    assert identify_player(np.zeros_like(shot), profile, JOBS) is None
