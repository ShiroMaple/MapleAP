"""Read the two lines next to LV. Never identify the player from the party list."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path
import re

import cv2
import numpy as np

from src.core.image_io import read_image
from src.core.player_samples import available_portraits
from src.decision.loadout import avatar_dir

logger = logging.getLogger("MSAP.Identity")


@dataclass(frozen=True)
class PlayerIdentity:
    job_text: str
    name: str
    job: str = ""
    character: str = ""
    score: float = 0.0
    hud: dict | None = None
    poses_ready: bool = True

    @property
    def matched(self):
        return bool(self.character and self.job)


@lru_cache(maxsize=32)
def _template(path: Path):
    if not path.is_file():
        return None
    return read_image(path, cv2.IMREAD_GRAYSCALE)


def _read_line(line: np.ndarray, cfg: dict) -> str:
    """Recognize one already separated line, without a full-frame detector."""
    cols = np.flatnonzero((line >= cfg["glyph_min"]).any(axis=0))
    if not len(cols):
        return ""
    right = cols[-1] + 1
    line = line[:, :right + cols[0]]
    scale = cfg["ocr_scale"]
    enlarged = cv2.resize(255 - line, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    from src.vision.stat_checker import _get_ocr_engine, _OCR_LOCK
    with _OCR_LOCK:
        results, _ = _get_ocr_engine()(cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR),
                                       use_det=False, use_cls=False, use_rec=True)
    if not results or len(results) != 1:
        return ""
    text, confidence = results[0][:2]
    return text.strip() if confidence >= cfg["ocr_confidence"] else ""


def _line(gray: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    if not (0 <= x < x + w <= gray.shape[1] and 0 <= y < y + h <= gray.shape[0]):
        raise ValueError("Invalid player identity crop")
    return gray[y:y + h, x:x + w]


def _plate_score(ink: np.ndarray, plate: np.ndarray | None) -> tuple[float, float]:
    if plate is None or not ink.any() or not plate.any():
        return 0., 0.
    h, w = plate.shape
    if w > ink.shape[1]:
        return 0., 0.
    # Align the saved nameplate even if its transparent margins were cropped.
    area = cv2.copyMakeBorder(ink, h, h, w, w, cv2.BORDER_CONSTANT)
    score, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, plate, cv2.TM_CCOEFF_NORMED))[1::2]
    # Penalize a saved name that is only part of the actual name.
    coverage = cv2.countNonZero(area[y:y+h, x:x+w]) / cv2.countNonZero(ink)
    return float(score), coverage


def _name_glyphs(name_line, cfg):
    # A cursor to the right of the name is not a character. Keep consecutive
    # glyphs, including narrow ones, so name prefixes cannot match longer IDs.
    cols = np.flatnonzero((name_line >= cfg["glyph_min"]).any(axis=0))
    gaps = np.flatnonzero(np.diff(cols) > cfg["max_glyph_gap"] + 1)
    if gaps.size:
        name_line = name_line.copy()
        name_line[:, cols[gaps[0]] + 1:] = 0
    ink = np.uint8(name_line >= cfg["glyph_min"]) * 255
    return name_line, ink


def identity_ink(frame, profile):
    """Recheck the two original MSCW HUD lines without OCR or any image export."""
    vision = profile["vision"]
    cfg = vision.get("player_identity")
    if (not cfg or cfg.get("reader") == "classic_hud" or frame is None or frame.ndim != 3
            or list(frame.shape[:2][::-1]) != list(vision["detection"]["mob_appearance"]["frame_size"])):
        return None
    ink = []
    for key in ("job_box", "name_box"):
        gray = cv2.cvtColor(_line(frame, cfg[key]), cv2.COLOR_BGR2GRAY)
        _, mask = _name_glyphs(gray, cfg)
        if not mask.any():
            return None
        ink.append(mask.tobytes())
    return tuple(ink)


def identify_player(frame, profile: dict, characters, *, read_line=_read_line) -> PlayerIdentity | None:
    """OCR supplies the display name. Only same-profile glyphs can select a loadout.

    `characters` is an iterable of (job_id, character_id), never an in-game
    name or an OCR-derived path. Ambiguous or conflicting evidence is advisory.
    """
    vision = profile.get("vision", {})
    cfg = vision.get("player_identity")
    if not cfg or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    if cfg.get("reader") == "classic_hud":
        from src.vision.classic_hud import read_classic_hud
        hud = read_classic_hud(frame, profile)
        if not hud or not any(value is not None and value != "" for value in hud.values()):
            return None
        return PlayerIdentity(hud["job_text"] or "", hud["name"] or "", hud["job"] or "", hud=hud)
    size = vision["detection"]["mob_appearance"]["frame_size"]
    if list(frame.shape[:2][::-1]) != size:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    job_line, name_line = (_line(gray, cfg[k]) for k in ("job_box", "name_box"))
    name_line, ink = _name_glyphs(name_line, cfg)
    if not ink.any():
        return None
    characters = tuple(characters)
    scores = []
    bundled = {}
    for job, character in characters:
        if character is None:  # Allow local name matching without a bundled action preset.
            continue
        plate = _template(avatar_dir(profile["profile_name"], character) / "plate.png")
        score, coverage = _plate_score(ink, plate)
        if coverage >= cfg["min_coverage"]:
            scores.append((score, job, character))
            bundled[character] = plate
    job_text = name = ""
    try:
        job_text, name = read_line(job_line, cfg), read_line(name_line, cfg)
    except Exception:
        # A missing OCR runtime must not invent a player name or select a
        # different character. Glyph verification remains independent.
        logger.warning("HUD text recognition unavailable", exc_info=True)
    labels = cfg["job_labels"]
    seen_job = next((k for k, v in labels.items() if v.casefold() == job_text.casefold()), "")
    if not re.fullmatch(r"[\w]+", name):
        name = ""
    # A local nameplate must earn the same glyph score and coverage as a
    # bundled one. A draft, a matching OCR string or a job alone cannot bind.
    local = {}
    try:
        for entry in available_portraits(profile, {job for job, _ in characters}):
            identity = entry.album
            plate = _template(entry.path("plate"))
            score, coverage = _plate_score(ink, plate)
            if coverage < cfg["min_coverage"]:
                continue
            if score < cfg["min_score"]:
                scores.append((score, identity.job, identity.character))
                continue
            if seen_job != identity.job or (name and name.casefold() != identity.name.casefold()):
                return PlayerIdentity(job_text, name, seen_job, score=score)
            # A new outfit may replace exactly one preset for the same
            # glyphs. Similar names or multiple candidates stay ambiguous.
            same = [row for row in scores if row[1] == identity.job and row[2] in bundled
                    and np.array_equal(_line(bundled[row[2]], cv2.boundingRect(bundled[row[2]])),
                                       _line(plate, cv2.boundingRect(plate)))]
            if len(same) == 1:
                scores.remove(same[0])
            local[identity.character] = entry
            scores.append((score, identity.job, identity.character))
    except (OSError, ValueError):
        logger.warning("Invalid local character samples", exc_info=True)
        return PlayerIdentity(job_text, name, seen_job)
    scores.sort(reverse=True)
    score, job, character = scores[0] if scores else (0., "", "")
    if (score < cfg["min_score"] or (len(scores) > 1 and score - scores[1][0] < cfg["min_margin"])
            or (seen_job and job != seen_job)):
        return PlayerIdentity(job_text, name, seen_job, score=score)
    if character in local:
        entry = local[character]
        return PlayerIdentity(job_text, entry.album.name, job, character, score, poses_ready=entry.complete)
    return PlayerIdentity(job_text or labels.get(job, job), name, job, character, score)
