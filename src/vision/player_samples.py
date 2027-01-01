"""Local samples from native preview frames. No input or window capture."""
from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from src.core.image_io import read_image
from src.core.player_samples import Album, POSES, Portrait, read_portrait, save_portrait
from src.decision import v09
from src.decision.single_platform import calibrated_frame
from src.decision.v10 import v10_settings
from src.vision.player_identity import _line, _name_glyphs, _plate_score, identify_player


class SampleError(ValueError):
    """A key for the localized, recoverable guidance shown by the wizard."""


@dataclass
class Sample:
    album: Album
    label: str
    plate: np.ndarray
    position: tuple[int, int] | None
    avatar: np.ndarray
    patches: dict[str, np.ndarray]


def _box(image, center, offsets):
    x, y = center
    l, t, r, b = offsets
    return _line(image, (x+l, y+t, r-l, b-t)).copy()


def native_image(frame, profile):
    size = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise SampleError("sample_size")
    if list(frame.shape[1::-1]) == size:
        return frame
    try:
        return calibrated_frame(frame, profile, "win32")
    except ValueError as exc:
        raise SampleError("sample_size") from exc


def measure(frame, profile) -> Sample:
    """MSCW requires the same unique native glyphs in the HUD and on the playfield."""
    vision = profile["vision"]
    cfg = vision["player_identity"]
    cal = cfg.get("local_calibration")
    if not cal:
        raise SampleError("sample_unsupported")
    frame = native_image(frame, profile)
    who = identify_player(frame, profile, ())
    if not who or not who.job or not re.fullmatch(r"\w{1,40}", who.name):
        raise SampleError("sample_unread")
    if who.job not in cal["jobs"]:
        raise SampleError("sample_unsupported")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, ink = _name_glyphs(_line(gray, cfg["name_box"]), cfg)
    if cv2.countNonZero(ink) < cal["min_ink"]:
        raise SampleError("sample_unread")
    x, y, w, h = cv2.boundingRect(ink)
    l, t, r, b = cal["plate_padding"]
    label = cv2.copyMakeBorder(ink[y:y+h, x:x+w], t, b, l, r, cv2.BORDER_CONSTANT)
    field = cv2.inRange(gray, vision["player_tracker"]["glyph_min_gray"], 255)
    det = vision["detection"]
    for left, top, right, bottom in det["sample_studio"]["ignore_rects"]:
        field[top:bottom, left:right] = 0
    for box in ("job_box", "name_box"):
        _line(field, cfg[box]).fill(0)
    scores = cv2.matchTemplate(field, label, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    h, w = label.shape
    scores[max(0, y-h):y+h, max(0, x-w):x+w] = -1
    if (score < max(cfg["min_score"], det["motion"]["plate_score"])
            or score - scores.max() < max(cfg["min_margin"], det["motion"]["plate_margin"])):
        raise SampleError("sample_no_plate")
    plate = field[y:y+h, x:x+w].copy()
    confirmed, coverage = _plate_score(ink, plate)
    if confirmed < cfg["min_score"] or coverage < cfg["min_coverage"]:
        raise SampleError("sample_no_plate")
    center = (x+w//2, y+h//2)
    try:
        avatar = _box(frame, center, cal["preview_box"])
        patches = {side: _box(gray, center, cal["pose_boxes"][side]) for side in POSES}
    except ValueError as exc:
        raise SampleError("sample_edge") from exc
    # Save the clean glyphs, never transient bright pixels from the background.
    return Sample(Album(profile["profile_name"], who.job, who.name), who.job_text, label, center, avatar, patches)


class _PresetReader:
    def __init__(self, profile, characters):
        self.profile = profile
        self.characters = dict(characters)

    def measure(self, frame):
        return measure(frame, self.profile)

    def settings(self):
        cal = self.profile["vision"]["player_identity"]["local_calibration"]
        base = v09.settings(self.profile)["pose"]
        back = v10_settings(self.profile)["pose"]
        limits = dict.fromkeys(POSES, (base["similarity"], base["separation"]))
        limits["back"] = back["back_similarity"], back["back_separation"]
        return cal, limits


def _pose_match(region, poses, limits):
    """Use the same minimum score and separation for enrollment and recognition."""
    scores = {side: float(cv2.matchTemplate(region, shot.patches[side], cv2.TM_CCOEFF_NORMED).max())
              for side, shot in poses.items()}
    side = max(scores, key=scores.get)
    threshold, margin = limits[side]
    runner = max((score for k, score in scores.items() if k != side), default=-1.)
    if scores[side] >= threshold and scores[side] - runner >= margin:
        return side
    return None


class SampleSet:
    """Only native crops enter a revision. Leave the current revision in use until Save."""

    def __init__(self, profile, characters):
        self.profile = profile
        self.classic = profile["vision"]["player_identity"].get("reader") == "classic_hud"
        if self.classic:
            from src.vision.classic_facing import ClassicSampleReader
            self.reader = ClassicSampleReader(profile)
        else:
            self.reader = _PresetReader(profile, characters)
        self.characters = self.reader.characters
        self.identity = None
        self.poses = {}

    def take(self, frame, side=None):
        if side is not None and side not in POSES:
            raise ValueError("Unknown direction")
        sample = self.reader.measure(frame)
        if sample.album.job not in self.characters:
            raise SampleError("sample_unsupported")
        if self.identity is not None:
            if self.identity.album != sample.album or not np.array_equal(self.identity.plate, sample.plate):
                raise SampleError("sample_mismatch")
        if side:
            candidate = {**self.poses, side: sample}
            self._validate(candidate)
            self.poses = candidate
        if self.identity is None or side is None:
            self.identity = sample
        return sample

    def restore(self, saved: Portrait):
        """Reopen one outfit for review or individual retakes. No writes until save()."""
        album = saved.album
        if (album.profile != self.profile["profile_name"]
                or album.job not in self.characters or (self.identity and album != self.identity.album)):
            raise SampleError("sample_mismatch")
        plate = read_image(saved.path("plate"), cv2.IMREAD_GRAYSCALE)
        if plate is None or not plate.std() or (self.identity and not np.array_equal(self.identity.plate, plate)):
            raise SampleError("sample_mismatch")
        cfg = self.profile["vision"]["player_identity"]
        cal, _ = self.reader.settings()
        if not saved.complete:
            if not self.classic or self.poses:
                raise SampleError("sample_mismatch")
            self.identity = Sample(album, cfg["job_labels"][album.job], plate, None, plate, {})
            return
        l, t, r, b = cal["preview_box"]
        poses = {}
        for side in POSES:
            image = read_image(saved.path("view_" + side))
            if image is None or image.shape[:2] != (b-t, r-l):
                raise SampleError("sample_invalid")
            patch = _box(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (-l, -t), cal["pose_boxes"][side])
            if not np.array_equal(patch, read_image(saved.path(side), cv2.IMREAD_GRAYSCALE)):
                raise SampleError("sample_invalid")
            poses[side] = Sample(album, cfg["job_labels"][album.job], plate, None, image, {side: patch})
        self._validate(poses)
        self.poses = poses
        self.identity = self.identity or poses["left"]

    def _validate(self, poses):
        # Evaluate the actual search area and runner-up thresholds of the patrol.
        cal, limits = self.reader.settings()
        l, t, _, _ = cal["preview_box"]
        for side, sample in poses.items():
            region = _box(cv2.cvtColor(sample.avatar, cv2.COLOR_BGR2GRAY), (-l, -t), cal["search_box"])
            patch = sample.patches[side]
            if not patch.std() or not (region.shape[0] >= patch.shape[0] and region.shape[1] >= patch.shape[1]):
                raise SampleError("sample_edge")
            if _pose_match(region, poses, limits) != side:
                raise SampleError("sample_cn_similar" if self.classic else "sample_similar")

    def save(self):
        if not self.identity:
            raise SampleError("sample_unread")
        if self.poses and set(self.poses) != set(POSES):
            raise SampleError("sample_incomplete")
        self._validate(self.poses)
        album = self.identity.album
        if not self.poses and (album.directory / "current").exists():
            if read_portrait(album.profile, album.character).complete:
                raise SampleError("sample_keep_full")
        data = {"plate": self.identity.plate}
        data.update({side: sample.patches[side] for side, sample in self.poses.items()})
        data.update({"view_" + side: sample.avatar for side, sample in self.poses.items()})
        return save_portrait(album, data)
