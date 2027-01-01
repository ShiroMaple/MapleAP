"""CN-only enrollment and optional, current-frame evidence of left/right facing."""
from __future__ import annotations

import re

import cv2
import numpy as np

from src.core.player_samples import Album, POSES, read_portrait
from src.vision.classic_hud import _as_box, _crop, _has_dark_hud_text, _normalize_client_frame
from src.vision.classic_player import ClassicPlayerLocator, PlayerPosition, _extract_hud_template, _load_config
from src.vision.player_identity import identify_player
from src.vision.player_samples import Sample, SampleError, SampleSet, _box, _pose_match


class ClassicSampleReader:
    """Use the CN locator's feet as the origin for every crop, including retakes."""

    def __init__(self, profile):
        self.profile = profile
        self.locator = _load_config(profile)
        identity = profile["vision"]["player_identity"]
        # No default character, key bindings or skills come from these samples.
        self.characters = dict.fromkeys(identity.get("job_labels", {}))

    def settings(self):
        if (self.locator is None or self.profile.get("profile_name") != "classic_cn"
                or self.profile.get("game_version") != "classic_cn"):
            raise SampleError("sample_unsupported")
        cfg = self.profile["vision"]["classic_player"].get("local_calibration")
        if not isinstance(cfg, dict):
            raise SampleError("sample_unsupported")
        boxes = [cfg.get(key) for key in ("preview_box", "search_box", "pose_box")]
        for box in boxes:
            if (not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(v) is not int for v in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise SampleError("sample_invalid")
        for outer, inner in zip(boxes, boxes[1:]):
            if not (outer[0] <= inner[0] and outer[1] <= inner[1]
                    and outer[2] >= inner[2] and outer[3] >= inner[3]):
                raise SampleError("sample_invalid")
        limits = cfg.get("similarity"), cfg.get("separation")
        if any(type(n) not in (int, float) or not 0 < n <= 1 for n in limits):
            raise SampleError("sample_invalid")
        return dict(cfg, pose_boxes=dict.fromkeys(POSES, cfg["pose_box"])), dict.fromkeys(POSES, limits)

    def plate(self, client):
        # Store both HUD lines. The locator independently verifies the name in
        # the world, while these two masks also catch a changed job without OCR.
        name = _extract_hud_template(client, self.profile, self.locator)
        cfg = self.profile["vision"]["player_identity"]
        job = _crop(client, _as_box(cfg.get("job_box")))
        if name is None or job is None or not _has_dark_hud_text(job, cfg):
            return None
        job = cv2.inRange(cv2.cvtColor(job, cv2.COLOR_BGR2GRAY), cfg["glyph_min"], 255)
        x, _, w, _ = cv2.boundingRect(job)
        h = job.shape[0]
        mask = np.zeros((h + name.shape[0], max(w, name.shape[1])), np.uint8)
        mask[:h, :w] = job[:, x:x+w]
        mask[h:, :name.shape[1]] = cv2.inRange(name, self.locator.fg_threshold, 255)
        return mask

    def measure(self, frame):
        cfg, _ = self.settings()
        client = _normalize_client_frame(frame, self.profile)
        if client is None:
            raise SampleError("sample_size")
        who = identify_player(client, self.profile, ())
        if not who or not who.job or not re.fullmatch(r"\w{1,40}", who.name):
            raise SampleError("sample_unread")
        if who.job not in self.characters:
            raise SampleError("sample_unsupported")
        plate = self.plate(client)
        if plate is None or not plate.std():
            raise SampleError("sample_unread")
        player = ClassicPlayerLocator(client, self.profile).locate(client)
        if player is None:
            raise SampleError("sample_no_plate")
        feet = player.x, player.y
        try:
            avatar = _box(client, feet, cfg["preview_box"])
            patch = cv2.cvtColor(_box(client, feet, cfg["pose_box"]), cv2.COLOR_BGR2GRAY)
        except ValueError as exc:
            raise SampleError("sample_edge") from exc
        return Sample(Album(self.profile["profile_name"], who.job, who.name), who.job_text,
                      plate, feet, avatar, dict.fromkeys(POSES, patch))


class ClassicFacing:
    """Pin one verified local revision for a session. Never reuse a previous direction."""

    def __init__(self, profile, who):
        self.available = False
        if not getattr(who, "job", None) or not getattr(who, "name", None):
            return
        try:
            pack = SampleSet(profile, {})
            if not pack.classic or who.job not in pack.characters:
                return
            album = Album(profile["profile_name"], who.job, who.name)
            saved = read_portrait(album.profile, album.character)
            if not saved.complete or saved.album != album:
                return
            pack.restore(saved)
            cfg, self.limits = pack.reader.settings()
            self.search = cfg["search_box"]
            self.pack = pack
            self.available = True
        except (OSError, KeyError, TypeError, ValueError, cv2.error):
            # A missing or damaged local album must not affect unrelated patrol decisions.
            return

    def read(self, frame, player: PlayerPosition | None) -> str | None:
        """The caller supplies this frame's unique ClassicPlayerLocator hit, never a prediction."""
        if not self.available or not isinstance(player, PlayerPosition):
            return None
        if not self.pack.reader.locator.min_score <= player.score <= 1:
            return None
        return self._current_pose(frame, (player.x, player.y))

    def read_avatar(self, frame, fix):
        """Verify a measured avatar against the enrolled poses without inventing a plate score."""
        if not self.available or not fix.visual or not fix.can_correct or fix.screen is None:
            return None
        return self._current_pose(frame, tuple(map(round, fix.screen)))

    def _current_pose(self, frame, feet):
        pack = self.pack
        client = _normalize_client_frame(frame, pack.profile)
        if client is None:
            return None
        try:
            if not np.array_equal(pack.reader.plate(client), pack.identity.plate):
                return None
            region = _box(client, feet, self.search)
            pose = _pose_match(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), pack.poses, self.limits)
            return pose if pose in ("left", "right") else None
        except (TypeError, ValueError, cv2.error):
            return None
