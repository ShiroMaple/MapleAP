"""Optional CN-only hunger and nearby drop detection on the current scene."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.image_io import decode_image, read_image
from src.core.template_library import TemplateLibrary
from src.vision.pet_feed import PetFeed


def _client(profile):
    if profile.get("profile_name") != "classic_cn" or profile.get("game_version") != "classic_cn":
        raise ValueError("国服辅助仅接受国服素材。")
    return profile["game_version"]


def _radius(profile, key, field):
    radius = profile["classic_patrol"][key][field]
    if (not isinstance(radius, (tuple, list)) or len(radius) != 2
            or not all(type(n) is int and n > 0 for n in radius)):
        raise ValueError(f"国服 {key} 搜索范围无效。")
    return radius


def _near(frame, player, radius):
    x, y = player.x, player.y
    w, h = radius
    return frame[max(0, y-h):y+h, max(0, x-w):x+w]


class ClassicPet:
    def __init__(self, profile):
        self.radius = _radius(profile, "pet_food", "radius")
        w, h = self.radius
        try:
            data = TemplateLibrary().active_pet_hunger(_client(profile))
            image = decode_image(data, cv2.IMREAD_GRAYSCALE) if data else None
            if image is None or image.shape[0] > 2*h or image.shape[1] > 2*w:
                raise ValueError("模板缺失或超出搜索区。")
            self.feed = PetFeed(profile["classic_patrol"]["pet_food"], image)
        except (OSError, ValueError, cv2.error) as exc:
            raise ValueError("请在模板管理中复核并选择国服宠物饥饿模板，或关闭自动喂宠。") from exc

    def hungry(self, frame, player, at):
        if player is None:
            return False
        crop = _near(frame, player, self.radius)
        return crop.size > 0 and self.feed.observe(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), at)


class ClassicLoot:
    """Only tap for a verified pose seen at the player's feet. No loot navigation."""

    def __init__(self, profile):
        self.radius = _radius(profile, "stationary", "loot_radius_px")
        w, h = self.radius
        self.threshold = profile["classic_patrol"]["stationary"]["loot_min_score"]
        if not 0 < self.threshold <= 1:
            raise ValueError("国服拾取匹配阈值无效。")
        self.poses = []
        for row in TemplateLibrary().entries(_client(profile)):
            if row["kind"] != "item" or row["status"] != "verified":
                continue
            for pose in row["poses"]:
                tile = read_image(pose["path"], cv2.IMREAD_UNCHANGED)
                if tile is None or tile.shape[0] > 2*h or tile.shape[1] > 2*w:
                    continue
                alpha = tile[..., 3] if tile.ndim == 3 and tile.shape[2] == 4 else None
                tile = tile[..., :3] if tile.ndim == 3 else tile
                pixels = tile[alpha > 0] if alpha is not None else tile
                if not pixels.size or not pixels.std():
                    continue
                self.poses.append((row["id"], tile, alpha))
        if not self.poses:
            raise ValueError("请在模板管理中复核国服掉落物模板，或关闭原地拾取。")

    def visible(self, frame, player):
        if player is None:
            return None
        crop = _near(frame, player, self.radius)
        for name, tile, alpha in self.poses:
            if tile.shape[0] > crop.shape[0] or tile.shape[1] > crop.shape[1]:
                continue
            roi = crop if tile.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(roi, tile, cv2.TM_SQDIFF_NORMED, mask=alpha)
            matched = np.isfinite(scores) & (scores <= 1.0 - self.threshold)
            if matched.any():
                return name
        return None
