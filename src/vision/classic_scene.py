"""Classic CN patrol perception on native, unscaled client frames."""
from __future__ import annotations

from src.vision.classic_player import ClassicPlayerLocator
from src.vision.classic_hud import _normalize_client_frame


class ClassicScene:
    """Keep the player's name shape in RAM. Never save it as a shared template."""

    def __init__(self, frame, profile, probe):
        self.profile = profile
        self.probe = probe
        self.locator = ClassicPlayerLocator(frame, profile)
        if not self.locator.ready:
            raise ValueError("无法从左下角角色名提取字形。请移开遮挡后重试，或选择仅巡航。")
        params = profile["classic_combat"]
        self.field = params["playfield"]
        self.above = params["scan_above_px"]
        self.below = params["scan_below_px"]
        x, y, w, h = self.field
        width, height = profile["classic_controls"]["frame_size"]
        if (not 0 <= x < x + w <= width or not 0 <= y < y + h <= height
                or min(self.above, self.below) < params["layer_tolerance_px"]):
            raise ValueError("国服同层扫描区域无效。")

    def read(self, frame):
        client = _normalize_client_frame(frame, self.profile)
        if client is None:
            return None, []
        player = self.locator.locate(client)
        return self.scan(client, player)

    def scan(self, client, player):
        """Search near an already measured player, without another nameplate scan."""
        if player is None:
            return None, []
        left, top, width, height = self.field
        y0 = max(top, player.y - self.above)
        y1 = min(top + height, player.y + self.below)
        if y1 <= y0:
            return player, []
        hits = self.probe.detect(client[y0:y1, left:left + width])
        for hit in hits:
            x, y, r, b = hit["box"]
            hit["box"] = [left + x, y0 + y, left + r, y0 + b]
        return player, hits
