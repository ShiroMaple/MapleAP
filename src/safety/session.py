"""
Session lifetime monitoring, emergency time limits, and auto-reconnect logic.
"""

from __future__ import annotations
import logging
import time
from typing import Optional
import cv2
import numpy as np

from src.core.image_io import read_image
from src.core.config import config
from src.core.context import context
from src.core.paths import resolve_resource_path
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Safety.Session")


class SessionManager:
    """Manages session runtime limits and handles game client disconnect recovery."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller
        self.login_template: Optional[np.ndarray] = None
        self._load_templates()

    def _load_templates(self) -> None:
        import os
        from src.core.config import config
        from src.core.i18n import i18n
        suffix = i18n.get_game_asset_suffix()
        templates_dir = config.get("vision.templates_dir", "")

        # Look for profile template first, then fallback to legacy/auth
        candidate_paths = [
            os.path.join(templates_dir, "auth", f"login_button_{suffix}.png"),
            os.path.join(templates_dir, f"login_button_{suffix}.png"),
            f"assets/templates/legacy/auth/login_button_{suffix}.png",
            f"assets/templates/legacy/auth/login_button_{suffix.upper()}.png",
            "assets/templates/legacy/auth/login_button.png",
            "assets/templates/legacy/auth/login_button_cn.png",
            "assets/templates/legacy/auth/login_button_eng.png",
        ]
        for raw_p in candidate_paths:
            if not raw_p:
                continue
            p = resolve_resource_path(raw_p)
            if p and os.path.exists(p):
                self.login_template = read_image(p, cv2.IMREAD_COLOR)
                if "legacy" in p:
                    logger.warning(f"Using legacy login button template from: {p}")
                else:
                    logger.debug(f"Loaded session login button template: {p}")
                break

    def check_runtime_limit(self) -> bool:
        """Return True if session has exceeded configured maximum continuous hours."""
        if context.start_time <= 0:
            return False

        max_hours = config.get("safety.session.max_runtime_hours", 8.0)
        elapsed_hours = (time.time() - context.start_time) / 3600.0

        if elapsed_hours >= max_hours:
            logger.warning(f"Session reached maximum runtime limit of {max_hours} hours. Stopping bot.")
            context.is_running = False
            return True
        return False

    def check_and_reconnect(self, frame: np.ndarray) -> bool:
        """Check for disconnect popup or login screen and attempt reconnection."""
        if not config.get("safety.session.auto_reconnect", True) or frame is None or not self.login_ctrl():
            return False

        if self.login_template is not None:
            res = cv2.matchTemplate(frame, self.login_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)

            if max_val > 0.8:
                logger.warning("Disconnect/Login screen detected! Attempting to click login...")
                click_x = context.window_rect["left"] + max_loc[0] + self.login_template.shape[1] // 2
                click_y = context.window_rect["top"] + max_loc[1] + self.login_template.shape[0] // 2
                self.input_ctrl.click((click_x, click_y))
                time.sleep(5.0)  # Wait for relogin
                return True
        return False

    def login_ctrl(self) -> bool:
        return self.input_ctrl is not None
