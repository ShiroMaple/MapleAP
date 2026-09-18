"""
Independent high-priority background thread for millisecond-level potion drinking.
"""

from __future__ import annotations
import logging
import threading
import time
from typing import Optional

from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput

logger = logging.getLogger("MaplePilot.Safety.HealthMonitor")


class HealthMonitor:
    """Independent daemon thread continuously watching HP/MP to trigger potions."""

    def __init__(self, input_controller: BaseInput) -> None:
        self.input_ctrl = input_controller
        self.is_running: bool = False
        self._thread: Optional[threading.Thread] = None

        self.last_hp_potion_time = 0.0
        self.last_mp_potion_time = 0.0

    def start(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self._thread = threading.Thread(target=self._monitor_loop, name="HealthMonitorThread", daemon=True)
        self._thread.start()
        logger.info("HealthMonitor background thread started.")

    def stop(self) -> None:
        self.is_running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        logger.info("HealthMonitor stopped.")

    def _monitor_loop(self) -> None:
        while self.is_running:
            if not config.get("safety.health_monitor.enabled", True):
                time.sleep(0.5)
                continue

            now = time.time()
            cooldown = config.get("safety.health_monitor.cooldown_seconds", 0.6)
            hp_thresh = config.get("safety.health_monitor.hp_threshold", 65.0)
            mp_thresh = config.get("safety.health_monitor.mp_threshold", 40.0)

            # Check HP
            if context.hp_percent <= hp_thresh and (now - self.last_hp_potion_time >= cooldown):
                hp_key = config.get("keybindings.potion_hp", "page down")
                self.input_ctrl.press(hp_key, down_time=0.04)
                self.last_hp_potion_time = now
                logger.info(f"Drank HP potion! (HP at {context.hp_percent:.1f}%)")

            # Check MP
            if context.mp_percent <= mp_thresh and (now - self.last_mp_potion_time >= cooldown):
                mp_key = config.get("keybindings.potion_mp", "page up")
                self.input_ctrl.press(mp_key, down_time=0.04)
                self.last_mp_potion_time = now
                logger.debug(f"Drank MP potion! (MP at {context.mp_percent:.1f}%)")

            time.sleep(0.05)  # 20 Hz checking frequency
