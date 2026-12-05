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

logger = logging.getLogger("MSAP.Safety.HealthMonitor")


class HealthMonitor:
    """Independent daemon thread continuously watching HP/MP to trigger potions."""

    def __init__(self, input_controller: BaseInput) -> None:
        self.input_ctrl = input_controller
        self.is_running: bool = False
        self._thread: Optional[threading.Thread] = None

        self.last_hp_potion_time = 0.0
        self.last_mp_potion_time = 0.0
        self._last_hp_sample_seq = -1
        self._last_mp_sample_seq = -1

    def _can_consume_after_refresh(
        self,
        now: float,
        cooldown: float,
        last_time: float,
        last_seq: int,
    ) -> bool:
        """Enforce minimum cooldown and require a fresh post-drink visual HUD sample when active."""
        if (now - last_time) < cooldown:
            return False
        sample_seq = int(getattr(context, "health_sample_seq", 0))
        sample_ts = float(getattr(context, "health_updated_at", 0.0))
        if last_time > 0.0 and last_seq > 0 and sample_seq > 0:
            min_refresh_delay = min(0.25, cooldown * 0.30)
            if sample_seq <= last_seq or sample_ts < (last_time + min_refresh_delay):
                return False
        return True

    def _try_consume_potion(
        self,
        resource: str,
        enabled_key: str,
        pct: float,
        thresh: float,
        hotkey_key: str,
        default_hotkey: str,
        now: float,
        cooldown: float,
    ) -> None:
        """Drink HP or MP potion when enabled, HUD valid, damaged, cooled down, and freshly sampled."""
        is_hp = resource == "hp"
        last_time = self.last_hp_potion_time if is_hp else self.last_mp_potion_time
        last_seq = self._last_hp_sample_seq if is_hp else self._last_mp_sample_seq
        if not (
            config.get(enabled_key, True)
            and context.hud_valid
            and not context.focus_input_blocked
            and (0.0 < pct <= thresh)
            and self._can_consume_after_refresh(now, cooldown, last_time, last_seq)
        ):
            return

        hotkey = config.get(hotkey_key, default_hotkey)
        self.input_ctrl.press(hotkey, down_time=0.04)
        sample_seq = int(getattr(context, "health_sample_seq", 0))
        context.last_potion_time = now
        if is_hp:
            self.last_hp_potion_time = now
            self._last_hp_sample_seq = sample_seq
            logger.info(f"Drank HP potion! (HP at {pct:.1f}%)")
        else:
            self.last_mp_potion_time = now
            self._last_mp_sample_seq = sample_seq
            logger.debug(f"Drank MP potion! (MP at {pct:.1f}%)")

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
            if (
                not context.is_running
                or context.is_paused
                or context.focus_input_blocked
                or not context.is_capturing
            ):
                time.sleep(0.05)
                continue

            if not config.get("safety.health_monitor.enabled", True):
                time.sleep(0.5)
                continue

            now = time.time()
            cooldown = float(config.get("safety.health_monitor.cooldown_seconds", 1.0))
            hp_thresh = float(config.get("safety.health_monitor.hp_threshold", 65.0))
            mp_thresh = float(config.get("safety.health_monitor.mp_threshold", 40.0))

            self._try_consume_potion(
                resource="hp",
                enabled_key="safety.health_monitor.hp_enabled",
                pct=context.hp_percent,
                thresh=hp_thresh,
                hotkey_key="keybindings.potion_hp",
                default_hotkey="page down",
                now=now,
                cooldown=cooldown,
            )
            self._try_consume_potion(
                resource="mp",
                enabled_key="safety.health_monitor.mp_enabled",
                pct=context.mp_percent,
                thresh=mp_thresh,
                hotkey_key="keybindings.potion_mp",
                default_hotkey="page up",
                now=now,
                cooldown=cooldown,
            )

            time.sleep(0.05)  # 20 Hz checking frequency
