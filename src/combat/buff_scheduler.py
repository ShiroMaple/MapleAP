"""
Independent profile-scoped timed buff planner and non-blocking sequential scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid

from src.core.config import config
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Combat.TimedBuff")


def effective_recast_interval(
    duration_sec: float,
    cooldown_sec: float,
    pre_cast_sec: float = 2.0,
) -> float:
    """Compute effective auto-recast interval from buff duration, cooldown, and pre-cast lead."""
    dur = max(0.0, float(duration_sec or 0.0))
    cd = max(0.0, float(cooldown_sec or 0.0))
    pre = max(0.0, float(pre_cast_sec or 0.0))

    if dur > 0.0:
        eff_dur = (dur - pre) if dur > (pre + 0.5) else dur
    else:
        eff_dur = 0.0
    interval = max(cd, eff_dur)
    return interval if interval > 0.0 else 0.0


def normalize_buff_hotkey(hotkey: Any) -> str:
    """Normalize stored buff keybinding string into canonical lowercase form."""
    if hotkey is None:
        return ""
    return str(hotkey).strip().lower()


@dataclass
class TimedBuffEntry:
    """Single row in the per-profile timed buff schedule."""

    id: str
    name: str
    duration_sec: float = 0.0
    cooldown_sec: float = 0.0
    hotkey: str = ""
    enabled: bool = True
    preset_key: str = ""
    speed_bonus: float = 0.0
    jump_bonus: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize into YAML-safe primitive dict for user config storage."""
        return {
            "id": str(self.id),
            "name": str(self.name),
            "duration_sec": round(max(0.0, float(self.duration_sec or 0.0)), 2),
            "cooldown_sec": round(max(0.0, float(self.cooldown_sec or 0.0)), 2),
            "hotkey": normalize_buff_hotkey(self.hotkey),
            "enabled": bool(self.enabled),
            "preset_key": str(self.preset_key or "").strip(),
            "speed_bonus": round(float(self.speed_bonus or 0.0), 2),
            "jump_bonus": round(float(self.jump_bonus or 0.0), 2),
        }

    @classmethod
    def from_dict(cls, raw: Any, index: int = 0) -> Optional["TimedBuffEntry"]:
        """Parse dict payload safely; returns None for malformed non-dict inputs."""
        if not isinstance(raw, dict):
            return None
        entry_id = str(raw.get("id") or f"buff_{index + 1}_{uuid.uuid4().hex[:6]}").strip()
        if not entry_id:
            entry_id = f"buff_{index + 1}"
        name = str(raw.get("name") or f"Buff {index + 1}").strip() or f"Buff {index + 1}"

        def _f(key: str, default: float = 0.0) -> float:
            try:
                return float(raw.get(key, default))
            except (TypeError, ValueError):
                return default

        return cls(
            id=entry_id,
            name=name,
            duration_sec=max(0.0, _f("duration_sec", 0.0)),
            cooldown_sec=max(0.0, _f("cooldown_sec", 0.0)),
            hotkey=normalize_buff_hotkey(raw.get("hotkey", "")),
            enabled=bool(raw.get("enabled", True)),
            preset_key=str(raw.get("preset_key") or "").strip(),
            speed_bonus=_f("speed_bonus", 0.0),
            jump_bonus=_f("jump_bonus", 0.0),
        )


class TimedBuffScheduler:
    """Thread-safe timed buff planner executing due entries without blocking the engine loop."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: List[TimedBuffEntry] = []
        self._last_casts: Dict[str, float] = {}
        self._last_any_cast_time: float = 0.0
        self._cached_sig: Optional[Tuple[str, str]] = None
        self._manual_cancel_event: Optional[threading.Event] = None
        self._manual_thread: Optional[threading.Thread] = None

    @staticmethod
    def _pre_cast_sec() -> float:
        try:
            return max(0.0, float(config.get("combat.buff_scheduler.pre_cast_sec", 2.0)))
        except (TypeError, ValueError):
            return 2.0

    @staticmethod
    def _cast_spacing_sec() -> float:
        try:
            ms = max(0.0, float(config.get("combat.buff_scheduler.cast_interval_ms", 800.0)))
            return ms / 1000.0
        except (TypeError, ValueError):
            return 0.80

    def _sync_from_config_locked(self) -> List[TimedBuffEntry]:
        active_profile = str(config.get("active_profile", "default") or "default")
        raw_list = config.get("combat.buff_scheduler.entries", [])
        if not isinstance(raw_list, list):
            raw_list = []
        try:
            serialized = json.dumps(raw_list, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            serialized = repr(raw_list)

        sig = (active_profile, serialized)
        if sig == self._cached_sig:
            return self._entries

        # Reset live cast timestamps cleanly when switching client profile
        if self._cached_sig is not None and self._cached_sig[0] != active_profile:
            self._last_casts.clear()
            self._last_any_cast_time = 0.0

        parsed: List[TimedBuffEntry] = []
        seen_ids: Set[str] = set()
        for idx, item in enumerate(raw_list):
            entry = TimedBuffEntry.from_dict(item, index=idx)
            if entry is None:
                continue
            if entry.id in seen_ids:
                entry.id = f"{entry.id}_{idx}"
            seen_ids.add(entry.id)
            parsed.append(entry)

        # Drop stale timer entries that are no longer in the active schedule
        self._last_casts = {eid: ts for eid, ts in self._last_casts.items() if eid in seen_ids}
        self._entries = parsed
        self._cached_sig = sig
        return self._entries

    def get_entries(self) -> List[TimedBuffEntry]:
        """Return copies of current profile's scheduled buff entries."""
        with self._lock:
            entries = self._sync_from_config_locked()
            return [TimedBuffEntry(**e.to_dict()) for e in entries]

    def save_entries(self, entries: List[TimedBuffEntry]) -> List[TimedBuffEntry]:
        """Persist scheduled buff entries under the active profile and update cache."""
        with self._lock:
            payload = [e.to_dict() for e in entries]
            config.save_user_override("combat.buff_scheduler.entries", payload)
            self._cached_sig = None
            synced = self._sync_from_config_locked()
            return [TimedBuffEntry(**e.to_dict()) for e in synced]

    def cancel_manual_trigger(self) -> None:
        """Cancel any in-flight staggered manual buff trigger sequence."""
        with self._lock:
            if self._manual_cancel_event is not None:
                self._manual_cancel_event.set()
                self._manual_cancel_event = None
            self._manual_thread = None

    def reset_timers(self) -> None:
        """Clear all buff cast timestamps so due buffs re-trigger immediately on next tick."""
        self.cancel_manual_trigger()
        with self._lock:
            self._last_casts.clear()
            self._last_any_cast_time = 0.0

    def get_managed_keys_and_hotkeys(self) -> Tuple[Set[str], Set[str]]:
        """
        Return `(preset_keys, enabled_hotkeys)` owned by planner entries so
        `CommandBook.buffs` never double-casts planner-managed buffs.
        """
        with self._lock:
            entries = self._sync_from_config_locked()
            preset_keys: Set[str] = set()
            hotkeys: Set[str] = set()
            for entry in entries:
                if entry.preset_key:
                    preset_keys.add(entry.preset_key.strip().lower())
                if entry.enabled and entry.hotkey:
                    hotkeys.add(normalize_buff_hotkey(entry.hotkey))
            return preset_keys, hotkeys

    def _sync_command_book_timestamp(
        self,
        command_book: Optional[Any],
        entry: TimedBuffEntry,
        cast_time: float,
    ) -> None:
        if command_book is None or not entry.preset_key:
            return
        buffs_cmd = getattr(command_book, "buffs", None)
        last_casts = getattr(buffs_cmd, "last_casts", None)
        if isinstance(last_casts, dict):
            last_casts[entry.preset_key] = cast_time

    def tick(
        self,
        input_ctrl: Optional[BaseInput],
        command_book: Optional[Any] = None,
        now: Optional[float] = None,
        on_before_cast: Optional[Callable[[TimedBuffEntry], None]] = None,
    ) -> List[TimedBuffEntry]:
        """
        Evaluate due buffs sequentially and trigger at most one cast when inter-buff spacing
        has elapsed (unless spacing <= 0), preventing thread blocking.
        """
        cur = time.time() if now is None else float(now)
        pre_cast = self._pre_cast_sec()
        spacing = self._cast_spacing_sec()

        with self._lock:
            entries = self._sync_from_config_locked()
            if not entries or input_ctrl is None:
                return []
            if callable(getattr(input_ctrl, "is_input_blocked", None)) and input_ctrl.is_input_blocked():
                return []

            due_entries: List[TimedBuffEntry] = []
            for entry in entries:
                if not entry.enabled or not entry.hotkey:
                    continue
                interval = effective_recast_interval(entry.duration_sec, entry.cooldown_sec, pre_cast)
                if interval <= 0.0:
                    continue
                last = self._last_casts.get(entry.id, 0.0)
                if last <= 0.0 or (cur - last) >= interval:
                    due_entries.append(entry)

            if not due_entries:
                return []

            cast_done: List[TimedBuffEntry] = []
            for entry in due_entries:
                if spacing > 0.0 and self._last_any_cast_time > 0.0 and (cur - self._last_any_cast_time) < spacing:
                    break
                if on_before_cast is not None:
                    on_before_cast(entry)
                input_ctrl.press(entry.hotkey)
                cast_ts = time.time() if now is None else cur
                self._last_casts[entry.id] = cast_ts
                self._last_any_cast_time = cast_ts
                self._sync_command_book_timestamp(command_book, entry, cast_ts)
                logger.info(
                    f"[TimedBuff] Cast '{entry.name}' [{entry.hotkey}] "
                    f"(dur={entry.duration_sec:.1f}s, cd={entry.cooldown_sec:.1f}s)."
                )
                cast_done.append(TimedBuffEntry(**entry.to_dict()))
                if spacing > 0.0:
                    # Wait cleanly on future ticks for any remaining queued buffs
                    break

            return cast_done

    def _cast_entry_locked(
        self,
        entry: TimedBuffEntry,
        input_ctrl: BaseInput,
        command_book: Optional[Any],
        cast_ts: float,
    ) -> TimedBuffEntry:
        """Emit key press for `entry` and update scheduler + command book cast timestamps."""
        input_ctrl.press(entry.hotkey)
        self._last_casts[entry.id] = cast_ts
        self._last_any_cast_time = cast_ts
        self._sync_command_book_timestamp(command_book, entry, cast_ts)
        return TimedBuffEntry(**entry.to_dict())

    def cast_single(
        self,
        entry_id: str,
        input_ctrl: Optional[BaseInput],
        command_book: Optional[Any] = None,
        now: Optional[float] = None,
    ) -> Optional[TimedBuffEntry]:
        """Manually test-cast a specific buff entry by ID and record its timer."""
        cur = time.time() if now is None else float(now)
        with self._lock:
            entries = self._sync_from_config_locked()
            target = next((e for e in entries if e.id == entry_id), None)
            if target is None or not target.hotkey or input_ctrl is None:
                return None
            casted = self._cast_entry_locked(target, input_ctrl, command_book, cur)
            logger.info(f"[TimedBuff] Manual test cast '{target.name}' [{target.hotkey}].")
            return casted

    def trigger_enabled_buffs(
        self,
        input_ctrl: Optional[BaseInput],
        command_book: Optional[Any] = None,
        on_cast: Optional[Callable[[TimedBuffEntry], None]] = None,
    ) -> List[TimedBuffEntry]:
        """
        Immediately cast the first enabled buff with a valid hotkey, then stagger any
        remaining enabled buffs in a background thread using `cast_interval_ms`.
        """
        self.cancel_manual_trigger()
        if input_ctrl is None:
            return []

        spacing = self._cast_spacing_sec()
        with self._lock:
            entries = self._sync_from_config_locked()
            targets = [TimedBuffEntry(**e.to_dict()) for e in entries if e.enabled and e.hotkey]
            if not targets:
                return []

            now = time.time()
            first = self._cast_entry_locked(targets[0], input_ctrl, command_book, now)
            logger.info(f"[TimedBuff] Triggered enabled buffs ({len(targets)}): first '{first.name}' [{first.hotkey}].")
            if on_cast is not None:
                try:
                    on_cast(first)
                except Exception:
                    pass

            if len(targets) == 1 or spacing <= 0.0:
                for extra in targets[1:]:
                    cast_ts = time.time()
                    casted = self._cast_entry_locked(extra, input_ctrl, command_book, cast_ts)
                    logger.info(f"[TimedBuff] Triggered queued buff '{casted.name}' [{casted.hotkey}].")
                    if on_cast is not None:
                        try:
                            on_cast(casted)
                        except Exception:
                            pass
                return targets

            cancel_evt = threading.Event()
            self._manual_cancel_event = cancel_evt
            remaining = targets[1:]

            def _worker() -> None:
                for next_entry in remaining:
                    if cancel_evt.wait(spacing):
                        return
                    with self._lock:
                        if cancel_evt.is_set():
                            return
                        latest_entries = self._sync_from_config_locked()
                        live = next(
                            (e for e in latest_entries if e.id == next_entry.id and e.enabled and e.hotkey),
                            None,
                        )
                        if live is None:
                            continue
                        casted = self._cast_entry_locked(live, input_ctrl, command_book, time.time())
                    logger.info(f"[TimedBuff] Stagger-triggered buff '{casted.name}' [{casted.hotkey}].")
                    if on_cast is not None:
                        try:
                            on_cast(casted)
                        except Exception:
                            pass

            t = threading.Thread(target=_worker, name="MSAP-BuffTriggerStagger", daemon=True)
            self._manual_thread = t
            t.start()
            return targets

    def get_entry_status(self, entry: TimedBuffEntry, now: Optional[float] = None) -> Dict[str, Any]:
        """Compute display status and countdown timers for a schedule row."""
        cur = time.time() if now is None else float(now)
        pre_cast = self._pre_cast_sec()
        interval = effective_recast_interval(entry.duration_sec, entry.cooldown_sec, pre_cast)

        with self._lock:
            last = self._last_casts.get(entry.id, 0.0)

        if not entry.enabled:
            return {"state": "disabled", "remaining_sec": 0.0, "recast_in_sec": 0.0, "interval_sec": interval}
        if not entry.hotkey:
            return {"state": "no_hotkey", "remaining_sec": 0.0, "recast_in_sec": 0.0, "interval_sec": interval}
        if interval <= 0.0:
            return {"state": "no_interval", "remaining_sec": 0.0, "recast_in_sec": 0.0, "interval_sec": 0.0}
        if last <= 0.0:
            return {"state": "ready", "remaining_sec": 0.0, "recast_in_sec": 0.0, "interval_sec": interval}

        elapsed = max(0.0, cur - last)
        if elapsed >= interval:
            return {"state": "ready", "remaining_sec": 0.0, "recast_in_sec": 0.0, "interval_sec": interval}

        recast_in = max(0.0, interval - elapsed)
        if entry.duration_sec > 0.0:
            dur_left = max(0.0, entry.duration_sec - elapsed)
            return {
                "state": "active",
                "remaining_sec": dur_left,
                "recast_in_sec": recast_in,
                "interval_sec": interval,
            }

        return {
            "state": "cooldown",
            "remaining_sec": recast_in,
            "recast_in_sec": recast_in,
            "interval_sec": interval,
        }

    def get_extra_active_bonuses(
        self,
        exclude_preset_keys: Optional[Set[str]] = None,
        now: Optional[float] = None,
    ) -> Tuple[float, float, List[str]]:
        """
        Return `(speed_bonus, jump_bonus, active_names)` from scheduled entries whose stat bonus
        is not already summed by `CommandBook.get_active_stat_bonuses()`.
        """
        cur = time.time() if now is None else float(now)
        excluded = {str(k).strip().lower() for k in (exclude_preset_keys or set())}
        speed_total = 0.0
        jump_total = 0.0
        active_names: List[str] = []

        with self._lock:
            entries = self._sync_from_config_locked()
            for entry in entries:
                if not entry.enabled:
                    continue
                if entry.preset_key and entry.preset_key.strip().lower() in excluded:
                    continue
                if entry.speed_bonus == 0.0 and entry.jump_bonus == 0.0:
                    continue
                last = self._last_casts.get(entry.id, 0.0)
                dur_window = max(1.0, float(entry.duration_sec or 0.0))
                if last > 0.0 and (cur - last) < dur_window:
                    speed_total += float(entry.speed_bonus)
                    jump_total += float(entry.jump_bonus)
                    active_names.append(entry.name)

        return speed_total, jump_total, active_names

    def import_job_presets(
        self,
        command_book: Optional[Any],
        label_resolver: Optional[Callable[[str], str]] = None,
    ) -> Tuple[int, int]:
        """
        Import declarative `BuffSpec` presets from `command_book` into the active profile's
        schedule without duplicating existing presets. Returns `(added_count, updated_count)`.
        """
        specs = list(getattr(command_book, "buff_specs", []) or []) if command_book is not None else []
        if not specs:
            return 0, 0

        with self._lock:
            entries = [TimedBuffEntry(**e.to_dict()) for e in self._sync_from_config_locked()]
            by_preset = {e.preset_key.strip().lower(): e for e in entries if e.preset_key}
            existing_ids = {e.id for e in entries}

            added = 0
            updated = 0
            for spec in specs:
                spec_key = str(spec.key).strip()
                norm_key = spec_key.lower()
                resolved_key = normalize_buff_hotkey(config.get(spec.keybinding_path, spec.fallback_key))
                display_name = (
                    label_resolver(spec.label_i18n)
                    if label_resolver is not None and spec.label_i18n
                    else spec_key
                )

                existing = by_preset.get(norm_key)
                if existing is not None:
                    changed = False
                    if not existing.hotkey and resolved_key:
                        existing.hotkey = resolved_key
                        changed = True
                    if existing.speed_bonus != float(spec.speed_bonus):
                        existing.speed_bonus = float(spec.speed_bonus)
                        changed = True
                    if existing.jump_bonus != float(spec.jump_bonus):
                        existing.jump_bonus = float(spec.jump_bonus)
                        changed = True
                    if changed:
                        updated += 1
                    continue

                base_id = f"preset_{spec_key}"
                entry_id = base_id
                suffix = 2
                while entry_id in existing_ids:
                    entry_id = f"{base_id}_{suffix}"
                    suffix += 1
                existing_ids.add(entry_id)

                new_entry = TimedBuffEntry(
                    id=entry_id,
                    name=display_name or spec_key,
                    duration_sec=max(0.0, float(spec.duration_seconds)),
                    cooldown_sec=0.0,
                    hotkey=resolved_key,
                    enabled=True,
                    preset_key=spec_key,
                    speed_bonus=float(spec.speed_bonus),
                    jump_bonus=float(spec.jump_bonus),
                )
                entries.append(new_entry)
                by_preset[norm_key] = new_entry
                added += 1

            if added > 0 or updated > 0:
                self.save_entries(entries)

            return added, updated
