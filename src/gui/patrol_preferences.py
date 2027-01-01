"""Persistent user preferences for PatrolPanel with profile/layout/character isolation."""
from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

from src.core.paths import get_runtime_root
from src.gui.qt_compat import QTimer

logger = logging.getLogger("MSAP.PatrolPreferences")

PREFERENCES_VERSION = 1
DEFAULT_DEBOUNCE_MS = 400

_PROFILE_LAYOUTS: dict[str, tuple[str, str]] = {
    "mscw": ("mscw", "classic"),
    "mscw_classic": ("mscw", "classic"),
    "mscw_modern": ("mscw", "modern"),
    "classic_cn": ("classic_cn", "classic"),
}


def default_preferences_path() -> Path:
    """Return the runtime-root JSON path for patrol GUI preferences."""
    return Path(get_runtime_root()) / "config" / "patrol_preferences.json"


def resolve_profile_layout(profile: str, layout: str | None = None) -> tuple[str, str]:
    """Map a panel profile name to ``(client, layout)`` isolation keys.

    ``mscw_classic`` and ``mscw_modern`` share game client ``"mscw"`` while keeping
    keyboard-layout-specific bindings isolated under ``"classic"`` and ``"modern"``.
    """
    prof = profile.strip() if isinstance(profile, str) and profile.strip() else "default"
    client, default_layout = _PROFILE_LAYOUTS.get(prof, (prof, "default"))
    chosen_layout = layout.strip() if isinstance(layout, str) and layout.strip() else default_layout
    return client, chosen_layout


def _character_key(client: str, job_id: str, character: str) -> str:
    return f"{client}:{job_id}:{character}"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {token}")


def _empty_store() -> dict[str, Any]:
    return {
        "version": PREFERENCES_VERSION,
        "common": {},
        "clients": {},
        "characters": {},
    }


def _load_store(path: Path) -> tuple[dict[str, Any], list[str], bool]:
    """Read preferences JSON safely; returns ``(store, warnings, ok)``."""
    if not path.exists():
        return _empty_store(), [], False
    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("Failed to load patrol preferences from %s: %s", path, exc)
        return _empty_store(), [f"Failed to read preferences file: {exc}"], False

    if not isinstance(parsed, dict):
        logger.warning("Ignoring corrupted patrol preferences root in %s (expected object)", path)
        return _empty_store(), ["Corrupted preferences root: expected JSON object"], False

    version = parsed.get("version")
    if version is not None and (type(version) is not int or version != PREFERENCES_VERSION):
        logger.warning("Ignoring incompatible patrol preferences version %r in %s", version, path)
        return _empty_store(), [f"Incompatible preferences version: {version!r}"], False

    warnings: list[str] = []
    store = _empty_store()
    for section in ("common", "clients", "characters"):
        raw_sec = parsed.get(section)
        if raw_sec is None:
            continue
        if isinstance(raw_sec, dict):
            store[section] = raw_sec
        else:
            warnings.append(f"Ignored invalid {section!r} section (expected object)")
    return store, warnings, True


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _sanitize_common(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    allowed = ("record_mode", "timer_enabled", "seconds", "include_candidates", "skip_aligned_turn")
    return {k: raw[k] for k in allowed if k in raw}


def _sanitize_client(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    allowed = ("mode", "predict_attacks", "one_shot")
    return {k: raw[k] for k in allowed if k in raw}


def _sanitize_char_prefs(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in ("hp_pct", "mp_pct", "hp_stop_pct", "hp_stop_enabled", "hp_stop_action", "town_key", "pet_food_enabled"):
        if key in raw:
            out[key] = raw[key]
    if isinstance(raw.get("buffs"), Mapping):
        out["buffs"] = dict(raw["buffs"])
    if isinstance(raw.get("stationary"), Mapping):
        st = raw["stationary"]
        out["stationary"] = {k: st[k] for k in ("loot", "return", "return_priority_px") if k in st}
    if isinstance(raw.get("same"), Mapping) and "platform_atlas" in raw["same"]:
        out["same"] = {"platform_atlas": raw["same"]["platform_atlas"]}
    return out


def _sanitize_layout(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    allowed = ("logical_key", "attack_binding", "low_trigger", "high_trigger", "pet_food_key", "hp_key", "mp_key", "attack_reach")
    return {k: raw[k] for k in allowed if k in raw}


class PatrolPreferences:
    """Attach debounced auto-save, restore, flush, and reset persistence to a ``PatrolPanel``."""

    def __init__(
        self,
        panel: Any,
        *,
        path: Path | None = None,
        profile: str | None = None,
        layout: str | None = None,
        debounce_ms: int = DEFAULT_DEBOUNCE_MS,
    ) -> None:
        self.panel = panel
        self._path = Path(path) if path is not None else default_preferences_path()
        self._profile = str(profile if profile is not None else getattr(panel, "_profile", "default"))
        self._layout_override = layout
        self._debounce_ms = max(0, int(debounce_ms))
        self._applying = False
        self._dirty_common = False
        self._dirty_client = False
        self._dirty_jobs: set[str] = set()
        self._dirty_job_layouts: set[str] = set()
        self._last_warnings: list[str] = []

        self._timer = QTimer(panel)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.flush)
        self._bind_signals()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def profile(self) -> str:
        return self._profile

    @property
    def client(self) -> str:
        return resolve_profile_layout(self._profile, self._layout_override)[0]

    @property
    def layout(self) -> str:
        return resolve_profile_layout(self._profile, self._layout_override)[1]

    @property
    def last_warnings(self) -> list[str]:
        return list(self._last_warnings)

    def _scope(self, profile: str | None, layout: str | None) -> tuple[str, str]:
        prof = self._profile if profile is None else str(profile)
        lay = self._layout_override if layout is None else layout
        return resolve_profile_layout(prof, lay)

    def _can_record_edit(self) -> bool:
        if self._applying:
            return False
        if getattr(self.panel, "_syncing", False):
            return False
        if getattr(self.panel, "_controls_locked", False):
            return False
        spec = getattr(self.panel, "_spec", None)
        return bool(spec is not None and not spec.error and spec.jobs)

    def detach_after_import(self) -> None:
        """Retire this window's stale snapshot after an external archive import."""
        self._timer.stop()
        self._applying = True
        self._clear_dirty()

    def _schedule_flush(self) -> None:
        self._timer.start(self._debounce_ms)

    def _mark_common(self, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        self._dirty_common = True
        self._schedule_flush()

    def _mark_client(self, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        self._dirty_client = True
        self._schedule_flush()

    def _mark_active_job(self, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        job = self.panel._active_job()
        if job is None or job.error:
            return
        self._dirty_jobs.add(job.job)
        self._schedule_flush()

    def _mark_job(self, job_id: str, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        self._dirty_jobs.add(job_id)
        self._schedule_flush()

    def _mark_job_layout(self, job_id: str, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        self._dirty_job_layouts.add(job_id)
        self._schedule_flush()

    def _mark_pet_food_enabled(self, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        for job in self.panel._spec.jobs:
            if not job.error and job.capabilities.has_pet_food:
                self._dirty_jobs.add(job.job)
        self._schedule_flush()

    def _mark_pet_food_key(self, *_args: Any) -> None:
        if not self._can_record_edit():
            return
        for job in self.panel._spec.jobs:
            if not job.error and job.capabilities.has_pet_food:
                self._dirty_job_layouts.add(job.job)
        self._schedule_flush()

    def _bind_signals(self) -> None:
        p = self.panel
        def potion_key_changed(*_):
            if job := p._active_job():
                self._mark_job_layout(job.job)

        p.hk_hp.hotkey_changed.connect(potion_key_changed)
        p.hk_mp.hotkey_changed.connect(potion_key_changed)
        p.health_pause.changed.connect(self._mark_active_job)
        p.spin_hp.valueChanged.connect(self._mark_active_job)
        p.spin_mp.valueChanged.connect(self._mark_active_job)
        p.cb_timer.toggled.connect(self._mark_common)
        p.spin_seconds.valueChanged.connect(self._mark_common)
        p.combo_record.currentIndexChanged.connect(self._mark_common)
        p.cb_candidates.toggled.connect(self._mark_common)
        p.cb_skip_turn.toggled.connect(self._mark_common)

        p.cb_predict.toggled.connect(self._mark_client)
        p.cb_one_shot.toggled.connect(self._mark_client)
        p.env_tabs.currentChanged.connect(self._mark_client)

        p.cb_pet_food.toggled.connect(self._mark_pet_food_enabled)
        p.hk_pet_food.hotkey_changed.connect(self._mark_pet_food_key)
        p.btn_pet_food_reset.clicked.connect(self._mark_pet_food_key)

        for job_id, jw in p._job_widgets.items():
            jw.hk_attack.hotkey_changed.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            jw.btn_attack_reset.clicked.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            if jw.cb_jump_basic is not None:
                jw.cb_jump_basic.toggled.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            if jw.hk_low_trigger is not None:
                jw.hk_low_trigger.hotkey_changed.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            if jw.btn_low_reset is not None:
                jw.btn_low_reset.clicked.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            if jw.hk_high_trigger is not None:
                jw.hk_high_trigger.hotkey_changed.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            if jw.btn_high_reset is not None:
                jw.btn_high_reset.clicked.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            jw.spin_reach.valueChanged.connect(lambda *_a, j=job_id: self._mark_job_layout(j))
            for cb in jw.buff_checks.values():
                cb.toggled.connect(lambda *_a, j=job_id: self._mark_job(j))

        st_w = p._env_widgets.get("stationary")
        if st_w is not None:
            if st_w.cb_loot is not None:
                st_w.cb_loot.toggled.connect(self._mark_active_job)
            if st_w.cb_return is not None:
                st_w.cb_return.toggled.connect(self._mark_active_job)
            if st_w.spin_return_priority is not None:
                st_w.spin_return_priority.valueChanged.connect(self._mark_active_job)
        p.atlas_changed.connect(self._mark_active_job)

    def _clear_dirty(self) -> None:
        self._dirty_common = False
        self._dirty_client = False
        self._dirty_jobs.clear()
        self._dirty_job_layouts.clear()

    def _has_dirty(self) -> bool:
        return bool(
            self._dirty_common
            or self._dirty_client
            or self._dirty_jobs
            or self._dirty_job_layouts
        )

    def restore(self, *, profile: str | None = None, layout: str | None = None) -> bool:
        """Load and apply saved preferences for the given or panel-bound profile/layout."""
        self._timer.stop()
        store, warnings, ok = _load_store(self._path)
        self._last_warnings = list(warnings)
        if not ok:
            return False

        client, chosen_layout = self._scope(profile, layout)
        payload: dict[str, Any] = {
            "common": _sanitize_common(store["common"]),
            "client": _sanitize_client(store["clients"].get(client)),
            "jobs": {},
        }
        spec = getattr(self.panel, "_spec", None)
        if spec is not None and not spec.error:
            for job in spec.jobs:
                if job.error:
                    continue
                ck = _character_key(client, job.job, job.character)
                raw_char = store["characters"].get(ck)
                if not isinstance(raw_char, Mapping):
                    continue
                job_entry: dict[str, Any] = {"prefs": _sanitize_char_prefs(raw_char)}
                raw_layouts = raw_char.get("layouts")
                if isinstance(raw_layouts, Mapping) and chosen_layout in raw_layouts:
                    job_entry["layout"] = _sanitize_layout(raw_layouts.get(chosen_layout))
                payload["jobs"][job.job] = job_entry

        self._applying = True
        try:
            import_warnings = self.panel.import_preferences(payload)
        finally:
            self._applying = False
        self._last_warnings.extend(import_warnings)
        for msg in import_warnings:
            logger.warning("PatrolPreferences restore warning: %s", msg)
        self._clear_dirty()
        return True

    def change_layout(self, layout):
        self._layout_override = layout
        self.restore()

    def import_classic_legacy(self, controls):
        """Migrate pre-shared CN choices once without replacing existing common values."""
        store, _, valid = _load_store(self._path)
        if (not valid and self._path.exists()) or self.client in store["clients"] or self.client != "classic_cn":
            return
        self._applying = True
        try:
            if not controls.load_preferences(keep_common=bool(store["common"])):
                return
            snapshot = self.panel.export_preferences()
            jobs = set(snapshot["jobs"])
            self._merge_and_write(snapshot, client=self.client, chosen_layout=self.layout,
                                  write_common=not store["common"], write_client=True,
                                  write_jobs=jobs, write_job_layouts=jobs)
        finally:
            self._applying = False

    def _merge_and_write(
        self,
        snapshot: Mapping[str, Any],
        *,
        client: str,
        chosen_layout: str,
        write_common: bool,
        write_client: bool,
        write_jobs: set[str],
        write_job_layouts: set[str],
    ) -> bool:
        store, load_warnings, _ok = _load_store(self._path)
        self._last_warnings = list(load_warnings)
        store["version"] = PREFERENCES_VERSION

        if write_common and isinstance(snapshot.get("common"), Mapping):
            store["common"] = _sanitize_common(snapshot["common"])

        if write_client and isinstance(snapshot.get("client"), Mapping):
            store["clients"][client] = _sanitize_client(snapshot["client"])

        snap_jobs = snapshot.get("jobs")
        if isinstance(snap_jobs, Mapping):
            target_jobs = write_jobs | write_job_layouts
            for job_id in sorted(target_jobs):
                entry = snap_jobs.get(job_id)
                if not isinstance(entry, Mapping):
                    continue
                character = entry.get("character")
                if not isinstance(character, str) or not character:
                    continue
                ck = _character_key(client, job_id, character)
                existing_char = store["characters"].get(ck)
                char_doc: dict[str, Any] = (
                    _sanitize_char_prefs(existing_char) if isinstance(existing_char, Mapping) else {}
                )
                existing_layouts = existing_char.get("layouts") if isinstance(existing_char, Mapping) else None
                layouts_doc: dict[str, Any] = {}
                if isinstance(existing_layouts, Mapping):
                    for lay_name, lay_val in existing_layouts.items():
                        if isinstance(lay_name, str) and isinstance(lay_val, Mapping):
                            layouts_doc[lay_name] = _sanitize_layout(lay_val)

                if job_id in write_jobs and isinstance(entry.get("prefs"), Mapping):
                    char_doc.update(_sanitize_char_prefs(entry["prefs"]))
                if job_id in write_job_layouts and isinstance(entry.get("layout"), Mapping):
                    layouts_doc[chosen_layout] = _sanitize_layout(entry["layout"])

                if layouts_doc:
                    char_doc["layouts"] = layouts_doc
                store["characters"][ck] = char_doc

        try:
            _atomic_write_json(self._path, store)
        except OSError as exc:
            msg = f"Failed to write preferences to {self._path}: {exc}"
            logger.warning("%s", msg)
            self._last_warnings.append(msg)
            return False
        return True

    def flush(self, *, profile: str | None = None, layout: str | None = None) -> bool:
        """Immediately persist any pending edits without touching auth, identity, or global config."""
        self._timer.stop()
        if not self._has_dirty():
            return True
        snapshot = self.panel.export_preferences()
        snap_jobs = snapshot.get("jobs")
        if not isinstance(snap_jobs, Mapping) or not snap_jobs:
            self._clear_dirty()
            return True

        client, chosen_layout = self._scope(profile, layout)
        ok = self._merge_and_write(
            snapshot,
            client=client,
            chosen_layout=chosen_layout,
            write_common=self._dirty_common,
            write_client=self._dirty_client,
            write_jobs=set(self._dirty_jobs),
            write_job_layouts=set(self._dirty_job_layouts),
        )
        if ok:
            self._clear_dirty()
        return ok

    def reset(self, *, profile: str | None = None, layout: str | None = None) -> bool:
        """Reset panel preferences to defaults and persist them for the active profile/layout."""
        self._timer.stop()
        if getattr(self.panel, "_session_locked", False):
            self._last_warnings = ["Cannot reset preferences while session is locked"]
            return False
        self._applying = True
        try:
            self.panel.reset_preferences()
        finally:
            self._applying = False

        snapshot = self.panel.export_preferences()
        snap_jobs = snapshot.get("jobs")
        if not isinstance(snap_jobs, Mapping) or not snap_jobs:
            self._clear_dirty()
            return False

        client, chosen_layout = self._scope(profile, layout)
        all_jobs = set(snap_jobs.keys())
        ok = self._merge_and_write(
            snapshot,
            client=client,
            chosen_layout=chosen_layout,
            write_common=True,
            write_client=True,
            write_jobs=all_jobs,
            write_job_layouts=all_jobs,
        )
        if ok:
            self._clear_dirty()
        return ok
