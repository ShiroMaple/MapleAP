"""CN single-platform patrol controls, isolated from MSCW calibration and YAML overrides."""
from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from src.core.config import config
from src.core.i18n import tr
from src.core.keys import normalize_binding_key
from src.core.paths import get_runtime_root
from src.gui.hotkey_button import HotkeyButton, format_hotkey_badge
from src.gui.qt_compat import Qt, QtCore, QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX, make_ui_font
from tools import patrol_platform

logger = logging.getLogger("MSAP.ClassicPanel")

PREFS_VERSION = 1
COMBAT_MODES = ("target", "walk", "timed")
_DEFAULT_COMBAT_MODE = "target"
_PRESET_5M_SEC = 300
_PRESET_30M_SEC = 1800

_ALLOWED_PREF_KEYS = (
    "combat_mode",
    "attack_key",
    "range_px",
    "include_candidates",
    "hp_enabled",
    "hp_key",
    "hp_pct",
    "mp_enabled",
    "mp_key",
    "mp_pct",
    "seconds",
    "record",
)

_ACTION_KEYS = (
    "attack",
    "potion_hp",
    "potion_mp",
    "face_left",
    "face_right",
    "left",
    "right",
    "wait",
    "stop",
    "wait_ocr",
    "attack_cooldown",
)

_REASON_KEYS = (
    "target_attack",
    "target_face",
    "approach",
    "attack_cooldown",
    "no_target",
    "player_missing",
    "restore_hp",
    "restore_mp",
    "timed_attack",
    "saved",
    "completed",
    "deadline",
    "cancelled",
    "marker_missing",
    "outside_left",
    "outside_right",
    "map_changed",
    "stuck",
    "height_mismatch",
    "health",
    "focus",
    "human_required",
    "stale_frame",
    "return_inner_left",
    "return_inner_right",
    "turn_left",
    "turn_right",
    "patrol_left",
    "patrol_right",
    "hotkey",
    "global_stop",
    "interlock",
    "window_identity",
    "capture",
    "clock",
    "invalid_frame",
    "invalid_action",
    "input_error",
    "guard_error",
    "closed",
    "paused",
    "patrol_disabled",
    "bounds_missing",
    "bounds_invalid",
    "title_missing",
    "sample_invalid",
    "invalid_time",
    "time_went_backwards",
)


def _label(message_id: str, **kwargs: Any) -> str:
    full = "patrol_ui." + message_id
    text = str(tr(full, **kwargs))
    return message_id if text == full else text


def default_classic_prefs_path() -> Path:
    """Return the standalone local JSON path for CN panel preferences."""
    return Path(get_runtime_root()) / "config" / "classic_preferences.json"


def _as_positive_int(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0
    val = float(raw)
    if not math.isfinite(val) or val <= 0:
        return 0
    return int(val)


def _as_pct_int(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0
    val = float(raw)
    if not math.isfinite(val) or val <= 0 or val >= 100:
        return 0
    return max(1, min(99, int(round(val))))


def _as_opt_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _as_key_str(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        return normalize_binding_key(raw.strip(), "classic_key")
    except ValueError:
        return ""


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {token}")


def _load_prefs_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("Failed to load classic preferences from %s: %s", path, exc)
        return {}
    if not isinstance(parsed, dict):
        return {}
    version = parsed.get("version")
    if version is not None and (type(version) is not int or version != PREFS_VERSION):
        return {}
    return {k: parsed[k] for k in _ALLOWED_PREF_KEYS if k in parsed}


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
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


def _format_elapsed(seconds: Any) -> str:
    val = _as_opt_float(seconds)
    if val is None or val < 0:
        return "00:00:00"
    total = int(val)
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def _action_text(raw: Any) -> tuple[str, bool]:
    """Return ``(localized_label, is_dry)`` for a live or ``dry_`` prefixed action code."""
    if not isinstance(raw, str) or not raw:
        return "", False
    is_dry = raw.startswith("dry_")
    base = raw[4:] if is_dry else raw
    if base in _ACTION_KEYS:
        return _label("cn_act_" + base), is_dry
    return base, is_dry


def _reason_text(raw: Any) -> str:
    if not isinstance(raw, str) or not raw:
        return "—"
    if raw in _REASON_KEYS:
        return _label("cn_rsn_" + raw)
    return raw


def _format_target(target: Any) -> str:
    if not isinstance(target, Mapping):
        return _label("cn_no_target")
    species = str(target.get("species") or "—")
    dx = _as_opt_float(target.get("dx"))
    dy = _as_opt_float(target.get("dy"))
    score = _as_opt_float(target.get("score"))
    parts = [species]
    if dx is not None or dy is not None:
        dx_s = f"{dx:+.0f}" if dx is not None else "—"
        dy_s = f"{dy:+.0f}" if dy is not None else "—"
        parts.append(f"Δ({dx_s}, {dy_s})")
    if score is not None:
        parts.append(f"{score:.2f}")
    return " · ".join(parts)


def _format_pair(raw: Any) -> str | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    x = _as_opt_float(raw[0])
    y = _as_opt_float(raw[1])
    if x is None or y is None:
        return None
    return f"({x:.0f}, {y:.0f})"


def _key_badge(key_name: str) -> str:
    return format_hotkey_badge(key_name) if key_name else "—"


def _set_separator() -> W.QFrame:
    sep = W.QFrame()
    sep.setFrameShape(W.QFrame.Shape.VLine)
    sep.setFixedWidth(1)
    sep.setFixedHeight(20)
    sep.setStyleSheet("background:#2b3a4d; border:none;")
    return sep


class ClassicPanel(W.QFrame):
    """Compact Windows CN single-platform control panel with local-only preferences."""

    def __init__(self, host, *, prefs_path: Path | None = None):
        super().__init__(host)
        self.host = host
        profile = config.profile_data(host.profile)
        self.profile_data = profile
        self.labels = profile["vision"]["player_identity"]["job_labels"]
        self.english = profile["vision"]["player_identity"]["english_labels"]
        self.keys = profile["classic_controls"]
        self._toggle_key = profile["desktop_hotkeys"]["toggle"].upper()
        self.combat_cfg = profile.get("classic_combat") if isinstance(profile.get("classic_combat"), dict) else {}
        self.supply_cfg = profile.get("classic_supply") if isinstance(profile.get("classic_supply"), dict) else {}
        self.patrol_cfg = profile.get("classic_patrol") if isinstance(profile.get("classic_patrol"), dict) else {}

        self._max_range_px = _as_positive_int(self.combat_cfg.get("max_range_px"))
        self._max_duration_sec = _as_positive_int(self.patrol_cfg.get("max_duration_sec"))
        self._attack_default = _as_key_str((self.keys.get("keybindings") or {}).get("attack"))
        self._hp_key_default = _as_key_str(self.supply_cfg.get("hp_key"))
        self._mp_key_default = _as_key_str(self.supply_cfg.get("mp_key"))
        self._hp_pct_default = _as_pct_int(self.supply_cfg.get("hp_pct"))
        self._mp_pct_default = _as_pct_int(self.supply_cfg.get("mp_pct"))
        health_cfg = self.keys.get("health") if isinstance(self.keys.get("health"), dict) else {}
        self._hp_stop_pct = _as_opt_float(health_cfg.get("hp_stop_pct"))
        self._mp_stop_pct = _as_opt_float(health_cfg.get("mp_stop_pct"))

        self._prefs_enabled = prefs_path is not None or bool(getattr(host, "_remember", False))
        self._prefs_path = Path(prefs_path) if prefs_path is not None else default_classic_prefs_path()
        self._loading_prefs = False
        self.message = ""
        self.row: dict[str, Any] | None = None
        self.mode = ""

        self.setObjectName("cnPatrol")
        px = MIN_UI_FONT_PX
        self.setStyleSheet(
            f"QFrame#cnPatrol {{background:#141d28; border:1px solid #304057; border-radius:7px;}}"
            f"QFrame#cnPatrol QLabel {{color:#cbd5e1; font-size:{px}px;}}"
            f"QFrame#cnPatrol QCheckBox {{color:#dbe7f5; font-size:{px}px; spacing:5px;}}"
            f"QFrame#cnPatrol QComboBox, QFrame#cnPatrol QSpinBox {{"
            f"background:#101722; color:#e6eef8; border:1px solid #334358; border-radius:4px; "
            f"font-size:{px}px; padding:2px 6px;}}"
            f"QFrame#cnPatrol QComboBox:disabled, QFrame#cnPatrol QSpinBox:disabled {{"
            f"color:#6f7f94; background:#141b25; border-color:#263242;}}"
            f"QFrame#cnPatrol QPushButton#durPreset {{background:#1b2533; color:#cbd5e1; "
            f"border:1px solid #314155; border-radius:4px; font-size:{px}px; padding:2px 8px;}}"
            f"QFrame#cnPatrol QPushButton#durPreset:hover {{border-color:#5fa8d3; color:#f1f5f9;}}"
            f"QFrame#cnPatrol QPushButton#durPreset:disabled {{color:#64748b; border-color:#253040;}}"
            f"QPushButton#executeClassic:enabled {{background:#2dd4bf; color:#09242a; "
            f"font-size:13px; font-weight:600;}}"
        )
        self.setFont(make_ui_font(pixel_size=px))
        self._build_ui()
        self._connect_signals()
        self.translate()
        if self._prefs_enabled:
            self.load_preferences()
        self._sync_control_states()

    def _build_ui(self) -> None:
        box = W.QVBoxLayout(self)
        box.setContentsMargins(14, 9, 14, 9)
        box.setSpacing(7)

        # Row 1: identity check + mutually exclusive combat mode & attack parameters.
        row1 = W.QHBoxLayout()
        row1.setSpacing(7)
        self.who = W.QLabel()
        self.who.setStyleSheet("color:#7dd3fc; font-size:14px; font-weight:600;")
        self.job = W.QComboBox()
        self.job.setMinimumHeight(28)
        self.job.setMinimumWidth(155)
        self.job.addItem("", "")
        for job, label in self.labels.items():
            self.job.addItem("  ".join(filter(None, (label, self.english.get(job)))), job)

        self.mode_label = W.QLabel()
        self.combat_mode = W.QComboBox()
        self.combat_mode.setObjectName("classicCombatMode")
        self.combat_mode.setMinimumHeight(28)
        self.combat_mode.setMinimumWidth(136)
        for mode_id in COMBAT_MODES:
            self.combat_mode.addItem("", mode_id)

        self.attack_label = W.QLabel()
        self.attack_key = HotkeyButton("classic_controls.keybindings.attack", self._attack_default)
        self.attack_key.setObjectName("classicAttackKey")
        self.attack_key.setMinimumHeight(28)

        self.range_label = W.QLabel()
        self.range_spin = W.QSpinBox()
        self.range_spin.setObjectName("classicRangePx")
        self.range_spin.setMinimumHeight(28)
        self.range_spin.setMinimumWidth(112)
        self.range_spin.setRange(0, self._max_range_px)
        self.range_spin.setSingleStep(10)
        self.range_spin.setValue(0)

        self.include_candidates = W.QCheckBox()
        self.include_candidates.setObjectName("classicIncludeCandidates")
        self.include_candidates.setChecked(False)
        self.include_candidates.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        for w in (self.who, self.job):
            row1.addWidget(w)
        row1.addWidget(_set_separator())
        for w in (
            self.mode_label,
            self.combat_mode,
            self.attack_label,
            self.attack_key,
            self.range_label,
            self.range_spin,
            self.include_candidates,
        ):
            row1.addWidget(w)
        row1.addStretch(1)
        box.addLayout(row1)

        # Row 2: independent HP/MP supply controls (both default OFF) + inline safety hint.
        row2 = W.QHBoxLayout()
        row2.setSpacing(7)
        self.supply_label = W.QLabel()
        self.supply_label.setStyleSheet(f"color:#93c5fd; font-size:{MIN_UI_FONT_PX}px; font-weight:600;")

        self.hp_enabled = W.QCheckBox()
        self.hp_enabled.setObjectName("classicHpEnabled")
        self.hp_enabled.setChecked(False)
        self.hp_enabled.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hp_key = HotkeyButton("classic_supply.hp_key", self._hp_key_default)
        self.hp_key.setObjectName("classicHpKey")
        self.hp_key.setMinimumHeight(28)
        self.hp_pct_label = W.QLabel()
        self.hp_pct = W.QSpinBox()
        self.hp_pct.setObjectName("classicHpPct")
        self.hp_pct.setMinimumHeight(28)
        self.hp_pct.setMinimumWidth(68)
        self.hp_pct.setRange(0, 99)
        self.hp_pct.setSuffix("%")
        self.hp_pct.setValue(self._hp_pct_default)

        self.mp_enabled = W.QCheckBox()
        self.mp_enabled.setObjectName("classicMpEnabled")
        self.mp_enabled.setChecked(False)
        self.mp_enabled.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mp_key = HotkeyButton("classic_supply.mp_key", self._mp_key_default)
        self.mp_key.setObjectName("classicMpKey")
        self.mp_key.setMinimumHeight(28)
        self.mp_pct_label = W.QLabel()
        self.mp_pct = W.QSpinBox()
        self.mp_pct.setObjectName("classicMpPct")
        self.mp_pct.setMinimumHeight(28)
        self.mp_pct.setMinimumWidth(68)
        self.mp_pct.setRange(0, 99)
        self.mp_pct.setSuffix("%")
        self.mp_pct.setValue(self._mp_pct_default)

        self.supply_hint = W.QLabel()
        self.supply_hint.setObjectName("classicSupplyHint")
        self.supply_hint.setWordWrap(True)

        for w in (self.supply_label, self.hp_enabled, self.hp_key, self.hp_pct_label, self.hp_pct):
            row2.addWidget(w)
        row2.addWidget(_set_separator())
        for w in (self.mp_enabled, self.mp_key, self.mp_pct_label, self.mp_pct):
            row2.addWidget(w)
        row2.addSpacing(8)
        row2.addWidget(self.supply_hint, 1)
        box.addLayout(row2)

        # Row 3: duration (0 = unlimited), quick presets, record, and action buttons.
        row3 = W.QHBoxLayout()
        row3.setSpacing(7)
        self.duration_label = W.QLabel()
        self.seconds = W.QSpinBox()
        self.seconds.setObjectName("classicSeconds")
        self.seconds.setMinimumHeight(30)
        self.seconds.setMinimumWidth(116)
        self.seconds.setRange(0, self._max_duration_sec)
        self.seconds.setSingleStep(60)
        self.seconds.setValue(0)

        self.btn_dur_unlimited = W.QPushButton()
        self.btn_dur_5m = W.QPushButton()
        self.btn_dur_30m = W.QPushButton()
        for btn in (self.btn_dur_unlimited, self.btn_dur_5m, self.btn_dur_30m):
            btn.setObjectName("durPreset")
            btn.setMinimumHeight(28)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.record = W.QCheckBox()
        self.record.setObjectName("classicRecord")
        self.record.setChecked(False)
        self.record.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.edit = W.QPushButton()
        self.dry = W.QPushButton()
        self.run = W.QPushButton()
        self.run.setObjectName("executeClassic")
        for btn in (self.edit, self.dry, self.run):
            btn.setMinimumHeight(30)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        for w in (
            self.duration_label,
            self.seconds,
            self.btn_dur_unlimited,
            self.btn_dur_5m,
            self.btn_dur_30m,
            self.record,
        ):
            row3.addWidget(w)
        row3.addStretch(1)
        for btn in (self.edit, self.dry, self.run):
            row3.addWidget(btn)
        box.addLayout(row3)

        # Row 4: concise status and safety line.
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color:#bdc9d9; font-size:{MIN_UI_FONT_PX}px;")
        box.addWidget(self.status)

    def _connect_signals(self) -> None:
        self.combat_mode.currentIndexChanged.connect(self._on_option_changed)
        self.attack_key.hotkey_changed.connect(self._on_option_changed)
        self.range_spin.valueChanged.connect(self._on_option_changed)
        self.include_candidates.toggled.connect(self._on_option_changed)
        self.hp_enabled.toggled.connect(self._on_option_changed)
        self.hp_key.hotkey_changed.connect(self._on_option_changed)
        self.hp_pct.valueChanged.connect(self._on_option_changed)
        self.mp_enabled.toggled.connect(self._on_option_changed)
        self.mp_key.hotkey_changed.connect(self._on_option_changed)
        self.mp_pct.valueChanged.connect(self._on_option_changed)
        self.seconds.valueChanged.connect(self._on_option_changed)
        self.record.toggled.connect(self._on_option_changed)

        self.btn_dur_unlimited.clicked.connect(lambda: self.seconds.setValue(0))
        self.btn_dur_5m.clicked.connect(lambda: self._set_preset_seconds(_PRESET_5M_SEC))
        self.btn_dur_30m.clicked.connect(lambda: self._set_preset_seconds(_PRESET_30M_SEC))
        self.edit.clicked.connect(lambda: self.start("edit"))
        self.dry.clicked.connect(lambda: self.start("read-only"))
        self.run.clicked.connect(lambda: self.start("execute"))

    def _set_preset_seconds(self, value: int) -> None:
        if self._max_duration_sec >= value:
            self.seconds.setValue(value)

    def current_combat_mode(self) -> str:
        mode = self.combat_mode.currentData()
        return mode if mode in COMBAT_MODES else _DEFAULT_COMBAT_MODE

    def _on_option_changed(self, *_args: Any) -> None:
        if self._loading_prefs:
            return
        self._sync_control_states()
        if self._prefs_enabled:
            self.save_preferences()

    def _sync_control_states(self) -> None:
        mode = self.current_combat_mode()
        is_target = mode == "target"
        uses_attack = mode in ("target", "timed")
        self.attack_key.setEnabled(uses_attack)
        self.range_spin.setEnabled(is_target and self._max_range_px > 0)
        self.include_candidates.setEnabled(is_target)

        hp_on = self.hp_enabled.isChecked()
        mp_on = self.mp_enabled.isChecked()
        self.hp_key.setEnabled(hp_on)
        self.hp_pct.setEnabled(hp_on)
        self.mp_key.setEnabled(mp_on)
        self.mp_pct.setEnabled(mp_on)

        self.seconds.setEnabled(self._max_duration_sec > 0)
        self.btn_dur_unlimited.setEnabled(True)
        self.btn_dur_5m.setEnabled(self._max_duration_sec >= _PRESET_5M_SEC)
        self.btn_dur_30m.setEnabled(self._max_duration_sec >= _PRESET_30M_SEC)

        warning = self._supply_warning_text()
        if warning:
            self.supply_hint.setText(warning)
            self.supply_hint.setStyleSheet(f"color:#fbbf24; font-size:{MIN_UI_FONT_PX}px;")
        else:
            info = (
                _label("cn_supply_hint", stop=f"{self._hp_stop_pct:g}")
                if self._hp_stop_pct is not None
                else _label("cn_supply_hint_generic")
            )
            self.supply_hint.setText(info)
            self.supply_hint.setStyleSheet(f"color:#94a3b8; font-size:{MIN_UI_FONT_PX}px;")

        self.record.setToolTip(
            _label("cn_rec_tip_unlimited")
            if self.record.isChecked() and self.seconds.value() == 0
            else _label("cn_rec_tip")
        )

    def _supply_warning_text(self) -> str:
        if self.hp_enabled.isChecked():
            if not self.hp_key.key_name:
                return _label("cn_warn_hp_key")
            if self.hp_pct.value() <= 0:
                return _label("cn_warn_hp_pct_unset")
            if self._hp_stop_pct is not None and self.hp_pct.value() <= self._hp_stop_pct:
                return _label("cn_warn_hp_stop", stop=f"{self._hp_stop_pct:g}")
        if self.mp_enabled.isChecked():
            if not self.mp_key.key_name:
                return _label("cn_warn_mp_key")
            if self.mp_pct.value() <= 0:
                return _label("cn_warn_mp_pct_unset")
            if self._mp_stop_pct is not None and self.mp_pct.value() <= self._mp_stop_pct:
                return _label("cn_warn_mp_stop", stop=f"{self._mp_stop_pct:g}")
        return ""

    def export_preferences(self) -> dict[str, Any]:
        """Export only non-private classic panel settings."""
        return {
            "version": PREFS_VERSION,
            "combat_mode": self.current_combat_mode(),
            "attack_key": self.attack_key.key_name,
            "range_px": int(self.range_spin.value()),
            "include_candidates": bool(self.include_candidates.isChecked()),
            "hp_enabled": bool(self.hp_enabled.isChecked()),
            "hp_key": self.hp_key.key_name,
            "hp_pct": int(self.hp_pct.value()),
            "mp_enabled": bool(self.mp_enabled.isChecked()),
            "mp_key": self.mp_key.key_name,
            "mp_pct": int(self.mp_pct.value()),
            "seconds": int(self.seconds.value()),
            "record": bool(self.record.isChecked()),
        }

    def save_preferences(self, path: Path | None = None) -> bool:
        """Persist current non-private settings to a standalone local JSON file."""
        target = Path(path) if path is not None else self._prefs_path
        try:
            _atomic_write_json(target, self.export_preferences())
        except OSError as exc:
            logger.warning("Failed to save classic preferences to %s: %s", target, exc)
            return False
        return True

    def load_preferences(self, path: Path | None = None) -> bool:
        """Restore non-private settings safely without ever starting patrol."""
        target = Path(path) if path is not None else self._prefs_path
        data = _load_prefs_file(target)
        if not data:
            return False
        self._loading_prefs = True
        try:
            mode = data.get("combat_mode")
            if mode in COMBAT_MODES:
                self.combat_mode.setCurrentIndex(COMBAT_MODES.index(mode))
            if "attack_key" in data:
                atk = _as_key_str(data["attack_key"])
                if atk:
                    self.attack_key.set_key_name(atk)
            if "range_px" in data and type(data["range_px"]) is int and data["range_px"] >= 0:
                clamped = min(data["range_px"], self._max_range_px) if self._max_range_px > 0 else 0
                self.range_spin.setValue(clamped)
            if isinstance(data.get("include_candidates"), bool):
                self.include_candidates.setChecked(data["include_candidates"])

            if "hp_key" in data:
                hp_k = _as_key_str(data["hp_key"])
                if hp_k:
                    self.hp_key.set_key_name(hp_k)
            if "hp_pct" in data and type(data["hp_pct"]) is int and 0 <= data["hp_pct"] <= 99:
                self.hp_pct.setValue(data["hp_pct"])
            if "mp_key" in data:
                mp_k = _as_key_str(data["mp_key"])
                if mp_k:
                    self.mp_key.set_key_name(mp_k)
            if "mp_pct" in data and type(data["mp_pct"]) is int and 0 <= data["mp_pct"] <= 99:
                self.mp_pct.setValue(data["mp_pct"])

            # Never restore supply ON when its key or threshold is missing or unsafe.
            if isinstance(data.get("hp_enabled"), bool):
                hp_valid = (
                    bool(self.hp_key.key_name)
                    and self.hp_pct.value() > 0
                    and (self._hp_stop_pct is None or self.hp_pct.value() > self._hp_stop_pct)
                )
                self.hp_enabled.setChecked(data["hp_enabled"] and hp_valid)
            if isinstance(data.get("mp_enabled"), bool):
                mp_valid = (
                    bool(self.mp_key.key_name)
                    and self.mp_pct.value() > 0
                    and (self._mp_stop_pct is None or self.mp_pct.value() > self._mp_stop_pct)
                )
                self.mp_enabled.setChecked(data["mp_enabled"] and mp_valid)

            if "seconds" in data and type(data["seconds"]) is int and data["seconds"] >= 0:
                clamped_sec = min(data["seconds"], self._max_duration_sec) if self._max_duration_sec > 0 else 0
                self.seconds.setValue(clamped_sec)
            if isinstance(data.get("record"), bool):
                self.record.setChecked(data["record"])
        finally:
            self._loading_prefs = False
        self._sync_control_states()
        return True

    def translate(self) -> None:
        self.who.setText(_label("cn_title"))
        self.job.setItemText(0, _label("cn_auto"))
        self.job.setToolTip(_label("cn_verify"))

        self.mode_label.setText(_label("cn_mode_label"))
        for idx, mode_id in enumerate(COMBAT_MODES):
            self.combat_mode.setItemText(idx, _label("cn_mode_" + mode_id))
        self.combat_mode.setToolTip(_label("cn_mode_tip"))

        self.attack_label.setText(_label("cn_attack"))
        self.attack_label.setToolTip(_label("cn_attack_tip"))
        self.attack_key.retranslate_ui()
        self.attack_key.setToolTip(_label("cn_attack_tip"))

        self.range_label.setText(_label("cn_range_label"))
        self.range_spin.setSuffix(" px")
        self.range_spin.setSpecialValueText(_label("cn_range_auto"))
        self.range_spin.setToolTip(
            _label("cn_range_tip", max_px=self._max_range_px)
            if self._max_range_px > 0
            else _label("cn_range_unavailable")
        )

        self.include_candidates.setText(_label("cn_candidates"))
        self.include_candidates.setToolTip(_label("cn_candidates_tip"))

        self.supply_label.setText(_label("cn_supply_label"))
        self.hp_enabled.setText(_label("cn_hp_enable"))
        self.hp_enabled.setToolTip(_label("cn_hp_tip"))
        self.hp_key.retranslate_ui()
        self.hp_pct_label.setText(_label("cn_pct_below"))
        self.hp_pct.setSpecialValueText(_label("cn_unset"))
        self.mp_enabled.setText(_label("cn_mp_enable"))
        self.mp_enabled.setToolTip(_label("cn_mp_tip"))
        self.mp_key.retranslate_ui()
        self.mp_pct_label.setText(_label("cn_pct_below"))
        self.mp_pct.setSpecialValueText(_label("cn_unset"))

        self.duration_label.setText(_label("cn_duration_label"))
        self.seconds.setSuffix(" " + _label("cn_sec"))
        self.seconds.setSpecialValueText(_label("cn_unlimited"))
        self.seconds.setToolTip(
            _label("cn_duration_tip", max_sec=self._max_duration_sec)
            if self._max_duration_sec > 0
            else _label("cn_duration_unavailable")
        )
        self.btn_dur_unlimited.setText(_label("cn_unlimited"))
        self.btn_dur_5m.setText(_label("cn_dur_5m"))
        self.btn_dur_30m.setText(_label("cn_dur_30m"))

        for widget, field in ((self.record, "rec"), (self.edit, "edit"), (self.dry, "dry"), (self.run, "run")):
            widget.setText(_label("cn_" + field))
        self.run.setText(f"{_label('cn_run')}  {self._toggle_key}")
        self._sync_control_states()

    def sync(self) -> None:
        h = self.host
        busy = h.transport.busy or h._scan_mode or h._deferred_args or h._locked or h._closing
        self.setEnabled(not busy)
        h.tools.setEnabled(not busy)
        h.draft_button.setEnabled(h.draft_button.isEnabled() and not busy)
        h.hud_fields["offline_open"].setEnabled(not (busy or h._monitor))

        who = h._identity
        job = who.job if who else ""
        if not who:
            h.dashboard.decision.setText(_label("cn_unread"))
            h.dashboard.detail.setText(h._read_error or _label("cn_unread_detail"))
        elif job in self.english:
            h.dashboard.detail.setText(
                h.dashboard.detail.text().split("  ·  ")[0].strip() + "  " + self.english[job]
            )
        self.job.setItemText(0, " · ".join(filter(None, (_label("cn_auto"), self.labels.get(job)))))

        native = patrol_platform.is_windows() and bool(h._entry)
        self.edit.setEnabled(native or h._offline)
        self.run.setEnabled(native and not h._offline and not h._entry.key_error)
        self.dry.setEnabled(native and not h._offline)
        self._sync_control_states()

        if h._offline:
            hint = _label("cn_offline") if native else _label("cn_win")
        elif native:
            hint = _label("cn_native", toggle=self._toggle_key)
        else:
            hint = _label("cn_win")
        self.status.setText(self.message or hint)

        note = _label("cn_safe") if native else _label("hud_read")
        if h._locked:
            note = _label("manual")
        h.dashboard.note.setText(note)
        h.dashboard.note.setToolTip(note)

        if h.transport.busy and self.row:
            self._render_packet(self.row)

    def _render_packet(self, p: Mapping[str, Any]) -> None:
        d = self.host.dashboard
        elapsed = _format_elapsed(p.get("elapsed"))
        mode_tag = _label("cn_dash_mode_execute" if self.mode == "execute" else "cn_dash_mode_dry")
        d.caption.setText(f"{_label('cn_dash_caption')} · {mode_tag} · {elapsed}")
        d.clock.setText(elapsed)

        sent_raw = p.get("sent")
        sent_text, sent_dry = _action_text(sent_raw)
        action_text, _ = _action_text(p.get("action"))
        d.decision.setText(sent_text or action_text or _label("cn_act_wait"))

        reason_raw = p.get("reason")
        reason_label = _reason_text(reason_raw)
        detected = p.get("detected")
        det_int = int(detected) if isinstance(detected, (int, float)) and not isinstance(detected, bool) else None
        detail_parts = [reason_label]
        if det_int is not None:
            detail_parts.append(_label("cn_detected_fmt", count=det_int))
        d.detail.setText("  ·  ".join(detail_parts))

        player_str = _format_pair(p.get("player"))
        xy_str = _format_pair(p.get("xy"))
        tip_parts = [str(p.get("action") or ""), str(sent_raw or ""), str(reason_raw or "")]
        if player_str:
            tip_parts.append(f"player={player_str}")
        if xy_str:
            tip_parts.append(f"xy={xy_str}")
        d.detail.setToolTip(" | ".join(filter(None, tip_parts)))

        d.feedback_title.setText(_label("cn_feedback_title"))
        if sent_text:
            fb = f"{_label('cn_dry_tag')} · {sent_text}" if sent_dry else sent_text
        else:
            fb = "—"
        d.feedback.setText(fb)
        d.feedback.setToolTip(str(sent_raw or ""))

        d.target_title.setText(_label("cn_target_title"))
        target_text = _format_target(p.get("target"))
        d.target.setText(target_text)
        d.target.setToolTip(target_text)

        d.recent_title.setText(_label("cn_player_title"))
        pos_parts: list[str] = []
        if det_int is not None:
            pos_parts.append(_label("cn_detected_fmt", count=det_int))
        if player_str:
            pos_parts.append(_label("cn_player_pos_fmt", pos=player_str))
        elif xy_str:
            pos_parts.append(_label("cn_minimap_pos_fmt", pos=xy_str))
        elif "player" in p:
            pos_parts.append(_label("cn_player_missing_short"))
        recent_text = " · ".join(pos_parts) if pos_parts else "—"
        d.recent.setText(recent_text)
        d.recent.setToolTip(" · ".join(filter(None, (recent_text, f"minimap {xy_str}" if player_str and xy_str else ""))))

        self.host._paint_vitals(p.get("hp"), p.get("mp"))

    def build_args(self, mode: str, target: Any, identity: Any) -> list[str]:
        """Build the ``--classic-patrol`` command list without mutating config or disk."""
        from tools.classic_session import identity_key

        args = [
            "--classic-patrol",
            "--" + mode,
            "--window", str(target.window),
            "--pid", str(target.pid),
            "--identity", identity_key(identity),
        ]
        if mode == "edit":
            return args

        combat = self.current_combat_mode()
        args.extend(["--combat", combat])
        if combat == "target":
            args.extend(["--attack", self.attack_key.key_name])
            range_px = self.range_spin.value()
            if range_px > 0:
                args.extend(["--range-px", str(range_px)])
            if self.include_candidates.isChecked():
                args.append("--include-candidates")
        elif combat == "timed":
            args.extend(["--attack", self.attack_key.key_name])

        if self.hp_enabled.isChecked():
            args.extend(["--hp-key", self.hp_key.key_name, "--hp-pct", str(self.hp_pct.value())])
        if self.mp_enabled.isChecked():
            args.extend(["--mp-key", self.mp_key.key_name, "--mp-pct", str(self.mp_pct.value())])

        args.extend(["--seconds", str(self.seconds.value())])
        if self.record.isChecked():
            args.append("--record")
        return args

    def _validate_ui_guards(self) -> None:
        combat = self.current_combat_mode()
        if combat in ("target", "timed") and not self.attack_key.key_name:
            raise ValueError(_label("cn_err_attack_key"))
        if combat == "target" and self._max_range_px > 0 and self.range_spin.value() > self._max_range_px:
            raise ValueError(_label("cn_err_range_max", max_px=self._max_range_px))
        if self._max_duration_sec > 0 and self.seconds.value() > self._max_duration_sec:
            raise ValueError(_label("cn_err_duration_max", max_sec=self._max_duration_sec))
        if self.hp_enabled.isChecked():
            if not self.hp_key.key_name:
                raise ValueError(_label("cn_err_hp_key"))
            if self.hp_pct.value() <= 0:
                raise ValueError(_label("cn_err_hp_pct_unset"))
            if self._hp_stop_pct is not None and self.hp_pct.value() <= self._hp_stop_pct:
                raise ValueError(_label("cn_err_hp_stop", stop=f"{self._hp_stop_pct:g}"))
        if self.mp_enabled.isChecked():
            if not self.mp_key.key_name:
                raise ValueError(_label("cn_err_mp_key"))
            if self.mp_pct.value() <= 0:
                raise ValueError(_label("cn_err_mp_pct_unset"))
            if self._mp_stop_pct is not None and self.mp_pct.value() <= self._mp_stop_pct:
                raise ValueError(_label("cn_err_mp_stop", stop=f"{self._mp_stop_pct:g}"))

    def _format_confirm_duration(self) -> str:
        secs = self.seconds.value()
        if secs <= 0:
            return _label("cn_unlimited")
        if secs % 60 == 0:
            return _label("cn_confirm_dur_min", sec=secs, min=secs // 60)
        return _label("cn_confirm_dur_sec", sec=secs)

    def build_confirm_text(self, identity: Any) -> str:
        """Summarize actual keys, mode, supply, duration, recording, and emergency stop."""
        kb = self.keys.get("keybindings") or {}
        left_key = _key_badge(str(kb.get("left") or ""))
        right_key = _key_badge(str(kb.get("right") or ""))
        attack_key = _key_badge(self.attack_key.key_name)
        stop_key = _key_badge(str((self.keys.get("hotkeys") or {}).get("stop") or ""))
        duration = self._format_confirm_duration()

        combat = self.current_combat_mode()
        if combat == "target":
            distance = (self.range_spin.value() or self.combat_cfg.get("job_ranges_px", {}).get(identity.job)
                        or self.combat_cfg.get("default_range_px"))
            range_text = f"{distance} px" if distance else _label("cn_range_auto")
            cand_text = _label("cn_confirm_cand_on" if self.include_candidates.isChecked() else "cn_confirm_cand_off")
            mode_line = _label(
                "cn_confirm_mode_target",
                left=left_key,
                right=right_key,
                attack=attack_key,
                range=range_text,
                candidates=cand_text,
            )
        elif combat == "timed":
            mode_line = _label("cn_confirm_mode_timed", left=left_key, right=right_key, attack=attack_key)
        else:
            mode_line = _label("cn_confirm_mode_walk", left=left_key, right=right_key)

        hp_line = (
            _label("cn_confirm_supply_on", kind="HP", key=_key_badge(self.hp_key.key_name), pct=self.hp_pct.value())
            if self.hp_enabled.isChecked()
            else _label("cn_confirm_supply_off", kind="HP")
        )
        mp_line = (
            _label("cn_confirm_supply_on", kind="MP", key=_key_badge(self.mp_key.key_name), pct=self.mp_pct.value())
            if self.mp_enabled.isChecked()
            else _label("cn_confirm_supply_off", kind="MP")
        )

        if self.record.isChecked():
            rec_line = _label("cn_confirm_rec_on_unlimited" if self.seconds.value() == 0 else "cn_confirm_rec_on")
        else:
            rec_line = _label("cn_confirm_rec_off")

        stop_lines = []
        if self._hp_stop_pct is not None:
            stop_lines.append(_label("cn_confirm_stop_hp", pct=f"{self._hp_stop_pct:g}"))
        if self._mp_stop_pct is not None:
            stop_lines.append(_label("cn_confirm_stop_mp", pct=f"{self._mp_stop_pct:g}"))
        stop_text = " / ".join(stop_lines)

        lines = [
            f"{identity.name} · {identity.job_text} · {duration}",
            mode_line,
            hp_line,
            mp_line,
            rec_line,
            _label("cn_confirm_footer", stop_info=stop_text, stop_key=stop_key),
        ]
        return "\n".join(lines)

    def start(self, mode: str) -> None:
        h = self.host
        if not self.isEnabled() or h._interlock_active() or h._confirming:
            return
        if h._manager:
            return
        self.mode, self.row = mode, None
        if h._offline:
            if mode == "edit" and h._offline_path:
                self.launch(["--classic-patrol", "--edit", "--image", h._offline_path])
            return
        if not h._entry or not patrol_platform.is_windows():
            return
        self.message = _label("cn_scanning")
        h._monitor = False
        h._stop_capture_only()
        h._scan_mode = mode
        h._sync()
        h._entry.scan()

    def identified(self, mode: str, target: Any, identity: Any, error: str) -> None:
        h = self.host
        try:
            if error or not target:
                raise ValueError(error or _label("cn_err_no_window"))
            if mode != "edit" and self.job.currentData() and (
                not identity or self.job.currentData() != identity.job
            ):
                raise ValueError(_label("cn_err_job_mismatch"))
            args = self.build_args(mode, target, identity)
            if mode != "edit":
                if mode == "execute" and (h._entry.key_error or not h.check_assets()):
                    raise ValueError(h._entry.key_error or h._asset_error)
                from tools import classic_session

                profile = config.profile_data(h.profile)
                classic_session.validate_options(args[1:], profile)
                self._validate_ui_guards()
            if mode == "execute":
                if h._interlock_active():
                    raise ValueError(_label("cn_err_interlock"))
                dialog = W.QMessageBox
                h._confirming = True
                epoch = h._stop_epoch
                try:
                    answer = dialog.question(
                        h,
                        _label("cn_confirm_title"),
                        self.build_confirm_text(identity),
                        dialog.StandardButton.Yes | dialog.StandardButton.No,
                        dialog.StandardButton.No,
                    )
                finally:
                    h._confirming = False
                if h._interlock_active():
                    raise ValueError(_label("cn_err_interlock"))
                if answer != dialog.StandardButton.Yes or epoch != h._stop_epoch or h._closing:
                    self.message = _label("cn_cancelled")
                    h._sync()
                    return
                self.message = _label("cn_arming")
                h._deferred_args = args
                h._sync()
                h._entry.arm(target)
            else:
                self.launch(args)
        except (RuntimeError, OSError, ValueError) as exc:
            h._entry_failed(str(exc))

    def launch(self, args: list[str]) -> None:
        self.message = _label("cn_launching_edit" if self.mode == "edit" else "cn_launching_dry")
        self.host._deferred_args = args
        self.host._start_focused()

    def receive(self, packet: Mapping[str, Any]) -> None:
        h = self.host
        kind = packet.get("kind")
        if kind == "preview":
            h._apply_preview_payload(packet["jpeg"])
            return
        if kind == "classic_ready":
            h.output = Path(packet["output"])
            h.dashboard.folder.show()
            self.message = _label("cn_ready_msg", left=packet["left"], right=packet["right"], name=h.output.name)
            if packet.get("bounds_source"):
                source = "cn_temporary" if packet["bounds_source"] == "surface" else "cn_marked"
                self.message = _label(source) + "  ·  " + self.message
                if packet.get("range_px"):
                    self.message += f"  ·  {_label('cn_range_label')} {packet['range_px']} px"
        elif kind == "classic":
            self.row = dict(packet)
            h._sync()
            return
        elif kind == "final":
            stop = packet.get("stop", "")
            self.message = _reason_text(stop)
            if stop == "saved":
                self.message += "  ·  " + _label("cn_inner_range", left=packet["left"], right=packet["right"])
            if packet.get("elapsed") is not None:
                self.message += "  ·  " + _format_elapsed(packet["elapsed"])
            if packet.get("detail"):
                self.message += "  ·  " + str(packet["detail"])
            if stop == "human_required":
                h._locked = True
        elif kind == "error":
            self.message = str(packet.get("message", ""))
        elif kind == "human_required":
            h._locked = True
            self.message = _label("cn_human_takeover")
        else:
            return
        h._log(self.message)
        h._sync()

    def finished(self, code: int) -> None:
        h = self.host
        h._deferred_args = h._scan_mode = None
        h._global_stopping = False
        h.state = "failed" if code else "ended"
        self.row = None
        if h._closing:
            QtCore.QTimer.singleShot(0, h.close)
        else:
            h._sync()
