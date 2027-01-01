"""Classic CN adapter for the shared patrol console."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
from time import monotonic
from typing import Any

from src.core.config import config
from src.core.i18n import tr
from src.core.paths import get_runtime_root
from src.gui.patrol_form import COMBAT_MODES, CombatSelector, PatrolDefaults
from src.gui.patrol_options import RECORD_MODES
from src.gui.patrol_theme import tone
from src.gui.qt_compat import QtCore, QtWidgets as W
from src.safety.health_pause import HealthPause
from tools import patrol_platform

logger = logging.getLogger("MSAP.ClassicPanel")

PREFS_VERSION = 1

_ALLOWED_PREF_KEYS = (
    "combat_mode",
    "attack_key",
    "range_px",
    "include_candidates",
    "hp_enabled",
    "hp_key",
    "hp_pct",
    "hp_stop_action",
    "town_key",
    "hp_stop_enabled",
    "hp_stop_pct",
    "mp_enabled",
    "mp_key",
    "mp_pct",
    "seconds",
    "record",
    "record_mode",
)

_ACTION_KEYS = (
    "climb",
    "descend",
    "rope_jump",
    "pet_food",
    "loot",
    "jump_low",
    "jump_high",
    "macro_expired",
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
    "await_fresh",
    "tap_busy",
    "attack_cooldown",
)

_REASON_KEYS = (
    "predicted_attack",
    "manual",
    "manual_jump_delay",
    "manual_jump_attack",
    "manual_jump",
    "macro_expired",
    "timed_buff",
    "pet_hungry",
    "visible_drop",
    "stationary",
    "stationary_return",
    "stationary_settle",
    "stationary_return_timeout",
    "stationary_origin_outside",
    "stationary_confirm",
    "stationary_drift",
    "transfer_align",
    "transfer_settle",
    "transfer_mount",
    "transfer_up",
    "transfer_down",
    "transfer_landing",
    "transfer_arrived",
    "transfer_timeout",
    "transfer_off_rope",
    "transfer_reversed",
    "atlas_unconfirmed",
    "atlas_conflict",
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
    "position_recovery",
    "position_lost",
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
    "hold_expired",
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


def _as_opt_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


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
    if base == "town":
        return str(tr("patrol_panel.hp_town")), is_dry
    def label(action):
        if action in _ACTION_KEYS:
            return _label("cn_act_" + action)
        if action.startswith("buff_") and action[5:].isdigit():
            return _label("cn_act_buff", number=action[5:])
        return ""

    if title := label(base):
        return title, is_dry
    for suffix in ("_cooldown", "_unconfigured"):
        action = base.removesuffix(suffix)
        if action != base and (title := label(action)):
            return _label("cn_act" + suffix, action=title), is_dry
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


class ClassicPanel(W.QFrame):
    """Bind the shared console to the CN worker without borrowing MSCW loadouts."""

    def __init__(self, host, *, prefs_path: Path | None = None):
        super().__init__(host)
        self.host = host
        self.profile_data = config.profile_data(host.profile)
        self.labels = self.profile_data["vision"]["player_identity"]["job_labels"]
        self.patrol_cfg = self.profile_data["classic_patrol"]
        self.defaults = PatrolDefaults.read(host.profile)
        self._prefs_path = prefs_path
        self.message = ""
        self.row = None
        self.mode = self.stop_reason = self._elapsed = self._recent = ""
        self._approved = self._queued = self._deadline = None
        self._recovery_timeout = False
        self.manual = False
        self.layout_name = "classic"
        self._layouts = {}
        self._remaining_auto = None
        self._origin = self._resume_data = None
        self._live_selection = self._editor_resume = None
        self._resuming = False
        self.combat_mode = CombatSelector(self, host)
        if self.combat_mode.extra is not None:
            self.extra = self.combat_mode.extra
        self.setObjectName("cnPatrol")

    def bind(self, panel):
        self.panel = panel
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        self.form = panel.form
        self.seconds = panel.spin_seconds
        self.combo_record = panel.combo_record
        self.hp_pct, self.mp_pct = panel.spin_hp, panel.spin_mp
        self.hp_key, self.mp_key = panel.hk_hp, panel.hk_mp
        self.health_pause = panel.health_pause
        self.include_candidates = panel.cb_candidates
        self.edit = panel._env_widgets["same"].btn_edit_bounds
        self.status = panel._env_widgets["same"].lbl_hint
        self.translate()
        if self._prefs_path:
            self.load_preferences(self._prefs_path)

    def translate(self):
        self.combat_mode.translate()

    @property
    def attack_key(self):
        return self.panel._job_widgets[self.panel._active_job().job].hk_attack

    @property
    def range_spin(self):
        return self.panel._job_widgets[self.panel._active_job().job].spin_reach

    @property
    def pinned(self):
        return bool(self.panel.skill_override)

    def change_layout(self, layout):
        from src.core.game_profiles import apply_classic_layout
        from yaml import YAMLError
        if layout == self.layout_name:
            return
        prefs = getattr(self.host, "_prefs", None)
        if self.panel._session_locked or (prefs and not prefs.flush()):
            raise ValueError(_label("reset_failed"))
        try:
            profile = apply_classic_layout(config.profile_data(self.host.profile), layout)
        except YAMLError as exc:
            raise ValueError(str(exc)) from exc
        if not prefs:
            snapshot = self.panel.export_preferences()
            self._layouts[self.layout_name] = {j: (doc["character"], doc["layout"])
                                               for j, doc in snapshot["jobs"].items()}
        self.panel.replace_key_layout(profile)
        self.profile_data, self.layout_name = profile, layout
        self.panel._sync_supply_for_active_job()
        if prefs:
            prefs.change_layout(layout)
        elif layout in self._layouts:
            jobs = {j: {"layout": saved} for j, (char, saved) in self._layouts[layout].items()
                    if self.panel._spec.find_job(j).character == char}
            self.panel.import_preferences({"jobs": jobs})

    def can_verify(self, job):
        return job.job in self.labels and self.patrol_cfg.get("enabled") is True

    def pet_source(self):
        from src.gui.classic_spec import pet_source
        return pet_source(self.host.profile)

    def current_combat_mode(self):
        return self.combat_mode.currentData()

    def hide_calibration(self, job):
        profile = self.profile_data
        if job.job not in profile.get("hide_calibration", {}).get("jobs", ()):
            return None, None
        from src.vision.classic_hide import ClassicHide
        try:
            key = ClassicHide.load(profile, job.job).key
        except (ValueError, TypeError, KeyError, OSError):
            key = None

        def calibrate(parent):
            from src.gui.classic_hide_dialog import calibrate_icon
            return calibrate_icon(parent, profile, job.job, key,
                                  lambda k: self.panel._find_key_conflict(job, k, exclude="hide"))
        return key, calibrate

    def check_town_key(self, choice):
        panel = self.panel
        job = panel._active_job()
        if job is None or job.error:
            raise ValueError(_label("cn_err_attack_key"))
        reason = panel._find_key_conflict(job, choice.town_key, exclude="town")
        if reason:
            raise ValueError(reason)

    def load_preferences(self, path=None, *, keep_common=False):
        """Import v0.28.5 once. Further writes use the shared, scoped store."""
        data = _load_prefs_file(path or default_classic_prefs_path())
        if not data or self.panel._spec.error or not self.panel._spec.jobs:
            return False
        docs = self.panel.export_preferences()
        common = docs["common"]
        if not keep_common:
            if type(data.get("seconds")) is int and data["seconds"] >= 0:
                common["timer_enabled"] = bool(data["seconds"])
                if data["seconds"]:
                    common["seconds"] = data["seconds"]
            if type(data.get("include_candidates")) is bool:
                common["include_candidates"] = data["include_candidates"]
            if data.get("record_mode") in RECORD_MODES:
                common["record_mode"] = data["record_mode"]
            elif data.get("record") is True:
                common["record_mode"] = "full"
            elif data.get("record") is False:
                common["record_mode"] = "final_only"
        mode = self.combat_mode.findData(data.get("combat_mode"))
        if mode >= 0:
            self.combat_mode.setCurrentIndex(mode)
        # Never combine a partial legacy request for a scroll with a newly
        # suggested key. Both the action and its original key must be valid.
        saved_pause = HealthPause.read(data)
        for doc in docs["jobs"].values():
            prefs, layout = doc["prefs"], doc["layout"]
            for bar in ("hp", "mp"):
                if data.get(bar+"_enabled") is False:
                    prefs[bar+"_pct"] = 0
                elif bar+"_pct" in data:
                    prefs[bar+"_pct"] = data[bar+"_pct"]
            if saved_pause is not None:
                prefs.update(saved_pause.fields())
            if data.get("range_px"):
                layout["attack_reach"] = data["range_px"]
            for old, new in (("attack_key", "attack_binding"), ("hp_key", "hp_key"), ("mp_key", "mp_key")):
                if isinstance(data.get(old), str) and data[old]:
                    layout[new] = data[old]
        for warning in self.panel.import_preferences(docs):
            self.host._log(warning)
        return True

    def identify_job(self, who):
        from tools.classic_session import identity_key
        if not who or who.job not in self.labels or not who.name:
            return False
        skill = self.panel.skill_for(who)
        return self.panel.bind_profile_character(
            skill, identity_key(who), getattr(self.host, "_prefs", None),
            identity_job=who.job if skill != who.job else None)

    @property
    def available(self) -> bool:
        return bool(patrol_platform.is_windows() and self.host._entry and self.patrol_cfg.get("enabled")
                    and not self.panel._spec.error and self.panel._active_job())

    def selected_mode(self) -> str | None:
        """Read the same permission switch for clicks, shortcuts and the final launch gate."""
        h = self.host
        if not self.available or h._offline:
            return None
        if h.panel.radio_read_only.isChecked():
            return "read-only"
        if h.panel.radio_execute.isChecked() and not h._entry.key_error:
            return "execute"
        return None

    def start_selected(self) -> None:
        mode = self.selected_mode()
        if mode:
            self.start(mode)

    def accepts_launch(self, args: list[str]) -> bool:
        """Consume approval once. An old focus signal must never arm a different command."""
        approved, self._approved = self._approved, None
        if args[:2] != ["--classic-patrol", "--" + self.mode]:
            return False
        if self.mode == "edit":
            return True
        return self.mode == self.selected_mode() and (
            self.mode == "read-only" or approved == tuple(args)
        )

    def can_pause(self) -> bool:
        h = self.host
        return bool(self.mode in ("read-only", "execute") and not self.stop_reason
                    and not (h._closing or h._locked or h.state == "stopping")
                    and (h.transport.busy or h._scan_mode or h._deferred_args))

    def pause(self) -> None:
        if not self.can_pause():
            return
        h = self.host
        self._approved = None
        if h.transport.busy:
            h._request("pause")
        else:
            h._entry.cancel()
            h._scan_mode = h._deferred_args = h._active_mode = None
            h.state = "ended"
            self.message = _label("cn_cancelled")
            h._sync()

    def sync(self) -> None:
        h = self.host
        busy = bool(h.transport.busy or h._scan_mode or h._deferred_args or h._locked
                    or h._closing or h.state in ("starting", "stopping"))
        if hasattr(self, "extra"):
            self.extra.setEnabled(not busy)
        h.draft_button.setEnabled(h.draft_button.isEnabled() and not busy)
        h.hud_fields["offline_open"].setEnabled(not (busy or h._monitor))
        native = self.available
        for name in ("same", "paired"):
            button = self.panel._env_widgets[name].btn_edit_bounds
            button.setEnabled((native or h._offline) and (not busy or (
                self.can_edit_running() and name == self.panel._active_mode())))
        self.status.setToolTip(self.message or self.status.text())
        h.dashboard.decision.setText(_label("ready"))
        h.dashboard.detail.setText(_label("standby"))
        h.dashboard.feedback_title.setText(_label("feedback"))
        h.dashboard.target_title.setText(_label("target"))
        h.dashboard.recent_title.setText(_label("recent"))
        h.dashboard.recent.setText(self._recent or "—")
        h.dashboard.feedback.setText("—")
        h.dashboard.target.setText("—")

        selected = native and not h._offline and h.panel.radio_execute.isChecked()
        live = (h.transport.busy and self.mode == "execute") or (not h.transport.busy and selected)
        ended = not busy and bool(self.message) and h.state in ("ended", "failed")
        warning = ended and (h.state == "failed" or self.stop_reason in ("hold_expired", "stale_frame"))
        h.dashboard.clock.setVisible(not (h.transport.busy and self.row))
        tone(h.dashboard.caption, "warn" if live else "normal")
        note = _label("cn_safe") if native else _label("hud_read")
        if h._locked:
            note = _label("manual")
        elif ended or self.stop_reason:
            note = _label("cn_recovery_timeout") if self._recovery_timeout else self.message
        elif h._asset_error:
            note = _label("assets_missing")
        elif h._offline:
            note = _label("cn_offline")
        elif native and not h.transport.busy:
            note = _label("armed" if selected else "cn_read_notice")
        elif h.transport.busy and self.mode == "read-only":
            note = _label("cn_read_notice")
        tone(h.dashboard.note, "warn" if h._locked or live or warning or h._asset_error else "read")
        h.dashboard.note.setText(note)
        h.dashboard.note.setToolTip(self.message if self._recovery_timeout else note)
        if h.state == "stopping":
            h.dashboard.decision.setText(_label("stopping"))
        elif h._locked or ended:
            if h._locked:
                heading = "cn_rsn_human_required"
            elif h.state == "failed":
                heading = "failed"
            else:
                heading = "paused" if self.stop_reason == "paused" else "ended"
            h.dashboard.decision.setText(_label(heading))
            h.dashboard.detail.setText(_label("cn_elapsed", time=self._elapsed) if self._elapsed else "")
            h.dashboard.detail.setToolTip(self.message)
            if warning or h._locked:
                tone(h.dashboard.decision, "warn")
        elif h.transport.busy and self.row and not self.stop_reason:
            self._render_packet(self.row)
        elif h.transport.busy and self.mode == "edit":
            h.dashboard.caption.setText(_label("annotation_read"))
            h.dashboard.decision.setText(_label("cn_edit"))
            h.dashboard.detail.setText(self.message)
        elif h.transport.busy and not self.stop_reason:
            h.dashboard.decision.setText(_label("cn_launching_dry"))
            h.dashboard.detail.setText(self.message)

    def _render_packet(self, p: Mapping[str, Any]) -> None:
        d = self.host.dashboard
        elapsed = _format_elapsed(p.get("elapsed"))
        mode_tag = _label("cn_dash_mode_execute" if self.mode == "execute" else "cn_dash_mode_dry")
        title = _label("manual_mode" if self.manual else "decision")
        d.caption.setText(f"{title} · {mode_tag} · {elapsed}")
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
        if sent_raw == "await_fresh":
            detail_parts = [_label("cn_wait_detail")]
            tone(d.decision, "warn")
        elif sent_raw == "wait_ocr":
            detail_parts = [_label("cn_ocr_detail")]
        elif reason_raw == "approach" and sent_raw in ("left", "right"):
            d.decision.setText(reason_label)
            detail_parts[0] = sent_text
        elif action_text and not sent_text:
            # A plan without an acknowledgement is never evidence of input.
            d.decision.setText(_label("cn_intent", action=action_text))
        d.detail.setText("  ·  ".join(detail_parts))

        player_str = _format_pair(p.get("player"))
        xy_str = _format_pair(p.get("xy"))
        tip_parts = [str(p.get("action") or ""), str(sent_raw or ""), str(reason_raw or "")]
        timing = p.get("timing")
        if isinstance(timing, Mapping):
            for key in ("frame_age_ms", "prior_walk_age_ms", "gap_ms", "capture_ms", "decision_ms"):
                if timing.get(key) is not None:
                    tip_parts.append(f"{key}={timing[key]}")
        if player_str:
            tip_parts.append(f"player={player_str}")
        if xy_str:
            tip_parts.append(f"xy={xy_str}")
        d.detail.setToolTip(" | ".join(filter(None, tip_parts)))

        d.feedback_title.setText(_label("feedback" if self.mode == "execute" else "mock"))
        if sent_text:
            fb = f"{_label('cn_dry_tag')} · {sent_text}" if sent_dry else sent_text
        else:
            fb = "—"
        d.feedback.setText(fb)
        hold = p.get("hold")
        feedback_tip = str(sent_raw or "")
        if isinstance(hold, Mapping):
            for key in ("walk_expired", "tap_expired", "stale_dropped", "recoveries"):
                if key in hold:
                    feedback_tip += f"  {key}={hold[key]}"
        d.feedback.setToolTip(feedback_tip)

        d.target_title.setText(_label("target"))
        target_text = _format_target(p.get("target"))
        d.target.setText(target_text)
        d.target.setToolTip(target_text)

        if sent_raw == "attack":
            self._recent = self.attack_key.key_name.upper()
        d.recent_title.setText(_label("recent"))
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
        d.recent.setText(self._recent or "—")
        d.recent.setToolTip(" · ".join(filter(None, (recent_text, f"minimap {xy_str}" if player_str and xy_str else ""))))

        self.host._paint_vitals(p.get("hp"), p.get("mp"))

    def build_args(self, mode: str, target: Any, identity: Any) -> list[str]:
        from tools.classic_session import identity_key

        args = ["--classic-patrol", "--" + mode, "--window", str(target.window),
                "--pid", str(target.pid), "--identity", identity_key(identity)]
        p = self.panel
        if mode == "edit":
            if p._active_mode() == "paired":
                args.extend(["--floor-strategy", "paired"])
            return args

        job = p._active_job()
        if not job or identity.job not in self.labels or job.job != p.skill_for(identity):
            raise ValueError(_label("cn_err_job_mismatch"))
        if job.job != identity.job:
            args.extend(["--skill-job", job.job])
        s = p._selection()
        caps = job.capabilities
        combat = "walk" if self.manual else self.current_combat_mode()
        if self.layout_name != "classic":
            args.extend(["--keyboard-layout", self.layout_name])
        args.extend(["--combat", combat])
        args.extend(self.health_pause.read().arguments())
        if self.health_pause.read().enabled and self.health_pause.read().action == "hide":
            if identity.job != job.job or not self.health_pause.hide_key:
                raise ValueError(_label("cn_err_job_mismatch"))
            args.extend(["--hide-job", job.job, "--hide-key", self.health_pause.hide_key])
        attack = job.find_attack(s.attack_key)
        jumping = combat == "target" and attack is not None and attack.mode in ("jump_throw", "jump_basic")
        macros = mode == "execute" and s.jump_macros and (self.manual or combat in ("target", "timed"))
        if jumping:
            args.append("--jump-throw")
        if macros:
            low, high = p._effective_triggers(job)
            args.extend(["--low-trigger", low, "--high-trigger", high])
        if macros or jumping or (not self.manual and s.mode in ("paired", "auto")):
            args.extend(["--jump-key", caps.jump_key])
        if self.manual:
            args.append("--manual")
        elif s.mode == "stationary":
            args.append("--stationary")
            if s.stationary_return:
                args.append("--stationary-return")
                if s.stationary_return_priority_px is not None:
                    args.extend(["--stationary-return-priority-px", str(s.stationary_return_priority_px)])
            if s.stationary_loot:
                args.extend(["--stationary-loot", "--loot-key", caps.loot_key])
        else:
            args.extend(["--floor-strategy", s.mode])
            if s.mode == "same" and s.platform_atlas:
                args.extend(["--platform-atlas", s.platform_atlas])
        if macros or combat in ("target", "timed"):
            args.extend(["--attack", p._effective_attack_key(job)])
        if combat == "target":
            args.extend(["--range-px", str(int(s.attack_reach))])
            if s.include_candidates:
                args.append("--include-candidates")
            if s.skip_aligned_turn:
                args.append("--skip-aligned-turn")
            if s.predict_attacks:
                args.append("--predict-attacks")
                if s.one_shot:
                    args.append("--one-shot")
        if s.pet_food_key and not self.manual:
            args.extend(["--pet-food-key", s.pet_food_key])
        for buff in caps.timed_buffs:
            if buff.name not in s.disabled_buffs:
                args.extend(["--buff-key", buff.key, "--buff-interval-sec", str(buff.interval_sec)])
        for bar, value in (("hp", s.hp_pct), ("mp", s.mp_pct)):
            if value and not self.manual:
                args.extend(["--"+bar+"-key", p._potion_key(job, bar+"_key"), "--"+bar+"-pct", str(int(value))])
            elif not self.manual and (key := p._potion_key(job, bar + "_key")):
                # Validate disabled slots at launch so a zero threshold can
                # later be raised without accepting new bindings on the pipe.
                args.extend(["--standby-" + bar + "-key", key])
        seconds = s.seconds if s.timer_enabled and not self.manual else 0
        if seconds and self._remaining_auto is not None:
            seconds = min(seconds, int(self._remaining_auto))
            if seconds <= 0:
                raise ValueError(_label("ended"))
        args.extend(["--seconds", str(seconds)])
        if s.record_mode == "full":
            args.append("--record")
        elif s.record_mode != "none":
            args.extend(["--record-mode", s.record_mode])
        return self.host._review_args(args) if hasattr(self.host, "_review_args") else args

    def _validate_ui_guards(self):
        if self.panel._spec.error or not self.panel._active_job():
            raise ValueError(self.panel._spec.error or _label("cn_err_job_mismatch"))
        pause = self.health_pause.read()
        if pause.enabled and pause.action == "town":
            self.check_town_key(pause)
        if not self.manual and self.hp_pct.value() and self.hp_pct.value() <= pause.cutoff:
            raise ValueError(_label("cn_err_hp_stop", stop=f"{pause.cutoff:g}"))
        if self.panel.cb_timer.isChecked() and self.seconds.value() > self.patrol_cfg["max_duration_sec"]:
            raise ValueError(_label("cn_err_duration_max", max_sec=self.patrol_cfg["max_duration_sec"]))

    def apply_live(self):
        from src.decision.live_settings import LiveSettings
        h = self.host
        old = self._live_selection
        if not old or not self.can_pause() or self._queued or h._global_stopping:
            return
        try:
            self._validate_ui_guards()
            new = self.panel._selection()
            if old == new:
                return
            updated = replace(old, hp_pct=new.hp_pct, mp_pct=new.mp_pct,
                              one_shot=new.one_shot, skip_aligned_turn=new.skip_aligned_turn,
                              stationary_return_priority_px=new.stationary_return_priority_px)
            if updated == new:
                if self.manual:
                    self._live_selection = new
                    h._log(_label("live_manual"))
                    return
                target = self.current_combat_mode() == "target"
                values = LiveSettings(new.hp_pct, new.mp_pct, target and new.skip_aligned_turn,
                                      target and new.one_shot,
                                      new.stationary_return_priority_px if new.stationary_return else None)
                send = getattr(h.transport, "update_settings", None)
                if callable(send) and send(values):
                    self._live_selection = new
                    return
        except (ValueError, KeyError, TypeError, OSError) as exc:
            h._log(f"{_label('live_invalid')}  ·  {exc}")
            self.pause()
            return
        # A different binding, route or detector still requires the old actor to release input.
        self.choose(h._active_mode, refresh=True)

    def can_edit_running(self):
        h = self.host
        return (h.state == "running" and h.transport.busy and self.can_pause() and not self._queued
                and not h._global_stopping and getattr(h, "_can_edit_map", lambda: False)())

    def edit_range(self, mode):
        if self.host.transport.busy:
            if self.can_edit_running() and self.panel._active_mode() == mode and mode in ("same", "paired"):
                self._queued = "edit"
                self.pause()
            return
        self._editor_resume = None
        self._resuming = False
        self.start("edit")

    def change_atlas(self, text):
        if not self.can_edit_running() or not self._live_selection:
            return
        from tools.classic_atlas import load
        h = self.host
        try:
            if text.strip():
                load(text.strip(), self.profile_data)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            self.panel.show_atlas(self._live_selection.platform_atlas)
            h._log(f"{_label('atlas_invalid')}  ·  {exc}")
            return
        self._live_selection = replace(self._live_selection, platform_atlas=text.strip())
        h._log(_label("atlas_updated", file=Path(text).name) if text.strip() else _label("atlas_cleared"))
        if not self.manual:
            self.choose("manual")

    def choose(self, requested, *, refresh=False):
        h = self.host
        if self.can_pause():
            if not refresh and (requested == "manual") == self.manual:
                return
            if not h.transport.busy:
                self.pause()
                return
            self._queued = requested
            self.pause()
            return
        elif refresh:
            return
        self._queued = self._deadline = self._resume_data = self._remaining_auto = None
        self._editor_resume = None
        self._resuming = False
        self.manual = requested == "manual"
        self.start_selected()

    def clear_result(self) -> None:
        self.message = self.stop_reason = self._elapsed = self._recent = ""
        self._queued = None
        self.row = self._approved = None
        self._recovery_timeout = False

    def start(self, mode: str) -> None:
        h = self.host
        if not self.isEnabled() or h._interlock_active():
            return
        if h._manager or h._locked or h._closing or h.transport.busy or h._scan_mode or h._deferred_args:
            return
        if mode != "edit" and (mode not in ("read-only", "execute") or mode != self.selected_mode()):
            return
        self.clear_result()
        self.mode = mode
        h.state, h.reason = "ready", ""
        if h._offline:
            if mode == "edit" and h._offline_path:
                from tools.classic_session import validate_options
                args = ["--classic-patrol", "--edit", "--image", h._offline_path]
                if self.panel._active_mode() == "paired":
                    args.extend(["--floor-strategy", "paired"])
                try:
                    validate_options(args[1:], self.profile_data)
                except (ValueError, OSError) as exc:
                    h._entry_failed(str(exc))
                    return
                self.launch(args)
            return
        if not h._entry or not patrol_platform.is_windows():
            return
        self.message = _label("cn_scanning")
        h._monitor = False
        h._stop_preview()
        h.output = None
        h._scan_mode = mode
        h._identity = h._target = None
        h._read_error = ""
        h._sync()
        h._entry.scan()

    def identified(self, mode: str, target: Any, identity: Any, error: str) -> None:
        h = self.host
        try:
            if error or not target:
                raise ValueError(error or _label("cn_err_no_window"))
            from tools.classic_session import identity_key
            origin = (target.window, target.pid, identity_key(identity))
            if self._resuming and origin != self._origin:
                raise ValueError(_label("cn_err_origin_changed"))
            self._origin = origin
            if mode != "edit" and not self.identify_job(identity):
                raise ValueError(_label("cn_err_job_mismatch"))
            args = self.build_args(mode, target, identity)
            if self._resuming and mode == "execute" and self._resume_data:
                args.extend(["--classic-resume", json.dumps(self._resume_data, separators=(",", ":"))])
            self._resuming = False
            self._resume_data = None
            from tools import classic_session
            if mode == "execute" and (h._entry.key_error or not h.check_assets()):
                raise ValueError(h._entry.key_error or h._asset_error)
            classic_session.validate_options(args[1:], config.profile_data(h.profile))
            if mode != "edit":
                self._validate_ui_guards()
                self._live_selection = self.panel._selection()
                if "--skill-job" in args:
                    h._log(_label("skill_override", actual=self.labels[identity.job],
                                  skill=self.labels[self.panel._active_job().job]))
            if mode == "execute":
                if h._interlock_active():
                    raise ValueError(_label("cn_err_interlock"))
                if h._closing or h._global_stopping or h._locked:
                    return
                self.message = _label("cn_arming")
                self._approved = tuple(args)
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
        if kind == "settings_applied":
            h._log(f"{_label('live_applied')}  #{packet.get('frame')}  {packet.get('settings')}")
            return
        if kind == "preview":
            h._apply_preview_payload(packet["jpeg"], packet.get("review"))
            return
        if kind == "classic_ready":
            if h.state != "stopping":
                h.state = "running"
            h.output = Path(packet["output"])
            h.dashboard.folder.show()
            if not self.manual and self.panel.cb_timer.isChecked():
                budget = self.seconds.value() if self._remaining_auto is None else self._remaining_auto
                self._deadline = monotonic() + budget
            self.message = _label("manual_mode" if self.manual else "running")
            if packet.get("left") is not None and packet.get("right") is not None:
                self.message = _label("cn_ready_msg", left=packet["left"], right=packet["right"], name=h.output.name)
            if packet.get("bounds_source") and packet.get("left") is not None:
                source = "cn_temporary" if packet["bounds_source"] == "surface" else "cn_marked"
                self.message = _label(source) + "  ·  " + self.message
                if packet.get("range_px"):
                    self.message += f"  ·  {_label('cn_range_label')} {packet['range_px']} px"
            if packet.get("facing_available") is False and (
                    packet.get("skip_aligned_turn") or packet.get("predict_attacks")):
                h._log(_label("cn_facing_unavailable"))
        elif kind == "classic":
            if self.stop_reason:
                return
            if h.state != "stopping":
                h.state = "running"
            waiting = packet.get("sent") == "await_fresh"
            was_waiting = bool(self.row and self.row.get("sent") == "await_fresh")
            if waiting and not was_waiting:
                h._log(_label("cn_act_await_fresh") + "  ·  " + _label("cn_wait_detail"))
            elif was_waiting and not waiting and not packet.get("stop") and packet.get("sent") not in (None, "stop"):
                h._log(_label("cn_resumed"))
            self.row = dict(packet)
            h._sync()
            return
        elif kind == "final":
            recording = packet.get("full_recording")
            if isinstance(recording, dict):
                if recording.get("failed"):
                    h._log(_label("full_record_failed"))
                if isinstance(recording.get("dropped"), int) and recording["dropped"] > 0:
                    h._log(_label("full_record_dropped", count=recording["dropped"]))
            if h.transport.busy:
                h.state = "stopping"
            stop = packet.get("stop", "")
            self.stop_reason = stop
            cooldowns = packet.get("classic_resume")
            self._resume_data = (cooldowns if self._queued and stop == "paused" and self.mode == "execute"
                                 and isinstance(cooldowns, dict) else None)
            self.message = _reason_text(stop)
            from src.gui.patrol_health import outcome
            detail = str(packet.get("detail") or "")
            if stop == "health" and detail in ("health_unreadable", "hp_invalid", "hp_low"):
                self.message = _label("cn_hp_low" if detail == "hp_low" else "cn_hp_unreadable")
            detail = outcome(packet.get("health_exit")) or detail
            self._recovery_timeout = stop == "stale_frame" and detail.startswith("recovery_timeout:")
            if self._recovery_timeout:
                self.message = _label("cn_recovery_timeout")
            elif stop == "stale_frame" and detail == "hold_expired":
                self.message = _reason_text(detail)
                detail = ""
            if stop == "saved":
                self.message += "  ·  " + _label("cn_inner_range", left=packet["left"], right=packet["right"])
            if packet.get("elapsed") is not None:
                self._elapsed = _format_elapsed(packet["elapsed"])
                self.message += "  ·  " + self._elapsed
            if detail:
                self.message += "  ·  " + detail
            if stop in ("human_required", "appearance_alert", "lie_detector"):
                h._locked = True
        elif kind == "error":
            from src.telemetry.startup import CN_MINIMAP, signals
            self.message = str(packet.get("message", ""))
            if "[cn_minimap/" in self.message:
                code = next((s for s in signals(self.message) if s in CN_MINIMAP), None)
                if code:
                    self.message = f"{_label('cn_minimap_' + code)}  [cn_minimap/{code}]"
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
        stopping = h._global_stopping
        h._global_stopping = False
        h._active_mode = h._target = None
        self._approved = None
        confirmed_pause = self.stop_reason == "paused"
        if h.state == "stopping" and not self.stop_reason and not code:
            self.stop_reason = "global_stop" if stopping else "paused"
            self.message = _reason_text(self.stop_reason)
            h._log(self.message)
        h.state = "failed" if code else "ended"
        self.row = None
        self._live_selection = None
        resume, self._queued = self._queued, None
        if self.mode == "edit":
            saved, self._editor_resume = self._editor_resume, None
            if (saved and not code and not stopping and self.stop_reason in ("saved", "cancelled")
                    and not h._closing and not h._locked and not h._interlock_active()
                    and self.selected_mode() == saved[0]):
                self._resume_data = saved[1]
                self.manual = self._resuming = True
                self.start_selected()
                return
        if (resume and not code and not stopping and confirmed_pause
                and not h._closing and not h._locked and self.selected_mode() == self.mode):
            if self._deadline is not None:
                self._remaining_auto = max(0., self._deadline - monotonic())
                self._deadline = None
            if resume == "edit":
                # Only re-arm attended assistance, never automatic movement
                # after the user has just replaced a boundary.
                if self.mode == "read-only" or self._resume_data:
                    self._editor_resume = self.mode, self._resume_data
                self._resuming = True
                self.start("edit")
                return
            self.manual = resume == "manual"
            self._resuming = True
            self.start_selected()
            return
        self._deadline = self._resume_data = self._remaining_auto = None
        self._resuming = False
        if h._closing:
            QtCore.QTimer.singleShot(0, h.close)
        else:
            h._sync()
