"""Desktop owner of one attended patrol, including manual assist and pauses."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
import math
import os
from pathlib import Path
import sys
from time import monotonic

import yaml

from src.core.config import config
from src.core.context import context
from src.core.i18n import i18n, tr
from src.gui.patrol_appearance import AppearanceBar, ConsoleSurface
from src.gui.patrol_dashboard import PatrolDashboard
from src.gui.patrol_theme import tone
from src.gui.patrol_entry import DesktopEntry, Target
from src.gui.patrol_switch import ModeSwitch
from src.gui.hotkey_button import HotkeyButton
from src.gui.patrol_panel import PatrolPanel
from src.gui.patrol_session import (
    append_resume_support,
    decode_preview_bytes,
    extract_vitals,
    format_args_for_log,
    validate_support,
)
from src.gui.patrol_state import Round, decision_kind, execution_kind
from src.gui.patrol_transport import PatrolTransport
from src.gui.route_channel import RouteDialogHost
from src.gui.patrol_tools import DesktopTools
from src.gui.qt_compat import (
    QApplication, QHBoxLayout, QImage, QLabel, QMainWindow, QPixmap,
    QPushButton, QTimer, QVBoxLayout, QWidget, Qt, QtCore, QtGui, QtWidgets, Signal,
)
from src.gui.theme import make_ui_font, translate_qt_dialogs
from src.version import __version__
from tools.patrol_annotation import AnnotationArgs, parse_args as parse_annotation

logger = logging.getLogger("MSAP.Desktop")

_LOCKED = {"human_required", "appearance_alert", "lie_detector"}
_AUTO_WORKING = {"starting", "await_focus", "warmup", "bounds", "running"}
_MANUAL_WORKING = {"manual_starting", "manual_waiting", "manual_active"}
_FRAME_CHECKS = {"verifying_frame", "capture_none", "frame_stale", "warning_ocr_pending"}
_FOCUS_FIELDS = ("focus_stage", "focus_cause", "expected_pid", "expected_window",
                 "front_pid", "front_window", "front_window_pid", "capture_window", "layer")
_WORKING = _AUTO_WORKING | _MANUAL_WORKING
_SAFE_PAUSE_REASONS = frozenset({"", "pause", "paused", "focus", "global_stop"})


def _notify_windows_stop(reason: str) -> None:
    """Keep the three cues in the desktop so worker exit never waits for audio."""
    if sys.platform != "win32" or reason in _SAFE_PAUSE_REASONS or reason in _LOCKED:
        return
    for delay in (0, 500, 1000):
        QTimer.singleShot(delay, QApplication.beep)


@dataclass
class _Annotation:
    target: AnnotationArgs
    saved: dict | None = None
    error: str = ""
    reason: str = ""
    cancel_requested: bool = False


def _saved_coordinates(packet, mode):
    """Validate the worker receipt before showing a successful save."""
    if packet["mode"] != mode:
        raise ValueError("Wrong annotation mode")
    if mode == "same":
        bounds = packet["bounds"]
        left, right = bounds.get("patrol_left"), bounds.get("patrol_right")
        if left is None and right is None:
            left, right = bounds["left"], bounds["right"]
        coords = dict(left=left, right=right)
    else:
        pair = packet["pair"]
        coords = dict(upper=pair["upper"]["y"], lower=pair["lower"]["y"], rope=pair["rope_x"])
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in coords.values()):
        raise ValueError("Invalid annotation coordinate")
    start, end = ("left", "right") if mode == "same" else ("upper", "lower")
    if coords[start] >= coords[end]:
        raise ValueError("Invalid annotation interval")
    return {key: f"{x:g}" for key, x in coords.items()}


def label(name, **kwargs):
    key = f"patrol_ui.{name}"
    text = tr(key, **kwargs)
    return name if text == key else text


def clock_text(seconds):
    minutes, seconds = divmod(max(0, math.ceil(seconds)), 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d}"


def feedback_text(kind):
    if kind in {"low", "high", "jump_basic", "basic", "skill"}:
        return label("input_" + kind)
    text = label(kind)
    if text != kind:
        return text
    if isinstance(kind, str) and kind.startswith("buff_"):
        return label("buff_cast", buff=kind.removeprefix("buff_"))
    return kind


def _focus_diagnostic(packet):
    """Only log window identifiers and short diagnostic codes, never window titles."""
    parts = []
    for field in _FOCUS_FIELDS:
        value = packet.get(field)
        if type(value) is int or (field in ("focus_stage", "focus_cause")
                                 and isinstance(value, str) and value.isascii()
                                 and value.isidentifier() and len(value) <= 48):
            parts.append(f"{field}={value}")
    return " ".join(parts)


def preview_source():
    # The separate, low-rate preview never instantiates the legacy input engine.
    from tools.patrol_platform import create_preview
    return create_preview(config.raw, fps_limit=5)


class PatrolWindow(QMainWindow, DesktopTools):
    profile_changed = Signal(str)

    def __init__(self, profile, *, transport=None, preview_factory=preview_source, desktop=False, remember=False):
        super().__init__()
        self.profile, self.preview_factory = profile, preview_factory
        self.transport = transport if transport is not None else PatrolTransport(self)
        if desktop and hasattr(self.transport, "observation_profile"):
            self.transport.observation_profile = profile
        self._route = RouteDialogHost(self)
        self.transport.packet.connect(self._packet)
        self.transport.log.connect(self._log)
        self.transport.finished.connect(self._finished)
        self.state, self.reason = "ready", ""
        self.plan = self._last_plan = self.output = self.source = None
        self._started = self._final = self._picture = None
        self._picture_from_worker = False
        self._remaining: int | None = 0
        self._auto_elapsed = 0.0
        self._closing = self._ending = self._locked = self._monitor = False
        self._user_pause_requested = False
        self._active_mode: str | None = None
        self._recovery_reason = None
        self._pending: tuple[str, str | None] | None = None
        self._pending_ann: tuple[AnnotationArgs, list[str]] | None = None
        self._return_to_manual = False
        self._ann_prev_reason = ""
        self._support: dict | None = None
        self._support_blocked = False
        self._manual_focused: bool | None = None
        self._manual_feedback: str | None = None
        self._manual_record_failed = False
        self._manual_gate = None
        self._manual_buffs = self._manual_throws = 0
        self._manual_vitals: tuple[float | None, float | None] = (None, None)
        self._problem = self._hide = self._atlas_error = self._annotation_error = ""
        self._annotation_note = None
        self._annotation = None
        self._decision = self._execution = self._recent = None
        self._seq = -1
        self._entry = None
        self._scan_mode = None
        self._identity = None
        self._target = None
        self._deferred_args = None
        self._preview_scan_due = 0.
        self._preview_scanning = False
        self._global_stopping = False
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(180)
        self._live_timer.timeout.connect(self._apply_live_changes)
        self._remember = remember
        self._live_maps = desktop and os.environ.get("MSAP_OFFLINE_DIAGNOSTICS") != "1"
        self.resize(1160, 800)
        self._build()
        self._has_loadouts = not self._cn and not self.panel._spec.error and any(
            not job.error for job in self.panel._spec.jobs
        )
        self._available = self.check_assets() and self._has_loadouts
        self._hotkeys = config.get("desktop_hotkeys", {}) if self._available else {}
        if self._cn:
            self._hotkeys = self.classic.profile_data["desktop_hotkeys"]
        if desktop and (self._available or self._cn):
            characters = [] if self._cn else list(self.panel.sample_characters().items())
            self._entry = DesktopEntry(self, config.raw, characters)
            self._entry.scanned.connect(self._identified)
            self._entry.focused.connect(self._start_focused)
            self._entry.failed.connect(self._entry_failed)
            self._entry.shortcut.connect(self._shortcut)
            if self._entry.key_error:
                self._log(self._entry.key_error)
            QTimer.singleShot(0, self._initial_identity)
        self.setup_capture_keys()
        self.init_settings()
        self._translate()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(150)

    def _build(self):
        self.setObjectName("patrolRoot")
        body = ConsoleSurface()
        body.setObjectName("patrolShell")
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QtWidgets.QFrame()
        header.setObjectName("header")
        bar = QHBoxLayout(header)
        bar.setContentsMargins(17, 11, 15, 11)
        bar.setSpacing(8)
        self.brand_icon = QLabel()
        policy = QtWidgets.QSizePolicy.Policy
        self.brand_icon.setSizePolicy(policy.Fixed, policy.Fixed)
        self.brand = QLabel()
        self.brand.setObjectName("brandName")
        self.brand.setSizePolicy(policy.Expanding, policy.Preferred)
        bar.addWidget(self.brand_icon)
        bar.addWidget(self.brand)
        self.tool_group = QWidget()
        controls = QHBoxLayout(self.tool_group)
        controls.setContentsMargins(14, 0, 2, 0)
        controls.setSpacing(9)
        self.build_tools(controls)
        self.tools.setProperty("menuButton", True)
        bar.addWidget(self.tool_group, 1)
        self.header_divider = QtWidgets.QFrame()
        self.header_divider.setObjectName("headerDivider")
        self.header_divider.setFixedSize(1, 23)
        bar.addWidget(self.header_divider)
        layout.addWidget(header)

        self.mode_switch = ModeSwitch(self)
        self.run, self.manual = self.mode_switch.auto, self.mode_switch.manual
        self.run.clicked.connect(lambda: self._choose_mode("auto"))
        self.manual.clicked.connect(lambda: self._choose_mode("manual"))
        self.capture, self.cancel_editor, self.takeover = (QPushButton() for _ in range(3))
        self.capture.clicked.connect(self._toggle_preview)
        self.cancel_editor.clicked.connect(self._cancel_editor)
        self.takeover.clicked.connect(self._takeover)
        self.capture.setObjectName("previewButton")
        self.takeover.setObjectName("takeover")
        for widget in (self.capture, self.cancel_editor, self.mode_switch, self.takeover):
            if widget is not self.mode_switch:
                widget.setMinimumHeight(34)
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dashboard = PatrolDashboard(self)
        self.bind_review_controls()
        self.dashboard.folder.clicked.connect(self._open_output)
        # Keep the stop controls reachable even with large display scaling.
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setObjectName("patrolWorkspace")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll.setMinimumSize(300, 240)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.viewport().setAutoFillBackground(False)
        page = QWidget()
        self.scroll.setWidget(page)
        page.setAutoFillBackground(False)
        workspace = QVBoxLayout(page)
        workspace.setContentsMargins(15, 9, 15, 12)
        workspace.setSpacing(10)
        layout.addWidget(self.scroll, 1)
        workspace.addWidget(self.dashboard, 1)
        self.settings_area = QWidget()
        self.settings_area.setObjectName("settingsArea")
        settings = QVBoxLayout(self.settings_area)
        settings.setContentsMargins(0, 0, 0, 0)
        settings.setSpacing(0)
        workspace.addWidget(self.settings_area)
        self.classic = self.build_client_controls()
        self.panel = PatrolPanel(self.profile, self, client_controls=self.classic)
        self.dashboard.authority_row.addWidget(self.panel.run_mode_box)
        self.panel.attach_vitals(self.dashboard)
        self.panel.spin_seconds.valueChanged.connect(self._tick)
        timer_box = getattr(self.panel, "cb_timer", None)
        if timer_box is not None:
            timer_box.toggled.connect(self._tick)
        self.panel.radio_execute.toggled.connect(self._sync)
        self.panel.annotation_requested.connect(self._annotate)
        atlas_signal = getattr(self.panel, "atlas_changed", None)
        if atlas_signal is not None:
            atlas_signal.connect(self._on_atlas_changed)
        self.panel.live_changed.connect(self._live_timer.start)
        self.panel.pet_template_requested.connect(self.open_pet_templates)
        self.panel.job_changed.connect(self._sync)
        self.panel.job_tabs.currentChanged.connect(self._clear_annotation_note)
        self.panel.env_tabs.currentChanged.connect(self._clear_annotation_note)
        settings.addWidget(self.classic if self._cn else self.panel)
        self.mode_controls = self.mode_switch
        commands = QtWidgets.QFrame()
        commands.setObjectName("commands")
        self.commands = QtWidgets.QGridLayout(commands)
        self.commands.setContentsMargins(16, 10, 16, 10)
        self.commands.setHorizontalSpacing(10)
        self.commands.setVerticalSpacing(8)
        self.set_compact_commands(False)
        layout.addWidget(commands)
        for button in self.findChildren(HotkeyButton):
            button.setProperty("patrolKey", True)
            button.setStyleSheet("")
        self.appearance = AppearanceBar(self, remember=self._remember)
        self.appearance.setSizePolicy(policy.Maximum, policy.Preferred)
        bar.addWidget(self.appearance)

    def set_compact_commands(self, compact):
        """Move the original command widgets without changing their actions or locks."""
        grid = self.commands
        d = self.dashboard
        for button in (self.capture, self.cancel_editor, self.mode_controls, d.authority, d.note, self.takeover):
            grid.removeWidget(button)
        grid.setColumnStretch(3, 0 if compact else 1)
        if compact:
            grid.addWidget(self.mode_controls, 0, 0, 1, 2)
            grid.addWidget(d.authority, 1, 0, 1, 2)
            grid.addWidget(d.note, 2, 0, 1, 2)
            grid.addWidget(self.capture, 3, 0)
            grid.addWidget(self.cancel_editor, 3, 0)
            self._place_compact_stop()
        else:
            grid.addWidget(self.capture, 0, 0)
            grid.addWidget(self.cancel_editor, 0, 0)
            grid.addWidget(self.mode_controls, 0, 1)
            grid.addWidget(d.authority, 0, 2)
            grid.addWidget(d.note, 0, 3)
            grid.addWidget(self.takeover, 0, 4)

    def _place_compact_stop(self):
        grid = self.commands
        split = not (self.capture.isHidden() and self.cancel_editor.isHidden())
        pos = (3, 1, 1, 1) if split else (3, 0, 1, 2)
        index = grid.indexOf(self.takeover)
        if index >= 0:
            if grid.getItemPosition(index) == pos:
                return
            grid.removeWidget(self.takeover)
        grid.addWidget(self.takeover, *pos)

    def _is_protected_pause(self) -> bool:
        return (
            self.plan is not None
            and self.state == "paused"
            and self.reason not in _SAFE_PAUSE_REASONS
        )

    def _can_edit_map(self) -> bool:
        if (
            self._closing
            or self._scan_mode or self._deferred_args
            or self._locked
            or self._support_blocked
            or self._route.active
            or self._annotation is not None
            or self._pending is not None
            or self.state in ("stopping", "annotation_stopping")
        ):
            return False
        return not self._is_protected_pause()

    def _apply_panel_lock(self, locked: bool, *, allow_map: bool = False) -> None:
        setter = getattr(self.panel, "set_session_locked", None)
        if callable(setter):
            editable = (allow_map and not self._cn and not self._global_stopping
                        and self.state in {"running", "manual_active", "manual_waiting", "paused"})
            if self._cn:
                editable = (self.transport.busy and self.state == "running" and self._active_mode in ("auto", "manual")
                            and not self._global_stopping and not self._locked and not self._closing)
            setter(locked, allow_map=allow_map, allow_live=editable)
        else:
            self.panel.setEnabled(not locked)

    def _reset_round_state(self) -> None:
        self._live_timer.stop()
        self._support = None
        self._support_blocked = False
        self._return_to_manual = False
        self._ann_prev_reason = ""
        self._pending = None
        self._pending_ann = None
        self._user_pause_requested = False
        self._auto_elapsed = 0.0
        self._manual_focused = None
        self._manual_feedback = None
        self._manual_gate = None
        self._manual_buffs = self._manual_throws = 0
        self._manual_vitals = (None, None)
        self._atlas_error = ""
        self._annotation_error = ""

    def _language(self, code):
        if i18n.set_language(code):
            self._translate()

    def _switch(self):
        name = self.profile_box.currentData()
        if name == "mscw_classic":
            if not self._cn:
                name = self.profile
            elif config.get("last_mscw_layout") == "mscw_modern":
                name = "mscw_modern"
        self._request_profile(name)

    def _request_profile(self, name):
        if (
            name != self.profile and self.profile_box.isEnabled() and not self._manager
            and not self.transport.busy
            and not self.plan
            and self._annotation is None
            and self._pending is None
            and not self._locked
        ):
            self._stop_preview()
            self.profile_changed.emit(name)
        self.reset_selectors()

    def _translate(self):
        translate_qt_dialogs(i18n.current_language)
        self.translate_tools()
        self.appearance.translate()
        if self._route.dialog is not None:
            self._route.dialog.retranslate_ui()
        if self._cn:
            self.classic.translate()
        self.setWindowTitle(f"{label('title')}   ·   V{__version__}")
        d = self.dashboard
        d.tabs.setTabText(1, label("log"))
        d.folder.setText(label("folder"))
        d.review.setText(label("review_short"))
        d.mark.setText(label("mark_short"))
        d.mark.setToolTip(label("mark_tip"))
        from src.gui.patrol_evidence import live_layer_tip
        d.layers.setToolTip(live_layer_tip())
        d.layers.setAccessibleName(label("show_evidence"))
        d.target_title.setText(label("target"))
        self._sync()
        self._paint_preview()

    def _sync(self):
        annotating = self._annotation is not None
        starting = self._scan_mode is not None or self._deferred_args is not None
        switching = starting or self._route.active or self._pending is not None or self.state in ("stopping", "annotation_stopping")
        busy = annotating or self.transport.busy or self.state in _WORKING | {"stopping"}
        # Keep the thumb on the current side until that worker releases its
        # keys. Clearing it during the handoff would skip the slide animation.
        active_mode = self._active_mode if busy and not annotating and not self._locked else None
        panel_locked = busy or self.plan is not None or self._locked or self._closing or switching
        allow_map = (
            panel_locked
            and (self.plan is not None or (self._cn and self.classic.can_edit_running()))
            and not annotating
            and not switching
            and not self._locked
            and not self._closing
            and not self._support_blocked
            and not self._is_protected_pause()
        )
        self._apply_panel_lock(panel_locked, allow_map=allow_map)
        self.dashboard.hp.sync_threshold()
        self.dashboard.mp.sync_threshold()
        self.profile_box.setEnabled(not panel_locked)
        self.layout_box.setEnabled(not panel_locked)
        self.templates.setEnabled(not panel_locked)
        self.sample_player.setEnabled(not panel_locked and not self.panel._spec.error)

        can_mode = not (self._locked or self._support_blocked or annotating or switching
                        or self._closing)
        if self._cn:
            self._available = self.classic.available and not self._asset_error and not self.panel._spec.error
            can_start = self._available and not self._offline and not panel_locked
            self.panel.run_mode_box.setEnabled(can_start)
            if not panel_locked and (not self._available or self._entry.key_error) and self.panel.radio_execute.isChecked():
                self.panel.radio_read_only.setChecked(True)
            self.panel.radio_execute.setEnabled(can_start and not self._entry.key_error)
            available = can_mode and can_start and self.classic.selected_mode() is not None
            switch = not self._route.active and self.classic.can_pause()
            self.run.setEnabled(available or (switch and self.classic.manual))
            self.manual.setEnabled(available or (switch and not self.classic.manual))
        else:
            can_mode = can_mode and not self.panel.pending_job
            self.run.setEnabled(can_mode and self._available)
            self.run.setToolTip(label("sample_manual_hint") if self._missing_poses() else "")
            self.manual.setEnabled(can_mode and self._available)
        self.run.setText(label("auto_mode"))
        self.manual.setText(label("manual_start"))
        self.mode_switch.key.setText(self._hotkeys.get("toggle", "").upper())
        self.mode_switch.key.setVisible(bool(self._hotkeys))
        self.mode_switch.display(active_mode if self._cn else active_mode or self._scan_mode)
        self.cancel_editor.setVisible(annotating)
        self.cancel_editor.setText(label("annotation_cancel"))
        self.cancel_editor.setEnabled(annotating and not self._locked and self.state != "annotation_stopping")
        # Both workers already deliver frames. Even manual assist checks HP and
        # warnings on fresh frames. Never start a second grabber or suspend those checks.
        required = active_mode in ("auto", "manual") and not self._global_stopping
        self.capture.setEnabled(not busy and not switching and not self._locked and not self._closing)
        self.capture.setVisible(required or (not busy and not switching))
        self.capture.setToolTip(label("capture_required" if required else "capture_hint"))
        if self.appearance.compact:
            self._place_compact_stop()
        can_stop = busy or starting or bool(self.plan) or self._monitor
        self.takeover.setEnabled((can_stop and not self._locked and not self._global_stopping) or (not busy and self._locked))
        stop_key = self._hotkeys.get("stop", "").upper()
        self.takeover.setText(label("ack") if self._locked and not busy else
                              "  ".join(filter(None, (label("takeover"), stop_key))))
        captions = (label("preview_on"), label("preview_off"))
        caption = captions[1 if required or self._monitor else 0]
        title = "  ".join(filter(None, (caption, self.capture_key)))
        if title != self.capture.text():
            # Both labels need the same footprint, or the safety message reflows
            # and steals height from the workspace when capture starts.
            self.capture.setText(title)
            width = self.capture.fontMetrics().horizontalAdvance
            padding = max(map(width, captions)) - width(caption)
            self.capture.setMinimumWidth(self.capture.sizeHint().width() + padding)

        d = self.dashboard
        identity = self._identity
        if identity:
            status = "" if identity.matched else label("identity_unverified")
            if self._offline and not self._cn:
                status = label("offline_tag")
            d.identity.setText("   ·   ".join(filter(None, (status, identity.job_text, identity.name))))
        else:
            d.identity.clear()
        d.identity.setVisible(self.appearance.compact and bool(d.identity.text()))
        d.identity.setToolTip(d.identity.text())
        d.folder.setEnabled(self.output is not None and self.output.is_dir())
        d.review.setEnabled(not (busy or self._locked or self._closing or switching))
        d.efficiency.open_history.setEnabled(d.review.isEnabled())
        self.preview_meter.sync()
        can_mark = ((active_mode in ("auto", "manual") and self.state == "running")
                    or (active_mode == "manual" and self.state == "manual_active"))
        d.mark.setVisible(self._recording_clips and can_mark)
        d.folder.setToolTip(str(self.output or ""))
        live = self.plan.execute if self.plan else self.panel.radio_execute.isChecked()
        in_manual = self._active_mode == "manual" and self.state in _MANUAL_WORKING
        frozen = in_manual and not self._manual_focused and self._picture is not None
        d.tabs.setTabText(0, self._preview_badge() or label("last_frame" if frozen else "live"))
        if annotating:
            d.caption.setText(label("annotation_read"))
        elif in_manual:
            d.caption.setText(label("manual_mode") + "  ·  " + label("execute" if live else "read"))
        else:
            d.caption.setText(label("decision") + "  ·  " + label("execute" if live else "read"))
        tone(d.caption, "warn" if live and not annotating else "normal")
        tone(d.note, "warn" if self._locked or live or self._asset_error else "read")
        decision_role = "normal"
        if self._locked or self.state == "failed":
            decision_role = "error"
        elif self.state == "manual_active":
            decision_role = "info"
        elif self.state in ("paused", "stopping", "annotation_stopping", "manual_waiting", "manual_starting"):
            decision_role = "warn"
        tone(d.decision, decision_role)

        if self._cn:
            self.sync_hud()
            if self._scan_mode:
                d.decision.setText(label("identifying"))
                d.detail.setText(label("identity_pending"))
            elif self._deferred_args and self.classic.mode == "execute":
                d.decision.setText(label("focus_delay"))
                d.detail.setText(label("focus_once"))
            self._paint_recovery()
            self._tick()
            return
        if in_manual:
            d.feedback_title.setText(label("manual_feedback" if live else "manual_feedback_mock"))
            d.feedback.setText(feedback_text(self._manual_feedback) if self._manual_feedback else "—")
            d.feedback.setToolTip(self._manual_feedback or "")
            d.recent_title.setText(label("manual_recent"))
            d.recent.setText(label("assist_counts", buffs=self._manual_buffs, throws=self._manual_throws)
                             if self._manual_buffs or self._manual_throws else "—")
            d.target_title.setText(label("manual_helpers"))
            helpers = self.panel.manual_helpers(self.plan.job, self.plan.disabled_buffs,
                                               self.plan.jump_macros) if live else ""
            d.target.setText(helpers or "—")
            d.target.setToolTip(helpers)
            heading = self.state
            if self._manual_gate in _FRAME_CHECKS:
                heading = "manual_verifying"
            elif self._manual_focused:
                if not live:
                    heading = "manual_reading"
                elif not helpers:
                    heading = "manual_mode"
                elif self._manual_gate == "not_armed":
                    heading = "manual_release"
            d.decision.setText(label(heading))
            if heading == "manual_verifying":
                detail = label("manual_verifying_detail")
            elif heading == "manual_release":
                detail = label("macro_release")
            elif self.reason:
                detail = self._why()
            elif self._manual_record_failed and self._manual_focused:
                detail = label("manual_record_failed")
            elif self._annotation_note:
                key, fields = self._annotation_note
                detail = label(key, **fields)
            elif self._manual_focused and not helpers:
                detail = label("manual_active_empty" if live else "manual_active_read")
            else:
                detail = label(self.state + "_detail")
            d.detail.setText(detail)
            d.detail.setToolTip(self.reason or detail)
            self._paint_vitals(*self._manual_vitals)
        else:
            d.target_title.setText(label("target"))
            d.target.setToolTip("")
            simulated = self._last_plan and not self._last_plan.execute
            d.feedback_title.setText(label("mock" if simulated else "feedback"))
            d.recent_title.setText(label("recent_mock" if simulated else "recent"))
            d.recent.setText(self._recent_text())
            if self.state == "running" and self._decision:
                self._show_decision(self._decision)
            else:
                d.decision.setText(label(self.state))
                if self._support_blocked and not self._locked:
                    detail = self._problem or label("support_invalid")
                elif self.reason:
                    detail = self._why()
                elif annotating:
                    detail = label("annotation_hint") if self._hide == "check_hide" else self._annotation.target.character
                elif self._annotation_note:
                    key, fields = self._annotation_note
                    detail = label(key, **fields)
                elif self.state == "await_focus":
                    detail = label("await_focus_detail")
                else:
                    detail = label("standby" if not busy else "preparing")
                d.detail.setText(detail)
                d.detail.setToolTip(self.reason or detail)
                self._paint_vitals(None, None)
                d.target.setText("—")
            if self._execution:
                self._show_execution(self._execution)
            else:
                d.feedback.setText("—")
        if self._scan_mode:
            d.decision.setText(label("identifying"))
            d.detail.setText(label("identity_pending"))
        elif self._deferred_args:
            d.decision.setText(label("focus_delay"))
            d.detail.setText(label("focus_once"))
        elif not self._available:
            d.decision.setText(label("uncalibrated"))
            d.detail.setText(label("no_jobs"))
        elif self.panel.pending_job and not self._offline:
            d.decision.setText(label("sample_actions_pending"))
            d.detail.setText(label("sample_player"))
            d.detail.setToolTip(d.detail.text())
        elif (self._sample_notice() and not busy and not self.plan and not self._locked
              and not self._annotation_note and self.state in ("ready", "failed")
              and (not self._problem or self._problem == self._sample_notice())):
            if identity.job not in self.panel.preset_characters:
                d.decision.setText(label("uncalibrated"))
            else:
                d.decision.setText(label("sample_manual" if identity.matched else "sample_pending"))
            d.detail.setText(f"{identity.name}  ·  {identity.job_text}")
            d.detail.setToolTip(d.detail.text())
        note = self._notice(live, busy, in_manual)
        if self.preview_meter.session is not None and not (busy or self._asset_error or self._problem):
            from src.gui.patrol_efficiency import text as efficiency_text

            d.caption.setText(efficiency_text("preview") + "  ·  " + efficiency_text("dry"))
            d.decision.setText(efficiency_text("preview_paused" if self.preview_meter.paused else "preview_timer"))
            d.detail.setText(efficiency_text("preview_passive"))
            d.detail.setToolTip(d.detail.text())
            note = efficiency_text("preview_session")
            tone(d.caption, "normal")
            tone(d.decision, "info")
            tone(d.note, "read")
        d.note.setText(note)
        d.note.setToolTip(note)
        self.sync_hud()
        self._paint_recovery()
        self._tick()

    def _paint_recovery(self):
        reason = self._recovery_reason
        if not reason or self._locked or self._global_stopping or self.state == "stopping":
            return
        d = self.dashboard
        mode = label("manual_mode" if self._active_mode == "manual" else "auto_mode")
        detail = label("cn_rsn_" + reason) if self._cn else reason
        if detail == "cn_rsn_" + reason or detail == reason:
            detail = label(reason)
        if detail == reason:
            if reason in ("stale_capture", "stale_frame", "stale_result", "capture_gap",
                          "stalled", "expired", "warning_ocr_pending", "invalid_frame"):
                detail = label("recovery_image")
            elif reason.startswith(("patrol_bounds_", "home_return_", "platform_", "transfer_")):
                detail = label("recovery_platform")
        d.decision.setText(label("recovery_wait"))
        tone(d.decision, "warn")
        d.detail.setText(f"{mode}  ·  {detail}")
        d.detail.setToolTip(reason)
        for field in (d.feedback, d.recent, d.target):
            field.setText("—")
            field.setToolTip("")
        self._paint_vitals(None, None)
        d.note.setText(label("recovery_hint", mode=mode))
        d.note.setToolTip(d.note.text())
        d.tabs.setTabText(0, label("recovery_frame"))

    def _paint_vitals(self, hp: float | None, mp: float | None) -> None:
        d = self.dashboard
        for gauge, name, val in ((d.hp, "HP", hp), (d.mp, "MP", mp)):
            gauge.setValue(round(val) if val is not None else 0)
            gauge.setFormat(name + ("  —" if val is None else f"  {val:.0f}%"))

    def _missing_poses(self):
        who = self._identity
        return bool(who and who.matched and not who.poses_ready)

    def _sample_notice(self):
        who = self._identity
        if self._cn or self._offline or not who or not who.name or not who.job:
            return ""
        if who.job in self.panel.pending_jobs and not self.panel.skill_override:
            return label("sample_verified_only" if who.matched else "sample_identity_only")
        if not who.matched:
            return label("sample_start_hint" if who.job in self.panel.sample_characters() else "sample_unsupported")
        return label("sample_manual_hint") if self._missing_poses() else ""

    def _notice(self, live, busy, in_manual=False):
        if not self._available:
            return label("no_profile_assets")
        if self._locked:
            return label("manual")
        if self._pending and self._pending[0] == "reload":
            return label("live_reload")
        if not busy and self.reason == "health" and self._final:
            from src.gui.patrol_health import outcome
            if message := outcome(self._final.get("health_exit")):
                return message
        if self._hide == "check_hide":
            return label(self._hide)
        if self._annotation is not None:
            return label("annotation_hint")
        if self._problem:
            return self._problem
        if self._annotation_error:
            return self._annotation_error
        if self._atlas_error:
            return self._atlas_error
        if self._hide:
            return label(self._hide)
        if in_manual:
            return label("manual_live_note" if live else "manual_read_note")
        if self.plan and not busy:
            return label("paused_live" if self.plan.execute else "paused_tip")
        if self._entry and self._entry.key_error:
            return self._entry.key_error
        if self.panel.pending_job:
            return label("sample_no_input")
        if not busy and not self.plan and self._sample_notice():
            return self._sample_notice()
        if live:
            return label("live_guard" if busy else "armed")
        return label("notice")

    def _why(self):
        explain = label(self.reason)
        return self.reason if explain == self.reason else f"{explain}  ·  {self.reason}"

    def _log(self, text):
        stamp = datetime.now().strftime("%H:%M:%S")
        logger.info("%s", text.rstrip())
        self.dashboard.history.appendPlainText(f"{stamp}  {text.rstrip()}")

    def _open_output(self):
        if self.output and self.output.is_dir():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.output)))

    def _interlock_active(self) -> bool:
        return bool(context.is_running or context.is_paused or context.lie_detector_active)

    def _clear_annotation_note(self):
        if self._annotation_note:
            if self._annotation_note[0] == "annotation_failed":
                self._problem = ""
                self._annotation_error = ""
            self._annotation_note = None
            self._sync()

    def _apply_live_changes(self, *, transition=False):
        """Commit a validated snapshot, never re-arm a stopped or unfocused session."""
        self._live_timer.stop()
        if self._cn:
            if self._active_mode and self.state == "running" and not self._global_stopping:
                self.classic.apply_live()
            return
        old = self.plan
        if (not old or self._locked or self._global_stopping or self._closing or self._ending
                or self._annotation or self._support_blocked or self._is_protected_pause()):
            return
        try:
            new = Round.prepare(self.profile, self.panel.arguments()).without_edit_bounds()
            if any(getattr(old, field) != getattr(new, field) for field in (
                    "profile", "job", "character", "execute", "duration", "stationary", "atlas_path")):
                raise ValueError("Session identity or route changed")
            if new == old:
                return
            manual_changed = old.manual_arguments() != new.manual_arguments() or old.record_mode != new.record_mode
        except (ValueError, KeyError, OSError, TypeError, yaml.YAMLError) as exc:
            self._problem = f"{label('live_invalid')}  ·  {exc}"
            self._log(self._problem)
            self._pending = None
            if self.transport.busy and not transition and self.state != "stopping":
                self._request("pause")
            elif not self.transport.busy:
                self.plan = None
                self._reset_round_state()
                self.state = "failed"
                self._sync()
            return
        self.plan = self._last_plan = new
        if transition or self.state == "stopping" or self._pending:
            return
        if not self.transport.busy:
            self._log(label("live_applied"))
            self._sync()
            return
        if self._active_mode == "manual" and not manual_changed:
            self._log(label("live_manual"))
            return
        if self._active_mode == "auto" and not old.requires_reload(new):
            send = getattr(self.transport, "update_settings", None)
            if send and send(new.live_settings()):
                return
        # Bindings, callbacks and detectors are constructed together. Rebuild only
        # after the prior actor has released its keys and returned a valid receipt.
        self._log(label("live_reload"))
        self._pending = ("reload", None)
        self._request("pause")

    def _on_atlas_changed(self, text: str) -> None:
        if self._cn:
            self.classic.change_atlas(text)
            return
        if self.plan is None or not self._can_edit_map():
            return
        try:
            new_plan = self.plan.with_atlas(text)
        except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
            self.panel.show_atlas(self.plan.atlas_path)
            self._atlas_error = f"{label('atlas_invalid')}  ·  {exc}"
            self._log(self._atlas_error)
            self._sync()
            return
        self.plan = new_plan
        self.panel.show_atlas(new_plan.atlas_path)
        self._atlas_error = ""
        cleaned = text.strip()
        self._log(label("atlas_updated", file=Path(cleaned).name) if cleaned else label("atlas_cleared"))
        if self.transport.busy and self._active_mode == "auto":
            # Never let an old map authorize another command while changing
            # the plan. The next automatic segment validates and loads it.
            self._pending = ("manual", None)
            self._user_pause_requested = False
            self._request("pause")
            return
        self._sync()

    def _annotate(self, mode):
        if self._cn:
            self.classic.edit_range(mode)
            return
        if not self._can_edit_map():
            return
        self._annotation_note = None
        try:
            if self._interlock_active():
                raise ValueError(label("interlock"))
            args = self.panel.annotation_arguments()
            if args[:1] != ["--annotate-only"]:
                raise ValueError(label("annotation_failed"))
            target = parse_annotation(args[1:])
            if target.profile != self.profile or target.floor_strategy != mode:
                raise ValueError(label("annotation_failed"))
            if self.plan is not None and (target.job != self.plan.job or target.character != self.plan.character):
                raise ValueError(label("annotation_failed"))
        except (ValueError, TypeError) as exc:
            self._problem = str(exc)
            self._log(self._problem)
            self._sync()
            return
        if self.transport.busy:
            self._pending = ("annotate", mode)
            self._pending_ann = (target, args)
            self._user_pause_requested = False
            self._request("pause")
            return
        # Editing from a deliberate pause must never re-arm manual assists.
        self._launch_annotation(target, args, return_to_manual=False)

    def _launch_annotation(self, target: AnnotationArgs, args: list[str], *,
                           return_to_manual: bool, prev_reason: str = "") -> None:
        if self._closing or self._locked or self.transport.busy or self._annotation is not None:
            return
        launch_args = append_resume_support(
            args,
            self._support if (self.plan is not None and not self._support_blocked) else None,
        )
        self._annotation = _Annotation(target)
        self._return_to_manual = return_to_manual
        self._ann_prev_reason = prev_reason
        self._active_mode = None
        self.state, self.reason, self._problem, self._annotation_error = "annotation_capture", "", "", ""
        self._log(
            f"{label('annotation_read')}  ·  {target.character}  ·  {tr('patrol_panel.draw_' + target.floor_strategy)}"
            f"  ·  {format_args_for_log(launch_args)}"
        )
        self._sync()
        self._paint_preview()
        try:
            self.transport.start(launch_args)
        except (RuntimeError, OSError, ValueError) as exc:
            if self._annotation is not None:
                self._annotation.error = str(exc)
                self._finished_annotation(1)

    def _initial_identity(self):
        # A single passive read is enough on opening an already running game.
        # If no client is visible, preview/start will retry on demand.
        if (self.isVisible() and self._entry and not self._sampling and not self._scan_mode and not self.plan
                and not self._closing and not self.transport.busy and not self._interlock_active()):
            self._preview_scanning = True
            self._entry.scan()

    def _shortcut(self, action):
        if action == "stop":
            # A physical stop may never acknowledge a safety lock.
            self._stop_all()
            return
        if self._route.active:
            return
        key = self.capture_key.lower() if action == "capture" else self._hotkeys.get("toggle", "")
        if action == "capture" and (not key or self._manager or self._sampling or not self.capture.isEnabled()):
            return
        if (action not in ("toggle", "capture") or self._locked or self._closing
                or QApplication.activeModalWidget() or QApplication.activePopupWidget()
                or any(button.consumes_shortcut(key)
                       for button in self.findChildren(HotkeyButton))):
            return
        if self._entry and not self._entry.accepts_toggle():
            return
        if action == "capture":
            self._toggle_preview()
            return
        if self._cn:
            if self.classic.can_pause() and not self.transport.busy:
                self.classic.pause()
                return
            self._choose_mode("manual" if self.classic.can_pause() and not self.classic.manual else "auto")
            return
        if self._scan_mode:
            self._scan_mode = "manual" if self._scan_mode == "auto" else "auto"
            self._sync()
            return
        if self._deferred_args and self._entry:
            self._entry.cancel()
            self._deferred_args = None
            if self._interlock_active():
                self._entry_failed(label("interlock"))
                return
            self._launch_manual(self.plan, resume_support=self._support or self._initial_support(self.plan),
                                fresh=False)
            return
        self._choose_mode("manual" if self._active_mode == "auto" else "auto")

    def _choose_mode(self, mode):
        if self._route.active or self._sampling or self._manager or not self._available or self._closing or self._locked:
            return
        # The mode switch deliberately has NoFocus, so a click or F8 may
        # arrive before a typed percentage has received editingFinished.
        self.dashboard.hp.commit_threshold()
        self.dashboard.mp.commit_threshold()
        if self._cn:
            button = self.manual if mode == "manual" else self.run
            if button.isEnabled():
                self.classic.choose(mode)
            return
        if self.panel.pending_job:
            return
        if (self._scan_mode or self._deferred_args or self._pending or self._annotation
                or self.state == "stopping" or (self.transport.busy and mode == self._active_mode)):
            return
        if self._entry and not self.plan and not self.transport.busy:
            self.output = None
            if not self.check_assets():
                self._entry_failed(self._asset_error, mode=mode, fallback=("config", "missing"))
                return
            if self._offline:
                self._offline = False
                self._picture = None
                self._paint_preview()
            if self._interlock_active():
                self._entry_failed(label("interlock"), mode=mode, fallback=("starting", "interlock"))
                return
            self._scan_mode = mode
            self._identity = self._target = None
            self.panel.set_identity(None)
            self._problem = ""
            self._preview_scanning = False
            self._sync()
            self._entry.scan()
            return
        if mode == "auto":
            self._run()
        else:
            self._manual()

    def _identified(self, epoch, target, identity, error):
        if (not self._entry or epoch != self._entry.generation or self._closing or self._locked
                or self.plan or self.transport.busy):
            return
        mode, self._scan_mode = self._scan_mode, None
        self._preview_scanning = False
        self._offline = False
        self._read_error = error
        if error:
            self._log(error)
        self.track_character(identity)
        self.panel.set_identity(identity)
        self._preview_scan_due = monotonic() + 2.
        previous, self._identity = self._identity, identity
        self.preview_meter.identify(identity if not error else None)
        if self._cn:
            # The scan has completed. Allow only this synchronous selection
            # before the worker's fresh identity and focus checks.
            self._apply_panel_lock(False)
            if not mode and not error and identity:
                self.classic.identify_job(identity)
            if mode and mode != "edit" and mode != self.classic.selected_mode():
                self._entry_failed(label("cn_cancelled"))
            elif mode:
                self.classic.identified(mode, target, identity, error)
            else:
                self._sync()
            return
        self._sync()  # Release the scan's editing lock before selecting the verified job.
        if (not error and identity and identity.job in self.panel.pending_jobs
                and self.panel.skill_for(identity) == identity.job):
            # A HUD job can select a row. A plate can verify identity. Neither grants actions.
            if mode or not previous or (previous.job, previous.name) != (identity.job, identity.name):
                self._target = None
                self._problem = ""
                self.state = "ready"
                self.panel.select_job(identity.job)
            return
        if error or not identity or not identity.matched:
            if (not error and identity and identity.job in self.panel.preset_characters
                    and self.panel.skill_for(identity) == identity.job):
                self.panel.select_job(identity.job)
            if mode:
                hint = self._sample_notice()
                self._entry_failed(error or hint or label("identity_unmatched" if identity else "identity_missing"),
                                   mode=mode, fallback=(("capture", "startup_error") if error
                                                        else ("nameplate", "unconfirmed")))
            return
        if (not mode and previous and (previous.character, previous.job, previous.poses_ready)
                == (identity.character, identity.job, identity.poses_ready)):
            return
        if not self.panel.bind_character(identity, self._prefs):
            self._entry_failed(label("identity_unmatched"), mode=mode, fallback=("nameplate", "unconfirmed"))
            return
        self._problem = ""
        self._log(label("identity_matched", job=identity.job_text, score=identity.score))
        if mode and self.panel._active_job().identity_job:
            from src.gui.patrol_job_picker import job_display_name
            self._log(label("skill_override", actual=identity.job_text,
                            skill=job_display_name(self.panel._active_job().job)))
        self._sync()
        if mode == "auto" and self._missing_poses():
            self._log(label("sample_manual_hint"))
        if mode:
            self._target = target
            if mode == "auto":
                self._run()
            else:
                self._manual()

    def _initial_support(self, plan):
        if not self._target:
            return None
        from tools.patrol_assist import make_support
        return make_support(plan.profile, plan.job, plan.character, self._target.window,
                            self._target.pid, None, None)

    def _report_entry_failure(self, error, mode, fallback):
        if (not self._entry or self._closing or self._offline or self._annotation is not None
                or not getattr(self.transport, "observation_profile", "")):
            return
        if self._cn:
            if self.classic.mode not in ("read-only", "execute") or error == label("cn_cancelled"):
                return
            mode = "manual" if self.classic.manual else "auto"
        if mode not in ("manual", "auto"):
            return
        if mode == "auto":
            mode = "stationary" if self.panel._active_mode() == "stationary" else "patrol"
        report = getattr(self.transport, "entry_failure", None)
        if report:
            report(mode, self.panel.radio_execute.isChecked(), error, fallback)

    def _entry_failed(self, error, *, mode=None, fallback=("starting", "startup_error")):
        self._report_entry_failure(error, mode or self._active_mode, fallback)
        if self._cn:
            self.classic.message = error
        self._scan_mode = self._deferred_args = self._active_mode = None
        self._problem = error
        self.plan = None
        self._reset_round_state()
        self.state = "failed"
        self._log(error)
        self._sync()

    def _run(self):
        if self._live_timer.isActive() and not self.transport.busy:
            self._apply_live_changes()
            if not self.plan:
                return
        if (self._locked or self._support_blocked or self._closing
                or self._annotation is not None or self._pending is not None
                or self.state in ("stopping", "annotation_stopping")):
            return
        if self.transport.busy:
            if self._active_mode == "auto":
                self._user_pause_requested = True
                self._request("pause")
            elif self._active_mode == "manual":
                self._pending = ("auto", None)
                self._user_pause_requested = False
                self._request("pause")
            return
        try:
            if self._interlock_active():
                raise ValueError(label("interlock"))
            resume = self.plan is not None
            plan = self.plan or Round.prepare(self.profile, self.panel.arguments())
            remaining = self._remaining if resume else plan.duration
            args, output = plan.segment(remaining, resume=resume)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            self._annotation_note = None
            self._problem = str(exc)
            self._report_entry_failure(self._problem, "auto", ("config", "rejected"))
            self._log(self._problem)
            self._sync()
            return
        if not resume:
            self._reset_round_state()
        resume_support = self._support if (resume and not self._support_blocked) else None
        self._launch_auto(plan, remaining, args, output, resume=resume, support=resume_support)

    def _launch_auto(self, plan: Round, remaining: int | None, args: list[str], output: Path, *, resume: bool, support: dict | None = None, reload=False) -> None:
        if self._closing or self._locked or self.transport.busy or self._annotation is not None:
            return
        self._annotation_note = None
        self._stop_preview()
        self.plan, self.output = plan, output
        self._last_plan = plan
        self._active_mode = "auto"
        self._remaining, self._ending = remaining, False
        self._user_pause_requested = False
        self._started = self._final = self._decision = self._execution = None
        self._recent = None
        self._annotation_error = ""
        self.state, self.reason, self._problem, self._hide = "starting", "", "", ""
        if self._entry:
            support = support or self._initial_support(plan)
            if not support:
                self._entry_failed(label("support_missing"))
                return
            self._target = Target(support["window"], support["pid"])
            support = dict(support, foreground_prepared=True)
        args = append_resume_support(self._review_args(args), support)
        self._log(label("resume_auto" if resume else "auto_start") + "  ·  " + format_args_for_log(args))
        self._deferred_args = args
        self._sync()
        # An edit must never steal focus. The new worker checks the previously
        # bound foreground window and yields to manual on any focus loss.
        if self._entry and not reload:
            self._entry.arm(self._target)
        else:
            self._start_focused()

    def _start_focused(self):
        args, self._deferred_args = self._deferred_args, None
        if args is None or self._locked or self._closing or self.transport.busy:
            return
        if self._interlock_active():
            self._entry_failed(label("interlock"))
            return
        if self._cn:
            if not self.classic.accepts_launch(args):
                self._entry_failed(label("cn_cancelled"))
                return
            self.state = "starting"
            self._active_mode = None if self.classic.mode == "edit" else ("manual" if self.classic.manual else "auto")
        self._sync()
        try:
            self.transport.start(args)
            if self._cn:
                self._sync()
                self._paint_preview()
        except (RuntimeError, OSError, ValueError) as exc:
            self._problem = str(exc)
            if self._cn:
                self.classic.message = self._problem
            self._finished(1)

    def _manual(self):
        if self._live_timer.isActive() and not self.transport.busy:
            self._apply_live_changes()
            if not self.plan:
                return
        if (self._locked or self._closing
                or self._annotation is not None or self._pending is not None
                or self.state in ("stopping", "annotation_stopping")):
            return
        if self.transport.busy:
            if self._active_mode == "manual":
                self._user_pause_requested = True
                self._request("pause")
            elif self._active_mode == "auto":
                self._pending = ("manual", None)
                self._user_pause_requested = False
                self._request("pause")
            return
        self.output = None
        try:
            if self._interlock_active():
                raise ValueError(label("interlock"))
            resuming = self.plan is not None
            plan = self.plan or Round.prepare(self.profile, self.panel.arguments())
            plan.manual_arguments()
            if resuming:
                if self._support_blocked:
                    raise ValueError(label("support_invalid"))
                if plan.execute and self._support is None:
                    raise ValueError(label("support_missing"))
                self._launch_manual(plan, resume_support=self._support, fresh=False)
                return
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            self._problem = str(exc)
            self._report_entry_failure(self._problem, "manual", ("config", "rejected"))
            self._log(self._problem)
            self._sync()
            return
        self._reset_round_state()
        self._remaining = plan.duration
        self._last_plan = plan
        self._decision = self._execution = self._recent = None
        self._launch_manual(plan, resume_support=None, fresh=True)

    def _launch_manual(self, plan: Round, *, resume_support: dict | None,
                       fresh: bool, from_focus: bool = False) -> bool:
        if self._closing or self._locked or self.transport.busy or self._annotation is not None:
            return False
        self.output = None
        self._manual_record_failed = False
        try:
            if self._entry and fresh:
                resume_support = self._initial_support(plan)
            args, output = plan.manual_segment()
            args = append_resume_support(self._review_args(args), resume_support)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._entry_failed(str(exc), mode="manual", fallback=("config", "rejected"))
            return False
        if fresh:
            self._annotation_note = None
            self._hide = ""
            self._stop_preview()
        else:
            self._stop_capture_only()
        self.plan, self.output = plan, output
        self._active_mode = "manual"
        self._manual_focused = None
        self._manual_feedback = None
        self._manual_gate = None
        self._manual_buffs = self._manual_throws = 0
        self._manual_vitals = (None, None)
        self._started = None
        self._final = None
        self._ending = False
        self._user_pause_requested = False
        self.state = "manual_starting"
        self.reason = "focus" if from_focus else ""
        self._problem = ""
        prefix = label("focus_to_manual") if from_focus else label("manual_start")
        self._log(prefix + "  ·  " + format_args_for_log(args))
        if self._cn:
            if not self.classic.accepts_launch(args):
                self._entry_failed(label("cn_cancelled"))
                return
            self.state = "starting"
            self._active_mode = None if self.classic.mode == "edit" else ("manual" if self.classic.manual else "auto")
        self._sync()
        try:
            self.transport.start(args)
            if self._cn:
                self._sync()
                self._paint_preview()
        except (RuntimeError, OSError, ValueError) as exc:
            self._problem = str(exc)
            self._finished(1)
            return False
        return True

    def _start_auto_from_transition(self, *, reload=False) -> None:
        if self._closing or self._locked or self.transport.busy or self._annotation is not None or self.plan is None:
            return
        try:
            if self._interlock_active():
                raise ValueError(label("interlock"))
            plan = self.plan
            args, output = plan.segment(self._remaining, resume=True)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            self._problem = str(exc)
            self.state = "paused"
            self._log(self._problem)
            self._sync()
            return
        resume_support = self._support if not self._support_blocked else None
        self._launch_auto(plan, self._remaining, args, output, resume=True, support=resume_support, reload=reload)

    def _request(self, command):
        self._recovery_reason = None
        self.state = "annotation_stopping" if self._annotation else "stopping"
        self.transport.request(command)
        self._route.close()
        self._sync()

    def _cancel_editor(self):
        if self._annotation and self.transport.busy and self.state != "annotation_stopping":
            self._annotation.cancel_requested = True
            self._request("pause")

    def _takeover(self):
        if self._locked and not self.transport.busy:
            self._locked = self._global_stopping = False
            self.state = "paused" if self.plan else "ended"
            self._sync()
            return
        self._stop_all()

    def _stop_all(self):
        if self._locked or self._closing:
            return
        self._recovery_reason = None
        if self._cn:
            self.classic.clear_result()
            self.classic.message = label("takeover")
        if self._entry:
            self._entry.cancel()
        self._scan_mode = self._deferred_args = None
        self._pending = self._pending_ann = None
        self._return_to_manual = self._user_pause_requested = self._preview_scanning = False
        self._monitor = False
        self._global_stopping = True
        self._live_timer.stop()
        if self.transport.busy:
            self._request("global_stop")
            self._stop_view()
            return
        self._stop_view()
        self._end_global_stop()

    def _end_global_stop(self):
        """Run only after the worker has released its keys and exited."""
        self._monitor = self._global_stopping = False
        self._annotation = self._started = None
        self._hide = ""
        self.reason = "global_stop"
        self._problem = ""
        self._stop_preview()
        self._active_mode = self.plan = None
        self._reset_round_state()
        self._remaining = 0
        self.state = "ended"
        self._log(label("ended") + "  " + self._why())
        self._sync()
        self._paint_preview()

    def _packet(self, packet):
        if isinstance(packet, dict):
            if self._route.receive(packet):
                return
            if packet.get("kind") in ("stopping", "human_required", "error", "final",
                                       "annotation_cancelled", "annotation_saved"):
                self._recovery_reason = None
                self._route.close()
            if packet.get("kind") in ("waiting", "resumed"):
                if (not self.transport.busy or not self._active_mode or self._closing or self._locked
                        or self._global_stopping or self._pending or self._annotation or self.state == "stopping"):
                    return
                reason = packet.get("reason")
                if not isinstance(reason, str) or not reason.isidentifier() or len(reason) > 64:
                    return
                if packet["kind"] == "waiting":
                    if self._recovery_reason:
                        return
                    self._recovery_reason = reason
                    self._decision = self._execution = self._recent = self._live_view = None
                    self._manual_vitals = (None, None)
                    self._manual_feedback = None
                    self._log(f"{label('recovery_wait')}  ·  {reason}")
                elif self._recovery_reason == reason:
                    self._recovery_reason = None
                    mode = label("manual_mode" if self._active_mode == "manual" else "auto_mode")
                    self._log(f"{label('recovery_done', mode=mode)}  ·  {reason}")
                self._sync()
                return
            if self._recovery_reason and packet.get("kind") in ("decision", "execution", "assist"):
                return
        if (self._live_maps and self.transport.busy and not self._closing and not self._locked
                and not self._annotation and isinstance(packet, dict)
                and packet.get("kind") == "preview" and packet.get("map_sample")):
            self.map_survey.submit(packet=packet["map_sample"])
        if isinstance(packet, dict) and packet.get("kind") == "efficiency":
            from src.earnings.report import clean_report
            from src.gui.patrol_efficiency import text
            report = clean_report(packet.get("report"))
            if report and report["profile"] == self.profile and self.record_rates.isChecked():
                self.dashboard.efficiency.present(report)
                if report["final"] and packet.get("saved") is False:
                    self._log(text("failed"))
            return
        if isinstance(packet, dict) and packet.get("kind") == "review_mark":
            self._log(label("mark_ok" if packet.get("queued") is True else "mark_failed"))
            return
        if isinstance(packet, dict) and packet.get("kind") == "supply_notice":
            from src.telemetry.supply_watch import NOTICES
            code = packet.get("code")
            if self.transport.busy and code in NOTICES:
                resource = "MP" if packet.get("supply") == "potion_mp" else "HP"
                self._log(f"{resource} · {label(code)}")
            return
        if (self.transport.busy and isinstance(packet, dict)
                and packet.get("kind") in ("stopping", "final", "error")
                and packet.get("reason") == "global_stop"):
            self._global_stopping = True
        if self.transport.busy and isinstance(packet, dict) and packet.get("kind") == "final":
            from src.gui.patrol_health import outcome
            if message := outcome(packet.get("health_exit")):
                self._log(message)
        if self._cn and self.transport.busy:
            try:
                self.classic.receive(packet)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                self.classic.message = str(exc)
                self._request("close")
            return
        if not self.transport.busy:
            return
        if isinstance(packet, dict) and packet.get("kind") == "human_required":
            packet = dict(packet, kind="stopping", reason="human_required")
        if self._annotation is not None:
            if isinstance(packet, dict):
                self._receive_annotation(packet)
            return
        if self.plan is None or self._active_mode is None:
            return
        try:
            if self._active_mode == "manual":
                self._receive_manual(packet)
            else:
                self._receive(packet)
        except (TypeError, KeyError, ValueError, AttributeError, OverflowError) as exc:
            self._pending = None
            self._pending_ann = None
            self._return_to_manual = False
            self._problem = label("bad_packet")
            self._log(f"{self._problem}  {exc}")
            if self._active_mode == "manual":
                self._manual_feedback = None
                self._manual_buffs = self._manual_throws = 0
                self._manual_vitals = (None, None)
            else:
                self._decision = self._execution = self._recent = None
            self._request("close")

    def _receive_annotation(self, packet):
        ann = self._annotation
        kind = packet.get("kind")
        if kind in ("error", "stopping", "annotation_cancelled"):
            reason = "cancelled" if kind == "annotation_cancelled" else packet.get("reason")
            if isinstance(reason, str) and reason:
                ann.reason = reason
                if reason in _LOCKED:
                    self._locked = True
                    self._return_to_manual = False
            if packet.get("message"):
                ann.error = str(packet["message"])
            self.state = "annotation_stopping"
        elif kind == "annotating" and self.state == "annotation_capture":
            self.state = "annotating"
        elif kind == "annotation_saved":
            # The editor may commit just before the GUI requests cancellation.
            try:
                ann.saved = _saved_coordinates(packet, ann.target.floor_strategy)
            except (AttributeError, TypeError, KeyError, ValueError, OverflowError) as exc:
                ann.error = label("bad_packet")
                self._log(f"{ann.error}  ·  {exc}")
            self.state = "annotation_stopping"
        else:
            return
        self._sync()

    def _apply_preview_payload(self, encoded, review=None) -> None:
        raw = decode_preview_bytes(encoded)
        img = QPixmap()
        if img.loadFromData(raw, "JPEG"):
            from src.gui.patrol_evidence import view_for
            self._live_view = (view_for(review, image_size=(img.width(), img.height()))
                               if self.dashboard.layers.isChecked() else None)
            self._picture = img
            self._picture_from_worker = True
            self._paint_preview()

    def _validate_final_packet(self, packet) -> None:
        elapsed = packet["elapsed"]
        if (
            not isinstance(packet.get("hide") or {}, dict)
            or type(elapsed) not in (int, float)
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError("Invalid patrol summary")
        if (packet.get("hide") or {}).get("reason") in ("global_stop", "guard:global_stop"):
            self._global_stopping = True
        if (packet.get("hide") or {}).get("reason") in _LOCKED:
            self.reason = packet["hide"]["reason"]
            self._locked = True
            self._pending = None
            self._pending_ann = None
            self._return_to_manual = False
        self._final = packet

    def _receive_manual(self, packet):
        kind = packet.get("kind")
        if kind in ("recording_error", "final"):
            recording = packet.get("recording")
            if not isinstance(recording, dict):
                recording = {}
            if kind == "recording_error" or recording.get("failed") is True:
                if not self._manual_record_failed:
                    self._manual_record_failed = True
                    self._log(label("manual_record_failed"))
            if kind == "recording_error":
                self._sync()
                return
            dropped = recording.get("dropped")
            if type(dropped) is int and dropped > 0:
                self._log(label("manual_record_dropped", count=dropped))
            elif not self._manual_record_failed and recording.get("captured") == 0:
                self._log(label("manual_record_empty"))
        if kind in ("error", "stopping", "final") and not isinstance(packet.get("reason") or "", str):
            raise ValueError("Invalid stop reason")
        if kind == "error":
            self.reason = packet.get("reason") or self.reason or ""
            if self.reason in _LOCKED:
                self._locked = True
                self._pending = None
                self._pending_ann = None
                self._return_to_manual = False
            self._problem = str(packet.get("message") or label("failed"))
            self._log(self._problem)
            self._sync()
            return
        if kind in ("stopping", "final"):
            self.reason = packet.get("reason") or self.reason
            if self.reason in _LOCKED:
                self._locked = True
                self._pending = None
                self._pending_ann = None
                self._return_to_manual = False
            if kind == "final":
                self._validate_final_packet(packet)
            self.state = "stopping"
            self._sync()
            return
        if self.state == "stopping":
            return
        if kind == "macro_feedback":
            reason, status = packet.get("reason"), packet.get("status")
            if reason == "macro_unsupported":
                return
            mode = packet.get("mode")
            macro = label("macro_" + mode) if mode in ("normal", "high") else ""
            messages = {"armed_reset": label("macro_listen"), "physical_key": label("macro_press"),
                        "macro_flag_missing": label("macro_off"), "read_only": label("macro_preview"),
                        "not_armed": label("macro_release"), "cooldown": label("macro_cooldown"),
                        "buff_lockout": label("macro_buff"), "cancelled": label("macro_cancel")}
            message = messages.get(reason, str(reason))
            if status == "waiting":
                self._manual_gate = reason
                message = label("wait_" + reason)
            elif reason == "not_armed":
                self._manual_gate = reason
            elif reason in ("armed_reset", "trigger_released"):
                self._manual_gate = None
                message = label("macro_listen")
            if status == "safety":
                message = f"{reason} · HP {packet.get('hp', '—')} / {packet['cutoff']}%"
            if status == "config" and packet.get("active"):
                triggers = packet["triggers"]
                message = (f"{triggers['normal']}/{triggers['high']} → "
                           f"{packet['jump_key']} + {packet['attack_key']}").upper()
                self._log(f"{message} · {packet.get('platform')} · {packet.get('trigger_vks')}")
            elif status == "fired":
                message = f"{label('macro_sent')} {packet['jump_key']} + {packet['attack_key']}"
            if packet.get("remaining_ms"):
                message += f" · {packet['remaining_ms']} ms"
            line = "  ".join(filter(None, (macro, message)))
            if status == "waiting":
                self._log("  ".join(filter(None, (line, reason, _focus_diagnostic(packet)))))
            else:
                self._log(line)
            if status != "fired":
                self._manual_feedback = line
            self._sync()
        elif kind == "manual":
            focused = packet.get("focused")
            if type(focused) is not bool:
                raise ValueError("Invalid manual focus state")
            if self._manual_focused != focused:
                self._log(f"manual focused={str(focused).lower()}")
            if self._manual_gate and (not focused or self._manual_gate != "not_armed"):
                self._manual_feedback = None
                self._manual_gate = None
            self._manual_focused = focused
            self.reason = ""
            self.state = "manual_active" if focused else "manual_waiting"
            if not focused:
                self._manual_vitals = (None, None)
            elif "decision" in packet and packet["decision"] is not None:
                self._manual_vitals = extract_vitals(packet["decision"])
            if focused and "preview" in packet and packet["preview"] is not None:
                self._apply_preview_payload(packet["preview"])
            self._sync()
        elif kind == "assist":
            sent = packet.get("sent")
            if not isinstance(sent, str) or not sent.strip():
                raise ValueError("Invalid assist receipt")
            self._manual_feedback = sent
            if sent in ("macro_normal", "macro_high"):
                self._manual_throws += 1
            elif sent.startswith("buff_"):
                self._manual_buffs += 1
            if self._manual_focused and "decision" in packet and packet["decision"] is not None:
                self._manual_vitals = extract_vitals(packet["decision"])
            if self._manual_focused and "preview" in packet and packet["preview"] is not None:
                self._apply_preview_payload(packet["preview"])
            self._sync()
        elif kind == "preview" and self._manual_focused:
            self._apply_preview_payload(packet["jpeg"], packet.get("review"))
        elif kind == "decision" and self._manual_focused:
            if "row" in packet and packet["row"] is not None:
                self._manual_vitals = extract_vitals(packet["row"])
                self._paint_vitals(*self._manual_vitals)

    def _receive(self, packet):
        kind = packet.get("kind")
        if kind == "settings_applied":
            self._log(f"{label('live_applied')}  #{packet.get('frame')}  {packet.get('settings')}")
            return
        if kind in ("error", "stopping", "final") and not isinstance(packet.get("reason") or "", str):
            raise ValueError("Invalid stop reason")
        if kind == "error":
            self.reason = packet.get("reason") or self.reason or ""
            if self.reason in _LOCKED:
                self._locked = True
                self._pending = None
                self._pending_ann = None
                self._return_to_manual = False
            self._problem = str(packet.get("message") or label("failed"))
            self._log(self._problem)
        elif kind in ("stopping", "final"):
            self.reason = packet.get("reason") or self.reason
            if self.reason in _LOCKED:
                self._locked = True
                self._pending = None
                self._pending_ann = None
                self._return_to_manual = False
            if kind == "final":
                self._validate_final_packet(packet)
            self.state = "stopping"
        elif self.state == "stopping":
            return  # Never let queued frames rearm a stopping console.
        elif kind in ("await_focus", "bounds", "warmup", "running"):
            if kind == "running":
                start = float(packet["start"])
                if not math.isfinite(start) or self._started is not None:
                    raise ValueError("Invalid patrol start time")
                self._started = start
                self._monitor = True
            self.state = kind
        elif kind == "preview":
            self._apply_preview_payload(packet["jpeg"], packet.get("review"))
            return
        elif kind == "decision" and self.state == "running":
            self._show_decision(packet["row"])
            return
        elif kind == "execution" and self.state == "running":
            self._show_execution(packet["row"])
            return
        self._sync()

    def _consume_final_support(self, info: dict) -> tuple[bool, str]:
        if "support" not in info or info["support"] is None:
            return False, ""
        if self.plan is None:
            return False, "support_invalid"
        try:
            clean = validate_support(
                info["support"],
                profile=self.plan.profile,
                job=self.plan.job,
                character=self.plan.character,
                expected=self._support,
            )
        except ValueError:
            self._support_blocked = True
            return False, "support_invalid"
        self._support = clean
        return True, ""

    def _finished(self, code):
        if not self.transport.busy:
            self._recovery_reason = None
            self._route.close()
        if self._cn and not self.transport.busy:
            self.classic.finished(code)
            if not self._closing:
                self._paint_preview()
            return
        if self.transport.busy:
            return
        if self._active_mode == "manual" and self.output is not None and not self.output.is_dir():
            self.output = None
        if self._global_stopping and not self._closing and not self._locked:
            self._end_global_stop()
            return
        if self._annotation is not None:
            self._finished_annotation(code)
            return
        if self._live_timer.isActive():
            self._apply_live_changes(transition=True)
        finished_mode = self._active_mode
        pending = self._pending
        pending_ann = self._pending_ann
        user_paused = self._user_pause_requested
        self._active_mode = None
        self._pending = None
        self._pending_ann = None
        self._user_pause_requested = False

        info = self._final or {}
        if self._closing:
            self._return_to_manual = False
            self._support = None
            QTimer.singleShot(0, self.close)
            return
        if finished_mode == "manual":
            cancelled = self._manual_focused is None and not self._final and self.reason == "paused"
            self._started = None
        else:
            cancelled = self._started is None and not self._final and self.reason == "paused"
            if self._started is not None:
                elapsed = max(0.0, float(info.get("elapsed", monotonic() - self._started)))
                self._auto_elapsed += elapsed
                if self._remaining is not None:
                    # Round once across all auto segments, never once per handoff.
                    self._remaining = max(0, self.plan.duration - math.ceil(self._auto_elapsed))
            self._started = None

        if info.get("health_exit"):
            self._hide = ""
        elif self.plan and self.plan.hide_key and self.plan.execute:
            hide = info.get("hide") or {}
            if finished_mode == "auto" or hide:
                self._hide = "hidden" if hide.get("confirmed") or hide.get("reason") == "already_hidden" else "check_hide"

        if cancelled:
            self.reason, self._problem = "cancelled", ""
            self._ending = True
        elif code or not self._final:
            self._problem = self._problem or label("failed")

        support_ok = False
        support_err = ""
        if self._final and not code and not self._locked and not self._ending:
            support_ok, support_err = self._consume_final_support(info)

        deadline_hit = (self._remaining is not None and self._remaining <= 0) or self.reason == "deadline"
        clean_stop = (
            not self._locked
            and not self._ending
            and not self._problem
            and not code
            and bool(self._final)
            and not deadline_hit
            and self.plan is not None
            and self.reason in ("pause", "paused", "focus")
        )

        transition_blocked = False
        if clean_stop:
            if pending is not None:
                action, _payload = pending
                if action == "reload":
                    if self._can_transition(support_ok, support_err):
                        if finished_mode == "auto" and self.reason != "focus":
                            self._start_auto_from_transition(reload=True)
                        else:
                            self._launch_manual(self.plan, resume_support=self._support, fresh=False,
                                                from_focus=self.reason == "focus")
                        return
                    transition_blocked = True
                elif action == "annotate" and pending_ann is not None:
                    if not self._can_transition(support_ok, support_err):
                        transition_blocked = True
                    else:
                        target, args = pending_ann
                        self._launch_annotation(target, args, return_to_manual=True, prev_reason=self.reason)
                        return
                elif action == "manual":
                    if self._can_transition(support_ok, support_err):
                        self._launch_manual(self.plan, resume_support=self._support, fresh=False,
                                            from_focus=(self.reason == "focus"))
                        return
                    transition_blocked = True
                elif action == "auto":
                    if self._can_transition(support_ok, support_err):
                        self._start_auto_from_transition()
                        return
                    transition_blocked = True
            elif finished_mode == "auto" and self.reason == "focus" and not user_paused:
                if self._can_transition(support_ok, support_err):
                    self._launch_manual(self.plan, resume_support=self._support, fresh=False, from_focus=True)
                    return
                transition_blocked = True

        if self.plan and self.plan.execute and not self._locked and not user_paused:
            _notify_windows_stop(self.reason)
        if self._locked:
            self._monitor = False
            self.state = "locked"
            self._return_to_manual = False
            QApplication.alert(self)
        elif self._ending or deadline_hit:
            self.state = "ended"
        elif transition_blocked:
            self.state = "paused"
        else:
            self.state = "paused" if not self._problem else "failed"
        if self.state == "ended" or (self._problem and not transition_blocked):
            self.plan = None
            self._reset_round_state()
        if self._locked and (self._global_stopping or self.reason == "global_stop" or self._remaining == 0):
            self.plan = None
            self._reset_round_state()
        self._log(label(self.state) + "  " + self._why())
        if self._monitor and not self._locked:
            self._start_preview()
        self._sync()
        self._paint_preview()

    def _can_transition(self, support_ok: bool, support_err: str) -> bool:
        if self._interlock_active():
            self._problem = label("interlock")
            self.reason = "interlock"
            return False
        if self._support_blocked or support_err:
            self._problem = label("support_invalid")
            return False
        if self.plan is not None and self.plan.execute and not support_ok:
            self._support_blocked = True
            self._problem = label("support_missing")
            return False
        return True

    def _finished_annotation(self, code):
        ann, self._annotation = self._annotation, None
        return_to_manual = self._return_to_manual
        prev_reason = self._ann_prev_reason
        self._return_to_manual = False
        self._ann_prev_reason = ""
        saved_ok = bool(ann.saved and not code and not ann.error and not ann.reason)
        if self._closing:
            if saved_ok:
                key = "annotation_saved_" + ann.target.floor_strategy
                self._log(f"{label(key, **ann.saved)}  ·  {ann.target.character}")
            QTimer.singleShot(0, self.close)
            return
        self.state, self.reason, self._problem = "ready", "", ""
        if self.plan is not None:
            self.state = "paused"
        if self._locked:
            if self._global_stopping:
                self.plan = None
                self._reset_round_state()
            if ann.saved:
                key = "annotation_saved_" + ann.target.floor_strategy
                self._log(f"{label(key, **ann.saved)}  ·  {ann.target.character}")
            self.state, self.reason = "locked", ann.reason or "human_required"
            QApplication.alert(self)
            self._log(label("locked") + "  " + self._why())
            self._sync()
            self._paint_preview()
            return
        if saved_ok:
            key, fields = "annotation_saved_" + ann.target.floor_strategy, ann.saved
            if self.plan is not None:
                self.plan = self.plan.without_edit_bounds()
        elif ann.reason in ("paused", "cancelled") or (ann.cancel_requested and not ann.error):
            key, fields = "annotation_cancelled", {}
        else:
            key, fields = "annotation_failed", {}
            self._annotation_error = ann.error or (label(ann.reason) if ann.reason else label(key))
        self._annotation_note = (key, fields)
        message = label(key, **fields)
        if self._annotation_error and self._annotation_error != message:
            message += "  ·  " + self._annotation_error
        self._log(f"{message}  ·  {ann.target.character}")

        if return_to_manual and self.plan is not None:
            if self._interlock_active():
                self.state, self.reason = "paused", "interlock"
                self._problem = label("interlock")
                self._log(self._problem)
            elif self._support_blocked:
                self.state, self.reason = "paused", prev_reason or "paused"
                self._problem = label("support_invalid")
                self._log(self._problem)
            elif self.plan.execute and self._support is None:
                self.state, self.reason = "paused", prev_reason or "paused"
                self._problem = label("support_missing")
                self._log(self._problem)
            else:
                self._launch_manual(self.plan, resume_support=self._support, fresh=False,
                                    from_focus=(prev_reason == "focus"))
                return
        self._sync()
        self._paint_preview()

    def _show_decision(self, row):
        self._decision = row
        d = self.dashboard
        d.decision.setText(label(decision_kind(row, self.plan)))
        side = {"left": "←", "right": "→"}.get(row.get("side"), "")
        reason = row.get("reason") or "—"
        detail = tr("patrol_ui.reason_" + reason)
        if detail.startswith("patrol_ui."):
            detail = reason
        d.detail.setText(f"#{row['frame']}   ·   {detail}   {side}")
        d.detail.setToolTip(f"{row.get('phase') or '—'} / {reason}")
        d.target.setText("   ·   ".join(x for x in (row.get("target_species"), row.get("evidence")) if x and x != "none") or "—")
        self._paint_vitals(row.get("hp"), row.get("mp"))

    def _show_execution(self, row):
        kind = execution_kind(row, self._last_plan)
        self._execution = row
        self.dashboard.feedback.setText(f"#{row['frame']}   {feedback_text(kind)}")
        self.dashboard.feedback.setToolTip(str(row.get("sent") or ""))
        if row.get("sent") in ("attack", "macro_normal", "macro_high") or row.get("attack_press_time") is not None:
            self._recent = (row["frame"], kind)
            self.dashboard.recent.setText(self._recent_text())

    def _recent_text(self):
        if not self._recent:
            return "—"
        frame, kind = self._recent
        return f"#{frame}   {feedback_text(kind)}"

    def _start_preview(self):
        if self._cn:
            self.classic.clear_result()
            self._stop_preview()
        if self._offline:
            self._offline = False
            self._identity = self._picture = None
            self._paint_preview()
        try:
            self.source = self.preview_factory()
            self.source.start()
        except Exception as exc:
            self._log(str(exc))
            self.source = None
            self._monitor = False
            if not self._picture_from_worker:
                self._picture = None
            self._problem = self._problem or label("preview_failed")
            self._paint_preview()

    def _stop_capture_only(self):
        self.preview_meter.finish()
        if self._preview_scanning and self._entry:
            self._entry.cancel()
            self._preview_scanning = False
        if self.source:
            self.source.stop()
            self.source = None
        self._seq = -1

    def _stop_preview(self):
        self._stop_capture_only()
        self._picture = None
        self._picture_from_worker = False
        self._paint_preview()

    def _toggle_preview(self):
        if not self.transport.busy:
            self._monitor = not self._monitor
            if self._monitor:
                self._start_preview()
            else:
                self._stop_preview()
                self._stop_view()
            self._sync()

    def _preview_badge(self):
        if self._cn and self._picture_from_worker and self._picture is not None and not self.transport.busy:
            return label("cn_last_frame")
        return ""

    def _paint_preview(self):
        box = self.dashboard.preview
        box.evidence = self._live_view if self._picture_from_worker and self._picture is not None else None
        box.frame_badge = self._preview_badge()
        box.idle = not (self._monitor or self.transport.busy or self._annotation)
        if self._picture is None:
            if not self._available:
                box.setText(label("inspect_hint" if self._cn else "no_jobs"))
            elif self._annotation and not self._monitor:
                box.setText(label("annotation_browser"))
            else:
                box.setText(label("await_frame" if self._monitor or self.transport.busy else "preview_hint"))
        else:
            box.set_frame(self._picture)

    def _clock_display(self) -> str:
        timer_box = getattr(self.panel, "cb_timer", None)
        if self.plan is None:
            if timer_box is not None and not timer_box.isChecked():
                return label("unlimited")
            return clock_text(self.panel.spin_seconds.value())
        if self._remaining is None:
            running_auto = self._active_mode == "auto" and self._started is not None
            elapsed = self._auto_elapsed + (max(0.0, monotonic() - self._started) if running_auto else 0.0)
            if elapsed > 0 or running_auto:
                return label("unlimited_elapsed", time=clock_text(int(elapsed)))
            return label("unlimited")
        elapsed = max(0.0, monotonic() - self._started) if (self._active_mode == "auto" and self._started is not None) else 0.0
        return clock_text(self._remaining - elapsed)

    def _tick(self):
        editor = self._route.dialog
        if editor is not None and editor.theme is not self.appearance.theme:
            editor.apply_theme(self.appearance.theme)
        if not self._cn or not self.classic.row:
            self.dashboard.clock.setText(self._clock_display())
        if self._cn:
            self.hud_fields["offline_save"].setEnabled(self._picture is not None)
        if self.source:
            frame, seq = context.latest_frame, context.latest_frame_seq
            stamp = context.capture_identity(frame, seq) if frame is not None else None
            at, handle = stamp or (None, None)
            if at is None or not 0 <= monotonic() - at <= 2:
                self.preview_meter.tick(None, None, None)
                if not self._picture_from_worker:
                    self._picture = None
                    self._seq = -1
                    self._paint_preview()
            elif seq != self._seq:
                self._seq = seq
                self.preview_meter.tick(frame, at, handle)
                if self._live_maps and self._monitor and not self._offline and not self._closing:
                    self.map_survey.submit(frame)
                if (self._entry and not self._sampling and not self.plan and not self._scan_mode and not self._preview_scanning
                        and not self._locked and monotonic() >= self._preview_scan_due):
                    self._preview_scanning = True
                    self._entry.scan(frame)
                self._picture_from_worker = False
                h, w = frame.shape[:2]
                img = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888)
                self._picture = QPixmap.fromImage(img)
                self._paint_preview()

    def detach_entry(self):
        """Drop the old window identity and hotkey listener before binding a new client."""
        if self._entry:
            self._entry.cancel()
            self._entry.poller.stop()
            self._entry = None
        self._target = self._identity = None
        self._scan_mode = self._deferred_args = None
        self._preview_scanning = False

    def closeEvent(self, event):
        self._closing = True
        self.detach_entry()
        self._pending = None
        self._pending_ann = None
        self._return_to_manual = False
        if self.transport.busy:
            event.ignore()
            self._request("close")
            self._stop_view()
            return
        self._stop_view()
        self._route.close()
        self.save_settings()
        self.timer.stop()
        self.map_survey.close()
        if self._map_dialog is not None:
            self._map_dialog.hide()
            self._map_dialog.deleteLater()
        self._stop_preview()
        self.panel.close()
        super().closeEvent(event)
