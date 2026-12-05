"""
Standalone Timed Buff Micro-Application.
Runs completely independently of the main MSAP engine and screen capture loop,
sharing Profile-scoped buff schedules & keybindings while honoring optional
game-window focus blocking.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Callable, Dict, Optional

from src.capture.win32_window import find_game_window_hwnd
from src.combat.buff_scheduler import TimedBuffEntry, TimedBuffScheduler
from src.combat.loader import CommandBook, CommandBookLoader, JobEntryMeta
from src.core.config import config
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, tr
from src.core.paths import resolve_resource_path
from src.gui.buff_editor import BuffScheduleEditor
from src.gui.hotkey_button import HotkeyButton, format_hotkey_badge
from src.gui.qt_compat import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QIcon,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStatusBar,
    Qt,
    QTimer,
    QVBoxLayout,
    QWidget,
)
from src.gui.theme import apply_dark_theme
from src.input import create_input_controller
from src.input.base import BaseInput
from src.safety.focus_guard import (
    FocusGuard,
    FocusSettleSnapshot,
    TargetFocusGate,
    focus_target_window,
    get_configured_focus_delay_sec,
)

APP_NAME = "MASP_Buffer"
APP_VERSION = "v0.1.0"
APP_AUTHOR = "SRMP"

logger = logging.getLogger("MSAP.BuffApp")


def resolve_app_icon_path() -> Optional[str]:
    """Locate bundled or adjacent icon file for MASP_Buffer if available."""
    for rel in ("resources/icons/MASP_Buffer.ico", "packaging/MASP_Buffer.ico"):
        cand = resolve_resource_path(rel)
        if cand and os.path.exists(cand):
            return cand
    return None


class StandaloneBuffRunner:
    """
    Lightweight background runner for captureless timed buffs.
    Operates independently from global engine state while reusing `TimedBuffScheduler`
    and `FocusGuard` (focus-loss blocks keys only, auto-resumes on refocus).
    """

    def __init__(
        self,
        input_ctrl: Optional[BaseInput] = None,
        scheduler: Optional[TimedBuffScheduler] = None,
        hwnd_resolver: Optional[Callable[[], int]] = None,
        on_status_changed: Optional[Callable[[], None]] = None,
        focus_probe: Optional[Callable[[int, int], bool]] = None,
    ) -> None:
        self.input_ctrl: BaseInput = input_ctrl or create_input_controller()
        if hasattr(self.input_ctrl, "set_input_blocker"):
            self.input_ctrl.set_input_blocker(self.is_input_blocked)
        self.scheduler: TimedBuffScheduler = scheduler or TimedBuffScheduler()
        self.hwnd_resolver: Optional[Callable[[], int]] = hwnd_resolver
        self.on_status_changed = on_status_changed
        self._focus_probe = focus_probe

        self.command_book: Optional[CommandBook] = None
        self.focus_guard: Optional[FocusGuard] = None
        self._target_hwnd: int = 0
        self._explicit_hwnd: Optional[int] = None
        self._focus_blocked: bool = False
        self._buff_focus_blocked: bool = False
        self._is_running: bool = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_hwnd_probe_time: float = 0.0
        self._focus_gate = TargetFocusGate(
            hwnd_resolver=self._resolve_gate_hwnd,
            focus_probe=focus_probe,
        )

    def _resolve_gate_hwnd(self) -> int:
        if self._explicit_hwnd is not None:
            return int(self._explicit_hwnd)
        return self.resolve_target_hwnd()

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def focus_blocked(self) -> bool:
        return bool(self._focus_blocked and self._is_running)

    @property
    def target_hwnd(self) -> int:
        return self._target_hwnd

    def is_buff_focus_blocked(self) -> bool:
        """True while running and target window has not settled continuous focus for focus_delay_ms."""
        if not self._is_running:
            return False
        return bool(self._buff_focus_blocked)

    def get_focus_settle_snapshot(self) -> FocusSettleSnapshot:
        """Return latest target-window presence and continuous focus settle countdown."""
        return self._focus_gate.last_snapshot

    def is_input_blocked(self) -> bool:
        """True while running with focus-guard enabled and game window out of focus."""
        if not self._is_running:
            return False
        if not bool(config.get("safety.focus_guard.enabled", True)):
            return False
        return bool(self._focus_blocked)

    def resolve_target_hwnd(self) -> int:
        """Locate configured target game window HWND (returns 0 if unavailable)."""
        if self.hwnd_resolver is not None:
            try:
                self._target_hwnd = int(self.hwnd_resolver() or 0)
            except Exception:
                self._target_hwnd = 0
            return self._target_hwnd

        title_q = str(config.get("window.title", "") or "")
        proc_q = str(config.get("window.process", "") or "")
        hwnd = int(find_game_window_hwnd(title_q, proc_q) or 0)
        self._target_hwnd = hwnd
        return hwnd

    def load_job(self, job_id: str, persist: bool = False) -> Optional[CommandBook]:
        """Load CommandBook for `job_id` so job presets can be imported in standalone mode."""
        entries = CommandBookLoader.list_job_entries()
        chosen = next((e for e in entries if e.job_id == job_id), None)
        if chosen is None and entries:
            chosen = entries[0]
        if chosen is None:
            return None

        cb = CommandBookLoader.load(chosen.file_path, input_controller=self.input_ctrl)
        if cb is not None:
            self.command_book = cb
            if persist:
                config.save_user_override("combat.active_job", chosen.job_id)
        return cb

    def _on_focus_block_changed(self, blocked: bool) -> None:
        self._focus_blocked = bool(blocked)
        if self.on_status_changed is not None:
            try:
                self.on_status_changed()
            except Exception:
                pass

    def _attach_focus_guard(self, hwnd: int) -> None:
        if hwnd <= 0 or not bool(config.get("safety.focus_guard.enabled", True)):
            return
        guard = FocusGuard(
            target_hwnd=hwnd,
            release_keys_callback=self.input_ctrl.release_all,
            sound_feedback=bool(config.get("safety.focus_guard.sound_feedback", True)),
            on_focus_block_changed=self._on_focus_block_changed,
        )
        if self._focus_probe is not None:
            probe = self._focus_probe
            guard._is_target_focused = lambda g=guard: bool(probe(g.target_hwnd, g.target_pid))
        guard.start()
        self.focus_guard = guard
        self._focus_blocked = guard.is_input_blocked()

    def _sync_focus_guard(self) -> bool:
        """Keep `FocusGuard` synchronized with toggle & live game window. Returns False if terminated."""
        fg_enabled = bool(config.get("safety.focus_guard.enabled", True))
        if not fg_enabled:
            if self.focus_guard is not None:
                self.focus_guard.stop()
                self.focus_guard = None
            self._focus_blocked = False
            return True

        if self.focus_guard is None:
            now = time.monotonic()
            if (now - self._last_hwnd_probe_time) >= 1.2:
                self._last_hwnd_probe_time = now
                hwnd = self._resolve_gate_hwnd()
                self._target_hwnd = hwnd
                if hwnd > 0:
                    self._attach_focus_guard(hwnd)
            return True

        if self.focus_guard.is_terminated():
            logger.warning("[BuffApp] FocusGuard emergency termination triggered.")
            self._stop_internal()
            return False

        self._focus_blocked = self.focus_guard.is_input_blocked()
        return True

    def start(self, hwnd: Optional[int] = None) -> bool:
        """Start background timed buff loop with target-window continuous focus settle guard."""
        if self._is_running:
            return True

        self._focus_gate.reset()
        self._explicit_hwnd = int(hwnd) if hwnd is not None else None
        target = int(hwnd) if hwnd is not None else self.resolve_target_hwnd()
        self._target_hwnd = target
        self._focus_gate.set_hwnd(target)

        if target > 0 and bool(config.get("window.auto_focus", True)):
            focus_target_window(target)

        self._focus_blocked = False
        self._stop_event.clear()
        self._is_running = True
        self._last_hwnd_probe_time = time.monotonic()

        if target > 0 and bool(config.get("safety.focus_guard.enabled", True)):
            self._attach_focus_guard(target)

        snap = self._focus_gate.evaluate(force_probe_hwnd=False)
        self._buff_focus_blocked = not snap.ready

        self._thread = threading.Thread(
            target=self._run_loop,
            name="StandaloneBuffRunnerThread",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"[BuffApp] Runner started (target_hwnd={self._target_hwnd}).")
        return True

    def _stop_internal(self) -> None:
        self._is_running = False
        self._stop_event.set()
        self._focus_blocked = False
        self._buff_focus_blocked = False
        self._explicit_hwnd = None
        self._focus_gate.reset()
        if self.focus_guard is not None:
            self.focus_guard.stop()
            self.focus_guard = None
        try:
            self.input_ctrl.release_all()
        except Exception as exc:
            logger.debug(f"[BuffApp] release_all on stop raised: {exc}")

    def stop(self) -> None:
        """Stop background loop cleanly and release any keys."""
        self._stop_internal()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
        self._thread = None
        logger.info("[BuffApp] Runner stopped.")

    def toggle(self) -> bool:
        """Toggle runner state; returns True if now running, False if stopped."""
        if self._is_running:
            self.stop()
            return False
        return self.start()

    def sync_profile_switch(self) -> None:
        """Refresh target HWND watcher after user switches Profile."""
        self._explicit_hwnd = None
        self._focus_gate.reset()
        target = self.resolve_target_hwnd()
        self._focus_gate.set_hwnd(target)
        if self._is_running and self.focus_guard is not None:
            self.focus_guard.stop()
            self.focus_guard = None
            self._focus_blocked = False
            if self._target_hwnd > 0 and bool(config.get("safety.focus_guard.enabled", True)):
                self._attach_focus_guard(self._target_hwnd)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set() and self._is_running:
            if not self._sync_focus_guard():
                break

            snap = self._focus_gate.evaluate()
            if self._focus_gate.hwnd != self._target_hwnd and self._focus_gate.hwnd > 0:
                self._target_hwnd = self._focus_gate.hwnd
            self._buff_focus_blocked = not snap.ready

            master_on = bool(config.get("combat.buffs_enabled", True))
            if master_on and not self.is_input_blocked() and not self._buff_focus_blocked:
                self.scheduler.tick(self.input_ctrl, command_book=self.command_book)

            self._stop_event.wait(0.03)


class BuffTimerMainWindow(QMainWindow):
    """Compact always-on-top capable GUI window for standalone timed buff automation."""

    def __init__(self, runner: Optional[StandaloneBuffRunner] = None) -> None:
        super().__init__()
        self.runner: StandaloneBuffRunner = runner or StandaloneBuffRunner()
        self._job_meta: Dict[str, JobEntryMeta] = {}
        self._hotkey_prev_run: bool = False
        self._last_idle_hwnd_probe: float = 0.0
        self._init_ui()
        self._populate_profiles()
        self._populate_jobs()
        self._sync_option_checkboxes()
        self.retranslate_ui()
        self._sync_live_status()

        self._lang_handler = lambda _ev: self._on_language_changed()
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._on_ui_tick)
        self.ui_timer.start(60)

    def _init_ui(self) -> None:
        self.resize(780, 440)
        self.setMinimumSize(620, 340)

        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(8)

        # Row 1: Start/Stop + Profile Switcher + Job Preset Selector
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.btn_start_stop = QPushButton()
        self.btn_start_stop.setMinimumHeight(34)
        self.btn_start_stop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_start_stop.clicked.connect(self._on_toggle_run)
        top_bar.addWidget(self.btn_start_stop)

        self.lbl_profile = QLabel()
        self.lbl_profile.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        self.combo_profile = QComboBox()
        self.combo_profile.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_profile.currentIndexChanged.connect(self._on_profile_changed)
        top_bar.addWidget(self.lbl_profile)
        top_bar.addWidget(self.combo_profile, 1)

        self.lbl_job = QLabel()
        self.lbl_job.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        self.combo_job = QComboBox()
        self.combo_job.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_job.currentIndexChanged.connect(self._on_job_changed)
        top_bar.addWidget(self.lbl_job)
        top_bar.addWidget(self.combo_job, 1)

        root.addLayout(top_bar)

        # Row 2: Master Enable + Focus Block Only + Always on Top + Target HWND indicator
        opts_row = QHBoxLayout()
        opts_row.setSpacing(14)

        self.cb_master_enable = QCheckBox()
        self.cb_master_enable.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_master_enable.toggled.connect(self._on_master_enable_toggled)

        self.cb_focus_guard = QCheckBox()
        self.cb_focus_guard.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_focus_guard.toggled.connect(self._on_focus_guard_toggled)

        self.cb_always_on_top = QCheckBox()
        self.cb_always_on_top.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_always_on_top.toggled.connect(self._on_always_on_top_toggled)

        self.lbl_hwnd = QLabel()
        self.lbl_hwnd.setStyleSheet("color: #9ca3af; font-size: 12px; font-family: Consolas, monospace;")

        opts_row.addWidget(self.cb_master_enable)
        opts_row.addWidget(self.cb_focus_guard)
        opts_row.addWidget(self.cb_always_on_top)
        opts_row.addStretch(1)
        opts_row.addWidget(self.lbl_hwnd)
        root.addLayout(opts_row)

        # Center: Reusable Profile-scoped Buff Schedule Editor
        self.buff_editor = BuffScheduleEditor(
            self,
            scheduler_provider=lambda: self.runner.scheduler,
            input_provider=lambda: self.runner.input_ctrl,
            command_book_provider=lambda: self.runner.command_book,
            running_provider=lambda: self.runner.is_running,
        )
        self.buff_editor.entries_changed.connect(self._sync_live_status)
        self.buff_editor.status_message.connect(lambda msg: self.status_bar.showMessage(msg, 3500))
        root.addWidget(self.buff_editor, 1)

        # Compact Footer Status Banner + Status Bar
        self.lbl_runner_banner = QLabel()
        self.lbl_runner_banner.setStyleSheet(
            "background-color: #161920; color: #cbd5e1; border: 1px solid #2b303a; "
            "border-radius: 4px; padding: 5px 8px; font-size: 12px;"
        )
        root.addWidget(self.lbl_runner_banner)

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        self.lbl_brand = QLabel(f"{APP_NAME} {APP_VERSION} · by {APP_AUTHOR}")
        self.lbl_brand.setStyleSheet("color: #6b7280; font-size: 12px; padding-right: 6px;")
        self.status_bar.addPermanentWidget(self.lbl_brand)

        icon_path = resolve_app_icon_path()
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))

    def _populate_profiles(self) -> None:
        self.combo_profile.blockSignals(True)
        self.combo_profile.clear()
        profiles = config.list_profiles()
        active = config.get("active_profile", "")
        for p in profiles:
            self.combo_profile.addItem(config.get_profile_label(p), p)
        idx = self.combo_profile.findData(active)
        if idx >= 0:
            self.combo_profile.setCurrentIndex(idx)
        self.combo_profile.blockSignals(False)

    def _job_display_name(self, job_id: str) -> str:
        key = f"jobs.names.{job_id}"
        translated = str(tr(key))
        base = job_id if translated == key else translated
        meta = self._job_meta.get(job_id)
        if meta is not None and meta.is_placeholder:
            tag = str(tr("jobs.placeholder_tag"))
            if tag != "jobs.placeholder_tag":
                return f"{base}{tag}"
        return base

    def _populate_jobs(self) -> None:
        self.combo_job.blockSignals(True)
        self.combo_job.clear()
        preferred = str(config.get("combat.active_job", "beginner") or "beginner")
        entries = CommandBookLoader.list_job_entries()
        self._job_meta = {e.job_id: e for e in entries}
        for e in entries:
            self.combo_job.addItem(self._job_display_name(e.job_id), e.job_id)
        idx = self.combo_job.findData(preferred)
        if idx < 0 and self.combo_job.count() > 0:
            idx = 0
        if idx >= 0:
            self.combo_job.setCurrentIndex(idx)
        self.combo_job.blockSignals(False)
        selected_id = self.combo_job.currentData()
        if selected_id:
            self.runner.load_job(str(selected_id), persist=False)

    def _sync_option_checkboxes(self) -> None:
        self.cb_master_enable.blockSignals(True)
        self.cb_master_enable.setChecked(bool(config.get("combat.buffs_enabled", True)))
        self.cb_master_enable.blockSignals(False)

        self.cb_focus_guard.blockSignals(True)
        self.cb_focus_guard.setChecked(bool(config.get("safety.focus_guard.enabled", True)))
        self.cb_focus_guard.blockSignals(False)

    def _on_language_changed(self) -> None:
        try:
            self.retranslate_ui()
        except RuntimeError:
            event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def retranslate_ui(self) -> None:
        self.setWindowTitle(tr("buff_app.title"))
        self.lbl_profile.setText(tr("labels.profile"))
        self.lbl_job.setText(tr("buff_app.job_preset_label"))
        self.cb_master_enable.setText(tr("buff_app.master_enable_cb"))
        self.cb_focus_guard.setText(tr("buff_app.focus_guard_cb"))
        self.cb_focus_guard.setToolTip(tr("buff_app.focus_guard_tip"))
        self.cb_always_on_top.setText(tr("buff_app.always_on_top_cb"))
        for idx in range(self.combo_job.count()):
            jid = self.combo_job.itemData(idx)
            if jid:
                self.combo_job.setItemText(idx, self._job_display_name(str(jid)))
        self.buff_editor.retranslate_ui()
        self._sync_live_status()

    def _on_toggle_run(self) -> None:
        self.runner.toggle()
        self._sync_live_status()

    def _on_profile_changed(self) -> None:
        p = self.combo_profile.currentData()
        if p and p != config.get("active_profile"):
            if config.switch_profile(p, persist=True):
                self._populate_jobs()
                self._sync_option_checkboxes()
                self.buff_editor.reload_from_config()
                self.runner.sync_profile_switch()
                self._sync_live_status()
                self.status_bar.showMessage(f"[Profile] -> {p}", 3000)

    def _on_job_changed(self) -> None:
        job_id = self.combo_job.currentData()
        if job_id:
            self.runner.load_job(str(job_id), persist=True)
            self._sync_live_status()

    def _on_master_enable_toggled(self, checked: bool) -> None:
        config.save_user_override("combat.buffs_enabled", bool(checked))
        self.buff_editor.refresh_live_status()
        self._sync_live_status()

    def _on_focus_guard_toggled(self, checked: bool) -> None:
        config.save_user_override("safety.focus_guard.enabled", bool(checked))
        self._sync_live_status()

    def _on_always_on_top_toggled(self, checked: bool) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(checked))
        if was_visible:
            self.show()

    def _is_hotkey_recording(self) -> bool:
        fw = QApplication.focusWidget()
        if fw is not None and (getattr(fw, "is_recording", False) or isinstance(fw, QLineEdit)):
            return True
        return any(hk.is_recording for hk in self.findChildren(HotkeyButton))

    def _poll_global_hotkey(self, vk_pressed_fn=None, focus_checker=None) -> None:
        if self._is_hotkey_recording():
            self._hotkey_prev_run = False
            self.buff_editor.poll_trigger_hotkey(suppressed=True)
            return
        if vk_pressed_fn is None:
            if sys.platform != "win32":
                return
            from src.input.windows import is_vk_pressed, key_name_to_vk
            check_vk = is_vk_pressed
            to_vk = key_name_to_vk
        else:
            from src.input.windows import key_name_to_vk
            check_vk = vk_pressed_fn
            to_vk = key_name_to_vk

        run_key = str(config.get("keybindings.start_stop", "insert") or "").strip().lower()
        vk = int(to_vk(run_key) or 0) if run_key else 0
        down = bool(vk > 0 and check_vk(vk))
        if down and not self._hotkey_prev_run:
            self._on_toggle_run()
        self._hotkey_prev_run = down

        checker = focus_checker
        if checker is None:
            def _is_runner_target_focused() -> bool:
                hwnd = self.runner.target_hwnd or self.runner.resolve_target_hwnd()
                if hwnd <= 0:
                    return False
                if self.runner._focus_probe is not None:
                    return bool(self.runner._focus_probe(hwnd, 0))
                from src.safety.focus_guard import is_window_focused

                return is_window_focused(hwnd)

            checker = _is_runner_target_focused

        self.buff_editor.poll_trigger_hotkey(
            vk_pressed_fn=vk_pressed_fn,
            focus_checker=checker,
        )

    def _sync_live_status(self) -> None:
        run_key = str(config.get("keybindings.start_stop", "insert") or "").strip().lower()
        base_txt = tr("buff_app.btn_stop") if self.runner.is_running else tr("buff_app.btn_start")
        btn_txt = f"{base_txt} [{format_hotkey_badge(run_key)}]" if run_key else base_txt
        btn_bg = "#b71c1c" if self.runner.is_running else "#2e7d32"
        btn_style = (
            f"background-color: {btn_bg}; color: white; font-weight: bold; "
            "font-size: 13px; border-radius: 4px; padding: 0 14px;"
        )
        if self.btn_start_stop.text() != btn_txt:
            self.btn_start_stop.setText(btn_txt)
        if self.btn_start_stop.styleSheet() != btn_style:
            self.btn_start_stop.setStyleSheet(btn_style)

        if self.runner.is_running:
            hwnd = self.runner.target_hwnd
        else:
            now_m = time.monotonic()
            if (now_m - self._last_idle_hwnd_probe) >= 1.5 or self._last_idle_hwnd_probe == 0.0:
                self._last_idle_hwnd_probe = now_m
                self.runner.resolve_target_hwnd()
            hwnd = self.runner.target_hwnd
        if hwnd > 0:
            self.lbl_hwnd.setText(tr("buff_app.target_found", hwnd=hwnd))
            self.lbl_hwnd.setStyleSheet("color: #6ee7b7; font-size: 12px; font-family: Consolas, monospace;")
        else:
            self.lbl_hwnd.setText(tr("buff_app.target_missing"))
            self.lbl_hwnd.setStyleSheet("color: #9ca3af; font-size: 12px; font-family: Consolas, monospace;")

        entries = self.runner.scheduler.get_entries()
        enabled_cnt = sum(1 for e in entries if e.enabled and e.hotkey)
        master_on = bool(config.get("combat.buffs_enabled", True))
        delay_sec = get_configured_focus_delay_sec()
        if not master_on:
            banner_txt = tr("buff_app.status_master_off")
            banner_col = "#fbbf24"
        elif self.runner.is_running:
            snap = self.runner.get_focus_settle_snapshot()
            if snap.reason == "settling":
                banner_txt = tr("buff_app.status_settling_focus", sec=snap.remaining_sec)
                banner_col = "#facc15"
            elif self.runner.is_input_blocked():
                banner_txt = tr("buff_app.status_focus_blocked", delay=delay_sec)
                banner_col = "#facc15"
            elif snap.reason == "no_target":
                banner_txt = tr("buff_app.status_waiting_target")
                banner_col = "#facc15"
            elif not snap.ready:
                banner_txt = tr("buff_app.status_waiting_focus", delay=delay_sec)
                banner_col = "#facc15"
            else:
                banner_txt = tr("buff_app.status_running", count=enabled_cnt)
                banner_col = "#4ade80"
        else:
            banner_txt = tr("buff_app.status_idle")
            banner_col = "#93c5fd"

        if self.lbl_runner_banner.text() != banner_txt:
            self.lbl_runner_banner.setText(banner_txt)
        banner_style = (
            f"background-color: #161920; color: {banner_col}; border: 1px solid #2b303a; "
            "border-radius: 4px; padding: 5px 8px; font-size: 12px;"
        )
        if self.lbl_runner_banner.styleSheet() != banner_style:
            self.lbl_runner_banner.setStyleSheet(banner_style)

    def _on_ui_tick(self) -> None:
        self._poll_global_hotkey()
        self.buff_editor.refresh_live_status()
        self._sync_live_status()

    def closeEvent(self, event) -> None:
        if hasattr(self, "ui_timer") and self.ui_timer is not None:
            self.ui_timer.stop()
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)
        if hasattr(self, "buff_editor"):
            self.buff_editor.cleanup()
        self.runner.stop()
        super().closeEvent(event)


def launch_buff_app() -> int:
    """Initialize standalone Qt Application and show the compact Timed Buff assistant."""
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_AUTHOR)
    icon_path = resolve_app_icon_path()
    if icon_path:
        app.setWindowIcon(QIcon(icon_path))
    apply_dark_theme(app)

    window = BuffTimerMainWindow()
    window.show()
    return app.exec()
