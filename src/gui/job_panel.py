"""
Dedicated bottom Job & Character Attribute module:
- Job selector (moving & shortening '职业 / 流派' -> '职业' into the bottom area)
- Dynamic per-job special mechanics & buff preview toggles (inheritable via CommandBook MRO)
- Empirical normal attack reach (`X`, `Up`, `Down`) with drag-edit & live calibration triggers
- Unbuffed Speed% / Jump% baseline check + live buffed physics conversion summary
"""

from __future__ import annotations
import threading
from typing import Any, Callable, Dict, Optional

from src.combat.jump_throw import (
    get_jump_throw_attack_delay_ms,
    get_jump_throw_hotkey,
    get_jump_throw_repeat_interval_ms,
)
from src.combat.loader import (
    CommandBook,
    CommandBookLoader,
    JobEntryMeta,
    get_job_attack_reach,
    save_job_attack_reach,
    save_job_feature,
)
from src.combat.physics import PhysicsController
from src.combat.reach_calibrator import AttackReachCalibrator, ReachSampleResult
from src.core.config import config
from src.core.context import context
from src.core.i18n import tr
from src.gui.hotkey_button import HotkeyButton
from src.gui.qt_compat import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    Qt,
    Signal,
    Slot,
    QVBoxLayout,
    QWidget,
)
from src.vision.stat_checker import CharacterStatChecker, StatCheckResult


class JobAttributePanel(QFrame):
    """Dedicated collapsible Job, Attack Reach, Speed/Jump%, and Class Feature bottom block."""

    job_changed = Signal(str)
    reach_changed = Signal()
    stats_changed = Signal()
    feature_changed = Signal(str, bool)
    drag_edit_toggled = Signal(bool)
    feedback_message = Signal(str)

    _stat_check_done = Signal(object)
    _reach_probe_done = Signal(object)

    def __init__(self, parent=None, engine_ref: Any = None) -> None:
        super().__init__(parent)
        self._engine_ref = engine_ref
        self._collapsed = False
        self._block_signals = False
        self._abort_probe = threading.Event()
        self._worker_busy = False

        self._feature_checks: Dict[str, QCheckBox] = {}
        self._buff_checks: Dict[str, QCheckBox] = {}
        self._job_meta: Dict[str, JobEntryMeta] = {}
        self._jt_hotkey_btn: Optional[HotkeyButton] = None
        self._jt_clear_btn: Optional[QPushButton] = None
        self._jt_delay_spin: Optional[QDoubleSpinBox] = None
        self._jt_repeat_spin: Optional[QDoubleSpinBox] = None

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "JobAttributePanel { background-color: #171a20; border: 1px solid #2b303a; border-radius: 6px; } "
            "QGroupBox { color: #cbd5e1; font-weight: bold; font-size: 12px; "
            "border: 1px solid #2b303a; border-radius: 5px; margin-top: 8px; padding-top: 6px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #93c5fd; } "
            "QCheckBox { color: #e2e8f0; font-size: 12px; spacing: 5px; } "
            "QLabel { color: #d1d5db; font-size: 12px; } "
            "QDoubleSpinBox { background-color: #111318; color: #f1f5f9; border: 1px solid #374151; "
            "border-radius: 4px; padding: 1px 4px; font-size: 12px; min-height: 24px; }"
        )

        self._build_ui()
        self._stat_check_done.connect(self._on_stat_check_finished)
        self._reach_probe_done.connect(self._on_reach_probe_finished)

        self.populate_jobs(load_selected=False)
        self.refresh_from_state()
        self.retranslate_ui()

    def set_engine(self, engine_ref: Any) -> None:
        """Bind engine instance so async workers can read capturer/detector/input cleanly."""
        self._engine_ref = engine_ref

    @staticmethod
    def _make_pill_btn(accent: str = "#252a34", border: str = "#374151", text_color: str = "#e2e8f0") -> QPushButton:
        btn = QPushButton()
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setFixedHeight(25)
        btn.setStyleSheet(
            f"background-color: {accent}; color: {text_color}; border: 1px solid {border}; "
            "border-radius: 4px; font-size: 12px; padding: 2px 8px;"
        )
        return btn

    def _make_spinbox(self, lo: float, hi: float, step: float, decimals: int = 0) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(lo, hi)
        sb.setSingleStep(step)
        sb.setDecimals(decimals)
        sb.setKeyboardTracking(False)
        sb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        sb.setFixedWidth(68)
        sb.editingFinished.connect(sb.clearFocus)
        return sb

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 5, 8, 6)
        root.setSpacing(5)

        # Collapsible Header Row
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        self.btn_collapse = QPushButton()
        self.btn_collapse.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_collapse.setFlat(True)
        self.btn_collapse.setStyleSheet(
            "QPushButton { color: #e2e8f0; font-weight: bold; font-size: 12px; "
            "text-align: left; padding: 2px 4px; border: none; } "
            "QPushButton:hover { color: #60a5fa; }"
        )
        self.btn_collapse.clicked.connect(self.toggle_collapsed)
        header.addWidget(self.btn_collapse)

        self.lbl_summary = QLabel()
        self.lbl_summary.setStyleSheet("color: #9ca3af; font-size: 12px; padding-left: 4px;")
        header.addWidget(self.lbl_summary)
        header.addStretch()
        root.addLayout(header)

        # Body Cards Container (Full-width bottom row divided into 3 balanced cards)
        self.cards_container = QWidget(self)
        cards_layout = QHBoxLayout(self.cards_container)
        cards_layout.setContentsMargins(0, 0, 0, 0)
        cards_layout.setSpacing(8)

        # --- Card 1: Job selector + dynamic job special features & active buffs ---
        self.group_job = QGroupBox(self.cards_container)
        job_layout = QVBoxLayout(self.group_job)
        job_layout.setContentsMargins(8, 6, 8, 6)
        job_layout.setSpacing(5)

        job_top = QHBoxLayout()
        job_top.setSpacing(6)
        self.lbl_job = QLabel()
        self.lbl_job.setStyleSheet("font-weight: bold; color: #f1f5f9;")
        job_top.addWidget(self.lbl_job)

        self.combo_job = QComboBox()
        self.combo_job.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_job.setMinimumWidth(220)
        self.combo_job.setMaxVisibleItems(16)
        self.combo_job.currentIndexChanged.connect(self._on_job_combo_changed)
        job_top.addWidget(self.combo_job, 1)
        job_layout.addLayout(job_top)

        self.dynamic_job_layout = QVBoxLayout()
        self.dynamic_job_layout.setContentsMargins(0, 0, 0, 0)
        self.dynamic_job_layout.setSpacing(3)
        job_layout.addLayout(self.dynamic_job_layout)
        job_layout.addStretch()
        cards_layout.addWidget(self.group_job, 3)

        # --- Card 2: Normal Attack Reach & Live Calibration Tools ---
        self.group_reach = QGroupBox(self.cards_container)
        reach_layout = QVBoxLayout(self.group_reach)
        reach_layout.setContentsMargins(8, 6, 8, 6)
        reach_layout.setSpacing(5)

        reach_inputs = QHBoxLayout()
        reach_inputs.setSpacing(6)
        self.lbl_reach_x = QLabel()
        self.spin_reach_x = self._make_spinbox(20.0, 950.0, 5.0, decimals=0)
        self.spin_reach_x.valueChanged.connect(lambda _v: self._on_reach_spin_changed())

        self.lbl_reach_up = QLabel()
        self.spin_reach_up = self._make_spinbox(20.0, 500.0, 5.0, decimals=0)
        self.spin_reach_up.valueChanged.connect(lambda _v: self._on_reach_spin_changed())

        self.lbl_reach_down = QLabel()
        self.spin_reach_down = self._make_spinbox(20.0, 500.0, 5.0, decimals=0)
        self.spin_reach_down.valueChanged.connect(lambda _v: self._on_reach_spin_changed())

        for w in (
            self.lbl_reach_x,
            self.spin_reach_x,
            self.lbl_reach_up,
            self.spin_reach_up,
            self.lbl_reach_down,
            self.spin_reach_down,
        ):
            reach_inputs.addWidget(w)
        reach_inputs.addStretch()
        reach_layout.addLayout(reach_inputs)

        reach_btns = QHBoxLayout()
        reach_btns.setSpacing(5)
        self.btn_drag_reach = self._make_pill_btn(accent="#1e293b", border="#38bdf8", text_color="#7dd3fc")
        self.btn_drag_reach.setStyleSheet(
            "QPushButton { background-color: #1e293b; color: #7dd3fc; border: 1px solid #38bdf8; "
            "border-radius: 4px; font-size: 12px; padding: 2px 8px; } "
            "QPushButton:checked { background-color: #0f766e; color: #ffffff; border: 1px solid #2dd4bf; font-weight: bold; }"
        )
        self.btn_drag_reach.setCheckable(True)
        self.btn_drag_reach.toggled.connect(self._on_drag_reach_toggled)

        self.btn_auto_probe = self._make_pill_btn(accent="#1e3a2f", border="#10b981", text_color="#a7f3d0")
        self.btn_auto_probe.clicked.connect(self._start_auto_probe_x)

        self.btn_sample_x = self._make_pill_btn()
        self.btn_sample_x.clicked.connect(lambda: self._sample_nearest_reach("x"))
        self.btn_sample_up = self._make_pill_btn()
        self.btn_sample_up.clicked.connect(lambda: self._sample_nearest_reach("up"))
        self.btn_sample_down = self._make_pill_btn()
        self.btn_sample_down.clicked.connect(lambda: self._sample_nearest_reach("down"))

        for btn in (self.btn_drag_reach, self.btn_auto_probe, self.btn_sample_x, self.btn_sample_up, self.btn_sample_down):
            reach_btns.addWidget(btn)
        reach_btns.addStretch()
        reach_layout.addLayout(reach_btns)
        reach_layout.addStretch()
        cards_layout.addWidget(self.group_reach, 4)

        # --- Card 3: Base Speed / Jump % + One-Shot Stat Check + Dynamic Scaling Preview ---
        self.group_stats = QGroupBox(self.cards_container)
        stats_layout = QVBoxLayout(self.group_stats)
        stats_layout.setContentsMargins(8, 6, 8, 6)
        stats_layout.setSpacing(5)

        stats_top = QHBoxLayout()
        stats_top.setSpacing(6)
        self.lbl_base_speed = QLabel()
        self.spin_base_speed = self._make_spinbox(50.0, 200.0, 1.0, decimals=0)
        self.spin_base_speed.setSuffix("%")
        self.spin_base_speed.valueChanged.connect(lambda _v: self._on_base_stats_changed())

        self.lbl_base_jump = QLabel()
        self.spin_base_jump = self._make_spinbox(50.0, 200.0, 1.0, decimals=0)
        self.spin_base_jump.setSuffix("%")
        self.spin_base_jump.valueChanged.connect(lambda _v: self._on_base_stats_changed())

        self.btn_check_stats = self._make_pill_btn(accent="#1e293b", border="#60a5fa", text_color="#bfdbfe")
        self.btn_check_stats.clicked.connect(self._start_stat_check)

        for w in (
            self.lbl_base_speed,
            self.spin_base_speed,
            self.lbl_base_jump,
            self.spin_base_jump,
            self.btn_check_stats,
        ):
            stats_top.addWidget(w)
        stats_top.addStretch()
        stats_layout.addLayout(stats_top)

        self.lbl_effective_physics = QLabel()
        self.lbl_effective_physics.setStyleSheet("color: #93c5fd; font-size: 12px;")
        self.lbl_effective_physics.setWordWrap(True)
        stats_layout.addWidget(self.lbl_effective_physics)
        stats_layout.addStretch()
        cards_layout.addWidget(self.group_stats, 4)

        root.addWidget(self.cards_container)

    # ---- Collapse Helpers ----

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self.cards_container.setVisible(not self._collapsed)
        self._update_header_text()

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    # ---- Job Loading & Dynamic Feature Section ----

    def _active_command_book(self) -> Optional[CommandBook]:
        return getattr(self._engine_ref, "command_book", None)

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

    def populate_jobs(self, load_selected: bool = True) -> None:
        """Scan `resources/command_books` excluding helper `_*.py` modules in advancement-tree order."""
        self.combo_job.blockSignals(True)
        self.combo_job.clear()
        preferred = str(config.get("combat.active_job", context.active_job or "beginner"))

        entries = CommandBookLoader.list_job_entries()
        self._job_meta = {entry.job_id: entry for entry in entries}
        for entry in entries:
            self.combo_job.addItem(self._job_display_name(entry.job_id), entry.job_id)

        idx = self.combo_job.findData(preferred)
        if idx < 0 and self.combo_job.count() > 0:
            idx = 0
        if idx >= 0:
            self.combo_job.setCurrentIndex(idx)
        self.combo_job.blockSignals(False)

        if load_selected and self.combo_job.count() > 0 and self._engine_ref is not None:
            self._engine_ref.load_job(str(self.combo_job.currentData()))
            self.refresh_from_state()

    def _clear_dynamic_job_widgets(self) -> None:
        self._feature_checks.clear()
        self._buff_checks.clear()
        self._jt_hotkey_btn = None
        self._jt_clear_btn = None
        self._jt_delay_spin = None
        self._jt_repeat_spin = None
        while self.dynamic_job_layout.count():
            item = self.dynamic_job_layout.takeAt(0)
            widget = item.widget()
            layout = item.layout()
            if widget is not None:
                widget.deleteLater()
            elif layout is not None:
                while layout.count():
                    sub = layout.takeAt(0)
                    if sub.widget() is not None:
                        sub.widget().deleteLater()

    def _rebuild_dynamic_job_section(self) -> None:
        """Dynamically render current job's inheritable `JOB_FEATURES` and `BUFF_SPECS`."""
        self._clear_dynamic_job_widgets()
        cb = self._active_command_book()

        features = cb.job_features if cb is not None else []
        feature_states = cb.get_feature_states() if cb is not None else {}
        is_placeholder = bool(getattr(cb, "is_placeholder", False)) if cb is not None else False

        if features:
            row = QHBoxLayout()
            row.setSpacing(10)
            lbl = QLabel(tr("job_panel.job_features_label"))
            lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
            row.addWidget(lbl)
            for spec in features:
                chk = QCheckBox(tr(spec.label_i18n))
                chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                if spec.tooltip_i18n:
                    chk.setToolTip(tr(spec.tooltip_i18n))
                chk.setChecked(bool(feature_states.get(spec.key, spec.default_enabled)))
                chk.toggled.connect(lambda checked, s=spec: self._on_feature_toggled(s.key, bool(checked)))
                row.addWidget(chk)
                self._feature_checks[spec.key] = chk
            row.addStretch()
            self.dynamic_job_layout.addLayout(row)

            if any(spec.key == "jump_throw" for spec in features):
                self._add_jump_throw_controls()
        elif not is_placeholder:
            lbl_none = QLabel(tr("job_panel.no_job_features"))
            lbl_none.setStyleSheet("color: #6b7280; font-size: 12px; font-style: italic;")
            self.dynamic_job_layout.addWidget(lbl_none)

        if is_placeholder:
            lbl_stub = QLabel(tr("job_panel.placeholder_notice"))
            lbl_stub.setStyleSheet("color: #fbbf24; font-size: 12px;")
            lbl_stub.setWordWrap(True)
            self.dynamic_job_layout.addWidget(lbl_stub)

        buff_specs = [b for b in (cb.buff_specs if cb is not None else []) if (b.speed_bonus or b.jump_bonus)]
        if buff_specs:
            brow = QHBoxLayout()
            brow.setSpacing(10)
            blbl = QLabel(tr("job_panel.job_buffs_label"))
            blbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
            brow.addWidget(blbl)
            for bspec in buff_specs:
                bonus_txt = []
                if bspec.speed_bonus:
                    bonus_txt.append(f"+{int(bspec.speed_bonus)}% SPD")
                if bspec.jump_bonus:
                    bonus_txt.append(f"+{int(bspec.jump_bonus)}% JMP")
                chk = QCheckBox(f"{tr(bspec.label_i18n)} ({', '.join(bonus_txt)})")
                chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                is_manual = bool(context.manual_buff_overrides.get(bspec.key, False))
                chk.setChecked(is_manual)
                chk.toggled.connect(lambda checked, bk=bspec.key: self._on_manual_buff_toggled(bk, bool(checked)))
                brow.addWidget(chk)
                self._buff_checks[bspec.key] = chk
            brow.addStretch()
            self.dynamic_job_layout.addLayout(brow)

    def _add_jump_throw_controls(self) -> None:
        """Build inline Jump-Throw trigger hotkey and millisecond timing controls inside Card 1."""
        key_row = QHBoxLayout()
        key_row.setSpacing(5)
        lbl_hk = QLabel(tr("job_panel.jump_throw_hotkey_label"))
        lbl_hk.setStyleSheet("color: #94a3b8; font-size: 12px;")
        lbl_hk.setToolTip(str(tr("job_panel.jump_throw_hotkey_tip")))
        key_row.addWidget(lbl_hk)

        hk_btn = HotkeyButton("combat.jump_throw.hotkey", get_jump_throw_hotkey(), parent=self.group_job)
        hk_btn.setToolTip(str(tr("job_panel.jump_throw_hotkey_tip")))
        hk_btn.hotkey_changed.connect(self._on_jump_throw_hotkey_changed)
        key_row.addWidget(hk_btn)
        self._jt_hotkey_btn = hk_btn

        btn_clear = QPushButton("×", self.group_job)
        btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_clear.setFixedSize(24, 24)
        btn_clear.setToolTip(str(tr("job_panel.jump_throw_hotkey_tip")))
        btn_clear.setStyleSheet(
            "QPushButton { background-color: #1f2937; color: #9ca3af; border: 1px solid #374151; "
            "border-radius: 4px; font-size: 13px; font-weight: bold; padding: 0; } "
            "QPushButton:hover { background-color: #7f1d1d; color: #fecaca; border-color: #ef4444; }"
        )
        btn_clear.clicked.connect(lambda: self._on_jump_throw_hotkey_changed("combat.jump_throw.hotkey", ""))
        key_row.addWidget(btn_clear)
        self._jt_clear_btn = btn_clear
        key_row.addStretch()
        self.dynamic_job_layout.addLayout(key_row)

        timing_row = QHBoxLayout()
        timing_row.setSpacing(5)
        unit_ms = str(tr("job_panel.unit_ms"))

        lbl_delay = QLabel(tr("job_panel.jump_throw_delay_label"))
        lbl_delay.setStyleSheet("color: #94a3b8; font-size: 12px;")
        lbl_delay.setToolTip(str(tr("job_panel.jump_throw_delay_tip")))
        spin_delay = self._make_spinbox(0.0, 200.0, 5.0, decimals=0)
        spin_delay.setFixedWidth(72)
        spin_delay.setSuffix(f" {unit_ms}")
        spin_delay.setToolTip(str(tr("job_panel.jump_throw_delay_tip")))
        spin_delay.setValue(get_jump_throw_attack_delay_ms())
        spin_delay.valueChanged.connect(lambda _v: self._on_jump_throw_timing_changed())
        self._jt_delay_spin = spin_delay

        lbl_repeat = QLabel(tr("job_panel.jump_throw_repeat_label"))
        lbl_repeat.setStyleSheet("color: #94a3b8; font-size: 12px;")
        lbl_repeat.setToolTip(str(tr("job_panel.jump_throw_repeat_tip")))
        spin_repeat = self._make_spinbox(150.0, 3000.0, 20.0, decimals=0)
        spin_repeat.setFixedWidth(82)
        spin_repeat.setSuffix(f" {unit_ms}")
        spin_repeat.setToolTip(str(tr("job_panel.jump_throw_repeat_tip")))
        spin_repeat.setValue(get_jump_throw_repeat_interval_ms())
        spin_repeat.valueChanged.connect(lambda _v: self._on_jump_throw_timing_changed())
        self._jt_repeat_spin = spin_repeat

        for w in (lbl_delay, spin_delay, lbl_repeat, spin_repeat):
            timing_row.addWidget(w)
        timing_row.addStretch()
        self.dynamic_job_layout.addLayout(timing_row)

    # ---- Synchronization & Retranslation ----

    def refresh_from_state(self) -> None:
        """Synchronize all controls silently from active `config`, `CommandBook`, and `context`."""
        self._block_signals = True
        try:
            cb = self._active_command_book()
            job_id = cb.name if cb is not None else str(config.get("combat.active_job", context.active_job or "beginner"))
            idx = self.combo_job.findData(job_id)
            if idx >= 0:
                self.combo_job.setCurrentIndex(idx)

            reach = get_job_attack_reach(job_id, cb.default_attack_reach if cb else None)
            self.spin_reach_x.setValue(float(reach["attack_reach_x"]))
            self.spin_reach_up.setValue(float(reach["attack_reach_up"]))
            self.spin_reach_down.setValue(float(reach["attack_reach_down"]))

            self.spin_base_speed.setValue(float(config.get("combat.character_stats.base_speed_pct", 100.0)))
            self.spin_base_jump.setValue(float(config.get("combat.character_stats.base_jump_pct", 100.0)))

            self.btn_drag_reach.setChecked(bool(context.reach_drag_edit_enabled))
            self._rebuild_dynamic_job_section()
        finally:
            self._block_signals = False

        self.refresh_live_physics_readout()
        self._update_header_text()

    def refresh_live_physics_readout(self) -> None:
        """Recompute and display active effective Speed/Jump% and scaled physics summary."""
        cb = self._active_command_book()
        if cb is not None:
            sb, jb, active_names = cb.get_active_stat_bonuses(manual_overrides=context.manual_buff_overrides)
            context.set_active_buff_bonuses(sb, jb, active_names)

        phys = PhysicsController(getattr(self._engine_ref, "input_ctrl", None))
        summary = phys.effective_kinematics_summary()
        base_spd = float(config.get("combat.character_stats.base_speed_pct", 100.0))
        base_jmp = float(config.get("combat.character_stats.base_jump_pct", 100.0))
        d_spd = summary["effective_speed_pct"] - base_spd
        d_jmp = summary["effective_jump_pct"] - base_jmp
        spd_delta = f" (+{int(round(d_spd))}%)" if d_spd > 0.5 else ""
        jmp_delta = f" (+{int(round(d_jmp))}%)" if d_jmp > 0.5 else ""

        new_txt = tr(
            "job_panel.effective_summary",
            eff_speed=summary["effective_speed_pct"],
            speed_delta=spd_delta,
            eff_jump=summary["effective_jump_pct"],
            jump_delta=jmp_delta,
            walk=summary["walk_speed_px_s"],
            jump_dx=summary["jump_takeoff_dx"],
            air_ms=summary["jump_airtime_ms"],
        )
        if self.lbl_effective_physics.text() != new_txt:
            self.lbl_effective_physics.setText(new_txt)
        self._update_header_text(summary=summary)

    def sync_reach_from_canvas(self, reach_x: float, reach_up: float, reach_down: float) -> None:
        """Update spinboxes silently while dragging reach borders on DebugCanvas."""
        self._block_signals = True
        try:
            self.spin_reach_x.setValue(float(reach_x))
            self.spin_reach_up.setValue(float(reach_up))
            self.spin_reach_down.setValue(float(reach_down))
        finally:
            self._block_signals = False
        self._update_header_text()

    def _update_header_text(self, summary: Optional[Dict[str, float]] = None) -> None:
        key = "job_panel.title_collapsed" if self._collapsed else "job_panel.title_expanded"
        title_txt = tr(key)
        if self.btn_collapse.text() != title_txt:
            self.btn_collapse.setText(title_txt)

        job_id = str(self.combo_job.currentData() or context.active_job or "beginner")
        if summary is None:
            summary = PhysicsController(None).effective_kinematics_summary()
        rx = int(round(self.spin_reach_x.value()))
        ru = int(round(self.spin_reach_up.value()))
        rd = int(round(self.spin_reach_down.value()))
        sum_txt = f"({job_id} · {rx}×{ru}×{rd}px · {int(round(summary['effective_speed_pct']))}%/{int(round(summary['effective_jump_pct']))}%)"
        if self.lbl_summary.text() != sum_txt:
            self.lbl_summary.setText(sum_txt)

    def retranslate_ui(self) -> None:
        """Re-apply localized captions when interface language switches."""
        self.group_job.setTitle(tr("job_panel.group_job"))
        self.group_reach.setTitle(tr("job_panel.group_reach"))
        self.group_stats.setTitle(tr("job_panel.group_stats"))
        self.lbl_job.setText(tr("labels.job"))

        self.combo_job.blockSignals(True)
        for i in range(self.combo_job.count()):
            jid = str(self.combo_job.itemData(i))
            self.combo_job.setItemText(i, self._job_display_name(jid))
        self.combo_job.blockSignals(False)

        self.lbl_reach_x.setText(tr("job_panel.reach_x"))
        self.lbl_reach_up.setText(tr("job_panel.reach_up"))
        self.lbl_reach_down.setText(tr("job_panel.reach_down"))
        self.btn_drag_reach.setText(tr("job_panel.drag_reach_btn"))
        self.btn_drag_reach.setToolTip(tr("job_panel.drag_reach_tip"))
        self.btn_auto_probe.setText(
            tr("job_panel.auto_probe_running") if self._worker_busy else tr("job_panel.auto_probe_btn")
        )
        self.btn_auto_probe.setToolTip(tr("job_panel.auto_probe_tip"))
        self.btn_sample_x.setText(tr("job_panel.sample_x_btn"))
        self.btn_sample_up.setText(tr("job_panel.sample_up_btn"))
        self.btn_sample_down.setText(tr("job_panel.sample_down_btn"))

        self.lbl_base_speed.setText(tr("job_panel.base_speed"))
        self.lbl_base_jump.setText(tr("job_panel.base_jump"))
        self.btn_check_stats.setText(
            tr("job_panel.check_stats_running") if self._worker_busy else tr("job_panel.check_stats_btn")
        )
        self.btn_check_stats.setToolTip(tr("job_panel.check_stats_tip"))

        self._rebuild_dynamic_job_section()
        self.refresh_live_physics_readout()
        self._update_header_text()

    # ---- Slots & Actions ----

    def _on_job_combo_changed(self) -> None:
        if self._block_signals:
            return
        job_id = str(self.combo_job.currentData() or "").strip()
        if not job_id:
            return
        if self._engine_ref is not None:
            self._engine_ref.load_job(job_id)
        config.save_user_override("combat.active_job", job_id)
        self.refresh_from_state()
        self.job_changed.emit(job_id)
        self.reach_changed.emit()

    def _on_reach_spin_changed(self) -> None:
        if self._block_signals:
            return
        job_id = str(self.combo_job.currentData() or context.active_job or "beginner")
        save_job_attack_reach(
            job_id,
            self.spin_reach_x.value(),
            self.spin_reach_up.value(),
            self.spin_reach_down.value(),
            persist=True,
        )
        self._update_header_text()
        self.reach_changed.emit()

    def _on_base_stats_changed(self) -> None:
        if self._block_signals:
            return
        config.save_user_overrides(
            {
                "combat.character_stats.base_speed_pct": float(self.spin_base_speed.value()),
                "combat.character_stats.base_jump_pct": float(self.spin_base_jump.value()),
            }
        )
        self.refresh_live_physics_readout()
        self.stats_changed.emit()

    def _notify_engine_sync(self) -> None:
        if self._engine_ref is not None and hasattr(self._engine_ref, "sync_runtime_toggles"):
            self._engine_ref.sync_runtime_toggles()

    def _on_feature_toggled(self, feature_key: str, enabled: bool) -> None:
        if self._block_signals:
            return
        job_id = str(self.combo_job.currentData() or context.active_job or "beginner")
        save_job_feature(job_id, feature_key, enabled, persist=True)
        self._notify_engine_sync()
        self.feature_changed.emit(feature_key, enabled)

    def _on_jump_throw_hotkey_changed(self, _path: str, key_name: str) -> None:
        norm = (key_name or "").strip().lower()
        config.save_user_override("combat.jump_throw.hotkey", norm)
        if self._jt_hotkey_btn is not None:
            self._jt_hotkey_btn.set_key_name(norm)
        self._notify_engine_sync()
        self.stats_changed.emit()

    def _on_jump_throw_timing_changed(self) -> None:
        if self._block_signals:
            return
        updates: Dict[str, object] = {}
        if self._jt_delay_spin is not None:
            updates["combat.jump_throw.attack_delay_ms"] = int(round(self._jt_delay_spin.value()))
        if self._jt_repeat_spin is not None:
            updates["combat.jump_throw.repeat_interval_ms"] = int(round(self._jt_repeat_spin.value()))
        if updates:
            config.save_user_overrides(updates)
            self._notify_engine_sync()
            self.stats_changed.emit()

    def _on_manual_buff_toggled(self, buff_key: str, checked: bool) -> None:
        if self._block_signals:
            return
        context.set_manual_buff_active(buff_key, checked)
        self.refresh_live_physics_readout()
        self.stats_changed.emit()

    def _on_drag_reach_toggled(self, checked: bool) -> None:
        context.reach_drag_edit_enabled = bool(checked)
        self.drag_edit_toggled.emit(bool(checked))

    def _sample_nearest_reach(self, axis: str) -> None:
        job_id = str(self.combo_job.currentData() or context.active_job or "beginner")
        res = AttackReachCalibrator.sample_nearest_mob_reach(axis=axis, job_name=job_id, save=True)
        if res.success and res.measured_px is not None:
            self.refresh_from_state()
            self.reach_changed.emit()
            msg = tr("job_panel.reach_sample_ok", axis=axis.upper(), px=res.measured_px)
        else:
            msg = tr("job_panel.reach_sample_fail", reason=res.reason)
        self.feedback_message.emit(msg)

    def _start_stat_check(self) -> None:
        if self._worker_busy:
            return
        self._worker_busy = True
        self.btn_check_stats.setEnabled(False)
        self.btn_auto_probe.setEnabled(False)
        self.btn_check_stats.setText(tr("job_panel.check_stats_running"))

        capturer = getattr(self._engine_ref, "capturer", None)
        input_ctrl = getattr(self._engine_ref, "input_ctrl", None)

        def _worker() -> None:
            checker = CharacterStatChecker()
            res = checker.check_unbuffed_stats(capturer=capturer, input_ctrl=input_ctrl, save=True)
            self._stat_check_done.emit(res)

        threading.Thread(target=_worker, name="StatCheckWorker", daemon=True).start()

    @Slot(object)
    def _on_stat_check_finished(self, res: StatCheckResult) -> None:
        self._worker_busy = False
        self.btn_check_stats.setEnabled(True)
        self.btn_auto_probe.setEnabled(True)
        self.btn_check_stats.setText(tr("job_panel.check_stats_btn"))

        if res.success and res.speed_pct is not None and res.jump_pct is not None:
            self.refresh_from_state()
            self.stats_changed.emit()
            self.feedback_message.emit(
                tr("job_panel.stat_check_ok", speed=res.speed_pct, jump=res.jump_pct)
            )
        else:
            self.feedback_message.emit(tr("job_panel.stat_check_fail", reason=res.reason))

    def _start_auto_probe_x(self) -> None:
        if self._worker_busy or self._engine_ref is None:
            return
        self._abort_probe.clear()
        self._worker_busy = True
        self.btn_auto_probe.setEnabled(False)
        self.btn_check_stats.setEnabled(False)
        self.btn_auto_probe.setText(tr("job_panel.auto_probe_running"))

        job_id = str(self.combo_job.currentData() or context.active_job or "beginner")
        eng = self._engine_ref

        def _worker() -> None:
            cal = AttackReachCalibrator()
            res = cal.auto_probe_reach_x(
                job_name=job_id,
                input_ctrl=eng.input_ctrl,
                capturer=eng.capturer,
                detector=eng.detector,
                minimap_tracker=eng.minimap_tracker,
                command_book=eng.command_book,
                abort_check=self._abort_probe.is_set,
            )
            self._reach_probe_done.emit(res)

        threading.Thread(target=_worker, name="AutoProbeReachWorker", daemon=True).start()

    @Slot(object)
    def _on_reach_probe_finished(self, res: ReachSampleResult) -> None:
        self._worker_busy = False
        self.btn_auto_probe.setEnabled(True)
        self.btn_check_stats.setEnabled(True)
        self.btn_auto_probe.setText(tr("job_panel.auto_probe_btn"))

        if res.success and res.measured_px is not None:
            self.refresh_from_state()
            self.reach_changed.emit()
            self.feedback_message.emit(
                tr("job_panel.reach_probe_ok", count=res.probes_attempted, px=res.measured_px)
            )
        else:
            self.feedback_message.emit(tr("job_panel.reach_probe_fail", reason=res.reason))

    def cleanup(self) -> None:
        """Signal any active probe thread to stop cleanly before shutdown."""
        self._abort_probe.set()
