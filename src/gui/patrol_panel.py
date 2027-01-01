"""Patrol settings shared by the job picker and environment pages."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Any
import weakref

from src.core.config import config
from src.core.player_samples import read_portrait
from src.core.game_profiles import calibration_id
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, tr
from src.core.keys import canonical_key_name
from src.decision import loadout
from src.decision.runtime_bindings import (
    _conflict_key,
    apply_runtime_bindings,
    normalize_binding_key,
    profile_hotkeys,
    pet_template_source,
)
from src.gui.hotkey_button import HotkeyButton, format_hotkey_badge
from src.gui.patrol_form import CombatSelector, PatrolDefaults, PatrolForm
from src.gui.patrol_health import HealthPauseControl
from src.safety.health_pause import HealthPause
from src.gui.patrol_job_picker import PatrolJobPicker
from src.gui.patrol_theme import MOON, authority_style, console_style
from src.gui.patrol_options import (
    ENV_MODES,
    RECORD_MODES,
    AttackKeyOption,
    JobSpec,
    PatrolSelection,
    ProfilePatrolSpec,
    _fmt_num,
    build_arguments,
    load_profile_spec,
)
from src.gui.qt_compat import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    Qt,
    QtWidgets,
    Signal,
)
from src.gui.theme import MIN_UI_FONT_PX, make_ui_font



@dataclass(frozen=True)
class _JobKeyMeta:
    primary_opt: AttackKeyOption | None
    jump_throw_opt: AttackKeyOption | None
    skill_opt: AttackKeyOption | None
    basic_opt: AttackKeyOption | None
    jump_basic_opt: AttackKeyOption | None
    blocked_only_keys: frozenset[str]
    fixed_reserved: dict[str, str]
    loot_key: str | None

    @property
    def skill_pair(self):
        return (self.skill_opt is not None and self.jump_throw_opt is not None
                and _base_key(self.skill_opt) == _base_key(self.jump_throw_opt))


@dataclass
class _JobKeyState:
    logical_key: str
    attack_binding: str = ""
    low_trigger: str = ""
    high_trigger: str = ""
    hp_key: str = ""
    mp_key: str = ""
    pet_food_enabled: bool = True
    pet_food_key: str = ""


@dataclass
class _JobPageWidgets:
    page: QWidget
    lbl_attack: QLabel
    hk_attack: HotkeyButton
    btn_attack_reset: QPushButton
    cb_jump_basic: QCheckBox | None
    lbl_reach: QLabel
    spin_reach: QDoubleSpinBox
    lbl_mode_badge: QLabel
    lbl_hint: QLabel
    buff_checks: dict[str, QCheckBox]
    lbl_low_trigger: QLabel | None = None
    hk_low_trigger: HotkeyButton | None = None
    btn_low_reset: QPushButton | None = None
    lbl_high_trigger: QLabel | None = None
    hk_high_trigger: HotkeyButton | None = None
    btn_high_reset: QPushButton | None = None


@dataclass
class _EnvTabWidgets:
    page: QWidget
    lbl_hint: QLabel
    cb_loot: QCheckBox | None = None
    cb_return: QCheckBox | None = None
    lbl_return_priority: QLabel | None = None
    spin_return_priority: QSpinBox | None = None
    btn_edit_bounds: QPushButton | None = None
    lbl_atlas: QLabel | None = None
    edit_atlas: QLineEdit | None = None
    btn_atlas_browse: QPushButton | None = None
    btn_atlas_clear: QPushButton | None = None


def _base_key(opt: AttackKeyOption | None) -> str:
    if opt is None:
        return ""
    return opt.key.strip().lower().removeprefix("jump+")


def _norm_key(value: Any) -> str:
    return canonical_key_name(value) if isinstance(value, str) else ""


def _make_divider() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setFixedWidth(1)
    line.setFixedHeight(18)
    line.setObjectName("settingsDivider")
    return line


def _make_reset_button() -> QPushButton:
    btn = QPushButton("↺")
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    btn.setFixedSize(22, 24)
    btn.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))
    btn.setObjectName("resetKey")
    btn.setVisible(False)
    return btn


def _set_combo_item_enabled(combo: QComboBox, index: int, enabled: bool) -> None:
    model = combo.model()
    item = model.item(index) if hasattr(model, "item") else None
    if item is not None:
        item.setEnabled(enabled)


def _status_label(status: str) -> str:
    mapping = {
        "verified": "patrol_panel.status_verified",
        "provisional": "patrol_panel.status_provisional",
        "pending": "patrol_panel.status_pending",
    }
    return str(tr(mapping.get(status, "patrol_panel.status_pending")))


def _mode_tag(opt: AttackKeyOption) -> str:
    mapping = {
        "verified": "patrol_panel.mode_verified",
        "trial": "patrol_panel.mode_trial",
        "blocked": "patrol_panel.mode_blocked",
    }
    return str(tr(mapping.get(opt.status, "patrol_panel.mode_blocked")))


def _mode_name(opt: AttackKeyOption) -> str:
    if opt.mode in ("basic", "jump_throw", "jump_basic"):
        return str(tr(f"patrol_panel.mode_{opt.mode}"))
    return opt.skill_name or str(tr("patrol_controls.mode_skill_default"))


def _buff_display_name(buff_id: str) -> str:
    key = f"patrol_panel.buff_{buff_id}"
    translated = tr(key)
    return buff_id if translated == key else str(translated)


def _build_job_key_meta(base_kb: dict[str, Any], job: JobSpec) -> _JobKeyMeta:
    non_alias = [opt for opt in job.attack_keys if not opt.is_alias]
    default_opt = job.find_attack(job.default_attack_key)
    jump_throw_opt = next((o for o in non_alias if o.mode == "jump_throw" and o.status != "blocked"), None)
    skill_opt = next((o for o in non_alias if o.mode == "skill" and o.status != "blocked"), None)
    basic_opt = next((o for o in non_alias if o.mode == "basic" and o.status != "blocked"), None)
    jump_basic_opt = next((o for o in non_alias if o.mode == "jump_basic" and o.status != "blocked"), None)
    first_usable = next((o for o in non_alias if o.status != "blocked"), None)
    primary_opt = (
        default_opt
        if default_opt is not None and not default_opt.is_alias and default_opt.status != "blocked"
        else (jump_throw_opt or skill_opt or first_usable)
    )

    usable_bases = {_base_key(o) for o in non_alias if o.status != "blocked" and _base_key(o)}
    blocked_only = frozenset(
        _base_key(o) for o in non_alias if o.status == "blocked" and _base_key(o) not in usable_bases
    )

    fixed_reserved: dict[str, str] = {}
    if not job.error and job.character:
        for field_name in ("left", "right", "up", "down"):
            key = _norm_key(base_kb.get(field_name))
            if key:
                fixed_reserved[key] = "patrol_controls.key_role_move"
        if key := _norm_key(job.capabilities.jump_key):
            fixed_reserved[key] = "patrol_controls.key_role_move"

    return _JobKeyMeta(
        primary_opt=primary_opt,
        jump_throw_opt=jump_throw_opt,
        skill_opt=skill_opt,
        basic_opt=basic_opt,
        jump_basic_opt=jump_basic_opt,
        blocked_only_keys=blocked_only,
        fixed_reserved=fixed_reserved,
        loot_key=job.capabilities.loot_key or _norm_key(base_kb.get("loot")) or None,
    )


class PatrolPanel(QFrame):
    """One settings card and input permission selector for all desktop clients."""

    annotation_requested = Signal(str)
    atlas_changed = Signal(str)
    live_changed = Signal()
    job_changed = Signal()
    pet_template_requested = Signal()

    def __init__(self, profile: str, parent=None, *, client_controls=None) -> None:
        super().__init__(parent)
        self._profile = profile
        self._syncing = False
        self._session_locked = False
        self._controls_locked = False
        self._allow_map = False
        self._display_identity = None
        self.skill_override = ""
        self._skill_owner = None
        self.preferences = None
        self.pending_job = ""
        self.pending_jobs = ()
        self.client_controls = client_controls
        self.combat_mode = (client_controls.combat_mode if client_controls is not None
                            else CombatSelector(self, parent))
        self.defaults = client_controls.defaults if client_controls is not None else PatrolDefaults.read(profile)
        self._spec: ProfilePatrolSpec = load_profile_spec(profile)
        self.preset_characters = {j.job: j.character for j in self._spec.jobs if not j.error}
        self._preset_caps = {j.job: j.capabilities for j in self._spec.jobs}
        self._predict_attacks = True
        self._one_shot = False

        base_data = {}
        base_kb: dict[str, Any] = {}
        if not self._spec.error:
            try:
                base_data = config.profile_data(self._profile)
                raw_kb = base_data.get("keybindings")
                base_kb = raw_kb if isinstance(raw_kb, dict) else {}
            except (ValueError, OSError):
                base_kb = {}

        identity = base_data.get("vision", {}).get("player_identity", {})
        allowed = identity.get("local_calibration", {}).get("jobs", ())
        self.pending_jobs = tuple(j for j in identity.get("job_labels", {})
                                  if j in allowed and self._spec.find_job(j) is None)
        self._pet_sources = {j.job: j.capabilities.pet_source for j in self._spec.jobs}
        self._reserved_keys = set(profile_hotkeys(base_data).values())
        self._key_meta: dict[str, _JobKeyMeta] = {
            job.job: _build_job_key_meta(base_kb, job) for job in self._spec.jobs
        }
        self._key_state: dict[str, _JobKeyState] = {}
        for job in self._spec.jobs:
            primary = self._key_meta[job.job].primary_opt
            self._key_state[job.job] = _JobKeyState(
                logical_key=primary.key if primary is not None else job.default_attack_key,
                pet_food_enabled=bool(job.capabilities.has_pet_food and job.capabilities.pet_food_key),
            )
        self._key_errors: dict[str, str] = {}
        self._pause_by_job: dict[str, HealthPause] = {}
        self._supply_by_job: dict[str, tuple[float, float]] = {
            job.job: self.defaults.supply for job in self._spec.jobs
        }
        self._env_state: dict[str, dict[str, Any]] = {
            "stationary": {"loot": False, "return": False},
            "same": {"platform_atlas": ""},
            "paired": {},
            "auto": {},
        }
        self._by_job = {job.job: deepcopy(self._env_state) for job in self._spec.jobs}
        self._env_state = self._by_job.get(self._spec.default_job, self._env_state)
        self._before_stationary: dict[str, tuple[str, str]] = {}
        self._job_widgets: dict[str, _JobPageWidgets] = {}
        self._env_widgets: dict[str, _EnvTabWidgets] = {}
        self._job_order: list[str] = [job.job for job in self._spec.jobs]
        self._env_order: list[str] = list(ENV_MODES)

        self.setObjectName("PatrolPanel")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setFont(make_ui_font(pixel_size=MIN_UI_FONT_PX))

        self._build_ui()
        self._watch_live_controls()
        if parent is None:
            # A standalone panel has no desktop to supply control metrics or a palette.
            self.setPalette(MOON.palette())
            self.setStyleSheet(console_style(MOON))
            self.job_picker.apply_theme(MOON)
        self._apply_initial_defaults()
        self._sync_supply_for_active_job()
        self._sync_mode_constraints()
        self.retranslate_ui()

        panel_ref = weakref.ref(self)

        def _on_lang(event) -> None:
            panel = panel_ref()
            if panel is None:
                event_bus.unsubscribe(LanguageChangedEvent, _on_lang)
                return
            try:
                panel.retranslate_ui()
            except RuntimeError:
                event_bus.unsubscribe(LanguageChangedEvent, _on_lang)

        self._lang_handler = _on_lang
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)
        if client_controls is not None:
            client_controls.bind(self)

    def attach_vitals(self, dashboard):
        for widget in (self.lbl_hp, self.lbl_mp, self.supply_divider):
            widget.hide()
        self.health_pause.concise = False
        self.health_pause.translate()
        self.form.top.addWidget(self.health_pause)
        dashboard.hp.bind_threshold(self.spin_hp, self.hk_hp)
        dashboard.mp.bind_threshold(self.spin_mp, self.hk_mp)

    def _watch_live_controls(self):
        def edited(*_):
            if self._session_locked and not self._controls_locked and not self._syncing:
                self.live_changed.emit()

        for box in self.findChildren(QCheckBox):
            if box is not self.cb_timer:
                box.toggled.connect(edited)
        for spin in self.findChildren(QDoubleSpinBox):
            spin.valueChanged.connect(edited)
        self._env_widgets["stationary"].spin_return_priority.valueChanged.connect(edited)
        for key in self.findChildren(HotkeyButton):
            key.hotkey_changed.connect(edited)
        self.btn_pet_food_reset.clicked.connect(edited)
        for page in self._job_widgets.values():
            for button in (page.btn_attack_reset, page.btn_low_reset, page.btn_high_reset):
                if button:
                    button.clicked.connect(edited)

    def _build_authority(self) -> None:
        base_font = make_ui_font(pixel_size=MIN_UI_FONT_PX)
        self.run_mode_box = QFrame(self.top_bar)
        self.run_mode_box.setObjectName("runModeBox")
        self.run_mode_box.setProperty("executeArmed", False)
        self.run_mode_box.setFont(base_font)
        self.run_mode_box.setStyleSheet(authority_style(MOON))
        run_layout = QHBoxLayout(self.run_mode_box)
        run_layout.setContentsMargins(3, 3, 3, 3)
        run_layout.setSpacing(4)
        self.run_mode_box.setMinimumHeight(36)
        self.run_mode_box.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)

        self.radio_read_only = QRadioButton()
        self.radio_read_only.setObjectName("radioReadOnly")
        self.radio_read_only.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.radio_read_only.setFont(base_font)
        self.radio_execute = QRadioButton()
        self.radio_execute.setObjectName("radioExecute")
        self.radio_execute.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.radio_execute.setFont(base_font)
        self.run_mode_group = QButtonGroup(self)
        self.run_mode_group.addButton(self.radio_read_only)
        self.run_mode_group.addButton(self.radio_execute)
        self.radio_read_only.setChecked(True)
        self.radio_read_only.toggled.connect(self._on_run_mode_changed)
        self.radio_execute.toggled.connect(self._on_run_mode_changed)
        run_layout.addWidget(self.radio_read_only, 1)
        run_layout.addWidget(self.radio_execute, 1)

    def _build_ui(self) -> None:
        base_font = make_ui_font(pixel_size=MIN_UI_FONT_PX)
        self.form = PatrolForm(self)
        self.top_bar, top = self.form.top_bar, self.form.top

        self.lbl_hp = QLabel()
        self.spin_hp = QDoubleSpinBox()
        self.spin_hp.setRange(0.0, 100.0)
        self.spin_hp.setDecimals(0)
        self.spin_hp.setSingleStep(1.0)
        self.spin_hp.setFixedWidth(70)
        self.spin_hp.setSuffix(" %")
        self.spin_hp.valueChanged.connect(self._on_supply_changed)

        self.lbl_mp = QLabel()
        self.spin_mp = QDoubleSpinBox()
        self.spin_mp.setRange(0.0, 100.0)
        self.spin_mp.setDecimals(0)
        self.spin_mp.setSingleStep(1.0)
        self.spin_mp.setFixedWidth(70)
        self.spin_mp.setSuffix(" %")
        self.spin_mp.valueChanged.connect(self._on_supply_changed)

        self.hk_hp = HotkeyButton("patrol.hp_key", parent=self)
        self.hk_mp = HotkeyButton("patrol.mp_key", parent=self)
        self.hk_hp.hotkey_changed.connect(self._on_potion_key)
        self.hk_mp.hotkey_changed.connect(self._on_potion_key)

        self.cb_timer = QCheckBox()
        self.cb_timer.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_timer.setChecked(False)
        self.cb_timer.toggled.connect(self._on_timer_toggled)
        self.spin_seconds = QSpinBox()
        self.spin_seconds.setRange(1, 2_147_483_647)
        self.spin_seconds.setSingleStep(30)
        self.spin_seconds.setValue(self._spec.default_seconds or 120)
        self.spin_seconds.setMinimumWidth(104)
        self.spin_seconds.setEnabled(False)

        self.lbl_record = QLabel()
        self.combo_record = QComboBox()
        self.combo_record.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_record.setMinimumWidth(174)
        self.combo_record.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for mode_id in RECORD_MODES:
            self.combo_record.addItem(mode_id, mode_id)
        default_rec_idx = self.combo_record.findData(self.defaults.record_mode)
        if default_rec_idx >= 0:
            self.combo_record.setCurrentIndex(default_rec_idx)
        _set_combo_item_enabled(self.combo_record, self.combo_record.findData("strikes"), False)

        self._build_authority()

        top.addWidget(self.lbl_hp)
        top.addWidget(self.spin_hp)
        top.addWidget(self.hk_hp)
        top.addWidget(self.lbl_mp)
        top.addWidget(self.spin_mp)
        top.addWidget(self.hk_mp)
        self.supply_divider = _make_divider()
        top.addWidget(self.supply_divider)
        top.addWidget(self.cb_timer)
        top.addWidget(self.spin_seconds)
        top.addWidget(_make_divider())
        top.addWidget(self.lbl_record)
        top.addWidget(self.combo_record)
        self.lbl_disk = QLabel()
        self.lbl_disk.setProperty("role", "warn")
        self.combo_record.currentIndexChanged.connect(self._record_warning)
        top.addWidget(self.lbl_disk)
        top.addStretch(1)
        self.health_pause = HealthPauseControl(self.defaults.health, self.spin_hp.value, self._check_town_key)
        self.health_pause.changed.connect(self._on_pause_changed)
        top.addWidget(self.run_mode_box)

        self.common_bar, common = self.form.common_bar, self.form.common

        self.cb_candidates = QCheckBox()
        self.cb_candidates.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_candidates.setChecked(self.defaults.include_candidates)
        self.cb_skip_turn = QCheckBox()
        self.cb_skip_turn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_skip_turn.setChecked(True)

        self.cb_predict = QCheckBox()
        self.cb_predict.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_predict.setChecked(True)
        self.cb_predict.toggled.connect(self._on_predict_toggled)
        self.cb_one_shot = QCheckBox()
        self.cb_one_shot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_one_shot.setChecked(False)
        self.cb_one_shot.toggled.connect(self._on_one_shot_toggled)
        self.lbl_predict_scope = QLabel()
        self.lbl_predict_scope.setProperty("role", "muted")

        self.cb_pet_food = QCheckBox()
        self.cb_pet_food.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cb_pet_food.toggled.connect(self._on_pet_food_toggled)
        self.hk_pet_food = HotkeyButton("patrol.pet_food", "", parent=self.common_bar)
        self.hk_pet_food.setFont(base_font)
        self.hk_pet_food.hotkey_changed.connect(self._on_pet_food_hotkey_changed)
        self.btn_pet_food_reset = _make_reset_button()
        self.btn_pet_food_reset.clicked.connect(self._reset_pet_food_key)
        self.lbl_pet_food_note = QLabel()
        self.lbl_pet_food_note.setProperty("role", "muted")

        common.addWidget(self.cb_candidates)
        common.addWidget(self.cb_skip_turn)
        common.addWidget(_make_divider())
        common.addWidget(self.cb_predict)
        common.addWidget(self.cb_one_shot)
        common.addWidget(self.lbl_predict_scope)
        common.addWidget(_make_divider())
        common.addWidget(self.cb_pet_food)
        common.addWidget(self.hk_pet_food)
        common.addWidget(self.btn_pet_food_reset)
        common.addWidget(self.lbl_pet_food_note)
        self.pet_template = QPushButton()
        self.pet_template.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pet_template.clicked.connect(self.pet_template_requested.emit)
        common.addWidget(self.pet_template)
        common.addStretch(1)

        self.job_card, job_card_layout = self.form.job_card, self.form.job

        job_head = QHBoxLayout()
        job_head.setContentsMargins(0, 0, 0, 0)
        job_head.setSpacing(7)
        self.lbl_job_picker = QLabel()
        self.lbl_job_picker.setProperty("role", "muted")
        self.job_picker = PatrolJobPicker(self.job_card)
        self.job_picker.set_jobs(self._spec.jobs, pending_jobs=self.pending_jobs, unavailable_reason=self._spec.error or "")
        self.job_picker.job_selected.connect(self._choose_skill)
        self.job_picker.automatic_requested.connect(self._auto_skill)
        self.lbl_char = QLabel()
        self.health_pause.concise = True
        job_head.addWidget(self.lbl_job_picker)
        job_head.addWidget(self.job_picker)
        job_head.addWidget(self.lbl_char)
        job_head.addWidget(self.health_pause)
        job_head.addStretch(1)
        job_card_layout.addLayout(job_head)

        # Keep job_tabs as QStackedWidget so callers using .currentChanged/.setCurrentIndex/.currentIndex keep working.
        self.job_tabs = QtWidgets.QStackedWidget(self.job_card)
        if self._spec.jobs:
            for job in self._spec.jobs:
                widgets = self._build_job_page(job)
                self._job_widgets[job.job] = widgets
                self.job_tabs.addWidget(widgets.page)
        else:
            empty_page = QWidget()
            empty_layout = QVBoxLayout(empty_page)
            empty_layout.setContentsMargins(6, 8, 6, 8)
            self.lbl_unavailable = QLabel()
            self.lbl_unavailable.setWordWrap(True)
            self.lbl_unavailable.setProperty("role", "error")
            empty_layout.addWidget(self.lbl_unavailable)
            empty_layout.addStretch(1)
            self.job_tabs.addWidget(empty_page)
        self.job_tabs.currentChanged.connect(self._on_job_tab_changed)
        job_card_layout.addWidget(self.job_tabs, 1)
        self.pending_note = QLabel()
        self.pending_note.setWordWrap(True)
        self.pending_note.setProperty("role", "muted")
        self.pending_note.hide()
        job_card_layout.addWidget(self.pending_note, 1)

        self.env_tabs = self.form.routes
        for mode in ENV_MODES:
            widgets = self._build_env_page(mode)
            self._env_widgets[mode] = widgets
            self.env_tabs.addTab(widgets.page, mode)
        self.env_tabs.currentChanged.connect(self._on_env_tab_changed)

    def _build_job_page(self, job: JobSpec) -> _JobPageWidgets:
        base_font = make_ui_font(pixel_size=MIN_UI_FONT_PX)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 2)
        layout.setSpacing(5)

        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(6)

        lbl_attack = QLabel()
        meta = self._key_meta[job.job]
        hk_attack = HotkeyButton(f"patrol.{job.job}.attack", _base_key(meta.primary_opt), parent=page)
        hk_attack.setFont(base_font)
        hk_attack.hotkey_changed.connect(lambda _p, key, j=job.job: self._on_attack_hotkey_changed(j, key))
        btn_attack_reset = _make_reset_button()
        btn_attack_reset.clicked.connect(lambda _c=False, j=job.job: self._reset_attack_key(j))

        key_row.addWidget(lbl_attack)
        key_row.addWidget(hk_attack)
        key_row.addWidget(btn_attack_reset)

        cb_jump_basic: QCheckBox | None = None
        if meta.basic_opt is not None or meta.skill_pair:
            cb_jump_basic = QCheckBox()
            cb_jump_basic.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            cb_jump_basic.setVisible(False)
            cb_jump_basic.toggled.connect(lambda checked, j=job.job: self._on_jump_basic_toggled(j, checked))
            key_row.addWidget(cb_jump_basic)

        lbl_low_trigger: QLabel | None = None
        hk_low_trigger: HotkeyButton | None = None
        btn_low_reset: QPushButton | None = None
        lbl_high_trigger: QLabel | None = None
        hk_high_trigger: HotkeyButton | None = None
        btn_high_reset: QPushButton | None = None
        if not job.error and job.capabilities.has_jump_macros:
            low_default, high_default = job.capabilities.jump_macro_triggers
            key_row.addWidget(_make_divider())
            lbl_low_trigger = QLabel()
            hk_low_trigger = HotkeyButton(f"patrol.{job.job}.low_trigger", low_default, parent=page)
            hk_low_trigger.setFont(base_font)
            hk_low_trigger.hotkey_changed.connect(
                lambda _p, key, j=job.job: self._on_trigger_hotkey_changed(j, "low", key)
            )
            btn_low_reset = _make_reset_button()
            btn_low_reset.clicked.connect(lambda _c=False, j=job.job: self._reset_trigger_key(j, "low"))

            lbl_high_trigger = QLabel()
            hk_high_trigger = HotkeyButton(f"patrol.{job.job}.high_trigger", high_default, parent=page)
            hk_high_trigger.setFont(base_font)
            hk_high_trigger.hotkey_changed.connect(
                lambda _p, key, j=job.job: self._on_trigger_hotkey_changed(j, "high", key)
            )
            btn_high_reset = _make_reset_button()
            btn_high_reset.clicked.connect(lambda _c=False, j=job.job: self._reset_trigger_key(j, "high"))

            key_row.addWidget(lbl_low_trigger)
            key_row.addWidget(hk_low_trigger)
            key_row.addWidget(btn_low_reset)
            key_row.addWidget(lbl_high_trigger)
            key_row.addWidget(hk_high_trigger)
            key_row.addWidget(btn_high_reset)

        key_row.addWidget(_make_divider())
        lbl_reach = QLabel()
        spin_reach = QDoubleSpinBox()
        spin_reach.setRange(job.min_reach_x, job.max_reach_x)
        spin_reach.setDecimals(0)
        spin_reach.setSingleStep(10.0)
        spin_reach.setValue(job.default_reach_x)
        spin_reach.setFixedWidth(86)
        spin_reach.setSuffix(" px")
        spin_reach.valueChanged.connect(lambda _val, j=job.job: self._on_reach_changed(j))
        key_row.addWidget(lbl_reach)
        key_row.addWidget(spin_reach)
        key_row.addStretch(1)
        layout.addLayout(key_row)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(10)
        buff_checks: dict[str, QCheckBox] = {}
        if not job.error:
            for buff in job.capabilities.timed_buffs:
                cb = QCheckBox()
                cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                cb.setChecked(True)
                buff_checks[buff.name] = cb
                meta_row.addWidget(cb)
        meta_row.addStretch(1)
        lbl_mode_badge = QLabel()
        lbl_mode_badge.setProperty("role", "badge_ok")
        meta_row.addWidget(lbl_mode_badge)
        layout.addLayout(meta_row)

        lbl_hint = QLabel()
        lbl_hint.setWordWrap(True)
        lbl_hint.setProperty("role", "muted")
        layout.addWidget(lbl_hint)
        layout.addStretch(1)

        if job.error or not job.attack_keys:
            hk_attack.setEnabled(False)
            spin_reach.setEnabled(False)

        return _JobPageWidgets(
            page=page,
            lbl_attack=lbl_attack,
            hk_attack=hk_attack,
            btn_attack_reset=btn_attack_reset,
            cb_jump_basic=cb_jump_basic,
            lbl_reach=lbl_reach,
            spin_reach=spin_reach,
            lbl_mode_badge=lbl_mode_badge,
            lbl_hint=lbl_hint,
            buff_checks=buff_checks,
            lbl_low_trigger=lbl_low_trigger,
            hk_low_trigger=hk_low_trigger,
            btn_low_reset=btn_low_reset,
            lbl_high_trigger=lbl_high_trigger,
            hk_high_trigger=hk_high_trigger,
            btn_high_reset=btn_high_reset,
        )

    def _build_env_page(self, mode: str) -> _EnvTabWidgets:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(5)

        cb_loot = cb_return = btn_edit_bounds = None
        lbl_return_priority = spin_return_priority = None
        lbl_atlas = edit_atlas = btn_browse = btn_clear = None

        if mode == "stationary":
            row1 = QHBoxLayout()
            row1.setSpacing(12)
            cb_loot = QCheckBox()
            cb_loot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            cb_loot.toggled.connect(lambda checked: self._on_env_flag("stationary", "loot", checked))
            cb_return = QCheckBox()
            cb_return.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            cb_return.toggled.connect(lambda checked: self._on_env_flag("stationary", "return", checked))
            row1.addWidget(cb_loot)
            row1.addWidget(cb_return)
            lbl_return_priority = QLabel()
            spin_return_priority = QSpinBox()
            spin_return_priority.setFixedWidth(88)
            spin_return_priority.setSuffix(" px")
            spin_return_priority.setKeyboardTracking(False)
            spin_return_priority.valueChanged.connect(self._on_return_priority)
            lbl_return_priority.setBuddy(spin_return_priority)
            row1.addWidget(lbl_return_priority)
            row1.addWidget(spin_return_priority)
            row1.addStretch(1)
            layout.addLayout(row1)
        elif mode in ("same", "paired"):
            row1 = QHBoxLayout()
            row1.setSpacing(12)
            btn_edit_bounds = QPushButton()
            btn_edit_bounds.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn_edit_bounds.clicked.connect(lambda _checked=False, m=mode: self._on_edit_bounds_clicked(m))
            row1.addWidget(btn_edit_bounds)
            row1.addStretch(1)
            layout.addLayout(row1)

        if mode == "same":
            row2 = QHBoxLayout()
            row2.setSpacing(6)
            lbl_atlas = QLabel()
            edit_atlas = QLineEdit()
            edit_atlas.textChanged.connect(self._on_atlas_text_changed)
            edit_atlas.editingFinished.connect(self._commit_atlas_edit)
            btn_browse = QPushButton("...")
            btn_browse.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn_browse.setFixedWidth(34)
            btn_browse.clicked.connect(self._browse_atlas)
            btn_clear = QPushButton("×")
            btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn_clear.setFixedWidth(28)
            btn_clear.clicked.connect(self._clear_atlas)
            row2.addWidget(lbl_atlas)
            row2.addWidget(edit_atlas, 1)
            row2.addWidget(btn_browse)
            row2.addWidget(btn_clear)
            layout.addLayout(row2)

        lbl_hint = QLabel()
        lbl_hint.setWordWrap(True)
        lbl_hint.setProperty("role", "muted")
        layout.addWidget(lbl_hint)
        layout.addStretch(1)

        return _EnvTabWidgets(
            page=page,
            lbl_hint=lbl_hint,
            cb_loot=cb_loot,
            cb_return=cb_return,
            lbl_return_priority=lbl_return_priority,
            spin_return_priority=spin_return_priority,
            btn_edit_bounds=btn_edit_bounds,
            lbl_atlas=lbl_atlas,
            edit_atlas=edit_atlas,
            btn_atlas_browse=btn_browse,
            btn_atlas_clear=btn_clear,
        )

    def _apply_initial_defaults(self) -> None:
        self._syncing = True
        try:
            if self._spec.default_job in self._job_order:
                self.job_tabs.setCurrentIndex(self._job_order.index(self._spec.default_job))
                self.job_picker.set_current_job(self._spec.default_job)
            if "same" in self._env_order:
                self.env_tabs.setCurrentIndex(self._env_order.index("same"))
            active = self._active_job()
            default_execute = bool(
                self.defaults.execute and active is not None and not active.error and self._can_execute(active)
            )
            if default_execute:
                self.radio_execute.setChecked(True)
            else:
                self.radio_read_only.setChecked(True)
            if not self._spec.jobs:
                self.top_bar.setEnabled(False)
                self.common_bar.setEnabled(False)
                self.run_mode_box.setEnabled(False)
                self.job_picker.setEnabled(False)
                self.env_tabs.setEnabled(False)
        finally:
            self._syncing = False
        self._on_run_mode_changed(True)

    def _active_job(self) -> JobSpec | None:
        if self.pending_job:
            return None
        idx = self.job_tabs.currentIndex()
        if 0 <= idx < len(self._job_order):
            return self._spec.find_job(self._job_order[idx])
        return None

    def _active_mode(self) -> str:
        idx = self.env_tabs.currentIndex()
        if 0 <= idx < len(self._env_order):
            return self._env_order[idx]
        return "same"

    def _effective_attack_key(self, job: JobSpec) -> str:
        state = self._key_state[job.job]
        return state.attack_binding or _base_key(job.find_attack(state.logical_key))

    def _effective_triggers(self, job: JobSpec) -> tuple[str, str]:
        if not job.capabilities.has_jump_macros:
            return "", ""
        low_def, high_def = job.capabilities.jump_macro_triggers
        state = self._key_state[job.job]
        return state.low_trigger or low_def, state.high_trigger or high_def

    def _effective_pet_food_key(self, job: JobSpec) -> str:
        if not (job.capabilities.has_pet_food and job.capabilities.pet_food_key):
            return ""
        state = self._key_state[job.job]
        return state.pet_food_key or job.capabilities.pet_food_key

    def replace_key_layout(self, profile_data):
        """Switch key suggestions and overrides, preserving job, safety and route settings."""
        if self._session_locked or self.client_controls is None:
            raise ValueError("Layout change unavailable")
        kb = profile_data["keybindings"]
        attack = kb["attack"]
        jobs = []
        for job in self._spec.jobs:
            caps = replace(job.capabilities, jump_key=kb["jump"])
            # Preserve each logical ground / jump choice when the output key changes.
            options = tuple(replace(o, key=("jump+" if o.key.startswith("jump+") else "") + attack)
                            for o in job.attack_keys)
            primary = next(o.key for o, old in zip(options, job.attack_keys) if old.key == job.default_attack_key)
            updated = replace(job, default_attack_key=primary, capabilities=caps, attack_keys=options)
            jobs.append(updated)
            self._key_meta[job.job] = _build_job_key_meta(kb, updated)
            self._key_state[job.job] = _JobKeyState(
                logical_key=primary, pet_food_enabled=self._key_state[job.job].pet_food_enabled)
            spin = self._job_widgets[job.job].spin_reach
            prior = spin.blockSignals(True)
            spin.setValue(job.default_reach_x)
            spin.blockSignals(prior)
        self._key_errors.clear()
        self._spec = replace(self._spec, jobs=tuple(jobs))
        self._sync_mode_constraints()
        self._refresh_hints()

    def _reset_job(self, job):
        self._before_stationary.pop(job.job, None)
        self._key_errors.pop(job.job, None)
        meta = self._key_meta[job.job]
        primary = meta.primary_opt
        self._key_state[job.job] = _JobKeyState(
            logical_key=primary.key if primary is not None else job.default_attack_key,
            pet_food_enabled=bool(job.capabilities.has_pet_food and job.capabilities.pet_food_key),
        )
        self._pause_by_job.pop(job.job, None)
        self._supply_by_job[job.job] = self.defaults.supply
        self._by_job[job.job] = {
            "stationary": {"loot": False, "return": False},
            "same": {"platform_atlas": ""},
            "paired": {},
            "auto": {},
        }
        if job.job in self._job_widgets:
            jw = self._job_widgets[job.job]
            jw.spin_reach.setValue(job.default_reach_x)
            for cb in jw.buff_checks.values():
                cb.setChecked(not job.identity_job)

    def sample_characters(self):
        """A skill preset without a bundled avatar needs a same-profile local plate."""
        return {**dict.fromkeys(self.pending_jobs), **self.preset_characters,
                **{j.job: None for j in self._spec.jobs if j.local_preset and not j.error}}

    def bind_character(self, identity, preferences=None) -> bool:
        """Keep the original job preset. Bind only a verified, same-profile character."""
        if self._session_locked or not identity.matched or identity.job not in self.sample_characters():
            return False
        skill = self.skill_for(identity)
        if skill not in self.preset_characters:
            return False
        if identity.character != self.sample_characters().get(identity.job):
            try:
                portrait = read_portrait(calibration_id(self._profile), identity.character)
                if ((portrait.album.job, portrait.album.name) != (identity.job, identity.name)
                        or portrait.complete != identity.poses_ready):
                    return False
                for role in portrait.hashes:
                    portrait.path(role)
            except (OSError, ValueError):
                return False
        actual = identity.job if identity.job != skill else None
        return self.bind_profile_character(skill, identity.character, preferences, identity_job=actual)

    def bind_profile_character(self, job_id, character, preferences, *, identity_job=None):
        job = self._spec.find_job(job_id)
        if not job or self._session_locked or not character:
            return False
        if job.character != character or job.identity_job != identity_job:
            if preferences and not preferences.flush():
                return False
            caps = job.capabilities if self.client_controls is not None else self._preset_caps[job_id]
            if identity_job:
                caps = replace(caps, exit_strategy="release", exit_hide_key=None)
            updated = replace(job, character=character, identity_job=identity_job, capabilities=caps)
            self._spec = replace(self._spec, jobs=tuple(
                updated if j.job == job.job else j for j in self._spec.jobs))
            # Reset exactly one character. Do not carry a previous avatar's
            # triggers, supplies or saved map into the new identity.
            prev_sync, self._syncing = self._syncing, True
            try:
                if ((self.client_controls is None and not job.local_preset)
                        or job.character != self.preset_characters[job_id]):
                    self._reset_job(updated)
                elif identity_job:
                    # An unbound draft can supply trigger keys, but its
                    # potion thresholds, emergency action and automatic buffs
                    # don't belong to this character. Saved settings for this
                    # exact character/preset are restored below, then validated.
                    self._supply_by_job[job_id] = self.defaults.supply
                    self._pause_by_job.pop(job_id, None)
                    for cb in self._job_widgets[job_id].buff_checks.values():
                        cb.setChecked(False)
                if self._active_job() == updated:
                    self._env_state = self._by_job[job.job]
            finally:
                self._syncing = prev_sync
            if preferences:
                preferences.restore()
            self._on_job_tab_changed(self.job_tabs.currentIndex())
        return self.select_job(job_id)

    def _choose_skill(self, job_id):
        if not self.select_job(job_id):
            return
        self.skill_override = job_id if job_id in self.preset_characters else ""
        self._skill_owner = None
        if self.skill_override:
            self._bind_choice()

    def _auto_skill(self):
        if self._session_locked:
            return
        self.skill_override = ""
        self._skill_owner = None
        self._bind_choice()

    def _bind_choice(self):
        who = self._display_identity
        if who and who.job and who.name:
            if self.client_controls is not None:
                self.client_controls.identify_job(who)
            elif who.matched and (self.skill_override or who.job in self.preset_characters):
                self.bind_character(who, self.preferences)
            elif not self.skill_override:
                self.select_job(who.job)
        self._refresh_hints()
        self.job_changed.emit()

    def skill_for(self, who):
        # Only an explicit picker action overrides the HUD. A fresh scan of the
        # same character (including after F8) must not undo that choice.
        if self.skill_override and who.job and who.name:
            owner = (who.job, who.name)
            if self._skill_owner is not None and self._skill_owner != owner:
                self.skill_override = ""
                self._skill_owner = None
            else:
                self._skill_owner = owner
        return self.skill_override or who.job

    def select_job(self, job_id: str) -> bool:
        """Select an unlocked identity or preset. Only presets have executable controls."""
        if self._session_locked or self._spec.error or not isinstance(job_id, str):
            return False
        if job_id in self.pending_jobs:
            self.pending_job = job_id
            self.job_picker.set_current_job(job_id)
            self._sync_mode_constraints()
            self._refresh_hints()
            self.job_changed.emit()
            return True
        job = self._spec.find_job(job_id)
        if job is None or job.error or job_id not in self._job_order:
            return False
        idx = self._job_order.index(job_id)
        if self.job_tabs.currentIndex() == idx:
            if self.pending_job:
                self._on_job_tab_changed(idx)
            else:
                self.job_picker.set_current_job(job_id)
            return True
        self.job_tabs.setCurrentIndex(idx)
        return self.job_tabs.currentIndex() == idx

    def _sync_supply_for_active_job(self) -> None:
        job = self._active_job()
        if job is None:
            return
        hp, mp = self._supply_by_job.get(job.job, self.defaults.supply)
        self._syncing = True
        try:
            hide_key = None if job.error or job.calibration_status != "verified" else job.capabilities.exit_hide_key
            self.health_pause.calibrate_hide = None
            local = getattr(self.client_controls, "hide_calibration", None)
            if local and not job.error and not job.identity_job:
                hide_key, self.health_pause.calibrate_hide = local(job)
            self.health_pause.restore(self._pause_by_job.get(job.job), hide_key)
            self.spin_hp.setValue(hp)
            self.spin_mp.setValue(mp)
        finally:
            self._syncing = False

    def _can_execute(self, job):
        return job.local_preset or job.calibration_status == "verified" or (
            self.client_controls is not None and self.client_controls.can_verify(job)
        )

    def _check_town_key(self, choice):
        if self.client_controls is not None:
            return self.client_controls.check_town_key(choice)
        from src.decision.runtime_bindings import BINDING_FIELDS
        from src.safety.health_pause import validate_mscw_exit
        selection = replace(self._selection(), hp_stop_action="town", town_key=choice.town_key,
                            hp_stop_pct=choice.percent)
        raw = loadout.with_identity_job(config.profile_data(selection.profile), self._active_job().identity_job)
        profile = loadout.describe(raw, selection.job, selection.character,
                                   attack_key=selection.attack_key)
        profile = apply_runtime_bindings(profile, **{name: getattr(selection, name) or None
                                                    for name in BINDING_FIELDS})
        validate_mscw_exit(profile, selection)

    def _on_pause_changed(self, *_):
        if self._syncing:
            return
        job = self._active_job()
        if job and not job.error:
            self._pause_by_job[job.job] = self.health_pause.read()
            self._refresh_hints()

    def _on_supply_changed(self, _value: float) -> None:
        if self._syncing:
            return
        job = self._active_job()
        if job is not None:
            self._supply_by_job[job.job] = (float(self.spin_hp.value()), float(self.spin_mp.value()))
        self._refresh_hints()

    def _on_run_mode_changed(self, _checked: bool) -> None:
        execute = self.radio_execute.isChecked()
        self.run_mode_box.setProperty("executeArmed", execute)
        self.run_mode_box.style().unpolish(self.run_mode_box)
        self.run_mode_box.style().polish(self.run_mode_box)
        _set_combo_item_enabled(self.combo_record, self.combo_record.findData("strikes"), execute)
        if not execute and self.combo_record.currentData() == "strikes":
            fallback = self.combo_record.findData(self.defaults.record_mode)
            self.combo_record.setCurrentIndex(max(0, fallback))
        if not self._syncing:
            self._refresh_hints()

    def _on_job_tab_changed(self, _index: int) -> None:
        if self._syncing:
            return
        self.pending_job = ""
        job = self._active_job()
        if job is not None:
            self.job_picker.set_current_job(job.job)
            self._env_state = self._by_job[job.job]
            self._key_errors.pop(job.job, None)
        self._sync_supply_for_active_job()
        self._sync_mode_constraints()
        self._refresh_hints()
        self.job_changed.emit()

    def _on_env_tab_changed(self, _index: int) -> None:
        if self._syncing:
            return
        job = self._active_job()
        if job is not None:
            self._key_errors.pop(job.job, None)
        self._sync_mode_constraints()
        self._refresh_hints()

    def _on_reach_changed(self, _job_id: str) -> None:
        if self._syncing:
            return
        self._refresh_hints()

    def _on_env_flag(self, mode: str, field: str, checked: bool) -> None:
        if self._syncing:
            return
        self._env_state[mode][field] = bool(checked)
        if mode == "stationary" and field == "return":
            ew = self._env_widgets[mode]
            ew.spin_return_priority.setEnabled(checked)
            ew.lbl_return_priority.setEnabled(checked)
        self._refresh_hints()

    def _on_return_priority(self, value: int) -> None:
        if not self._syncing:
            self._env_state["stationary"]["return_priority_px"] = value

    def _on_timer_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self.spin_seconds.setEnabled(bool(checked))
        self._record_warning()

    def _record_warning(self) -> None:
        self.lbl_disk.setVisible(not self.cb_timer.isChecked() and self.combo_record.currentData() == "full")

    def _potion_key(self, job: JobSpec, field: str) -> str:
        return getattr(self._key_state[job.job], field) or getattr(job.capabilities, field) or ""

    def _on_potion_key(self, path: str, new_key: str) -> None:
        job = self._active_job()
        if self._syncing or self._controls_locked or not job:
            return
        field = path.split(".")[-1]
        button = self.hk_hp if field == "hp_key" else self.hk_mp
        norm = _norm_key(new_key)
        previous = self._potion_key(job, field)
        if not norm:
            button.set_key_name(previous)
            return
        if conflict := self._find_key_conflict(job, norm, exclude=field):
            self._reject_key_edit(job, button, previous, str(tr(
                "patrol_controls.key_conflict_err", key=format_hotkey_badge(norm), other=conflict)))
            return
        setattr(self._key_state[job.job], field, "" if norm == getattr(job.capabilities, field) else norm)
        self._key_errors.pop(job.job, None)
        self._sync_key_controls()
        self._refresh_hints()

    def _find_key_conflict(self, job: JobSpec, candidate: str, *, exclude: str) -> str | None:
        norm = _norm_key(candidate)
        if not norm:
            return None
        meta = self._key_meta[job.job]
        caps = job.capabilities

        for field, metric in (("hp_key", "HP"), ("mp_key", "MP")):
            key = self._potion_key(job, field)
            if field != exclude and key and _conflict_key(key) == _conflict_key(norm):
                return metric
        if norm in self._reserved_keys:
            return str(tr("patrol_controls.key_role_stop"))
        pause = self._pause_by_job.get(job.job, self.defaults.health)
        if exclude != "town" and pause.enabled and pause.action == "town" and _conflict_key(norm) == _conflict_key(pause.town_key):
            return str(tr("patrol_panel.hp_scroll"))
        if meta.loot_key and norm == meta.loot_key:
            return str(tr("patrol_controls.key_role_loot"))
        if norm in meta.fixed_reserved:
            return str(tr(meta.fixed_reserved[norm]))
        for buff in caps.timed_buffs:
            if _norm_key(buff.key) == norm:
                return f"{tr('patrol_controls.key_role_buff')} ({_buff_display_name(buff.name)})"
        if caps.exit_hide_key and _norm_key(caps.exit_hide_key) == norm:
            return str(tr("patrol_controls.key_role_hide"))
        if exclude != "pet_food" and caps.has_pet_food:
            if _norm_key(self._effective_pet_food_key(job)) == norm:
                return str(tr("patrol_controls.key_role_pet_food"))
        if caps.has_jump_macros:
            low_key, high_key = self._effective_triggers(job)
            if exclude != "low_trigger" and _norm_key(low_key) == norm:
                return str(tr("patrol_controls.key_role_low_trigger"))
            if exclude != "high_trigger" and _norm_key(high_key) == norm:
                return str(tr("patrol_controls.key_role_high_trigger"))
        if exclude != "attack":
            if _norm_key(self._effective_attack_key(job)) == norm:
                return str(tr("patrol_controls.key_role_attack"))
            if meta.primary_opt is not None and _base_key(meta.primary_opt) == norm:
                return str(tr("patrol_controls.key_role_attack"))
            if meta.basic_opt is not None and _base_key(meta.basic_opt) == norm:
                return str(tr("patrol_controls.key_role_basic"))
        return None

    def _reject_key_edit(self, job: JobSpec, button: HotkeyButton, previous: str, message: str) -> None:
        self._key_errors[job.job] = message
        button.set_key_name(previous)
        self._sync_key_controls()
        self._refresh_hints()

    def _on_attack_hotkey_changed(self, job_id: str, new_key: str) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._spec.find_job(job_id)
        if job is None or job.error:
            return
        norm = _norm_key(new_key)
        meta = self._key_meta[job_id]
        state = self._key_state[job_id]
        jw = self._job_widgets[job_id]
        prev_key = self._effective_attack_key(job)
        if not norm:
            jw.hk_attack.set_key_name(prev_key)
            return

        primary_base = _base_key(meta.primary_opt)
        basic_base = _base_key(meta.basic_opt or meta.jump_basic_opt)
        is_active_stationary = self._active_job() is job and self._active_mode() == "stationary"

        if primary_base and norm == primary_base and meta.primary_opt is not None:
            state.logical_key = meta.primary_opt.key
            state.attack_binding = ""
            self._key_errors.pop(job_id, None)
            self._sync_mode_constraints(preserve_atlas_draft=True)
            self._refresh_hints()
            return

        if basic_base and norm == basic_base:
            if is_active_stationary and job.capabilities.attack_strategy == "throw":
                self._reject_key_edit(
                    job,
                    jw.hk_attack,
                    prev_key,
                    str(tr("patrol_controls.attack_stationary_basic_err", key=format_hotkey_badge(norm))),
                )
                return
            current_opt = job.find_attack(state.logical_key)
            if current_opt is not None and current_opt.mode in ("basic", "jump_basic"):
                state.attack_binding = ""
            else:
                target = meta.jump_basic_opt or meta.basic_opt
                if target is not None:
                    state.logical_key = target.key
                    state.attack_binding = ""
            self._key_errors.pop(job_id, None)
            self._sync_mode_constraints(preserve_atlas_draft=True)
            self._refresh_hints()
            return

        if norm in meta.blocked_only_keys:
            self._reject_key_edit(
                job,
                jw.hk_attack,
                prev_key,
                str(tr("patrol_controls.attack_blocked_key_err", key=format_hotkey_badge(norm))),
            )
            return

        if conflict := self._find_key_conflict(job, norm, exclude="attack"):
            self._reject_key_edit(
                job,
                jw.hk_attack,
                prev_key,
                str(tr("patrol_controls.key_conflict_err", key=format_hotkey_badge(norm), other=conflict)),
            )
            return

        current_opt = job.find_attack(state.logical_key)
        default_base = _base_key(current_opt)
        state.attack_binding = "" if norm == default_base else norm
        self._key_errors.pop(job_id, None)
        self._sync_mode_constraints(preserve_atlas_draft=True)
        self._refresh_hints()

    def _reset_attack_key(self, job_id: str) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._spec.find_job(job_id)
        meta = self._key_meta.get(job_id)
        if job is None or meta is None or meta.primary_opt is None:
            return
        state = self._key_state[job_id]
        state.logical_key = meta.primary_opt.key
        state.attack_binding = ""
        self._key_errors.pop(job_id, None)
        self._sync_mode_constraints(preserve_atlas_draft=True)
        self._refresh_hints()

    def _on_jump_basic_toggled(self, job_id: str, checked: bool) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._spec.find_job(job_id)
        meta = self._key_meta.get(job_id)
        if job is None or meta is None:
            return
        state = self._key_state[job_id]
        if meta.skill_pair and job.find_attack(state.logical_key) in (meta.skill_opt, meta.jump_throw_opt):
            state.logical_key = (meta.jump_throw_opt if checked else meta.skill_opt).key
        else:
            if meta.basic_opt is None or (self._active_job() is job and self._active_mode() == "stationary"):
                return
            state.logical_key = (meta.jump_basic_opt if checked and meta.jump_basic_opt else meta.basic_opt).key
        self._key_errors.pop(job_id, None)
        self._sync_mode_constraints(preserve_atlas_draft=True)
        self._refresh_hints()

    def _on_trigger_hotkey_changed(self, job_id: str, which: str, new_key: str) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._spec.find_job(job_id)
        if job is None or not job.capabilities.has_jump_macros:
            return
        jw = self._job_widgets[job_id]
        low_def, high_def = job.capabilities.jump_macro_triggers
        button = jw.hk_low_trigger if which == "low" else jw.hk_high_trigger
        if button is None:
            return
        prev_low, prev_high = self._effective_triggers(job)
        prev_key = prev_low if which == "low" else prev_high
        default_key = low_def if which == "low" else high_def
        exclude = "low_trigger" if which == "low" else "high_trigger"
        norm = _norm_key(new_key)
        if not norm:
            button.set_key_name(prev_key)
            return
        if conflict := self._find_key_conflict(job, norm, exclude=exclude):
            self._reject_key_edit(
                job,
                button,
                prev_key,
                str(tr("patrol_controls.key_conflict_err", key=format_hotkey_badge(norm), other=conflict)),
            )
            return
        state = self._key_state[job_id]
        override = "" if norm == _norm_key(default_key) else norm
        if which == "low":
            state.low_trigger = override
        else:
            state.high_trigger = override
        self._key_errors.pop(job_id, None)
        self._sync_key_controls()
        self._refresh_hints()

    def _reset_trigger_key(self, job_id: str, which: str) -> None:
        if self._syncing or self._controls_locked:
            return
        state = self._key_state.get(job_id)
        if state is None:
            return
        if which == "low":
            state.low_trigger = ""
        else:
            state.high_trigger = ""
        self._key_errors.pop(job_id, None)
        self._sync_key_controls()
        self._refresh_hints()

    def _on_pet_food_toggled(self, checked: bool) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._active_job()
        if job is None or not (job.capabilities.has_pet_food and job.capabilities.pet_food_key):
            return
        for other in self._spec.jobs:
            if other.capabilities.has_pet_food:
                self._key_state[other.job].pet_food_enabled = bool(checked)
        self._key_errors.pop(job.job, None)
        if checked and not self._session_locked:
            self.refresh_pet_sources()
        else:
            self._sync_key_controls()
        self._refresh_hints()
        if checked and self.cb_pet_food.isVisible():
            pos = self.cb_pet_food.mapToGlobal(self.cb_pet_food.rect().bottomLeft())
            QtWidgets.QToolTip.showText(pos, self.pet_template.toolTip(), self.cb_pet_food)

    def refresh_pet_sources(self):
        """Refresh only after edits, never in the live frame or UI update loop."""
        if self.client_controls is not None:
            source = self.client_controls.pet_source()
            self._pet_sources = {j.job: source for j in self._spec.jobs}
            self._sync_key_controls()
            return
        for job in self._spec.jobs:
            if job.error or not job.capabilities.has_pet_food:
                continue
            try:
                raw = loadout.with_identity_job(config.profile_data(self._profile), job.identity_job)
                resolved = loadout.describe(raw, job.job, job.character)
                self._pet_sources[job.job] = pet_template_source(resolved)
            except (ValueError, OSError, KeyError, TypeError):
                self._pet_sources[job.job] = "none"
        self._sync_key_controls()

    def _on_pet_food_hotkey_changed(self, _path: str, new_key: str) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._active_job()
        if job is None or not (job.capabilities.has_pet_food and job.capabilities.pet_food_key):
            return
        prev_key = self._effective_pet_food_key(job)
        norm = _norm_key(new_key)
        if not norm:
            self.hk_pet_food.set_key_name(prev_key)
            return
        if conflict := self._find_key_conflict(job, norm, exclude="pet_food"):
            self._reject_key_edit(
                job,
                self.hk_pet_food,
                prev_key,
                str(tr("patrol_controls.key_conflict_err", key=format_hotkey_badge(norm), other=conflict)),
            )
            return
        for other in self._spec.jobs:
            if other.capabilities.has_pet_food:
                self._key_state[other.job].pet_food_key = "" if norm == _norm_key(other.capabilities.pet_food_key) else norm
        self._key_errors.pop(job.job, None)
        self._sync_key_controls()
        self._refresh_hints()

    def _reset_pet_food_key(self) -> None:
        if self._syncing or self._controls_locked:
            return
        job = self._active_job()
        if job is None or not job.capabilities.has_pet_food:
            return
        for state in self._key_state.values():
            state.pet_food_key = ""
        self._key_errors.pop(job.job, None)
        self._sync_key_controls()
        self._refresh_hints()

    def manual_helpers(self, job_id, disabled_buffs, macros) -> str:
        """Describe exactly the selected helpers that the manual worker accepts."""
        job = self._spec.find_job(job_id)
        if not job:
            return ""
        caps = job.capabilities
        names = [
            f"{_buff_display_name(buff.name)} {buff.key.upper()}"
            for buff in caps.timed_buffs
            if buff.name not in disabled_buffs
        ]
        if macros and caps.has_jump_macros:
            low, high = self._effective_triggers(job)
            names.append(str(tr("patrol_panel.jump_macro_cb", low=low.upper(), high=high.upper())))
        return " · ".join(names)

    def _can_predict(self) -> bool:
        job = self._active_job()
        mode = self._active_mode()
        return bool(
            job is not None
            and not job.error
            and mode != "stationary"
            and job.capabilities.supports_mode(mode)
            and job.capabilities.supports_predict_attacks
        )

    def _can_edit_atlas(self) -> bool:
        job = self._active_job()
        return bool(
            job is not None
            and not job.error
            and self._active_mode() == "same"
            and job.capabilities.supports_mode("same")
            and job.capabilities.supports_platform_atlas
            and (not self._session_locked or self._allow_map)
        )

    def _on_predict_toggled(self, checked: bool) -> None:
        if self._syncing or not self._can_predict() or self._controls_locked:
            return
        self._predict_attacks = bool(checked)
        if not checked:
            self._one_shot = False
        self._sync_mode_constraints(preserve_atlas_draft=True)
        self._refresh_hints()

    def _on_one_shot_toggled(self, checked: bool) -> None:
        if self._syncing or not self._can_predict() or not self._predict_attacks or self._controls_locked:
            return
        self._one_shot = bool(checked)
        self._refresh_hints()

    def _on_atlas_text_changed(self, text: str) -> None:
        if self._syncing:
            return
        same_w = self._env_widgets["same"]
        if same_w.btn_atlas_clear is not None and same_w.edit_atlas is not None:
            saved = str(self._env_state["same"]["platform_atlas"]).strip()
            same_w.btn_atlas_clear.setEnabled(same_w.edit_atlas.isEnabled() and (bool(text) or bool(saved)))

    def _commit_atlas_value(self, raw_text: str) -> None:
        if not self._can_edit_atlas():
            return
        new_text = raw_text.strip()
        old_text = str(self._env_state["same"]["platform_atlas"]).strip()
        self.show_atlas(new_text)
        if new_text != old_text:
            self.atlas_changed.emit(new_text)

    def show_atlas(self, new_text: str) -> None:
        """Display the accepted path without emitting a new edit."""
        self._env_state["same"]["platform_atlas"] = new_text
        same_w = self._env_widgets["same"]
        if same_w.edit_atlas is not None and same_w.edit_atlas.text() != new_text:
            prev_sync = self._syncing
            self._syncing = True
            try:
                same_w.edit_atlas.setText(new_text)
            finally:
                self._syncing = prev_sync
        if same_w.btn_atlas_clear is not None and same_w.edit_atlas is not None:
            same_w.btn_atlas_clear.setEnabled(same_w.edit_atlas.isEnabled() and bool(new_text))
        self._refresh_hints()

    def _commit_atlas_edit(self) -> None:
        if self._syncing or not self._can_edit_atlas():
            return
        edit_atlas = self._env_widgets["same"].edit_atlas
        if edit_atlas is not None:
            self._commit_atlas_value(edit_atlas.text())

    def _clear_atlas(self) -> None:
        if self._syncing or not self._can_edit_atlas():
            return
        edit_atlas = self._env_widgets["same"].edit_atlas
        if edit_atlas is not None:
            prev_sync = self._syncing
            self._syncing = True
            try:
                edit_atlas.clear()
            finally:
                self._syncing = prev_sync
        self._commit_atlas_value("")

    def _browse_atlas(self) -> None:
        if self._syncing or not self._can_edit_atlas():
            return
        current = str(self._env_state["same"]["platform_atlas"]).strip()
        start_dir = str(Path(current).parent) if current else ""
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            str(tr("patrol_panel.atlas_dialog_title")),
            start_dir,
            str(tr("patrol_panel.atlas_dialog_filter")),
        )
        if chosen:
            self._commit_atlas_value(chosen)

    def set_session_locked(self, locked: bool, *, allow_map: bool = False, allow_live: bool = False) -> None:
        """Freeze authority, job, duration, recording and route independently of live controls."""
        state = (bool(locked), bool(locked and allow_map), bool(locked and not allow_live))
        if state == (self._session_locked, self._allow_map, self._controls_locked):
            return
        self._session_locked, self._allow_map, self._controls_locked = state
        self.combat_mode.setEnabled(not self._session_locked)
        self.health_pause.setEnabled(not self._session_locked and bool(self._spec.jobs))
        self._sync_mode_constraints(preserve_atlas_draft=self._session_locked and self._allow_map)
        self._refresh_hints()

    def _sync_key_controls(self) -> None:
        prev_sync = self._syncing
        self._syncing = True
        try:
            active_job = self._active_job()
            active_mode = self._active_mode()
            locked = self._controls_locked

            for field, button in (("hp_key", self.hk_hp), ("mp_key", self.hk_mp)):
                key = self._potion_key(active_job, field) if active_job else ""
                button.setEnabled(bool(key) and not locked)
                if button.key_name != key:
                    button.set_key_name(key)

            # Shared pet food controls reflect active job capability without overwriting saved state.
            caps = active_job.capabilities if active_job is not None and not active_job.error else None
            pet_ok = bool(caps is not None and caps.has_pet_food and caps.pet_food_key)
            self.pet_template.setVisible(pet_ok and self._key_state[active_job.job].pet_food_enabled)
            self.pet_template.setEnabled(not self._session_locked)
            if pet_ok and active_job is not None and caps is not None:
                pstate = self._key_state[active_job.job]
                eff_pet = self._effective_pet_food_key(active_job)
                self.cb_pet_food.setEnabled(not locked)
                self.cb_pet_food.setChecked(pstate.pet_food_enabled)
                source = self._pet_sources[active_job.job]
                self.pet_template.setText(str(tr("patrol_controls.pet_source_" + source)))
                hint = str(tr("patrol_controls.pet_hint_" + source))
                if self._session_locked:
                    hint += " " + str(tr("patrol_controls.pet_after_stop"))
                self.pet_template.setToolTip(hint)
                self.cb_pet_food.setToolTip(hint)
                self.hk_pet_food.setEnabled(not locked)
                self.hk_pet_food.set_key_name(eff_pet)
                self.hk_pet_food.setToolTip(
                    str(
                        tr(
                            "patrol_controls.pet_food_key_tip",
                            key=format_hotkey_badge(eff_pet),
                            default=format_hotkey_badge(caps.pet_food_key or ""),
                        )
                    )
                )
                self.btn_pet_food_reset.setVisible(bool(pstate.pet_food_key))
                self.btn_pet_food_reset.setEnabled(not locked and bool(pstate.pet_food_key))
                self.btn_pet_food_reset.setToolTip(
                    str(tr("patrol_controls.pet_food_reset_tip", default=format_hotkey_badge(caps.pet_food_key or "")))
                )
                self.lbl_pet_food_note.setVisible(False)
            else:
                self.cb_pet_food.setEnabled(False)
                self.cb_pet_food.setChecked(False)
                tip = str(tr("patrol_controls.pet_food_unsupported_tip"))
                self.cb_pet_food.setToolTip(tip)
                self.hk_pet_food.setEnabled(False)
                self.hk_pet_food.set_key_name("")
                self.hk_pet_food.setToolTip(tip)
                self.btn_pet_food_reset.setVisible(False)
                self.lbl_pet_food_note.setText(str(tr("patrol_controls.pet_food_unsupported")))
                self.lbl_pet_food_note.setToolTip(tip)
                self.lbl_pet_food_note.setVisible(bool(active_job is not None))

            # Per-job attack / jump-basic / manual trigger controls.
            for job in self._spec.jobs:
                jw = self._job_widgets[job.job]
                meta = self._key_meta[job.job]
                state = self._key_state[job.job]
                opt = job.find_attack(state.logical_key)
                is_stationary = active_job is job and active_mode == "stationary"
                eff_atk = self._effective_attack_key(job)
                default_atk = _base_key(opt) or _base_key(meta.primary_opt)
                primary_def = _base_key(meta.primary_opt)

                jw.hk_attack.setEnabled(not locked and not job.error and bool(job.attack_keys))
                jw.hk_attack.set_key_name(eff_atk)
                jw.hk_attack.setToolTip(
                    str(
                        tr(
                            "patrol_controls.attack_key_tip",
                            key=format_hotkey_badge(eff_atk),
                            logical=state.logical_key,
                            default=format_hotkey_badge(default_atk),
                        )
                    )
                )
                atk_modified = bool(
                    state.attack_binding
                    or (meta.primary_opt is not None and state.logical_key != meta.primary_opt.key)
                )
                jw.btn_attack_reset.setVisible(atk_modified)
                jw.btn_attack_reset.setEnabled(not locked and atk_modified)
                jw.btn_attack_reset.setToolTip(
                    str(tr("patrol_controls.attack_key_reset_tip", default=format_hotkey_badge(primary_def)))
                )

                if jw.cb_jump_basic is not None:
                    skill_pair = meta.skill_pair and opt in (meta.skill_opt, meta.jump_throw_opt)
                    show_jump_cb = bool(
                        skill_pair or (not is_stationary and opt is not None and opt.mode in ("basic", "jump_basic"))
                    )
                    jw.cb_jump_basic.setVisible(show_jump_cb)
                    jw.cb_jump_basic.setEnabled(not locked and show_jump_cb and (skill_pair or meta.jump_basic_opt is not None))
                    jw.cb_jump_basic.setChecked(bool(opt is not None and opt.mode in ("jump_basic", "jump_throw")))

                if jw.hk_low_trigger is not None and jw.hk_high_trigger is not None:
                    low_def, high_def = job.capabilities.jump_macro_triggers
                    eff_low, eff_high = self._effective_triggers(job)
                    trig_enabled = not locked and not job.error and job.capabilities.has_jump_macros
                    for btn, reset_btn, eff, default_k, tip_key in (
                        (jw.hk_low_trigger, jw.btn_low_reset, eff_low, low_def, "patrol_controls.low_trigger_tip"),
                        (jw.hk_high_trigger, jw.btn_high_reset, eff_high, high_def, "patrol_controls.high_trigger_tip"),
                    ):
                        btn.setEnabled(trig_enabled)
                        btn.set_key_name(eff)
                        btn.setToolTip(
                            str(
                                tr(
                                    tip_key,
                                    key=format_hotkey_badge(eff),
                                    default=format_hotkey_badge(default_k),
                                )
                            )
                        )
                        if reset_btn is not None:
                            modified = _norm_key(eff) != _norm_key(default_k)
                            reset_btn.setVisible(modified)
                            reset_btn.setEnabled(trig_enabled and modified)
                            reset_btn.setToolTip(
                                str(tr("patrol_controls.trigger_reset_tip", default=format_hotkey_badge(default_k)))
                            )
        finally:
            self._syncing = prev_sync

    def _sync_mode_constraints(self, *, preserve_atlas_draft: bool = False) -> None:
        job = self._active_job()
        active_mode = self._active_mode()
        has_jobs = bool(self._spec.jobs)
        locked = self._session_locked
        allow_map = locked and self._allow_map
        self._syncing = True
        try:
            pending = bool(self.pending_job)
            self.job_tabs.setVisible(not pending)
            self.pending_note.setVisible(pending)
            self.health_pause.setVisible(not pending)
            editable = has_jobs and not self._controls_locked and not pending
            self.top_bar.setEnabled(editable)
            self.spin_hp.setEnabled(editable)
            self.spin_mp.setEnabled(editable)
            self.cb_timer.setEnabled(not locked)
            self.combo_record.setEnabled(not locked)
            self.common_bar.setEnabled(editable)
            self.run_mode_box.setEnabled(has_jobs and not pending and not locked)
            self.job_picker.setEnabled(has_jobs and not locked)
            self.job_card.setEnabled(True)
            self.job_tabs.setEnabled(editable)
            self.env_tabs.setEnabled(has_jobs and (editable or allow_map))
            self.env_tabs.tabBar().setEnabled(has_jobs and not locked)
            self.spin_seconds.setEnabled(bool(self.cb_timer.isChecked()) and has_jobs and not locked)

            is_verified = bool(job is not None and not job.error and self._can_execute(job))
            self.radio_execute.setEnabled(has_jobs and not locked and is_verified)
            if has_jobs and not is_verified and self.radio_execute.isChecked():
                self.radio_read_only.setChecked(True)
                self.run_mode_box.setProperty("executeArmed", False)
                self.run_mode_box.style().unpolish(self.run_mode_box)
                self.run_mode_box.style().polish(self.run_mode_box)
                _set_combo_item_enabled(self.combo_record, self.combo_record.findData("strikes"), False)
                if self.combo_record.currentData() == "strikes":
                    self.combo_record.setCurrentIndex(max(0, self.combo_record.findData(self.defaults.record_mode)))

            if pending:
                self._sync_key_controls()
                return
            for idx, mode in enumerate(self._env_order):
                enabled = bool(job is not None and not job.error and job.capabilities.supports_mode(mode))
                self.env_tabs.setTabEnabled(idx, enabled)
                self.env_tabs.setTabVisible(idx, enabled)
                self.env_tabs.setTabToolTip(
                    idx,
                    "" if enabled else str(tr("patrol_panel.env_unavailable_tip")),
                )

            if job and not job.capabilities.supports_mode(active_mode) and job.capabilities.supports_same:
                self.env_tabs.setCurrentIndex(self._env_order.index("same"))
            active_mode = self._active_mode()

            # Preserve non-stationary attack choice when entering/leaving stationary mode.
            for j in self._spec.jobs:
                meta = self._key_meta[j.job]
                state = self._key_state[j.job]
                is_active_stationary = job is not None and j.job == job.job and active_mode == "stationary"
                if is_active_stationary and j.capabilities.supports_stationary:
                    current = j.find_attack(state.logical_key)
                    if (current is not None and current.mode != "jump_throw" and meta.jump_throw_opt is not None
                            and not (meta.skill_pair and current == meta.skill_opt)):
                        self._before_stationary[j.job] = (state.logical_key, state.attack_binding)
                        state.logical_key = meta.jump_throw_opt.key
                        state.attack_binding = ""
                elif j.job in self._before_stationary:
                    state.logical_key, state.attack_binding = self._before_stationary.pop(j.job)

            caps = job.capabilities if job is not None and not job.error else None
            can_predict = bool(
                active_mode != "stationary"
                and caps
                and caps.supports_mode(active_mode)
                and caps.supports_predict_attacks
            )
            predict_on = self._predict_attacks if can_predict else False
            self.cb_predict.setEnabled(can_predict and editable)
            self.cb_predict.setChecked(predict_on)
            self.cb_one_shot.setEnabled(can_predict and predict_on and editable)
            self.cb_one_shot.setChecked(self._one_shot if (can_predict and predict_on) else False)
            self.lbl_predict_scope.setText(
                str(tr("patrol_panel.predict_scope_stationary" if active_mode == "stationary" else "patrol_panel.predict_scope"))
            )

            st_w = self._env_widgets["stationary"]
            if st_w.cb_loot is not None and st_w.cb_return is not None:
                st_ok = bool(caps and caps.supports_stationary)
                loot_ok = bool(st_ok and caps.has_stationary_loot and not caps.loot_key_error)
                st_w.cb_loot.setEnabled(loot_ok and editable)
                st_w.cb_loot.setChecked(bool(self._env_state["stationary"]["loot"]) if loot_ok else False)
                st_w.cb_return.setEnabled(st_ok and editable)
                st_w.cb_return.setChecked(bool(self._env_state["stationary"]["return"]) if st_ok else False)
                limits = caps.return_priority if st_ok else None
                for widget in (st_w.spin_return_priority, st_w.lbl_return_priority):
                    widget.setVisible(limits is not None)
                    widget.setEnabled(editable and st_w.cb_return.isChecked())
                if limits:
                    low, high, default = limits
                    st_w.spin_return_priority.setRange(low, high)
                    st_w.spin_return_priority.setValue(self._env_state["stationary"].get("return_priority_px", default))

            for mode in ("same", "paired", "auto"):
                ew = self._env_widgets[mode]
                state = self._env_state[mode]
                if ew.btn_edit_bounds is not None:
                    can_bounds = bool(caps and caps.supports_mode(mode) and caps.supports_edit_bounds)
                    ew.btn_edit_bounds.setVisible(can_bounds)
                    ew.btn_edit_bounds.setEnabled(
                        can_bounds and (not locked or (allow_map and mode == active_mode))
                    )
                if mode == "same" and ew.edit_atlas is not None:
                    can_atlas = bool(caps and caps.supports_platform_atlas)
                    atlas_enabled = can_atlas and (not locked or (allow_map and active_mode == "same"))
                    for field in (ew.lbl_atlas, ew.edit_atlas, ew.btn_atlas_browse, ew.btn_atlas_clear):
                        field.setVisible(can_atlas)
                    ew.lbl_atlas.setEnabled(atlas_enabled)
                    ew.edit_atlas.setEnabled(atlas_enabled)
                    ew.btn_atlas_browse.setEnabled(atlas_enabled)
                    saved_atlas = str(state["platform_atlas"]) if can_atlas else ""
                    if not (preserve_atlas_draft and can_atlas):
                        ew.edit_atlas.setText(saved_atlas)
                    ew.btn_atlas_clear.setEnabled(atlas_enabled and bool(ew.edit_atlas.text() or saved_atlas))
        finally:
            self._syncing = False
        self._sync_key_controls()

    def _set_label_role(self, label: QLabel, role: str) -> None:
        if label.property("role") != role:
            label.setProperty("role", role)
            label.style().unpolish(label)
            label.style().polish(label)

    def _job_feature_summary(self, job: JobSpec, opt: AttackKeyOption | None) -> str:
        caps = job.capabilities
        parts: list[str] = [
            str(tr("patrol_panel.feat_throw" if caps.attack_strategy == "throw" else "patrol_panel.feat_direct"))
        ]
        if caps.has_high_jump and opt is not None and opt.mode in ("jump_throw", "jump_basic"):
            parts.append(str(tr("patrol_panel.feat_high_jump")))
        if caps.exit_strategy == "dark_sight" and caps.exit_hide_key:
            parts.append(str(tr("patrol_panel.feat_dark_sight", key=caps.exit_hide_key)))
        else:
            parts.append(str(tr("patrol_panel.feat_release")))
        return str(tr("patrol_panel.feat_sep")).join(parts)

    def set_identity(self, identity) -> None:
        self._display_identity = identity
        self._refresh_hints()

    def _refresh_hints(self) -> None:
        if self.pending_job:
            who = self._display_identity
            same = who and who.job == self.pending_job
            verified = same and who.matched
            name = who.name if same and who.name else tr("patrol_controls.await_identity")
            self._set_label_role(self.lbl_char, "badge_ok" if verified else "badge_warn")
            self.lbl_char.setText(f"{tr('patrol_panel.character_label')} · {name}")
            self.lbl_char.setToolTip(str(tr("patrol_ui.sample_actions_pending")))
            self.pending_note.setText(str(tr("patrol_ui.sample_verified_only" if verified
                                            else "patrol_ui.sample_identity_only")))
            return
        if not self._spec.jobs:
            self.lbl_char.setText("")
            self.health_pause.setEnabled(False)
            if hasattr(self, "lbl_unavailable"):
                self.lbl_unavailable.setText(str(tr("patrol_ui.no_profile_assets")))
                self.lbl_unavailable.setToolTip(self._spec.error or "")
            return

        active_job = self._active_job()
        active_mode = self._active_mode()
        hp_val = float(self.spin_hp.value())
        execute = self.radio_execute.isChecked()

        if active_job is not None:
            role = (
                "badge_ok"
                if active_job.calibration_status == "verified"
                else ("badge_warn" if self.client_controls is not None or active_job.local_preset
                      or active_job.calibration_status == "provisional" else "badge_err")
            )
            identity = self._display_identity
            name = identity.name if identity and getattr(identity, "character", None) == active_job.character else ""
            if identity and self.client_controls is not None:
                name = identity.name
            elif (identity and identity.name and not getattr(identity, "character", None)
                  and getattr(identity, "job", None) == active_job.job):
                name = (f"{identity.name} · {tr('patrol_ui.sample_pending')}" if active_job.local_preset
                        else tr("patrol_ui.sample_pending"))
                role = "badge_warn"
            self._set_label_role(self.lbl_char, role)
            caption = tr("patrol_panel.character_label")
            observed_job = getattr(identity, "job", None)
            if name and observed_job and observed_job != active_job.job:
                caption = getattr(identity, "job_text", None) or observed_job
            self.lbl_char.setText(f"{caption} · {name or tr('patrol_controls.await_identity')}")
            self.lbl_char.setToolTip(active_job.character)
            self.health_pause.setEnabled(not active_job.error and not self._session_locked)

        for job in self._spec.jobs:
            jw = self._job_widgets[job.job]
            if job.error:
                jw.lbl_mode_badge.setText(str(tr("patrol_controls.job_status_unavailable")))
                self._set_label_role(jw.lbl_mode_badge, "badge_err")
                jw.lbl_hint.setText(str(tr("patrol_panel.job_unavailable", error=job.error)))
                self._set_label_role(jw.lbl_hint, "error")
                continue

            state = self._key_state[job.job]
            opt = job.find_attack(state.logical_key)
            if opt is not None:
                jw.lbl_mode_badge.setText(
                    str(tr("patrol_controls.status_badge_fmt", mode=_mode_name(opt), tag=_mode_tag(opt)))
                )
                badge_role = (
                    "badge_ok" if opt.status == "verified" else ("badge_warn" if opt.status == "trial" else "badge_err")
                )
                self._set_label_role(jw.lbl_mode_badge, badge_role)
            else:
                jw.lbl_mode_badge.setText("—")
                self._set_label_role(jw.lbl_mode_badge, "badge_err")

            is_this_active = active_job is not None and active_job.job == job.job
            reach_val = float(jw.spin_reach.value())
            sep = str(tr("patrol_panel.feat_sep"))
            parts: list[str] = []
            if state.attack_binding:
                parts.append(
                    str(
                        tr(
                            "patrol_controls.attack_rebound_note",
                            key=format_hotkey_badge(state.attack_binding),
                            logical=state.logical_key,
                        )
                    )
                )
            if job.capabilities.has_jump_macros:
                eff_low, eff_high = self._effective_triggers(job)
                low_b, high_b = format_hotkey_badge(eff_low), format_hotkey_badge(eff_high)
                if self.client_controls is not None or (opt is not None and opt.mode in ("jump_throw", "jump_basic")):
                    note_key = "patrol_controls.macro_exec_note" if execute else "patrol_controls.macro_readonly_note"
                else:
                    note_key = "patrol_controls.macro_inactive_note"
                parts.append(str(tr(note_key, low=low_b, high=high_b)))
            parts.append(self._job_feature_summary(job, opt))
            summary = sep.join(parts)

            if key_err := self._key_errors.get(job.job):
                jw.lbl_hint.setText(key_err)
                self._set_label_role(jw.lbl_hint, "error")
            elif (is_this_active and active_mode == "stationary" and opt is not None
                  and job.capabilities.attack_strategy == "throw"
                  and opt.mode != "jump_throw" and self.client_controls is None):
                jw.lbl_hint.setText(str(tr("patrol_panel.attack_stationary_err")))
                self._set_label_role(jw.lbl_hint, "error")
            elif opt is not None and opt.status == "blocked":
                jw.lbl_hint.setText(str(tr("patrol_panel.attack_blocked_err")))
                self._set_label_role(jw.lbl_hint, "error")
            elif (
                is_this_active
                and active_mode != "stationary"
                and job.capabilities.close_throw_min_reach is not None
                and opt is not None
                and opt.mode in ("jump_throw", "jump_basic")
                and reach_val < job.capabilities.close_throw_min_reach
            ):
                jw.lbl_hint.setText(
                    str(tr("patrol_panel.reach_close_throw_err", min=job.capabilities.close_throw_min_reach))
                )
                self._set_label_role(jw.lbl_hint, "error")
            elif is_this_active and 0.0 < hp_val <= self.health_pause.read().cutoff:
                jw.lbl_hint.setText(str(tr("patrol_panel.hp_stop_warn", hp=hp_val, stop=self.health_pause.read().cutoff)))
                self._set_label_role(jw.lbl_hint, "warn")
            elif self.client_controls is not None:
                jw.lbl_hint.setText(summary)
                self._set_label_role(jw.lbl_hint, "muted")
            elif opt is not None and opt.status == "trial":
                jw.lbl_hint.setText(f"{tr('patrol_panel.attack_trial_warn')}{sep}{summary}")
                self._set_label_role(jw.lbl_hint, "warn")
            elif is_this_active and job.calibration_status != "verified":
                jw.lbl_hint.setText(f"{tr('patrol_controls.run_mode_read_only_lock_hint')}{sep}{summary}")
                self._set_label_role(jw.lbl_hint, "warn")
            else:
                jw.lbl_hint.setText(summary)
                self._set_label_role(jw.lbl_hint, "muted")

        caps = active_job.capabilities if active_job is not None and not active_job.error else None
        st_w = self._env_widgets["stationary"]
        if caps and not caps.supports_stationary:
            st_w.lbl_hint.setText(str(tr("patrol_panel.env_unavailable_tip")))
            self._set_label_role(st_w.lbl_hint, "warn")
        elif caps and caps.loot_key_error:
            st_w.lbl_hint.setText(str(tr("patrol_panel.stationary_loot_err", error=caps.loot_key_error)))
            self._set_label_role(st_w.lbl_hint, "error")
        elif (
            active_job is not None
            and caps
            and caps.has_stationary_loot
            and self._env_state["stationary"].get("loot")
            and caps.loot_key
            and (
                (
                    self._key_state[active_job.job].pet_food_enabled
                    and _norm_key(self._effective_pet_food_key(active_job)) == caps.loot_key
                )
                or _norm_key(self._effective_attack_key(active_job)) == caps.loot_key
            )
        ):
            st_w.lbl_hint.setText(
                str(
                    tr(
                        "patrol_controls.key_conflict_err",
                        key=format_hotkey_badge(caps.loot_key),
                        other=tr("patrol_controls.key_role_loot"),
                    )
                )
            )
            self._set_label_role(st_w.lbl_hint, "error")
        else:
            hint = "stationary_priority_hint" if st_w.cb_return.isChecked() else "stationary_hint"
            st_w.lbl_hint.setText(str(tr("patrol_panel." + hint)))
            self._set_label_role(st_w.lbl_hint, "muted")

        same_w = self._env_widgets["same"]
        atlas_path = self._env_state["same"]["platform_atlas"].strip()
        if caps and caps.supports_platform_atlas and atlas_path and not Path(atlas_path).is_file():
            same_w.lbl_hint.setText(str(tr("patrol_panel.atlas_missing_err", path=atlas_path)))
            self._set_label_role(same_w.lbl_hint, "error")
        elif caps and caps.supports_edit_bounds:
            same_w.lbl_hint.setText(str(tr("patrol_panel.same_hint_bounds")))
            self._set_label_role(same_w.lbl_hint, "muted")
        else:
            same_w.lbl_hint.setText(str(tr("patrol_panel.same_hint_plain")))
            self._set_label_role(same_w.lbl_hint, "muted")

        paired_w = self._env_widgets["paired"]
        if caps and not caps.supports_paired:
            paired_w.lbl_hint.setText(str(tr("patrol_panel.env_unavailable_tip")))
            self._set_label_role(paired_w.lbl_hint, "warn")
        else:
            paired_w.lbl_hint.setText(str(tr("patrol_panel.paired_hint")))
            self._set_label_role(paired_w.lbl_hint, "muted")

        auto_w = self._env_widgets["auto"]
        auto_w.lbl_hint.setText(str(tr("patrol_panel.auto_hint")))
        self._set_label_role(auto_w.lbl_hint, "muted")

    def retranslate_ui(self) -> None:
        """Retranslate all visible labels and tooltips without resetting any selections."""
        self.combat_mode.translate()
        self.radio_read_only.setText(str(tr("patrol_panel.run_read_only")))
        self.radio_read_only.setToolTip(str(tr("patrol_panel.run_read_only_tip")))
        self.radio_execute.setText(str(tr("patrol_panel.run_execute")))
        self.radio_execute.setToolTip(str(tr("patrol_panel.run_execute_tip")))
        self._syncing = True
        try:
            self.health_pause.translate()
            self.lbl_hp.setText(str(tr("patrol_panel.hp_label")))
            self.lbl_mp.setText(str(tr("patrol_panel.mp_label")))
            pct_tip = str(tr("patrol_panel.pct_tip"))
            self.spin_hp.setToolTip(pct_tip)
            self.spin_mp.setToolTip(pct_tip)

            self.cb_timer.setText(str(tr("patrol_panel.timer_cb")))
            self.cb_timer.setToolTip(str(tr("patrol_panel.timer_tip")))
            self.spin_seconds.setSuffix(str(tr("patrol_panel.seconds_suffix")))
            self.spin_seconds.setToolTip(str(tr("patrol_panel.seconds_tip")))

            self.lbl_record.setText(str(tr("patrol_panel.record_label")))
            self.combo_record.setToolTip(str(tr("patrol_panel.record_tip")))
            self.lbl_disk.setText(str(tr("patrol_panel.disk_warning")))
            self._record_warning()
            record_keys = {
                "full": "patrol_panel.record_full",
                "final_tail": "patrol_panel.record_final_tail",
                "final_only": "patrol_panel.record_final_only",
                "strikes": "patrol_panel.record_strikes",
            }
            for i in range(self.combo_record.count()):
                mode_id = str(self.combo_record.itemData(i))
                self.combo_record.setItemText(i, str(tr(record_keys[mode_id])))

            self.cb_candidates.setText(str(tr("patrol_panel.candidates_cb")))
            self.cb_candidates.setToolTip(str(tr("patrol_panel.candidates_tip")))
            self.cb_skip_turn.setText(str(tr("patrol_panel.skip_turn")))
            self.cb_skip_turn.setToolTip(str(tr("patrol_panel.skip_turn_tip")))
            self.cb_predict.setText(str(tr("patrol_panel.predict_cb")))
            self.cb_predict.setToolTip(str(tr("patrol_panel.predict_tip")))
            self.cb_one_shot.setText(str(tr("patrol_panel.one_shot_cb")))
            self.cb_one_shot.setToolTip(str(tr("patrol_panel.one_shot_tip")))
            self.cb_pet_food.setText(str(tr("patrol_controls.pet_food_cb")))
            self.lbl_job_picker.setText(str(tr("patrol_controls.job_picker_label")))
            self.job_picker.retranslate_ui()

            for job in self._spec.jobs:
                jw = self._job_widgets[job.job]
                jw.lbl_attack.setText(str(tr("patrol_panel.attack_label")))
                if jw.cb_jump_basic is not None:
                    jw.cb_jump_basic.setText(str(tr("patrol_controls.jump_basic_cb")))
                    jw.cb_jump_basic.setToolTip(str(tr("patrol_controls.jump_basic_tip")))
                if jw.lbl_low_trigger is not None:
                    jw.lbl_low_trigger.setText(str(tr("patrol_controls.low_trigger_label")))
                if jw.lbl_high_trigger is not None:
                    jw.lbl_high_trigger.setText(str(tr("patrol_controls.high_trigger_label")))
                jw.lbl_reach.setText(str(tr("patrol_panel.reach_label")))
                jw.spin_reach.setSuffix(str(tr("patrol_panel.reach_suffix")))
                jw.spin_reach.setToolTip(
                    str(tr("patrol_panel.reach_tip", min=job.min_reach_x, max=job.max_reach_x))
                )
                for buff in job.capabilities.timed_buffs:
                    cb = jw.buff_checks.get(buff.name)
                    if cb is not None:
                        cb.setText(
                            str(
                                tr(
                                    "patrol_panel.buff_check",
                                    name=_buff_display_name(buff.name),
                                    key=buff.key,
                                    seconds=_fmt_num(buff.interval_sec),
                                )
                            )
                        )

            env_keys = {
                "stationary": "patrol_panel.env_stationary",
                "same": "patrol_panel.env_same",
                "paired": "patrol_panel.env_paired",
                "auto": "patrol_panel.env_auto",
            }
            for idx, mode in enumerate(self._env_order):
                self.env_tabs.setTabText(idx, str(tr(env_keys[mode])))
                ew = self._env_widgets[mode]
                if ew.cb_loot is not None:
                    ew.cb_loot.setText(str(tr("patrol_panel.stationary_loot_cb")))
                    ew.cb_loot.setToolTip(str(tr("patrol_panel.stationary_loot_tip")))
                if ew.cb_return is not None:
                    ew.cb_return.setText(str(tr("patrol_panel.stationary_return_cb")))
                    ew.cb_return.setToolTip(str(tr("patrol_panel.stationary_return_tip")))
                    ew.lbl_return_priority.setText(str(tr("patrol_panel.stationary_return_priority")))
                    for widget in (ew.spin_return_priority, ew.lbl_return_priority):
                        widget.setToolTip(str(tr("patrol_panel.stationary_return_priority_tip")))
                if ew.btn_edit_bounds is not None:
                    draw_key = f"patrol_panel.draw_{mode}"
                    ew.btn_edit_bounds.setText(str(tr(draw_key)))
                    ew.btn_edit_bounds.setToolTip(str(tr(draw_key + "_tip")))
                if ew.lbl_atlas is not None and ew.edit_atlas is not None:
                    ew.lbl_atlas.setText(str(tr("patrol_panel.atlas_label")))
                    ew.edit_atlas.setPlaceholderText(str(tr("patrol_panel.atlas_placeholder")))
                    ew.edit_atlas.setToolTip(str(tr("patrol_panel.atlas_edit_tip")))
                    ew.btn_atlas_browse.setToolTip(str(tr("patrol_panel.atlas_browse_tip")))
                    ew.btn_atlas_clear.setToolTip(str(tr("patrol_panel.atlas_clear_tip")))

            self._sync_mode_constraints(preserve_atlas_draft=True)
            self._refresh_hints()
        finally:
            self._syncing = False

    def _on_edit_bounds_clicked(self, mode: str) -> None:
        button = self._env_widgets[mode].btn_edit_bounds
        if (
            not self._syncing
            and button is not None
            and button.isEnabled()
            and (not self._session_locked or self._allow_map)
            and self.env_tabs.currentWidget() is self._env_widgets[mode].page
        ):
            self.annotation_requested.emit(mode)

    def annotation_arguments(self) -> list[str]:
        """Only identify the map editor target. Attack and recording options are unrelated."""
        job = self._active_job()
        if self._spec.error or job is None or job.error or not job.character:
            raise ValueError(self._spec.error or (job and job.error) or "No calibrated character")
        idx = self.env_tabs.currentIndex()
        mode = self._env_order[idx] if 0 <= idx < len(self._env_order) else ""
        caps = job.capabilities
        if mode not in ("same", "paired") or not caps.supports_mode(mode) or not caps.supports_edit_bounds:
            raise ValueError(str(tr("patrol_panel.env_unavailable_tip")))
        return [
            "--annotate-only",
            "--profile", self._profile,
            "--job", job.job,
            "--character", job.character,
            *(["--identity-job", job.identity_job] if job.identity_job else []),
            "--floor-strategy", mode,
        ]

    def _selection(self) -> PatrolSelection:
        if self._spec.error or not self._spec.jobs:
            raise ValueError(self._spec.error or f"Profile {self._profile!r} has no V0.15 loadouts")
        job = self._active_job()
        if job is None:
            raise ValueError(str(tr("patrol_ui.sample_actions_pending")) if self.pending_job else "No active job selected")
        if job.error:
            raise ValueError(job.error)
        jw = self._job_widgets[job.job]
        kstate = self._key_state[job.job]
        mode = self._active_mode()
        caps = job.capabilities
        attack_opt = job.find_attack(kstate.logical_key)
        attack_key = attack_opt.key if attack_opt is not None else kstate.logical_key
        record_mode = str(self.combo_record.currentData() or self.defaults.record_mode)
        state = self._env_state[mode]

        if mode == "stationary":
            stationary_loot = bool(state["loot"] and caps.has_stationary_loot)
            stationary_return = bool(state["return"] and caps.supports_stationary)
            predict_attacks = False
            one_shot = False
            platform_atlas = ""
        else:
            stationary_loot = False
            stationary_return = False
            predict_attacks = bool(self._predict_attacks) if caps.supports_predict_attacks else False
            one_shot = bool(self._one_shot) if predict_attacks else False
            platform_atlas = (
                str(state["platform_atlas"]).strip()
                if mode == "same" and caps.supports_platform_atlas
                else ""
            )

        disabled_buffs = tuple(
            buff.name
            for buff in caps.timed_buffs
            if buff.name in jw.buff_checks and not jw.buff_checks[buff.name].isChecked()
        )
        pet_supported = bool(caps.has_pet_food and caps.pet_food_key)
        feed = pet_supported and kstate.pet_food_enabled and self._pet_sources[job.job] != "none"
        no_pet_food = bool(pet_supported and not feed and not caps.shared_pet)
        pet_food_rebind = kstate.pet_food_key if feed else ""

        if caps.shared_pet and feed:
            pet_food_rebind = self._effective_pet_food_key(job)

        # Manual triggers belong to the character. The automatic attack can
        # remain a ground attack while C/V continue using the same output key.
        execute = bool(self.radio_execute.isChecked())
        jump_macros = bool(execute and caps.has_jump_macros)
        low_rebind = kstate.low_trigger if caps.has_jump_macros else ""
        high_rebind = kstate.high_trigger if caps.has_jump_macros else ""

        rebinds = {
            "attack_binding": kstate.attack_binding,
            "pet_food_key": pet_food_rebind,
            "low_trigger": low_rebind,
            "high_trigger": high_rebind,
            "hp_key": kstate.hp_key,
            "mp_key": kstate.mp_key,
        }
        safety = self.health_pause.read()
        kwargs: dict[str, Any] = dict(
            profile=self._profile,
            job=job.job,
            character=job.character,
            attack_key=attack_key,
            mode=mode,
            seconds=int(self.spin_seconds.value()),
            hp_stop_pct=safety.cutoff,
            hp_stop_action=safety.action if safety.enabled else "stop",
            town_key=safety.town_key if safety.enabled and safety.action == "town" else None,
            hp_pct=float(self.spin_hp.value()),
            mp_pct=float(self.spin_mp.value()),
            attack_reach=float(jw.spin_reach.value()),
            record_mode=record_mode,
            include_candidates=bool(self.cb_candidates.isChecked()),
            skip_aligned_turn=bool(self.cb_skip_turn.isChecked()),
            execute=execute,
            predict_attacks=predict_attacks,
            one_shot=one_shot,
            platform_atlas=platform_atlas,
            stationary_loot=stationary_loot,
            stationary_return=stationary_return,
            stationary_return_priority_px=state.get("return_priority_px") if stationary_return else None,
            disabled_buffs=disabled_buffs,
            no_pet_food=no_pet_food,
            timer_enabled=bool(self.cb_timer.isChecked()),
            jump_macros=jump_macros,
        )
        return PatrolSelection(**kwargs, **rebinds)

    def arguments(self) -> list[str]:
        """Build strictly validated trial_v15 CLI arguments without --scene or --output."""
        if self._profile == "classic_cn":
            raise ValueError(str(tr("patrol_ui.identity_pending")))
        selection = self._selection()
        combat = self.combat_mode.currentData()
        if combat == "target":
            return build_arguments(self._spec, selection)
        if combat == "timed" and selection.mode == "stationary":
            raise ValueError(str(tr("patrol_ui.cn_mode_timed_stationary")))
        selection = replace(selection, predict_attacks=False, one_shot=False,
                            jump_macros=selection.jump_macros and combat != "walk")
        return [*build_arguments(self._spec, selection), "--combat", combat]

    def _effective_logical_and_binding(self, job_id: str) -> tuple[str, str]:
        if job_id in self._before_stationary:
            return self._before_stationary[job_id]
        state = self._key_state[job_id]
        return state.logical_key, state.attack_binding

    def _validate_job_layout_prefs(
        self,
        job: JobSpec,
        raw: Mapping[str, Any],
        *,
        base_profile: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Validate one job's layout-scoped preferences without bypassing key conflict checks."""
        warnings: list[str] = []
        meta = self._key_meta[job.job]
        caps = job.capabilities
        primary_key = meta.primary_opt.key if meta.primary_opt is not None else job.default_attack_key
        out: dict[str, Any] = {}

        if "logical_key" in raw:
            raw_lk = raw["logical_key"]
            opt = job.find_attack(raw_lk) if isinstance(raw_lk, str) else None
            if opt is not None and not opt.is_alias and opt.status != "blocked":
                eff_logical = opt.key
            else:
                warnings.append(f"{job.job}: ignored invalid logical_key {raw_lk!r}")
                eff_logical = primary_key
            out["logical_key"] = eff_logical
        else:
            eff_logical, _ = self._effective_logical_and_binding(job.job)

        eff_opt = job.find_attack(eff_logical)
        eff_base = _base_key(eff_opt)
        low_def, high_def = caps.jump_macro_triggers if caps.has_jump_macros else ("", "")
        pet_def = caps.pet_food_key or ""
        pet_supported = bool(caps.has_pet_food and pet_def)
        is_basic = bool(eff_opt is not None and eff_opt.mode in ("basic", "jump_basic"))

        current_state = self._key_state[job.job]
        _, cur_attack_binding = self._effective_logical_and_binding(job.job)
        defaults = {
            "attack_binding": eff_base,
            "low_trigger": _norm_key(low_def),
            "high_trigger": _norm_key(high_def),
            "hp_key": _norm_key(caps.hp_key),
            "mp_key": _norm_key(caps.mp_key),
            "pet_food_key": _norm_key(pet_def),
        }
        cur_overrides = {
            "attack_binding": "" if cur_attack_binding == eff_base else _norm_key(cur_attack_binding),
            "low_trigger": _norm_key(current_state.low_trigger),
            "high_trigger": _norm_key(current_state.high_trigger),
            "hp_key": current_state.hp_key,
            "mp_key": current_state.mp_key,
            "pet_food_key": _norm_key(current_state.pet_food_key),
        }
        present_slots = {"attack_binding"}
        present_slots.update(k for k in ("hp_key", "mp_key") if defaults[k])
        if caps.has_jump_macros:
            present_slots.update(("low_trigger", "high_trigger"))
        if pet_supported:
            present_slots.add("pet_food_key")

        # Build fixed reserved key sets matching PatrolPanel._find_key_conflict.
        fixed: set[str] = {_conflict_key(k) for k in self._reserved_keys if k}
        if meta.loot_key:
            fixed.add(_conflict_key(meta.loot_key))
        for k in meta.fixed_reserved:
            fixed.add(_conflict_key(k))
        for buff in caps.timed_buffs:
            if buff.key:
                fixed.add(_conflict_key(buff.key))
        if caps.exit_hide_key:
            fixed.add(_conflict_key(caps.exit_hide_key))

        attack_fixed = set(fixed)
        if is_basic and meta.primary_opt is not None and _base_key(meta.primary_opt):
            attack_fixed.add(_conflict_key(_base_key(meta.primary_opt)))
        elif not is_basic and meta.basic_opt is not None and _base_key(meta.basic_opt):
            attack_fixed.add(_conflict_key(_base_key(meta.basic_opt)))

        other_fixed = set(fixed)
        for opt_ref in (meta.primary_opt, meta.basic_opt):
            if opt_ref is not None and _base_key(opt_ref):
                other_fixed.add(_conflict_key(_base_key(opt_ref)))

        overrides = dict(cur_overrides)
        for field in defaults:
            if field not in raw:
                continue
            val = raw[field]
            if not isinstance(val, str):
                warnings.append(f"{job.job}: ignored non-string {field} {val!r}")
                overrides[field] = ""
                continue
            if val == "":
                overrides[field] = ""
                continue
            if field not in present_slots:
                warnings.append(f"{job.job}: ignored unsupported {field} {val!r}")
                overrides[field] = ""
                continue
            try:
                canon = normalize_binding_key(val, field)
            except ValueError as exc:
                warnings.append(f"{job.job}: rejected {field} {val!r}: {exc}")
                overrides[field] = ""
                continue
            if canon == defaults[field]:
                overrides[field] = ""
                continue
            if field == "attack_binding" and canon in meta.blocked_only_keys:
                warnings.append(f"{job.job}: rejected blocked attack_binding {canon!r}")
                overrides[field] = ""
                continue
            ck = _conflict_key(canon)
            reserved_set = attack_fixed if field == "attack_binding" else other_fixed
            if ck in reserved_set:
                warnings.append(f"{job.job}: rejected conflicting {field} {canon!r}")
                overrides[field] = ""
                continue
            overrides[field] = canon

        # Resolve pairwise conflicts among active slots (supports clean swaps like C<->V).
        for _ in range(len(defaults) + 1):
            groups: dict[str, list[str]] = {}
            for slot in sorted(present_slots):
                eff_key = overrides[slot] or defaults[slot]
                if eff_key:
                    groups.setdefault(_conflict_key(eff_key), []).append(slot)
            reverted = False
            for ck, slots in groups.items():
                if len(slots) <= 1:
                    continue
                for slot in slots:
                    if overrides[slot]:
                        warnings.append(
                            f"{job.job}: rejected conflicting {slot} {overrides[slot]!r} (collides on {ck!r})"
                        )
                        overrides[slot] = ""
                        reverted = True
            if not reverted:
                break

        # Final authoritative validation through runtime_bindings (detached copy only).
        active_overrides = {
            field: (overrides[field] or None)
            for field in defaults
        }
        if self.client_controls is None and any(v is not None for v in active_overrides.values()) and base_profile:
            try:
                resolved = loadout.describe(
                    loadout.with_identity_job(base_profile, job.identity_job),
                    job.job,
                    job.character,
                    attack_key=eff_logical,
                )
                apply_runtime_bindings(resolved, **active_overrides)
            except (ValueError, KeyError, TypeError) as exc:
                warnings.append(f"{job.job}: runtime binding validation rejected overrides: {exc}")
                for field in active_overrides:
                    overrides[field] = ""

        for field in defaults:
            if field in raw:
                out[field] = overrides[field] if field in present_slots else ""

        if "attack_reach" in raw:
            val = raw["attack_reach"]
            if (
                not isinstance(val, bool)
                and type(val) in (int, float)
                and isfinite(float(val))
                and job.min_reach_x <= float(val) <= job.max_reach_x
            ):
                out["attack_reach"] = float(val)
            else:
                warnings.append(
                    f"{job.job}: ignored invalid attack_reach {val!r} "
                    f"(expected {job.min_reach_x:g}..{job.max_reach_x:g})"
                )

        return out, warnings

    def export_preferences(self) -> dict[str, Any]:
        """Export user-editable preferences only (never auth, execute mode, identity, or run state)."""
        if self._spec.error or not self._spec.jobs:
            return {"common": None, "client": None, "jobs": {}}

        active_job = self._active_job()
        record_data = self.combo_record.currentData()
        record_mode = str(record_data) if record_data in RECORD_MODES else self.defaults.record_mode
        common = {
            "record_mode": record_mode,
            "timer_enabled": bool(self.cb_timer.isChecked()),
            "seconds": int(self.spin_seconds.value()),
            "include_candidates": bool(self.cb_candidates.isChecked()),
            "skip_aligned_turn": bool(self.cb_skip_turn.isChecked()),
        }
        client = {
            "mode": self._active_mode(),
            "predict_attacks": bool(self._predict_attacks),
            "one_shot": bool(self._one_shot),
        }
        jobs: dict[str, dict[str, Any]] = {}
        for job in self._spec.jobs:
            if job.error:
                continue
            jw = self._job_widgets[job.job]
            state = self._key_state[job.job]
            hp, mp = self._supply_by_job.get(job.job, self.defaults.supply)
            env = self._by_job[job.job]
            logical_key, attack_binding = self._effective_logical_and_binding(job.job)
            buffs = {name: bool(cb.isChecked()) for name, cb in jw.buff_checks.items()}
            prefs = {
                "hp_pct": float(hp),
                "mp_pct": float(mp),
                "buffs": buffs,
                "stationary": {
                    "loot": bool(env["stationary"]["loot"]),
                    "return": bool(env["stationary"]["return"]),
                    **({"return_priority_px": env["stationary"]["return_priority_px"]}
                       if "return_priority_px" in env["stationary"] else {}),
                },
                "same": {
                    "platform_atlas": str(env["same"]["platform_atlas"]),
                },
                "pet_food_enabled": bool(state.pet_food_enabled),
            }
            layout = {
                "logical_key": logical_key,
                "attack_binding": attack_binding,
                "low_trigger": state.low_trigger,
                "high_trigger": state.high_trigger,
                "hp_key": state.hp_key,
                "mp_key": state.mp_key,
                "pet_food_key": state.pet_food_key,
                "attack_reach": float(jw.spin_reach.value()),
            }
            prefs.update(self._pause_by_job.get(job.job, self.defaults.health).fields())
            # Preserve active job's supply spin values strictly from its dict.
            if active_job is job:
                prefs["hp_pct"] = float(self.spin_hp.value())
                prefs["mp_pct"] = float(self.spin_mp.value())
            jobs[job.job] = {
                "character": job.character,
                "prefs": prefs,
                "layout": layout,
            }
        return {"common": common, "client": client, "jobs": jobs}

    def import_preferences(self, data: Mapping[str, Any]) -> list[str]:
        """Validate and apply saved preferences while preserving auth/execute/identity defaults."""
        warnings: list[str] = []
        if self._session_locked:
            return ["Cannot restore preferences while session is locked"]
        if self._spec.error or not self._spec.jobs or not isinstance(data, Mapping):
            return warnings

        base_profile: dict[str, Any] | None = None
        try:
            loaded = config.profile_data(self._profile)
            base_profile = loaded if loaded else None
        except (ValueError, OSError):
            base_profile = None

        prev_sync = self._syncing
        self._syncing = True
        try:
            raw_common = data.get("common")
            if isinstance(raw_common, Mapping):
                if "record_mode" in raw_common:
                    rec = raw_common["record_mode"]
                    idx = self.combo_record.findData(rec) if isinstance(rec, str) else -1
                    if isinstance(rec, str) and rec in RECORD_MODES and idx >= 0:
                        if rec == "strikes" and not self.radio_execute.isChecked():
                            warnings.append("common: ignored record_mode 'strikes' while read-only")
                        else:
                            self.combo_record.setCurrentIndex(idx)
                    else:
                        warnings.append(f"common: ignored invalid record_mode {rec!r}")
                if "timer_enabled" in raw_common:
                    val = raw_common["timer_enabled"]
                    if type(val) is bool:
                        self.cb_timer.setChecked(val)
                    else:
                        warnings.append(f"common: ignored invalid timer_enabled {val!r}")
                if "seconds" in raw_common:
                    val = raw_common["seconds"]
                    if type(val) is int and 1 <= val <= 2_147_483_647:
                        self.spin_seconds.setValue(val)
                    else:
                        warnings.append(f"common: ignored invalid seconds {val!r}")
                if "include_candidates" in raw_common:
                    val = raw_common["include_candidates"]
                    if type(val) is bool:
                        self.cb_candidates.setChecked(val)
                    else:
                        warnings.append(f"common: ignored invalid include_candidates {val!r}")
                if "skip_aligned_turn" in raw_common:
                    val = raw_common["skip_aligned_turn"]
                    if type(val) is bool:
                        self.cb_skip_turn.setChecked(val)
                    else:
                        warnings.append(f"common: ignored invalid skip_aligned_turn {val!r}")

            active_job = self._active_job()
            raw_client = data.get("client")
            if isinstance(raw_client, Mapping):
                if "predict_attacks" in raw_client:
                    val = raw_client["predict_attacks"]
                    if type(val) is bool:
                        self._predict_attacks = val
                        if not val:
                            self._one_shot = False
                    else:
                        warnings.append(f"client: ignored invalid predict_attacks {val!r}")
                if "one_shot" in raw_client:
                    val = raw_client["one_shot"]
                    if type(val) is bool:
                        self._one_shot = bool(val and self._predict_attacks)
                    else:
                        warnings.append(f"client: ignored invalid one_shot {val!r}")
                if "mode" in raw_client:
                    mode_val = raw_client["mode"]
                    if (
                        isinstance(mode_val, str)
                        and mode_val in self._env_order
                        and active_job is not None
                        and not active_job.error
                        and active_job.capabilities.supports_mode(mode_val)
                    ):
                        self.env_tabs.setCurrentIndex(self._env_order.index(mode_val))
                    else:
                        warnings.append(f"client: ignored unsupported or invalid mode {mode_val!r}")

            raw_jobs = data.get("jobs")
            if isinstance(raw_jobs, Mapping):
                for job in self._spec.jobs:
                    if job.error:
                        continue
                    entry = raw_jobs.get(job.job)
                    if not isinstance(entry, Mapping):
                        continue
                    jw = self._job_widgets[job.job]
                    state = self._key_state[job.job]
                    env = self._by_job[job.job]
                    caps = job.capabilities

                    raw_prefs = entry.get("prefs")
                    if isinstance(raw_prefs, Mapping):
                        hp, mp = self._supply_by_job.get(job.job, self.defaults.supply)
                        if "hp_pct" in raw_prefs:
                            val = raw_prefs["hp_pct"]
                            if not isinstance(val, bool) and type(val) in (int, float) and isfinite(float(val)) and 0.0 <= float(val) <= 100.0:
                                hp = float(val)
                            else:
                                warnings.append(f"{job.job}: ignored invalid hp_pct {val!r}")
                        if "mp_pct" in raw_prefs:
                            val = raw_prefs["mp_pct"]
                            if not isinstance(val, bool) and type(val) in (int, float) and isfinite(float(val)) and 0.0 <= float(val) <= 100.0:
                                mp = float(val)
                            else:
                                warnings.append(f"{job.job}: ignored invalid mp_pct {val!r}")
                        self._supply_by_job[job.job] = (hp, mp)

                        pause = HealthPause.read(raw_prefs)
                        if pause is not None:
                            self._pause_by_job[job.job] = pause
                        elif "hp_stop_pct" in raw_prefs or "hp_stop_enabled" in raw_prefs:
                            self._pause_by_job.pop(job.job, None)
                            warnings.append(f"{job.job}: ignored invalid HP pause option")

                        raw_buffs = raw_prefs.get("buffs")
                        if isinstance(raw_buffs, Mapping):
                            for buff_name, val in raw_buffs.items():
                                cb = jw.buff_checks.get(buff_name)
                                if cb is None:
                                    continue
                                if type(val) is bool:
                                    cb.setChecked(val)
                                else:
                                    warnings.append(f"{job.job}: ignored invalid buff {buff_name!r}={val!r}")

                        raw_st = raw_prefs.get("stationary")
                        if isinstance(raw_st, Mapping):
                            if "loot" in raw_st:
                                val = raw_st["loot"]
                                if type(val) is bool and caps.has_stationary_loot and not caps.loot_key_error:
                                    env["stationary"]["loot"] = val
                                elif type(val) is not bool:
                                    warnings.append(f"{job.job}: ignored invalid stationary.loot {val!r}")
                            if "return" in raw_st:
                                val = raw_st["return"]
                                if type(val) is bool and caps.supports_stationary:
                                    env["stationary"]["return"] = val
                                elif type(val) is not bool:
                                    warnings.append(f"{job.job}: ignored invalid stationary.return {val!r}")
                            if "return_priority_px" in raw_st:
                                val = raw_st["return_priority_px"]
                                limits = caps.return_priority
                                if limits and type(val) is int and limits[0] <= val <= limits[1]:
                                    env["stationary"]["return_priority_px"] = val
                                else:
                                    warnings.append(f"{job.job}: ignored invalid stationary.return_priority_px {val!r}")

                        raw_same = raw_prefs.get("same")
                        if isinstance(raw_same, Mapping) and "platform_atlas" in raw_same:
                            val = raw_same["platform_atlas"]
                            if isinstance(val, str) and "\x00" not in val:
                                if caps.supports_platform_atlas:
                                    env["same"]["platform_atlas"] = val.strip()
                            else:
                                warnings.append(f"{job.job}: ignored invalid platform_atlas {val!r}")

                        if "pet_food_enabled" in raw_prefs:
                            val = raw_prefs["pet_food_enabled"]
                            if type(val) is bool:
                                if caps.has_pet_food and caps.pet_food_key:
                                    state.pet_food_enabled = val
                            else:
                                warnings.append(f"{job.job}: ignored invalid pet_food_enabled {val!r}")

                    raw_layout = entry.get("layout")
                    if isinstance(raw_layout, Mapping):
                        valid_layout, layout_warnings = self._validate_job_layout_prefs(
                            job, raw_layout, base_profile=base_profile
                        )
                        key_warns = [w for w in layout_warnings if "attack_reach" not in w]
                        warnings.extend(layout_warnings)
                        if any(k in valid_layout for k in ("logical_key", "attack_binding")):
                            if job.job in self._before_stationary:
                                prev_logical, _prev_binding = self._before_stationary.pop(job.job)
                                if "logical_key" not in valid_layout:
                                    state.logical_key = prev_logical
                        if "logical_key" in valid_layout:
                            state.logical_key = valid_layout["logical_key"]
                        if "attack_binding" in valid_layout:
                            state.attack_binding = valid_layout["attack_binding"]
                        if "low_trigger" in valid_layout:
                            state.low_trigger = valid_layout["low_trigger"]
                        if "high_trigger" in valid_layout:
                            state.high_trigger = valid_layout["high_trigger"]
                        for key in ("hp_key", "mp_key"):
                            if key in valid_layout:
                                setattr(state, key, valid_layout[key])
                        if "pet_food_key" in valid_layout:
                            state.pet_food_key = valid_layout["pet_food_key"]
                        if "attack_reach" in valid_layout:
                            jw.spin_reach.setValue(valid_layout["attack_reach"])
                        if key_warns:
                            self._key_errors[job.job] = key_warns[0]
                        else:
                            self._key_errors.pop(job.job, None)
        finally:
            self._syncing = prev_sync

        self._sync_supply_for_active_job()
        self._sync_mode_constraints()
        self._record_warning()
        self._refresh_hints()
        return warnings

    def reset_preferences(self) -> None:
        """Reset user-editable preferences to defaults without altering auth, identity, or run state."""
        if self._session_locked or self._spec.error or not self._spec.jobs:
            return
        prev_sync = self._syncing
        self._syncing = True
        try:
            self._before_stationary.clear()
            self._key_errors.clear()
            self._predict_attacks = True
            self._one_shot = False
            self.cb_timer.setChecked(False)
            self.spin_seconds.setValue(self._spec.default_seconds or 120)
            rec_idx = self.combo_record.findData(self.defaults.record_mode)
            if rec_idx >= 0:
                self.combo_record.setCurrentIndex(rec_idx)
            self.cb_candidates.setChecked(self.defaults.include_candidates)
            self.cb_skip_turn.setChecked(True)
            if "same" in self._env_order:
                self.env_tabs.setCurrentIndex(self._env_order.index("same"))

            for job in self._spec.jobs:
                self._reset_job(job)

            active_job = self._active_job()
            if active_job is not None and active_job.job in self._by_job:
                self._env_state = self._by_job[active_job.job]
        finally:
            self._syncing = prev_sync

        self._sync_supply_for_active_job()
        self._sync_mode_constraints()
        self._record_warning()
        self._refresh_hints()
