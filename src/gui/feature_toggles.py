"""
Collapsible quick-toggle dock providing categorized one-click feature switches.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from src.core.config import config
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, tr
from src.gui.hotkey_button import HotkeyButton
from src.gui.qt_compat import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)


@dataclass(frozen=True)
class FeatureToggleSpec:
    """Metadata describing a single live-toggleable module switch (and optional paired hotkey)."""

    toggle_id: str
    config_path: str
    default: bool
    i18n_key: str
    tooltip: str
    hotkey_path: str = ""
    hotkey_default: str = ""


SUPPLY_PERCEPTION_SPECS: Tuple[FeatureToggleSpec, ...] = (
    FeatureToggleSpec(
        "hp_enabled",
        "safety.health_monitor.hp_enabled",
        True,
        "toggles.items.hp_enabled",
        "HP 低于阈值且 HUD 有效时自动喝红药 [safety.health_monitor.hp_enabled]",
        hotkey_path="keybindings.potion_hp",
        hotkey_default="page down",
    ),
    FeatureToggleSpec(
        "mp_enabled",
        "safety.health_monitor.mp_enabled",
        True,
        "toggles.items.mp_enabled",
        "MP 低于阈值且 HUD 有效时自动喝蓝药 [safety.health_monitor.mp_enabled]",
        hotkey_path="keybindings.potion_mp",
        hotkey_default="page up",
    ),
    FeatureToggleSpec(
        "yolo_detection",
        "vision.detection.enabled",
        True,
        "toggles.items.yolo_detection",
        "启用实时 YOLOv8 怪物与掉落物视觉识别 [vision.detection.enabled]",
    ),
    FeatureToggleSpec(
        "debug_log_all_candidates",
        "vision.detection.debug_log_all_candidates",
        False,
        "perception_panel.debug_keep_candidates",
        "在日志调试模式下同时保留低于主阈值的原始 YOLO 候选日志 [vision.detection.debug_log_all_candidates]",
    ),
)


FEATURE_GROUPS: Tuple[Tuple[str, str, Tuple[FeatureToggleSpec, ...]], ...] = (
    (
        "navigation",
        "toggles.groups.navigation",
        (
            FeatureToggleSpec(
                "single_platform_guard",
                "navigation.single_platform_guard",
                True,
                "toggles.items.single_platform_guard",
                "角色跌落当前平台且无可用绳索时自动停键暂停并蜂鸣报警 [navigation.single_platform_guard]",
            ),
            FeatureToggleSpec(
                "enable_dynamic_hunting",
                "navigation.enable_dynamic_hunting",
                True,
                "toggles.items.enable_dynamic_hunting",
                "巡航中检测同层或射程内怪物时自动接近或转身用主攻击键出手 [navigation.enable_dynamic_hunting]",
                hotkey_path="keybindings.attack",
                hotkey_default="ctrl",
            ),
            FeatureToggleSpec(
                "finisher_enabled",
                "combat.finisher.enabled",
                False,
                "toggles.items.finisher_enabled",
                "检测到怪物残血红条（或连续主攻N次未击杀）时自动改用副攻击快捷键补刀 [combat.finisher.enabled]",
                hotkey_path="keybindings.sub_attack",
                hotkey_default="c",
            ),
            FeatureToggleSpec(
                "buffs_enabled",
                "combat.buffs_enabled",
                True,
                "toggles.items.buffs_enabled",
                "按职业脚本间隔自动施放 Buff 技能 [combat.buffs_enabled]",
            ),
            FeatureToggleSpec(
                "auto_loot",
                "combat.auto_loot.enabled",
                False,
                "toggles.items.auto_loot",
                "巡航与战斗空隙定时点按拾取键，YOLO 检出同平台掉落物时安全走近连按拾取 [combat.auto_loot.enabled]",
                hotkey_path="keybindings.loot",
                hotkey_default="z",
            ),
        ),
    ),
    (
        "safety",
        "toggles.groups.safety",
        (
            FeatureToggleSpec(
                "focus_guard",
                "safety.focus_guard.enabled",
                True,
                "toggles.items.focus_guard",
                "切换出游戏窗口时仅阻塞按键操作（不改变运行/暂停状态），切回后自动继续 [safety.focus_guard.enabled]",
            ),
            FeatureToggleSpec(
                "watchdog_enabled",
                "safety.watchdog.enabled",
                True,
                "toggles.items.watchdog_enabled",
                "位置长期停滞时执行防卡死恢复（可随时关闭以便定点站桩测试） [safety.watchdog.enabled]",
            ),
            FeatureToggleSpec(
                "watchdog_allow_jump",
                "navigation.watchdog_allow_jump",
                False,
                "toggles.items.watchdog_allow_jump",
                "防卡死恢复时是否允许跳跃（单平台防掉落测试建议关闭） [navigation.watchdog_allow_jump]",
            ),
            FeatureToggleSpec(
                "alert_sound",
                "safety.player_alert.alert_sound",
                True,
                "toggles.items.alert_sound",
                "陌生人进入地图或触发安全警报时播放系统提示音 [safety.player_alert.alert_sound]",
            ),
            FeatureToggleSpec(
                "lie_detector",
                "safety.lie_detector.enabled",
                True,
                "toggles.items.lie_detector",
                "局部模式下识别到疑似提示会松键停机，等待人工接管。仅验证过部分样例，需全程在场。 [safety.lie_detector.enabled]",
            ),
        ),
    ),
)


VALID_PATROL_MODES: Tuple[str, ...] = ("generic", "routine", "local", "single_platform", "off")

_LOCAL_DISABLED_TOGGLE_IDS: Tuple[str, ...] = (
    "finisher_enabled",
    "buffs_enabled",
    "auto_loot",
)


def is_local_patrol_available() -> bool:
    """Return True when the active profile defines a `navigation.local_patrol` settings dict."""
    return isinstance(config.get("navigation.local_patrol"), dict)


def is_single_platform_combat_available() -> bool:
    """Return True only when the active profile enables `navigation.single_platform.enabled`."""
    return config.get("navigation.single_platform.enabled", False) is True


def is_single_platform_candidates_available() -> bool:
    """Return True only when single-platform combat is enabled and the profile configures candidate templates."""
    if not is_single_platform_combat_available():
        return False
    sp_cfg = config.get("navigation.single_platform")
    if not isinstance(sp_cfg, dict):
        return False
    candidate_dir = sp_cfg.get("candidate_directory")
    has_dir = isinstance(candidate_dir, str) and bool(candidate_dir.strip())
    return has_dir and "include_candidates" in sp_cfg


def build_toggle_row_widget(
    spec: FeatureToggleSpec,
    parent: QWidget,
    on_toggled: Callable[[FeatureToggleSpec, bool], None],
    on_hotkey_changed: Callable[[str, str], None],
) -> Tuple[QWidget, QCheckBox, Optional[HotkeyButton]]:
    """Create a checkbox (and optional HotkeyButton) widget cleanly shared across dock panels."""
    cb = QCheckBox(parent)
    cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    cb.setToolTip(spec.tooltip)
    cb.toggled.connect(lambda checked, s=spec: on_toggled(s, bool(checked)))

    if not spec.hotkey_path:
        return cb, cb, None

    row_widget = QWidget(parent)
    row_layout = QHBoxLayout(row_widget)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.setSpacing(5)
    row_layout.addWidget(cb)
    hk_btn = HotkeyButton(
        spec.hotkey_path,
        str(config.get(spec.hotkey_path, spec.hotkey_default)),
        parent=row_widget,
    )
    hk_btn.hotkey_changed.connect(on_hotkey_changed)
    row_layout.addWidget(hk_btn)
    row_layout.addStretch()
    return row_widget, cb, hk_btn


def apply_toggle_config_change(spec: FeatureToggleSpec, checked: bool) -> None:
    """Persist toggle change and keep master health_monitor gate enabled when turning on HP/MP."""
    if checked and spec.config_path in (
        "safety.health_monitor.hp_enabled",
        "safety.health_monitor.mp_enabled",
    ) and not config.get("safety.health_monitor.enabled", True):
        config.save_user_override("safety.health_monitor.enabled", True)
    config.save_user_override(spec.config_path, checked)


def apply_yolo_confidence_threshold(threshold: float, persist: bool = True) -> float:
    """
    Update `vision.detection.confidence_threshold` and keep hysteresis/candidate floors
    synchronized whenever the main threshold drops below their baseline values.
    """
    clamped = round(max(0.15, min(0.95, float(threshold))), 2)
    cur_keep = float(config.get("vision.detection.track_keep_confidence", 0.30))
    cur_cand = float(config.get("vision.detection.candidate_confidence_threshold", 0.25))

    updates: Dict[str, float] = {"vision.detection.confidence_threshold": clamped}
    if clamped < cur_keep:
        updates["vision.detection.track_keep_confidence"] = clamped
    elif clamped >= 0.30 and cur_keep < 0.30:
        updates["vision.detection.track_keep_confidence"] = 0.30

    if clamped < cur_cand:
        updates["vision.detection.candidate_confidence_threshold"] = clamped
    elif clamped >= 0.25 and cur_cand < 0.25:
        updates["vision.detection.candidate_confidence_threshold"] = 0.25

    if persist:
        config.save_user_overrides(updates)
    else:
        for kp, val in updates.items():
            config.set(kp, val)
    return clamped


def apply_potion_threshold(key_path: str, value: int, persist: bool = True) -> int:
    """Update integer HP or MP potion trigger percentage (`safety.health_monitor.hp_threshold` / `mp_threshold`)."""
    clamped = max(5, min(95, int(round(value))))
    if persist:
        config.save_user_override(key_path, clamped)
    else:
        config.set(key_path, clamped)
    return clamped


def apply_perception_fps_limit(fps: int, persist: bool = True) -> int:
    """Update perception loop max FPS (`vision.perception_fps_limit`, clamped to [5, 60])."""
    clamped = max(5, min(60, int(round(fps))))
    if persist:
        config.save_user_override("vision.perception_fps_limit", clamped)
    else:
        config.set("vision.perception_fps_limit", clamped)
    return clamped


class FeatureTogglePanel(QFrame):
    """Collapsible bottom panel organizing Navigation/Combat (with exclusive patrol modes) & Safety toggles."""

    toggle_changed = Signal(str, bool)
    hotkey_changed = Signal(str, str)
    patrol_mode_changed = Signal(str)
    defaults_restored = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._collapsed = False
        self._group_boxes: Dict[str, tuple[str, QGroupBox]] = {}
        self._checkboxes: Dict[str, tuple[FeatureToggleSpec, QCheckBox]] = {}
        self._hotkey_buttons: Dict[str, tuple[FeatureToggleSpec, HotkeyButton]] = {}

        self.setObjectName("FeatureTogglePanel")
        self.setStyleSheet(
            """
            #FeatureTogglePanel {
                background-color: #171a20;
                border: 1px solid #2b313c;
                border-radius: 6px;
            }
            #FeatureTogglePanel QGroupBox {
                color: #93c5fd;
                font-weight: bold;
                font-size: 12px;
                border: 1px solid #2b313c;
                border-radius: 5px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #1c2028;
            }
            #FeatureTogglePanel QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            #FeatureTogglePanel QCheckBox, #FeatureTogglePanel QRadioButton {
                color: #e5e7eb;
                font-size: 12px;
                spacing: 6px;
            }
            #FeatureTogglePanel QCheckBox:unchecked, #FeatureTogglePanel QRadioButton:unchecked {
                color: #9ca3af;
            }
            #FeatureTogglePanel QCheckBox:disabled, #FeatureTogglePanel QRadioButton:disabled {
                color: #5b6370;
            }
            #FeatureTogglePanel QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border-radius: 3px;
                border: 1px solid #4b5563;
                background-color: #111318;
            }
            #FeatureTogglePanel QCheckBox::indicator:checked {
                background-color: #2e7d32;
                border-color: #4caf50;
            }
            #FeatureTogglePanel QCheckBox::indicator:disabled {
                border-color: #323844;
                background-color: #14171d;
            }
            #FeatureTogglePanel QCheckBox::indicator:checked:disabled {
                background-color: #2f3c33;
                border-color: #3d4f42;
            }
            """
        )

        self._init_ui()
        self.retranslate_ui()
        self.refresh_from_config()
        self._lang_handler = lambda _: self._on_language_changed()
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

    def _on_language_changed(self) -> None:
        try:
            self.retranslate_ui()
        except RuntimeError:
            self.cleanup()

    def cleanup(self) -> None:
        """Unsubscribe global event bus listeners when widget closes."""
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 6)
        root.setSpacing(4)

        # Compact header bar with collapse toggle, enabled counter, and reset-to-defaults button
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)

        self.btn_collapse = QPushButton()
        self.btn_collapse.setFlat(True)
        self.btn_collapse.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_collapse.setStyleSheet("color: #e5e7eb; font-weight: bold; font-size: 12px; text-align: left; padding: 2px 6px;")
        self.btn_collapse.clicked.connect(self.toggle_collapsed)
        header.addWidget(self.btn_collapse)

        self.lbl_summary = QLabel()
        self.lbl_summary.setStyleSheet("color: #9ca3af; font-size: 12px; padding-left: 4px;")
        header.addWidget(self.lbl_summary)

        header.addStretch()

        self.btn_reset = QPushButton()
        self.btn_reset.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reset.setFixedHeight(25)
        self.btn_reset.setStyleSheet(
            "background-color: #252a34; color: #d1d5db; border: 1px solid #374151; "
            "border-radius: 4px; font-size: 12px; padding: 2px 10px;"
        )
        self.btn_reset.clicked.connect(self._on_reset_defaults)
        header.addWidget(self.btn_reset)
        root.addLayout(header)

        # Two balanced grouped toggle cards: Navigation & Combat | Safety Guards
        self.cards_container = QWidget(self)
        cards_layout = QHBoxLayout(self.cards_container)
        cards_layout.setContentsMargins(0, 0, 0, 0)
        cards_layout.setSpacing(10)

        for group_id, group_i18n_key, specs in FEATURE_GROUPS:
            box = QGroupBox(self.cards_container)
            grid = QGridLayout(box)
            grid.setContentsMargins(10, 6, 10, 6)
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(4)

            row_offset = 0
            if group_id == "navigation":
                mode_row = QWidget(box)
                mode_layout = QVBoxLayout(mode_row)
                mode_layout.setContentsMargins(0, 0, 0, 2)
                mode_layout.setSpacing(3)

                mode_top = QHBoxLayout()
                mode_top.setContentsMargins(0, 0, 0, 0)
                mode_top.setSpacing(8)

                mode_bottom = QHBoxLayout()
                mode_bottom.setContentsMargins(18, 0, 0, 0)
                mode_bottom.setSpacing(8)

                self.cb_patrol_enabled = QCheckBox(mode_row)
                self.cb_patrol_enabled.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.cb_patrol_enabled.setStyleSheet("color: #cbd5e1; font-size: 12px; font-weight: bold;")
                self.cb_patrol_enabled.toggled.connect(self._on_patrol_enabled_toggled)
                mode_top.addWidget(self.cb_patrol_enabled)

                self.radio_mode_generic = QRadioButton(mode_row)
                self.radio_mode_generic.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.radio_mode_routine = QRadioButton(mode_row)
                self.radio_mode_routine.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.radio_mode_local = QRadioButton(mode_row)
                self.radio_mode_local.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.radio_mode_single_platform = QRadioButton(mode_row)
                self.radio_mode_single_platform.setFocusPolicy(Qt.FocusPolicy.NoFocus)

                self.patrol_mode_group = QButtonGroup(mode_row)
                self.patrol_mode_group.setExclusive(True)
                self.patrol_mode_group.addButton(self.radio_mode_generic)
                self.patrol_mode_group.addButton(self.radio_mode_routine)
                self.patrol_mode_group.addButton(self.radio_mode_local)
                self.patrol_mode_group.addButton(self.radio_mode_single_platform)

                self.radio_mode_generic.toggled.connect(
                    lambda checked: self._on_patrol_radio_toggled("generic", checked)
                )
                self.radio_mode_routine.toggled.connect(
                    lambda checked: self._on_patrol_radio_toggled("routine", checked)
                )
                self.radio_mode_local.toggled.connect(
                    lambda checked: self._on_patrol_radio_toggled("local", checked)
                )
                self.radio_mode_single_platform.toggled.connect(
                    lambda checked: self._on_patrol_radio_toggled("single_platform", checked)
                )

                mode_top.addWidget(self.radio_mode_generic)
                mode_top.addWidget(self.radio_mode_routine)
                mode_top.addStretch()

                mode_bottom.addWidget(self.radio_mode_local)
                mode_bottom.addWidget(self.radio_mode_single_platform)
                self.cb_target_only = QCheckBox(mode_row)
                self.cb_target_only.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.cb_target_only.toggled.connect(self._set_target_only)
                mode_bottom.addWidget(self.cb_target_only)
                mode_bottom.addStretch()

                mode_layout.addLayout(mode_top)
                mode_layout.addLayout(mode_bottom)

                self.include_candidates_row = QWidget(mode_row)
                include_candidates_layout = QHBoxLayout(self.include_candidates_row)
                include_candidates_layout.setContentsMargins(18, 0, 0, 0)
                include_candidates_layout.setSpacing(8)
                self.cb_include_candidates = QCheckBox(self.include_candidates_row)
                self.cb_include_candidates.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.cb_include_candidates.toggled.connect(self._set_include_candidates)
                include_candidates_layout.addWidget(self.cb_include_candidates)
                include_candidates_layout.addStretch()
                mode_layout.addWidget(self.include_candidates_row)

                grid.addWidget(mode_row, 0, 0, 1, 2)
                row_offset = 1

            for idx, spec in enumerate(specs):
                widget, cb, hk_btn = build_toggle_row_widget(
                    spec, box, self._on_checkbox_toggled, self._on_hotkey_changed
                )
                self._checkboxes[spec.toggle_id] = (spec, cb)
                if hk_btn is not None:
                    self._hotkey_buttons[spec.toggle_id] = (spec, hk_btn)
                grid.addWidget(widget, row_offset + (idx // 2), idx % 2)

            self._group_boxes[group_id] = (group_i18n_key, box)
            cards_layout.addWidget(box, 1)

        root.addWidget(self.cards_container)

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self.cards_container.setVisible(not self._collapsed)
        self._update_header_text()

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def _update_header_text(self) -> None:
        key = "toggles.title_collapsed" if self._collapsed else "toggles.title_expanded"
        self.btn_collapse.setText(tr(key))
        enabled_cnt = sum(1 for _, cb in self._checkboxes.values() if cb.isChecked())
        self.lbl_summary.setText(f"({enabled_cnt}/{len(self._checkboxes)})")

    def _local_mode_tooltip(self, local_available: bool) -> str:
        base = str(tr("toggles.mode_local_tip"))
        if local_available:
            return base
        return f"{base}\n{tr('toggles.mode_local_unavailable_tip')}"

    def _single_platform_mode_tooltip(self, available: bool) -> str:
        base = str(tr("toggles.mode_single_platform_tip"))
        if available:
            return base
        return f"{base}\n{tr('toggles.mode_single_platform_unavailable_tip')}"

    def _is_local_mode_ui_active(self) -> bool:
        return (
            hasattr(self, "cb_patrol_enabled")
            and hasattr(self, "radio_mode_local")
            and self.cb_patrol_enabled.isChecked()
            and self.radio_mode_local.isChecked()
        )

    def _set_target_only(self, checked: bool) -> None:
        config.save_user_override("navigation.local_target_only", checked)
        self._apply_local_mode_ui_state(True, is_local_patrol_available())
        self.toggle_changed.emit("navigation.local_target_only", checked)

    def _set_include_candidates(self, checked: bool) -> None:
        if not is_single_platform_candidates_available():
            self.refresh_from_config()
            return
        enabled = bool(checked)
        config.save_user_override("navigation.single_platform.include_candidates", enabled)
        self._apply_local_mode_ui_state(self._is_local_mode_ui_active(), is_local_patrol_available())
        self.toggle_changed.emit("navigation.single_platform.include_candidates", enabled)

    def _apply_local_mode_ui_state(self, local_active: bool, local_available: bool) -> None:
        """Apply visual-only labels, tooltips, and disabled state for local and single-platform modes."""
        if hasattr(self, "radio_mode_local"):
            self.radio_mode_local.setToolTip(self._local_mode_tooltip(local_available))
        if hasattr(self, "radio_mode_single_platform"):
            self.radio_mode_single_platform.setToolTip(
                self._single_platform_mode_tooltip(is_single_platform_combat_available())
            )
        targeted = bool(config.get("navigation.local_target_only", False))
        self.cb_target_only.setVisible(local_active and isinstance(config.get("navigation.local_target"), dict))
        self.cb_target_only.setText(tr("toggles.items.local_target_only"))
        self.cb_target_only.setToolTip(tr("toggles.items.local_target_tip"))
        self.cb_target_only.blockSignals(True)
        self.cb_target_only.setChecked(targeted)
        self.cb_target_only.blockSignals(False)

        single_platform_active = str(config.get("navigation.patrol_mode", "generic")).strip().lower() == "single_platform"
        candidates_available = is_single_platform_candidates_available()
        show_candidates = single_platform_active and candidates_available
        include_candidates = candidates_available and (
            config.get("navigation.single_platform.include_candidates", False) is True
        )
        if hasattr(self, "include_candidates_row"):
            self.include_candidates_row.setVisible(show_candidates)
        if hasattr(self, "cb_include_candidates"):
            self.cb_include_candidates.setVisible(show_candidates)
            self.cb_include_candidates.setEnabled(show_candidates)
            self.cb_include_candidates.setText(tr("toggles.items.single_platform_include_candidates"))
            self.cb_include_candidates.setToolTip(tr("toggles.items.single_platform_include_candidates_tip"))
            self.cb_include_candidates.blockSignals(True)
            self.cb_include_candidates.setChecked(include_candidates)
            self.cb_include_candidates.blockSignals(False)

        hunting_entry = self._checkboxes.get("enable_dynamic_hunting")
        if hunting_entry is not None:
            h_spec, h_cb = hunting_entry
            if local_active:
                h_cb.setText(tr("toggles.items.local_target" if targeted else "toggles.items.enable_dynamic_hunting_local"))
                h_cb.setToolTip(tr("toggles.items.local_target_tip" if targeted else "toggles.items.enable_dynamic_hunting_local_tip"))
            else:
                h_cb.setText(str(tr(h_spec.i18n_key)))
                h_cb.setToolTip(h_spec.tooltip)

        limit_features = local_active or single_platform_active
        disabled_tip = str(tr("toggles.local_disabled_tip"))
        for tid in _LOCAL_DISABLED_TOGGLE_IDS:
            entry = self._checkboxes.get(tid)
            if entry is not None:
                t_spec, t_cb = entry
                t_cb.setEnabled(not limit_features)
                t_cb.setToolTip(disabled_tip if limit_features else t_spec.tooltip)
            hk_entry = self._hotkey_buttons.get(tid)
            if hk_entry is not None:
                _, hk_btn = hk_entry
                hk_btn.setEnabled(not limit_features)
                if limit_features:
                    hk_btn.setToolTip(disabled_tip)
                else:
                    hk_btn.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.btn_reset.setText(tr("toggles.reset"))
        if hasattr(self, "cb_patrol_enabled"):
            self.cb_patrol_enabled.setText(tr("toggles.patrol_mode_label"))
            self.cb_patrol_enabled.setToolTip(tr("toggles.mode_off_tip"))
            self.radio_mode_generic.setText(tr("toggles.mode_generic"))
            self.radio_mode_generic.setToolTip(tr("toggles.mode_generic_tip"))
            self.radio_mode_routine.setText(tr("toggles.mode_routine"))
            self.radio_mode_routine.setToolTip(tr("toggles.mode_routine_tip"))
            if hasattr(self, "radio_mode_local"):
                self.radio_mode_local.setText(tr("toggles.mode_local"))
            if hasattr(self, "radio_mode_single_platform"):
                self.radio_mode_single_platform.setText(tr("toggles.mode_single_platform"))
        for _, (group_key, box) in self._group_boxes.items():
            box.setTitle(tr(group_key))
        for _, (spec, cb) in self._checkboxes.items():
            cb.setText(tr(spec.i18n_key))
            cb.setToolTip(spec.tooltip)
        for _, (_, btn) in self._hotkey_buttons.items():
            btn.retranslate_ui()
        self._apply_local_mode_ui_state(self._is_local_mode_ui_active(), is_local_patrol_available())
        self._update_header_text()

    def refresh_from_config(self) -> None:
        """Synchronize patrol-mode checkbox/radios, checkboxes, and hotkey badges silently with `config`."""
        raw_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        mode = raw_mode if raw_mode in VALID_PATROL_MODES else "generic"
        local_available = is_local_patrol_available()
        single_platform_available = is_single_platform_combat_available()
        remembered_sub = "generic" if bool(config.get("navigation.single_platform_mode", True)) else "routine"
        patrol_enabled = mode != "off"
        active_sub = mode if patrol_enabled else remembered_sub

        if hasattr(self, "cb_patrol_enabled") and hasattr(self, "radio_mode_generic"):
            self.cb_patrol_enabled.blockSignals(True)
            self.radio_mode_generic.blockSignals(True)
            self.radio_mode_routine.blockSignals(True)
            if hasattr(self, "radio_mode_local"):
                self.radio_mode_local.blockSignals(True)
            if hasattr(self, "radio_mode_single_platform"):
                self.radio_mode_single_platform.blockSignals(True)
            self.cb_patrol_enabled.setChecked(patrol_enabled)
            self.radio_mode_generic.setChecked(active_sub == "generic")
            self.radio_mode_routine.setChecked(active_sub == "routine")
            if hasattr(self, "radio_mode_local"):
                self.radio_mode_local.setChecked(active_sub == "local")
            if hasattr(self, "radio_mode_single_platform"):
                self.radio_mode_single_platform.setChecked(active_sub == "single_platform")
            self.radio_mode_generic.setEnabled(patrol_enabled)
            self.radio_mode_routine.setEnabled(patrol_enabled)
            if hasattr(self, "radio_mode_local"):
                self.radio_mode_local.setEnabled(patrol_enabled and local_available)
            if hasattr(self, "radio_mode_single_platform"):
                self.radio_mode_single_platform.setEnabled(patrol_enabled and single_platform_available)
            self.cb_patrol_enabled.blockSignals(False)
            self.radio_mode_generic.blockSignals(False)
            self.radio_mode_routine.blockSignals(False)
            if hasattr(self, "radio_mode_local"):
                self.radio_mode_local.blockSignals(False)
            if hasattr(self, "radio_mode_single_platform"):
                self.radio_mode_single_platform.blockSignals(False)

        for spec, cb in self._checkboxes.values():
            val = bool(config.get(spec.config_path, spec.default))
            cb.blockSignals(True)
            cb.setChecked(val)
            cb.blockSignals(False)
        for spec, btn in self._hotkey_buttons.values():
            btn.set_key_name(str(config.get(spec.hotkey_path, spec.hotkey_default)))
        self._apply_local_mode_ui_state(mode == "local", local_available)
        self._update_header_text()

    def get_checkbox(self, toggle_id: str) -> QCheckBox | None:
        entry = self._checkboxes.get(toggle_id)
        return entry[1] if entry else None

    def get_hotkey_button(self, toggle_id: str) -> HotkeyButton | None:
        entry = self._hotkey_buttons.get(toggle_id)
        return entry[1] if entry else None

    def all_config_paths(self) -> List[str]:
        paths = [
            "navigation.patrol_mode",
            "navigation.local_target_only",
            "navigation.single_platform_mode",
            "navigation.single_platform.include_candidates",
            "safety.health_monitor.hp_threshold",
            "safety.health_monitor.mp_threshold",
            "vision.detection.confidence_threshold",
            "vision.detection.track_keep_confidence",
            "vision.detection.candidate_confidence_threshold",
            "vision.perception_fps_limit",
        ]
        for spec, _ in self._checkboxes.values():
            if spec.config_path not in paths:
                paths.append(spec.config_path)
        for spec, _ in self._hotkey_buttons.values():
            if spec.hotkey_path and spec.hotkey_path not in paths:
                paths.append(spec.hotkey_path)
        for spec in SUPPLY_PERCEPTION_SPECS:
            if spec.config_path not in paths:
                paths.append(spec.config_path)
            if spec.hotkey_path and spec.hotkey_path not in paths:
                paths.append(spec.hotkey_path)
        return paths

    def _on_patrol_enabled_toggled(self, checked: bool) -> None:
        local_available = is_local_patrol_available()
        single_platform_available = is_single_platform_combat_available()
        if hasattr(self, "radio_mode_generic") and hasattr(self, "radio_mode_routine"):
            self.radio_mode_generic.setEnabled(checked)
            self.radio_mode_routine.setEnabled(checked)
            has_local_radio = hasattr(self, "radio_mode_local")
            if has_local_radio:
                self.radio_mode_local.setEnabled(checked and local_available)
            has_single_radio = hasattr(self, "radio_mode_single_platform")
            if has_single_radio:
                self.radio_mode_single_platform.setEnabled(checked and single_platform_available)

            if has_local_radio and self.radio_mode_local.isChecked():
                if local_available:
                    sub_mode = "local"
                else:
                    sub_mode = "generic" if bool(config.get("navigation.single_platform_mode", True)) else "routine"
                    if checked:
                        self.radio_mode_generic.blockSignals(True)
                        self.radio_mode_routine.blockSignals(True)
                        self.radio_mode_local.blockSignals(True)
                        if has_single_radio:
                            self.radio_mode_single_platform.blockSignals(True)
                        self.radio_mode_generic.setChecked(sub_mode == "generic")
                        self.radio_mode_routine.setChecked(sub_mode == "routine")
                        self.radio_mode_local.setChecked(False)
                        if has_single_radio:
                            self.radio_mode_single_platform.setChecked(False)
                        self.radio_mode_generic.blockSignals(False)
                        self.radio_mode_routine.blockSignals(False)
                        self.radio_mode_local.blockSignals(False)
                        if has_single_radio:
                            self.radio_mode_single_platform.blockSignals(False)
            elif has_single_radio and self.radio_mode_single_platform.isChecked():
                if single_platform_available:
                    sub_mode = "single_platform"
                else:
                    sub_mode = "generic" if bool(config.get("navigation.single_platform_mode", True)) else "routine"
                    if checked:
                        self.radio_mode_generic.blockSignals(True)
                        self.radio_mode_routine.blockSignals(True)
                        if has_local_radio:
                            self.radio_mode_local.blockSignals(True)
                        self.radio_mode_single_platform.blockSignals(True)
                        self.radio_mode_generic.setChecked(sub_mode == "generic")
                        self.radio_mode_routine.setChecked(sub_mode == "routine")
                        if has_local_radio:
                            self.radio_mode_local.setChecked(False)
                        self.radio_mode_single_platform.setChecked(False)
                        self.radio_mode_generic.blockSignals(False)
                        self.radio_mode_routine.blockSignals(False)
                        if has_local_radio:
                            self.radio_mode_local.blockSignals(False)
                        self.radio_mode_single_platform.blockSignals(False)
            elif self.radio_mode_routine.isChecked():
                sub_mode = "routine"
            else:
                sub_mode = "generic"
        else:
            sub_mode = "generic" if bool(config.get("navigation.single_platform_mode", True)) else "routine"
        self._on_patrol_mode_selected(sub_mode if checked else "off")

    def _on_patrol_radio_toggled(self, mode: str, checked: bool) -> None:
        if not checked:
            return
        if mode == "local" and not is_local_patrol_available():
            self.refresh_from_config()
            return
        if mode == "single_platform" and not is_single_platform_combat_available():
            self.refresh_from_config()
            return
        if not hasattr(self, "cb_patrol_enabled") or self.cb_patrol_enabled.isChecked():
            self._on_patrol_mode_selected(mode)

    def _on_patrol_mode_selected(self, mode: str) -> None:
        config.save_user_override("navigation.patrol_mode", mode)
        if mode in ("generic", "routine"):
            config.save_user_override("navigation.single_platform_mode", mode == "generic")
        self._apply_local_mode_ui_state(mode == "local", is_local_patrol_available())
        self.patrol_mode_changed.emit(mode)
        self.toggle_changed.emit("navigation.patrol_mode", mode != "off")

    def _on_hotkey_changed(self, key_path: str, key_name: str) -> None:
        config.save_user_override(key_path, key_name)
        self.hotkey_changed.emit(key_path, key_name)

    def _on_checkbox_toggled(self, spec: FeatureToggleSpec, checked: bool) -> None:
        apply_toggle_config_change(spec, checked)
        self._update_header_text()
        self.toggle_changed.emit(spec.config_path, checked)

    def _on_reset_defaults(self) -> None:
        config.reset_overrides_to_defaults(self.all_config_paths())
        self.refresh_from_config()
        self.defaults_restored.emit()
