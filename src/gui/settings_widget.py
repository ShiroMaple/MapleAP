"""
Categorized, searchable, localized Settings panel for MSAP configuration management.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import yaml

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, i18n, tr
from src.gui.feature_toggles import (
    is_local_patrol_available,
    is_single_platform_combat_available,
)
from src.gui.qt_compat import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)


class _NoWheelSpinBox(QSpinBox):
    """QSpinBox that ignores wheel scrolling unless explicitly focused."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that ignores wheel scrolling unless explicitly focused."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class _NoWheelComboBox(QComboBox):
    """QComboBox that ignores wheel scrolling unless explicitly focused."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


@dataclass(frozen=True)
class _FieldEntry:
    category_id: str
    group_id: str
    key_path: str
    display_name: str
    group_name: str
    row_widget: QWidget
    group_widget: QFrame
    name_label: Optional[QLabel] = None
    editor_widget: Optional[QWidget] = None
    base_tooltip: str = ""


# Ordered top-level navigation categories -> matching top-level YAML keys
_CATEGORY_TOP_KEYS: List[Tuple[str, Tuple[str, ...]]] = [
    ("system_window", ("active_profile", "profile_name", "description", "system", "window")),
    ("input", ("input",)),
    ("keybindings", ("keybindings",)),
    ("combat", ("combat",)),
    ("navigation", ("navigation",)),
    ("physics", ("physics",)),
    ("vision", ("vision",)),
    ("safety", ("safety",)),
]

_READONLY_KEYS = {"active_profile", "profile_name", "description"}

_HIDDEN_SETTINGS = {
    "combat.jobs",
    "combat.buff_scheduler.entries",
    "vision.detection.scene",
    "vision.detection.motion",
    "vision.detection.density",
    "vision.detection.sample_studio",
    "vision.detection.template_benchmark",  # Profile controls the live species allowlist.
    # Older user configs can still contain the retired near/far YOLO settings.
    "vision.detection.far_confidence_threshold",
    "vision.detection.partition_enabled",
    "vision.detection.near_roi_width_px",
    "vision.detection.near_roi_height_px",
    "vision.detection.far_scan_interval_frames",
}

_ENUM_OPTIONS: Dict[str, List[str]] = {
    "window.match_mode": ["contains", "exact", "regex"],
    "input.backend": ["auto", "windows", "macos"],
    "vision.detection.device": ["auto", "cpu", "cuda"],
    "vision.minimap.player_marker_mode": ["auto", "hsv_yellow", "template"],
    "navigation.patrol_mode": ["generic", "routine", "local", "single_platform", "off"],
}


def _is_disabled_in_local_mode(key_path: str) -> bool:
    return (
        key_path == "combat.buffs_enabled"
        or key_path.startswith("combat.buff_scheduler.")
        or key_path.startswith("combat.finisher.")
        or key_path.startswith("combat.auto_loot.")
    )


def _category_for_key(key_path: str) -> str:
    top_key = key_path.split(".", 1)[0]
    for cat_id, prefixes in _CATEGORY_TOP_KEYS:
        if top_key in prefixes:
            return cat_id
    return "system_window"


def _group_id_for_key(key_path: str) -> str:
    parts = key_path.split(".")
    if len(parts) == 1:
        return "profile"
    if parts[0] == "input" and len(parts) >= 3 and parts[1] == "humanizer":
        return "input__humanizer"
    if parts[0] == "vision" and len(parts) >= 4 and parts[1] == "minimap" and parts[2] == "player_hsv":
        return "vision__minimap__player_hsv"
    if parts[0] in ("vision", "safety", "combat", "navigation") and len(parts) >= 3:
        return f"{parts[0]}__{parts[1]}"
    return parts[0]


def _translate_group(group_id: str) -> str:
    key = f"config_schema.groups.{group_id}"
    translated = tr(key)
    if translated != key:
        return str(translated)
    return group_id.replace("__", " / ").replace("_", " ").title()


def _translate_field(key_path: str) -> str:
    norm = key_path.replace(".", "__")
    key = f"config_schema.fields.{norm}"
    translated = tr(key)
    if translated != key:
        return str(translated)
    return key_path.split(".")[-1].replace("_", " ").title()


def _numeric_params(key_path: str, is_float: bool) -> Tuple[float, float, float, int, str]:
    """Return (min, max, step, decimals, suffix) tailored to a numeric setting."""
    leaf = key_path.split(".")[-1]
    if is_float:
        if "humanizer" in key_path or leaf.endswith("_sec"):
            return (0.0, 60.0, 0.005 if "humanizer" in key_path else 0.05, 3, " s")
        if leaf.endswith("_ms"):
            return (0.0, 10000.0, 5.0, 1, " ms")
        if "ratio" in leaf or leaf.endswith("_threshold"):
            return (0.0, 1.0, 0.05, 2, "")
        if "seconds" in leaf:
            return (0.0, 3600.0, 0.1, 2, " s")
        if leaf.endswith("_per_sec"):
            return (0.1, 500.0, 0.5, 1, " px/s")
        if any(tok in leaf for tok in ("_px", "reach", "tolerance", "_dx")):
            return (0.0, 5000.0, 0.5, 1, " px")
        return (-10000.0, 10000.0, 0.1, 2, "")

    if "player_hsv" in key_path:
        return (0, 255, 1, 0, "")
    if leaf.endswith("_threshold"):
        return (0, 100, 1, 0, " %")
    if leaf == "perception_fps_limit":
        return (5, 60, 1, 0, " FPS")
    if leaf == "fps_limit":
        return (5, 60, 1, 0, " FPS")
    if leaf in ("cpu_threads", "ocr_cpu_threads"):
        return (1, 16, 1, 0, "")
    if leaf == "burst_taps":
        return (1, 10, 1, 0, "")
    if leaf == "unresponsive_mob_max_hits":
        return (1, 30, 1, 0, "")
    if leaf in ("width", "height"):
        return (100, 7680, 1, 0, " px")
    if leaf.endswith("_hours"):
        return (1, 168, 1, 0, " h")
    if leaf.endswith("_seconds") or leaf.endswith("_timeout"):
        return (1, 86400, 1, 0, " s")
    return (-100000, 100000, 1, 0, "")


class SettingsWidget(QWidget):
    """Categorized, searchable configuration editor with typed controls and full i18n key labels."""

    settings_saved = Signal(str)
    settings_reloaded = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._block_signals: bool = False
        self._field_entries: List[_FieldEntry] = []
        self._group_cards: List[Tuple[str, str, QFrame]] = []
        self._pending_commits: List[Callable[[], None]] = []
        self._checkbox_sync_cbs: List[Tuple[QCheckBox, QLabel]] = []
        self._dirty_overrides: Dict[str, Any] = {}
        self._selected_category: str = "all"
        self._lbl_single_platform_hint: Optional[QLabel] = None
        self._patrol_mode_combo: Optional[QComboBox] = None

        self._init_ui()
        self.retranslate_ui()
        self._lang_handler = self._on_external_language_change
        event_bus.subscribe(LanguageChangedEvent, self._lang_handler)

    def cleanup(self) -> None:
        event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # 1. Top Toolbar: Language, Profile, Search, Reload, Save
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.lbl_lang = QLabel()
        self.combo_lang = _NoWheelComboBox()
        for code, name in i18n.SUPPORTED_LANGUAGES.items():
            self.combo_lang.addItem(name, code)
        self.combo_lang.currentIndexChanged.connect(self._on_language_selected)
        top_bar.addWidget(self.lbl_lang)
        top_bar.addWidget(self.combo_lang)

        self.lbl_profile = QLabel()
        self.combo_profile = _NoWheelComboBox()
        self.combo_profile.setMinimumWidth(160)
        self.combo_profile.setMaximumWidth(240)
        self._populate_profiles()
        self.combo_profile.currentIndexChanged.connect(self._on_profile_selected)
        top_bar.addWidget(self.lbl_profile)
        top_bar.addWidget(self.combo_profile)

        self.search_input = QLineEdit()
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setMinimumWidth(180)
        self.search_input.setStyleSheet(
            "QLineEdit { background-color: #191c22; color: #eef2f7; border: 1px solid #353d4b; "
            "border-radius: 5px; padding: 5px 10px; }"
            "QLineEdit:focus { border-color: #3d7dca; }"
        )
        self.search_input.textChanged.connect(self._apply_filters)
        top_bar.addWidget(self.search_input, stretch=1)

        self.btn_reload = QPushButton()
        self.btn_reload.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reload.setStyleSheet("padding: 6px 10px; border-radius: 4px;")
        self.btn_reload.clicked.connect(self._on_reload)
        top_bar.addWidget(self.btn_reload)

        self.btn_save = QPushButton()
        self.btn_save.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_save.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 6px 12px; border-radius: 4px;"
        )
        self.btn_save.clicked.connect(self._on_save)
        top_bar.addWidget(self.btn_save)

        layout.addLayout(top_bar)

        # 2. Split Area: Category Navigation Sidebar + Scrollable Form Cards
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(4)

        self.category_list = QListWidget()
        self.category_list.setMinimumWidth(215)
        self.category_list.setMaximumWidth(265)
        self.category_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.category_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.category_list.setStyleSheet(
            "QListWidget { background-color: #191c22; border: 1px solid #2e3440; border-radius: 6px; padding: 4px; }"
            "QListWidget::item { color: #d4dce8; padding: 8px 10px; margin: 2px 0; border-radius: 5px; }"
            "QListWidget::item:hover { background-color: #252b36; }"
            "QListWidget::item:selected { background-color: #1f538d; color: white; font-weight: bold; }"
        )
        self.category_list.currentItemChanged.connect(self._on_category_selected)
        splitter.addWidget(self.category_list)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setStyleSheet("QScrollArea { background-color: #16191f; border-radius: 6px; }")

        self.cards_container = QWidget()
        self.cards_container.setStyleSheet("background-color: #16191f;")
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(10, 10, 10, 10)
        self.cards_layout.setSpacing(12)

        self.lbl_empty_state = QLabel()
        self.lbl_empty_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty_state.setStyleSheet("color: #8b95a5; font-size: 13px; padding: 32px;")
        self.lbl_empty_state.hide()
        self.cards_layout.addWidget(self.lbl_empty_state)
        self.cards_layout.addStretch()

        self.scroll_area.setWidget(self.cards_container)
        splitter.addWidget(self.scroll_area)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)

        layout.addWidget(splitter, stretch=1)

    def _populate_profiles(self) -> None:
        self.combo_profile.blockSignals(True)
        self.combo_profile.clear()
        profiles = config.list_profiles()
        active = config.get("active_profile", "classic_cn")

        for p_id in profiles:
            self.combo_profile.addItem(config.get_profile_label(p_id), p_id)

        idx = self.combo_profile.findData(active)
        if idx >= 0:
            self.combo_profile.setCurrentIndex(idx)
        self.combo_profile.blockSignals(False)

    def _on_profile_selected(self) -> None:
        if context.lie_detector_active:
            self.sync_profile_combo()
            return
        p_id = self.combo_profile.currentData()
        if p_id and p_id != config.get("active_profile"):
            prev_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
            config.switch_profile(p_id, persist=True)
            new_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
            if context.is_running and (
                (prev_mode != new_mode and "single_platform" in (prev_mode, new_mode))
                or (new_mode == "single_platform" and not is_single_platform_combat_available())
            ):
                from src.engine import engine
                engine.stop()
            self.populate_tree()
            parent = self.window()
            if hasattr(parent, "sync_profile_combo"):
                parent.sync_profile_combo()
            if hasattr(parent, "sync_feature_toggles"):
                parent.sync_feature_toggles()

    def sync_profile_combo(self) -> None:
        """Update profile selector without triggering a redundant reload."""
        self.combo_profile.blockSignals(True)
        active = config.get("active_profile", "")
        idx = self.combo_profile.findData(active)
        if idx >= 0:
            self.combo_profile.setCurrentIndex(idx)
        self.combo_profile.blockSignals(False)

    def _on_external_language_change(self, _event) -> None:
        try:
            self.retranslate_ui()
        except RuntimeError:
            event_bus.unsubscribe(LanguageChangedEvent, self._lang_handler)

    def retranslate_ui(self) -> None:
        """Update toolbar, category sidebar, and rebuild form cards in the active language."""
        self.lbl_lang.setText(tr("labels.language"))
        self.lbl_profile.setText(tr("labels.profile"))
        self.search_input.setPlaceholderText(tr("settings_ui.search_placeholder"))
        self.btn_reload.setText(tr("buttons.reload_defaults"))
        self.btn_save.setText(tr("buttons.save_config"))
        self.lbl_empty_state.setText(tr("settings_ui.empty_search"))

        self.combo_lang.blockSignals(True)
        idx = self.combo_lang.findData(i18n.current_language)
        if idx >= 0:
            self.combo_lang.setCurrentIndex(idx)
        self.combo_lang.blockSignals(False)

        self.populate_tree()

    def _on_language_selected(self) -> None:
        lang_code = self.combo_lang.currentData()
        if lang_code:
            i18n.set_language(lang_code)

    def _rebuild_category_list(self, match_counts: Optional[Dict[str, int]] = None) -> None:
        """Populate left sidebar category items with optional active-search hit badges."""
        self.category_list.blockSignals(True)
        self.category_list.clear()

        ordered_ids = ["all"] + [cat_id for cat_id, _ in _CATEGORY_TOP_KEYS]
        selected_row = 0
        for row_idx, cat_id in enumerate(ordered_ids):
            base_label = str(tr(f"config_schema.categories.{cat_id}"))
            if match_counts is not None:
                cnt = match_counts.get(cat_id, 0)
                label = f"{base_label}  ({cnt})"
            else:
                label = base_label
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, cat_id)
            self.category_list.addItem(item)
            if cat_id == self._selected_category:
                selected_row = row_idx

        self.category_list.setCurrentRow(selected_row)
        self.category_list.blockSignals(False)

    def _on_category_selected(self, current, _previous) -> None:
        if current is None:
            return
        self._selected_category = str(current.data(Qt.ItemDataRole.UserRole) or "all")
        self._apply_filters()
        self.scroll_area.verticalScrollBar().setValue(0)

    def _clear_cards(self) -> None:
        self._field_entries.clear()
        self._group_cards.clear()
        self._pending_commits.clear()
        self._checkbox_sync_cbs.clear()
        self._lbl_single_platform_hint = None
        self._patrol_mode_combo = None

        for i in reversed(range(self.cards_layout.count())):
            item = self.cards_layout.itemAt(i)
            widget = item.widget() if item else None
            if widget is not None and widget is not self.lbl_empty_state:
                self.cards_layout.takeAt(i)
                widget.deleteLater()

    def populate_tree(self) -> None:
        """Build grouped configuration cards from merged configuration."""
        self._block_signals = True
        self._clear_cards()

        grouped: Dict[Tuple[str, str], List[Tuple[str, Any]]] = {}

        def _collect(data: Dict[str, Any], prefix: str = "") -> None:
            for k, v in data.items():
                kp = f"{prefix}.{k}" if prefix else str(k)
                if kp in _HIDDEN_SETTINGS:
                    continue
                if isinstance(v, dict):
                    _collect(v, kp)
                else:
                    cat_id = _category_for_key(kp)
                    grp_id = _group_id_for_key(kp)
                    grouped.setdefault((cat_id, grp_id), []).append((kp, v))

        _collect(config.raw)

        # Render groups in clean category order
        cat_order = {cat_id: idx for idx, (cat_id, _) in enumerate(_CATEGORY_TOP_KEYS)}
        sorted_groups = sorted(grouped.keys(), key=lambda cg: (cat_order.get(cg[0], 99), cg[1] != "profile"))

        insert_pos = 0
        for cat_id, grp_id in sorted_groups:
            fields = grouped[(cat_id, grp_id)]
            card, group_entries = self._create_group_card(cat_id, grp_id, fields)
            self.cards_layout.insertWidget(insert_pos, card)
            insert_pos += 1
            self._group_cards.append((cat_id, grp_id, card))
            self._field_entries.extend(group_entries)

        self._rebuild_category_list()
        self._block_signals = False
        self._sync_local_mode_visuals()
        self._apply_filters()

    def _create_group_card(
        self,
        cat_id: str,
        grp_id: str,
        fields: List[Tuple[str, Any]],
    ) -> Tuple[QFrame, List[_FieldEntry]]:
        card = QFrame()
        card.setObjectName("SettingsCard")
        card.setStyleSheet(
            "QFrame#SettingsCard { background-color: #20242c; border: 1px solid #2e3542; border-radius: 8px; }"
        )
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(14, 12, 14, 12)
        vbox.setSpacing(6)

        group_name = _translate_group(grp_id)
        header = QHBoxLayout()
        lbl_title = QLabel(group_name)
        lbl_title.setStyleSheet("color: #7cc4fa; font-size: 13px; font-weight: bold; background: transparent;")
        header.addWidget(lbl_title)
        header.addStretch()

        if grp_id != "profile":
            lbl_path_tag = QLabel(grp_id.replace("__", "."))
            lbl_path_tag.setStyleSheet("color: #6b7687; font-size: 12px; font-family: Consolas, monospace;")
            header.addWidget(lbl_path_tag)

        vbox.addLayout(header)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet("background-color: #2e3542; max-height: 1px; border: none;")
        vbox.addWidget(divider)

        entries: List[_FieldEntry] = []
        for idx, (kp, val) in enumerate(fields):
            row = QWidget()
            row.setStyleSheet("background: transparent;")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(4, 5, 4, 5)
            row_layout.setSpacing(12)

            label_col = QVBoxLayout()
            label_col.setContentsMargins(0, 0, 0, 0)
            label_col.setSpacing(1)

            display_name = _translate_field(kp)
            lbl_name = QLabel(display_name)
            lbl_name.setWordWrap(True)
            lbl_name.setStyleSheet("color: #eef2f7; font-size: 12.5px; font-weight: 500;")

            lbl_raw_key = QLabel(kp)
            lbl_raw_key.setStyleSheet("color: #788496; font-size: 12px; font-family: Consolas, monospace;")

            tooltip = f"{display_name}\n{kp}"
            if kp in _READONLY_KEYS:
                tooltip += f"\n({tr('settings_ui.readonly_hint')})"
            row.setToolTip(tooltip)

            label_col.addWidget(lbl_name)
            label_col.addWidget(lbl_raw_key)
            if kp == "navigation.patrol_mode":
                hint_lbl = QLabel(str(tr("toggles.mode_single_platform_tip")))
                hint_lbl.setWordWrap(True)
                hint_lbl.setStyleSheet(
                    "color: #93c5fd; font-size: 12px; padding-top: 2px;"
                )
                hint_lbl.setVisible(False)
                self._lbl_single_platform_hint = hint_lbl
                label_col.addWidget(hint_lbl)
            row_layout.addLayout(label_col, stretch=1)

            editor = self._create_editor_widget(kp, val)
            row_layout.addWidget(editor)

            vbox.addWidget(row)
            entries.append(
                _FieldEntry(
                    category_id=cat_id,
                    group_id=grp_id,
                    key_path=kp,
                    display_name=display_name,
                    group_name=group_name,
                    row_widget=row,
                    group_widget=card,
                    name_label=lbl_name,
                    editor_widget=editor,
                    base_tooltip=tooltip,
                )
            )

        return card, entries

    def _create_editor_widget(self, key_path: str, value: Any) -> QWidget:
        """Instantiate an input widget matched to the setting's schema/type."""
        if key_path in _READONLY_KEYS:
            box = QLineEdit(str(value))
            box.setReadOnly(True)
            box.setCursorPosition(0)
            box.setMinimumWidth(250)
            box.setMaximumWidth(290)
            box.setStyleSheet(
                "QLineEdit { background-color: #181b21; color: #96a2b4; border: 1px solid #2b313d; "
                "border-radius: 4px; padding: 4px 8px; }"
            )
            return box

        if key_path == "system.language":
            combo = _NoWheelComboBox()
            combo.setMinimumWidth(250)
            combo.setMaximumWidth(290)
            for code, name in i18n.SUPPORTED_LANGUAGES.items():
                combo.addItem(f"{name} ({code})", code)
            idx = combo.findData(str(value))
            if idx < 0:
                idx = combo.findData(i18n.current_language)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(
                lambda _i, c=combo: i18n.set_language(str(c.currentData())) if not self._block_signals else None
            )
            return combo

        if key_path in _ENUM_OPTIONS:
            combo = _NoWheelComboBox()
            combo.setMinimumWidth(250)
            combo.setMaximumWidth(290)
            norm = key_path.replace(".", "__")
            local_available = is_local_patrol_available() if key_path == "navigation.patrol_mode" else True
            single_platform_available = (
                is_single_platform_combat_available() if key_path == "navigation.patrol_mode" else True
            )
            for opt in _ENUM_OPTIONS[key_path]:
                label_key = f"config_schema.enums.{norm}.{opt}"
                lbl = tr(label_key)
                combo.addItem(opt if lbl == label_key else str(lbl), opt)
                if key_path == "navigation.patrol_mode" and opt == "local":
                    row_idx = combo.count() - 1
                    if local_available:
                        combo.setItemData(row_idx, str(tr("toggles.mode_local_tip")), Qt.ItemDataRole.ToolTipRole)
                    else:
                        unavail_tip = f"{tr('toggles.mode_local_tip')}\n{tr('toggles.mode_local_unavailable_tip')}"
                        combo.setItemData(row_idx, unavail_tip, Qt.ItemDataRole.ToolTipRole)
                        model = combo.model()
                        item = model.item(row_idx) if hasattr(model, "item") else None
                        if item is not None:
                            item.setEnabled(False)
                elif key_path == "navigation.patrol_mode" and opt == "single_platform":
                    row_idx = combo.count() - 1
                    if single_platform_available:
                        combo.setItemData(
                            row_idx,
                            str(tr("toggles.mode_single_platform_tip")),
                            Qt.ItemDataRole.ToolTipRole,
                        )
                    else:
                        unavail_tip = (
                            f"{tr('toggles.mode_single_platform_tip')}\n"
                            f"{tr('toggles.mode_single_platform_unavailable_tip')}"
                        )
                        combo.setItemData(row_idx, unavail_tip, Qt.ItemDataRole.ToolTipRole)
                        model = combo.model()
                        item = model.item(row_idx) if hasattr(model, "item") else None
                        if item is not None:
                            item.setEnabled(False)
            if key_path == "navigation.patrol_mode":
                self._patrol_mode_combo = combo
            lookup_val = str(value).strip().lower() if key_path == "navigation.patrol_mode" else str(value)
            idx = combo.findData(lookup_val)
            if idx >= 0:
                combo.setCurrentIndex(idx)

            def _on_enum_changed(_i: int, kp: str = key_path, c: QComboBox = combo) -> None:
                if self._block_signals:
                    return
                selected = c.currentData()
                if kp == "navigation.patrol_mode" and selected == "local" and not is_local_patrol_available():
                    cur_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
                    if cur_mode != "local":
                        prev_idx = c.findData(cur_mode)
                        c.blockSignals(True)
                        if prev_idx >= 0:
                            c.setCurrentIndex(prev_idx)
                        c.blockSignals(False)
                    return
                if (
                    kp == "navigation.patrol_mode"
                    and selected == "single_platform"
                    and not is_single_platform_combat_available()
                ):
                    cur_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
                    if cur_mode != "single_platform":
                        prev_idx = c.findData(cur_mode)
                        c.blockSignals(True)
                        if prev_idx >= 0:
                            c.setCurrentIndex(prev_idx)
                        c.blockSignals(False)
                    return
                self._apply_setting(kp, selected)

            combo.currentIndexChanged.connect(_on_enum_changed)
            return combo

        if isinstance(value, bool):
            holder = QWidget()
            holder.setMinimumWidth(250)
            holder.setMaximumWidth(290)
            hbox = QHBoxLayout(holder)
            hbox.setContentsMargins(0, 0, 0, 0)
            hbox.setSpacing(8)

            cb = QCheckBox()
            cb.setChecked(value)
            cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            cb.setStyleSheet(
                "QCheckBox::indicator { width: 18px; height: 18px; border-radius: 4px; "
                "border: 1px solid #4c566a; background-color: #191c22; }"
                "QCheckBox::indicator:checked { background-color: #2e7d32; border-color: #4caf50; }"
            )
            lbl_state = QLabel(tr("settings_ui.switch_on") if value else tr("settings_ui.switch_off"))
            lbl_state.setStyleSheet("color: #7ee787;" if value else "color: #8b949e;")

            def _on_bool_toggled(checked: bool, kp: str = key_path, st_lbl: QLabel = lbl_state) -> None:
                st_lbl.setText(tr("settings_ui.switch_on") if checked else tr("settings_ui.switch_off"))
                st_lbl.setStyleSheet("color: #7ee787;" if checked else "color: #8b949e;")
                self._apply_setting(kp, checked)

            cb.toggled.connect(_on_bool_toggled)
            self._checkbox_sync_cbs.append((cb, lbl_state))

            hbox.addWidget(cb)
            hbox.addWidget(lbl_state)
            hbox.addStretch()
            return holder

        if isinstance(value, int) and not isinstance(value, bool):
            mn, mx, step, _dec, suffix = _numeric_params(key_path, is_float=False)
            sb = _NoWheelSpinBox()
            sb.setRange(int(min(mn, value)), int(max(mx, value)))
            sb.setSingleStep(int(step))
            if suffix:
                sb.setSuffix(suffix)
            sb.setValue(int(value))
            sb.setMinimumWidth(250)
            sb.setMaximumWidth(290)
            sb.valueChanged.connect(lambda v, kp=key_path: self._apply_setting(kp, int(v)))
            return sb

        if isinstance(value, float):
            mn, mx, step, dec, suffix = _numeric_params(key_path, is_float=True)
            dsb = _NoWheelDoubleSpinBox()
            dsb.setDecimals(dec)
            dsb.setRange(min(mn, value), max(mx, value))
            dsb.setSingleStep(step)
            if suffix:
                dsb.setSuffix(suffix)
            dsb.setValue(float(value))
            dsb.setMinimumWidth(250)
            dsb.setMaximumWidth(290)
            dsb.valueChanged.connect(lambda v, kp=key_path: self._apply_setting(kp, round(float(v), dec)))
            return dsb

        # Lists, None, or arbitrary strings -> LineEdit with safe YAML commit
        is_list = isinstance(value, list)
        is_none = value is None
        text_val = "" if is_none else (str(value) if not is_list else repr(value))
        le = QLineEdit(text_val)
        le.setCursorPosition(0)
        le.setMinimumWidth(250)
        le.setMaximumWidth(290)
        if is_none:
            le.setPlaceholderText(tr("settings_ui.null_placeholder"))
        normal_style = (
            "QLineEdit { background-color: #191c22; color: #eef2f7; border: 1px solid #353d4b; "
            "border-radius: 4px; padding: 4px 8px; }"
            "QLineEdit:focus { border-color: #3d7dca; }"
        )
        error_style = (
            "QLineEdit { background-color: #2b181b; color: #ffb4b4; border: 1px solid #e53935; "
            "border-radius: 4px; padding: 4px 8px; }"
        )
        le.setStyleSheet(normal_style)

        def _commit_text(kp: str = key_path, edit: QLineEdit = le, expect_list: bool = is_list, was_none: bool = is_none) -> None:
            if self._block_signals:
                return
            raw = edit.text().strip()
            if expect_list:
                try:
                    parsed = yaml.safe_load(raw)
                    if not isinstance(parsed, list):
                        raise ValueError("Expected list")
                    edit.setStyleSheet(normal_style)
                    self._apply_setting(kp, parsed)
                except Exception:
                    edit.setStyleSheet(error_style)
                    edit.setToolTip(tr("settings_ui.invalid_list"))
                return
            if was_none and (raw == "" or raw.lower() in ("null", "none")):
                edit.setStyleSheet(normal_style)
                self._apply_setting(kp, None)
                return
            if raw.lower() in ("null", "none") and was_none:
                self._apply_setting(kp, None)
                return
            if not raw and was_none:
                self._apply_setting(kp, None)
                return
            try:
                parsed = yaml.safe_load(raw) if raw.startswith("[") else raw
            except Exception:
                parsed = raw
            edit.setStyleSheet(normal_style)
            self._apply_setting(kp, parsed)

        le.editingFinished.connect(_commit_text)
        self._pending_commits.append(_commit_text)
        return le

    def _sync_patrol_mode_combo_availability(self) -> None:
        combo = self._patrol_mode_combo
        if combo is None:
            return
        sp_idx = combo.findData("single_platform")
        if sp_idx < 0:
            return
        available = is_single_platform_combat_available()
        tip = str(tr("toggles.mode_single_platform_tip"))
        if not available:
            tip = f"{tip}\n{tr('toggles.mode_single_platform_unavailable_tip')}"
        combo.setItemData(sp_idx, tip, Qt.ItemDataRole.ToolTipRole)
        model = combo.model()
        item = model.item(sp_idx) if hasattr(model, "item") else None
        if item is not None:
            item.setEnabled(available)

    def _sync_local_mode_visuals(self) -> None:
        """Visually reflect local and single_platform patrol mode constraints without mutating configuration."""
        cur_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        local_active = cur_mode == "local"
        single_platform_active = cur_mode == "single_platform"
        if self._lbl_single_platform_hint is not None:
            self._lbl_single_platform_hint.setText(str(tr("toggles.mode_single_platform_tip")))
            self._lbl_single_platform_hint.setVisible(single_platform_active)
        targeted = bool(config.get("navigation.local_target_only", False))
        disabled_tip = str(tr("toggles.local_disabled_tip"))
        for entry in self._field_entries:
            if entry.key_path == "navigation.enable_dynamic_hunting":
                if entry.name_label is not None:
                    entry.name_label.setText(
                        str(tr("toggles.items.local_target" if targeted else "config_schema.fields.navigation__enable_dynamic_hunting_local"))
                        if local_active
                        else entry.display_name
                    )
                entry.row_widget.setToolTip(
                    str(tr("toggles.items.local_target_tip" if targeted else "toggles.items.enable_dynamic_hunting_local_tip"))
                    if local_active
                    else entry.base_tooltip
                )
            elif _is_disabled_in_local_mode(entry.key_path):
                limited = local_active or single_platform_active
                if entry.editor_widget is not None:
                    entry.editor_widget.setEnabled(not limited)
                if entry.name_label is not None:
                    color = "#6b7280" if limited else "#eef2f7"
                    entry.name_label.setStyleSheet(f"color: {color}; font-size: 12.5px; font-weight: 500;")
                entry.row_widget.setToolTip(
                    f"{entry.base_tooltip}\n{disabled_tip}" if limited else entry.base_tooltip
                )

    def _apply_setting(self, key_path: str, value: Any) -> None:
        if self._block_signals:
            return
        prev_mode = (
            str(config.get("navigation.patrol_mode", "generic")).strip().lower()
            if key_path == "navigation.patrol_mode"
            else ""
        )
        config.set(key_path, value)
        self._dirty_overrides[key_path] = value
        if key_path in ("navigation.patrol_mode", "navigation.local_target_only"):
            self._sync_local_mode_visuals()
        if key_path == "navigation.single_platform.enabled":
            self._sync_patrol_mode_combo_availability()
        from src.engine import engine
        if key_path == "navigation.patrol_mode":
            new_mode = str(value).strip().lower()
            if context.is_running and prev_mode != new_mode and "single_platform" in (prev_mode, new_mode):
                engine.stop()
        engine.sync_runtime_toggles()
        parent = self.window()
        if hasattr(parent, "sync_feature_toggles"):
            parent.sync_feature_toggles()

    def _commit_pending_line_edits(self) -> None:
        for commit_fn in self._pending_commits:
            commit_fn()

    def _apply_filters(self) -> None:
        query = self.search_input.text().strip().lower()
        selected_cat = self._selected_category

        # Calculate category match counts when a search query is entered
        if query:
            counts: Dict[str, int] = {"all": 0}
            for cat_id, _ in _CATEGORY_TOP_KEYS:
                counts[cat_id] = 0
            for entry in self._field_entries:
                label_text = entry.name_label.text() if entry.name_label is not None else entry.display_name
                haystack = f"{entry.display_name} {label_text} {entry.key_path} {entry.group_name}".lower()
                if query in haystack:
                    counts["all"] += 1
                    counts[entry.category_id] = counts.get(entry.category_id, 0) + 1
            self._rebuild_category_list(match_counts=counts)
        else:
            self._rebuild_category_list(match_counts=None)

        visible_by_group: Dict[QFrame, int] = {card: 0 for _c, _g, card in self._group_cards}
        total_visible = 0

        for entry in self._field_entries:
            in_cat = selected_cat == "all" or entry.category_id == selected_cat
            label_text = entry.name_label.text() if entry.name_label is not None else entry.display_name
            haystack = f"{entry.display_name} {label_text} {entry.key_path} {entry.group_name}".lower()
            matches_query = (not query) or (query in haystack)
            visible = in_cat and matches_query
            entry.row_widget.setVisible(visible)
            if visible:
                visible_by_group[entry.group_widget] = visible_by_group.get(entry.group_widget, 0) + 1
                total_visible += 1

        for _c, _g, card in self._group_cards:
            card.setVisible(visible_by_group.get(card, 0) > 0)

        self.lbl_empty_state.setVisible(total_visible == 0)

    def _on_reload(self) -> None:
        prev_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        self._dirty_overrides.clear()
        config.reload()
        new_mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        self.populate_tree()
        from src.engine import engine
        if context.is_running and prev_mode != new_mode and "single_platform" in (prev_mode, new_mode):
            engine.stop()
        engine.sync_runtime_toggles()
        parent = self.window()
        if hasattr(parent, "sync_feature_toggles"):
            parent.sync_feature_toggles()
        if hasattr(parent, "sync_profile_combo"):
            parent.sync_profile_combo()
        self.sync_profile_combo()
        self.settings_reloaded.emit(tr("settings_ui.reloaded_msg"))

    def _on_save(self) -> None:
        self._commit_pending_line_edits()
        ok = (
            config.save_user_overrides(self._dirty_overrides)
            if self._dirty_overrides
            else config.save_user_overrides({"system.language": i18n.current_language})
        )
        if ok:
            self._dirty_overrides.clear()
            self.settings_saved.emit(tr("settings_ui.saved_status"))
            QMessageBox.information(self, "Success", tr("settings_tree.save_success"))
        else:
            QMessageBox.warning(self, "Error", tr("settings_tree.save_error"))
