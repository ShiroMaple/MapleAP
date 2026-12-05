"""
Left-docked Perception & Supply panel displaying live HUD status (HP/MP/EXP bars & OCR values),
character nameplate recognition + manual re-identify controls, and supply/perception switches.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus
from src.core.i18n import LanguageChangedEvent, tr
from src.gui.feature_toggles import (
    SUPPLY_PERCEPTION_SPECS,
    FeatureToggleSpec,
    apply_perception_fps_limit,
    apply_potion_threshold,
    apply_toggle_config_change,
    apply_yolo_confidence_threshold,
    apply_yolo_far_confidence_threshold,
    build_toggle_row_widget,
)
from src.gui.hotkey_button import HotkeyButton
from src.gui.qt_compat import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QImage,
    QLabel,
    QLineEdit,
    QPixmap,
    QProgressBar,
    QPushButton,
    QSlider,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)


def _format_bar_value(cur: Optional[int], mx: Optional[int], pct: float) -> str:
    """Format exact OCR `cur/max (pct%)` string when readable, otherwise percentage fallback."""
    clamped = max(0.0, min(100.0, float(pct)))
    if cur is not None and mx is not None and mx > 0:
        return f"{cur}/{mx} ({clamped:.1f}%)"
    return f"{clamped:.1f}%"


def _format_exp_value(exp_val: Optional[int], exp_ocr_pct: Optional[float], bar_pct: float) -> str:
    """Format exact EXP `value (pct%)` using OCR digits/percent with bar ratio fallback."""
    pct = max(0.0, min(100.0, float(exp_ocr_pct if exp_ocr_pct is not None else bar_pct)))
    if exp_val is not None:
        return f"{exp_val} ({pct:.2f}%)"
    return f"{pct:.2f}%"


class PerceptionSupplyPanel(QFrame):
    """Left sidebar panel inside Live Perception tab for captured HUD state & supply controls."""

    toggle_changed = Signal(str, bool)
    hotkey_changed = Signal(str, str)
    potion_threshold_changed = Signal(str, int)
    yolo_threshold_changed = Signal(float)
    yolo_far_threshold_changed = Signal(float)
    perception_fps_changed = Signal(int)
    reidentify_requested = Signal(str)
    safe_zone_toggled = Signal(bool)
    map_rescan_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, engine_ref: Any = None) -> None:
        super().__init__(parent)
        self._engine = engine_ref
        self._checkboxes: Dict[str, tuple[FeatureToggleSpec, QCheckBox]] = {}
        self._hotkey_buttons: Dict[str, tuple[FeatureToggleSpec, HotkeyButton]] = {}
        self._last_synced_name: str = ""
        self._user_edited_name: bool = False
        self._last_preview_token: Optional[int] = None

        self.setObjectName("PerceptionSupplyPanel")
        self.setMinimumWidth(265)
        self.setMaximumWidth(315)
        self.setStyleSheet(
            """
            #PerceptionSupplyPanel {
                background-color: #15181e;
                border: 1px solid #2b313c;
                border-radius: 6px;
            }
            #PerceptionSupplyPanel QGroupBox {
                color: #93c5fd;
                font-weight: bold;
                font-size: 12px;
                border: 1px solid #2b313c;
                border-radius: 5px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #1b1f27;
            }
            #PerceptionSupplyPanel QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            #PerceptionSupplyPanel QCheckBox {
                color: #e5e7eb;
                font-size: 12px;
                spacing: 6px;
            }
            #PerceptionSupplyPanel QCheckBox:unchecked {
                color: #9ca3af;
            }
            #PerceptionSupplyPanel QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border-radius: 3px;
                border: 1px solid #4b5563;
                background-color: #111318;
            }
            #PerceptionSupplyPanel QCheckBox::indicator:checked {
                background-color: #2e7d32;
                border-color: #4caf50;
            }
            #PerceptionSupplyPanel QLineEdit {
                background-color: #11141a;
                color: #f3f4f6;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 12px;
            }
            #PerceptionSupplyPanel QProgressBar {
                background-color: #111318;
                border: 1px solid #2f3542;
                border-radius: 4px;
                height: 10px;
            }
            """
        )

        self._init_ui()
        self.retranslate_ui()
        self.refresh_from_config()
        self.refresh_live_state()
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
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("color: #f3f4f6; font-weight: bold; font-size: 13px; padding: 0 2px;")
        root.addWidget(self.lbl_title)

        # 1. Nameplate Recognition Group (One-shot initial scan + manual re-identify / override)
        self.group_nameplate = QGroupBox(self)
        np_layout = QVBoxLayout(self.group_nameplate)
        np_layout.setContentsMargins(8, 6, 8, 6)
        np_layout.setSpacing(5)

        name_row = QHBoxLayout()
        name_row.setSpacing(5)
        self.lbl_name_field = QLabel()
        self.lbl_name_field.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        name_row.addWidget(self.lbl_name_field)

        self.edit_nameplate = QLineEdit()
        self.edit_nameplate.setFixedHeight(24)
        self.edit_nameplate.textEdited.connect(self._on_name_text_edited)
        self.edit_nameplate.returnPressed.connect(self._on_reidentify_clicked)
        name_row.addWidget(self.edit_nameplate, 1)
        np_layout.addLayout(name_row)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(6)
        self.lbl_name_preview = QLabel("--")
        self.lbl_name_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_name_preview.setFixedHeight(26)
        self.lbl_name_preview.setMinimumWidth(115)
        self.lbl_name_preview.setStyleSheet(
            "background-color: #101318; color: #6b7280; border: 1px dashed #333b48; "
            "border-radius: 3px; font-size: 12px;"
        )
        preview_row.addWidget(self.lbl_name_preview, 1)

        self.btn_reidentify = QPushButton()
        self.btn_reidentify.setFixedHeight(26)
        self.btn_reidentify.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reidentify.setStyleSheet(
            self._map_btn_style("#1f3a5f", "#e2e8f0", "#3b82f6", padding="2px 8px")
        )
        self.btn_reidentify.clicked.connect(self._on_reidentify_clicked)
        preview_row.addWidget(self.btn_reidentify)
        np_layout.addLayout(preview_row)

        self.lbl_name_status = QLabel()
        self.lbl_name_status.setWordWrap(True)
        self.lbl_name_status.setStyleSheet("color: #9ca3af; font-size: 12px;")
        np_layout.addWidget(self.lbl_name_status)
        root.addWidget(self.group_nameplate)

        # 2. Live Captured HUD Status Group (HP / MP / EXP bars + exact numbers + minimap/platform)
        self.group_telemetry = QGroupBox(self)
        tel_layout = QVBoxLayout(self.group_telemetry)
        tel_layout.setContentsMargins(8, 6, 8, 6)
        tel_layout.setSpacing(6)

        self.lbl_hp_title, self.lbl_hp_val, self.bar_hp, self.slider_hp_threshold = self._create_bar_block(
            "#ef4444", "#b91c1c", tel_layout, with_slider=True
        )
        self.lbl_mp_title, self.lbl_mp_val, self.bar_mp, self.slider_mp_threshold = self._create_bar_block(
            "#3b82f6", "#1d4ed8", tel_layout, with_slider=True
        )
        self.lbl_exp_title, self.lbl_exp_val, self.bar_exp, _ = self._create_bar_block(
            "#eab308", "#a16207", tel_layout, with_slider=False
        )
        if self.slider_hp_threshold is not None:
            self.slider_hp_threshold.valueChanged.connect(self._on_hp_slider_value_changed)
            self.slider_hp_threshold.sliderReleased.connect(self._on_hp_slider_released)
        if self.slider_mp_threshold is not None:
            self.slider_mp_threshold.valueChanged.connect(self._on_mp_slider_value_changed)
            self.slider_mp_threshold.sliderReleased.connect(self._on_mp_slider_released)

        self.lbl_meta_facing = QLabel()
        self.lbl_meta_facing.setStyleSheet(self._meta_style("#cbd5e1", pad_top=2))
        tel_layout.addWidget(self.lbl_meta_facing)

        self.lbl_meta_pos = QLabel()
        self.lbl_meta_pos.setStyleSheet(self._meta_style("#cbd5e1"))
        tel_layout.addWidget(self.lbl_meta_pos)

        self.lbl_meta_platform = QLabel()
        self.lbl_meta_platform.setWordWrap(True)
        self.lbl_meta_platform.setStyleSheet(self._meta_style("#6ee7b7"))
        tel_layout.addWidget(self.lbl_meta_platform)

        self.lbl_meta_map = QLabel()
        self.lbl_meta_map.setWordWrap(True)
        self.lbl_meta_map.setStyleSheet(self._meta_style("#9ca3af"))
        tel_layout.addWidget(self.lbl_meta_map)

        map_btn_row = QHBoxLayout()
        map_btn_row.setSpacing(6)
        self.btn_toggle_safe_zone = QPushButton()
        self.btn_toggle_safe_zone.setFixedHeight(25)
        self.btn_toggle_safe_zone.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_toggle_safe_zone.clicked.connect(self._on_safe_zone_clicked)
        map_btn_row.addWidget(self.btn_toggle_safe_zone, 1)

        self.btn_rescan_map = QPushButton()
        self.btn_rescan_map.setFixedHeight(25)
        self.btn_rescan_map.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_rescan_map.setStyleSheet(self._map_btn_style("#1f2937", "#cbd5e1", "#374151"))
        self.btn_rescan_map.clicked.connect(self._on_rescan_map_clicked)
        map_btn_row.addWidget(self.btn_rescan_map, 1)
        tel_layout.addLayout(map_btn_row)
        root.addWidget(self.group_telemetry)

        # 3. Supply & Perception Switches Group
        self.group_supply = QGroupBox(self)
        sup_layout = QVBoxLayout(self.group_supply)
        sup_layout.setContentsMargins(8, 6, 8, 6)
        sup_layout.setSpacing(5)

        for spec in SUPPLY_PERCEPTION_SPECS:
            widget, cb, hk_btn = build_toggle_row_widget(
                spec,
                self.group_supply,
                self._on_checkbox_toggled,
                self._on_hotkey_changed,
            )
            self._checkboxes[spec.toggle_id] = (spec, cb)
            if hk_btn is not None:
                self._hotkey_buttons[spec.toggle_id] = (spec, hk_btn)
            if spec.toggle_id == "hp_enabled" and widget.layout() is not None:
                self.lbl_hp_threshold_pct = QLabel("65%", widget)
                self.lbl_hp_threshold_pct.setStyleSheet(
                    "color: #fca5a5; font-size: 12px; font-weight: bold; font-family: Consolas, monospace; padding-left: 3px;"
                )
                widget.layout().insertWidget(2, self.lbl_hp_threshold_pct)
            elif spec.toggle_id == "mp_enabled" and widget.layout() is not None:
                self.lbl_mp_threshold_pct = QLabel("40%", widget)
                self.lbl_mp_threshold_pct.setStyleSheet(
                    "color: #93c5fd; font-size: 12px; font-weight: bold; font-family: Consolas, monospace; padding-left: 3px;"
                )
                widget.layout().insertWidget(2, self.lbl_mp_threshold_pct)
            sup_layout.addWidget(widget)

            if spec.toggle_id == "yolo_detection":
                self.lbl_yolo_conf_title, self.slider_yolo_conf, self.lbl_yolo_conf_val = self._build_yolo_slider_row(
                    sup_layout,
                    self._on_yolo_slider_value_changed,
                    self._on_yolo_slider_released,
                    default_txt="0.55",
                )
                self.lbl_yolo_far_conf_title, self.slider_yolo_far_conf, self.lbl_yolo_far_conf_val = (
                    self._build_yolo_slider_row(
                        sup_layout,
                        self._on_yolo_far_slider_value_changed,
                        self._on_yolo_far_slider_released,
                        default_txt="0.60",
                    )
                )
                self.lbl_perception_fps_title, self.slider_perception_fps, self.lbl_perception_fps_val = (
                    self._build_yolo_slider_row(
                        sup_layout,
                        self._on_perception_fps_value_changed,
                        self._on_perception_fps_released,
                        default_txt="15 FPS",
                        min_val=5,
                        max_val=60,
                        step=1,
                    )
                )

        root.addWidget(self.group_supply)
        root.addStretch()

    def _build_yolo_slider_row(
        self,
        parent_layout: QVBoxLayout,
        on_val_changed,
        on_released,
        default_txt: str = "0.55",
        min_val: int = 15,
        max_val: int = 95,
        step: int = 5,
    ) -> tuple[QLabel, QSlider, QLabel]:
        slider_row = QWidget(self.group_supply)
        slider_layout = QHBoxLayout(slider_row)
        slider_layout.setContentsMargins(16, 0, 2, 2)
        slider_layout.setSpacing(6)

        lbl_title = QLabel(slider_row)
        lbl_title.setStyleSheet("color: #9ca3af; font-size: 12px;")
        slider_layout.addWidget(lbl_title)

        slider = QSlider(Qt.Orientation.Horizontal, slider_row)
        slider.setRange(int(min_val), int(max_val))
        slider.setSingleStep(max(1, int(step)))
        slider.setPageStep(5)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setStyleSheet(
            """
            QSlider::groove:horizontal {
                border: 1px solid #2b313c;
                height: 5px;
                background: #101318;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #2563eb;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #93c5fd;
                border: 1px solid #3b82f6;
                width: 12px;
                margin: -4px 0;
                border-radius: 6px;
            }
            """
        )
        slider.valueChanged.connect(on_val_changed)
        slider.sliderReleased.connect(on_released)
        slider_layout.addWidget(slider, 1)

        lbl_val = QLabel(default_txt, slider_row)
        lbl_val.setFixedWidth(48)
        lbl_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lbl_val.setStyleSheet(
            "color: #93c5fd; font-size: 12px; font-weight: bold; font-family: Consolas, monospace;"
        )
        slider_layout.addWidget(lbl_val)
        parent_layout.addWidget(slider_row)
        return lbl_title, slider, lbl_val

    @staticmethod
    def _meta_style(color: str, pad_top: int = 0) -> str:
        """Build >=12px monospace telemetry label stylesheet consistently."""
        extra = f" padding-top: {pad_top}px;" if pad_top else ""
        return f"color: {color}; font-size: 12px; font-family: Consolas, monospace;{extra}"

    @staticmethod
    def _map_btn_style(bg: str, fg: str, border: str, padding: str = "2px 6px") -> str:
        """Build >=12px compact action button stylesheet consistently."""
        return (
            f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 4px; font-size: 12px; padding: {padding};"
        )

    @staticmethod
    def _create_bar_block(
        chunk_top: str,
        chunk_bot: str,
        parent_layout: QVBoxLayout,
        with_slider: bool = False,
    ) -> tuple[QLabel, QLabel, QProgressBar, Optional[QSlider]]:
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        lbl_name = QLabel()
        lbl_name.setStyleSheet("color: #e5e7eb; font-weight: bold; font-size: 12px;")
        hdr.addWidget(lbl_name)
        hdr.addStretch()
        lbl_val = QLabel("--")
        lbl_val.setStyleSheet("color: #f8fafc; font-size: 12px; font-family: Consolas, monospace;")
        hdr.addWidget(lbl_val)
        parent_layout.addLayout(hdr)

        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(12 if with_slider else 10)
        bar.setStyleSheet(
            f"""
            QProgressBar {{
                background-color: #101318;
                border: 1px solid #2b313c;
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                border-radius: 3px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {chunk_top}, stop:1 {chunk_bot});
            }}
            """
        )
        if not with_slider:
            parent_layout.addWidget(bar)
            return lbl_name, lbl_val, bar, None

        stack = QWidget()
        stack.setFixedHeight(16)
        grid = QGridLayout(stack)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.addWidget(bar, 0, 0)

        slider = QSlider(Qt.Orientation.Horizontal, stack)
        slider.setRange(0, 100)
        slider.setSingleStep(1)
        slider.setPageStep(5)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setStyleSheet(
            """
            QSlider {
                background: transparent;
                min-height: 16px;
                max-height: 16px;
            }
            QSlider::groove:horizontal {
                background: transparent;
                border: none;
                height: 12px;
                margin: 0px;
            }
            QSlider::sub-page:horizontal, QSlider::add-page:horizontal {
                background: transparent;
            }
            QSlider::handle:horizontal {
                background: #f8fafc;
                border: 1px solid #0f172a;
                width: 6px;
                margin: -2px 0;
                border-radius: 2px;
            }
            QSlider::handle:horizontal:hover {
                background: #fde047;
                border: 1px solid #ca8a04;
            }
            """
        )
        grid.addWidget(slider, 0, 0)
        parent_layout.addWidget(stack)
        return lbl_name, lbl_val, bar, slider

    def retranslate_ui(self) -> None:
        self.lbl_title.setText(tr("perception_panel.title"))
        self.group_nameplate.setTitle(tr("perception_panel.group_nameplate"))
        self.lbl_name_field.setText(tr("perception_panel.nameplate_label"))
        self.edit_nameplate.setPlaceholderText(tr("perception_panel.nameplate_placeholder"))
        self.btn_reidentify.setText(tr("perception_panel.reidentify_btn"))
        self.btn_reidentify.setToolTip(tr("perception_panel.reidentify_tip"))

        self.group_telemetry.setTitle(tr("perception_panel.group_telemetry"))
        self.lbl_hp_title.setText(tr("perception_panel.label_hp"))
        self.lbl_mp_title.setText(tr("perception_panel.label_mp"))
        self.lbl_exp_title.setText(tr("perception_panel.label_exp"))
        self.btn_toggle_safe_zone.setToolTip(tr("perception_panel.safe_zone_tip"))
        self.btn_rescan_map.setText(tr("perception_panel.rescan_map_btn"))
        self.btn_rescan_map.setToolTip(tr("perception_panel.rescan_map_tip"))
        if hasattr(self, "slider_hp_threshold"):
            self.slider_hp_threshold.setToolTip(tr("perception_panel.hp_slider_tip"))
        if hasattr(self, "slider_mp_threshold"):
            self.slider_mp_threshold.setToolTip(tr("perception_panel.mp_slider_tip"))

        self.group_supply.setTitle(tr("perception_panel.group_supply"))
        if hasattr(self, "lbl_yolo_conf_title"):
            self.lbl_yolo_conf_title.setText(tr("perception_panel.yolo_threshold_label"))
            self.slider_yolo_conf.setToolTip(tr("perception_panel.yolo_threshold_tip"))
        if hasattr(self, "lbl_yolo_far_conf_title"):
            self.lbl_yolo_far_conf_title.setText(tr("perception_panel.yolo_far_threshold_label"))
            self.slider_yolo_far_conf.setToolTip(tr("perception_panel.yolo_far_threshold_tip"))
        if hasattr(self, "lbl_perception_fps_title"):
            self.lbl_perception_fps_title.setText(tr("perception_panel.perception_fps_label"))
            self.slider_perception_fps.setToolTip(tr("perception_panel.perception_fps_tip"))
        for _, (spec, cb) in self._checkboxes.items():
            cb.setText(tr(spec.i18n_key))
        for _, (_, btn) in self._hotkey_buttons.items():
            btn.retranslate_ui()
        self.refresh_live_state()

    def refresh_from_config(self) -> None:
        """Synchronize all supply/perception checkboxes, YOLO threshold sliders, potion sliders, and hotkeys from `config`."""
        for spec, cb in self._checkboxes.values():
            val = bool(config.get(spec.config_path, spec.default))
            cb.blockSignals(True)
            cb.setChecked(val)
            cb.blockSignals(False)
        for spec, btn in self._hotkey_buttons.values():
            btn.set_key_name(str(config.get(spec.hotkey_path, spec.hotkey_default)))
        if hasattr(self, "slider_hp_threshold"):
            hp_th = float(config.get("safety.health_monitor.hp_threshold", 65.0))
            hp_pct = max(5, min(95, int(round(hp_th * 100.0 if hp_th <= 1.0 else hp_th))))
            self.slider_hp_threshold.blockSignals(True)
            self.slider_hp_threshold.setValue(hp_pct)
            self.slider_hp_threshold.blockSignals(False)
            if self.lbl_hp_threshold_pct is not None:
                self.lbl_hp_threshold_pct.setText(f"{hp_pct}%")
        if hasattr(self, "slider_mp_threshold"):
            mp_th = float(config.get("safety.health_monitor.mp_threshold", 40.0))
            mp_pct = max(5, min(95, int(round(mp_th * 100.0 if mp_th <= 1.0 else mp_th))))
            self.slider_mp_threshold.blockSignals(True)
            self.slider_mp_threshold.setValue(mp_pct)
            self.slider_mp_threshold.blockSignals(False)
            if self.lbl_mp_threshold_pct is not None:
                self.lbl_mp_threshold_pct.setText(f"{mp_pct}%")
        if hasattr(self, "slider_yolo_conf"):
            conf_val = float(config.get("vision.detection.confidence_threshold", 0.55))
            slider_int = max(15, min(95, int(round(conf_val * 100.0))))
            self.slider_yolo_conf.blockSignals(True)
            self.slider_yolo_conf.setValue(slider_int)
            self.slider_yolo_conf.blockSignals(False)
            self.lbl_yolo_conf_val.setText(f"{slider_int / 100.0:.2f}")
        if hasattr(self, "slider_yolo_far_conf"):
            far_val = float(config.get("vision.detection.far_confidence_threshold", 0.60))
            far_int = max(15, min(95, int(round(far_val * 100.0))))
            self.slider_yolo_far_conf.blockSignals(True)
            self.slider_yolo_far_conf.setValue(far_int)
            self.slider_yolo_far_conf.blockSignals(False)
            self.lbl_yolo_far_conf_val.setText(f"{far_int / 100.0:.2f}")
        if hasattr(self, "slider_perception_fps"):
            fps_val = max(5, min(60, int(round(float(config.get("vision.perception_fps_limit", 15))))))
            self.slider_perception_fps.blockSignals(True)
            self.slider_perception_fps.setValue(fps_val)
            self.slider_perception_fps.blockSignals(False)
            self.lbl_perception_fps_val.setText(f"{fps_val} FPS")

    def refresh_live_state(self) -> None:
        """Refresh nameplate lock card and live HUD HP/MP/EXP bars & OCR numbers on UI tick."""
        # 1. Nameplate IGN & Lock Status
        detected = str(context.player_name_detected or "")
        src = str(context.player_name_source or "unscanned")
        score = float(context.player_nameplate_score or 0.0)

        if not self._user_edited_name and not self.edit_nameplate.hasFocus() and detected != self._last_synced_name:
            self.edit_nameplate.blockSignals(True)
            self.edit_nameplate.setText(detected)
            self.edit_nameplate.blockSignals(False)
            self._last_synced_name = detected

        status_color = "#9ca3af"
        if src == "auto":
            status_txt = tr("perception_panel.status_auto", score=score)
            status_color = "#4ade80"
        elif src == "hud_only":
            status_txt = tr("perception_panel.status_hud_only")
            status_color = "#facc15"
        elif src == "manual":
            status_txt = tr("perception_panel.status_manual")
            status_color = "#60a5fa"
        elif src == "config":
            status_txt = tr("perception_panel.status_config")
            status_color = "#a78bfa"
        elif src == "pending":
            status_txt = tr("perception_panel.status_pending")
            status_color = "#38bdf8"
        elif src == "failed":
            status_txt = tr("perception_panel.status_failed")
            status_color = "#f87171"
        else:
            status_txt = tr("perception_panel.status_unscanned")
        self.lbl_name_status.setText(status_txt)
        self.lbl_name_status.setStyleSheet(f"color: {status_color}; font-size: 12px;")

        preview = context.player_nameplate_preview
        token = id(preview) if isinstance(preview, np.ndarray) and preview.size > 0 else None
        if token != self._last_preview_token:
            self._last_preview_token = token
            if token is None:
                self.lbl_name_preview.setPixmap(QPixmap())
                self.lbl_name_preview.setText("--")
            else:
                rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                ph, pw = rgb.shape[:2]
                qimg = QImage(rgb.data, pw, ph, 3 * pw, QImage.Format.Format_RGB888).copy()
                pix = QPixmap.fromImage(qimg).scaled(
                    self.lbl_name_preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.lbl_name_preview.setText("")
                self.lbl_name_preview.setPixmap(pix)

        # 2. HUD Bars & Exact Numbers
        hp_pct = max(0.0, min(100.0, float(context.hp_percent)))
        mp_pct = max(0.0, min(100.0, float(context.mp_percent)))
        exp_pct = max(
            0.0,
            min(100.0, float(context.exp_ocr_pct if context.exp_ocr_pct is not None else context.exp_percent)),
        )

        self.bar_hp.setValue(int(round(hp_pct * 10.0)))
        self.bar_mp.setValue(int(round(mp_pct * 10.0)))
        self.bar_exp.setValue(int(round(exp_pct * 10.0)))

        if context.hud_valid:
            self.lbl_hp_val.setText(_format_bar_value(context.hp_current, context.hp_max, hp_pct))
            self.lbl_mp_val.setText(_format_bar_value(context.mp_current, context.mp_max, mp_pct))
            self.lbl_exp_val.setText(_format_exp_value(context.exp_value, context.exp_ocr_pct, context.exp_percent))
        else:
            self.lbl_hp_val.setText("--")
            self.lbl_mp_val.setText("--")
            self.lbl_exp_val.setText("--")

        # 3. Character Facing, Minimap coords, Active Platform Span & Map Cache Controls
        f_dir = context.facing_direction
        f_src = str(getattr(context, "facing_source", "none") or "none")
        f_conf = float(getattr(context, "facing_confidence", 0.0) or 0.0)
        if f_dir == "climbing":
            dir_label = tr("perception_panel.dir_climbing")
            src_txt = f"{f_src} {f_conf:.0%}" if f_conf > 0 else f_src
            self.lbl_meta_facing.setText(tr("perception_panel.meta_facing_climbing", dir=dir_label, src=src_txt))
            self.lbl_meta_facing.setStyleSheet(self._meta_style("#c084fc", pad_top=2))
        elif f_dir in ("left", "right"):
            dir_key = "perception_panel.dir_left" if f_dir == "left" else "perception_panel.dir_right"
            dir_label = tr(dir_key)
            if f_src == "visual":
                self.lbl_meta_facing.setText(tr("perception_panel.meta_facing_visual", dir=dir_label, conf=f_conf))
                self.lbl_meta_facing.setStyleSheet(self._meta_style("#4ade80", pad_top=2))
            elif f_src == "velocity":
                self.lbl_meta_facing.setText(tr("perception_panel.meta_facing_velocity", dir=dir_label, conf=f_conf))
                self.lbl_meta_facing.setStyleSheet(self._meta_style("#38bdf8", pad_top=2))
            else:
                self.lbl_meta_facing.setText(tr("perception_panel.meta_facing_input", dir=dir_label))
                self.lbl_meta_facing.setStyleSheet(self._meta_style("#facc15", pad_top=2))
        else:
            self.lbl_meta_facing.setText(tr("perception_panel.meta_facing_none"))
            self.lbl_meta_facing.setStyleSheet(self._meta_style("#9ca3af", pad_top=2))

        px, py = context.player_pos
        self.lbl_meta_pos.setText(tr("perception_panel.meta_pos", x=px, y=py, mobs=len(context.detected_mobs)))
        bounds = context.current_platform_bounds
        if context.minimap_is_safe_zone:
            self.lbl_meta_platform.setText(tr("perception_panel.meta_platform_safe_zone"))
            self.lbl_meta_platform.setStyleSheet(self._meta_style("#38bdf8"))
        elif bounds is not None and bounds[1] > bounds[0]:
            self.lbl_meta_platform.setText(
                tr("perception_panel.meta_platform", left=bounds[0], right=bounds[1], y=bounds[2])
            )
            self.lbl_meta_platform.setStyleSheet(self._meta_style("#6ee7b7"))
        else:
            self.lbl_meta_platform.setText(tr("perception_panel.meta_platform_none"))
            self.lbl_meta_platform.setStyleSheet(self._meta_style("#9ca3af"))

        plats = getattr(context, "minimap_platforms", []) or []
        flats_cnt = sum(1 for p in plats if p.get("kind") != "slope")
        slopes_cnt = sum(1 for p in plats if p.get("kind") == "slope")
        scan_st = str(getattr(context, "minimap_scan_status", "idle") or "idle")
        if context.minimap_is_safe_zone:
            self.lbl_meta_map.setText(
                tr("perception_panel.meta_map_safe_zone", map_id=context.minimap_map_id or "--")
            )
            self.lbl_meta_map.setStyleSheet(self._meta_style("#38bdf8"))
            self.btn_toggle_safe_zone.setText(tr("perception_panel.safe_zone_unmark_btn"))
            self.btn_toggle_safe_zone.setStyleSheet(self._map_btn_style("#164e63", "#e0f2fe", "#38bdf8"))
        elif scan_st == "settling":
            self.lbl_meta_map.setText(tr("perception_panel.meta_map_settling"))
            self.lbl_meta_map.setStyleSheet(self._meta_style("#facc15"))
            self.btn_toggle_safe_zone.setText(tr("perception_panel.safe_zone_mark_btn"))
            self.btn_toggle_safe_zone.setStyleSheet(self._map_btn_style("#1f2937", "#cbd5e1", "#374151"))
        elif context.minimap_map_id:
            src_label = tr("perception_panel.map_src_cached") if scan_st == "cached" else tr("perception_panel.map_src_scanned")
            self.lbl_meta_map.setText(
                tr(
                    "perception_panel.meta_map_cached",
                    map_id=context.minimap_map_id,
                    flats=flats_cnt,
                    slopes=slopes_cnt,
                    src=src_label,
                )
            )
            self.lbl_meta_map.setStyleSheet(self._meta_style("#93c5fd"))
            self.btn_toggle_safe_zone.setText(tr("perception_panel.safe_zone_mark_btn"))
            self.btn_toggle_safe_zone.setStyleSheet(self._map_btn_style("#1f2937", "#cbd5e1", "#374151"))
        else:
            self.lbl_meta_map.setText(tr("perception_panel.meta_map_none"))
            self.lbl_meta_map.setStyleSheet(self._meta_style("#6b7280"))
            self.btn_toggle_safe_zone.setText(tr("perception_panel.safe_zone_mark_btn"))
            self.btn_toggle_safe_zone.setStyleSheet(self._map_btn_style("#1f2937", "#9ca3af", "#374151"))

    def get_checkbox(self, toggle_id: str) -> Optional[QCheckBox]:
        entry = self._checkboxes.get(toggle_id)
        return entry[1] if entry else None

    def get_hotkey_button(self, toggle_id: str) -> Optional[HotkeyButton]:
        entry = self._hotkey_buttons.get(toggle_id)
        return entry[1] if entry else None

    def all_config_paths(self) -> List[str]:
        paths = [
            "safety.health_monitor.hp_threshold",
            "safety.health_monitor.mp_threshold",
            "vision.perception_fps_limit",
            "vision.detection.confidence_threshold",
            "vision.detection.far_confidence_threshold",
            "vision.detection.track_keep_confidence",
            "vision.detection.candidate_confidence_threshold",
        ]
        for spec, _ in self._checkboxes.values():
            if spec.config_path not in paths:
                paths.append(spec.config_path)
        for spec, _ in self._hotkey_buttons.values():
            if spec.hotkey_path and spec.hotkey_path not in paths:
                paths.append(spec.hotkey_path)
        return paths

    def _on_hp_slider_value_changed(self, int_val: int) -> None:
        clamped = max(5, min(95, int(int_val)))
        if clamped != int_val:
            self.slider_hp_threshold.blockSignals(True)
            self.slider_hp_threshold.setValue(clamped)
            self.slider_hp_threshold.blockSignals(False)
        if self.lbl_hp_threshold_pct is not None:
            self.lbl_hp_threshold_pct.setText(f"{clamped}%")
        persist = not self.slider_hp_threshold.isSliderDown()
        applied = apply_potion_threshold("safety.health_monitor.hp_threshold", clamped, persist=persist)
        if persist:
            self.potion_threshold_changed.emit("safety.health_monitor.hp_threshold", float(applied))

    def _on_hp_slider_released(self) -> None:
        clamped = max(5, min(95, int(self.slider_hp_threshold.value())))
        applied = apply_potion_threshold("safety.health_monitor.hp_threshold", clamped, persist=True)
        self.potion_threshold_changed.emit("safety.health_monitor.hp_threshold", float(applied))

    def _on_mp_slider_value_changed(self, int_val: int) -> None:
        clamped = max(5, min(95, int(int_val)))
        if clamped != int_val:
            self.slider_mp_threshold.blockSignals(True)
            self.slider_mp_threshold.setValue(clamped)
            self.slider_mp_threshold.blockSignals(False)
        if self.lbl_mp_threshold_pct is not None:
            self.lbl_mp_threshold_pct.setText(f"{clamped}%")
        persist = not self.slider_mp_threshold.isSliderDown()
        applied = apply_potion_threshold("safety.health_monitor.mp_threshold", clamped, persist=persist)
        if persist:
            self.potion_threshold_changed.emit("safety.health_monitor.mp_threshold", float(applied))

    def _on_mp_slider_released(self) -> None:
        clamped = max(5, min(95, int(self.slider_mp_threshold.value())))
        applied = apply_potion_threshold("safety.health_monitor.mp_threshold", clamped, persist=True)
        self.potion_threshold_changed.emit("safety.health_monitor.mp_threshold", float(applied))

    def _on_yolo_slider_value_changed(self, int_val: int) -> None:
        val = round(float(int_val) / 100.0, 2)
        self.lbl_yolo_conf_val.setText(f"{val:.2f}")
        persist = not self.slider_yolo_conf.isSliderDown()
        applied = apply_yolo_confidence_threshold(val, persist=persist)
        if persist:
            self.yolo_threshold_changed.emit(applied)

    def _on_yolo_slider_released(self) -> None:
        val = round(float(self.slider_yolo_conf.value()) / 100.0, 2)
        applied = apply_yolo_confidence_threshold(val, persist=True)
        self.yolo_threshold_changed.emit(applied)

    def _on_yolo_far_slider_value_changed(self, int_val: int) -> None:
        val = round(float(int_val) / 100.0, 2)
        self.lbl_yolo_far_conf_val.setText(f"{val:.2f}")
        persist = not self.slider_yolo_far_conf.isSliderDown()
        applied = apply_yolo_far_confidence_threshold(val, persist=persist)
        if persist:
            self.yolo_far_threshold_changed.emit(applied)

    def _on_yolo_far_slider_released(self) -> None:
        val = round(float(self.slider_yolo_far_conf.value()) / 100.0, 2)
        applied = apply_yolo_far_confidence_threshold(val, persist=True)
        self.yolo_far_threshold_changed.emit(applied)

    def _on_perception_fps_value_changed(self, int_val: int) -> None:
        clamped = max(5, min(60, int(int_val)))
        if clamped != int_val:
            self.slider_perception_fps.blockSignals(True)
            self.slider_perception_fps.setValue(clamped)
            self.slider_perception_fps.blockSignals(False)
        self.lbl_perception_fps_val.setText(f"{clamped} FPS")
        persist = not self.slider_perception_fps.isSliderDown()
        applied = apply_perception_fps_limit(clamped, persist=persist)
        if persist:
            self.perception_fps_changed.emit(applied)

    def _on_perception_fps_released(self) -> None:
        clamped = max(5, min(60, int(self.slider_perception_fps.value())))
        applied = apply_perception_fps_limit(clamped, persist=True)
        self.perception_fps_changed.emit(applied)

    def _on_name_text_edited(self, _text: str) -> None:
        self._user_edited_name = True

    def _on_reidentify_clicked(self) -> None:
        typed = self.edit_nameplate.text().strip()
        if self._user_edited_name and typed:
            manual_arg = typed
        else:
            manual_arg = ""
            self.edit_nameplate.blockSignals(True)
            self.edit_nameplate.clear()
            self.edit_nameplate.blockSignals(False)
            self._last_synced_name = ""

        self._user_edited_name = False
        self.edit_nameplate.clearFocus()
        if self._engine is not None and hasattr(self._engine, "reidentify_nameplate"):
            self._engine.reidentify_nameplate(manual_name=(manual_arg or None))
        self.reidentify_requested.emit(manual_arg)
        self.refresh_live_state()

    def _on_safe_zone_clicked(self) -> None:
        if self._engine is not None and hasattr(self._engine, "toggle_current_map_safe_zone"):
            toggled = self._engine.toggle_current_map_safe_zone()
            if toggled:
                self.safe_zone_toggled.emit(bool(context.minimap_is_safe_zone))
                self.refresh_live_state()
                return
        elif context.minimap_map_id:
            new_val = not bool(context.minimap_is_safe_zone)
            context.set_minimap_map_state(
                context.minimap_map_id,
                context.minimap_platforms,
                new_val,
                "safe_zone" if new_val else "cached",
            )
            self.safe_zone_toggled.emit(new_val)
            self.refresh_live_state()
            return
        self.safe_zone_toggled.emit(bool(context.minimap_is_safe_zone))
        self.refresh_live_state()

    def _on_rescan_map_clicked(self) -> None:
        if self._engine is not None and hasattr(self._engine, "rescan_current_map"):
            self._engine.rescan_current_map()
        self.map_rescan_requested.emit()
        self.refresh_live_state()

    def _on_hotkey_changed(self, key_path: str, key_name: str) -> None:
        config.save_user_override(key_path, key_name)
        self.hotkey_changed.emit(key_path, key_name)

    def _on_checkbox_toggled(self, spec: FeatureToggleSpec, checked: bool) -> None:
        apply_toggle_config_change(spec, checked)
        self.toggle_changed.emit(spec.config_path, checked)
