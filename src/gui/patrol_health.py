"""Transactional low-HP response settings for the patrol desktop."""
from __future__ import annotations

from dataclasses import replace

from src.core.i18n import tr
from src.gui.hotkey_button import HotkeyButton, format_hotkey_badge
from src.gui.qt_compat import Qt, Signal, QtWidgets as W
from src.gui.theme import make_ui_font
from src.safety.health_pause import HealthPause


def text(key, **values):
    return str(tr("patrol_panel.hp_" + key, **values))


def outcome(info):
    if not isinstance(info, dict) or info.get("action") not in ("town", "hide"):
        return ""
    if info.get("reason") == "read_only":
        return text("simulation")
    if info.get("action") == "hide" and (info.get("confirmed") or info.get("reason") == "already_hidden"):
        return text("hidden")
    if info.get("pressed") is True:
        return text("sent_" + info["action"])
    return text("skip_exit")


class HealthExitDialog(W.QDialog):
    def __init__(self, control):
        super().__init__(control.window())
        self.control = control
        self.setWindowTitle(text("panel"))
        self.setMinimumWidth(420)
        self.resize(450, 310)
        self.setFont(make_ui_font(pixel_size=13))
        root = W.QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)
        title = W.QLabel(text("trigger"))
        title.setObjectName("patrolCaption")
        root.addWidget(title)
        trigger = W.QHBoxLayout()
        self.check = W.QCheckBox(text("pause"))
        self.spin = W.QSpinBox()
        self.spin.setRange(1, 99)
        self.spin.setSuffix(" %")
        self.spin.setMinimumWidth(90)
        trigger.addWidget(self.check)
        trigger.addStretch(1)
        trigger.addWidget(self.spin)
        root.addLayout(trigger)
        self.action = W.QComboBox()
        self.action.setMinimumHeight(30)
        self.action.addItem(text("stop"), "stop")
        if control.hide_key:
            self.action.addItem(text("hide") + "  [" + format_hotkey_badge(control.hide_key) + "]", "hide")
        self.action.addItem(text("town"), "town")
        root.addWidget(self.action)
        if control.calibrate_hide is not None:
            calibrate = W.QPushButton(text("calibrate_hide"))
            calibrate.setAutoDefault(False)
            calibrate.clicked.connect(self._calibrate)
            root.addWidget(calibrate)
        self.key = HotkeyButton(text("scroll"))
        self.key.setProperty("patrolKey", True)
        self.key.setStyleSheet("")
        self.key.setMinimumWidth(95)
        self.key.setAutoDefault(False)
        self.binding = W.QLabel(text("scroll"))
        keys = W.QHBoxLayout()
        keys.addWidget(self.binding)
        keys.addStretch(1)
        keys.addWidget(self.key)
        root.addLayout(keys)
        self.description = W.QLabel()
        self.description.setWordWrap(True)
        root.addWidget(self.description)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.status.setProperty("role", "warn")
        root.addWidget(self.status)
        root.addStretch(1)
        buttons = W.QHBoxLayout()
        reset = W.QPushButton(text("reset"))
        cancel = W.QPushButton(text("cancel"))
        self.save = W.QPushButton(text("apply"))
        self.save.setObjectName("captureButton")
        for button in (reset, cancel, self.save):
            button.setAutoDefault(False)
            button.setMinimumHeight(30)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.save)
        root.addLayout(buttons)
        self.load(control.read())
        self.check.toggled.connect(self.refresh)
        self.action.currentIndexChanged.connect(self.refresh)
        self.key.hotkey_changed.connect(self.refresh)
        self.spin.valueChanged.connect(self.refresh)
        reset.clicked.connect(lambda: self.load(control.default))
        cancel.clicked.connect(self.reject)
        self.save.clicked.connect(self.commit)

    def _calibrate(self):
        key = self.control.calibrate_hide(self)
        if key:
            self.control.hide_key = key
            old = self.action.findData("hide")
            if old >= 0:
                self.action.removeItem(old)
            self.action.addItem(text("hide") + "  [" + format_hotkey_badge(key) + "]", "hide")
            self.action.setCurrentIndex(self.action.findData("hide"))

    def load(self, value):
        self.check.setChecked(value.enabled)
        self.spin.setValue(value.percent)
        self.action.setCurrentIndex(max(0, self.action.findData(value.action)))
        self.key.set_key_name(value.town_key)
        self.refresh()

    def refresh(self, *_):
        on = self.check.isChecked()
        action = self.action.currentData()
        town = on and action == "town"
        self.spin.setEnabled(on)
        self.action.setEnabled(on)
        self.key.setVisible(town)
        self.binding.setVisible(town)
        self.description.setText(text("tip_" + action if on else "pause_tip"))
        self.status.clear()
        self.candidate = None
        if town and not self.key.key_name:
            self.status.setText(text("need_key"))
        else:
            try:
                choice = HealthPause(on, self.spin.value(), action, self.key.key_name)
                if on and action == "town":
                    self.control.validate_key(choice)
                self.candidate = choice
            except ValueError:
                self.status.setText(text("key_error"))
            if self.candidate and on and 0 < self.control.heal_at() <= choice.percent:
                self.status.setText(text("priority"))
        self.status.setVisible(bool(self.status.text()))
        self.save.setEnabled(self.candidate is not None)

    def commit(self):
        self.spin.interpretText()
        self.refresh()
        if self.candidate and self.control.isEnabled():
            self.control.apply(self.candidate)
            self.accept()


class HealthPauseControl(W.QPushButton):
    changed = Signal()

    def __init__(self, default, heal_at, validate_key):
        super().__init__()
        self.concise = False
        self.default = self._value = default
        self.hide_key = None
        self.calibrate_hide = None
        self.heal_at = heal_at
        self.validate_key = validate_key
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clicked.connect(self.open_panel)
        self.translate()

    def open_panel(self):
        dialog = HealthExitDialog(self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def translate(self):
        value = self.read()
        if value.enabled:
            caption = f"{text('panel')}  ·  HP ≤ {value.percent}%  ·  {text(value.action)}"
        else:
            caption = f"{text('panel')}  ·  {text('pause_off')}"
        self.setText(text("panel") if self.concise else caption)
        self.setToolTip(text("tip_" + value.action) if value.enabled else text("pause_tip"))

    def read(self):
        return self._value

    def restore(self, saved=None, hide_key=None):
        self.hide_key = hide_key
        self._value = saved if saved and (saved.action != "hide" or hide_key) else self.default
        # Older stop/hide preferences stored an empty scroll key. Preserve the
        # chosen action and threshold, and prefill only the unused binding.
        if not self._value.town_key and self.default.town_key:
            self._value = replace(self._value, town_key=self.default.town_key)
        self.translate()

    def apply(self, value):
        if self.isEnabled() and self._value != value:
            self.restore(value, self.hide_key)
            self.changed.emit()
