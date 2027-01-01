"""
Click-to-capture hotkey badge button converting Qt key events into canonical `SCAN_CODES` names.
"""

from __future__ import annotations
import sys
from time import monotonic
from typing import Dict, Optional

from src.core.i18n import tr
from src.core.keys import canonical_key_name
from src.gui.qt_compat import QPushButton, Qt, Signal

_SPECIAL_QT_KEYS: Dict[int, str] = {
    int(Qt.Key.Key_Control): "ctrl",
    int(Qt.Key.Key_Shift): "shift",
    int(Qt.Key.Key_Alt): "alt",
    int(Qt.Key.Key_Space): "space",
    int(Qt.Key.Key_Return): "enter",
    int(Qt.Key.Key_Enter): "enter",
    int(Qt.Key.Key_Backspace): "backspace",
    int(Qt.Key.Key_Tab): "tab",
    int(Qt.Key.Key_Insert): "insert",
    int(Qt.Key.Key_Delete): "delete",
    int(Qt.Key.Key_Home): "home",
    int(Qt.Key.Key_End): "end",
    int(Qt.Key.Key_PageUp): "page up",
    int(Qt.Key.Key_PageDown): "page down",
    int(Qt.Key.Key_Up): "up",
    int(Qt.Key.Key_Down): "down",
    int(Qt.Key.Key_Left): "left",
    int(Qt.Key.Key_Right): "right",
    int(Qt.Key.Key_CapsLock): "caps_lock",
    int(Qt.Key.Key_Comma): ",",
    int(Qt.Key.Key_Period): ".",
    int(Qt.Key.Key_Slash): "/",
    int(Qt.Key.Key_Semicolon): ";",
    int(Qt.Key.Key_Apostrophe): "'",
    int(Qt.Key.Key_QuoteLeft): "`",
    int(Qt.Key.Key_Minus): "-",
    int(Qt.Key.Key_Equal): "=",
    int(Qt.Key.Key_Backslash): "\\",
}

for _code_offset in range(26):
    _SPECIAL_QT_KEYS[int(Qt.Key.Key_A) + _code_offset] = chr(ord("a") + _code_offset)
for _digit in range(10):
    _SPECIAL_QT_KEYS[int(Qt.Key.Key_0) + _digit] = str(_digit)
for _fn in range(1, 13):
    _SPECIAL_QT_KEYS[int(Qt.Key.Key_F1) + (_fn - 1)] = f"f{_fn}"

_SHORT_DISPLAY_LABELS: Dict[str, str] = {
    "page down": "PgDn",
    "page up": "PgUp",
    "insert": "Ins",
    "delete": "Del",
    "ctrl": "Ctrl",
    "left_ctrl": "LCtrl",
    "right_ctrl": "RCtrl",
    "alt": "Alt",
    "left_alt": "LAlt",
    "right_alt": "RAlt",
    "shift": "Shift",
    "right_shift": "RShift",
    "space": "Space",
    "enter": "Enter",
    "backspace": "Bksp",
    "escape": "Esc",
    "caps_lock": "Caps",
}


def qt_key_to_canonical_name(key: int, text: str = "") -> Optional[str]:
    """Translate a Qt key enum + optional text character into a valid MSAP keybinding string."""
    if int(key) in _SPECIAL_QT_KEYS:
        return _SPECIAL_QT_KEYS[int(key)]
    clean = canonical_key_name(text or "")
    if len(clean) == 1 and (clean.isalnum() or clean in ",./;'`-\\="):
        return clean
    return None


def format_hotkey_badge(key_name: str) -> str:
    """Format canonical config key string into a compact pill label (e.g. `page down` -> `PgDn`)."""
    norm = canonical_key_name(key_name or "")
    if not norm:
        return "?"
    if norm in _SHORT_DISPLAY_LABELS:
        return _SHORT_DISPLAY_LABELS[norm]
    if len(norm) == 1:
        return norm.upper()
    if norm.startswith("f") and norm[1:].isdigit():
        return norm.upper()
    return norm.capitalize()


class HotkeyButton(QPushButton):
    """Compact click-to-capture hotkey badge synchronized with a `keybindings.*` config path."""

    hotkey_changed = Signal(str, str)  # (config_path, key_name)

    _IDLE_STYLE = (
        "QPushButton { background-color: #111827; color: #93c5fd; border: 1px solid #374151; "
        "border-radius: 4px; font-size: 12px; font-family: Consolas, monospace; "
        "padding: 2px 6px; min-height: 22px; min-width: 44px; } "
        "QPushButton:hover { border-color: #60a5fa; color: #dbeafe; }"
    )
    _REC_STYLE = (
        "QPushButton { background-color: #2c1d0a; color: #fbbf24; border: 1px solid #f59e0b; "
        "border-radius: 4px; font-size: 12px; font-weight: bold; "
        "padding: 2px 6px; min-height: 22px; min-width: 60px; }"
    )

    def __init__(self, config_path: str, current_key: str = "", parent=None) -> None:
        super().__init__(parent)
        self.config_path = config_path
        self._key_name = canonical_key_name(current_key or "")
        self._recording = False
        self._last_capture = ("", 0.)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clicked.connect(self._on_clicked)
        self._refresh_visuals()

    @property
    def key_name(self) -> str:
        return self._key_name

    @property
    def is_recording(self) -> bool:
        return self._recording

    def consumes_shortcut(self, key: str) -> bool:
        # Qt may deliver the key to this control just before the global poll.
        last_key, when = self._last_capture
        return self._recording or (last_key == key and monotonic() - when < .25)

    def set_key_name(self, key_name: str) -> None:
        self._key_name = canonical_key_name(key_name or "")
        if not self._recording:
            self._refresh_visuals()

    def start_recording(self) -> None:
        self._recording = True
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._refresh_visuals()

    def stop_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        self.clearFocus()
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._refresh_visuals()

    def _refresh_visuals(self) -> None:
        if self._recording:
            self.setText(str(tr("toggles.hotkey_recording")))
            if not self.property("patrolKey"):
                self.setStyleSheet(self._REC_STYLE)
        else:
            self.setText(f"[{format_hotkey_badge(self._key_name)}]")
            if not self.property("patrolKey"):
                self.setStyleSheet(self._IDLE_STYLE)
        if self.property("patrolKey"):
            self.setProperty("recording", self._recording)
            self.style().unpolish(self)
            self.style().polish(self)
        self.setToolTip(
            str(tr("toggles.hotkey_tip", key=self._key_name or "-", path=self.config_path))
        )

    def retranslate_ui(self) -> None:
        self._refresh_visuals()

    def _on_clicked(self) -> None:
        if self._recording:
            self.stop_recording()
        else:
            self.start_recording()

    def keyPressEvent(self, event) -> None:
        if not self._recording:
            super().keyPressEvent(event)
            return

        key_code = int(event.key())
        # Cocoa can present Command as Qt Control. Record the physical
        # Control key without changing standard shortcuts in the entire app.
        if (sys.platform == "darwin" and key_code in (Qt.Key.Key_Control, Qt.Key.Key_Meta)
                and (vk := getattr(event, "nativeVirtualKey", lambda: 0)())):
            from pynput.keyboard import Key
            key_code = (Qt.Key.Key_Control if vk in (Key.ctrl_l.value.vk, Key.ctrl_r.value.vk)
                        else Qt.Key.Key_Meta)
        if key_code == int(Qt.Key.Key_Escape):
            event.accept()
            self.stop_recording()
            return

        mapped = qt_key_to_canonical_name(key_code, event.text() if hasattr(event, "text") else "")
        event.accept()
        if mapped:
            self._last_capture = (mapped, monotonic())
            self._key_name = mapped
            self.stop_recording()
            self.hotkey_changed.emit(self.config_path, mapped)
        else:
            self.stop_recording()

    def focusOutEvent(self, event) -> None:
        if self._recording:
            self.stop_recording()
        super().focusOutEvent(event)
