"""Opt-in, local calibration from one original saved game image."""
from pathlib import Path

from src.core.image_io import read_image
from src.gui.hotkey_button import HotkeyButton
from src.gui.patrol_health import text
from src.gui.qt_compat import QtWidgets as W
from src.gui.template_canvas import FrameCanvas
from src.vision.classic_hide import ClassicHide


def calibrate_icon(parent, profile, job, current_key, conflict):
    name, _ = W.QFileDialog.getOpenFileName(parent, text("calibrate_hide"), "", "PNG (*.png *.PNG)")
    if not name:
        return None
    frame = read_image(Path(name))
    if frame is None or frame.shape[1::-1] != tuple(profile["classic_controls"]["frame_size"]):
        W.QMessageBox.warning(parent, text("calibrate_hide"), text("hide_bad_icon"))
        return None
    dialog = W.QDialog(parent)
    dialog.setWindowTitle(text("calibrate_hide"))
    dialog.resize(860, 590)
    layout = W.QVBoxLayout(dialog)
    hint = W.QLabel(text("hide_select"))
    hint.setWordWrap(True)
    layout.addWidget(hint)
    canvas = FrameCanvas("")
    canvas.set_frame(frame)
    layout.addWidget(canvas, 1)
    layout.addWidget(W.QLabel(text("hide")))
    key = HotkeyButton(text("hide"))
    key.set_key_name(current_key or profile["hide_calibration"]["suggest_key"])
    layout.addWidget(key)
    errors = W.QLabel()
    layout.addWidget(errors)
    buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Save | W.QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(buttons)
    selected = []
    canvas.selected.connect(lambda *box: selected.__setitem__(slice(None), box))

    def save():
        try:
            sample = ClassicHide.sample(profile, job, key.key_name, frame, selected)
            if conflict(sample.key):
                errors.setText(text("key_error"))
                return
            sample.save()
        except (ValueError, TypeError, OSError):
            errors.setText(text("hide_bad_icon"))
            return
        dialog.accept()

    buttons.accepted.connect(save)
    buttons.rejected.connect(dialog.reject)
    try:
        if dialog.exec():
            return key.key_name
    finally:
        dialog.deleteLater()
