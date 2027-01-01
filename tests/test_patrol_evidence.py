"""Only offscreen pixels, synthetic metadata and temporary recording directories."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.i18n import i18n
from src.gui.patrol_dashboard import PatrolPreview
from src.gui.patrol_evidence import (
    LAYERS, available_layers, describe, install_live_layers, label, live_layer_tip,
    paint_evidence, receipt, view_for,
)
from src.gui.patrol_review import ReviewDialog, _open_run
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import QtCore, QtGui, QtWidgets as W, Qt
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from src.replay import review_source


@pytest.fixture
def packet(qapp):
    apply_dark_theme(qapp)
    marks = dict(position=[65, 80], facing="left", planned_side="right",
                 origin=[65, 69], reach=[42, 19, 8], targets=[[175, 40, 220, 72]],
                 target=[240, 92], floor=[10, 310, 70, 132])
    decision = dict(frame=18, time=3.8, action="wait", reason="cooldown",
                    phase="combat", minimap=[11, 15], overlay=marks)
    return dict(size=[320, 160], decision=decision)


def _paint(data, layers, *, caption=True):
    image = QtGui.QImage(720, 380, QtGui.QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(image)
    old_pen, old_font = painter.pen(), painter.font()
    try:
        paint_evidence(painter, QtCore.QRectF(40, 30, 640, 320), data, layers=layers, caption=caption)
        assert painter.pen() == old_pen and painter.font() == old_font and not painter.hasClipping()
    finally:
        painter.end()
    return image


def test_real_pixel_groups_are_independent_scaled_and_offset_from_the_black_bars(packet):
    view = view_for(packet, image_size=(133, 66))
    assert available_layers(view) == set(LAYERS)
    probes = dict(player=(175, 190), monsters=(390, 121), combat=(529, 214),
                  terrain=(140, 294), patrol=(60, 323), reason=(355, 44))
    for layer in LAYERS:
        im = _paint(view, [layer])
        assert {k for k, pos in probes.items() if im.pixelColor(*pos).alpha()} == {layer}
        assert not im.pixelColor(0, 0).alpha() and not im.pixelColor(690, 375).alpha()
    blank = _paint(view, [])
    assert _paint(view, ["reason"], caption=False) == blank
    assert _paint(view, ["foreign"]) == blank
    assert _paint(view, None) == _paint(view, LAYERS) != blank
    player = _paint(view, ["player"])
    combat = _paint(view, ["combat"])
    assert player.pixelColor(148, 181).alpha() and not player.pixelColor(198, 200).alpha()
    assert combat.pixelColor(198, 200).alpha() and not combat.pixelColor(148, 181).alpha()


def test_rejects_wrong_live_ratio_and_id_without_inventing_landmarks(packet):
    assert view_for(packet, image_size=(160, 80)) is not None
    for shape in ((1, 160), (180, 180), (321, 161), (True, 1), (), (0, 0)):
        assert view_for(packet, image_size=shape) is None
    assert view_for(dict(packet, frame=22)) is None
    assert view_for(dict(packet, time=3.8, frame=18)) is not None
    assert view_for(dict(packet, time=3.7)) is None
    for key, value in (("frame", True), ("frame", 18.0), ("time", True), ("time", float("nan"))):
        assert view_for(dict(packet, decision={**packet["decision"], key: value})) is None
    assert view_for(dict(packet, decision={})) is None
    view = view_for(dict(size=packet["size"], decision=dict(
        minimap=[55, 60], overlay={"reach": [35, 10, 10], "target": [500, 8], "planned_side": "left"})))
    assert available_layers(view) == {"patrol"}
    assert _paint(view, ["combat", "player", "terrain", "monsters", "reason"]) == _paint(None, None)
    assert not _paint(view, None).pixelColor(150, 150).alpha()


def test_live_layer_menu_immediately_repaints_without_touching_source_or_worker(packet, qapp):
    box = PatrolPreview()
    trigger = W.QPushButton()
    trigger.setCheckable(True)
    trigger.setChecked(True)
    changed = []
    trigger.toggled.connect(changed.append)
    try:
        menu = install_live_layers(trigger, box)
        assert install_live_layers(trigger, box) is menu
        assert trigger.toolTip() == live_layer_tip()
        assert menu.font().pixelSize() >= MIN_UI_FONT_PX
        box.resize(640, 380)
        box.idle = False
        original = QtGui.QPixmap(320, 160)
        original.fill(QtGui.QColor("#141414"))
        native = original.toImage()
        box.set_frame(original)
        box.evidence = view_for(packet)
        box.show()
        qapp.processEvents()
        assert box.pixmap().size() == QtCore.QSize(640, 320)
        full = box.grab().toImage()
        assert full.pixelColor(135, 190) != QtGui.QColor("#141414")
        menu.choices["player"].trigger()
        assert box.grab().toImage().pixelColor(135, 190) == QtGui.QColor("#141414")
        for action in menu.choices.values():
            action.setChecked(False)
        assert box.evidence_layers == frozenset()
        menu.all.trigger()
        assert box.evidence_layers == set(LAYERS) and box.grab().toImage() == full
        assert original.toImage() == native and box._frame.toImage() == native
        assert not changed and trigger.isChecked()
    finally:
        box.close()
        trigger.close()


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    apply_dark_theme(qapp)
    opened = []
    monkeypatch.setattr(review_source, "_CHAPTER", 2)
    pixels = np.zeros((512, 1024, 3), np.uint8)
    ok, data = cv2.imencode(".jpg", pixels)
    assert ok
    rows = []
    for idx, t in ((1, 4.), (2, 4.25), (5, 7.), (6, None), (10, 7.6)):
        row = dict(frame=idx, time=t, minimap=[20, 25], action="wait", reason="cooldown",
                   position=[670, 335], sent="idle", facing="left", decision_ms=84.5)
        if idx == 1:
            row.update(sent="attack", press_time=4.05)
        elif idx == 6:
            row.pop("sent")
        rows.append(row)
        if idx != 6:
            (tmp_path / f"{idx}.jpg").write_bytes(data.tobytes())
    (tmp_path / "trial.json").write_text(json.dumps(dict(
        rows=rows, stats=dict(frames=len(rows), mode="execute"))), encoding="utf8")

    def open_view(theme=MAPLE, lang="zh_CN", size=(645, 440)):
        monkeypatch.setattr(i18n, "current_language", lang)
        parent = W.QWidget()
        parent.appearance = SimpleNamespace(theme=theme)
        dialog = ReviewDialog(parent)
        opened.append((parent, dialog))
        dialog.resize(*size)
        dialog.output = tmp_path
        dialog.show()
        dialog._loaded(0, _open_run(tmp_path), "")
        qapp.processEvents()
        return dialog

    yield open_view
    for parent, win in opened:
        win.reject()
        parent.deleteLater()
    qapp.processEvents()
    assert not (tmp_path / "attack_verdicts.json").exists()


@pytest.mark.parametrize("theme,lang,width", [
    (MAPLE, "zh_CN", 645), (MOON, "en_US", 610),
    (JOURNAL, "zh_TW", 645), (JOURNAL_NIGHT, "en_US", 984),
])
def test_replay_readable_on_small_windows_and_all_palettes(make, theme, lang, width):
    win = make(theme, lang, (width, 408))
    assert win.minimumSizeHint().width() <= 610 and win.minimumSizeHint().height() <= 408
    assert win.plan.palette().windowText().color() == QtGui.QColor(theme.text)
    assert win.verdict.isVisible() and win.screen._frame.width() == 1024
    assert label("why_cooldown") in win.plan.text() and "84.5 ms" in win.latency.text()
    assert label("receipt_simulated") in receipt("dry_attack")
    assert "patrol_ui" not in describe(dict(action="wait", reason="camera_recovery"))
    for sent in ("buff_wait_ground", "buff_wait_attack", "wait_ocr", "waiting", "frame_stale"):
        assert receipt(sent) != sent and "patrol_ui" not in receipt(sent)
    assert all(label("layer_"+key) in action.text() for key, action in win.layer_menu.choices.items())
    for widget in win.findChildren(W.QWidget):
        if widget.isVisible() and isinstance(widget, (W.QLabel, W.QPushButton, W.QToolButton, W.QCheckBox)):
            assert widget.font().pixelSize() >= MIN_UI_FONT_PX
    for widget in (win.actual, win.options, win.layers, win.open, win.next, win.speed, win.verdict, win.footer):
        assert win.rect().contains(widget.mapTo(win, widget.rect().bottomRight()))
    assert not win.grab().isNull()


def test_native_scale_centres_known_position_and_remembers_manual_pan(make, qapp):
    win = make()
    assert win.canvas.widgetResizable() and not win.actual.isChecked()
    assert win.screen.pixmap().width() < 1024
    win.actual.click()
    qapp.processEvents()
    assert not win.canvas.widgetResizable()
    assert win.screen.pixmap().size() == win.screen._frame.size() == QtCore.QSize(1024, 512)
    assert win.screen.visibleRegion().contains(QtCore.QPoint(670, 335))
    bar = win.canvas.horizontalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(11)
    win.next.click()
    assert bar.value() == 11
    win.actual.click()
    qapp.processEvents()
    assert win.canvas.widgetResizable() and bar.maximum() == win.canvas.verticalScrollBar().maximum() == 0
    pixmap = win.screen.pixmap()
    assert abs(pixmap.width()-2*pixmap.height()) <= 1 and win.screen.evidence


def test_layers_missing_or_mismatched_metadata_never_reuses_adjacent_evidence(make):
    win = make()
    assert win.screen.evidence["decision"]["frame"] == 1
    for key, action in win.layer_menu.choices.items():
        action.setChecked(key == "monsters")
    assert win.options.text() == "1/6" and label("layer_no_data") in win.footer.text()
    win.layers.click()
    assert not win.screen.evidence
    win.layers.click()
    win.layer_menu.all.trigger()
    assert win.screen.evidence and win.options.text() == "6/6"
    win.frames[0]["size"] = [210, 140]
    win.render(0)
    assert not win.screen.evidence and label("layer_bad_size") in win.footer.text()
    win.frames[1]["decision"]["frame"] = 1
    win.frames[1]["execution"]["time"] = 1.
    win.render(1)
    assert not win.screen.evidence and win.scrub.value() == 1
    assert win.plan.text() == win.receipt.text() == label("review_unknown")
    assert label("layer_bad_frame") in win.footer.text()
    win.speed.setCurrentIndex(3)
    assert label("layer_bad_frame") in win.footer.text()
    win.seek(6)
    assert win.screen._frame is None and not win.screen.evidence
    assert win.screen.text() == label("review_missing") and not win.actual.isEnabled()
    for key in ("time", "execution", "image"):
        assert label("missing_"+key) in win.footer.text()
    win.seek(8)
    assert win.frames[win.scrub.value()]["frame"] == 6 and label("review_frame_absent") in win.footer.text()


def test_continuous_chapter_navigation_reports_gaps_and_real_time(make):
    win = make()
    win.seek(2)
    assert win.next.isEnabled()
    win.play.click()
    assert win.timer.interval() == 1500
    win.timer.stop()
    win._advance()
    win.pause()
    assert win.clips.currentIndex() == 1 and win.scrub.value() == 0
    assert win.time.text().startswith("#5") and "+3.00s" in win.time.text()
    assert label("review_gap") in win.footer.text() and "#3–4" in win.footer.text()
    assert label("review_shortened") in win.footer.text()
    win.speed.setCurrentIndex(3)
    assert label("review_shortened") not in win.footer.text()
    win.previous.click()
    assert win.clips.currentIndex() == 0 and win.scrub.value() == 1
    win.seek(6)
    assert label("review_no_timing") in win.footer.text()
    win.next.click()
    assert win.time.text().startswith("#10") and "#7–9" in win.footer.text()
    assert not win.next.isEnabled() and win.previous.isEnabled()


def test_late_loader_after_dialog_close_or_replacement_is_ignored(make, tmp_path):
    win = make()
    previous = win.generation
    run = _open_run(tmp_path)
    win.reject()
    win._reset()
    win._loaded(previous, run, "")
    win._advance()
    assert not win.frames and not win.timer.isActive() and not win.verdict.isVisible()
