"""Route editor tests use local synthetic images and synthetic widget events only."""
from __future__ import annotations

import base64
from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.core.i18n import i18n
from src.decision.patrol_bounds import Bounds, MiniSample
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W
from src.gui.route_editor import RouteEditorDialog
from src.gui.theme import _ensure_offscreen_fonts
from tools.paired_editor import screen_to_minimap, validate_pair_payload
from tools.patrol_bounds_editor import BoundsReview


def _url(image, kind="png"):
    ok, data = cv2.imencode("." + kind, image)
    assert ok
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")


def _layer(y):
    return dict(left=25., right=147., patrol_left=38., patrol_right=128.,
                tolerance=1., height_tolerance=3., y=y)


def _model(paired=False, previous=False):
    terrain = np.zeros((100, 180, 4), np.uint8)
    terrain[10:95, 6:170] = [42, 57, 21, 255]
    terrain[60:95, 133:] = 0
    terrain[40:42, 25:147] = [95, 169, 114, 255]
    terrain[70:72, 12:131] = [35, 169, 114, 255]
    settings = dict(pixels_per_minimap_px=5., patrol_inset_px=36., same_layer_y_px=3., default_tolerance_px=1.)
    model = dict(map_source="library", alias="月下池塘", origin=[-400, -15], viewport=[20, 17, 110, 60],
                 player={"x": 75., "y": 65.})
    if paired:
        frame = np.full((400, 700, 3), [38, 80, 92], np.uint8)
        frame[90:98, 70:665] = [81, 175, 123]
        frame[245:252, 10:530] = [81, 175, 123]
        return dict(model, mode="paired", minimap_width=180, minimap_height=100,
                    previous=dict(upper=_layer(40.), lower=_layer(70.), rope_x=81.) if previous else None,
                    plate={"x": 320., "y": 235.}, frame_width=700, frame_height=400,
                    options=dict(settings, plate_offset=15.), frame_data_url=_url(frame, "jpeg"),
                    minimap_data_url=_url(terrain))
    options = dict(settings, min_width_px=10., start_y_tolerance_px=2., max_tolerance_px=12.,
                   max_height_tolerance_px=9., turn_margin_px=2., idle_width_px=2.)
    return dict(model, mode="same", width=180, height=100, settings=options, review_id="review-a207",
                character="Demo", draft=dict(left=55., right=95.) if not previous else None,
                initial_bounds=dict(_layer(64.123451), left=25.123456) if previous else None,
                suggestion=dict(bounds=_layer(65.), path=[(25, 65), (60, 64), (147, 65)]),
                image_data_url=_url(terrain))


@pytest.fixture
def editor(qapp, monkeypatch):
    _ensure_offscreen_fonts(qapp)
    monkeypatch.setattr(i18n, "current_language", "en_US")
    windows = []

    def build(model):
        d = RouteEditorDialog(None, model, MAPLE)
        windows.append(d)
        d.show()
        qapp.processEvents()
        return d

    yield build
    for dialog in windows:
        dialog.hide()
        dialog.deleteLater()
    qapp.processEvents()


def _drag(surface, start, finish, button=Qt.MouseButton.LeftButton):
    types = QtCore.QEvent.Type
    for kind, point in ((types.MouseButtonPress, start), (types.MouseMove, finish), (types.MouseButtonRelease, finish)):
        motion = kind == types.MouseMove
        one = Qt.MouseButton.NoButton if motion else button
        held = Qt.MouseButton.NoButton if kind == types.MouseButtonRelease else button
        position = QtCore.QPointF(*point)
        event = QtGui.QMouseEvent(kind, position, position, one, held, Qt.KeyboardModifier.NoModifier)
        W.QApplication.sendEvent(surface, event)


def _draw(surface, start, finish):
    def pixel(pair):
        point = surface._transform().map(QtCore.QPointF(*pair))
        return point.x(), point.y()

    _drag(surface, pixel(start), pixel(finish))


def _review(d, payload):
    """Verify using the worker's own endpoint provenance and coordinate checks."""
    review = BoundsReview()
    review.sample = MiniSample(np.ones((100, 180, 3), np.uint8), (75., 65.), np.ones((1, 1), np.float32))
    review.settings = d.model["settings"]
    review.player_y = d.player["y"]
    review.platform_y = d.initial["y"] if d.initial else review.player_y
    review.initial_bounds = Bounds(**d.initial) if d.initial else None
    review.suggestion = d.proposal
    review._review_id = d.model["review_id"]
    return review.candidate(payload)


def test_draft_requires_both_endpoints_and_roundtrips_once(editor):
    d = editor(_model())
    sent, accepted = [], []
    d.submitted.connect(sent.append)
    d.accepted.connect(lambda: accepted.append(True))
    assert not d.save.isEnabled() and not d.isModal()
    d.fields["height_tolerance"].setValue(4.)
    d.fields["patrol_left"].setValue(62.)
    d.review_boxes["right"].click()
    d._submit()
    assert not sent
    d.review_boxes["left"].click()
    assert d.save.isEnabled()
    d.save.click()
    d._submit()
    d.reject()
    assert len(sent) == 1 and d.isVisible() and not d.save.isEnabled() and not d.workspace.isEnabled()
    _review(d, sent[0])
    assert sent[0]["review"] == {
        "id": "review-a207", "y": 65.,
        "left": {"value": 55., "source": "manual"}, "right": {"value": 95., "source": "manual"},
    }
    assert not any("url" in key for key in sent[0])
    d.failed("Try another platform")
    assert d.isVisible() and d.workspace.isEnabled() and d.save.isEnabled()
    assert d.message.text() == "Try another platform"
    d.save.click()
    d.saved()
    assert not d.isVisible() and accepted == [True] and len(sent) == 2


def test_saved_precision_suggestion_and_manual_provenance(editor):
    model = _model(previous=True)
    original = deepcopy(model)
    d = editor(model)
    payload = d._payload()
    assert payload["y"] == 64.123451 and payload["left"] == 25.123456
    assert payload["review"]["left"]["source"] == "saved"
    _review(d, payload)
    d.rebase.click()
    assert not d.save.isEnabled() and not any(d.review.values())
    d.use.click()
    d.fields["right"].setValue(154.)
    payload = d._payload()
    assert payload["review"]["left"]["source"] == "suggestion"
    assert payload["review"]["right"]["source"] == "manual"
    assert payload["review"]["y"] == d.player["y"]
    _review(d, payload)
    d.reset_button.click()
    assert d._payload()["left"] == 25.123456
    assert model == original


def test_single_drag_draw_adjust_auto_and_manual_inner(editor):
    d = editor(_model())
    _draw(d.canvas, (120, 22), (24, 16))
    assert d.tool == "adjust" and d.save.isEnabled()
    assert d._payload()["y"] == 65. and d._payload()["right"] == 120.
    _draw(d.canvas, (24, 65), (30.4, 40))
    assert d._payload()["left"] == 30.5
    assert d._payload()["patrol_left"] == pytest.approx(37.7)
    d.tools["inner"].click()
    _draw(d.canvas, (39, 52), (91, 62))
    d.fields["right"].setValue(130.)
    assert d._payload()["patrol_right"] == 91.
    d.auto.click()
    assert d._payload()["patrol_right"] == pytest.approx(122.8)
    d.picks["left"].click()
    _draw(d.canvas, (79, 52), (79, 52))
    assert not d.save.isEnabled()
    d.reset_button.click()
    assert not any(d.review.values())


def test_dragging_one_draft_marker_is_not_a_second_confirmation(editor):
    d = editor(_model())
    surface = d.canvas
    _, field, _, marker = next(surface._handles(surface._transform()))
    assert field == "left"
    _drag(surface, (marker.x(), marker.y()), (marker.x() - 17, marker.y()))
    assert d.review == {"left": "manual", "right": None}
    assert not d.save.isEnabled()
    d.tools["outer"].click()
    _draw(surface, (14, 50), (113, 34))
    assert d.save.isEnabled() and d._payload()["y"] == 65.


def test_pair_draw_on_map_and_projected_frame(editor, qapp):
    d = editor(_model(paired=True))
    sent = []
    d.submitted.connect(sent.append)
    assert not d.save.isEnabled()
    _draw(d.canvas, (25, 40), (147, 55))
    assert d.active == "lower" and d.tool == "outer"
    d.frame_tab.click()
    qapp.processEvents()
    assert d.stack.currentWidget() is d.frame
    # Compute pixel positions independently of the editor projection.
    target = d.frame._bounds()
    scale = target.width() / 700
    start = target.left() + 55 * scale, target.top() + 245 * scale
    end = target.left() + 570 * scale, target.top() + 230 * scale
    _drag(d.frame, start, end)
    assert d.tool == "rope"
    _draw(d.frame, (88, 63), (88, 63))
    assert d.save.isEnabled()
    d.save.click()
    payload = validate_pair_payload(sent[0], 180, 100)
    expected = screen_to_minimap(55, 245, (75, 65), (320, 235), 15, 5)
    assert (payload["lower"]["left"], payload["lower"]["y"]) == expected
    assert payload["upper"]["y"] == 40 and payload["rope_x"] == 88.
    assert payload["lower"]["right"] == 125 and payload["lower"]["patrol_right"] == 117.8


def test_pair_previous_reset_invalid_and_cancel(editor):
    model = _model(paired=True, previous=True)
    d = editor(model)
    assert d._payload() == model["previous"]
    d.fields["y"].setValue(70.)
    assert not d.save.isEnabled()
    d.rebase.click()
    assert d._payload()["upper"]["y"] == 65.
    d.fields["patrol_right"].setValue(147.)
    assert not d.save.isEnabled()
    d.reset_button.click()
    assert d._payload() == model["previous"] and d.save.isEnabled()
    rejected, sent = [], []
    d.rejected.connect(lambda: rejected.append(True))
    d.submitted.connect(sent.append)
    d.cancel.click()
    assert rejected == [True] and not sent


def test_paired_zero_is_not_missing_and_layers_remain_separate(editor):
    d = editor(_model(paired=True))
    d.fields["left"].stepUp()
    assert d.layers["upper"]["left"] == 0 and d.layers["lower"]["left"] is None
    d.fields["left"].stepDown()
    assert d.layers["upper"]["left"] == 0
    d.fields["right"].setValue(130.)
    d.fields["y"].setValue(32.)
    d.tabs["lower"].click()
    d.fields["left"].setValue(18.)
    d.fields["right"].setValue(121.)
    d.fields["y"].setValue(61.)
    assert not d.save.isEnabled()
    d.fields["rope_x"].setValue(0.)
    assert d.save.isEnabled() and d._payload()["upper"]["left"] == 0.
    validate_pair_payload(d._payload(), 180, 100)


def test_zoom_and_pan_without_touching_bounds(editor):
    d = editor(_model(paired=True, previous=True))
    saved = d._payload()
    for _ in range(4):
        d.zoom_in.click()
    _drag(d.canvas, (70, 80), (105, 135), Qt.MouseButton.RightButton)
    assert d.canvas.zoom > 1 and not d.canvas.pan.isNull()
    d.fit.click()
    assert d.canvas.pan.isNull() and d.canvas.zoom == 1
    assert d._payload() == saved


def test_calibrated_pair_checks_floor_bands_rope_margin_and_start(editor):
    model = _model(paired=True, previous=True)
    model["options"].update(min_width_px=12., max_height_tolerance_px=12.,
                            max_tolerance_px=8., turn_margin_px=3.)
    d = editor(model)
    assert not d.save.isEnabled() and "player" in d.message.text()
    d.change("rope_x", 78.)  # Between floors, within the rope's X tolerance.
    assert d.save.isEnabled()
    d.change("rope_x", 27.)
    assert not d.save.isEnabled() and "rope" in d.message.text()
    d.change("rope_x", 85.)
    d.tabs["lower"].click()
    d.change("y", 65.)
    assert d.save.isEnabled()  # Now standing on the lower floor.
    d.change("y", 46.)
    assert not d.save.isEnabled() and "gap" in d.message.text()
    d.change("y", 65.)
    d.change("patrol_right", 44.)
    assert not d.save.isEnabled() and "short" in d.message.text()
    d.change("left", None)
    d.draw_interval("inner", 32., 93., 65.)
    assert not d.save.isEnabled()


def test_viewport_focus_and_live_fallback(editor):
    d = editor(_model(previous=True))
    assert d.focus_map.isVisible()
    d.focus_map.click()
    assert d.canvas.zoom > 1
    center = d.canvas._transform().map(QtCore.QPointF(75, 47))
    assert abs(center.x() - d.canvas.width() / 2) < 2
    assert abs(center.y() - d.canvas.height() / 2) < 2
    model = _model()
    model.update(viewport=None, map_source="live", alias="", origin=[0, 0])
    live = editor(model)
    assert not live.focus_map.isVisible()
    assert any(label.text() == "Current frame" for label in live.findChildren(W.QLabel))


def test_edit_blank_clears_previous_confirmation_and_exact_retype_counts(editor, qapp):
    d = editor(_model(previous=True))
    left = d.fields["left"].lineEdit()
    left.setFocus()
    left.selectAll()
    left.backspace()
    qapp.processEvents()
    assert not d.save.isEnabled() and not d.review["left"]
    left.insert("32.5")
    d.fields["left"].interpretText()
    assert d.save.isEnabled() and d.review["left"] == "manual"
    assert _review(d, d._payload()).left == 32.5


def test_reject_invalid_image_without_network(editor):
    with pytest.raises(ValueError):
        editor(dict(_model(), image_data_url="file:///invalid.png"))
    with pytest.raises(ValueError):
        editor(dict(_model(paired=True), frame_width=100))


def test_busy_close_ignored_and_forced_shutdown_bypasses_lock(editor):
    d = editor(_model(paired=True, previous=True))
    d.save.click()
    d.close()
    assert d.isVisible() and d.busy
    d.blockSignals(True)
    d.done(W.QDialog.DialogCode.Rejected)
    assert not d.isVisible()


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
@pytest.mark.parametrize("theme", [MAPLE, MOON, JOURNAL, JOURNAL_NIGHT])
def test_layout_and_localization(editor, qapp, monkeypatch, theme, language, paired):
    model = _model(paired, previous=True)
    model["alias"] = "地图" * 20
    d = editor(model)
    monkeypatch.setattr(i18n, "current_language", language)
    d.apply_theme(theme)
    d.retranslate_ui()
    d.resize(800, 510)
    qapp.processEvents()
    qapp.processEvents()
    assert d.save.text() == {"zh_CN": "保存范围", "zh_TW": "儲存範圍", "en_US": "Save route"}[language]
    assert d.width() == 800 and d.height() == 510
    assert d.canvas.height() >= 155
    for widget in [d.save, d.cancel, d.hint, *d.tools.values(), *d.fields.values()]:
        if widget.isVisibleTo(d):
            assert widget.font().pixelSize() >= 12
            assert widget.width() >= widget.minimumWidth()
            assert d.width() > widget.mapTo(d, widget.rect().bottomRight()).x()
    for widget in (d.hint, d.message, d.instruction):
        assert widget.height() >= widget.heightForWidth(widget.width())
