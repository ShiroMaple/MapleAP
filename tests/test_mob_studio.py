import time

import cv2
import numpy as np
import pytest
import yaml

from src.core.config import config
from src.core.context import context
from src.vision.mob_samples import ReviewSession, Sampler, reuse_boxes
from tools.mob_dataset import load_frames


@pytest.fixture
def native(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "user_path", str(tmp_path / "no-overrides.yaml"))
    monkeypatch.setattr(config, "_config", {})
    assert config.switch_profile("mscw_classic", persist=False)
    width, height = config.get("vision.detection.mob_appearance.frame_size")
    return np.zeros((height, width, 3), np.uint8)


@pytest.fixture
def studio(qapp, monkeypatch, tmp_path, native):
    from src.gui.mob_studio import MobStudio, engine
    for key, value in dict(is_capturing=False, is_running=False, lie_detector_active=False,
                           latest_frame=None, latest_frame_seq=0, latest_frame_monotonic=None,
                           latest_frame_time=0, window_handle=0, window_rect={}, fps=0).items():
        monkeypatch.setattr(context, key, value)
    calls = []

    def capture(value):
        calls.append(value)
        context.is_capturing = value

    monkeypatch.setattr(engine, "start_capture", lambda: capture(True))
    monkeypatch.setattr(engine, "stop_capture", lambda: capture(False))
    monkeypatch.setattr(engine, "start", lambda: pytest.fail("automation must stay off"))
    dialog = MobStudio()
    dialog.root = tmp_path
    dialog.path = tmp_path / "missing"
    dialog.show()
    qapp.processEvents()
    yield dialog, calls
    dialog.close()


def finish(dialog):
    for _ in range(100):
        if not dialog.timer.isActive():
            return
        dialog.tick()
        time.sleep(.01)
    pytest.fail("import did not finish")


def test_profile_size_dedup_and_review_roundtrip(tmp_path, native):
    size = native.shape[1::-1]
    sampler = Sampler(size, config.get("vision.detection.sample_studio"))
    session = ReviewSession.create(tmp_path, config.get("active_profile"), size, "val")
    assert session.append(sampler.prepare(native))
    assert sampler.prepare(native) is None
    settings = config.get("vision.detection.sample_studio")
    for left, top, right, bottom in settings["ignore_rects"]:
        native[top:bottom, left:right] = 127
        assert sampler.prepare(native) is None
        assert np.all(native[top:bottom, left:right] == 127)
    # At the very same height, both side margins are still gameplay.
    left, top, right, bottom = settings["ignore_rects"][0]
    native[top:bottom, :left] = 127
    assert sampler.prepare(native) is not None
    native[top:bottom, right:] = 127
    assert sampler.prepare(native) is not None
    native[:300] = 127
    assert session.append(sampler.prepare(native))
    with pytest.raises(ValueError):
        sampler.prepare(native[1:])
    export = session.path / "reviewed.yaml"
    assert not export.exists()
    with pytest.raises(ValueError):
        session.update(0, [], approve=True)
    obj = dict(box=[2, 3, 40, 50], species="new", occluded=True)
    session.update(0, [obj], approve=True)
    session = ReviewSession.open(session.path, session.profile, size)
    assert len(session.frames) == 2
    assert load_frames([export])[1][0].objects == [obj]
    assert len(load_frames([export])[1]) == 1
    session.update(0, [obj])
    assert not export.exists()
    session.update(1, [], approve=True, empty=True)
    assert load_frames([export])[1][0].objects == []
    with pytest.raises(ValueError):
        ReviewSession.open(session.path, "other", size)
    with pytest.raises(ValueError):
        session.update(1, [dict(obj, box=[-1, 0, 1, 1])])
    (session.path / session.frames[0]["file"]).write_bytes(b"broken")
    with pytest.raises(ValueError):
        session.update(0, [obj], approve=True)


def test_reuse_requires_pixels_and_clear_reference():
    previous = np.zeros((100, 150, 3), np.uint8)
    image = previous.copy()
    previous[5:25, 10:40] = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    image[50:70, 60:90] = previous[5:25, 10:40]
    obj = dict(box=[10, 5, 40, 25], species="custom", occluded=False)
    found = reuse_boxes(previous, image, [obj], [], .95)
    assert found == [dict(obj, box=[60, 50, 90, 70])]
    assert not reuse_boxes(previous, image, [obj], found, .95)
    assert not reuse_boxes(previous, image, [dict(obj, occluded=True)], [], .95)
    assert not reuse_boxes(previous, previous*0, [obj], [], .95)


def test_live_sampling_requires_fresh_same_window(studio, native):
    dialog, calls = studio
    context.update_frame(native, {}, window_handle=5)
    dialog.begin()
    dialog.tick()
    assert dialog.pending is None and calls == [True]
    context.update_frame(native, {}, window_handle=5)
    dialog.tick()
    dialog.pending.result(timeout=3)
    dialog.tick()
    assert len(dialog.session.frames) == 1
    assert not dialog.session.frames[0]["approved"]
    dialog.next_sample = 0
    context.update_frame(native, {}, window_handle=7)
    dialog.tick()
    assert not dialog.timer.isActive() and calls == [True, False]


def test_stale_blocked_and_preview_ownership(studio):
    dialog, calls = studio
    context.is_running = True
    dialog.begin()
    assert not calls and not dialog.session
    context.is_running = False
    context.is_capturing = True
    dialog.begin()
    dialog.fresh -= 6
    dialog.tick()
    assert not dialog.timer.isActive() and context.is_capturing and not calls
    context.is_capturing = False
    dialog.begin()
    context.lie_detector_active = True
    dialog.tick()
    assert calls == [True, False]
    context.lie_detector_active = False
    dialog.begin()
    dialog.close()
    assert calls == [True, False, True, False]


def test_import_draw_resize_review_and_invalidate(studio, native, tmp_path):
    from src.gui.qt_compat import Qt, QtCore, QtGui
    dialog, calls = studio
    path = tmp_path / "game.png"
    cv2.imwrite(str(path), native)
    dialog.begin([path, path])
    finish(dialog)
    assert not calls and dialog.skipped == 1 and dialog.empty.isEnabled()
    assert not dialog.ok.isEnabled()
    canvas = dialog.canvas
    dialog.species.setCurrentText("local_monster")
    left = Qt.MouseButton.LeftButton
    def drag(a, b):
        for method, event_type, xy in [
            (canvas.mousePressEvent, QtCore.QEvent.Type.MouseButtonPress, a),
            (canvas.mouseMoveEvent, QtCore.QEvent.Type.MouseMove, b),
            (canvas.mouseReleaseEvent, QtCore.QEvent.Type.MouseButtonRelease, b)
        ]:
            pos = canvas.target().topLeft() + QtCore.QPointF(*xy)
            method(QtGui.QMouseEvent(event_type, pos, pos, left, left, Qt.KeyboardModifier.NoModifier))
    drag((30, 40), (110, 130))
    assert len(canvas.objects) == 1 and dialog.ok.isEnabled()
    old = canvas.objects[0]["box"].copy()
    drag((110, 130), (120, 150))
    assert canvas.objects[0]["box"][2] > old[2]
    dialog.undo.click()
    assert canvas.objects[0]["box"] == old
    canvas.select(0)
    dialog.occluded.click()
    dialog.ok.click()
    output = dialog.session.path / "reviewed.yaml"
    assert yaml.safe_load(output.read_text())["frames"][0]["objects"] == [
        dict(species="local_monster", box=old, occluded=True)]
    dialog.delete.click()
    assert not output.exists()
    dialog.empty.click()
    assert yaml.safe_load(output.read_text())["frames"][0]["objects"] == []


def test_blind_split_never_loads_external_proposals(studio, native, tmp_path, monkeypatch):
    dialog, _ = studio
    monkeypatch.setattr("src.gui.mob_studio.TemplateProbe", lambda *_: pytest.fail("blind"))
    path = tmp_path / "game.png"
    cv2.imwrite(str(path), native)
    dialog.split.setCurrentIndex(dialog.split.findData("test"))
    dialog.begin([path])
    finish(dialog)
    assert not dialog.canvas.objects and not dialog.reuse.isEnabled()
    assert dialog.session.split == "test"


def test_only_visible_part_of_proposal_enters_draft(native):
    settings = config.get("vision.detection.sample_studio")
    top = settings["area"][1]

    class Probe:
        @staticmethod
        def detect(image):
            return [dict(box=[1, top-2, 20, top+10], species="cropped")]

    _, _, objects = Sampler(native.shape[1::-1], settings, Probe()).prepare(native)
    assert objects == [dict(box=[1, top, 20, top+10], species="cropped", occluded=True)]


def test_local_change_survives_averaging_but_hud_and_noise_do_not(native):
    settings = config.get("vision.detection.sample_studio")
    sampler = Sampler(native.shape[1::-1], settings)
    assert sampler.prepare(native)
    left, top, _, bottom = settings["ignore_rects"][0]
    native[top:bottom, :left] = 1
    assert sampler.prepare(native) is None
    side = int((native.shape[0] * native.shape[1] * settings["min_change"] / 2) ** .5)
    native[top:top+side, :side] = 255
    assert sampler.prepare(native)
