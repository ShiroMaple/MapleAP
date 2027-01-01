"""Offline window and cutout regressions, without a game, capture or runtime library."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.i18n import i18n
from src.gui.qt_compat import QT_LIB, Qt, QtCore as C, QtWidgets as W
from src.gui.template_labels import text
from src.gui.template_manager import TemplateManagerWindow
from src.gui.template_pixels import best_match, cutout, encode_pose, read_pose, similarity, thumbnail
from src.gui.theme import MIN_UI_FONT_PX

if QT_LIB == "PyQt6":
    from PyQt6.QtTest import QTest
else:
    from PySide6.QtTest import QTest


class MemoryLibrary:
    def __init__(self, root):
        self.root = root
        self.rows = {"mscw": [], "classic_cn": []}
        self.calls = []

    def entries(self, profile):
        return deepcopy(self.rows[profile])

    def add_pose(self, profile, kind, asset_id, name, png, *, source="", status="candidate"):
        self.calls.append((profile, kind, asset_id, name, status, source))
        if asset_id == "bad":
            raise ValueError("Rejected ID")
        digest = sha256(png).hexdigest()
        path = self.root / f"{digest}.png"
        path.write_bytes(png)
        row = next((r for r in self.rows[profile] if (r["id"], r["kind"]) == (asset_id, kind)), None)
        if row is None:
            row = dict(kind=kind, id=asset_id, name=name, poses=[], status=status)
            self.rows[profile].append(row)
        if not any(p["sha256"] == digest for p in row["poses"]):
            row["poses"].append(dict(name=path.name, path=str(path), sha256=digest))
        return deepcopy(row)

    def set_status(self, profile, kind, asset_id, status, *, evidence=""):
        self.calls.append((profile, kind, asset_id, status, evidence))
        row = next(r for r in self.rows[profile] if (r["id"], r["kind"]) == (asset_id, kind))
        row["status"] = status


def _frame(x=20):
    frame = np.full((64, 96, 3), (160, 100, 70), np.uint8)
    frame[22:40, x:x+16] = (10, 80, 240)
    frame[25:32, x+7:x+13] = (0, 10, 20)
    return frame


@pytest.fixture
def manager(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    root = tmp_path / "build" / "v015" / "gui" / "mage" / "record_01"
    root.mkdir(parents=True)
    for name, x in (("2.png", 20), ("14.png", 60)):
        (root / name).write_bytes(cv2.imencode(".png", _frame(x))[1].tobytes())
    (root / "trial.json").write_text("{}")
    lib = MemoryLibrary(tmp_path)
    original = encode_pose(cutout(_frame(), "edge", 0))
    for kind, asset_id, state in (("monster", "snail", "verified"), ("monster", "frog", "disabled"),
                                  ("item", "drop", "excluded")):
        lib.add_pose("mscw", kind, asset_id, asset_id.title(), original, status=state)
    lib.calls.clear()
    win = TemplateManagerWindow("mscw", library=lib, source_roots=[tmp_path / "build"])
    win.show()
    qapp.processEvents()
    try:
        yield win
    finally:
        win.close()


def _choose(combo, value):
    i = combo.findData(value)
    assert i >= 0, value
    combo.setCurrentIndex(i)


@pytest.mark.parametrize("method", ["button", "escape", "shortcut"])
def test_close_modal_manager_from_search_leaves_parent_open(qapp, tmp_path, method):
    image = tmp_path / "frame.png"
    image.write_bytes(cv2.imencode(".png", _frame())[1].tobytes())
    parent = W.QMainWindow()
    parent.show()
    library = MemoryLibrary(tmp_path)
    w = TemplateManagerWindow("mscw", parent, library=library, source_roots=[image])
    w.setWindowModality(Qt.WindowModality.WindowModal)
    try:
        w.show()
        w.search.setFocus()
        qapp.processEvents()
        assert qapp.activeModalWidget() is w and w.source is not None
        assert w.close_button.isVisible() and not w.close_button.autoDefault()
        if method == "button":
            QTest.mouseClick(w.close_button, Qt.MouseButton.LeftButton)
        elif method == "escape":
            QTest.keyClick(w.search, Qt.Key.Key_Escape)
        else:
            # Qt maps ControlModifier to Command on macOS.
            QTest.keyClick(w.search, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
        qapp.processEvents()
        assert not w.isVisible() and w.source is None
        assert parent.isVisible() and qapp.activeModalWidget() is None
        assert not library.calls
    finally:
        w.close()
        parent.close()


@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
def test_hunger_template_native_capture_review_activate_and_clear(qapp, tmp_path, monkeypatch, language):
    from src.core.template_library import TemplateLibrary
    monkeypatch.setattr(i18n, "current_language", language)
    lib = TemplateLibrary(tmp_path / "release", user_root=tmp_path / "user")
    folder = tmp_path / "screenshots"
    folder.mkdir()
    for i, x in enumerate((20, 60)):
        (folder / f"{i}.png").write_bytes(cv2.imencode(".png", _frame(x))[1].tobytes())
    w = TemplateManagerWindow("classic_cn", library=lib, source_roots=[folder])
    try:
        w.resize(900, 620)
        w.show()
        qapp.processEvents()
        w.select_category("pet_hungry", profile="mscw")
        qapp.processEvents()
        assert w.width() == 900 and w.height() == 620
        assert w.profile == "mscw" and w.kind == "pet_hungry"
        assert w.pet_use.isVisible() and not w.pet_use.isEnabled()
        assert not w.method.isVisible() and not w.brush.isVisible()
        assert w.rect().contains(w.pet_use.mapTo(w, w.pet_use.rect().bottomRight()))
        w.name.setText("Pet")
        w.asset_id.setText("pet")
        w._select_crop(0, 0, 10, 10)
        assert not w.save.isEnabled() and text("pet_invalid") in w.notice.text()
        w._select_crop(20, 22, 16, 18)
        assert w.save.isEnabled() and w.draft.original is None
        w.next.click()
        w.draft_match.click()
        assert w.canvas.hit.rect().getRect() == (60, 22, 16, 18)
        w.save.click()
        assert not w.pet_use.isEnabled() and w.entry["status"] == "candidate"
        _choose(w.state, "verified")
        w.evidence.setText("Positive 2 / negative 3")
        w.apply_state.click()
        assert w.pet_use.isEnabled() and lib.active_pet_hunger("mscw") is None
        w.pet_use.click()
        png = lib.active_pet_hunger("mscw")
        assert np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED),
                              _frame()[22:40, 20:36])
        assert w.pet_use.text() == text("pet_clear")
        w.select_category("pet_hungry", profile="classic_cn")
        assert w.entry is None and w.draft.sprite is None and not w.pet_use.isEnabled()
        assert lib.active_pet_hunger("classic_cn") is None
        w.select_category("pet_hungry", profile="mscw")
        w.pet_use.click()
        assert lib.active_pet_hunger("mscw") is None
        w.select_category("monster")
        assert w.method.isVisible() and not w.pet_use.isVisible()
        with pytest.raises(ValueError):
            w.select_category("pet_hungry", profile="anything")
        assert w.kind == "monster" and w.profile == "mscw"
    finally:
        w.close()


def test_pick_box_edit_sample_another_frame_and_save(manager, qapp):
    w = manager
    assert w.sources.count() == 1 and w.position.maximum() == 2
    assert w.profile == "mscw" and w.kind == "monster"
    _choose(w.method, "edge")
    # Drag from bottom right to top left through the scaled viewport.
    canvas = w.canvas
    start, end = (canvas.mapFromScene(C.QPointF(*p)) for p in ((42, 45), (14, 18)))
    QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
    qapp.processEvents()
    assert np.count_nonzero(w.draft.sprite[..., 3]) == 16 * 18
    w.find.click()
    assert "100.0%" in w.info.text()
    QTest.mouseClick(w.draft, Qt.MouseButton.LeftButton, pos=w.draft.rect().center())
    assert np.count_nonzero(w.draft.sprite[..., 3]) < 16 * 18 and w.undo.isEnabled()
    w.undo.click()
    assert np.count_nonzero(w.draft.sprite[..., 3]) == 16 * 18
    w.next.click()
    assert w.frame_label.text().startswith("14.png") and not w.next.isEnabled()
    w.draft_match.click()
    assert canvas.hit.rect().getRect() == (60, 22, 16, 18)
    w.prev.click()
    w.pose_match.click()
    assert canvas.hit.rect().getRect() == (20, 22, 16, 18)
    w.position.setValue(2)
    w.name.setText("新怪")
    w.asset_id.setText("new_mob")
    w.save.click()
    call, = w.library.calls
    assert call[:5] == ("mscw", "monster", "new_mob", "新怪", "candidate")
    assert "record_01/2.png" in call[-1]  # provenance stays with the crop
    assert w.entry["id"] == "new_mob" and len(w.entry["poses"]) == 1
    saved = w.pose_preview.sprite
    assert saved.shape == (20, 18, 4) and saved[0, 0, 3] == 0 and saved[1, 1, 3] == 255
    w.save.click()
    assert text("conflict") in w.notice.text()
    w.append.click()
    w.save.click()
    assert text("duplicate") in w.notice.text()
    assert len(w.entry["poses"]) == 1


def test_filters_status_evidence_and_version_boundaries(manager):
    w = manager
    w.search.setText("fro")
    assert w.entry["id"] == "frog" and w.assets.count() == 1
    w.select_all.click()
    w.append.click()
    assert text("inactive") in w.notice.text() and not w.save.isEnabled()
    w.append.click()
    _choose(w.state, "verified")
    w.apply_state.click()
    assert not w.library.calls and w.evidence.isEnabled() and text("evidence") in w.notice.text()
    w.evidence.setText("replay #12")
    w.apply_state.click()
    assert w.library.calls == [("mscw", "monster", "frog", "verified", "replay #12")]
    w.search.clear()
    _choose(w.state_filter, "disabled")
    assert w.entry is None and not w.apply_state.isEnabled()
    _choose(w.state_filter, "all")
    _choose(w.categories, "item")
    assert w.entry["id"] == "drop" and w.draft.sprite is None
    _choose(w.versions, "classic_cn")
    assert w.entry is None and w.pose_preview.sprite is None
    _choose(w.method, "edge")
    w.select_all.click()
    w.name.setText("掉落")
    w.asset_id.setText("bad")
    w.save.click()
    assert "Rejected ID" in w.notice.text() and w.entry is None and w.save.isEnabled()
    w.asset_id.setText("stone")
    w.save.click()
    assert w.library.calls[-1][:5] == ("classic_cn", "item", "stone", "掉落", "candidate")
    _choose(w.versions, "mscw")
    assert w.entry["id"] == "drop" and len(w.visible_entries) == 1


def test_partial_damage_and_explicit_media_do_not_reuse_old_frame(manager, tmp_path, monkeypatch):
    w = manager
    invalid = tmp_path / "broken.png"
    invalid.write_bytes(b"not an image")
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *_: (str(invalid), ""))
    w._open_file()
    assert w.frame is None and not w.select_all.isEnabled() and not w.pose_match.isEnabled()
    assert "broken.png" in w.notice.text()
    w.sources.setCurrentIndex(1)
    assert w.frame is not None
    path = Path(w.entry["poses"][0]["path"])
    path.unlink()
    w.reload_library()
    assert w.pose_preview.sprite is None and not w.pose_match.isEnabled()
    assert str(path) in w.notice.text()


@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
def test_small_window_empty_library_fonts(qapp, tmp_path, monkeypatch, language):
    monkeypatch.setattr(i18n, "current_language", language)
    w = TemplateManagerWindow("classic_cn", library=MemoryLibrary(tmp_path), source_roots=[])
    try:
        w.resize(900, 620)
        w.show()
        qapp.processEvents()
        assert w.width() == 900 and w.height() == 620
        assert not w.save.isEnabled() and not w.pose_match.isEnabled() and not w.next.isEnabled()
        assert w.entry is None and w.sources.count() == 0
        for child in [w, *w.findChildren(W.QWidget)]:
            font = child.font()
            assert font.pixelSize() >= MIN_UI_FONT_PX or font.pointSizeF() >= 9
        assert w.close_button.text() == {"zh_CN": "关闭", "zh_TW": "關閉", "en_US": "Close"}[language]
        for child in (w.save, w.canvas, w.evidence, w.versions, w.assets, w.close_button):
            assert w.rect().contains(child.mapTo(w, child.rect().bottomRight()))
    finally:
        w.close()


def test_pixel_operations_use_declared_key_and_preserve_true_alpha(tmp_path):
    original = _frame()
    key = list(map(int, original[0, 0]))
    png = tmp_path / "姿态.png"
    png.write_bytes(cv2.imencode(".png", original)[1].tobytes())
    assert np.all(read_pose(str(png))[..., 3] == 255)
    sprite = read_pose(str(png), key)
    assert np.count_nonzero(sprite[..., 3]) == 16 * 18
    assert np.array_equal(cutout(sprite, "auto", 0), sprite)
    assert np.array_equal(cutout(original, "edge", 0), sprite)
    assert similarity(thumbnail(sprite), thumbnail(sprite)) == pytest.approx(1.0)
    score, rect = best_match(_frame(60)[:, ::-1], sprite)
    assert score == 1.0 and rect == (20, 22, 16, 18)
    with pytest.raises(ValueError):
        encode_pose(np.zeros((20, 30, 4), np.uint8))
    with pytest.raises(ValueError):
        best_match(original[:4], sprite)


def test_real_project_holdout_produces_nonempty_transparent_cutout():
    path = Path(__file__).parent / "fixtures/mob_detection/classic_blue_snail_holdout.png"
    sample = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    sprite = cutout(sample, "auto", 0)
    alpha = sprite[..., 3]
    assert 0 < np.count_nonzero(alpha) < alpha.size
    assert best_match(sample, sprite)[0] == pytest.approx(1)


def test_existing_grayscale_item_uses_luminance_in_colored_frame(tmp_path):
    frame = _frame()
    item = cv2.cvtColor(frame[22:40, 20:36], cv2.COLOR_BGR2GRAY)
    path = tmp_path / "gray-item.png"
    path.write_bytes(cv2.imencode(".png", item)[1].tobytes())
    pose = read_pose(str(path))
    assert pose.shape == (18, 16, 4)
    assert np.all(pose[..., 3] == 255)
    assert best_match(frame, pose) == (1.0, (20, 22, 16, 18))


def test_verified_append_warning_and_reopen(manager, qapp):
    w = manager
    w.append.click()
    assert text("recheck") in w.notice.text()
    assert w.asset_id.isReadOnly() and w.asset_id.text() == "snail"
    w.close()
    assert w.source is None
    w.show()
    qapp.processEvents()
    w.select_all.click()
    assert w.source is not None and w.save.isEnabled()
    w.save.click()
    assert w.library.calls[-1][:5] == ("mscw", "monster", "snail", "Snail", "candidate")


def test_saved_video_from_file_chooser_can_be_scrubbed(manager, tmp_path, monkeypatch):
    path = tmp_path / "two.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    assert writer.isOpened()
    try:
        for x in (20, 60):
            writer.write(_frame(x))
    finally:
        writer.release()
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    w = manager
    w._open_file()
    assert w.frame_label.text().startswith("#1") and w.position.maximum() == 2
    w.slider.setValue(2)
    assert w.frame_label.text().startswith("#2") and w.frame[25, 62, 2] > 150
    w._select_crop(55, 18, 26, 28)
    w.position.setValue(1)
    assert "two.avi/#2" in w.draft_label.toolTip() and w.frame[25, 62, 2] < 120


def test_library_damage_blocks_writes_until_repaired(manager, monkeypatch):
    w = manager
    w.select_all.click()
    w.name.setText("测试")
    w.asset_id.setText("safe_id")
    assert w.save.isEnabled()
    original = w.library.entries

    def broken(profile):
        raise OSError("Package PNG corrupted")

    monkeypatch.setattr(w.library, "entries", broken)
    w.save.click()  # package changed since last refresh
    assert not w.library.calls and not w.save.isEnabled()
    assert "corrupted" in w.notice.text() and not w.entries
    w.next.click()
    w.select_all.click()
    assert "corrupted" in w.notice.text() and not w.save.isEnabled()
    monkeypatch.setattr(w.library, "entries", original)
    w.reload_library()
    assert w.save.isEnabled() and not w.notice.text()
    w.save.click()
    assert w.entry["id"] == "safe_id"


def test_changed_entry_requires_new_review_before_status_override(manager):
    w = manager
    w.search.setText("frog")
    _choose(w.state, "verified")
    w.evidence.setText("reviewed previous pose")
    frog = w.library.rows["mscw"][1]
    frog["poses"][0]["sha256"] = "a" * 64
    w.apply_state.click()
    assert not w.library.calls and text("changed") in w.notice.text()
    assert not w.evidence.text() and w.entry["poses"][0]["sha256"] == "a" * 64
    _choose(w.state, "verified")
    w.evidence.setText("reviewed replacement")
    w.apply_state.click()
    assert w.library.calls == [("mscw", "monster", "frog", "verified", "reviewed replacement")]


def test_valid_empty_library_can_save_first_cutout(qapp, tmp_path):
    path = tmp_path / "source.png"
    path.write_bytes(cv2.imencode(".png", _frame())[1].tobytes())
    w = TemplateManagerWindow("mscw", library=MemoryLibrary(tmp_path), source_roots=[path])
    try:
        _choose(w.method, "edge")
        w.select_all.click()
        w.name.setText("First")
        w.asset_id.setText("first")
        assert not w.entries and w.save.isEnabled()
        w.save.click()
        assert w.entry["id"] == "first" and w.entry["status"] == "candidate"
    finally:
        w.close()
