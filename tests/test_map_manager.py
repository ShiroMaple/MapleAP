"""Modeless local map management, with synthetic maps and no capture or input."""
from __future__ import annotations

import numpy as np
import pytest

from src.core.i18n import i18n
from src.gui.map_manager import MapManagerDialog
from src.gui.patrol_theme import MAPLE, MOON, JOURNAL, JOURNAL_NIGHT
from src.gui.qt_compat import QtCore, QtGui, QtWidgets as W
from src.gui.theme import _ensure_offscreen_fonts

FIRST = "f531574a" * 8
SECOND = "9a741c53" * 8


class _Survey:
    enabled = True

    def __init__(self):
        self.calls = []
        self.previews = []
        self.state = dict(map_id=FIRST, reason="ok", world_xy=[30, 20])
        self.data = {}
        for key, alias, paused in [(FIRST, "浅水通道", False), (SECOND, "Forbidden Entrance", True)]:
            title = np.full((26, 105, 3), [190, 173, 95], np.uint8)
            title[5:10, 12:90] = [240, 225, 146]
            title[16:20, 12:65] = [249, 243, 232]
            self.data[key] = dict(map_id=key, alias=alias, paused=paused, can_restore=False,
                                  updated_at=1700000000., width=180, height=90, coverage=.625, title=title)
        self.terrain = np.zeros((90, 180, 4), np.uint8)
        self.terrain[10:80, 8:175] = [48, 77, 34, 255]
        self.terrain[40:80, 140:175] = 0
        self.terrain[27:29, 15:80] = [35, 169, 114, 255]
        self.terrain[67:69, 50:112] = [35, 169, 114, 255]

    def maps(self):
        return [row.copy() for row in self.data.values()]

    def status(self):
        return self.state.copy()

    def preview(self, key):
        self.previews.append(key)
        if not self.data[key]["width"]:
            return None
        return dict(image=self.terrain, origin=[-50, -20], offset=[0, 0],
                    size=[70, 50], world_xy=[0, 0])

    def set_alias(self, key, alias):
        self.calls.append(("alias", key, alias))
        self.data[key]["alias"] = alias

    def set_enabled(self, value):
        self.calls.append(("enabled", value))
        self.enabled = value

    def set_paused(self, key, value):
        self.calls.append(("paused", key, value))
        self.data[key]["paused"] = value

    def rebuild(self, key):
        self.calls.append(("rebuild", key))
        self.data[key].update(can_restore=True, width=0, height=0, coverage=0., updated_at=0.)

    def restore(self, key):
        self.calls.append(("restore", key))
        self.data[key].update(can_restore=False, width=180, height=90, coverage=.625, updated_at=1700000000.)


@pytest.fixture
def dialog(qapp, monkeypatch):
    _ensure_offscreen_fonts(qapp)
    monkeypatch.setattr(i18n, "current_language", "en_US")
    window = MapManagerDialog(None, _Survey(), MAPLE)
    window.show()
    qapp.processEvents()
    yield window
    window.hide()
    window.deleteLater()
    qapp.processEvents()


def test_position_origin_and_cached_preview(dialog, qapp):
    d = dialog
    s = d.service
    assert d.isVisible() and not d.isModal() and d.maps.count() == 2
    assert not d.maps.item(0).icon().isNull()
    assert d.short_id.text() == FIRST[:8]
    assert "62.5% of canvas" in d.stats.text()
    assert d.canvas.viewport_rect == QtCore.QRectF(50, 20, 70, 50)
    assert d.canvas.player == [30, 20]
    s.state["world_xy"] = [42, 24]
    d._tick()
    assert d.canvas.player == [42, 24]
    assert s.previews == [FIRST]
    d.zoom_in.click()
    d.position.click()
    assert d.canvas.zoom == 2 and not d.canvas.show_player and d.canvas.show_window
    d.viewport.click()
    assert not d.canvas.show_window
    d.fit.click()
    assert d.canvas.zoom == 1
    s.data[FIRST]["updated_at"] += 1
    d._tick()
    assert s.previews == [FIRST, FIRST]
    s.state.update(reason="uncertain")
    d._tick()
    assert d.canvas.player is None
    d.maps.setCurrentRow(1)
    assert d.canvas.player is None and d.short_id.text() == SECOND[:8]
    d.hide()
    assert not d._timer.isActive()


def test_alias_draft_survives_live_refresh_reorder_and_switch(dialog):
    d = dialog
    s = d.service
    d.alias.selectAll()
    d.alias.insert("Forest <b>camp</b>")
    d.alias.setCursorPosition(2)
    s.data = dict(reversed(list(s.data.items())))
    s.data[FIRST]["updated_at"] += 1
    d._tick()
    assert d.maps.currentRow() == 1 and d.alias.cursorPosition() == 2
    assert d.save.isEnabled()
    d.maps.setCurrentRow(0)
    assert d.alias.text() == "Forbidden Entrance"
    d.maps.setCurrentRow(1)
    assert d.alias.text() == "Forest <b>camp</b>"
    d.save.click()
    assert s.calls == [("alias", FIRST, "Forest <b>camp</b>")]
    assert not d.save.isEnabled()
    d.alias.selectAll()
    d.alias.insert("x" * 100)
    assert len(d.alias.text()) == 40
    d.reject()
    assert d.confirmation.isVisible()
    d.cancel.click()
    assert d.isVisible()
    d.reject()
    d.confirm.click()
    assert not d.isVisible() and len(s.calls) == 1


def test_auto_name_refresh_while_idle_preserves_selection_zoom_and_draft(dialog):
    d, s = dialog, dialog.service
    s.enabled = False
    s.state = {"reason": "off"}
    s.data[FIRST].update(alias="", auto_name="", naming=True)
    d.refresh()
    assert "Reading map name" in d.map_name.text()
    d.zoom_in.click()
    count = len(s.previews)
    d.alias.insert("Camp")
    d.alias.setCursorPosition(2)
    s.data[FIRST].update(auto_name="Shallow Passage · Forgotten Hollow", naming=False)
    s.name_revision = 1
    d._tick()
    assert d.map_name.text() == "Shallow Passage · Forgotten Hollow"
    assert d.maps.currentItem().text().splitlines() == ["Forgotten Hollow", "Shallow Passage"]
    assert d.alias.text() == "Camp" and d.alias.cursorPosition() == 2
    assert d.canvas.zoom == 2 and len(s.previews) == count
    d.save.click()
    assert d.maps.currentItem().text().splitlines() == ["Camp", "Forgotten Hollow"]
    assert d.map_name.text() == "Shallow Passage · Forgotten Hollow"
    d.alias.selectAll()
    d.alias.backspace()
    d.save.click()
    assert d.maps.currentItem().text().startswith("Forgotten Hollow")
    assert s.calls == [("alias", FIRST, "Camp"), ("alias", FIRST, "")]
    # Users may already have typed the name printed on the minimap in a previous version.
    s.data[FIRST]["alias"] = "Forgotten Hollow"
    d.refresh()
    assert d.maps.currentItem().text().splitlines() == ["Forgotten Hollow", "Shallow Passage"]


def test_global_and_map_toggles_and_confirm_selection(dialog):
    d = dialog
    s = d.service
    d.auto_collect.click()
    assert s.calls == [("enabled", False)]
    assert d.canvas.player is None
    count = len(s.previews)
    d._tick()
    assert len(s.previews) == count
    d.auto_collect.click()
    d.pause.click()
    assert d.confirmation.isVisible() and len(s.calls) == 2
    d.reject()
    assert not d.confirmation.isVisible() and d.isVisible()
    d.pause.click()
    d.confirm.click()
    assert s.calls[-1] == ("paused", FIRST, True)
    assert d.canvas.player is None
    d.pause.click()
    assert s.calls[-1] == ("paused", FIRST, False)
    d.rebuild.click()
    d.maps.setCurrentRow(1)
    d.confirm.click()
    assert not d.confirmation.isVisible() and len(s.calls) == 4


def test_rebuild_waits_for_frame_and_can_restore_paused_map(dialog):
    d = dialog
    d.maps.setCurrentRow(1)
    d.rebuild.click()
    assert not d.service.calls
    assert "previous version" in d.prompt.text() and SECOND[:8] in d.prompt.text()
    d.confirm.click()
    assert d.service.calls == [("rebuild", SECOND)]
    assert d.canvas.image.isNull() and not d.export.isEnabled() and not d.stats.text()
    assert not d.rebuild.isEnabled()
    assert d.canvas.empty_key == "held"
    assert d.restore.isVisible() and d.pause.text() == "Resume map"
    d.restore.click()
    d.confirm.click()
    assert d.service.calls[-1] == ("restore", SECOND)
    assert d.export.isEnabled() and not d.restore.isVisible() and d.service.data[SECOND]["paused"]


def test_export_native_alpha_without_markers(dialog, monkeypatch, tmp_path):
    path = tmp_path / "洞穴.png"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *_: (str(path), "PNG"))
    dialog.zoom_in.click()
    dialog.export.click()
    image = QtGui.QImage(str(path))
    assert image.size() == QtCore.QSize(180, 90)
    assert image.pixelColor(0, 0).alpha() == 0
    for x, y in ((50, 20), (80, 40)):
        assert image.pixelColor(x, y).getRgb() == (34, 77, 48, 255)


def test_export_wont_replace_an_unconfirmed_suffixed_file(dialog, monkeypatch, tmp_path):
    target = tmp_path / "existing.png"
    target.write_bytes(b"original")
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *_: (str(target.with_suffix("")), "PNG"))
    dialog.export.click()
    assert target.read_bytes() == b"original"
    assert "already exists" in dialog.note.text()


def test_empty_library_and_errors(dialog, monkeypatch):
    d = dialog
    s = d.service

    def unavailable(*args):
        raise OSError("busy")

    monkeypatch.setattr(s, "set_alias", unavailable)
    d.alias.insert("a")
    d.save.click()
    assert d.save.isEnabled() and "Could not save" in d.note.text()
    monkeypatch.setattr(s, "preview", unavailable)
    d.refresh()
    assert d.canvas.image.isNull() and not d.export.isEnabled()
    s.data.clear()
    s.state.clear()
    d.refresh()
    assert not d.maps.count() and not d.alias.isEnabled() and not d.rebuild.isEnabled()
    assert not d.stats.text() and not d.export.isEnabled()


def test_unchanged_revision_only_updates_overlays(dialog, monkeypatch):
    d, service = dialog, dialog.service
    service.state.update(offset=[4, 9], revision=2)
    d.refresh()
    service.state.update(offset=[9, 10], world_xy=[14, 15])

    def unexpected_read(*args):
        pytest.fail("Unchanged map should not hit the archive")

    monkeypatch.setattr(service, "maps", unexpected_read)
    monkeypatch.setattr(service, "preview", unexpected_read)
    d._tick()
    assert d.canvas.player == [14, 15]
    assert d.canvas.viewport_rect == QtCore.QRectF(59, 30, 70, 50)


def test_new_archive_revision_cannot_reuse_older_location(dialog, monkeypatch):
    d, service = dialog, dialog.service
    service.state.update(revision=2, world_xy=[10, 12], offset=[0, 0])
    snapshot = service.preview(FIRST)
    snapshot.update(world_xy=None, offset=None)
    monkeypatch.setattr(service, "preview", lambda key: snapshot)
    d.refresh()
    assert not d.canvas.image.isNull()
    assert d.canvas.player is None and d.canvas.viewport_rect is None


def test_offline_archive_roundtrip(qapp, tmp_path):
    from src.core.config import config
    from src.core.map_survey import MapSurvey
    from src.vision.map_observation import MapObservation

    profile = config.profile_data("mscw_classic")
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    image = np.random.default_rng(13).integers(0, 255, (72, 144, 3), np.uint8)
    mask = np.zeros(image.shape[:2], bool)
    mask[29:32, 19:22] = True
    sample = MapObservation(FIRST, image, mask, (20, 30), image[:20, :80])
    assert service._collect(sample, service._generation)["reason"] == "ok"
    d = MapManagerDialog(None, service, MOON)
    try:
        d.show()
        qapp.processEvents()
        assert not d.maps.item(0).icon().isNull()
        assert d.canvas.image.pixelColor(20, 30).alpha() == 0
        assert d.canvas.image.pixelColor(10, 10).getRgb()[:3] == tuple(image[10, 10, ::-1])
        d.alias.insert("石桥入口")
        d.save.click()
        d.rebuild.click()
        d.confirm.click()
        assert d.restore.isVisible() and service.preview(FIRST) is None
        d.restore.click()
        d.confirm.click()
        assert d.canvas.image.size() == QtCore.QSize(144, 72)
        assert service.maps()[0]["alias"] == "石桥入口"
    finally:
        d.hide()
        d.deleteLater()
        service.close()


@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
@pytest.mark.parametrize("theme", [MAPLE, MOON, JOURNAL, JOURNAL_NIGHT])
def test_language_theme_minimum_layout(dialog, qapp, monkeypatch, language, theme):
    d = dialog
    monkeypatch.setattr(i18n, "current_language", language)
    d.apply_theme(theme)
    d.retranslate_ui()
    d.service.data[FIRST].update(paused=True, can_restore=True, alias="测试" * 20)
    d.refresh()
    d.resize(800, 490)
    qapp.processEvents()
    assert d.windowTitle() == {"en_US": "Local maps", "zh_CN": "本地地图", "zh_TW": "本機地圖"}[language]
    for widget in (d.alias, d.pause, d.position, d.viewport, d.rebuild, d.export, d.restore):
        assert widget.isVisibleTo(d)
        assert widget.font().pixelSize() >= 12
        assert d.rect().contains(widget.mapTo(d, widget.rect().bottomRight()))
        assert widget.width() >= widget.minimumSizeHint().width()
    assert d.width() == 800 and d.height() == 490
    d.rebuild.click()
    qapp.processEvents()
    assert d.prompt.height() >= d.prompt.heightForWidth(d.prompt.width())
    assert d.canvas.height() >= 160
