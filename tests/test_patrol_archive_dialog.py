"""Offscreen checks against isolated synthetic profile trees only."""
from __future__ import annotations

import json
from threading import Event
import time
from types import SimpleNamespace

import pytest

from src.gui import patrol_archive_dialog as ui
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX, _ensure_offscreen_fonts
from tests.test_profile_archive import report_files, wallet_file


def _config(root, name, **values):
    path = root / "config" / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values), encoding="utf8")
    return path


def _settle(qapp, dialog):
    deadline = time.monotonic() + 6
    while dialog._job and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    qapp.processEvents()
    assert dialog._job is None


@pytest.fixture
def archive(qapp, tmp_path, monkeypatch):
    _ensure_offscreen_fonts(qapp)
    monkeypatch.setattr(ui.i18n, "current_language", "zh_CN")
    notes = []
    monkeypatch.setattr(W.QMessageBox, "information", lambda *args: notes.append(args[-1]))
    parent = W.QWidget()
    parent.appearance = SimpleNamespace(theme=MAPLE)
    live = tmp_path / "live"
    old = tmp_path / "old"

    def create():
        dialog = ui.ArchiveDialog(parent, live)
        dialog.show()
        qapp.processEvents()
        return dialog

    yield SimpleNamespace(create=create, parent=parent, live=live, old=old, notes=notes)
    for dialog in parent.findChildren(ui.ArchiveDialog):
        _settle(qapp, dialog)
        dialog.reject()
    parent.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("language,title", [
    ("zh_CN", "角色档案与迁移"), ("zh_TW", "角色檔案與移轉"), ("en_US", "Character profiles and backups")])
@pytest.mark.parametrize("theme", [MAPLE, MOON, JOURNAL, JOURNAL_NIGHT], ids=["maple", "moon", "pixel", "night"])
def test_theme_and_language(archive, monkeypatch, language, title, theme):
    monkeypatch.setattr(ui.i18n, "current_language", language)
    archive.parent.appearance.theme = theme
    dialog = archive.create()
    assert dialog.windowTitle() == title
    assert dialog.theme == theme and not dialog.windowIcon().isNull()
    assert not dialog.apply_button.isEnabled() and not dialog.restore_button.isEnabled()
    assert not archive.live.exists()
    assert dialog.minimumSizeHint().width() <= 800
    assert dialog.minimumSizeHint().height() <= 560
    for w in dialog.findChildren(W.QWidget):
        w.ensurePolished()
        font = w.font()
        if font.pixelSize() > 0:
            assert font.pixelSize() >= MIN_UI_FONT_PX
        else:
            assert font.pointSizeF() >= 9


def test_preview_conflicts_then_restore(qapp, archive, monkeypatch):
    dst = _config(archive.live, "appearance", mode="light")
    src = _config(archive.old, "appearance", mode="dark")
    addition = _config(archive.old, "classic_preferences", version=1, hp_pct=55)
    destination = archive.live / "config" / addition.name
    monkeypatch.setattr(W.QFileDialog, "getExistingDirectory", lambda *a, **kw: str(archive.old))
    d = archive.create()
    d.folder_button.click()
    _settle(qapp, d)
    assert d.plan["kind"] == "directory" and d.table.rowCount() == 2
    assert d.table.item(0, 0).text() == ui.label("conflicts")
    assert d.table.item(0, 2).text() == "config/appearance.json"
    assert d.table.item(1, 0).text() == ui.label("new")
    assert d.apply_button.text() == ui.label("apply", n=1)
    assert d.overwrite.isVisible() and not d.overwrite.isChecked()
    assert not d.changed and not destination.exists()
    d.overwrite.click()
    assert d.table.item(0, 0).text() == ui.label("replace")
    assert d.apply_button.text() == ui.label("apply", n=2)
    assert dst.read_bytes() != src.read_bytes()
    d.apply_button.click()
    _settle(qapp, d)
    assert d.changed and not d.isVisible()
    assert d.result() == W.QDialog.DialogCode.Accepted
    assert archive.notes == [ui.label("done", n=2, removed=0)]
    assert dst.read_bytes() == src.read_bytes() and destination.read_bytes() == addition.read_bytes()
    r = archive.create()
    assert r.restore_button.isEnabled()
    r.restore_button.click()
    _settle(qapp, r)
    assert r.plan["kind"] == "rollback"
    assert r.table.item(0, 0).text() == ui.label("rollback")
    assert r.table.item(1, 0).text() == ui.label("remove")
    assert not r.overwrite.isVisible() and r.apply_button.text() == ui.label("restore", n=2)
    assert destination.exists()
    r.apply_button.click()
    _settle(qapp, r)
    assert r.changed and not r.isVisible() and archive.notes[-1] == ui.label("done", n=1, removed=1)
    assert json.loads(dst.read_bytes())["mode"] == "light" and not destination.exists()


def test_export_and_no_implicit_overwrite(qapp, archive, monkeypatch, tmp_path):
    path = tmp_path / "backup.zip"
    _config(archive.live, "appearance", mode="light")
    d = archive.create()
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *a, **kw: (str(path.with_suffix("")), ""))
    d.export_button.click()
    _settle(qapp, d)
    assert d.status.text() == ui.label("saved", n=1)
    original = path.read_bytes()
    local = _config(archive.live, "appearance", mode="dark")
    d.export_button.click()
    _settle(qapp, d)
    assert path.read_bytes() == original
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(path), ""))
    d.zip_button.click()
    _settle(qapp, d)
    assert d.plan["kind"] == "archive"
    assert not d.apply_button.isEnabled() and not d.changed
    d.overwrite.click()
    assert d.apply_button.isEnabled()
    d.close_button.click()
    assert json.loads(local.read_bytes())["mode"] == "dark"
    assert not d.changed and not archive.notes and d.store.latest_backup() is None


def test_drift_or_invalid_zip_clears_review(qapp, archive, monkeypatch, tmp_path):
    monkeypatch.setattr(ui.i18n, "current_language", "en_US")
    _config(archive.old, "appearance", mode="light")
    d = archive.create()
    d.preview(archive.old)
    _settle(qapp, d)
    _config(archive.old, "appearance", mode="dark")
    d.apply_button.click()
    _settle(qapp, d)
    assert not d.apply_button.isEnabled() and d.plan is None and d.table.rowCount() == 0
    assert d.status.text() == ui.label("changed")
    assert not d.changed and not archive.live.exists()
    d.preview(archive.old)
    _settle(qapp, d)
    assert d.apply_button.isEnabled()
    bad = tmp_path / "wrong.zip"
    bad.write_bytes(b"unrelated file")
    d.preview(bad)
    _settle(qapp, d)
    assert not d.apply_button.isEnabled() and d.plan is None and not d.changed
    assert d.status.text() == ui.label("error") and not archive.notes


def test_busy_worker_blocks_reentry_and_close(qapp, archive, monkeypatch):
    _config(archive.old, "appearance", mode="light")
    d = archive.create()
    operation = d.store.preview
    release = Event()

    def wait(path):
        release.wait(2)
        return operation(path)

    monkeypatch.setattr(d.store, "preview", wait)
    d.preview(archive.old)
    try:
        assert not d.folder_button.isEnabled() and not d.export_button.isEnabled()
        d.preview(archive.live)
        d.reject()
        d.close()
        assert d.source == archive.old and d.isVisible() and d._job == "preview"
    finally:
        release.set()
    _settle(qapp, d)
    assert d.apply_button.isEnabled()
    d.reject()
    assert not d.isVisible() and not d.changed and not archive.live.exists()


def test_partial_failure_prevents_stale_host_writes(qapp, archive, monkeypatch):
    _config(archive.old, "appearance", mode="dark")
    d = archive.create()
    d.preview(archive.old)
    _settle(qapp, d)

    def partial(*args, **kwargs):
        raise ui.ArchiveError("partial", reason="failed", changed=True)

    monkeypatch.setattr(d.store, "apply", partial)
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *args: archive.notes.append(args[-1]))
    d.apply_button.click()
    _settle(qapp, d)
    assert archive.notes == [ui.label("failed")]
    assert d.changed and not d.isVisible()


@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
def test_optional_scope_repreviews_with_privacy_and_resets_overwrite(
        qapp, archive, monkeypatch, wallet_file, language):
    monkeypatch.setattr(ui.i18n, "current_language", language)
    _config(archive.live, "appearance", mode="dark")
    _config(archive.old, "appearance", mode="light")
    wallet_file(archive.old)
    report_files(archive.old)
    d = archive.create()
    assert not d.include_wallet.isChecked() and not d.include_history.isChecked()
    d.preview(archive.old)
    _settle(qapp, d)
    assert d.table.rowCount() == 1 and not d.history_note.isVisible()
    d.overwrite.click()
    assert d.apply_button.isEnabled()
    d.include_wallet.click()
    _settle(qapp, d)
    assert not d.overwrite.isChecked() and d.plan["wallet"] and d.table.rowCount() == 2
    d.include_history.click()
    _settle(qapp, d)
    assert d.history_note.isVisible() and "500" in d.history_note.text()
    assert d.table.rowCount() == 4 and d.plan["reports"] == 1
    assert d.apply_button.text() == ui.label("apply", n=3)
    assert d.minimumSizeHint().width() <= 800 and d.minimumSizeHint().height() <= 580
    assert d.table.viewport().height() >= 3 * d.table.rowHeight(0)
    assert {d.table.item(i, 1).text() for i in range(4)} == {
        ui.label("digits"), ui.label("report"), ui.label("settlement"), ui.label("settings")}
    d.apply_button.click()
    _settle(qapp, d)
    assert d.changed and (archive.live/"config"/"wallet"/"mscw_classic.json").is_file()
    assert len(list((archive.live/"build"/"efficiency").rglob("*.json"))) == 2
    assert json.loads((archive.live/"config"/"appearance.json").read_bytes())["mode"] == "dark"
    undo = archive.create()
    undo.restore_button.click()
    _settle(qapp, undo)
    assert not undo.include_history.isChecked() and not undo.include_wallet.isChecked()
    assert undo.apply_button.text() == ui.label("restore", n=3)
    assert undo.status.text() == ui.label("undo_hint")


def test_protected_history_shown_even_with_overwrite_checked(archive, qapp):
    _config(archive.live, "appearance", mode="dark")
    _config(archive.old, "appearance", mode="light")
    report_files(archive.old, exp=50)
    existing, _ = report_files(archive.live, exp=40)
    original = existing.read_bytes()
    d = archive.create()
    d.include_history.click()
    d.preview(archive.old)
    _settle(qapp, d)
    assert len(d.plan["protected"]) == 2
    assert d.table.item(1, 0).text() == d.table.item(2, 0).text() == ui.label("protected")
    assert not d.apply_button.isEnabled()
    d.overwrite.click()
    assert ui.label("protected_note", n=2) in d.status.text()
    assert d.apply_button.text() == ui.label("apply", n=1)
    d.apply_button.click()
    _settle(qapp, d)
    assert d.changed and existing.read_bytes() == original


def test_export_history_is_opt_in_and_zip_import_rechecks_scope(archive, qapp, monkeypatch, tmp_path):
    report_files(archive.live)
    backup = tmp_path/"history.zip"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args, **kw: (str(backup), ""))
    d = archive.create()
    d.include_history.click()
    d.export_button.click()
    _settle(qapp, d)
    assert backup.exists() and not d.changed
    d.include_history.click()
    d.preview(backup)
    _settle(qapp, d)
    assert d.plan is None and not d.apply_button.isEnabled()
    d.include_history.click()
    _settle(qapp, d)
    assert d.plan["reports"] == 1 and len(d.plan["unchanged"]) == 2
