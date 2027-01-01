"""Desktop maintenance wiring. No real process, hotkey, image capture or profile edits."""
from unittest.mock import Mock

import pytest

from src.core.patrol_performance import preset
from src.core.profile_archive import ArchiveError, ProfileArchive
from src.gui import patrol_tools
from src.gui.patrol_archive_dialog import ArchiveDialog
from src.gui.patrol_performance_dialog import PerformanceDialog
from src.gui.patrol_preferences import PatrolPreferences
from src.gui.patrol_transport import PatrolTransport
from src.gui.qt_compat import QtCore, QtWidgets as W
from tests.test_patrol_window import _make_window, _cleanup, env
from tools import patrol_worker


@pytest.mark.parametrize("selection", ("mscw_classic", "mscw_modern", "classic_cn"))
def test_check_applies_only_on_accept_and_never_starts_a_session(qapp, env, monkeypatch, selection):
    win, transport, preview = _make_window(env, selection)
    try:
        calls = []

        def present(dialog):
            assert not win.source
            calls.append(dialog.selected)
            dialog.selected = "low"
            return W.QDialog.DialogCode.Rejected if len(calls) == 1 else W.QDialog.DialogCode.Accepted

        monkeypatch.setattr(PerformanceDialog, "exec", present)
        assert transport.performance_preset == "balanced"
        win._menu_state()
        assert win.performance_action.isEnabled() and win.archive_action.isEnabled()
        win._toggle_preview()
        assert preview.running
        win.performance_action.trigger()
        assert transport.performance_preset == "balanced" and preview.running
        win.performance_action.trigger()
        assert transport.performance_preset == "low" and preview.running
        assert preview.started == 3 and preview.stopped == 2
        transport.busy = True
        win._menu_state()
        assert not win.performance_action.isEnabled() and not win.archive_action.isEnabled()
        win.open_performance()
        win.open_archive()
        assert not transport.starts and calls == ["balanced", "balanced"]
    finally:
        _cleanup(win, transport)


@pytest.mark.parametrize("changed", [True, False])
@pytest.mark.parametrize("selection", ["mscw_classic", "classic_cn"])
def test_migration_never_overwrites_restored_values_on_close(qapp, env, monkeypatch, changed, selection):
    win, transport, preview = _make_window(env, selection)
    monkeypatch.setattr(patrol_tools, "get_runtime_root", lambda: env)
    win.show()
    win._toggle_preview()
    prefs = win._prefs = Mock(spec=PatrolPreferences)
    prefs.flush.return_value = True

    def restore(dialog):
        assert not preview.running
        prefs.flush.assert_called_once()
        dialog.changed = changed
        return W.QDialog.DialogCode.Accepted

    monkeypatch.setattr(ArchiveDialog, "exec", restore)
    try:
        win.open_archive()
        assert not transport.starts
        assert win._closing == changed
        assert preview.running != changed
        assert prefs.flush.call_count == 1
        if changed:
            assert win._prefs is None
            prefs.detach_after_import.assert_called_once()
            # Both clients now write through the shared panel's preference owner.
            assert win.panel.preferences is None
            assert not win._remember and win.appearance.path is None
        else:
            assert win._prefs is prefs and win.isVisible()
            prefs.detach_after_import.assert_not_called()
    finally:
        win._prefs = None
        _cleanup(win, transport)


def test_unsaved_preferences_block_import(qapp, env, monkeypatch):
    win, transport, _ = _make_window(env)
    prefs = win._prefs = Mock(flush=Mock(return_value=False), last_warnings=["test"])
    alert = Mock()
    monkeypatch.setattr(W.QMessageBox, "warning", alert)
    monkeypatch.setattr(ArchiveDialog, "exec", lambda *_: pytest.fail("must preserve unsaved edits"))
    try:
        win.open_archive()
        alert.assert_called_once_with(win, win.archive_action.text(), "test")
        assert not win._closing and win._prefs is prefs
    finally:
        win._prefs = None
        _cleanup(win, transport)


@pytest.mark.parametrize("chosen,actual", [("low","low"), ("performance","performance"),
                                           ("balanced","balanced"), ("bad","balanced"), (None,"balanced")])
@pytest.mark.parametrize("disabled", [True, False])
def test_transport_applies_limits_only_to_child(qapp, monkeypatch, chosen, actual, disabled):
    """Capture QProcess options without spawning the executable."""
    monkeypatch.setenv("MAPLEAP_PERFORMANCE", "untrusted")
    if disabled:
        monkeypatch.setenv("MAPLEAP_EFFICIENCY", "0")
    else:
        monkeypatch.delenv("MAPLEAP_EFFICIENCY", raising=False)
    started = []

    class Dummy(QtCore.QProcess):
        def start(self, _program, options):
            started.append(options)

    transport = PatrolTransport()
    process = Dummy()
    transport.performance_preset = chosen
    transport.track_efficiency = True
    monkeypatch.setattr(transport, "_create_process", lambda: process)
    transport.start(["--check-loadout"])
    child = process.processEnvironment()
    assert started and child.value("MAPLEAP_PERFORMANCE") == actual
    assert child.value("MAPLEAP_EFFICIENCY") == ("0" if disabled else "1")
    assert QtCore.QProcessEnvironment.systemEnvironment().value("MAPLEAP_PERFORMANCE") == "untrusted"
    settings = preset(actual)
    monkeypatch.setenv("MAPLEAP_PERFORMANCE", child.value("MAPLEAP_PERFORMANCE"))
    assert patrol_worker._preview_options() == {
        "preview_max_edge": settings.preview_max_edge,
        "preview_interval": settings.preview_interval,
        "preview_quality": settings.preview_quality,
    }
    assert not any(key.endswith("_ms") or "health" in key for key in settings.__annotations__)


def test_appearance_is_optional_even_if_unreadable_on_both_sides(qapp, tmp_path, monkeypatch):
    from src.core import profile_archive as archive

    source, target = tmp_path / "source", tmp_path / "target"
    for root in (source, target):
        (root / "config").mkdir(parents=True)
        (root / archive._APPEARANCE).write_bytes(b'{"mode":"dark"}')
    (source / archive._PREFS).write_bytes(b'{"version":1}')
    full = tmp_path / "full.zip"
    ProfileArchive(source).export(full)
    dialog = ArchiveDialog(None, target)
    assert dialog._scope() == {}
    dialog.include_appearance.setChecked(False)
    scope = dialog._scope()
    assert scope == {"include_appearance": False}
    dialog.close()
    original = archive._checked

    def unreadable(path):
        if path.name == "appearance.json":
            raise PermissionError("locked")
        return original(path)

    monkeypatch.setattr(archive, "_checked", unreadable)
    store = ProfileArchive(target)
    with pytest.raises(ArchiveError):
        store.preview(source)
    partial = tmp_path / "partial.zip"
    assert ProfileArchive(source).export(partial, **scope)["files"] == 1
    for via in (source, full, partial):
        plan = store.preview(via, **scope)
        assert plan["new"] == [archive._PREFS]
        result = store.apply(via, token=plan["token"], **scope)
        assert result["written"] == 1
        assert store.restore()["removed"] == 1
        assert (target / archive._APPEARANCE).read_bytes() == b'{"mode":"dark"}'
    plan = store.preview(partial, **scope)
    with pytest.raises(ArchiveError):
        store.apply(partial, token=plan["token"])
