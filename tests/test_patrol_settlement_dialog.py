"""Offline statement edits against in-memory observations."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.gui import patrol_settlement_dialog as ui
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX, _ensure_offscreen_fonts


@pytest.fixture
def run(qapp, monkeypatch):
    _ensure_offscreen_fonts(qapp)
    monkeypatch.setattr(ui.i18n, "current_language", "zh_CN")
    host = W.QWidget()
    host.appearance = SimpleNamespace(theme=MAPLE)
    base = dict(meso=3300, meso_change=300, exp_gain=97, active_sec=1800,
                net_estimate=None, net_per_hour=None, quality={"meso_gaps": 0})

    def create(data=None, **kwargs):
        d = ui.SettlementDialog(host, base, data, **kwargs)
        d.show()
        qapp.processEvents()
        return d

    yield SimpleNamespace(create=create, host=host, base=base)
    for dialog in host.findChildren(ui.SettlementDialog):
        dialog.reject()
    host.deleteLater()
    qapp.processEvents()


def _paid(d, row):
    return d.table.cellWidget(row, 5).findChild(W.QCheckBox)


@pytest.mark.parametrize("theme", [MAPLE, MOON, JOURNAL, JOURNAL_NIGHT], ids=["maple", "moon", "pixel", "night"])
@pytest.mark.parametrize("language,title", [
    ("zh_CN", "本轮收益结算"), ("zh_TW", "本輪收益結算"), ("en_US", "Run settlement")])
def test_localized_theme_and_size(run, qapp, monkeypatch, theme, language, title):
    monkeypatch.setattr(ui.i18n, "current_language", language)
    run.host.appearance.theme = theme
    d = run.create(dict(meso_start=500, meso_end=630,
                        drops=[dict(name="Test", quantity=2, unit_price=4, in_wallet=True)]))
    assert d.windowTitle() == title and d.theme == theme
    assert d.mode.currentData() == "manual_range" and _paid(d, 0).isChecked()
    assert d.preview["net_estimate"] == 130 and d.save_button.isEnabled()
    assert d.minimumSizeHint().width() <= 850 and d.minimumSizeHint().height() <= 562
    assert d.table.horizontalScrollBar().maximum() == 0
    assert d.table.columnWidth(1) >= 100
    assert d.table.viewport().height() >= 3*d.table.rowHeight(0)
    for w in d.findChildren(W.QWidget):
        w.ensurePolished()
        font = w.font()
        if font.pixelSize() > 0:
            assert font.pixelSize() >= MIN_UI_FONT_PX
        else:
            assert font.pointSizeF() >= 9


def test_multiple_items_prices_and_wallet_switch(run):
    prior = deepcopy(run.base)
    d = run.create()
    assert d.preview == prior and d.value == {}
    d.add_cost_button.click()
    assert not d.save_button.isEnabled()
    cell = d.table.cellWidget
    cell(0, 1).setText("Potion")
    cell(0, 2).setText("10")
    cell(0, 3).setText("2")
    assert d.preview["net_estimate"] == 280
    d.add_drop_button.click()
    assert cell(1, 1).text() == "Potion"
    cell(0, 1).setText("Ore")
    cell(0, 2).setText("2")
    assert d.status.text() == ui.label("unpriced")
    assert d.save_button.isEnabled() and d.metrics["net_estimate"].text() == "—"
    _paid(d, 0).click()
    assert d.preview["net_estimate"] == 280 and ui.label("included") in d.status.text()
    cell(0, 3).setText("1,500")
    assert cell(0, 4).text() == "3,000"
    assert d.preview["drop_value"] == 3000 and d.preview["net_estimate"] == 280
    _paid(d, 0).click()
    _paid(d, 1).click()
    assert d.preview["net_estimate"] == 3300 and d.preview["net_per_hour"] == 6600
    d.mode.setCurrentIndex(1)
    d.start_input.setText("10,000")
    assert not d.save_button.isEnabled()
    d.end_input.setText("9,800")
    assert d.preview["meso_change"] == -200 and d.preview["net_estimate"] == 2800
    assert d.preview["exp_gain"] == prior["exp_gain"] and d.preview["active_sec"] == prior["active_sec"]
    d.save_button.click()
    assert d.result() == W.QDialog.DialogCode.Accepted and d.value["version"] == 1
    assert d.value["drops"] == [dict(name="Ore", quantity=2, unit_price=1500, in_wallet=False)]
    assert d.value["consumables"] == [dict(name="Potion", quantity=10, unit_price=2, in_wallet=True)]
    assert d.value["meso_start"] == 10000 and d.value["meso_end"] == 9800 and d.value["meso_change"] is None
    assert prior == run.base


def test_edit_clear_and_cancel_are_distinct(run):
    original = dict(meso_change=-150, consumables=[dict(name="Thing", quantity=4, unit_price=5)])
    d = run.create(original)
    assert d.mode.currentData() == "manual_change" and d.preview["net_estimate"] == -170
    d.table.cellWidget(0, 6).click()
    assert d.preview["net_estimate"] == -150 and d.table.rowCount() == 0
    d.change_input.setText("+1,000")
    assert d.preview["net_per_hour"] == 2000
    d.cancel_button.click()
    assert d.result() == W.QDialog.DialogCode.Rejected and d.value["meso_change"] == -150
    assert original["consumables"][0]["quantity"] == 4
    r = run.create(original)
    r.clear_button.click()
    assert r.mode.currentData() == "automatic" and r.preview == run.base
    assert r.value["meso_change"] == -150
    r.save_button.click()
    assert r.value == {} and r.result() == W.QDialog.DialogCode.Accepted


def test_damage_is_not_silently_replaced_and_entry_validation_is_strict(run):
    d = run.create({"version": 9})
    assert not d.save_button.isEnabled() and not d.mode.isEnabled()
    assert d.status.text() == ui.label("invalid")
    d.clear_button.click()
    assert d.mode.isEnabled()
    d.mode.setCurrentIndex(2)
    for invalid in ("", "-", "1.5", "1,2", "1,250,3", "1e3", "9"*17, "4"*120):
        d.change_input.setText(invalid)
        assert not d.save_button.isEnabled() and not d.preview
    d.change_input.setText("0")
    d.add_cost_button.click()
    d.table.cellWidget(0, 1).setText("Test")
    d.table.cellWidget(0, 2).setText("0")
    assert not d.save_button.isEnabled()
    d.table.cellWidget(0, 2).setText("2")
    d.table.cellWidget(0, 3).setText("-1")
    assert not d.save_button.isEnabled()
    d.table.cellWidget(0, 3).clear()
    assert d.save_button.isEnabled() and d.preview["net_estimate"] is None
    d.save_button.click()
    assert d.value["consumables"][0]["unit_price"] is None and d.value["meso_change"] == 0


def test_partial_wallet_needs_manual_change_to_complete(run):
    run.base["quality"]["meso_gaps"] = 1
    d = run.create(dict(drops=[dict(name="Test", quantity=2, unit_price=40)]))
    assert d.status.text() == ui.label("wallet_gap")
    assert d.preview["net_estimate"] is None
    d.mode.setCurrentIndex(2)
    d.change_input.setText("-230")
    assert d.preview["net_estimate"] == -150
    d.mode.setCurrentIndex(0)
    assert d.preview["net_estimate"] is None


def test_large_amounts_keep_exact_values_and_hourly_fractions(run, qapp):
    run.base["active_sec"] = 7200
    d = run.create({"meso_change": 1})
    assert d.metrics["net_per_hour"].text() == "+0.5"
    d.change_input.setText(str(2**53-1))
    qapp.processEvents()
    net = d.metrics["net_estimate"]
    exact = "+9,007,199,254,740,991"
    assert net.toolTip() == net.accessibleName() == exact
    assert net.text() == exact or "…" in net.text() or "..." in net.text()


@pytest.fixture
def png_picker(monkeypatch, tmp_path):
    from src.earnings import wallet
    from tests.test_wallet import _fixture, _legacy_profile, _save

    profile = _legacy_profile()
    paths, calls = [], []
    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr("src.core.paths.get_runtime_root", lambda: tmp_path / "runtime")
    monkeypatch.setattr(ui.config, "profile_data", lambda key: calls.append(key) or profile)

    def choose(parent, caption, folder, file_filter, **options):
        assert folder == "" and file_filter.startswith("PNG")
        assert options["options"] & W.QFileDialog.Option.DontResolveSymlinks
        return paths.pop(0), ""

    def enqueue(number):
        file = tmp_path / f"private-{number}.png"
        paths.append(str(_save(file, _fixture(profile, number))))
        return file

    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", choose)
    return SimpleNamespace(enqueue=enqueue, paths=paths, calls=calls, profile=profile)


@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
@pytest.mark.parametrize("theme", [MAPLE, MOON, JOURNAL, JOURNAL_NIGHT], ids=["maple", "moon", "pixel", "night"])
def test_png_entry_is_compact_localized_and_only_on_range(run, qapp, monkeypatch, png_picker, language, theme):
    monkeypatch.setattr(ui.i18n, "current_language", language)
    run.host.appearance.theme = theme
    d = run.create(dict(drops=[dict(name="Test", quantity=3)]), profile="mscw_classic")
    assert not d.png_buttons["start"].isVisible()
    d.mode.setCurrentIndex(1)
    qapp.processEvents()
    assert d.intro.text() == ui.label("png_hint")
    assert d.width() == 850 and d.height() == 562
    assert d.minimumSizeHint().width() <= 850 and d.minimumSizeHint().height() <= 562
    assert d.table.horizontalScrollBar().maximum() == 0
    assert d.table.viewport().height() >= 3*d.table.rowHeight(0)
    for key, field in (("start", d.start_input), ("end", d.end_input)):
        button = d.png_buttons[key]
        assert button.isVisible() and button.accessibleName() == button.toolTip() == ui.label("png_"+key)
        assert button.font().pixelSize() >= MIN_UI_FONT_PX
        assert field.width() >= field.fontMetrics().horizontalAdvance("9"*16)+24
        assert button.width() >= button.sizeHint().width()
    d.mode.setCurrentIndex(2)
    assert d.intro.text() == ui.label("intro") and not d.png_buttons["end"].isVisible()
    assert not png_picker.calls


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_local_png_read_is_draft_only_handles_zero_and_preserves_original_on_errors(
        run, png_picker, tmp_path, platform, monkeypatch):
    from src.earnings import wallet

    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform=platform))
    d = run.create(dict(meso_start=12, meso_end=123), profile="mscw")
    original = deepcopy(d.value)
    zero = png_picker.enqueue("0")
    d.png_buttons["start"].click()
    assert d.start_input.text() == "0" and d.end_input.text() == "123"
    assert d.value == original and d.intro.text() == ui.label("png_done", field=ui.label("start"))
    png_picker.enqueue("2,970")
    d.png_buttons["end"].click()
    assert d.end_input.text() == "2970" and d.preview["meso_change"] == 2970
    assert d.preview["exp_gain"] == 97 and d.preview["active_sec"] == 1800
    assert d.value == original and d.save_button.isEnabled()
    png_picker.enqueue("2,310")
    d.png_buttons["end"].click()
    assert ui.label("unknown_digit") in d.intro.text()
    assert d.end_input.text() == "2970" and d.preview["net_estimate"] == 2970
    png_picker.paths += ["", str(tmp_path / "private-unavailable.png")]
    d.png_buttons["start"].click()
    assert d.start_input.text() == "0"
    d.png_buttons["start"].click()
    assert ui.label("invalid_png") in d.intro.text() and "private" not in d.intro.text()
    assert d.start_input.text() == "0" and d.end_input.text() == "2970"
    assert png_picker.calls == ["mscw"] * 4
    png_picker.profile["keyboard_layout"] = "modern"
    png_picker.paths.append(str(zero))
    d.png_buttons["end"].click()
    assert ui.label("unsupported") in d.intro.text() and d.end_input.text() == "2970"
    assert not (tmp_path / "runtime").exists()
    d.cancel_button.click()
    assert d.value == original and d.result() == W.QDialog.DialogCode.Rejected


def test_png_import_unavailable_for_other_platforms_or_selections(run, monkeypatch, png_picker):
    from src.earnings import wallet

    for selection in ("unknown", None):
        d = run.create(dict(meso_start=100, meso_end=99), profile=selection)
        assert d.preview["meso_change"] == -1 and not d.png_buttons
        d._read_balance("end")
    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform="linux"))
    d = run.create(dict(meso_start=0, meso_end=99), profile="mscw_classic")
    assert d.preview["meso_change"] == 99 and not d.png_buttons
    d._read_balance("start")
    assert not png_picker.calls


def test_history_balance_import_saves_only_confirmed_numbers_to_this_run(
        run, qapp, png_picker, monkeypatch, tmp_path):
    import json

    from src.earnings.history import save_report
    from src.gui import patrol_efficiency_history as history

    monkeypatch.setattr(history, "run_task", lambda generation, run, done: done(generation, run(), ""))
    root = tmp_path / "reports"
    data = dict(schema=1, id="a"*32, profile="mscw_classic", mode="patrol", version="0.27.0",
                final=True, execute=False, started_at=500, offline=True, earnings=dict(run.base, elapsed_sec=1800))
    path = save_report(root, data)
    original = path.read_bytes()
    items = path.with_suffix(".items.json")
    window = history.HistoryDialog(None, "mscw_classic", root=root)
    png_picker.enqueue("2,970")
    png_picker.enqueue("2,709")

    def confirm(d):
        d.mode.setCurrentIndex(1)
        d.png_buttons["start"].click()
        d.png_buttons["end"].click()
        assert d.preview["net_estimate"] == -261 and d.preview["exp_gain"] == 97
        assert not items.exists() and not d.value
        d.save_button.click()
        return d.result()

    try:
        monkeypatch.setattr(ui.SettlementDialog, "exec", confirm)
        window.edit_selected()
        assert png_picker.calls == ["mscw_classic", "mscw_classic"]
        assert path.read_bytes() == original
        assert json.loads(items.read_bytes()) == dict(version=1, meso_start=2970, meso_end=2709, meso_change=None,
                                                     drops=[], consumables=[])
        assert window.panel.adjusted["net_estimate"] == -261 and window.panel.adjusted["exp_gain"] == 97
        assert not (tmp_path / "runtime").exists()
    finally:
        window.reject()
