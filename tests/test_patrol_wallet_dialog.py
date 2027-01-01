"""Offscreen wallet calibration. The picker and all data are test-local."""
from types import SimpleNamespace

import pytest

from src.core.i18n import i18n
from src.earnings.wallet import load_wallet
from src.gui import patrol_wallet_dialog as view
from src.gui.patrol_theme import JOURNAL, JOURNAL_NIGHT, MAPLE, MOON
from src.gui.qt_compat import QtWidgets as W
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from tests.test_wallet import _fixture, _save, profile


@pytest.fixture
def dialog(qapp, monkeypatch, profile, tmp_path):
    apply_dark_theme(qapp)
    choices = []
    windows = []

    def pick(*args, **kwargs):
        return str(choices.pop(0)), "PNG"

    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", pick)

    def build(language="zh_CN", theme=MAPLE, source=profile):
        monkeypatch.setattr(i18n, "current_language", language)
        host = W.QWidget()
        host.appearance = SimpleNamespace(theme=theme)
        win = view.WalletCalibrationDialog(source, parent=host, root=tmp_path / "wallet")
        windows.append((host, win))
        win.show()
        qapp.processEvents()
        return win, choices

    yield build
    for host, win in windows:
        win.close()
        host.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("language,theme,title", [
    ("zh_CN", MAPLE, "金币数字校准"), ("zh_TW", MOON, "金幣數字校準"),
    ("en_US", JOURNAL, "Wallet calibration"), ("zh_CN", JOURNAL_NIGHT, "金币数字校准"),
])
def test_dialog_languages_skins_and_fonts(dialog, language, theme, title, tmp_path):
    win, _ = dialog(language, theme)
    assert win.windowTitle() == title
    assert win.choose.isEnabled() and not win.save.isEnabled() and not win.reset.isEnabled()
    assert not win.amount.isEnabled() and not win.confirm.isEnabled()
    assert {c.text() for c in win.chips if c.property("state") == "builtins"} == set("0279")
    assert all(c.toolTip() == view.label(c.property("state")) for c in win.chips)
    for widget in [win, *win.findChildren(W.QWidget)]:
        font = widget.font()
        if font.pixelSize() > 0:
            assert font.pixelSize() >= MIN_UI_FONT_PX
        else:
            assert font.pointSizeF() >= MIN_UI_FONT_PX * .75
        if isinstance(widget, (W.QPushButton, W.QCheckBox)):
            assert widget.fontMetrics().horizontalAdvance(widget.text()) <= widget.width() + 1
    assert not (tmp_path / "wallet").exists()


def test_explicit_confirmation_and_reset(dialog, profile, tmp_path, qapp):
    win, choices = dialog()
    root = tmp_path / "wallet"
    image = _save(tmp_path / "original.png", _fixture(profile, "2,310"))
    raw = image.read_bytes()
    choices.append(image)
    win.choose.click()
    qapp.processEvents()
    assert win.amount.isEnabled() and not win.preview.pixmap().isNull()
    assert win.preview.pixmap().width() <= win.preview.width()
    assert win.preview.pixmap().height() <= win.preview.height()
    win.amount.setText("2,310")
    assert win.confirm.isEnabled() and not win.save.isEnabled()
    win.confirm.setChecked(True)
    assert win.save.isEnabled()
    win.amount.setText("2310")
    assert win.confirm.isEnabled() and not win.confirm.isChecked() and not win.save.isEnabled()
    win.amount.setText("2300")
    assert not win.confirm.isEnabled() and win.status.text() == view.label("conflict")
    win.save.click()
    assert not root.exists()
    win.amount.setText("2,310")
    win.confirm.setChecked(True)
    win.save.click()
    assert set(load_wallet(profile, root=root)["digits"]) == set("13")
    assert {c.text() for c in win.chips if c.property("state") == "local"} == set("13")
    assert not win.amount.text() and not win.amount.isUndoAvailable()
    assert not win.confirm.isChecked() and win.preview.text() == view.label("preview")
    win.reset.click()
    assert win.resetting and not win.choose.isEnabled() and not win.save.isEnabled()
    win.confirm.setChecked(True)
    win.reset.click()  # Cancelling must not remove any data or leave a stale consent.
    assert not win.resetting and not win.confirm.isChecked() and load_wallet(profile, root=root)
    win.reset.click()
    win.confirm.setChecked(True)
    win.save.click()
    assert not load_wallet(profile, root=root) and not win.reset.isEnabled()
    assert not win.confirm.isChecked() and not win.save.isEnabled() and win.choose.isEnabled()
    assert image.read_bytes() == raw


def test_stock_amount_is_shown_for_review_without_teaching_or_persisting(dialog, tmp_path):
    import yaml
    from tests.test_earnings_reader import PROFILES, _inventory

    source = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    win, choices = dialog(source=source)
    assert set(win.lesson.builtins) == set("0123456789")
    for balance in ("0", "2,148,670"):
        img = _inventory(source["earnings"], balance, offset=(-60, -52), comma_width=4)
        choices.append(_save(tmp_path / "bag.png", img))
        win.choose.click()
        assert win.amount.text() == balance and win.amount.isReadOnly()
        assert not win.confirm.isEnabled() and not win.save.isEnabled()
    win.reject()
    assert win.lesson.detected is None and not win.amount.text() and not (tmp_path / "wallet").exists()


def test_bad_or_cancelled_pick_cannot_submit_a_stale_balance(dialog, profile, tmp_path):
    win, choices = dialog()
    file = _save(tmp_path / "sample.png", _fixture(profile, "21"))
    choices.extend([file, "", tmp_path / "wrong.jpg", file])
    win.choose.click()
    win.amount.setText("21")
    win.confirm.setChecked(True)
    win.choose.click()
    assert not win.confirm.isChecked() and not win.save.isEnabled()
    win.choose.click()
    assert not win.amount.text() and not win.amount.isEnabled() and not win.confirm.isEnabled()
    assert win.status.text() == view.label("invalid_png")
    win.choose.click()
    win.amount.setText("21")
    win.confirm.setChecked(True)
    win.reject()
    assert not win.amount.text() and not win.amount.isUndoAvailable()
    assert not win.save.isEnabled() and win.preview.text() == view.label("preview")
    assert not (tmp_path / "wallet").exists()


def test_unsupported_layout_and_invalid_file_require_separate_handling(dialog, profile, tmp_path):
    unsupported, _ = dialog(source=dict(profile, keyboard_layout="modern"))
    assert not unsupported.choose.isEnabled() and not unsupported.reset.isEnabled()
    assert unsupported.status.text() == view.label("unsupported")
    path = tmp_path / "wallet" / "mscw_classic.json"
    path.parent.mkdir()
    path.write_bytes(b"broken")
    win, _ = dialog()
    assert not win.choose.isEnabled() and win.reset.isEnabled()
    assert win.status.text() == view.label("storage")
    win.reset.click()
    win.save.click()
    assert path.read_bytes() == b"broken"
    win.confirm.setChecked(True)
    win.save.click()
    assert win.choose.isEnabled() and not path.exists()
