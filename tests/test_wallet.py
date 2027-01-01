"""Synthetic test patterns in temporary directories only. No live wallet assets."""
from copy import deepcopy
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import cv2
import pytest
import yaml

from src.earnings import wallet
from src.earnings.reader import EarningsReader
from src.earnings.wallet import WalletCalibration, WalletError, load_wallet
from tests.test_earnings_reader import PROFILES, _inventory, _roi


def _legacy_profile():
    """Exercise teaching with the old partial font, even as stock coverage grows."""
    source = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    field = source["earnings"]["meso"]
    field["digits"] = {k: field["digits"][k] for k in field.pop("legacy_digits")}
    field.pop("comma_widths")
    return source


@pytest.fixture(scope="module")
def profile():
    return _legacy_profile()


def _fixture(profile, balance, *, custom=None):
    config = deepcopy(profile["earnings"])
    field = config["meso"]
    # Generated connected shapes exercise splitting only. They are not game
    # digits and are never registered in a real or built-in profile.
    width = len(next(iter(field["digits"].values())))
    for i, name in enumerate(sorted(set("0123456789") - set(field["digits"]))):
        mask = [0]*width
        mask[width//2] = (1 << field["digit_height"]) - 1
        mask[width//2-1] = 1 << i
        mask[width//2+1] = 1 << (i+1)
        field["digits"][name] = mask
    if custom:
        field["digits"].update(custom)
    return _inventory(config, balance)


def _save(path, frame):
    ok, data = cv2.imencode(".png", frame)
    assert ok
    path.write_bytes(data.tobytes())
    return path


def _read(profile, frame, extra):
    reader = EarningsReader(profile["earnings"], wallet=extra)
    return reader.read(reader.prepare(frame))


def test_macos_settlement_and_calibration_preview_follow_the_native_wallet(monkeypatch, tmp_path):
    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform="darwin"))
    profile = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    cfg = profile["earnings"]
    frame = _inventory(cfg, "2,176,305", offset=(-60, -52), comma_width=4)
    source = _save(tmp_path / "wallet.png", frame)
    root = tmp_path / "local"
    assert wallet.read_wallet_png(profile, source, root=root) == 2176305
    tutor = WalletCalibration(profile, root=root)
    preview = tutor.select(source)
    x, y, w, h = cfg["meso"]["box"]
    assert (preview[:, :w] == frame[y-52:y-52+h, x-60:x-60+w]).all()
    assert not root.exists()


def test_legacy_local_reviews_are_rechecked_against_new_stock_and_geometry(profile, tmp_path):
    current = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    tutor = WalletCalibration(profile, root=tmp_path)
    frame = _inventory(current["earnings"], "2,130")
    tutor.select(_save(tmp_path / "legacy.png", frame))
    tutor.save("2130", confirmed=True)
    before = tutor.path.read_bytes()
    new = WalletCalibration(current, root=tmp_path)
    assert not new.damaged and not new.learned
    assert _read(current, frame, {})["meso"] == 2130
    assert tutor.path.read_bytes() == before
    current["earnings"]["meso"]["right_margin"] += 1
    assert WalletCalibration(current, root=tmp_path).damaged


def test_user_confirmed_extensions_only_take_effect_next_round(profile, tmp_path):
    root = tmp_path / "local"
    before = deepcopy(profile)
    tutor = WalletCalibration(profile, root=root)
    assert not root.exists() and not load_wallet(profile, root=root)
    assert not tutor.learned and tutor.builtins == ("0", "2", "7", "9")
    frame = _fixture(profile, "1,345,689")
    source = _save(tmp_path / "input.png", frame)
    image = source.read_bytes()
    live = EarningsReader(profile["earnings"])
    packet = live.prepare(frame)
    assert "meso" not in live.read(packet)
    preview = tutor.select(source)
    assert preview.flags.owndata and preview.nbytes < packet[-1].nbytes * 2
    preview.fill(0)
    assert tutor.check("1345689") == tuple("134568")
    with pytest.raises(WalletError, match="confirmed"):
        tutor.save("1,345,689", confirmed=1)
    assert not root.exists()
    assert tutor.save("1,345,689", confirmed=True) == tuple("134568")
    assert tutor.learned == tuple("134568")
    assert live.read(packet).get("meso") is None
    files = list(root.iterdir())
    assert files == [root / "mscw_classic.json"]
    text = files[0].read_text(encoding="ascii")
    assert "1345689" not in text and "1,345,689" not in text and source.name not in text
    assert set(json.loads(text)) == {"version", "profile", "calibration", "digits"}
    assert sorted(json.loads(text)["digits"]) == list("134568")
    extra = load_wallet(profile, root=root)
    assert _read(profile, frame, extra)["meso"] == 1345689
    for balance in ("1", "111", "12,345", "630", "8,888,888", "2,099"):
        assert _read(profile, _fixture(profile, balance), extra)["meso"] == int(balance.replace(",", ""))
    assert source.read_bytes() == image and before == profile
    with pytest.raises(WalletError, match="inventory"):
        tutor.save("1,345,689", confirmed=True)
    with pytest.raises(WalletError, match="confirmed"):
        tutor.reset()
    assert load_wallet(profile, root=root)
    tutor.reset(confirmed=True)
    assert not load_wallet(profile, root=root) and not list(root.iterdir())
    assert profile == before and source.read_bytes() == image


@pytest.mark.parametrize("shown,typed,reason", [
    ("2,030", "2,030.0", "number"), ("2,030", "203", "number"), ("2,030", "20,30", "number"),
    ("2,030", "２,０３０", "number"), ("2,030", " 2030 ", "number"), ("2,030", "0030", "number"),
    ("2,030", "2,020", "conflict"), ("2,030", "2,130", "conflict"),
    ("2,033", "2,034", "conflict"), ("2,034", "2,033", "conflict"),
    ("3,145", "3145", "anchor"), ("2,090", "2090", "unchanged"),
])
def test_unknown_or_inconsistent_blind_labels_are_refused(profile, tmp_path, shown, typed, reason):
    tutor = WalletCalibration(profile, root=tmp_path / "local")
    tutor.select(_save(tmp_path / "input.png", _fixture(profile, shown)))
    with pytest.raises(WalletError, match=reason):
        tutor.save(typed, confirmed=True)
    assert not tutor.path.exists()


@pytest.mark.parametrize("collision", ["shift", "one_pixel"])
def test_a_shifted_or_corrupted_glyph_is_not_a_new_digit(profile, tmp_path, collision):
    tutor = WalletCalibration(profile, root=tmp_path / "local")
    if collision == "shift":
        custom = {"1": [0, 1, 255, 2, 0], "3": [1, 255, 2, 0, 0]}
    else:
        custom = {"3": list(profile["earnings"]["meso"]["digits"]["0"])}
        custom["3"][0] ^= 1
    tutor.select(_save(tmp_path / "test.png", _fixture(profile, "213", custom=custom)))
    with pytest.raises(WalletError, match="conflict"):
        tutor.save("213", confirmed=True)
    assert not tutor.path.exists()


@pytest.mark.parametrize("issue", [
    "title", "label", "border", "offset", "paper", "bad_comma", "unknown_layout",
    "exp", "bar", "blank", "split", "gap", "short_digits",
])
def test_calibration_requires_complete_independent_native_anchors(profile, tmp_path, issue):
    cfg = profile["earnings"]
    tutor = WalletCalibration(profile, root=tmp_path / "local")
    frame = _fixture(profile, "72,310")
    tutor.select(_save(tmp_path / "good.png", frame))
    field = _roi(frame, cfg["meso"])
    if issue == "title":
        _roi(frame, cfg["inventory_title"])[:] = 255
    elif issue == "label":
        _roi(frame, cfg["currency_label"])[:] = 0
    elif issue == "border":
        field[:1, :] = 255
    elif issue == "offset":
        field[1:-1, 1:-2] = field[1:-1, 2:-1]
    elif issue == "paper":
        field[1, 1] = (0, 255, 255)
    elif issue == "bad_comma":
        field[-3, 1:-1] = 255
    elif issue == "unknown_layout":
        frame = _fixture(profile, "72,31")
    elif issue in ("exp", "bar"):
        _roi(frame, cfg["experience" if issue == "exp" else "bar"])[:] = 0
    elif issue == "blank":
        field[1:-1, 1:-1] = 255
    elif issue == "split":
        frame = _fixture(profile, "72,310", custom={"3": [1, 0, 255, 4, 0]})
    elif issue == "gap":
        frame = _fixture(profile, "72310")
    else:
        field[1 + cfg["meso"]["digit_top"], 1:-1] = 255
    with pytest.raises(WalletError):
        tutor.select(_save(tmp_path / "bad.png", frame))
    with pytest.raises(WalletError, match="inventory"):
        tutor.save("72310", confirmed=True)
    assert not tutor.path.exists()


@pytest.mark.parametrize("issue", ["jpeg", "extension", "size", "crc", "truncated", "trailing", "oversize"])
def test_png_validation_precedes_decoding(profile, tmp_path, monkeypatch, issue):
    tutor = WalletCalibration(profile, root=tmp_path / "local")
    frame = _fixture(profile, "2,316")
    if issue == "size":
        frame = frame[:-1]
    source = _save(tmp_path / ("image.jpg" if issue == "extension" else "image.png"), frame)
    data = source.read_bytes()
    if issue == "jpeg":
        source.write_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
    elif issue == "crc":
        source.write_bytes(data[:47] + bytes([data[47] ^ 1]) + data[48:])
    elif issue == "truncated":
        source.write_bytes(data[:-12])
    elif issue == "trailing":
        source.write_bytes(data + data)
    elif issue == "oversize":
        monkeypatch.setattr("src.earnings.wallet._MAX_PNG", len(data)-1)
    monkeypatch.setattr(cv2, "imdecode", lambda *args: pytest.fail("unexpected image decode"))
    with pytest.raises(WalletError, match="invalid_png"):
        tutor.select(source)


def test_cumulative_and_stale_approvals_cannot_override_a_learned_digit(profile, tmp_path):
    root = tmp_path / "local"
    a, b = (WalletCalibration(profile, root=root) for _ in range(2))
    source = _save(tmp_path / "source.png", _fixture(profile, "2,333"))
    a.select(source)
    b.select(source)
    assert a.save("2333", confirmed=True) == ("3",)
    original = a.path.read_bytes()
    with pytest.raises(WalletError, match="stale"):
        b.save("2444", confirmed=True)
    with pytest.raises(WalletError, match="stale"):
        b.reset(confirmed=True)
    assert a.path.read_bytes() == original
    a.select(_save(source, _fixture(profile, "3,463")))
    with pytest.raises(WalletError, match="conflict"):
        a.check("1461")
    assert a.save("3463", confirmed=True) == ("4", "6")
    assert a.learned == ("3", "4", "6")


def test_corrupt_or_foreign_fonts_leave_stock_recognition_untouched(profile, tmp_path):
    tutor = WalletCalibration(profile, root=tmp_path)
    frame = _fixture(profile, "1,030")
    tutor.select(_save(tmp_path / "source.png", frame))
    tutor.save("1030", confirmed=True)
    data = load_wallet(profile, root=tmp_path)
    other = dict(profile, keyboard_layout="modern")
    with pytest.raises(WalletError, match="unsupported"):
        WalletCalibration(other, root=tmp_path)
    for foreign in (other, dict(profile, profile_name="classic_cn"), {}, None):
        assert load_wallet(foreign, root=tmp_path) == {}
    native = _fixture(profile, "990")
    wrong = dict(data, digits={"4": data["digits"]["1"], "1": data["digits"]["1"]})
    for bad in (dict(data, profile="classic_cn"), dict(data, extra=True), dict(data, version=True),
                dict(data, calibration="wrong"), dict(data, digits={"2": data["digits"]["1"]}),
                dict(data, digits={"1": [1, True]}), wrong):
        tutor.path.write_text(json.dumps(bad), encoding="ascii")
        assert not load_wallet(profile, root=tmp_path)
        assert "meso" not in _read(profile, frame, bad)
        assert _read(profile, native, bad)["meso"] == 990
    broken = WalletCalibration(profile, root=tmp_path)
    assert broken.damaged
    with pytest.raises(WalletError, match="storage"):
        broken.select(tmp_path / "source.png")
    broken.reset(confirmed=True)
    assert not broken.damaged and not broken.path.exists()


def test_untrusted_sources_or_reparse_points_are_rejected(profile, tmp_path, monkeypatch):
    tutor = WalletCalibration(profile, root=tmp_path)
    source = _save(tmp_path / "source.png", _fixture(profile, "2,316"))
    original = Path.lstat
    reparse = SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    monkeypatch.setattr(Path, "lstat", lambda p: reparse if p == source else original(p))
    for invalid in (source, "//example.invalid/x/y.png", "https://example.invalid/a.png"):
        with pytest.raises(WalletError, match="invalid_png"):
            tutor.select(invalid)
    assert not tutor.path.exists()


@pytest.fixture
def windows_png(monkeypatch):
    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform="win32"))


@pytest.mark.parametrize("amount", ["0", "2", "70", "2,907", "90,720,079"])
def test_settlement_reads_exact_stock_balances_without_writes(profile, tmp_path, windows_png, amount):
    root = tmp_path / "digits"
    source = _save(tmp_path / "背包原图.PNG", _fixture(profile, amount))
    previous = source.read_bytes()
    assert wallet.read_wallet_png(profile, source, root=root) == int(amount.replace(",", ""))
    assert source.read_bytes() == previous and not root.exists()


def test_settlement_rejects_amounts_outside_the_exact_ledger_range(profile, tmp_path, windows_png):
    source = _save(tmp_path / "overflow.png", _fixture(profile, "99,999,999,999,999,999"))
    with pytest.raises(WalletError, match="overflow"):
        wallet.read_wallet_png(profile, source, root=tmp_path / "digits")


def test_settlement_never_learns_a_digit_or_uses_unreviewed_ones(profile, tmp_path, windows_png):
    root = tmp_path / "digits"
    path = _save(tmp_path / "sample.png", _fixture(profile, "1,307"))
    with pytest.raises(WalletError, match="unknown_digit"):
        wallet.read_wallet_png(profile, path, root=root)
    assert not root.exists()
    lesson = WalletCalibration(profile, root=root)
    lesson.select(path)
    lesson.save("1,307", confirmed=True)
    before = lesson.path.read_bytes()
    test = _save(tmp_path / "check.png", _fixture(profile, "3,101"))
    assert wallet.read_wallet_png(profile, test, root=root) == 3101
    assert lesson.path.read_bytes() == before
    lesson.path.write_bytes(b"{}")
    with pytest.raises(WalletError, match="unknown_digit"):
        wallet.read_wallet_png(profile, test, root=root)
    assert lesson.path.read_bytes() == b"{}"


@pytest.mark.parametrize("bad", ["inventory_title", "currency_label", "meso", "experience", "bar", "shape", "png"])
def test_settlement_rejects_incomplete_or_uncalibrated_images(profile, tmp_path, windows_png, bad):
    root = tmp_path / "digits"
    image = _fixture(profile, "72,020")
    if bad == "shape":
        image = image[1:]
    elif bad != "png":
        _roi(image, profile["earnings"][bad])[:] = 0
    path = _save(tmp_path / "missing.png", image)
    if bad == "png":
        path.write_bytes(path.read_bytes() + b"extra")
    with pytest.raises(WalletError) as error:
        wallet.read_wallet_png(profile, path, root=root)
    assert str(error.value) == ("invalid_png" if bad in ("png", "shape") else "inventory")
    assert not root.exists()


def test_wrong_platform_or_profile_rejected_before_opening_a_png(profile, tmp_path, monkeypatch):
    monkeypatch.setattr(wallet, "_png", lambda *args: pytest.fail("must not read"))
    monkeypatch.setattr(wallet, "load_wallet", lambda *args, **kwargs: pytest.fail("must not read"))
    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(WalletError, match="unsupported"):
        wallet.read_wallet_png(profile, tmp_path / "file.png")
    monkeypatch.setattr(wallet, "sys", SimpleNamespace(platform="win32"))
    for unsupported in (None, {}, dict(profile, profile_name="classic_cn"),
                        dict(profile, game_version="classic_cn"), dict(profile, keyboard_layout="modern"),
                        dict(profile, earnings=dict(profile["earnings"], calibration="classic_cn")),
                        dict(profile, earnings=dict(profile["earnings"], keyboard_layout="modern"))):
        with pytest.raises(WalletError, match="unsupported"):
            wallet.read_wallet_png(unsupported, tmp_path / "file.png")


@pytest.mark.windows
def test_settlement_refuses_mapped_network_drive_before_access(profile, tmp_path, monkeypatch):
    import ctypes
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(GetDriveTypeW=lambda _: 4)))
    monkeypatch.setattr(wallet, "load_wallet", lambda *args, **kwargs: {})
    monkeypatch.setattr(wallet, "_local", lambda *args: pytest.fail("tried to access a network volume"))
    with pytest.raises(WalletError, match="invalid_png"):
        wallet.read_wallet_png(profile, tmp_path / "never-opened.png", root=tmp_path / "digits")
