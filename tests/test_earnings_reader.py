"""Synthetic HUD strips only. No recordings, live desktop or user configuration."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.earnings.reader import EarningsReader


PROFILES = Path(__file__).resolve().parents[1] / "config" / "profiles"


@pytest.fixture(scope="module")
def cfg():
    profile = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    settings = profile["earnings"]
    assert settings["calibration"] == profile["profile_name"]
    assert settings["keyboard_layout"] == profile["keyboard_layout"]
    return settings


def _draw(strip, x, cols, value):
    mask = np.unpackbits(np.array([cols], np.uint8), axis=0, count=strip.shape[0], bitorder="little")
    strip[:, x:x+len(cols)][mask.astype(bool)] = value
    return x + len(cols)


def _roi(frame, spec):
    x, y, w, h = spec["box"]
    return frame[y:y+h, x:x+w]


def _hud(cfg, amount="243,789", progress="36.15", level="65"):
    w, h = cfg["frame_size"]
    frame = np.zeros((h, w, 3), np.uint8)
    e, b, lv = cfg["experience"], cfg["bar"], cfg["level"]
    text = _roi(frame, e)
    text[:] = 68
    _draw(text, 0, e["label"], 255)
    x = e["text_x"]
    for token in (amount, "open", progress, "percent", "close"):
        if token in ("open", "percent", "close"):
            x = _draw(text, x, e[token], 255 if token == "percent" else 171)
            continue
        for i, char in enumerate(token):
            if char in ",.":
                x = _draw(text, x, e["comma" if char == "," else "decimal"], 255)
            else:
                if i and token[i-1].isdigit():
                    x += len(e["gap"])
                x = _draw(text, x, e["digits"][char], 255)
    bar = _roi(frame, b)
    bar[:] = 183
    bar[:, :round(float(progress) * bar.shape[1] / 100)] = (2, 224, 196)
    badges = _roi(frame, lv)
    badges[:] = 32
    dx, dy = lv["digit_offset"]
    _draw(badges[dy:], 0, lv["label"], 255)
    for start, digit in zip(lv["badge_x"], level):
        badges[:, start:start+lv["badge_width"]] = (17, 136, 255)
        _draw(badges[dy:], start+dx, lv["digits"][digit], 255)
    return frame


@pytest.mark.parametrize("amount,progress", [
    ("0", "0.00"), ("9", "0.01"), ("10", "1.29"), ("873", "7.60"), ("699", "4.69"),
    ("1,011", "12.56"), ("87,659", "62.30"), ("456,789", "100.00"),
    ("1,234,567", "98.41"),
])
def test_fixed_cell_font_with_narrow_ones_and_all_places(cfg, amount, progress):
    reader = EarningsReader(cfg)
    assert reader.enabled
    frame = _hud(cfg, amount, progress)
    assert reader.read(reader.prepare(frame)) == {
        "exp": int(amount.replace(",", "")), "exp_percent": float(progress), "level": 65,
    }


def test_no_full_frames_or_live_views_retained(cfg):
    frame = _hud(cfg)
    reader = EarningsReader(cfg)
    packet = reader.prepare(frame)
    assert all(not np.shares_memory(data, frame) and data.flags.owndata for data in packet)
    assert sum(data.nbytes for data in packet) == sum(
        w*h*3 for section in cfg.values() if isinstance(section, dict)
        for _, _, w, h in [section["box"]])
    frame.fill(0)
    assert reader.read(packet) == {"exp": 243789, "exp_percent": 36.15, "level": 65}
    assert reader.read(reader.prepare(frame)) == {}
    assert reader.read(None) == reader.read((packet[0],)) == {}
    assert reader.read((packet[0][:-1], *packet[1:])) == {}
    assert reader.read((None, *packet[1:])) == {}


def test_foreign_missing_and_invalid_profiles_do_not_read(cfg):
    cn = yaml.safe_load((PROFILES / "classic_cn.yaml").read_text(encoding="utf8"))
    untrusted = dict(cfg["experience"], box=[-1, 0, 1, 1])
    frame = _hud(cfg)
    packet = EarningsReader(cfg).prepare(frame)
    assert EarningsReader(cn["earnings"]).prepare(frame) is None
    for bad in (None, {}, dict(cn["earnings"], calibration="mscw_classic"), dict(cfg, calibration="classic_cn"),
                dict(cfg, keyboard_layout="modern"), dict(cfg, experience=untrusted),
                dict(cfg, level={}), dict(cfg, frame_size=[])):
        reader = EarningsReader(bad)
        assert not reader.enabled
        assert reader.prepare(frame) is None
        assert reader.read(packet) == {}


def test_unexpected_resolution_format_or_translation_is_not_normalized(cfg):
    reader = EarningsReader(cfg)
    frame = _hud(cfg)
    for invalid in (None, frame[:-1], frame[:, :-1], frame[:, :, 0], frame.astype(np.float32)):
        assert reader.prepare(invalid) is None
    assert reader.read(reader.prepare(np.roll(frame, 1, axis=1))) == {}


@pytest.mark.parametrize("amount,progress", [
    ("00", "0.00"), ("0", "3.00"), ("023,456", "5.67"),
    ("1,12", "3.45"), ("1234", "0.12"), ("100", "110.00"),
    ("123", "1.2"), ("123", "1.230"), ("123", "01.23"),
])
def test_incomplete_or_inconsistent_display_values_are_not_repaired(cfg, amount, progress):
    reader = EarningsReader(cfg)
    assert reader.read(reader.prepare(_hud(cfg, amount, progress))) == {}


@pytest.mark.parametrize("part", ["label", "digit", "occluded", "brackets", "percent", "fill", "hole"])
def test_occlusion_and_contradictory_bar_refuse_experience(cfg, part):
    reader = EarningsReader(cfg)
    packet = reader.prepare(_hud(cfg))
    text, bar = packet[:2]
    e = cfg["experience"]
    if part == "label":
        text[:, :len(e["label"])] = 68
    elif part == "digit":
        text[:, e["text_x"]:e["text_x"]+len(e["digits"]["0"])] = 68
    elif part == "occluded":
        text[:, e["text_x"]:] = 255
    elif part == "brackets":
        text[text == 171] = 255
    elif part == "percent":
        text[:, -text.shape[1]//4:] = 68
    elif part == "fill":
        bar[:] = 183
    else:
        bar[:, 1] = 183
    assert reader.read(packet) == {}


@pytest.mark.parametrize("part", ["unseen", "extra", "colour", "label"])
def test_an_unverified_level_is_omitted_without_losing_verified_experience(cfg, part):
    reader = EarningsReader(cfg)
    packet = reader.prepare(_hud(cfg, level="66"))
    assert reader.read(packet)["level"] == 66
    badge = packet[2]
    lv = cfg["level"]
    if part == "unseen":
        dx, dy = lv["digit_offset"]
        badge[dy:, lv["badge_x"][0]+dx] = 255
    elif part == "extra":
        badge[:, lv["badge_x"][0]-1] = 255
    elif part == "colour":
        badge[0] = 156
    else:
        badge[:, :len(lv["label"])] = 32
    assert reader.read(packet) == {"exp": 243789, "exp_percent": 36.15}


def _inventory(cfg, balance="72,090", *, offset=(0, 0), comma_width=None):
    frame = _hud(cfg)
    title, currency, box = cfg["inventory_title"], cfg["currency_label"], cfg["meso"]
    def translated(section):
        x, y, w, h = section["box"]
        return _roi(frame, {"box": (x+offset[0], y+offset[1], w, h)})

    for section, paper, ink in [(title, 255, 0), (currency, 176, 255)]:
        region = translated(section)
        region[:] = paper
        _draw(region, 0, section["label"], ink)
    field = translated(box)
    field[:] = sum(box["border"]) // 2
    body = field[1:-1, 1:-1]
    body[:] = 255
    first = box["digit_top"]
    last = first + box["digit_height"]
    x = body.shape[1] - box["right_margin"]
    for i in reversed(range(len(balance))):
        token = balance[i]
        if token == ",":
            x -= len(box["comma"][:comma_width])
            _draw(body[first:last], x, box["comma"][:comma_width], 0)
            _draw(body[last:], x, box["comma_tail"][:comma_width], 0)
        else:
            if i+1 < len(balance) and balance[i+1].isdigit():
                x -= len(box["gap"])
            x -= len(box["digits"][token])
            _draw(body[first:last], x, box["digits"][token], 0)
    return frame


@pytest.mark.parametrize("balance", ["1", "1,111", "2,164,308", "1,107,119", "789,501,263"])
@pytest.mark.parametrize("comma_width", [4, 5])
def test_movable_wallet_resolves_every_title_alignment_and_separator_width(cfg, balance, comma_width):
    reader = EarningsReader(cfg)
    for i in range(8):
        offset = (-60 + i, -52 + i)
        frame = _inventory(cfg, balance, offset=offset, comma_width=comma_width)
        assert reader._inventory_offset(frame) == offset
        fields = reader.prepare(frame)
        assert reader.read(fields)["meso"] == int(balance.replace(",", ""))
        assert reader.wallet_status == "read"
        assert not any(np.shares_memory(f, frame) for f in fields)


def test_wallet_follows_a_move_but_rejects_an_ambiguous_or_obscured_bag(cfg):
    reader = EarningsReader(cfg)
    frame = _inventory(cfg, "123")
    assert reader.read(reader.prepare(frame))["meso"] == 123
    moved = _inventory(cfg, "567", offset=(-500, 201))
    both = np.maximum(frame, moved)
    assert "meso" not in reader.read(reader.prepare(both))
    assert reader.wallet_status == "inventory"
    assert reader.read(reader.prepare(moved))["meso"] == 567
    x, y, w, h = cfg["meso"]["box"]
    moved[y+201:y+201+h, x-500:x-500+w] = 100
    assert reader.read(reader.prepare(moved)) == {"exp": 243789, "exp_percent": 36.15, "level": 65}
    assert reader.wallet_status == "field"
    frame = _inventory(cfg, "123")
    _roi(frame, cfg["bar"])[:] = 0
    assert reader.read(reader.prepare(frame)) == {}
    assert reader.wallet_status == "hud"


def test_unknown_glyph_or_unverified_separator_spacing_cannot_supply_an_amount(cfg):
    partial = dict(cfg, meso=dict(cfg["meso"], digits={k: v for k, v in cfg["meso"]["digits"].items() if k != "4"}))
    reader = EarningsReader(partial)
    frame = _inventory(cfg, "2,104", comma_width=4)
    assert "meso" not in reader.read(reader.prepare(frame))
    assert reader.wallet_status == "digit"
    reader = EarningsReader(cfg)
    frame = _inventory(cfg, "2,104", comma_width=3)
    assert "meso" not in reader.read(reader.prepare(frame))
    assert reader.wallet_status == "field"


@pytest.mark.parametrize("balance", ["0", "270", "9,222", "72,090", "7,000,000"])
def test_inventory_balance_uses_its_own_glyphs_and_alignment(cfg, balance):
    reader = EarningsReader(cfg)
    frame = _inventory(cfg, balance)
    result = reader.read(reader.prepare(frame))
    assert result == {"exp": 243789, "exp_percent": 36.15, "level": 65,
                      "meso": int(balance.replace(",", ""))}
    no_inventory = EarningsReader(dict(cfg, meso=None))
    assert no_inventory.read(no_inventory.prepare(frame)) == {
        "exp": 243789, "exp_percent": 36.15, "level": 65,
    }


@pytest.mark.parametrize("balance", ["", "00", "07,900", "90,90", "2000", "2,,900"])
def test_missing_or_malformed_balance_cannot_be_interpreted_as_zero(cfg, balance):
    reader = EarningsReader(cfg)
    result = reader.read(reader.prepare(_inventory(cfg, balance)))
    assert result == {"exp": 243789, "exp_percent": 36.15, "level": 65}


@pytest.mark.parametrize("part", [
    "title", "label", "top", "bottom", "left", "right", "paper",
    "shift", "unknown_digit", "comma_tail", "not_white", "margin",
])
def test_currency_requires_both_labels_intact_field_and_complete_digits(cfg, part):
    reader = EarningsReader(cfg)
    frame = _inventory(cfg)
    box = cfg["meso"]
    field = _roi(frame, box)
    body = field[1:-1, 1:-1]
    if part == "title":
        _roi(frame, cfg["inventory_title"])[:] = 255
    elif part == "label":
        _roi(frame, cfg["currency_label"])[:] = 0
    elif part in ("top", "bottom"):
        field[0 if part == "top" else -1, 1:-1] = 255
    elif part in ("left", "right"):
        field[1:-1, 0 if part == "left" else -1] = 255
    elif part == "paper":
        body[:, 0] = 126
    elif part == "shift":
        body[:] = np.roll(body, -1, axis=1)
    elif part == "unknown_digit":
        x = -box["right_margin"] - len(box["digits"]["0"])
        body[box["digit_top"], x] = 0
    elif part == "comma_tail":
        body[box["digit_top"]+box["digit_height"]:] = 255
    elif part == "not_white":
        body[body[:, :, 0] == 255] = (0, 255, 255)
    elif part == "margin":
        body[0, -1] = 0
    assert reader.read(reader.prepare(frame)) == {
        "exp": 243789, "exp_percent": 36.15, "level": 65,
    }
