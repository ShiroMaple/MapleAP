"""Read a profile's calibrated HUD without OCR, capture, or temporal guesses.

Only the small BGR crops made by prepare() leave the frame producer.
All coordinates, glyphs and colour tests come from the selected profile.
"""
from __future__ import annotations

import cv2
import numpy as np


def calibrated_layout(config):
    """Bind the grammar to its own evidence. Relabelled templates are invalid."""
    if not isinstance(config, dict) or config.get("keyboard_layout") != "classic":
        return False
    exp = config.get("experience")
    if not isinstance(exp, dict):
        return False
    if config.get("calibration") == "classic_cn":
        return exp.get("format") == "plain" and "local_wallet" in config
    return config.get("calibration") == "mscw_classic" and "format" not in exp


class _MissingInventory(ValueError):
    """Distinguish an absent title from an obscured field beneath it."""


def _columns(mask):
    return np.packbits(mask, axis=0, bitorder="little").tobytes()


def _mask(values):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("Missing glyph")
    return bytes(values)


def _font(section):
    result = {}
    for digit, columns in section["digits"].items():
        glyph = _mask(columns)
        if digit not in tuple("0123456789") or not any(glyph) or glyph in result:
            raise ValueError("Invalid digit")
        result[glyph] = digit
    if len({len(glyph) for glyph in result}) != 1:
        raise ValueError("Inconsistent glyph widths")
    return result


def _between(pixels, limits):
    low, high = limits
    return (pixels >= low) & (pixels <= high)


def _group(token, digits, gap):
    """Decode fixed-width cells. A narrow 1 still occupies its entire cell."""
    w = len(next(iter(digits)))
    cells = [token[i:i+w] for i in range(0, len(token), w + len(gap))]
    if not cells or gap.join(cells) != token:
        raise ValueError("Incomplete digits")
    return "".join(digits[cell] for cell in cells)


def _amount(token, digits, gap, comma):
    groups = [_group(part, digits, gap) for part in token.split(comma)]
    value = int("".join(groups))
    if ",".join(groups) != f"{value:,}":
        raise ValueError("Invalid thousands grouping")
    return value


def _align_wallet(digits, width, gap, comma):
    """Restore any blank columns of a narrow leading digit from the fixed grid."""
    text = digits.lstrip(b"\0")
    first = text.partition(comma)[0]
    pad = (width - len(first)) % (width + len(gap))
    if not first or pad >= width or pad + len(text) > len(digits):
        raise ValueError("Invalid currency alignment")
    return bytes(pad) + text


class EarningsReader:
    """Pass only profile.get("earnings") for the selected, calibrated layout."""

    def __init__(self, config: dict | None, *, wallet: dict | None = None):
        self.enabled = False
        self.wallet_status = None
        self._local_wallet = None
        if not calibrated_layout(config):
            return
        try:
            width, height = config["frame_size"]
            self._frame = (height, width, 3)
            self.sizes = {(width, height)}
            if "window" in config:
                nw, nh = config["window"]
                x, y = config["offset"]
                if (not all(type(n) is int for n in (nw, nh, x, y))
                        or min(x, y) < 0 or nw < width+x or nh < height+y or nw*nh > 8*1024**2):
                    return
                self.sizes.add((nw, nh))
                self._client = (slice(y, y+height), slice(x, x+width))
            self._boxes = []
            self._shapes = []
            sections = ["experience", "bar", "level"]
            inventory = ("inventory_title", "currency_label", "meso")
            if all(config.get(name) for name in inventory):
                sections.extend(inventory)
                self._title, self._currency, self._meso = (config[name] for name in inventory)
                self._item_label = _mask(self._title["label"])
                self._currency_label = _mask(self._currency["label"])
                self._balance_digits = _font(self._meso)
                if wallet:
                    from .wallet import reviewed_digits
                    self._balance_digits.update(reviewed_digits(config, wallet))
                self._balance_width = len(next(iter(self._balance_digits)))
                self._balance_gap = _mask(self._meso["gap"])
                comma = _mask(self._meso["comma"])
                tail = _mask(self._meso["comma_tail"])
                widths = self._meso.get("comma_widths", [len(comma)])
                if (len(comma) != len(tail) or not widths
                        or any(type(n) is not int or not 0 < n <= len(comma)
                               or any(comma[n:]) or any(tail[n:]) for n in widths)):
                    return
                self._separators = [(comma[:n], tail[:n]) for n in widths]
            for section in sections:
                x, y, w, h = config[section]["box"]
                if (any(type(n) is not int for n in (x, y, w, h, width, height))
                        or min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height):
                    return
                self._boxes.append((slice(y, y+h), slice(x, x+w)))
                self._shapes.append((h, w, 3))
            if len(sections) > 3:
                # Search one bit-packed row of the title at any pixel alignment.
                # Only complete bytes are compared before checking every pixel.
                w = self._title["box"][2]
                bits = np.frombuffer(self._item_label, np.uint8) & 1
                if len(bits) != w or w < 16 or not 0 <= self._title["ink_max"] < self._title["background_min"] <= 255:
                    return
                self._probes = [np.packbits(bits[i:]).tobytes()[:(w-i)//8] for i in range(8)]
                extent = max(y.stop for y, _ in self._boxes[3:]) - self._title["box"][1]
                self._scan_height = height - extent + 1
            self._exp = config["experience"]
            self._needs_calibration = "local_wallet" in config and self._local_wallet is None
            self._bar = config["bar"]
            self._level = config["level"]
            self._digits = _font(self._exp)
            self._badges = _font(self._level)
            self._badge_digit_width = len(next(iter(self._badges)))
            self._mark = {k: _mask(self._exp[k]) for k in
                          ("label", "gap", "open", "decimal", "percent", "close")}
            if self._exp.get("format") != "plain":
                self._mark["comma"] = _mask(self._exp["comma"])
            elif wallet:
                from .local_wallet import LocalWallet
                self._local_wallet = LocalWallet.from_review(config, wallet)
                if self._local_wallet:
                    self._shapes.append(self._local_wallet.shape)
            self._lv_label = _mask(self._level["label"])
            self.enabled = True
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            return

    def _title_matches(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        dark = gray <= self._title["ink_max"]
        return (_columns(dark) == self._item_label
                and (dark | (gray >= self._title["background_min"])).all())

    def _inventory_offset(self, frame):
        """Find one intact title. Never infer an amount from an old position."""
        gray = cv2.cvtColor(frame[:self._scan_height], cv2.COLOR_BGR2GRAY)
        rows = np.packbits(gray <= self._title["ink_max"], axis=1)
        packed = rows.tobytes()
        left, top, width, height = self._title["box"]
        found = None
        attempts = 0
        for skip, probe in enumerate(self._probes):
            start = 0
            while (index := packed.find(probe, start)) >= 0:
                start = index + 1
                attempts += 1
                if attempts > 16:  # Bound work even on adversarial/repeated patterns.
                    return None
                y, byte = divmod(index, rows.shape[1])
                x = byte * 8 - skip
                if x < 0 or x + width > frame.shape[1] or not self._title_matches(frame[y:y+height, x:x+width]):
                    continue
                dx, dy = x - left, y - top
                if found is not None or any(
                        ys.start + dy < 0 or xs.start + dx < 0 or xs.stop + dx > frame.shape[1]
                        for ys, xs in self._boxes[3:]):
                    return None
                found = dx, dy
        return found

    def client(self, frame):
        """An exact native client or a view of a calibrated full-window capture."""
        if (not self.enabled or not isinstance(frame, np.ndarray)
                or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8
                or frame.shape[1::-1] not in self.sizes):
            return None
        return frame if frame.shape == self._frame else frame[self._client]

    def prepare(self, frame: np.ndarray) -> tuple[np.ndarray, ...] | None:
        frame = self.client(frame)
        if frame is None:
            return None
        hud = tuple(frame[box].copy() for box in self._boxes[:3])
        if self._local_wallet:
            return hud + (self._local_wallet.prepare(frame),)
        if len(self._boxes) == 3:
            return hud
        offset = self._inventory_offset(frame)
        if offset is None:
            return hud + tuple(np.zeros(shape, np.uint8) for shape in self._shapes[3:])
        dx, dy = offset
        return hud + tuple(frame[y.start+dy:y.stop+dy, x.start+dx:x.stop+dx].copy()
                           for y, x in self._boxes[3:])

    def read(self, prepared) -> dict[str, int | float]:
        self.wallet_status = "hud" if self.enabled and len(self._shapes) > 3 else None
        if self.enabled and self._needs_calibration:
            self.wallet_status = "calibrate"
        if (not self.enabled or not isinstance(prepared, tuple) or len(prepared) != len(self._shapes)
                or any(not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != shape
                       for a, shape in zip(prepared, self._shapes))):
            return {}
        text, bar, level, *inventory = prepared
        try:
            value, percent = self._experience(cv2.cvtColor(text, cv2.COLOR_BGR2GRAY))
            if not self._consistent_bar(bar, percent):
                return {}
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            return {}
        result = {"exp": value, "exp_percent": percent}
        try:
            result["level"] = self._read_level(level)
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            # The badge has its own font and may be occluded independently.
            pass
        if inventory:
            try:
                result["meso"] = (self._local_wallet.read(*inventory) if self._local_wallet
                                  else self._read_meso(*inventory))
                self.wallet_status = "read"
            except _MissingInventory:
                self.wallet_status = "inventory"
            except KeyError:
                self.wallet_status = "digit"
            except (TypeError, ValueError, IndexError, OverflowError):
                self.wallet_status = "field"
        return result

    def _experience(self, strip):
        cfg, m = self._exp, self._mark
        observed = _columns(strip[:, :len(m["label"])] >= cfg["label_min"])
        if (len(observed) != len(m["label"])
                or sum((a ^ b).bit_count() for a, b in zip(observed, m["label"])) > cfg.get("label_error_bits", 0)):
            raise ValueError("Missing EXP label")
        text = strip[:, cfg["text_x"]:]
        plain = cfg.get("format") == "plain"
        brackets = _between(text, cfg["bracket_luma"])
        ink = text >= cfg["digit_min"]
        if plain:
            # CN decimal points have their own intermediate antialiasing.
            field = _columns(text >= cfg["ink_min"]).rstrip(b"\0")
        else:
            if not (ink | brackets | _between(text, cfg["background"])).all():
                raise ValueError("Uncertain text")
            field = _columns(ink | brackets).rstrip(b"\0")
        # Brackets have a distinct grey. A missing digit or divider must not
        # silently truncate the absolute value or move a percentage into it.
        amount, separator, tail = field.partition(m["open"])
        suffix = m["percent"] + m["close"]
        if not separator or not tail.endswith(suffix):
            raise ValueError("Incomplete EXP field")
        expected = bytes(len(amount)) + separator + bytes(len(tail)-len(m["close"])) + m["close"]
        if plain:
            end = len(field) - len(m["close"])
            if (_columns(brackets[:, len(amount):len(amount)+len(separator)]) != separator
                    or _columns(brackets[:, end:len(field)]) != m["close"]
                    or _columns(ink[:, :len(amount)]) != amount):
                raise ValueError("Uncertain EXP boundary")
            numeral = _group(amount, self._digits, m["gap"])
            value = int(numeral)
            if numeral != str(value):
                raise ValueError("Invalid EXP")
        else:
            if _columns(brackets).rstrip(b"\0") != expected:
                raise ValueError("Uncertain EXP boundary")
            value = _amount(amount, self._digits, m["gap"], m["comma"])
        integer, fraction = tail[:-len(suffix)].split(m["decimal"])
        whole = _group(integer, self._digits, m["gap"])
        decimals = _group(fraction, self._digits, m["gap"])
        if len(decimals) != 2 or whole != str(int(whole)):
            raise ValueError("Invalid percent precision")
        percent = (int(whole) * 100 + int(decimals)) / 100
        if percent > 100 or (value == 0 and percent != 0):
            raise ValueError("Inconsistent EXP")
        return value, percent

    def _consistent_bar(self, bar, percent):
        # Require one yellow prefix and a neutral tail on each sampled row.
        cfg = self._bar
        blue, green, red = cv2.split(bar)
        if not _between(green, cfg["green_range"]).all() or red.min() < cfg["red_min"]:
            return False
        filled = cv2.subtract(green, blue) >= cfg["green_over_blue"]
        if (filled[:, 1:] & ~filled[:, :-1]).any():
            return False
        error = np.abs(filled.sum(axis=1) - percent * bar.shape[1] / 100)
        return bool((error <= cfg["edge_slack_px"]).all())

    def _read_level(self, bgr):
        cfg = self._level
        strip = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dx, dy = cfg["digit_offset"]
        label = self._lv_label
        if _columns(strip[dy:, :len(label)] >= cfg["label_min"]) != label:
            raise ValueError("Missing LV label")
        # Check the orange badge above each digit and reject extra slots.
        top = bgr[0].astype(np.int16)
        orange = (np.diff(top, axis=1) >= cfg["orange_step"]).all(axis=1)
        cursor = len(label)
        digits = []
        for x in cfg["badge_x"]:
            if x < cursor or (strip[:, cursor:x] > cfg["outside_max"]).any():
                raise ValueError("Unexpected level layout")
            cursor = x + cfg["badge_width"]
            if not orange[x:cursor].all():
                raise ValueError("Missing level badge")
            cell = strip[dy:, x+dx:x+dx+self._badge_digit_width]
            ink = cell >= cfg["digit_min"]
            if not (ink | _between(cell, cfg["background"])).all():
                raise ValueError("Uncertain level")
            digits.append(self._badges[_columns(ink)])
        if (strip[:, cursor:] > cfg["outside_max"]).any() or not digits or digits[0] == "0":
            raise ValueError("Unexpected level layout")
        return int("".join(digits))

    def _wallet_columns(self, title, label, field):
        if not self._title_matches(title):
            raise _MissingInventory("Missing inventory title")
        label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)
        light = label >= self._currency["ink_min"]
        if (_columns(light) != self._currency_label
                or not (light | _between(label, self._currency["background"])).all()):
            raise ValueError("Missing currency label")

        cfg = self._meso
        # Four straight edges, excluding rounded corners. Require neutral white
        # or black in every channel inside the field, including all margins.
        edges = cv2.cvtColor(field, cv2.COLOR_BGR2GRAY)
        if (not _between(edges[[0, -1], 1:-1], cfg["border"]).all()
                or not _between(edges[1:-1, [0, -1]], cfg["border"]).all()):
            raise ValueError("Missing currency border")
        paper = field[1:-1, 1:-1]
        ink = (paper <= cfg["ink_max"]).all(axis=2)
        top, margin = cfg["digit_top"], cfg["right_margin"]
        end = top + cfg["digit_height"]
        if (not (ink | (paper >= cfg["paper_min"]).all(axis=2)).all()
                or ink[:top].any() or ink[:, -margin:].any() or ink[:, 0].any()):
            raise ValueError("Uncertain currency field")
        digits = _columns(ink[top:end, :-margin])
        # The tail of each comma extends below the digit baseline. A compact
        # comma next to a narrow 1 can look like a wider one. Require the
        # entire grid to align, including exactly three digits after each mark.
        tails = _columns(ink[end:])
        group_width = 3*self._balance_width + 2*len(self._balance_gap)
        for comma, mark in self._separators:
            tail = bytearray(ink.shape[1])
            i = digits.find(comma)
            while i >= 0:
                tail[i:i+len(comma)] = mark
                i = digits.find(comma, i + len(comma))
            if tails != tail:
                continue
            token = _align_wallet(digits, self._balance_width, self._balance_gap, comma)
            first, *groups = token.split(comma)
            if len(first) <= group_width and all(len(g) == group_width for g in groups):
                return token, comma
        raise ValueError("Invalid currency separator or grouping")

    def _read_meso(self, title, label, field):
        token, comma = self._wallet_columns(title, label, field)
        return _amount(token, self._balance_digits, self._balance_gap, comma)
