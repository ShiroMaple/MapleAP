"""Read potion counts only from explicitly calibrated Profile regions."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from math import isfinite
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import threading

import cv2
import numpy as np

from src.core.image_io import read_image
from src.core.paths import resolve_resource_path
from src.decision.resources import INVENTORY_MAX_AGE, Inventory
from src.vision.stat_checker import run_ocr_on_frame

logger = logging.getLogger("MSAP.Vision.PotionStock")
_DIGITS = re.compile(r"(?:0|[1-9][0-9]{0,8})\Z")


@dataclass(frozen=True)
class Region:
    left: int
    top: int
    width: int
    height: int

    @classmethod
    def read(cls, values, frame_size: tuple[int, int]) -> Region:
        if not isinstance(values, (list, tuple)) or len(values) != 4 or any(type(v) is not int for v in values):
            raise ValueError("Region must contain four integer pixel values")
        left, top, width, height = values
        if left < 0 or top < 0 or width <= 0 or height <= 0:
            raise ValueError("Region origin and size must fit the calibrated frame")
        if left + width > frame_size[0] or top + height > frame_size[1]:
            raise ValueError("Region is outside the calibrated frame")
        return cls(left, top, width, height)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.top:self.top + self.height, self.left:self.left + self.width]


@dataclass(frozen=True)
class Marker:
    region: Region
    image: np.ndarray
    min_similarity: float

    def matches(self, frame: np.ndarray) -> bool:
        error = float(cv2.absdiff(self.region.crop(frame), self.image).mean()) / 255
        return 1 - error >= self.min_similarity


@dataclass(frozen=True)
class Slot:
    item: Marker
    quantity: Region
    exhausted: Marker | None = None
    ocr_zero: bool = False
    positive_fallback: bool = False

    def read(self, frame: np.ndarray, ocr, min_confidence: float, prepare, prepare_positive=None) -> int | None:
        explicitly_empty = self.exhausted is not None and self.exhausted.matches(frame)
        if not self.item.matches(frame):
            return 0 if explicitly_empty else None

        crop = self.quantity.crop(frame)

        def read_count(process):
            boxes = list(ocr(process(crop)))
            if len(boxes) == 1 and boxes[0].score >= min_confidence:
                digits = boxes[0].text.strip()
                if _DIGITS.fullmatch(digits):
                    return int(digits)
            return None

        count = read_count(prepare)
        if explicitly_empty:
            return 0 if count is None or count == 0 else None
        if count is None and self.positive_fallback and prepare_positive is not None:
            return read_count(prepare_positive) or None
        return count if count != 0 or self.ocr_zero else None


@dataclass(frozen=True)
class QuantityOCR:
    color_ranges: tuple
    scale: int
    positive_min_brightness: int | None = None
    positive_scale: int = 1
    positive_width: int | None = None

    @classmethod
    def from_profile(cls, raw: dict) -> QuantityOCR:
        colors = raw["foreground_rgb"]
        tolerance = raw["color_tolerance"]
        scale = raw["scale"]
        if type(tolerance) is not int or not 0 <= tolerance <= 255:
            raise ValueError("Quantity color tolerance must be a byte")
        if type(scale) is not int or not 1 <= scale <= 8:
            raise ValueError("Quantity OCR scale must be an integer from 1 to 8")
        if not isinstance(colors, list) or not colors:
            raise ValueError("Configure at least one quantity foreground color")

        ranges = []
        for color in colors:
            if len(color) != 3 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
                raise ValueError("Quantity colors must contain three RGB bytes")
            bgr = color[::-1]
            lower = tuple(max(0, channel - tolerance) for channel in bgr)
            upper = tuple(min(255, channel + tolerance) for channel in bgr)
            ranges.append((lower, upper))
        positive = raw.get("positive_min_brightness")
        positive_scale = raw.get("positive_scale", scale)
        if positive is not None and (type(positive) is not int or not 1 <= positive <= 255):
            raise ValueError("Quantity brightness threshold must be a positive byte")
        if type(positive_scale) is not int or not 1 <= positive_scale <= 8:
            raise ValueError("Positive quantity OCR scale must be an integer from 1 to 8")
        width = raw.get("positive_width")
        if width is not None and (type(width) is not int or width <= 0):
            raise ValueError("Positive OCR width must be a positive integer")
        return cls(tuple(ranges), scale, positive, positive_scale, width)

    def prepare(self, crop: np.ndarray) -> np.ndarray:
        ink = np.zeros(crop.shape[:2], dtype=np.uint8)
        for lower, upper in self.color_ranges:
            ink |= cv2.inRange(crop, lower, upper)
        return self._enlarge(ink, self.scale)

    def prepare_positive(self, crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop[:, :self.positive_width], cv2.COLOR_BGR2GRAY)
        ink = cv2.inRange(gray, self.positive_min_brightness, 255)
        return self._enlarge(ink, self.positive_scale)

    @staticmethod
    def _enlarge(ink: np.ndarray, scale: int) -> np.ndarray:
        text = cv2.resize(255 - ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        margin = 10
        padded = cv2.copyMakeBorder(text, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
        return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


@dataclass(frozen=True)
class Calibration:
    size: tuple[int, int]
    layout: Marker
    hp: Slot | None
    mp: Slot | None
    min_ocr_confidence: float
    quantity_ocr: QuantityOCR | None = None

    def read(self, frame: np.ndarray, ocr) -> tuple[int | None, int | None]:
        if frame.shape != (self.size[1], self.size[0], 3) or frame.dtype != np.uint8:
            return None, None
        if not self.layout.matches(frame):
            return None, None
        prepare = self.quantity_ocr.prepare if self.quantity_ocr is not None else lambda crop: crop
        prepare_positive = None
        if self.quantity_ocr is not None and self.quantity_ocr.positive_min_brightness is not None:
            prepare_positive = self.quantity_ocr.prepare_positive
        return (
            self.hp.read(frame, ocr, self.min_ocr_confidence, prepare, prepare_positive) if self.hp else None,
            self.mp.read(frame, ocr, self.min_ocr_confidence, prepare, prepare_positive) if self.mp else None,
        )

    @classmethod
    def from_profile(cls, profile: str, settings: dict, potion_keys: tuple[str, str]) -> Calibration:
        if not profile or profile in (".", "..") or Path(profile).name != profile:
            raise ValueError("Invalid Profile name")
        raw_size = settings["frame_size"]
        if len(raw_size) != 2 or any(type(n) is not int or n <= 0 for n in raw_size):
            raise ValueError("frame_size must contain the calibrated width and height")
        size = tuple(raw_size)
        root = Path("assets/templates/profiles") / profile

        def score(value) -> float:
            number = float(value)
            if not 0 < number <= 1:
                raise ValueError("Recognition confidence must be above 0 and at most 1")
            return number

        def marker(raw: dict) -> Marker:
            region = Region.read(raw["box"], size)
            name = Path(raw["template"])
            if name.is_absolute() or ".." in name.parts or not name.parts:
                raise ValueError("Marker path must be relative to the active Profile")
            location = resolve_resource_path(str(root / name))
            if not Path(location).is_file():
                raise ValueError(f"Could not locate marker asset {name}")
            image = read_image(location, cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (region.height, region.width):
                raise ValueError(f"Marker {name} must match its calibrated crop dimensions")
            return Marker(region, image, score(raw["min_similarity"]))

        slots = settings["slots"]
        if not isinstance(slots, dict):
            raise ValueError("Expected a mapping of calibrated potion keys")

        def slot(key: str) -> Slot | None:
            raw = slots.get(key.strip().lower())
            if raw is None:
                return None
            if not isinstance(raw, dict):
                raise ValueError(f"Slot {key} must be a mapping")
            empty = raw.get("exhausted")
            ocr_zero = raw.get("ocr_zero", False)
            positive_fallback = raw.get("positive_fallback", False)
            if type(ocr_zero) is not bool or type(positive_fallback) is not bool:
                raise ValueError(f"Slot {key} OCR options must be booleans")
            return Slot(
                marker(raw["item"]), Region.read(raw["quantity_box"], size),
                marker(empty) if empty is not None else None,
                ocr_zero, positive_fallback,
            )

        hp, mp = (slot(key) for key in potion_keys)
        quantity_settings = settings.get("quantity_ocr")
        quantity_ocr = QuantityOCR.from_profile(quantity_settings) if quantity_settings is not None else None
        return cls(size, marker(settings["layout"]), hp, mp, score(settings["min_ocr_confidence"]), quantity_ocr)


class PotionStockMonitor:
    """Corroborate readings from distinct frames without stalling the engine."""

    def __init__(self, ocr=run_ocr_on_frame) -> None:
        self._ocr = ocr
        self._identity = None
        self._generation = 0
        self._calibration: Calibration | None = None
        self._worker: threading.Thread | None = None
        self._results: SimpleQueue = SimpleQueue()
        self._observed: tuple[tuple, Inventory] | None = None
        self._streaks = (0, 0)
        self._previous_counts = (None, None)
        self._last_sequence = -1
        self._last_capture = float("-inf")
        self._interval = 0.5
        self._last_sample_at = float("-inf")

    def reset(self) -> None:
        self._identity = None
        self._generation += 1
        self._calibration = None
        self._observed = None
        self._previous_counts = (None, None)
        self._streaks = (0, 0)
        self._last_sequence = -1
        self._last_capture = float("-inf")
        self._last_sample_at = float("-inf")

    def _collect(self) -> None:
        try:
            generation, captured_at, counts = self._results.get_nowait()
        except Empty:
            return
        if generation != self._generation:
            return
        if captured_at - self._last_sample_at > 2 * self._interval:
            self._streaks = (0, 0)
        self._last_sample_at = captured_at
        # An ambiguous read breaks corroboration for that slot.
        self._streaks = tuple(
            streak + 1 if count is not None and count == previous else int(count is not None)
            for count, previous, streak in zip(counts, self._previous_counts, self._streaks)
        )
        self._previous_counts = counts
        hp, mp = (count if streak >= 2 else None for count, streak in zip(counts, self._streaks))
        self._observed = (
            (self._identity, Inventory(captured_at, hp, mp))
            if hp is not None or mp is not None else None
        )

    def current(self, identity: tuple, now: float) -> Inventory | None:
        observed = self._observed
        if observed is None:
            return None
        source, inventory = observed
        if source != identity or not 0 <= now - inventory.captured_at <= INVENTORY_MAX_AGE:
            return None
        return inventory

    def observe(
        self,
        frame: np.ndarray,
        *,
        profile: str,
        window_id: int,
        sequence: int,
        captured_at: float,
        settings: dict | None,
        potion_keys: tuple[str, str],
    ) -> Inventory | None:
        if not settings:
            if self._identity is not None:
                self.reset()
            return None
        identity = (profile, window_id, frame.shape, settings, potion_keys)
        if identity != self._identity:
            self.reset()
            self._identity = identity
            try:
                if not isinstance(settings, dict):
                    raise ValueError("Expected a mapping")
                self._interval = float(settings.get("sample_period_seconds", 0.5))
                if not isfinite(self._interval) or self._interval <= 0:
                    raise ValueError("Sample period must be finite and positive")
                calibration = Calibration.from_profile(profile, settings, potion_keys)
                if calibration.hp is not None or calibration.mp is not None:
                    self._calibration = calibration
            except (KeyError, TypeError, ValueError, OSError) as exc:
                logger.warning("Potion stock calibration unavailable for %s: %s", profile, exc)

        self._collect()
        calibration = self._calibration
        if (
            calibration is not None
            and window_id > 0
            and sequence > self._last_sequence
            and captured_at - self._last_capture >= self._interval
            and (self._worker is None or not self._worker.is_alive())
        ):
            self._last_sequence, self._last_capture = sequence, captured_at
            generation = self._generation

            def scan():
                try:
                    counts = calibration.read(frame, self._ocr)
                except Exception:
                    logger.exception("Potion stock recognition failed")
                    counts = (None, None)
                self._results.put((generation, captured_at, counts))

            self._worker = threading.Thread(target=scan, name="PotionStockOCR", daemon=True)
            self._worker.start()
        return self.current(identity, captured_at)
