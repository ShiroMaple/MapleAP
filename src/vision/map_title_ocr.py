"""Lightweight local map-title OCR backed by macOS Vision via PyObjC."""

from __future__ import annotations

from collections.abc import Mapping
import re
import sys
import threading
from typing import Any, Optional, Tuple

import cv2
import numpy as np

_VISION_BUNDLE_PATH = "/System/Library/Frameworks/Vision.framework"
_MIN_INK_RATIO = 0.01
_MAX_INK_RATIO = 0.5
_MIN_CONFIDENCE = 0.8
_UPSCALE = 4
_PAD_PX = 20
_RECOGNITION_LEVEL_ACCURATE = 0
_ALLOWED_TITLE_RE = re.compile(r"^[A-Za-z0-9 '.,:&()/\-]+$")

_LOAD_LOCK = threading.Lock()
_OCR_LOCK = threading.Lock()
_VISION_CLASSES: Optional[Tuple[Any, Any, Any, Any]] = None
_VISION_LOAD_FAILED = False


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _extract_title_roi(crop: Any, cfg: Any) -> Optional[Tuple[np.ndarray, int]]:
    """Validate inputs and crop the configured minimap title region."""
    if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
        return None
    if not isinstance(cfg, Mapping):
        return None
    box = cfg.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    x, y, width, height = box
    if not all(_is_strict_int(value) for value in (x, y, width, height)):
        return None
    brightness_raw = cfg.get("brightness_min")
    if not _is_strict_int(brightness_raw) or not 0 <= brightness_raw <= 255:
        return None
    mh, mw = crop.shape[:2]
    right = x + width
    right_inset = cfg.get("right_inset")
    if right_inset is not None:
        if not _is_strict_int(right_inset) or right_inset < 0:
            return None
        right = min(right, mw - right_inset)
    if min(x, y) < 0 or min(width, height) <= 0 or not x < right <= mw or y + height > mh:
        return None
    roi = np.ascontiguousarray(crop[y : y + height, x:right])
    if roi.size == 0:
        return None
    return roi, brightness_raw


def _prepare_ocr_image(roi: np.ndarray, brightness_min: int) -> Optional[np.ndarray]:
    """Filter empty/occluded crops using ``brightness_min`` and upscale for Vision."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    ink_ratio = float((gray >= brightness_min).mean())
    if not _MIN_INK_RATIO < ink_ratio < _MAX_INK_RATIO:
        return None
    bg = tuple(int(v) for v in np.median(roi.reshape(-1, 3), axis=0))
    upscaled = cv2.resize(roi, None, fx=_UPSCALE, fy=_UPSCALE, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(
        upscaled,
        _PAD_PX,
        _PAD_PX,
        _PAD_PX,
        _PAD_PX,
        cv2.BORDER_CONSTANT,
        value=bg,
    )


def _load_vision() -> Optional[Tuple[Any, Any, Any, Any]]:
    """Lazily load Vision classes via ``objc.loadBundle`` and ``objc.lookUpClass``."""
    global _VISION_CLASSES, _VISION_LOAD_FAILED
    if sys.platform != "darwin" or _VISION_LOAD_FAILED:
        return None
    if _VISION_CLASSES is not None:
        return _VISION_CLASSES
    with _LOAD_LOCK:
        if _VISION_LOAD_FAILED:
            return None
        if _VISION_CLASSES is not None:
            return _VISION_CLASSES
        try:
            import Foundation  # type: ignore[import-not-found]
            import objc  # type: ignore[import-not-found]

            bundle = objc.loadBundle(
                "Vision",
                {},
                bundle_path=_VISION_BUNDLE_PATH,
                scan_classes=False,
            )
            if bundle is None:
                _VISION_LOAD_FAILED = True
                return None
            objc.registerMetaDataForSelector(
                b"VNImageRequestHandler",
                b"performRequests:error:",
                {
                    "arguments": {
                        3: {
                            "type": b"^@",
                            "type_modifier": objc._C_OUT,
                            "null_accepted": True,
                        }
                    }
                },
            )
            req_cls = objc.lookUpClass("VNRecognizeTextRequest")
            handler_cls = objc.lookUpClass("VNImageRequestHandler")
        except Exception:
            _VISION_LOAD_FAILED = True
            return None
        _VISION_CLASSES = (objc, Foundation, req_cls, handler_cls)
        return _VISION_CLASSES


def _run_vision_ocr(image_bgr: np.ndarray) -> Optional[list[Tuple[str, float, float, float, float]]]:
    """Run macOS Vision text recognition and return ``(text, conf, x, y_center, height)`` items."""
    loaded = _load_vision()
    if loaded is None:
        return None
    objc, Foundation, req_cls, handler_cls = loaded
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        return None
    raw = buf.tobytes()
    with _OCR_LOCK:
        with objc.autorelease_pool():
            try:
                data = Foundation.NSData.dataWithBytes_length_(raw, len(raw))
                handler = handler_cls.alloc().initWithData_options_(data, None)
                request = req_cls.alloc().init()
                request.setRecognitionLevel_(_RECOGNITION_LEVEL_ACCURATE)
                request.setUsesLanguageCorrection_(False)
                request.setRecognitionLanguages_(["en-US"])
                performed, _error = handler.performRequests_error_([request], None)
                if not performed:
                    return None
                observations = request.results() or []
                items: list[Tuple[str, float, float, float, float]] = []
                for obs in observations:
                    cands = obs.topCandidates_(1)
                    if not cands:
                        return None
                    cand = cands[0]
                    text = str(cand.string())
                    conf = float(cand.confidence())
                    bb = obs.boundingBox()
                    x = float(bb.origin.x)
                    h = float(bb.size.height)
                    y_center = float(bb.origin.y) + h * 0.5
                    items.append((text, conf, x, y_center, h))
                return items
            except Exception:
                return None


def _assemble_title(items: list[Tuple[str, float, float, float, float]]) -> Optional[str]:
    """Join observations top-to-bottom, left-to-right, returning ``None`` when uncertain."""
    if not items:
        return None
    cleaned: list[Tuple[str, float, float, float]] = []
    for text, conf, x, y_center, h in items:
        if not np.isfinite(conf) or conf < _MIN_CONFIDENCE:
            return None
        norm = " ".join(text.split())
        if not norm:
            continue
        cleaned.append((norm, x, y_center, max(h, 0.0)))
    if not cleaned:
        return None
    # Vision boundingBox origin is bottom-left, so higher y_center is higher on screen.
    cleaned.sort(key=lambda item: (-item[2], item[1]))
    lines: list[list[Tuple[str, float, float, float]]] = []
    for item in cleaned:
        if lines:
            prev_y = lines[-1][0][2]
            prev_h = lines[-1][0][3]
            ref_h = min(prev_h, item[3]) if min(prev_h, item[3]) > 0.0 else max(prev_h, item[3])
            if ref_h > 0.0 and abs(prev_y - item[2]) <= ref_h * 0.5:
                lines[-1].append(item)
                continue
        lines.append([item])
    ordered_parts: list[str] = []
    for line in lines:
        line.sort(key=lambda item: item[1])
        ordered_parts.append(" ".join(item[0] for item in line))
    title = " ".join(" ".join(ordered_parts).split())
    if not title or not any(ch.isalpha() for ch in title) or _ALLOWED_TITLE_RE.fullmatch(title) is None:
        return None
    return title


def read_title(crop: np.ndarray, cfg: Mapping[str, Any]) -> Optional[str]:
    """Read the minimap map title from a full BGR minimap crop using ``map_title`` config."""
    extracted = _extract_title_roi(crop, cfg)
    if extracted is None:
        return None
    roi, brightness_min = extracted
    prepared = _prepare_ocr_image(roi, brightness_min)
    if prepared is None:
        return None
    items = _run_vision_ocr(prepared)
    if items is None:
        return None
    return _assemble_title(items)
