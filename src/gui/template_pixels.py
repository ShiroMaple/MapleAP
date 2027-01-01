"""Offline cutouts and visual comparisons for the template editor.

These operations use source pixels only. In particular a visual comparison is
not a live detector score or evidence that a template works on a client.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_pose(path: str, background_bgr=None) -> np.ndarray:
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is not None and image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Invalid template PNG: {path}")
    result = bgra(image)
    if background_bgr is not None:
        # Some original PNGs use an opaque color key. Only use the source
        # library's declared color, independent of the active GUI version.
        if len(background_bgr) != 3:
            raise ValueError("Invalid template background")
        result[np.all(result[..., :3] == background_bgr, axis=2), 3] = 0
    return result


def bgra(image: np.ndarray) -> np.ndarray:
    if image.shape[2] == 4:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)


def cutout(crop: np.ndarray, method: str, tolerance: int) -> np.ndarray:
    """Start with original alpha, GrabCut, or a border-connected color key.

    The tolerance is chosen in the editor on the actual image. Never infer a
    version's own transparent key from the RGB values of another version.
    """
    sprite = bgra(crop)
    if method == "raw" or (method == "auto" and np.any(sprite[..., 3] != 255)):
        return sprite
    h, w = sprite.shape[:2]
    if min(h, w) < 3:
        raise ValueError("Select a larger area")
    bgr = np.ascontiguousarray(sprite[..., :3])
    if method == "auto" and min(h, w) >= 5 and (h - 2) * (w - 2) >= 5:
        # Classify a reduced crop for large inputs, keep the source resolution.
        scale = min(1.0, 512 / max(h, w))
        if scale < 1 and min(h, w) * scale >= 5:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rows, cols = bgr.shape[:2]
        mask = np.zeros((rows, cols), np.uint8)
        cv2.grabCut(bgr, mask, (1, 1, cols - 2, rows - 2), None, None, 3, cv2.GC_INIT_WITH_RECT)
        keep = cv2.resize(mask & 1, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        # Remove only pixels connected to a border with a similar color.
        mask = np.zeros((h + 2, w + 2), np.uint8)
        diff = (tolerance,) * 3
        for side in ([(x, y) for x in range(w) for y in (0, h - 1)],
                     [(x, y) for y in range(1, h - 1) for x in (0, w - 1)]):
            for x, y in side:
                if not mask[y + 1, x + 1]:
                    cv2.floodFill(bgr, mask, (x, y), (0, 0, 0), diff, diff,
                                  cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | 4)
        keep = mask[1:-1, 1:-1] == 0
    sprite[..., 3] *= keep
    return sprite


def foreground(sprite: np.ndarray) -> np.ndarray:
    """Return the tight, non-empty foreground in original (unscaled) pixels."""
    x, y, w, h = cv2.boundingRect(np.ascontiguousarray(sprite[..., 3]))
    if not w:
        raise ValueError("Empty foreground")
    return sprite[y:y+h, x:x+w]


def encode_pose(sprite: np.ndarray) -> bytes:
    # Preserve one transparent margin even if the first pixel is foreground.
    # TemplateLibrary applies the correct profile-specific RGB to that margin.
    trimmed = cv2.copyMakeBorder(foreground(sprite), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    ok, data = cv2.imencode(".png", trimmed)
    if not ok:
        raise ValueError("PNG encoding failed")
    return data.tobytes()


def hunger_crop(sprite: np.ndarray) -> np.ndarray:
    """Preserve the entire native ROI. PetFeed does not support alpha masking."""
    if min(sprite.shape[:2]) < 3 or not np.all(sprite[..., 3] == 255):
        raise ValueError("Select an opaque pet rectangle at least 3 × 3")
    gray = cv2.cvtColor(sprite, cv2.COLOR_BGRA2GRAY)
    if not gray.std():
        raise ValueError("Select a non-uniform pet rectangle")
    return gray


def encode_hunger(sprite: np.ndarray) -> bytes:
    hunger_crop(sprite)
    ok, data = cv2.imencode(".png", sprite[..., :3])
    if not ok:
        raise ValueError("PNG encoding failed")
    return data.tobytes()


def match_hunger(frame: np.ndarray, sprite: np.ndarray) -> tuple[float, tuple[int, int, int, int]]:
    """Preview the same grayscale correlation and mirror used by PetFeed."""
    tile = hunger_crop(sprite)
    h, w = tile.shape
    if h > frame.shape[0] or w > frame.shape[1]:
        raise ValueError("Template exceeds frame dimensions")
    canvas = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    values = [cv2.minMaxLoc(cv2.matchTemplate(canvas, pose, cv2.TM_CCOEFF_NORMED))
              for pose in (tile, tile[:, ::-1])]
    _, score, _, (x, y) = max(values, key=lambda result: result[1])
    return score, (x, y, w, h)


def thumbnail(sprite: np.ndarray, side: int = 32) -> np.ndarray:
    """Aspect-preserving, premultiplied thumbnail for transparent comparisons."""
    img = foreground(sprite)
    h, w = img.shape[:2]
    scale = side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_NEAREST)
    h, w = small.shape[:2]
    x, y = (side - w) // 2, (side - h) // 2
    thumb = np.zeros((side, side, 4), dtype=np.float32)
    thumb[y:y+h, x:x+w] = small / 255.0
    thumb[..., :3] *= thumb[..., 3:]
    return thumb


def _monochrome(bgr: np.ndarray) -> bool:
    return np.array_equal(bgr[..., 0], bgr[..., 1]) and np.array_equal(bgr[..., 1], bgr[..., 2])


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Score shape overlap discounted by the mean color error in the overlap."""
    common = np.minimum(a[..., 3], b[..., 3])
    union = np.maximum(a[..., 3], b[..., 3])
    if _monochrome(b):
        delta = np.abs(cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY) - b[..., 0])
    else:
        delta = np.abs(a[..., :3] - b[..., :3]).mean(axis=2)
    return float(((1 - delta) * common).sum() / union.sum())


def best_match(frame: np.ndarray, sprite: np.ndarray) -> tuple[float, tuple[int, int, int, int]]:
    """One best native-size location, based on masked color RMS error."""
    img = foreground(sprite)
    h, w = img.shape[:2]
    if h > frame.shape[0] or w > frame.shape[1]:
        raise ValueError("Template exceeds frame dimensions")
    mask = (img[..., 3] > 0).astype(np.uint8)
    n = np.count_nonzero(mask)
    scene = frame[..., :3]
    if _monochrome(img):
        # Older item PNGs only carry luminance. Compare them to the same
        # channel of the color scene instead of penalizing saturation.
        scene = cv2.cvtColor(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    best = None
    for colors, alpha in ((img[..., :3], mask), (img[:, ::-1, :3], mask[:, ::-1])):
        err = cv2.matchTemplate(scene, colors, cv2.TM_SQDIFF, mask=alpha)
        _, _, (x, y), _ = cv2.minMaxLoc(err)
        # Recompute the winning error in float to avoid FFT roundoff.
        diff = scene[y:y+h, x:x+w].astype(np.float32) - colors
        rms = np.sqrt(np.sum(diff ** 2 * alpha[..., None]) / (3 * n))
        score = 1 - float(rms) / 255.0
        if best is None or score > best[0]:
            best = score, (x, y, w, h)
    return best
