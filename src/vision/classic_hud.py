"""Read bottom HUD identity, level, HP/MP, minimap title, and player marker for classic_cn.

All coordinates and thresholds come from the active profile mapping; no player names,
map names, or pixel coordinates are hardcoded here. OCR calls share
``src.vision.stat_checker._get_ocr_engine`` and ``_OCR_LOCK`` so inference stays serialized.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
import re
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.vision import stat_checker
from src.vision.health import parse_hud_bar_numbers_from_boxes

logger = logging.getLogger("MSAP.Vision.ClassicHud")

_LEVEL_RE = re.compile(r"^\d{1,3}$")


def _empty_hud() -> dict[str, Any]:
    return {
        "job_text": "",
        "job": "",
        "name": "",
        "level": None,
        "hp": None,
        "mp": None,
        "hp_now": None,
        "hp_max": None,
        "mp_now": None,
        "mp_max": None,
        "map_name": "",
        "marker": None,
    }


def _as_box(raw: Any) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    vals: list[int] = []
    for item in raw:
        if type(item) is not int:
            return None
        vals.append(item)
    x, y, w, h = vals
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def _as_size(raw: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    w, h = raw
    if type(w) is not int or type(h) is not int or w <= 0 or h <= 0:
        return None
    return (w, h)


def _crop(frame: np.ndarray, box: Optional[Tuple[int, int, int, int]]) -> Optional[np.ndarray]:
    if box is None:
        return None
    x, y, w, h = box
    fh, fw = frame.shape[:2]
    if x + w > fw or y + h > fh:
        return None
    roi = frame[y : y + h, x : x + w]
    return roi if roi.size > 0 else None


def _normalize_client_frame(frame: Any, profile: Mapping[str, Any]) -> Optional[np.ndarray]:
    """Return the native client-area BGR frame for either client or full native window captures."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or frame.size == 0
    ):
        return None
    vision = profile.get("vision")
    if not isinstance(vision, Mapping):
        return None
    id_cfg = vision.get("player_identity")
    if not isinstance(id_cfg, Mapping):
        return None
    det_cfg = vision.get("detection")
    app_cfg = det_cfg.get("mob_appearance") if isinstance(det_cfg, Mapping) else None
    client_size = _as_size(id_cfg.get("frame_size")) or (
        _as_size(app_cfg.get("frame_size")) if isinstance(app_cfg, Mapping) else None
    )
    if client_size is None:
        return None
    cw, ch = client_size
    fh, fw = frame.shape[:2]
    if (fw, fh) == (cw, ch):
        return frame
    native_size = _as_size(id_cfg.get("native_window_size"))
    offset = id_cfg.get("client_offset")
    if native_size is None or not isinstance(offset, (list, tuple)) or len(offset) != 2:
        return None
    ox, oy = offset
    if type(ox) is not int or type(oy) is not int or ox < 0 or oy < 0:
        return None
    nw, nh = native_size
    if (fw, fh) != (nw, nh) or ox + cw > nw or oy + ch > nh:
        return None
    return frame[oy : oy + ch, ox : ox + cw]


def _run_ocr(image: np.ndarray, *, use_det: bool = True) -> list[stat_checker.OcrTextBox]:
    """Serialize OCR through ``stat_checker._get_ocr_engine`` and ``stat_checker._OCR_LOCK``."""
    if image is None or image.size == 0:
        return []
    with stat_checker._OCR_LOCK:
        engine = stat_checker._get_ocr_engine()
        raw, _ = engine(image, use_det=use_det, use_cls=False, use_rec=True)
    if not raw:
        return []
    boxes: list[stat_checker.OcrTextBox] = []
    for item in raw:
        if not item or len(item) < 3:
            continue
        poly, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        if poly is None:
            continue
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        boxes.append(
            stat_checker.OcrTextBox(
                text=text,
                score=score,
                x1=min(xs),
                y1=min(ys),
                x2=max(xs),
                y2=max(ys),
            )
        )
    return boxes


def _upscale_with_pad(crop: np.ndarray, scale: float, pad_px: int, bg_bgr: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    if bg_bgr is None:
        med = np.median(crop.reshape(-1, 3), axis=0)
        bg_bgr = (int(med[0]), int(med[1]), int(med[2]))
    padded = cv2.copyMakeBorder(crop, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=bg_bgr) if pad_px > 0 else crop
    if scale > 1.0:
        return cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return padded


def _join_boxes(boxes: Sequence[stat_checker.OcrTextBox], min_conf: float) -> str:
    kept = [b for b in boxes if np.isfinite(b.score) and b.score >= min_conf and b.text.strip()]
    if not kept:
        return ""
    kept.sort(key=lambda b: (b.cy, b.x1))
    lines: list[list[stat_checker.OcrTextBox]] = []
    for box in kept:
        if lines:
            ref = lines[-1][0]
            ref_h = max(1.0, min(ref.y2 - ref.y1, box.y2 - box.y1))
            if abs(ref.cy - box.cy) <= ref_h * 0.6:
                lines[-1].append(box)
                continue
        lines.append([box])
    parts: list[str] = []
    for line in lines:
        line.sort(key=lambda b: b.x1)
        joined = " ".join(b.text.strip() for b in line if b.text.strip())
        if joined:
            parts.append(joined)
    return " ".join(parts).strip()


def _has_dark_hud_text(crop: np.ndarray, cfg: Mapping[str, Any]) -> bool:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bg_max = float(cfg.get("bg_max_gray", 125.0))
    if float(np.median(gray)) > bg_max:
        return False
    glyph_min = float(cfg.get("glyph_min", 150.0))
    ink_ratio = float((gray >= glyph_min).mean())
    min_ratio = float(cfg.get("min_ink_ratio", 0.005))
    max_ratio = float(cfg.get("max_ink_ratio", 0.55))
    return min_ratio <= ink_ratio <= max_ratio


def _trim_name_trailing_artifacts(crop: np.ndarray, cfg: Mapping[str, Any]) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    glyph_min = float(cfg.get("glyph_min", 150.0))
    cols = np.flatnonzero((gray >= glyph_min).any(axis=0))
    if cols.size == 0:
        return None
    max_gap = int(cfg.get("max_glyph_gap", 5))
    gaps = np.flatnonzero(np.diff(cols) > max_gap + 1)
    end_col = int(cols[gaps[0]]) + 1 if gaps.size else int(cols[-1]) + 1
    start_col = int(cols[0])
    pad = max(0, int(cfg.get("ocr_pad_px", 4)))
    x1 = max(0, start_col - pad)
    x2 = min(crop.shape[1], end_col + pad)
    return crop[:, x1:x2] if x2 > x1 else None


def _read_identity(client: np.ndarray, id_cfg: Mapping[str, Any]) -> Tuple[str, str, str]:
    job_text = ""
    job_id = ""
    name = ""
    min_conf = float(id_cfg.get("ocr_confidence", 0.80))
    pad_px = max(0, int(id_cfg.get("ocr_pad_px", 4)))

    job_crop = _crop(client, _as_box(id_cfg.get("job_box")))
    if job_crop is not None and _has_dark_hud_text(job_crop, id_cfg):
        job_scale = float(id_cfg.get("ocr_scale", 3.0))
        img = _upscale_with_pad(job_crop, job_scale, pad_px)
        job_text = _join_boxes(_run_ocr(img, use_det=True), min_conf)
        labels = id_cfg.get("job_labels")
        if job_text and isinstance(labels, Mapping):
            key = job_text.strip().casefold()
            for names in (labels, id_cfg.get("english_labels")):
                if isinstance(names, Mapping):
                    job_id = next((str(k) for k, v in names.items()
                                   if k in labels and str(v).strip().casefold() == key), "")
                    if job_id:
                        break

    name_crop = _crop(client, _as_box(id_cfg.get("name_box")))
    if name_crop is not None and _has_dark_hud_text(name_crop, id_cfg):
        trimmed = _trim_name_trailing_artifacts(name_crop, id_cfg)
        if trimmed is not None:
            name_scale = float(id_cfg.get("name_ocr_scale", id_cfg.get("ocr_scale", 4.0)))
            img = _upscale_with_pad(trimmed, name_scale, pad_px)
            raw_name = _join_boxes(_run_ocr(img, use_det=True), min_conf).replace(" ", "")
            pattern = str(id_cfg.get("name_pattern", r"^[\w\u4e00-\u9fff]+$"))
            if raw_name and re.fullmatch(pattern, raw_name):
                name = raw_name

    return job_text, job_id, name


def _read_level(client: np.ndarray, id_cfg: Mapping[str, Any]) -> Optional[int]:
    crop = _crop(client, _as_box(id_cfg.get("level_box")))
    badge_hsv = id_cfg.get("level_badge_hsv")
    if crop is None or not isinstance(badge_hsv, Mapping):
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lower = (int(badge_hsv.get("h_min", 8)), int(badge_hsv.get("s_min", 140)), int(badge_hsv.get("v_min", 140)))
    upper = (int(badge_hsv.get("h_max", 26)), int(badge_hsv.get("s_max", 255)), int(badge_hsv.get("v_max", 255)))
    orange = cv2.inRange(hsv, lower, upper)
    min_pixels = int(id_cfg.get("level_badge_min_pixels", 40))
    if int(cv2.countNonZero(orange)) < min_pixels:
        return None
    ys, xs = np.where(orange > 0)
    x1 = max(0, int(xs.min()) - 1)
    x2 = min(crop.shape[1], int(xs.max()) + 2)
    y1 = max(0, int(ys.min()) - 1)
    y2 = min(crop.shape[0], int(ys.max()) + 2)
    badge_hsv_roi = hsv[y1:y2, x1:x2]
    if badge_hsv_roi.size == 0:
        return None
    white_s_max = int(id_cfg.get("level_white_s_max", 100))
    white_v_min = int(id_cfg.get("level_white_v_min", 180))
    white_mask = (badge_hsv_roi[:, :, 1] <= white_s_max) & (badge_hsv_roi[:, :, 2] >= white_v_min)
    white_count = int(np.count_nonzero(white_mask))
    min_white = int(id_cfg.get("level_white_min_pixels", 6))
    max_white_ratio = float(id_cfg.get("level_white_max_ratio", 0.70))
    if white_count < min_white or (white_count / float(white_mask.size)) > max_white_ratio:
        return None
    bw = np.where(white_mask, 0, 255).astype(np.uint8)
    pad_px = max(0, int(id_cfg.get("level_pad_px", 6)))
    scale = float(id_cfg.get("level_ocr_scale", 5.0))
    prepared = _upscale_with_pad(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR), scale, pad_px, bg_bgr=(255, 255, 255))
    min_conf = float(id_cfg.get("level_ocr_confidence", 0.85))
    text = _join_boxes(_run_ocr(prepared, use_det=True), min_conf).replace(" ", "")
    if not _LEVEL_RE.fullmatch(text):
        return None
    value = int(text)
    lv_range = id_cfg.get("level_range")
    if isinstance(lv_range, (list, tuple)) and len(lv_range) == 2:
        lo, hi = int(lv_range[0]), int(lv_range[1])
        if not (lo <= value <= hi):
            return None
    return value


def _bar_frame_valid(client: np.ndarray, box: Tuple[int, int, int, int], bar_cfg: Mapping[str, Any]) -> bool:
    x, y, w, h = box
    fh, fw = client.shape[:2]
    if x < 2 or y < 2 or x + w + 2 > fw or y + h + 2 > fh:
        return False
    white_min = float(bar_cfg.get("frame_border_white_min", 200.0))
    dark_max = float(bar_cfg.get("frame_border_dark_max", 45.0))
    frac = float(bar_cfg.get("frame_border_fraction", 0.85))
    gray_top_white = cv2.cvtColor(client[y - 1 : y, x : x + w], cv2.COLOR_BGR2GRAY)
    gray_bot_white = cv2.cvtColor(client[y + h : y + h + 1, x : x + w], cv2.COLOR_BGR2GRAY)
    gray_top_dark = cv2.cvtColor(client[y - 2 : y - 1, x : x + w], cv2.COLOR_BGR2GRAY)
    gray_bot_dark = cv2.cvtColor(client[y + h + 1 : y + h + 2, x : x + w], cv2.COLOR_BGR2GRAY)
    return (
        float((gray_top_white >= white_min).mean()) >= frac
        and float((gray_bot_white >= white_min).mean()) >= frac
        and float((gray_top_dark <= dark_max).mean()) >= frac
        and float((gray_bot_dark <= dark_max).mean()) >= frac
    )


def _measure_bar_pct(
    client: np.ndarray,
    box: Optional[Tuple[int, int, int, int]],
    hsv_ranges: Any,
    bar_cfg: Mapping[str, Any],
) -> Optional[float]:
    if box is None or not _bar_frame_valid(client, box, bar_cfg):
        return None
    crop = _crop(client, box)
    if crop is None or not isinstance(hsv_ranges, list) or not hsv_ranges:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for rng in hsv_ranges:
        if not isinstance(rng, (list, tuple)) or len(rng) != 6:
            continue
        h0, s0, v0, h1, s1, v1 = (int(v) for v in rng)
        part = cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
        mask = cv2.bitwise_or(mask, part)
    filled = int(np.count_nonzero(np.max(mask > 0, axis=0)))
    return round(max(0.0, min(100.0, (filled / float(box[2])) * 100.0)), 1)


def _ratio_matches_bar(current: Optional[int], maximum: Optional[int], bar_pct: Optional[float], tol_pct: float) -> bool:
    if current is None or maximum is None or maximum <= 0 or not (0 <= current <= maximum):
        return False
    return bar_pct is None or abs((current * 100.0 / float(maximum)) - bar_pct) <= tol_pct


def _read_bars(
    client: np.ndarray,
    bar_cfg: Mapping[str, Any],
    *,
    ocr_enabled: bool,
) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[int], Optional[int], Optional[int]]:
    hp_box = _as_box(bar_cfg.get("hp_box_px"))
    mp_box = _as_box(bar_cfg.get("mp_box_px"))
    exp_box = _as_box(bar_cfg.get("exp_box_px"))
    hp_pct = _measure_bar_pct(client, hp_box, bar_cfg.get("hp_hsv_ranges"), bar_cfg)
    mp_pct = _measure_bar_pct(client, mp_box, bar_cfg.get("mp_hsv_ranges"), bar_cfg)
    if hp_pct is None and mp_pct is None:
        return None, None, None, None, None, None
    hp_now = hp_max = mp_now = mp_max = None
    strip_box = _as_box(bar_cfg.get("text_strip_box_px"))
    if ocr_enabled and strip_box is not None and hp_box is not None and mp_box is not None and exp_box is not None:
        strip_crop = _crop(client, strip_box)
        if strip_crop is not None:
            scale = float(bar_cfg.get("text_ocr_scale", 3.0))
            min_conf = float(bar_cfg.get("text_ocr_confidence", 0.75))
            up = _upscale_with_pad(strip_crop, scale, 0)
            boxes = [b for b in _run_ocr(up, use_det=True) if np.isfinite(b.score) and b.score >= min_conf]
            sx = strip_box[0]
            parsed = parse_hud_bar_numbers_from_boxes(
                boxes,
                hp_span=((hp_box[0] - sx) * scale, (hp_box[0] + hp_box[2] - sx) * scale),
                mp_span=((mp_box[0] - sx) * scale, (mp_box[0] + mp_box[2] - sx) * scale),
                exp_span=((exp_box[0] - sx) * scale, (exp_box[0] + exp_box[2] - sx) * scale),
                hp_pct=hp_pct,
                mp_pct=mp_pct,
            )
            tol_pct = float(bar_cfg.get("ocr_bar_tolerance_pct", 30.0))
            if hp_pct is not None:
                cur = int(parsed["hp_current"]) if parsed["hp_current"] is not None else None
                mx = int(parsed["hp_max"]) if parsed["hp_max"] is not None else None
                if _ratio_matches_bar(cur, mx, hp_pct, tol_pct):
                    hp_now, hp_max = cur, mx
            if mp_pct is not None:
                cur = int(parsed["mp_current"]) if parsed["mp_current"] is not None else None
                mx = int(parsed["mp_max"]) if parsed["mp_max"] is not None else None
                if _ratio_matches_bar(cur, mx, mp_pct, tol_pct):
                    mp_now, mp_max = cur, mx
    return hp_pct, mp_pct, hp_now, hp_max, mp_now, mp_max


def _detect_minimap_canvas(client: np.ndarray, mm_cfg: Mapping[str, Any]) -> Optional[Tuple[int, int, int, int]]:
    det_cfg = mm_cfg.get("canvas_detect")
    fh, fw = client.shape[:2]
    if isinstance(det_cfg, Mapping) and bool(det_cfg.get("enabled", True)):
        origin = det_cfg.get("origin")
        min_size = _as_size(det_cfg.get("min_size"))
        max_size = _as_size(det_cfg.get("max_size"))
        if isinstance(origin, (list, tuple)) and len(origin) == 2 and min_size and max_size:
            x0, y0 = origin
            min_w, min_h = min_size
            max_w, max_h = max_size
            if type(x0) is int and type(y0) is int and x0 >= 1 and y0 >= 1:
                white_min = float(det_cfg.get("border_white_min", 240.0))
                frac = float(det_cfg.get("border_fraction", 0.90))
                gray = cv2.cvtColor(client, cv2.COLOR_BGR2GRAY)
                right_limit = min(fw - 1, x0 + max_w)
                bottom_limit = min(fh - 1, y0 + max_h)
                if x0 + min_w < right_limit and y0 + min_h < bottom_limit:
                    rx: Optional[int] = None
                    for cand_x in range(x0 + min_w, right_limit + 1):
                        col = gray[y0 : y0 + min_h, cand_x]
                        if float((col >= white_min).mean()) >= frac:
                            rx = cand_x
                            break
                    if rx is not None:
                        by: Optional[int] = None
                        for cand_y in range(y0 + min_h, bottom_limit + 1):
                            row = gray[cand_y, x0:rx]
                            if float((row >= white_min).mean()) >= frac:
                                by = cand_y
                                break
                        if by is not None:
                            cw, ch = rx - x0, by - y0
                            top_ok = float((gray[y0 - 1, x0:rx] >= white_min).mean()) >= frac
                            left_ok = float((gray[y0:by, x0 - 1] >= white_min).mean()) >= frac
                            right_ok = float((gray[y0:by, rx] >= white_min).mean()) >= frac
                            bot_ok = float((gray[by, x0:rx] >= white_min).mean()) >= frac
                            if top_ok and left_ok and right_ok and bot_ok:
                                return (x0, y0, cw, ch)
        if bool(det_cfg.get("require_border", True)):
            return None

    manual = _as_box(mm_cfg.get("manual_bounds"))
    if manual is None:
        return None
    mx, my, mw, mh = manual
    if mx + mw > fw or my + mh > fh:
        return None
    return manual


def _read_minimap_title(client: np.ndarray, mm_cfg: Mapping[str, Any]) -> str:
    title_cfg = mm_cfg.get("map_title")
    if not isinstance(title_cfg, Mapping):
        return ""
    crop = _crop(client, _as_box(title_cfg.get("box")))
    if crop is None:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bright_min = float(title_cfg.get("brightness_min", 230.0))
    ink_ratio = float((gray >= bright_min).mean())
    min_ratio = float(title_cfg.get("min_ink_ratio", 0.005))
    max_ratio = float(title_cfg.get("max_ink_ratio", 0.55))
    if not (min_ratio <= ink_ratio <= max_ratio):
        return ""
    pad_px = max(0, int(title_cfg.get("pad_px", 8)))
    scale = float(title_cfg.get("ocr_scale", 2.0))
    min_conf = float(title_cfg.get("ocr_confidence", 0.70))
    prepared = _upscale_with_pad(crop, scale, pad_px)
    text = _join_boxes(_run_ocr(prepared, use_det=True), min_conf)
    if title_cfg.get("roman_floor_suffix"):
        from src.vision.map_title_ocr import normalize_floor_suffix
        return normalize_floor_suffix(text, gray >= bright_min)
    return text


def _compact_diamonds(mm, hsv, bright, spec):
    """Match a complete small CN diamond, never a lone yellow speck.

    The large phase also has the same pale center. Its inner rim is bright
    rather than shaded, so the two tests cannot count that phase twice.
    """
    if not isinstance(spec, Mapping):
        return []
    try:
        color = tuple(spec["core_bgr"])
        shade_min, shade_max = map(tuple, spec["shade_hsv"])
        pattern, anchor = spec["pattern"], tuple(spec["anchor"])
        if (len(color) != 3 or len(shade_min) != 3 or len(shade_max) != 3
                or any(type(c) is not int or not 0 <= c <= 255 for c in color + shade_min + shade_max)
                or len(anchor) != 2 or not pattern or not pattern[0]
                or any(len(row) != len(pattern[0]) for row in pattern)
                or any(type(a) is not int or not 0 <= a < n
                       for a, n in zip(anchor, (len(pattern[0]), len(pattern))))
                or set("".join(pattern)) != set(".CYS")):
            return []
        core = cv2.inRange(mm, color, color)
        if not cv2.countNonZero(core):
            return []
        shape = np.array([list(row) for row in pattern])

        def match(mask, kind):
            kernel = (shape == kind).astype(np.uint8)
            return cv2.erode(mask, kernel, anchor=anchor,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)

        hits = match(core, "C") & match(bright, "Y")
        if not cv2.countNonZero(hits):
            return []
        hits &= match(cv2.inRange(hsv, shade_min, shade_max), "S")
        points = cv2.findNonZero(hits)
        return [] if points is None else [tuple(map(int, p)) for p in points.reshape(-1, 2)[:2]]
    except (TypeError, KeyError, ValueError, cv2.error):
        return []


def _marker_candidates(mm: np.ndarray, mm_cfg: Mapping[str, Any]) -> list[Tuple[int, int]]:
    hsv_cfg = mm_cfg.get("player_hsv")
    mcfg = mm_cfg.get("player_marker")
    if not isinstance(hsv_cfg, Mapping) or not isinstance(mcfg, Mapping):
        return []
    try:
        lower = tuple(int(hsv_cfg[k]) for k in ("h_min", "s_min", "v_min"))
        upper = tuple(int(hsv_cfg[k]) for k in ("h_max", "s_max", "v_max"))
        min_area, max_area = int(mcfg["min_area"]), int(mcfg["max_area"])
        min_dim, max_dim = int(mcfg["min_bbox_size"]), int(mcfg["max_bbox_size"])
        max_aspect = float(mcfg["max_aspect_ratio"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return []
    hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    candidates = _compact_diamonds(mm, hsv, mask, mcfg.get("compact_diamond"))
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    for idx in range(1, num_labels):
        _, _, bw, bh, area = (int(v) for v in stats[idx])
        if not (min_area <= area <= max_area and min_dim <= bw <= max_dim and min_dim <= bh <= max_dim):
            continue
        if max(bw / float(bh), bh / float(bw)) > max_aspect:
            continue
        cx, cy = centroids[idx]
        candidates.append((int(round(cx)), int(round(cy))))
        if len(candidates) > 1:
            break
    return candidates


def _find_player_marker(
    client: np.ndarray,
    canvas_box: Optional[Tuple[int, int, int, int]],
    mm_cfg: Mapping[str, Any],
) -> Optional[Tuple[int, int]]:
    mm = _crop(client, canvas_box)
    candidates = _marker_candidates(mm, mm_cfg) if mm is not None else []
    return candidates[0] if len(candidates) == 1 else None


def read_classic_hud(frame: Any, profile: Mapping[str, Any]) -> dict[str, Any]:
    """Read identity, level, HP/MP, minimap title, and player marker from a classic_cn frame.

    Accepts either the native client image or the full native window capture matching
    ``vision.player_identity.native_window_size`` and ``client_offset``. Unknown or
    ambiguous fields return ``""`` or ``None`` and must never authorize automation.
    """
    result = _empty_hud()
    if not isinstance(profile, Mapping):
        return result
    client = _normalize_client_frame(frame, profile)
    if client is None:
        return result

    vision = profile.get("vision")
    if not isinstance(vision, Mapping):
        return result
    id_cfg = vision.get("player_identity")
    bar_cfg = vision.get("health_bar")
    mm_cfg = vision.get("minimap")

    canvas_box: Optional[Tuple[int, int, int, int]] = None
    if isinstance(mm_cfg, Mapping):
        canvas_box = _detect_minimap_canvas(client, mm_cfg)
        result["marker"] = _find_player_marker(client, canvas_box, mm_cfg)

    ocr_available = True
    if isinstance(id_cfg, Mapping):
        try:
            job_text, job_id, name = _read_identity(client, id_cfg)
            result["job_text"] = job_text
            result["job"] = job_id
            result["name"] = name
        except Exception:
            ocr_available = False
            logger.warning("Classic HUD identity OCR unavailable", exc_info=True)
        if ocr_available:
            try:
                result["level"] = _read_level(client, id_cfg)
            except Exception:
                ocr_available = False
                logger.warning("Classic HUD level OCR unavailable", exc_info=True)

    if isinstance(bar_cfg, Mapping) and bool(bar_cfg.get("enabled", True)):
        try:
            hp, mp, hp_now, hp_max, mp_now, mp_max = _read_bars(
                client,
                bar_cfg,
                ocr_enabled=ocr_available,
            )
            result["hp"] = hp
            result["mp"] = mp
            result["hp_now"] = hp_now
            result["hp_max"] = hp_max
            result["mp_now"] = mp_now
            result["mp_max"] = mp_max
        except Exception:
            logger.warning("Classic HUD bar OCR unavailable", exc_info=True)
            hp_box = _as_box(bar_cfg.get("hp_box_px"))
            mp_box = _as_box(bar_cfg.get("mp_box_px"))
            result["hp"] = _measure_bar_pct(client, hp_box, bar_cfg.get("hp_hsv_ranges"), bar_cfg)
            result["mp"] = _measure_bar_pct(client, mp_box, bar_cfg.get("mp_hsv_ranges"), bar_cfg)

    if ocr_available and canvas_box is not None and isinstance(mm_cfg, Mapping):
        try:
            result["map_name"] = _read_minimap_title(client, mm_cfg)
        except Exception:
            logger.warning("Classic HUD minimap title OCR unavailable", exc_info=True)

    return result
