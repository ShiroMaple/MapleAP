"""Locate the classic_cn player nameplate on the main screen without per-frame OCR.

Extracts the neutral white-glyph shape of the player's own name from the startup frame's
HUD ``name_box`` and tracks it across frames via fast anchored-white connected components
and multi-scale template matching. All thresholds, bounds, scales, and anchor offsets come
from ``profile["vision"]["classic_player"]`` and existing ``classic_cn`` vision sections;
no player names, coordinates, or magic thresholds are hardcoded here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, Tuple, get_type_hints

import cv2
import numpy as np

from src.vision.classic_hud import (
    _as_box,
    _as_size,
    _crop,
    _has_dark_hud_text,
    _normalize_client_frame,
    _trim_name_trailing_artifacts,
)

__all__ = ["PlayerPosition", "ClassicPlayerLocator"]


@dataclass(frozen=True)
class PlayerPosition:
    """Client-area character feet coordinates and template match correlation score."""

    x: int
    y: int
    score: float


@dataclass(frozen=True)
class _LocatorConfig:
    client_size: Tuple[int, int]
    playable_top_y: int
    playable_max_y: int
    exclude_minimap_widget: bool
    exclude_hud_boxes: bool
    exclude_boxes: Tuple[Tuple[int, int, int, int], ...]
    white_soft_min: float
    white_soft_max: float
    max_chroma: int
    fg_threshold: int
    template_blur_sigma: float
    min_template_width: int
    min_template_height: int
    max_template_width: int
    max_template_height: int
    min_template_ink_pixels: int
    min_template_std: float
    template_scales: Tuple[Tuple[float, float], ...]
    cand_white_min: int
    anchor_kernel_size: int
    anchor_dark_max: int
    anchor_min_contrast: int
    merge_kernel_w: int
    merge_kernel_h: int
    min_component_pad_x: int
    min_component_pad_y: int
    roi_pad_px: int
    max_peaks_per_roi: int
    peak_nms_kernel: int
    min_score: float
    min_margin: float
    min_ink_gray: float
    bg_max_gray: float
    min_contrast: float
    glyph_dilate_px: int
    min_glyph_recall: float
    min_glyph_precision: float
    min_half_check_width: int
    min_half_score: float
    side_margin_gap_px: int
    side_margin_width_px: int
    side_fg_threshold: int
    side_cloud_pad_px: int
    side_sky_max_step: int
    side_max_white_pixels: int
    nms_iou: float
    nms_center_x_ratio: float
    nms_center_y_ratio: float
    feet_offset_x: float
    feet_offset_y: float


@dataclass(frozen=True)
class _TemplateVariant:
    width: int
    height: int
    match_tpl_f: np.ndarray
    ink_mask: np.ndarray
    bg_mask: np.ndarray
    ink_dilated: np.ndarray
    ink_count: int


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(float(value)))


def _parse_scales(raw: Any) -> Optional[Tuple[Tuple[float, float], ...]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    parsed: list[Tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        sx, sy = item
        if not (_is_num(sx) and _is_num(sy)):
            return None
        fx, fy = float(sx), float(sy)
        if fx <= 0.0 or fy <= 0.0:
            return None
        parsed.append((fx, fy))
    return tuple(parsed)


def _parse_boxes(raw: Any) -> Optional[Tuple[Tuple[int, int, int, int], ...]]:
    if not isinstance(raw, (list, tuple)):
        return None
    boxes: list[Tuple[int, int, int, int]] = []
    for item in raw:
        box = _as_box(item)
        if box is None:
            return None
        boxes.append(box)
    return tuple(boxes)


def _load_config(profile: Any) -> Optional[_LocatorConfig]:
    if not isinstance(profile, Mapping):
        return None
    vision = profile.get("vision")
    if not isinstance(vision, Mapping):
        return None
    id_cfg = vision.get("player_identity")
    cp_cfg = vision.get("classic_player")
    if not isinstance(id_cfg, Mapping) or not isinstance(cp_cfg, Mapping):
        return None
    det_cfg = vision.get("detection")
    app_cfg = det_cfg.get("mob_appearance") if isinstance(det_cfg, Mapping) else None
    client_size = _as_size(id_cfg.get("frame_size")) or (
        _as_size(app_cfg.get("frame_size")) if isinstance(app_cfg, Mapping) else None
    )
    if client_size is None:
        return None
    _, ch = client_size

    # Use the dataclass as the single schema. Each profile must supply all
    # calibration values, including scales and exclusions.
    values = {
        "client_size": client_size,
        "template_scales": _parse_scales(cp_cfg.get("template_scales")),
        "exclude_boxes": _parse_boxes(cp_cfg.get("exclude_boxes")),
    }
    if values["template_scales"] is None or values["exclude_boxes"] is None:
        return None
    for key, expected in get_type_hints(_LocatorConfig).items():
        if key in values:
            continue
        value = cp_cfg.get(key)
        if expected is float:
            if not _is_num(value):
                return None
            value = float(value)
        elif type(value) is not expected:
            return None
        values[key] = value
    cfg = _LocatorConfig(**values)
    if not (0 <= cfg.playable_top_y < cfg.playable_max_y <= ch):
        return None
    if not (0.0 <= cfg.white_soft_min < cfg.white_soft_max <= 255.0):
        return None
    if not (0 <= cfg.max_chroma <= 255 and 0 <= cfg.fg_threshold <= 255 and 0 <= cfg.side_fg_threshold <= 255):
        return None
    if not (0 <= cfg.cand_white_min <= 255 and 0 <= cfg.anchor_dark_max <= 255 and 0 <= cfg.anchor_min_contrast <= 255):
        return None
    if cfg.template_blur_sigma < 0.0 or cfg.min_template_std <= 0.0:
        return None
    if cfg.min_template_width < 1 or cfg.min_template_height < 1:
        return None
    if cfg.max_template_width < cfg.min_template_width or cfg.max_template_height < cfg.min_template_height:
        return None
    if cfg.min_template_ink_pixels < 1:
        return None
    if cfg.anchor_kernel_size < 1 or cfg.anchor_kernel_size % 2 == 0:
        return None
    if cfg.peak_nms_kernel < 3 or cfg.peak_nms_kernel % 2 == 0:
        return None
    if cfg.merge_kernel_w < 1 or cfg.merge_kernel_h < 1:
        return None
    if cfg.min_component_pad_x < 0 or cfg.min_component_pad_y < 0 or cfg.roi_pad_px < 0 or cfg.max_peaks_per_roi < 1:
        return None
    if not (0.0 < cfg.min_score <= 1.0 and 0.0 < cfg.min_margin <= 1.0):
        return None
    if not (0.0 <= cfg.min_ink_gray <= 255.0 and 0.0 <= cfg.bg_max_gray <= 255.0 and 0.0 <= cfg.min_contrast <= 255.0):
        return None
    if cfg.glyph_dilate_px < 0 or not (0.0 <= cfg.min_glyph_recall <= 1.0 and 0.0 <= cfg.min_glyph_precision <= 1.0):
        return None
    if cfg.min_half_check_width < 2 or not (-1.0 <= cfg.min_half_score <= 1.0):
        return None
    if not 0 <= cfg.side_sky_max_step < cfg.anchor_min_contrast:
        return None
    if cfg.side_margin_gap_px < 0 or cfg.side_margin_width_px < 0 or cfg.side_cloud_pad_px < 0 or cfg.side_max_white_pixels < 0:
        return None
    if not (0.0 <= cfg.nms_iou <= 1.0 and cfg.nms_center_x_ratio >= 0.0 and cfg.nms_center_y_ratio >= 0.0):
        return None

    return cfg


def _compute_soft_white(
    bgr: np.ndarray,
    soft_min: float,
    soft_max: float,
    max_chroma: int,
) -> np.ndarray:
    """Map neutral bright white glyph pixels to a soft 0..255 uint8 shape image."""
    b, g, r = cv2.split(bgr)
    c_min = cv2.min(cv2.min(b, g), r)
    c_max = cv2.max(cv2.max(b, g), r)
    chroma = cv2.subtract(c_max, c_min)
    denom = max(1.0, soft_max - soft_min)
    scaled = (c_min.astype(np.float32) - soft_min) * (255.0 / denom)
    np.clip(scaled, 0.0, 255.0, out=scaled)
    out = scaled.astype(np.uint8)
    out[chroma > max_chroma] = 0
    return out


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    am = a - float(a.mean())
    bm = b - float(b.mean())
    denom = float(np.sqrt(float(np.sum(am * am)) * float(np.sum(bm * bm))))
    if denom <= 1e-6:
        return 0.0
    return float(np.sum(am * bm)) / denom


def _exclude_rect(mask: np.ndarray, box: Optional[Tuple[int, int, int, int]], top_y: int) -> None:
    if box is None:
        return
    x, y, w, h = box
    mh, mw = mask.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y - top_y)
    x2 = min(mw, x + w)
    y2 = min(mh, y + h - top_y)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 0


def _build_valid_mask(profile: Mapping[str, Any], cfg: _LocatorConfig) -> np.ndarray:
    cw, _ = cfg.client_size
    play_h = cfg.playable_max_y - cfg.playable_top_y
    mask = np.full((play_h, cw), 255, dtype=np.uint8)
    vision = profile.get("vision")
    if not isinstance(vision, Mapping):
        return mask

    if cfg.exclude_minimap_widget:
        mm_cfg = vision.get("minimap")
        if isinstance(mm_cfg, Mapping):
            _exclude_rect(mask, _as_box(mm_cfg.get("widget_bounds")), cfg.playable_top_y)

    if cfg.exclude_hud_boxes:
        id_cfg = vision.get("player_identity")
        if isinstance(id_cfg, Mapping):
            for key in ("job_box", "name_box", "level_box"):
                _exclude_rect(mask, _as_box(id_cfg.get(key)), cfg.playable_top_y)
        bar_cfg = vision.get("health_bar")
        if isinstance(bar_cfg, Mapping):
            for key in ("hp_box_px", "mp_box_px", "exp_box_px", "text_strip_box_px"):
                _exclude_rect(mask, _as_box(bar_cfg.get(key)), cfg.playable_top_y)

    for box in cfg.exclude_boxes:
        _exclude_rect(mask, box, cfg.playable_top_y)
    return mask


def _extract_hud_template(client: np.ndarray, profile: Mapping[str, Any], cfg: _LocatorConfig) -> Optional[np.ndarray]:
    vision = profile.get("vision")
    if not isinstance(vision, Mapping):
        return None
    id_cfg = vision.get("player_identity")
    if not isinstance(id_cfg, Mapping):
        return None
    name_crop = _crop(client, _as_box(id_cfg.get("name_box")))
    if name_crop is None or not _has_dark_hud_text(name_crop, id_cfg):
        return None
    trim_cfg = dict(id_cfg)
    trim_cfg["ocr_pad_px"] = 0
    trimmed = _trim_name_trailing_artifacts(name_crop, trim_cfg)
    if trimmed is None or trimmed.size == 0:
        return None

    white_u8 = _compute_soft_white(trimmed, cfg.white_soft_min, cfg.white_soft_max, cfg.max_chroma)
    fg_mask = white_u8 >= cfg.fg_threshold
    cols = np.flatnonzero(fg_mask.any(axis=0))
    if cols.size == 0:
        return None
    max_gap = id_cfg.get("max_glyph_gap")
    if _is_int(max_gap) and max_gap >= 0:
        gaps = np.flatnonzero(np.diff(cols) > max_gap + 1)
        c1 = int(cols[gaps[0]]) + 1 if gaps.size else int(cols[-1]) + 1
    else:
        c1 = int(cols[-1]) + 1
    c0 = int(cols[0])
    rows = np.flatnonzero(fg_mask[:, c0:c1].any(axis=1))
    if rows.size == 0:
        return None
    r0 = int(rows[0])
    r1 = int(rows[-1]) + 1
    tpl = white_u8[r0:r1, c0:c1]
    th, tw = tpl.shape[:2]
    if not (cfg.min_template_width <= tw <= cfg.max_template_width):
        return None
    if not (cfg.min_template_height <= th <= cfg.max_template_height):
        return None
    if int(np.count_nonzero(tpl >= cfg.fg_threshold)) < cfg.min_template_ink_pixels:
        return None
    if float(np.std(tpl)) < cfg.min_template_std:
        return None
    return tpl.copy()


def _build_variants(
    tpl_u8: np.ndarray,
    cfg: _LocatorConfig,
    dilate_kernel: Optional[np.ndarray],
) -> Tuple[_TemplateVariant, ...]:
    th, tw = tpl_u8.shape[:2]
    seen_sizes: set[Tuple[int, int]] = set()
    variants: list[_TemplateVariant] = []
    for sx, sy in cfg.template_scales:
        rw = max(1, int(round(tw * sx)))
        rh = max(1, int(round(th * sy)))
        if (rw, rh) in seen_sizes:
            continue
        seen_sizes.add((rw, rh))
        if not (cfg.min_template_width <= rw <= cfg.max_template_width):
            continue
        if not (cfg.min_template_height <= rh <= cfg.max_template_height):
            continue
        if (rw, rh) == (tw, th):
            scaled = tpl_u8
        else:
            interp = cv2.INTER_AREA if (rw < tw or rh < th) else cv2.INTER_LINEAR
            scaled = cv2.resize(tpl_u8, (rw, rh), interpolation=interp)

        if cfg.template_blur_sigma > 0.0:
            match_tpl = cv2.GaussianBlur(
                scaled,
                (0, 0),
                sigmaX=cfg.template_blur_sigma,
                sigmaY=cfg.template_blur_sigma,
            )
        else:
            match_tpl = scaled
        if float(np.std(match_tpl)) < cfg.min_template_std:
            continue
        ink_mask = scaled >= cfg.fg_threshold
        ink_count = int(np.count_nonzero(ink_mask))
        bg_mask = ~ink_mask
        if ink_count < cfg.min_template_ink_pixels or not bg_mask.any():
            continue
        if dilate_kernel is not None:
            ink_dilated = cv2.dilate(ink_mask.astype(np.uint8), dilate_kernel) > 0
        else:
            ink_dilated = ink_mask
        variants.append(
            _TemplateVariant(
                width=rw,
                height=rh,
                match_tpl_f=match_tpl.astype(np.float32),
                ink_mask=ink_mask,
                bg_mask=bg_mask,
                ink_dilated=ink_dilated,
                ink_count=ink_count,
            )
        )
    return tuple(variants)


def _boxes_overlap(
    a: Tuple[float, int, int, int, int],
    b: Tuple[float, int, int, int, int],
    nms_iou: float,
    cx_ratio: float,
    cy_ratio: float,
) -> bool:
    _, ax, ay, aw, ah = a
    _, bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    if ix2 > ix1 and iy2 > iy1:
        inter = float((ix2 - ix1) * (iy2 - iy1))
        union = float(aw * ah + bw * bh) - inter
        if union > 0.0 and (inter / union) >= nms_iou:
            return True
    acx = ax + aw * 0.5
    acy = ay + ah * 0.5
    bcx = bx + bw * 0.5
    bcy = by + bh * 0.5
    return abs(acx - bcx) <= min(aw, bw) * cx_ratio and abs(acy - bcy) <= min(ah, bh) * cy_ratio


def _nms_candidates(
    candidates: list[Tuple[float, int, int, int, int]],
    cfg: _LocatorConfig,
) -> list[Tuple[float, int, int, int, int]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: item[0], reverse=True)
    kept: list[Tuple[float, int, int, int, int]] = []
    for cand in ordered:
        if any(
            _boxes_overlap(cand, prev, cfg.nms_iou, cfg.nms_center_x_ratio, cfg.nms_center_y_ratio)
            for prev in kept
        ):
            continue
        kept.append(cand)
    return kept


class ClassicPlayerLocator:
    """Locate the classic_cn player feet position from the startup frame's HUD name shape."""

    def __init__(self, frame: Any, profile: Mapping[str, Any]) -> None:
        self._profile: Mapping[str, Any] = profile if isinstance(profile, Mapping) else {}
        self._cfg: Optional[_LocatorConfig] = _load_config(self._profile)
        self._variants: Tuple[_TemplateVariant, ...] = ()
        self._valid_mask: Optional[np.ndarray] = None
        self._anchor_kernel: Optional[np.ndarray] = None
        self._merge_kernel: Optional[np.ndarray] = None
        self._peak_kernel: Optional[np.ndarray] = None
        self._dilate_kernel: Optional[np.ndarray] = None
        self._min_var_w: int = 0
        self._min_var_h: int = 0

        if self._cfg is None:
            return
        client = _normalize_client_frame(frame, self._profile)
        if client is None:
            return

        cfg = self._cfg
        if cfg.glyph_dilate_px > 0:
            dk = 2 * cfg.glyph_dilate_px + 1
            self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dk, dk))
        tpl_u8 = _extract_hud_template(client, self._profile, cfg)
        if tpl_u8 is None:
            return
        variants = _build_variants(tpl_u8, cfg, self._dilate_kernel)
        if not variants:
            return

        self._variants = variants
        self._min_var_w = min(v.width for v in variants)
        self._min_var_h = min(v.height for v in variants)
        self._valid_mask = _build_valid_mask(self._profile, cfg)
        self._anchor_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (cfg.anchor_kernel_size, cfg.anchor_kernel_size),
        )
        self._merge_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (cfg.merge_kernel_w, cfg.merge_kernel_h),
        )
        self._peak_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (cfg.peak_nms_kernel, cfg.peak_nms_kernel),
        )

    @property
    def ready(self) -> bool:
        return bool(self._variants)

    def _count_side_text_pixels(
        self,
        play: np.ndarray,
        gy1: int,
        gy2: int,
        s1: int,
        s2: int,
    ) -> int:
        cfg = self._cfg
        assert cfg is not None and self._valid_mask is not None
        play_h, play_w = play.shape[:2]
        c1 = max(0, s1)
        c2 = min(play_w, s2)
        if c2 <= c1 or gy2 <= gy1:
            return 0
        strip_white = (
            _compute_soft_white(
                play[gy1:gy2, c1:c2],
                cfg.white_soft_min,
                cfg.white_soft_max,
                cfg.max_chroma,
            )
            >= cfg.side_fg_threshold
        )
        strip_white &= self._valid_mask[gy1:gy2, c1:c2] > 0
        if not strip_white.any():
            return 0
        pad = cfg.side_cloud_pad_px
        if pad > 0 and gy1 >= pad and gy2 + pad <= play_h:
            above_w = (
                _compute_soft_white(
                    play[gy1 - pad : gy1, c1:c2],
                    cfg.white_soft_min,
                    cfg.white_soft_max,
                    cfg.max_chroma,
                )
                >= cfg.side_fg_threshold
            )
            below_w = (
                _compute_soft_white(
                    play[gy2 : gy2 + pad, c1:c2],
                    cfg.white_soft_min,
                    cfg.white_soft_max,
                    cfg.max_chroma,
                )
                >= cfg.side_fg_threshold
            )
            # The edge of a cloud behind the nameplate can enter from
            # above OR below. Ignore only a single smooth, uninterrupted
            # transition extending through the padding. Extra glyphs have
            # a sharp edge or are bounded above and below.
            upper, lower = above_w.all(axis=0), below_w.all(axis=0)
            cloud_cols = upper & lower
            if (upper ^ lower).any():
                bands = np.vstack((above_w, strip_white, below_w))
                single_edge = np.count_nonzero(bands[1:] != bands[:-1], axis=0) == 1
                colors = play[gy1-pad:gy2+pad, c1:c2].astype(np.int16)
                steps = np.max(np.abs(np.diff(colors, axis=0)), axis=(0, 2))
                cloud_cols |= (upper ^ lower) & single_edge & (steps <= cfg.side_sky_max_step)
            if cloud_cols.any():
                strip_white[:, cloud_cols] = False
        return int(np.count_nonzero(strip_white))

    def _verify_peak(
        self,
        play: np.ndarray,
        play_gray: np.ndarray,
        patch_raw_white: np.ndarray,
        patch_match_f: np.ndarray,
        var: _TemplateVariant,
        gx1: int,
        gy1: int,
    ) -> bool:
        cfg = self._cfg
        assert cfg is not None and self._valid_mask is not None
        gx2 = gx1 + var.width
        gy2 = gy1 + var.height
        if cv2.countNonZero(self._valid_mask[gy1:gy2, gx1:gx2]) != var.width * var.height:
            return False

        patch_gray = play_gray[gy1:gy2, gx1:gx2]
        ink_mean = float(np.mean(patch_gray[var.ink_mask]))
        if ink_mean < cfg.min_ink_gray:
            return False
        bg_vals = patch_gray[var.bg_mask]
        if float(np.median(bg_vals)) > cfg.bg_max_gray:
            return False
        if (ink_mean - float(np.mean(bg_vals))) < cfg.min_contrast:
            return False

        patch_bin = patch_raw_white >= cfg.fg_threshold
        patch_ink_count = int(np.count_nonzero(patch_bin))
        if patch_ink_count == 0:
            return False
        if self._dilate_kernel is not None:
            patch_dilated = cv2.dilate(patch_bin.astype(np.uint8), self._dilate_kernel) > 0
        else:
            patch_dilated = patch_bin
        recall = float(np.count_nonzero(var.ink_mask & patch_dilated)) / float(var.ink_count)
        if recall < cfg.min_glyph_recall:
            return False
        precision = float(np.count_nonzero(patch_bin & var.ink_dilated)) / float(patch_ink_count)
        if precision < cfg.min_glyph_precision:
            return False

        if var.width >= cfg.min_half_check_width:
            mid = var.width // 2
            if _pearson_corr(var.match_tpl_f[:, :mid], patch_match_f[:, :mid]) < cfg.min_half_score:
                return False
            if _pearson_corr(var.match_tpl_f[:, mid:], patch_match_f[:, mid:]) < cfg.min_half_score:
                return False

        if cfg.side_margin_width_px > 0:
            left_extra = self._count_side_text_pixels(
                play,
                gy1,
                gy2,
                gx1 - cfg.side_margin_gap_px - cfg.side_margin_width_px,
                gx1 - cfg.side_margin_gap_px,
            )
            if left_extra > cfg.side_max_white_pixels:
                return False
            right_extra = self._count_side_text_pixels(
                play,
                gy1,
                gy2,
                gx2 + cfg.side_margin_gap_px,
                gx2 + cfg.side_margin_gap_px + cfg.side_margin_width_px,
            )
            if right_extra > cfg.side_max_white_pixels:
                return False

        return True

    def locate(self, frame: Any) -> Optional[PlayerPosition]:
        """Return client-area player feet position or ``None`` when lost or ambiguous."""
        cfg = self._cfg
        if (
            cfg is None
            or not self._variants
            or self._valid_mask is None
            or self._anchor_kernel is None
            or self._merge_kernel is None
            or self._peak_kernel is None
        ):
            return None

        client = _normalize_client_frame(frame, self._profile)
        if client is None:
            return None

        play = client[cfg.playable_top_y : cfg.playable_max_y, :]
        play_h, play_w = play.shape[:2]
        b, g, r = cv2.split(play)
        c_min = cv2.min(cv2.min(b, g), r)
        c_max = cv2.max(cv2.max(b, g), r)
        chroma = cv2.subtract(c_max, c_min)
        play_gray = cv2.cvtColor(play, cv2.COLOR_BGR2GRAY)
        local_dark = cv2.erode(play_gray, self._anchor_kernel)
        local_contrast = cv2.subtract(play_gray, local_dark)

        cand_mask = cv2.inRange(c_min, cfg.cand_white_min, 255)
        cand_mask = cv2.bitwise_and(cand_mask, cv2.inRange(chroma, 0, cfg.max_chroma))
        cand_mask = cv2.bitwise_and(cand_mask, cv2.inRange(local_dark, 0, cfg.anchor_dark_max))
        cand_mask = cv2.bitwise_and(cand_mask, cv2.inRange(local_contrast, cfg.anchor_min_contrast, 255))
        cand_mask = cv2.bitwise_and(cand_mask, self._valid_mask)

        merged = cv2.dilate(cand_mask, self._merge_kernel)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        if num_labels <= 1:
            return None

        verified: list[Tuple[float, int, int, int, int]] = []
        roi_pad = cfg.roi_pad_px
        for cid in range(1, num_labels):
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            if bw + 2 * cfg.min_component_pad_x < self._min_var_w:
                continue
            if bh + 2 * cfg.min_component_pad_y < self._min_var_h:
                continue

            rx1 = max(0, bx - roi_pad)
            ry1 = max(0, by - roi_pad)
            rx2 = min(play_w, bx + bw + roi_pad)
            ry2 = min(play_h, by + bh + roi_pad)
            roi_w = rx2 - rx1
            roi_h = ry2 - ry1
            roi_raw_white = _compute_soft_white(
                play[ry1:ry2, rx1:rx2],
                cfg.white_soft_min,
                cfg.white_soft_max,
                cfg.max_chroma,
            )
            roi_raw_white[self._valid_mask[ry1:ry2, rx1:rx2] == 0] = 0
            if cfg.template_blur_sigma > 0.0:
                roi_match_f = cv2.GaussianBlur(
                    roi_raw_white,
                    (0, 0),
                    sigmaX=cfg.template_blur_sigma,
                    sigmaY=cfg.template_blur_sigma,
                ).astype(np.float32)
            else:
                roi_match_f = roi_raw_white.astype(np.float32)

            for var in self._variants:
                if roi_w < var.width or roi_h < var.height:
                    continue
                res = cv2.matchTemplate(roi_match_f, var.match_tpl_f, cv2.TM_CCOEFF_NORMED)
                if not np.isfinite(res).all():
                    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                if res.shape[0] >= 3 or res.shape[1] >= 3:
                    dil = cv2.dilate(res, self._peak_kernel)
                    peak_ys, peak_xs = np.where((res >= cfg.min_score) & (res >= dil - 1e-6))
                else:
                    peak_ys, peak_xs = np.where(res >= cfg.min_score)
                if peak_ys.size == 0:
                    continue
                scores = res[peak_ys, peak_xs]
                if scores.size > cfg.max_peaks_per_roi:
                    order = np.argsort(scores)[::-1][: cfg.max_peaks_per_roi]
                else:
                    order = np.argsort(scores)[::-1]
                for idx in order:
                    ry = int(peak_ys[idx])
                    rx = int(peak_xs[idx])
                    raw_score = float(scores[idx])
                    gx1 = rx1 + rx
                    gy1 = ry1 + ry
                    patch_raw_white = roi_raw_white[ry : ry + var.height, rx : rx + var.width]
                    patch_match_f = roi_match_f[ry : ry + var.height, rx : rx + var.width]
                    if self._verify_peak(play, play_gray, patch_raw_white, patch_match_f, var, gx1, gy1):
                        verified.append((raw_score, gx1, cfg.playable_top_y + gy1, var.width, var.height))

        kept = _nms_candidates(verified, cfg)
        if not kept:
            return None
        if len(kept) >= 2 and (kept[0][0] - kept[1][0]) < cfg.min_margin:
            return None

        best_score, bx, by, bw, _ = kept[0]
        cw, ch = cfg.client_size
        feet_x = int(round(bx + bw * 0.5 + cfg.feet_offset_x))
        feet_y = int(round(by + cfg.feet_offset_y))
        feet_x = max(0, min(cw - 1, feet_x))
        feet_y = max(0, min(ch - 1, feet_y))
        return PlayerPosition(x=feet_x, y=feet_y, score=float(best_score))
