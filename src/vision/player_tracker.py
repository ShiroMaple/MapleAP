"""
Direct visual character screen localization via HUD self-name discovery and fast
contrast-adaptive nameplate template tracking, with seamless fallback to repaired
minimap camera projection.
"""

from __future__ import annotations
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
import re
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.core.config import config
from src.core.context import context
from src.vision.stat_checker import OcrTextBox, run_ocr_on_frame

logger = logging.getLogger("MSAP.Vision.PlayerTracker")

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
_IGNORED_HUD_TOKENS = frozenset({
    "lv",
    "lv.",
    "level",
    "hp",
    "mp",
    "exp",
    "fame",
    "name",
    "job",
    "beginner",
    "warrior",
    "fighter",
    "crusader",
    "hero",
    "page",
    "whiteknight",
    "paladin",
    "spearman",
    "dragonknight",
    "darkknight",
    "magician",
    "wizard",
    "fpwizard",
    "ilwizard",
    "mage",
    "fpmage",
    "ilmage",
    "cleric",
    "priest",
    "bishop",
    "bowman",
    "hunter",
    "ranger",
    "crossbowman",
    "sniper",
    "bowmaster",
    "marksman",
    "thief",
    "assassin",
    "hermit",
    "nightlord",
    "bandit",
    "chiefbandit",
    "shadower",
    "cashshop",
    "menu",
    "shortcut",
})

_OCR_CONFUSION_TRANS = str.maketrans({"1": "l", "i": "l", "|": "l", "0": "o", "5": "s", "9": "g"})


@dataclass(frozen=True)
class NameplateCandidate:
    """Candidate rounded dark nameplate box detected in playable screen space."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in frame coordinates
    score: float = 0.0

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _normalize_ocr_ident(text: str) -> str:
    clean = _NON_ALNUM_RE.sub("", (text or "").strip().lower())
    return clean.translate(_OCR_CONFUSION_TRANS)


def name_similarity(ocr_text: str, target_name: str) -> float:
    """Fuzzy character-name similarity tolerant to Maple bitmap OCR confusions."""
    raw_a = _NON_ALNUM_RE.sub("", (ocr_text or "").strip().lower())
    raw_b = _NON_ALNUM_RE.sub("", (target_name or "").strip().lower())
    if not raw_a or not raw_b:
        return 0.0
    if raw_a == raw_b:
        return 1.0
    norm_a = raw_a.translate(_OCR_CONFUSION_TRANS)
    norm_b = raw_b.translate(_OCR_CONFUSION_TRANS)
    if norm_a == norm_b:
        return 0.96
    if (norm_a in norm_b or norm_b in norm_a) and min(len(norm_a), len(norm_b)) >= 3:
        return max(0.82, min(len(norm_a), len(norm_b)) / float(max(len(norm_a), len(norm_b))))
    return float(SequenceMatcher(None, norm_a, norm_b).ratio())


def parse_hud_character_name(boxes: Sequence[OcrTextBox]) -> Optional[str]:
    """Extract the player's own IGN from HUD OCR boxes (skipping LV/job/stat labels)."""
    candidates: List[Tuple[float, str]] = []
    for box in boxes:
        token = (box.text or "").strip()
        if len(token) < 2 or box.score < 0.45:
            continue
        if "/" in token or "%" in token:
            continue
        alnum = _NON_ALNUM_RE.sub("", token.lower())
        if len(alnum) < 2 or alnum.isdigit():
            continue
        if alnum in _IGNORED_HUD_TOKENS:
            continue
        # Bottom HUD displays Job above CharacterName -> lower cy strongly indicates IGN
        rank_score = box.cy + (box.score * 10.0)
        candidates.append((rank_score, token))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _resolve_bottom_hud_cutoff_y(frame_h: int) -> int:
    hp_box = config.get("vision.health_bar.hp_box", [0.367, 0.976, 0.078, 0.020])
    hud_box = config.get("vision.player_tracker.hud_name_box", [0.25, 0.93, 0.14, 0.07])
    hp_y = float(hp_box[1]) if isinstance(hp_box, (list, tuple)) and len(hp_box) >= 2 else 0.95
    hud_y = float(hud_box[1]) if isinstance(hud_box, (list, tuple)) and len(hud_box) >= 2 else 0.93
    cutoff_ratio = min(0.89, max(0.70, min(hp_y - 0.05, hud_y - 0.02)))
    return int(round(frame_h * cutoff_ratio))


def detect_nameplate_pills(
    frame: Optional[np.ndarray],
    minimap_rect: Tuple[int, int, int, int] = (0, 0, 0, 0),
    search_roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[NameplateCandidate]:
    """
    Detect candidate MapleStory player nameplate pills (crisp white glyphs anchored over a
    dark semi-transparent rounded backdrop) while excluding minimap and HUD areas.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return []

    fh, fw = frame.shape[:2]
    ref_h = max(360.0, float(config.get("vision.player_tracker.reference_frame_height", 1080)))
    scale = max(0.5, fh / ref_h)

    rx1, ry1, rx2, ry2 = search_roi if search_roi is not None else (0, 0, fw, fh)
    rx1 = max(0, int(rx1))
    ry1 = max(0, int(ry1))
    rx2 = min(fw, int(rx2))
    ry2 = min(fh, int(ry2))
    if rx2 - rx1 < int(24 * scale) or ry2 - ry1 < int(10 * scale):
        return []

    sub = frame[ry1:ry2, rx1:rx2]
    sh, sw = sub.shape[:2]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(sub)
    c_min = np.minimum(np.minimum(b, g), r)
    c_max = np.maximum(np.maximum(b, g), r)
    chroma = c_max.astype(np.int16) - c_min.astype(np.int16)

    # Neutral bright glyph strokes on darkened semi-transparent backdrop
    glyph_min_gray = int(config.get("vision.player_tracker.glyph_min_gray", 145))
    k_dark = max(5, int(round(9 * scale)) | 1)
    local_dark = cv2.erode(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (k_dark, k_dark)))
    anchored_white = (
        (gray >= glyph_min_gray)
        & (chroma <= 82)
        & (local_dark <= 105)
        & ((gray.astype(np.int16) - local_dark.astype(np.int16)) >= 65)
    )

    valid = np.ones((sh, sw), dtype=bool)
    hud_cut = _resolve_bottom_hud_cutoff_y(fh)
    if ry2 > hud_cut:
        valid[max(0, hud_cut - ry1) :, :] = False
    top_cut = max(8, int(round(fh * 0.025)))
    if ry1 < top_cut:
        valid[: max(0, top_cut - ry1), :] = False

    mx, my, mw, mh = minimap_rect
    if mw > 0 and mh > 0:
        ix1 = max(0, mx - rx1 - 6)
        iy1 = max(0, my - ry1 - 6)
        ix2 = min(sw, (mx + mw + 6) - rx1)
        iy2 = min(sh, (my + mh + 6) - ry1)
        if ix2 > ix1 and iy2 > iy1:
            valid[iy1:iy2, ix1:ix2] = False

    anchored_white &= valid

    kw = max(7, int(round(11 * scale)) | 1)
    kh = max(1, int(round(3 * scale)) | 1)
    merged = cv2.dilate(anchored_white.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    min_w, max_w = 28.0 * scale, 220.0 * scale
    min_h, max_h = 8.0 * scale, 36.0 * scale
    pad_x = max(3, int(round(4 * scale)))
    pad_y = max(2, int(round(3 * scale)))

    results: List[NameplateCandidate] = []
    for cid in range(1, num):
        x, y, w, h, _ = stats[cid]
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        if w / float(max(1, h)) < 1.75:
            continue

        px1 = max(0, x - pad_x)
        py1 = max(0, y - pad_y)
        px2 = min(sw, x + w + pad_x)
        py2 = min(sh, y + h + pad_y)
        if not valid[py1:py2, px1:px2].all():
            continue

        # Trim dilation halo outside dark pill bezel so bright sky/clouds above/below cannot pollute checks
        inner_g = gray[y : y + h, x : x + w]
        inner_c = chroma[y : y + h, x : x + w]
        pill_dark = inner_g <= 118
        dark_rows = np.where(np.mean(pill_dark, axis=1) >= 0.25)[0]
        dark_cols = np.where(np.mean(pill_dark, axis=0) >= 0.25)[0]
        if dark_rows.size < 4 or dark_cols.size < 12:
            continue
        r0, r1 = int(dark_rows[0]), int(dark_rows[-1]) + 1
        c0, c1 = int(dark_cols[0]), int(dark_cols[-1]) + 1
        body_g = inner_g[r0:r1, c0:c1]
        body_c = inner_c[r0:r1, c0:c1]

        dark_frac = float(np.mean(body_g <= 118))
        white_mask = (body_g >= glyph_min_gray) & (body_c <= 82)
        stroke_frac = float(np.mean(white_mask))
        horiz_cov = float(np.mean(np.any(white_mask, axis=0)))
        if dark_frac < 0.24 or not (0.05 <= stroke_frac <= 0.65) or horiz_cov < 0.42:
            continue

        # Text strokes should cluster in vertical middle band inside the dark pill body
        bh_body = body_g.shape[0]
        if bh_body >= 6:
            mid_white = float(np.mean(white_mask[bh_body // 4 : (3 * bh_body) // 4 + 1, :]))
            edge_white = float(
                0.5 * (np.mean(white_mask[: max(1, bh_body // 5), :]) + np.mean(white_mask[bh_body - max(1, bh_body // 5) :, :]))
            )
            if mid_white <= edge_white:
                continue

        contrast = float(np.percentile(body_g, 90) - np.percentile(body_g, 20))
        if contrast < 75.0:
            continue

        score = dark_frac * 40.0 + horiz_cov * 35.0 + min(contrast, 180.0) * 0.15
        results.append(NameplateCandidate((rx1 + px1, ry1 + py1, rx1 + px2, ry1 + py2), score=score))

    results.sort(key=lambda c: c.score, reverse=True)
    return results


class _VisualFacingEstimator:
    """
    Profile-agnostic online mirror-template character facing & pose estimator.
    Learns standing/prone horizontal character appearance above the nameplate when
    sustained movement or an explicit orientation hint establishes facing, synthesizes
    the opposite mirror pair via cv2.flip(..., 1), scores Left vs Right via
    TM_CCOEFF_NORMED with a strict correlation floor, and detects rope climbing
    ("climbing") and prone posture so rock/rope noise never flips Left <-> Right.
    """

    CANON_W = 32
    CANON_H = 36
    JITTER_X = 14
    JITTER_Y = 4
    MIN_STAND_MATCH_SCORE = 0.48
    MIN_PRONE_MATCH_SCORE = 0.46

    def __init__(self) -> None:
        self._right_tpl: Optional[np.ndarray] = None
        self._left_tpl: Optional[np.ndarray] = None
        self._prone_right_tpl: Optional[np.ndarray] = None
        self._prone_left_tpl: Optional[np.ndarray] = None
        self._verified_count: int = 0
        self._prone_verified_count: int = 0
        self._prev_mm_pos: Optional[Tuple[float, float]] = None
        self._vel_dir: Optional[str] = None
        self._vel_streak: int = 0
        self._vel_accum_dx: float = 0.0
        self._climb_streak: int = 0
        self._climb_accum_dy: float = 0.0
        self._last_vel_time: float = 0.0
        self._conflict_dir: Optional[str] = None
        self._conflict_streak: int = 0
        self.last_pose: str = "stand"

    def reset_motion(self) -> None:
        """Reset transient minimap-velocity streaks (e.g. across portal/map switches)."""
        self._prev_mm_pos = None
        self._vel_dir = None
        self._vel_streak = 0
        self._vel_accum_dx = 0.0
        self._climb_streak = 0
        self._climb_accum_dy = 0.0
        self._last_vel_time = 0.0

    def reset_all(self) -> None:
        """Forget learned mirror templates and motion history completely."""
        self.reset_motion()
        self._right_tpl = None
        self._left_tpl = None
        self._prone_right_tpl = None
        self._prone_left_tpl = None
        self._verified_count = 0
        self._prone_verified_count = 0
        self._conflict_dir = None
        self._conflict_streak = 0
        self.last_pose = "stand"

    def observe_motion_pose(self, player_pos: Optional[Tuple[float, float]]) -> Tuple[Optional[str], Optional[str]]:
        """Update minimap-displacement streaks; return `(horizontal_dir, climb_pose)`."""
        if player_pos is None:
            return None, None
        px, py = float(player_pos[0]), float(player_pos[1])
        prev = self._prev_mm_pos
        self._prev_mm_pos = (px, py)
        if prev is None:
            return None, None

        dx = px - prev[0]
        dy = py - prev[1]
        if abs(dx) > 10.0 or abs(dy) > 10.0:
            self._vel_dir = None
            self._vel_streak = 0
            self._vel_accum_dx = 0.0
            self._climb_streak = 0
            self._climb_accum_dy = 0.0
            return None, None

        now_m = time.monotonic()
        if (now_m - self._last_vel_time) > 0.45:
            self._vel_dir = None
            self._vel_streak = 0
            self._vel_accum_dx = 0.0
            self._climb_streak = 0
            self._climb_accum_dy = 0.0

        if 0.4 <= abs(dx) <= 8.0 and abs(dy) <= 2.5:
            d = "right" if dx > 0.0 else "left"
            self._last_vel_time = now_m
            self._climb_streak = 0
            self._climb_accum_dy = 0.0
            if d == self._vel_dir:
                self._vel_streak += 1
                self._vel_accum_dx += dx
            else:
                self._vel_dir = d
                self._vel_streak = 1
                self._vel_accum_dx = dx
            if self._vel_streak >= 2 and abs(self._vel_accum_dx) >= 1.4:
                return d, None
            return None, None

        if abs(dx) >= 0.45:
            self._climb_streak = 0
            self._climb_accum_dy = 0.0

        if 0.25 <= abs(dy) <= 5.0 and abs(dx) <= 0.35:
            self._last_vel_time = now_m
            self._climb_streak += 1
            self._climb_accum_dy += dy
            if self._climb_streak >= 2 and abs(self._climb_accum_dy) >= 0.7:
                return None, "climbing"

        return None, None

    def observe_motion(self, player_pos: Optional[Tuple[float, float]]) -> Optional[str]:
        """Update minimap-displacement velocity streak; return sustained direction or None."""
        return self.observe_motion_pose(player_pos)[0]

    def _extract_patches(
        self,
        gray_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        scale: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract canonical torso+head tight patch and padded jitter-search ROI above nameplate."""
        fh, fw = gray_frame.shape[:2]
        nx1, ny1, nx2, _ = box
        cx = 0.5 * (nx1 + nx2)
        body_w = max(22.0 * scale, min(34.0 * scale, (nx2 - nx1) * 0.55)) * 2.0
        hw = body_w * 0.5
        y_top = ny1 - 52.0 * scale
        y_bot = ny1 - 4.0 * scale

        x1 = max(0, int(round(cx - hw)))
        x2 = min(fw, int(round(cx + hw)))
        y1 = max(0, int(round(y_top)))
        y2 = min(fh, int(round(y_bot)))
        if (x2 - x1) < 14 or (y2 - y1) < 14:
            return None, None

        tight_crop = gray_frame[y1:y2, x1:x2]
        tight = cv2.resize(tight_crop, (self.CANON_W, self.CANON_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        if float(np.std(tight)) < 2.0:
            return None, None

        pad_x = (self.JITTER_X / float(self.CANON_W)) * body_w
        pad_y = (self.JITTER_Y / float(self.CANON_H)) * (y_bot - y_top)
        req_x1 = int(round(cx - hw - pad_x))
        req_x2 = int(round(cx + hw + pad_x))
        req_y1 = int(round(y_top - pad_y))
        req_y2 = int(round(y_bot + pad_y))
        sx1 = max(0, req_x1)
        sx2 = min(fw, req_x2)
        sy1 = max(0, req_y1)
        sy2 = min(fh, req_y2)
        search_w = self.CANON_W + 2 * self.JITTER_X
        search_h = self.CANON_H + 2 * self.JITTER_Y
        if (sx2 - sx1) < (x2 - x1) or (sy2 - sy1) < (y2 - y1):
            return tight, None

        search_crop = gray_frame[sy1:sy2, sx1:sx2]
        b_top = max(0, sy1 - req_y1)
        b_bot = max(0, req_y2 - sy2)
        b_left = max(0, sx1 - req_x1)
        b_right = max(0, req_x2 - sx2)
        if b_top or b_bot or b_left or b_right:
            search_crop = cv2.copyMakeBorder(
                search_crop,
                b_top,
                b_bot,
                b_left,
                b_right,
                cv2.BORDER_REPLICATE,
            )
        search = cv2.resize(search_crop, (search_w, search_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        return tight, search

    def _detect_rope_climb(
        self,
        gray_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        scale: float,
    ) -> Tuple[bool, float]:
        """Detect vertical rope or ladder rails running continuously above head and below nameplate."""
        fh, fw = gray_frame.shape[:2]
        nx1, ny1, nx2, ny2 = box
        cx = 0.5 * (nx1 + nx2)
        eff_unit = max(9.0 * scale, min(28.0 * scale, float(max(1, ny2 - ny1))))
        hw = max(6, int(round(1.0 * eff_unit)))

        x1 = max(0, int(round(cx - hw)))
        x2 = min(fw, int(round(cx + hw + 1)))
        y_a1 = max(0, int(round(ny1 - 5.0 * eff_unit)))
        y_a2 = max(0, int(round(ny1 - 3.1 * eff_unit)))
        y_b1 = min(fh, int(round(ny2 + 0.18 * eff_unit)))
        y_b2 = min(fh, int(round(ny2 + 2.2 * eff_unit)))

        if (x2 - x1) < 7 or (y_a2 - y_a1) < 4 or (y_b2 - y_b1) < 4:
            return False, 0.0

        above = gray_frame[y_a1:y_a2, x1:x2].astype(np.float32)
        below = gray_frame[y_b1:y_b2, x1:x2].astype(np.float32)
        gxa = np.abs(cv2.Sobel(above, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
        gya = np.abs(cv2.Sobel(above, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=0)
        gxb = np.abs(cv2.Sobel(below, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
        gyb = np.abs(cv2.Sobel(below, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=0)

        med_a = float(np.median(gxa)) + 1.0
        med_b = float(np.median(gxb)) + 1.0
        cols = gxa.shape[0]
        best_score = 0.0
        for c in range(1, cols - 1):
            if float(gxa[c]) < 12.0:
                continue
            va = float(gxa[c]) / max(1.0, float(gya[c]))
            peak_a = float(gxa[c]) / med_a
            k_lo = max(1, c - 1)
            k_hi = min(cols - 1, c + 2)
            vb_best = 0.0
            gx_b_max = 0.0
            for k in range(k_lo, k_hi):
                gx_b_val = float(gxb[k])
                if gx_b_val > gx_b_max:
                    gx_b_max = gx_b_val
                vb_k = gx_b_val / max(1.0, float(gyb[k]))
                if vb_k > vb_best:
                    vb_best = vb_k
            if gx_b_max < 12.0:
                continue
            peak_b = gx_b_max / med_b
            min_v = min(va, vb_best)
            min_p = min(peak_a, peak_b)
            if min_v >= 1.75 and min_p >= 1.70:
                score = min_v * min_p
                if score > best_score:
                    best_score = score

        if best_score >= 3.2:
            conf = min(0.96, 0.72 + 0.05 * min(4.8, best_score - 3.2))
            return True, conf
        return False, 0.0

    def _assess_prone(
        self,
        gray_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        scale: float,
        search: Optional[np.ndarray],
        best_stand_score: Optional[float],
        vel_dir: Optional[str],
        teach_dir: Optional[str],
        facing_hint: Optional[str],
        min_margin: float,
    ) -> Tuple[bool, Optional[str], float, str]:
        """
        Identify prone ('lying down') posture where the character silhouette drops into
        the lower strip above the nameplate while the upper strip reveals background.
        Returns `(is_prone, direction, confidence, source)`.
        """
        # Actively translating horizontally means walking/standing rather than stationary prone
        if best_stand_score is None and vel_dir is not None:
            return False, None, 0.0, ""
        if best_stand_score is not None and best_stand_score >= 0.52:
            return False, None, 0.0, ""

        fh, fw = gray_frame.shape[:2]
        nx1, ny1, nx2, ny2 = box
        cx = 0.5 * (nx1 + nx2)
        eff_unit = max(9.0 * scale, min(28.0 * scale, float(max(1, ny2 - ny1))))
        hw = max(12, int(round(1.6 * eff_unit)))
        x1 = max(0, int(round(cx - hw)))
        x2 = min(fw, int(round(cx + hw)))
        y_top = max(0, int(round(ny1 - 4.0 * eff_unit)))
        y_mid = max(0, int(round(ny1 - 2.0 * eff_unit)))
        y_bot = max(0, min(fh, int(round(ny1 - max(2.0, 0.18 * eff_unit)))))

        if (x2 - x1) < 12 or (y_mid - y_top) < 6 or (y_bot - y_mid) < 6:
            return False, None, 0.0, ""

        upper_raw = gray_frame[y_top:y_mid, x1:x2].astype(np.float32)
        lower_raw = gray_frame[y_mid:y_bot, x1:x2].astype(np.float32)
        std_u = float(np.std(upper_raw))
        std_l = float(np.std(lower_raw))
        if std_l < max(16.0, std_u * 1.32 + 3.0):
            return False, None, 0.0, ""

        lower_canon = cv2.resize(lower_raw, (self.CANON_W, 18), interpolation=cv2.INTER_AREA).astype(np.float32)

        # Optional online mirror templates tailored specifically to the lower prone band
        if teach_dir in ("left", "right"):
            if self._prone_right_tpl is None or self._prone_left_tpl is None:
                canon_pr = lower_canon.copy() if teach_dir == "right" else cv2.flip(lower_canon, 1)
                self._prone_right_tpl = canon_pr
                self._prone_left_tpl = cv2.flip(canon_pr, 1)
                self._prone_verified_count = 1
                return True, teach_dir, 0.80, "visual"

        if (
            self._prone_right_tpl is not None
            and self._prone_left_tpl is not None
            and search is not None
            and search.shape[0] >= self._prone_right_tpl.shape[0]
        ):
            lower_search = search[18:, :]
            res_pr = cv2.matchTemplate(lower_search, self._prone_right_tpl, cv2.TM_CCOEFF_NORMED)
            res_pl = cv2.matchTemplate(lower_search, self._prone_left_tpl, cv2.TM_CCOEFF_NORMED)
            score_pr = float(res_pr.max())
            score_pl = float(res_pl.max())
            diff_p = abs(score_pr - score_pl)
            best_p = max(score_pr, score_pl)
            vis_p = "right" if score_pr >= score_pl else "left"
            if teach_dir in ("left", "right") and teach_dir == vis_p and best_p >= 0.42:
                sample_pr = lower_canon if teach_dir == "right" else cv2.flip(lower_canon, 1)
                self._prone_right_tpl = (0.85 * self._prone_right_tpl + 0.15 * sample_pr).astype(np.float32)
                self._prone_left_tpl = cv2.flip(self._prone_right_tpl, 1)
                self._prone_verified_count += 1
            if best_p >= self.MIN_PRONE_MATCH_SCORE and diff_p >= min_margin:
                return True, vis_p, max(0.55, min(1.0, 0.55 + diff_p * 3.5)), "visual"

        # Zero-shot head-crest gradient asymmetry: prone head concentrates edge density on facing side
        gx = np.abs(cv2.Sobel(lower_raw, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(lower_raw, cv2.CV_32F, 0, 1, ksize=3))
        mag = gx + 0.5 * gy
        half = lower_raw.shape[1] // 2
        if half >= 4:
            edge_l = float(mag[:, 1:half].mean())
            edge_r = float(mag[:, half:-1].mean())
            asym = (edge_r - edge_l) / max(1.0, edge_r + edge_l)
            if asym <= -0.14:
                return True, "left", min(0.92, 0.58 + abs(asym) * 0.60), "visual"
            if asym >= 0.14:
                return True, "right", min(0.92, 0.58 + abs(asym) * 0.60), "visual"

        if teach_dir in ("left", "right"):
            return True, teach_dir, 0.68, ("velocity" if facing_hint is None else "input")
        return True, None, 0.0, "prone_ambiguous"

    def estimate_pose(
        self,
        gray_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        scale: float,
        vel_dir: Optional[str] = None,
        vel_pose: Optional[str] = None,
        facing_hint: Optional[str] = None,
        min_margin: float = 0.03,
    ) -> Tuple[Optional[str], float, str, str]:
        """
        Return `(direction_or_climb, confidence, source, pose)` where `pose` is
        `"stand" | "prone" | "climbing"` and `direction_or_climb` is
        `"left" | "right" | "climbing" | None`.
        """
        teach_dir: Optional[str] = (
            facing_hint if facing_hint in ("left", "right") else vel_dir
        )
        tight, search = self._extract_patches(gray_frame, box, scale)
        if tight is None:
            if vel_pose == "climbing":
                self.last_pose = "climbing"
                return "climbing", 0.80, "velocity", "climbing"
            if teach_dir is not None:
                self.last_pose = "stand"
                return teach_dir, 0.65, ("velocity" if facing_hint is None else "input"), "stand"
            return None, 0.0, "occluded", self.last_pose

        score_r: Optional[float] = None
        score_l: Optional[float] = None
        best_score: Optional[float] = None
        diff: float = 0.0
        vis_dir: Optional[str] = None
        if self._right_tpl is not None and self._left_tpl is not None and search is not None:
            res_r = cv2.matchTemplate(search, self._right_tpl, cv2.TM_CCOEFF_NORMED)
            res_l = cv2.matchTemplate(search, self._left_tpl, cv2.TM_CCOEFF_NORMED)
            score_r = float(res_r.max())
            score_l = float(res_l.max())
            diff = abs(score_r - score_l)
            vis_dir = "right" if score_r >= score_l else "left"
            best_score = max(score_r, score_l)

        # 1. Rope / ladder climbing (highest priority so rope climb is never reported as Left/Right)
        if vel_pose == "climbing" and (best_score is None or best_score < 0.65):
            self.last_pose = "climbing"
            return "climbing", 0.85, "velocity", "climbing"

        rope_hit, rope_conf = self._detect_rope_climb(gray_frame, box, scale)
        if rope_hit and (best_score is None or best_score < 0.58):
            self.last_pose = "climbing"
            return "climbing", rope_conf, "visual", "climbing"

        # 2. Prone ('lying down') detection & lower-band orientation (prevents flipping from upper rock)
        is_prone, prone_dir, prone_conf, prone_src = self._assess_prone(
            gray_frame, box, scale, search, best_score, vel_dir, teach_dir, facing_hint, min_margin
        )
        if is_prone:
            self.last_pose = "prone"
            return prone_dir, prone_conf, prone_src, "prone"

        self.last_pose = "stand"

        # 3. Initial standing mirror-pair learning
        if self._right_tpl is None or self._left_tpl is None:
            if teach_dir is None:
                return None, 0.0, "unlearned", "stand"
            canon_r = tight.copy() if teach_dir == "right" else cv2.flip(tight, 1)
            self._right_tpl = canon_r
            self._left_tpl = cv2.flip(canon_r, 1)
            self._verified_count = 1
            return teach_dir, 0.78, ("velocity" if facing_hint is None else "visual"), "stand"

        if search is None or best_score is None or vis_dir is None:
            if teach_dir is not None:
                return teach_dir, 0.65, "velocity", "stand"
            return None, 0.0, "edge", "stand"

        if teach_dir is not None:
            if teach_dir == vis_dir:
                self._conflict_dir = None
                self._conflict_streak = 0
                if best_score >= 0.42:
                    sample_r = tight if teach_dir == "right" else cv2.flip(tight, 1)
                    self._right_tpl = (0.85 * self._right_tpl + 0.15 * sample_r).astype(np.float32)
                    self._left_tpl = cv2.flip(self._right_tpl, 1)
                    self._verified_count += 1
            elif diff >= max(0.05, min_margin * 1.5):
                if self._conflict_dir == teach_dir:
                    self._conflict_streak += 1
                else:
                    self._conflict_dir = teach_dir
                    self._conflict_streak = 1
                if self._conflict_streak >= 4:
                    canon_r = tight.copy() if teach_dir == "right" else cv2.flip(tight, 1)
                    self._right_tpl = canon_r
                    self._left_tpl = cv2.flip(canon_r, 1)
                    self._conflict_streak = 0
                    self._verified_count = 1
                    return teach_dir, 0.75, "velocity", "stand"

        # Strict template match quality floor prevents rock/cliff noise from flipping direction
        if best_score >= self.MIN_STAND_MATCH_SCORE and diff >= min_margin:
            conf = max(0.50, min(1.0, 0.50 + diff * 3.5))
            return vis_dir, conf, "visual", "stand"

        if teach_dir is not None:
            return teach_dir, 0.68, ("velocity" if facing_hint is None else "input"), "stand"
        return None, 0.0, "ambiguous", "stand"

    def estimate(
        self,
        gray_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        scale: float,
        vel_dir: Optional[str] = None,
        facing_hint: Optional[str] = None,
        min_margin: float = 0.03,
        vel_pose: Optional[str] = None,
    ) -> Tuple[Optional[str], float, str]:
        """
        Return `(direction_or_climb, confidence, source)` using online mirror templates,
        rope-climb detection, and prone asymmetry analysis.
        """
        f_dir, f_conf, f_src, _ = self.estimate_pose(
            gray_frame,
            box,
            scale=scale,
            vel_dir=vel_dir,
            vel_pose=vel_pose,
            facing_hint=facing_hint,
            min_margin=min_margin,
        )
        return f_dir, f_conf, f_src


class PlayerScreenTracker:
    """
    Hybrid screen-space player tracker:
    - Discovers own IGN once via non-blocking HUD OCR (or configured `character_name`).
    - Acquires and locks onto own crisp grayscale nameplate template (`TM_CCOEFF_NORMED`).
    - Computes torso/weapon-center screen coordinate `(sx, sy)` matching combat reach envelopes.
    - Returns `None` during brief occlusions so the caller seamlessly falls back to calibrated
      minimap camera projection.
    """

    def __init__(self, ocr_fn: Optional[Callable[[np.ndarray], List[OcrTextBox]]] = None) -> None:
        self._ocr_fn: Callable[[np.ndarray], List[OcrTextBox]] = ocr_fn or run_ocr_on_frame
        self._lock = threading.RLock()
        self._hud_character_name: str = ""
        self._manual_override_name: str = ""
        self._hud_scan_attempted: bool = False
        self._last_hud_ocr_time: float = 0.0
        self._hud_worker_running: bool = False
        self._cand_worker_running: bool = False
        self._last_cand_ocr_time: float = 0.0

        self._nameplate_template: Optional[np.ndarray] = None  # Grayscale pill crop
        self._nameplate_preview_bgr: Optional[np.ndarray] = None
        self._template_verified_by_name: bool = False
        self._template_frame_shape: Optional[Tuple[int, int]] = None
        self._last_pill_box: Optional[Tuple[int, int, int, int]] = None
        self._last_match_score: float = 0.0
        self._last_cam_prior: Optional[Tuple[float, float]] = None
        self._last_minimap_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._smoothed_anchor: Optional[Tuple[float, float]] = None
        self._solo_cand_anchor: Optional[Tuple[float, float]] = None
        self._solo_cand_streak: int = 0
        self._logged_lock_once: bool = False
        self._last_global_scan_time: float = 0.0
        self._facing_estimator = _VisualFacingEstimator()

    def reset(self, keep_hud_name: bool = True, clear_manual: bool = False) -> None:
        """Clear locked nameplate template and transient tracking state."""
        with self._lock:
            if not keep_hud_name:
                self._hud_character_name = ""
                self._hud_scan_attempted = False
                self._last_hud_ocr_time = 0.0
            if clear_manual:
                self._manual_override_name = ""
            self._nameplate_template = None
            self._nameplate_preview_bgr = None
            self._template_verified_by_name = False
            self._template_frame_shape = None
            self._last_pill_box = None
            self._last_match_score = 0.0
            self._last_cam_prior = None
            self._smoothed_anchor = None
            self._solo_cand_anchor = None
            self._solo_cand_streak = 0
            self._logged_lock_once = False
            self._last_global_scan_time = 0.0
            if not keep_hud_name or clear_manual:
                self._facing_estimator.reset_all()
            else:
                self._facing_estimator.reset_motion()
            name_now = self.get_target_name()
            src_now = self.get_name_source(locked=False)
        context.player_tracking_mode = "camera"
        if not keep_hud_name:
            context.set_facing(None)
        if not keep_hud_name or not name_now:
            context.set_nameplate_state("", "unscanned" if not keep_hud_name else src_now, False, 0.0, None)
        else:
            context.set_nameplate_state(name_now, src_now, False, 0.0, None)

    def request_reidentify(self, manual_name: Optional[str] = None) -> None:
        """
        Trigger a manual one-shot re-identification pass on the next captured frame.
        If `manual_name` is non-empty, lock using that exact IGN; if empty/None, re-run HUD auto-OCR once.
        """
        cleaned = (manual_name or "").strip() if manual_name is not None else None
        with self._lock:
            self._nameplate_template = None
            self._nameplate_preview_bgr = None
            self._template_verified_by_name = False
            self._last_pill_box = None
            self._smoothed_anchor = None
            self._solo_cand_anchor = None
            self._solo_cand_streak = 0
            self._logged_lock_once = False
            self._last_global_scan_time = 0.0
            if cleaned is not None and cleaned:
                self._manual_override_name = cleaned
                self._hud_scan_attempted = True
                target = self.get_target_name()
                context.set_nameplate_state(target, self.get_name_source(locked=False), False, 0.0, None)
            else:
                self._manual_override_name = ""
                self._hud_character_name = ""
                self._hud_scan_attempted = False
                self._last_hud_ocr_time = 0.0
                cfg_name = str(config.get("vision.player_tracker.character_name", "") or "").strip()
                if cfg_name:
                    context.set_nameplate_state(cfg_name, "config", False, 0.0, None)
                else:
                    context.set_nameplate_state("", "pending", False, 0.0, None)
        logger.info(f"Manual nameplate re-identification queued (manual_name={cleaned!r}).")

    def get_name_source(self, locked: bool = False) -> str:
        """Return display source classification for current IGN/nameplate state."""
        cfg_name = str(config.get("vision.player_tracker.character_name", "") or "").strip()
        if cfg_name:
            return "config"
        with self._lock:
            if self._manual_override_name:
                return "manual"
            if self._hud_character_name:
                return "auto" if locked else "hud_only"
            if self._hud_worker_running:
                return "pending"
            if self._hud_scan_attempted:
                return "failed"
            return "unscanned"

    def get_target_name(self) -> str:
        cfg_name = str(config.get("vision.player_tracker.character_name", "") or "").strip()
        if cfg_name:
            return cfg_name
        with self._lock:
            if self._manual_override_name:
                return self._manual_override_name
            return self._hud_character_name

    def resolve_hud_name_sync(
        self,
        frame: np.ndarray,
        hp_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[str]:
        """Synchronously OCR the HUD IGN region (anchored left of HP bar or configured box) once."""
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return None
        fh, fw = frame.shape[:2]

        rois: List[Tuple[int, int, int, int]] = []
        # 1. Configured normalized HUD name box
        box = config.get("vision.player_tracker.hud_name_box", [0.25, 0.93, 0.14, 0.07])
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            box = [0.25, 0.93, 0.14, 0.07]
        cx1 = max(0, min(fw - 1, int(round(fw * float(box[0])))))
        cy1 = max(0, min(fh - 1, int(round(fh * float(box[1])))))
        cx2 = max(cx1 + 4, min(fw, int(round(fw * (float(box[0]) + float(box[2]))))))
        cy2 = max(cy1 + 4, min(fh, int(round(fh * (float(box[1]) + float(box[3]))))))
        rois.append((cx1, cy1, cx2, cy2))

        # 2. Dynamic anchor directly left of detected red HP bar when available
        if hp_box is not None and hp_box[2] >= 20:
            hx, hy, _, hh = hp_box
            dx1 = max(0, hx - max(90, int(round(fw * 0.16))))
            dx2 = max(dx1 + 24, hx - 4)
            dy1 = max(0, hy - max(24, int(round(fh * 0.042))))
            dy2 = min(fh, hy + max(16, hh) + 8)
            rois.append((dx1, dy1, dx2, dy2))

        name: Optional[str] = None
        for rx1, ry1, rx2, ry2 in rois:
            crop = frame[ry1:ry2, rx1:rx2]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            candidate = parse_hud_character_name(self._ocr_fn(up))
            if candidate:
                name = candidate
                break

        with self._lock:
            self._hud_scan_attempted = True
            if name:
                self._hud_character_name = name
        if name:
            context.set_nameplate_state(name, self.get_name_source(locked=bool(self._nameplate_template is not None)), bool(self._nameplate_template is not None), self._last_match_score, self._nameplate_preview_bgr)
            logger.info(f"Resolved character IGN from HUD: '{name}'")
        elif not self.get_target_name():
            context.set_nameplate_state("", "failed", False, 0.0, None)
        return name

    def _maybe_start_async_hud_ocr(
        self,
        frame: np.ndarray,
        hp_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        if self.get_target_name() or not context.hud_valid:
            return
        with self._lock:
            if self._hud_scan_attempted or self._hud_worker_running:
                return
            self._last_hud_ocr_time = time.monotonic()
            self._hud_worker_running = True
        context.set_nameplate_state("", "pending", False, 0.0, None)
        snapshot = frame.copy()

        def _worker() -> None:
            try:
                self.resolve_hud_name_sync(snapshot, hp_box=hp_box)
            except Exception as e:
                logger.debug(f"HUD IGN OCR skipped: {e}")
                with self._lock:
                    self._hud_scan_attempted = True
                if not self.get_target_name():
                    context.set_nameplate_state("", "failed", False, 0.0, None)
            finally:
                with self._lock:
                    self._hud_worker_running = False

        threading.Thread(target=_worker, name="HudIgnOcrWorker", daemon=True).start()

    @staticmethod
    def _compute_torso_anchor(pill_box: Tuple[int, int, int, int], frame_h: int) -> Tuple[float, float]:
        px1, py1, px2, _ = pill_box
        ref_h = max(360.0, float(config.get("vision.player_tracker.reference_frame_height", 1080)))
        torso_off = float(config.get("vision.player_tracker.torso_offset_px", 48.0)) * (frame_h / ref_h)
        ax = (px1 + px2) * 0.5
        ay = max(4.0, py1 - torso_off)
        return (ax, ay)

    def _lock_template_from_box(
        self,
        gray_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        verified_by_name: bool,
        bgr_frame: Optional[np.ndarray] = None,
        match_score: float = 1.0,
    ) -> None:
        x1, y1, x2, y2 = bbox
        tpl = gray_frame[y1:y2, x1:x2].copy()
        if tpl.size == 0:
            return
        preview = bgr_frame[y1:y2, x1:x2].copy() if (bgr_frame is not None and bgr_frame.size > 0) else None
        fh, fw = gray_frame.shape[:2]
        with self._lock:
            self._nameplate_template = tpl
            if preview is not None:
                self._nameplate_preview_bgr = preview
            self._template_verified_by_name = verified_by_name
            self._template_frame_shape = (fh, fw)
            self._last_pill_box = bbox
            self._last_match_score = float(match_score)
            self._solo_cand_anchor = None
            self._solo_cand_streak = 0
            target_name = self.get_target_name()
            src = self.get_name_source(locked=True)
            context.set_nameplate_state(target_name, src, True, score=float(match_score), preview_bgr=self._nameplate_preview_bgr)
            if verified_by_name and not self._logged_lock_once:
                self._logged_lock_once = True
                logger.info(f"Locked visual nameplate template at {bbox} ({x2-x1}x{y2-y1})")

    def _verify_candidate_with_ocr_detail(
        self,
        frame: np.ndarray,
        cand: NameplateCandidate,
        target_name: str,
    ) -> Tuple[float, bool]:
        """Return `(best_similarity, has_readable_ocr_text)` so empty OCR NEVER invalidates a good lock."""
        x1, y1, x2, y2 = cand.bbox
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return 0.0, False
        up = cv2.resize(patch, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        boxes = self._ocr_fn(up)
        readable = any(len(_NON_ALNUM_RE.sub("", (b.text or ""))) >= 2 for b in boxes)
        best = 0.0
        for box in boxes:
            best = max(best, name_similarity(box.text, target_name))
        return best, readable

    def _verify_candidate_with_ocr(
        self,
        frame: np.ndarray,
        cand: NameplateCandidate,
        target_name: str,
    ) -> float:
        sim, _ = self._verify_candidate_with_ocr_detail(frame, cand, target_name)
        return sim

    def _acquire_nameplate_sync_or_async(
        self,
        frame: np.ndarray,
        gray_frame: np.ndarray,
        minimap_rect: Tuple[int, int, int, int],
        camera_prior: Optional[Tuple[float, float]],
        detected_strangers: Sequence[Tuple[int, int]],
        sync_ocr: bool = False,
    ) -> Optional[Tuple[int, int, int, int]]:
        cands = detect_nameplate_pills(frame, minimap_rect=minimap_rect)
        if not cands:
            self._solo_cand_streak = 0
            return None

        if camera_prior is not None:
            cx_p, cy_p = camera_prior
            cands.sort(key=lambda c: ((c.center[0] - cx_p) ** 2 + (c.center[1] - cy_p) ** 2) ** 0.5)

        target_name = self.get_target_name()
        if target_name:
            if sync_ocr:
                for cand in cands[:6]:
                    if self._verify_candidate_with_ocr(frame, cand, target_name) >= 0.68:
                        self._lock_template_from_box(gray_frame, cand.bbox, verified_by_name=True, bgr_frame=frame, match_score=1.0)
                        return cand.bbox
                return None

            now = time.monotonic()
            with self._lock:
                if self._cand_worker_running or (now - self._last_cand_ocr_time < 0.75):
                    return None
                self._last_cand_ocr_time = now
                self._cand_worker_running = True
            snap = frame.copy()
            snap_gray = gray_frame.copy()
            top_cands = list(cands[:6])

            def _worker() -> None:
                try:
                    for cand in top_cands:
                        if self._verify_candidate_with_ocr(snap, cand, target_name) >= 0.68:
                            self._lock_template_from_box(snap_gray, cand.bbox, verified_by_name=True, bgr_frame=snap, match_score=1.0)
                            return
                except Exception as e:
                    logger.debug(f"Candidate nameplate OCR error: {e}")
                finally:
                    with self._lock:
                        self._cand_worker_running = False

            threading.Thread(target=_worker, name="NameplateAcquireWorker", daemon=True).start()
            return None

        # Solo fallback when IGN OCR could not read name: lock only if NO strangers on minimap and clean consistent pill
        if len(detected_strangers) == 0 and len(cands) <= 2:
            top = cands[0]
            cx, cy = top.center
            if self._solo_cand_anchor is not None:
                dist = ((cx - self._solo_cand_anchor[0]) ** 2 + (cy - self._solo_cand_anchor[1]) ** 2) ** 0.5
                if dist <= 35.0:
                    self._solo_cand_streak += 1
                else:
                    self._solo_cand_streak = 1
            else:
                self._solo_cand_streak = 1
            self._solo_cand_anchor = (cx, cy)
            if self._solo_cand_streak >= 3:
                self._lock_template_from_box(gray_frame, top.bbox, verified_by_name=False, bgr_frame=frame, match_score=0.85)
                return top.bbox
        else:
            self._solo_cand_streak = 0
        return None

    def _match_template_in_region(
        self,
        gray_frame: np.ndarray,
        tpl: np.ndarray,
        roi: Tuple[int, int, int, int],
        minimap_rect: Tuple[int, int, int, int],
    ) -> Tuple[float, Optional[Tuple[int, int, int, int]]]:
        fh, fw = gray_frame.shape[:2]
        th, tw = tpl.shape[:2]
        rx1, ry1, rx2, ry2 = roi
        hud_cut = _resolve_bottom_hud_cutoff_y(fh)
        rx1 = max(0, int(rx1))
        ry1 = max(max(8, int(round(fh * 0.025))), int(ry1))
        rx2 = min(fw, int(rx2))
        ry2 = min(hud_cut, int(ry2))
        if rx2 - rx1 < tw or ry2 - ry1 < th:
            return 0.0, None

        sub = gray_frame[ry1:ry2, rx1:rx2]
        if sub.ndim == 3:
            sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)

        # Mask out minimap overlap scores cleanly so template cannot lock onto minimap header
        mx, my, mw, mh = minimap_rect
        if mw > 0 and mh > 0:
            ix1 = max(0, (mx - 6) - rx1)
            iy1 = max(0, (my - 6) - ry1)
            ix2 = min(res.shape[1], (mx + mw + 6) - rx1)
            iy2 = min(res.shape[0], (my + mh + 6) - ry1)
            if ix2 > ix1 and iy2 > iy1:
                res[iy1:iy2, ix1:ix2] = -1.0

        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        bx1 = rx1 + int(max_loc[0])
        by1 = ry1 + int(max_loc[1])
        return float(max_val), (bx1, by1, bx1 + tw, by1 + th)

    def _apply_smoothing(self, raw_anchor: Tuple[float, float]) -> Tuple[float, float]:
        if self._smoothed_anchor is None:
            self._smoothed_anchor = raw_anchor
            return raw_anchor
        sx_prev, sy_prev = self._smoothed_anchor
        dist = ((raw_anchor[0] - sx_prev) ** 2 + (raw_anchor[1] - sy_prev) ** 2) ** 0.5
        if dist <= 3.5:
            # Suppress 1px subpixel jitter while preserving zero lag on jumps/movement
            alpha = 0.55
            smoothed = (sx_prev + alpha * (raw_anchor[0] - sx_prev), sy_prev + alpha * (raw_anchor[1] - sy_prev))
        else:
            smoothed = raw_anchor
        self._smoothed_anchor = smoothed
        return smoothed

    def _maybe_start_async_solo_verify(
        self,
        frame: np.ndarray,
        cand_box: Tuple[int, int, int, int],
        target_name: str,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if self._cand_worker_running or (now - self._last_cand_ocr_time < 0.75):
                return
            self._last_cand_ocr_time = now
            self._cand_worker_running = True
        snap = frame.copy()

        def _worker() -> None:
            try:
                sim, readable = self._verify_candidate_with_ocr_detail(snap, NameplateCandidate(cand_box), target_name)
                if sim >= 0.68:
                    with self._lock:
                        self._template_verified_by_name = True
                        src = self.get_name_source(locked=True)
                        context.set_nameplate_state(target_name, src, True, score=self._last_match_score, preview_bgr=self._nameplate_preview_bgr)
                elif readable and sim < 0.40:
                    # Only unlock if OCR explicitly read a DIFFERENT conflicting player name (never on empty OCR!)
                    self.reset(keep_hud_name=True)
            except Exception as e:
                logger.debug(f"Async solo nameplate verification error: {e}")
            finally:
                with self._lock:
                    self._cand_worker_running = False

        threading.Thread(target=_worker, name="NameplateSoloVerifyWorker", daemon=True).start()

    def update(
        self,
        frame: Optional[np.ndarray],
        minimap_rect: Tuple[int, int, int, int] = (0, 0, 0, 0),
        camera_prior: Optional[Tuple[float, float]] = None,
        detected_strangers: Sequence[Tuple[int, int]] = (),
        sync_ocr: bool = False,
        hp_box: Optional[Tuple[int, int, int, int]] = None,
        player_pos: Optional[Tuple[float, float]] = None,
        facing_hint: Optional[str] = None,
    ) -> Optional[Tuple[float, float]]:
        """
        Locate the player character visually on `frame` and return torso-center `(sx, sy)`.
        Returns `None` if disabled or currently occluded so the caller keeps camera fallback.
        """
        if not bool(config.get("vision.player_tracker.enabled", True)):
            context.player_tracking_mode = "camera"
            return None
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return None

        fh, fw = frame.shape[:2]
        if self._template_frame_shape is not None and self._template_frame_shape != (fh, fw):
            self.reset(keep_hud_name=True)

        # Map transition check -> keep character name & template, drop stale screen box prior
        if (
            self._last_minimap_rect[2] > 0
            and minimap_rect[2] > 0
            and (
                abs(minimap_rect[2] - self._last_minimap_rect[2]) > 8
                or abs(minimap_rect[3] - self._last_minimap_rect[3]) > 8
            )
        ):
            self._last_pill_box = None
            self._smoothed_anchor = None
            self._facing_estimator.reset_motion()
        if minimap_rect[2] > 0:
            self._last_minimap_rect = minimap_rect

        facing_enabled = bool(config.get("vision.player_tracker.facing_detection_enabled", True))
        if facing_enabled:
            vel_dir, vel_pose = self._facing_estimator.observe_motion_pose(player_pos)
        else:
            vel_dir, vel_pose = None, None

        if sync_ocr:
            if not self.get_target_name() and not self._hud_scan_attempted:
                self.resolve_hud_name_sync(frame, hp_box=hp_box)
        else:
            self._maybe_start_async_hud_ocr(frame, hp_box=hp_box)

        gray_cache: Optional[np.ndarray] = None

        def _get_gray() -> np.ndarray:
            nonlocal gray_cache
            if gray_cache is None:
                gray_cache = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return gray_cache

        matched_box: Optional[Tuple[int, int, int, int]] = None
        threshold = float(config.get("vision.player_tracker.match_threshold", 0.68))
        rescan_gap = max(0.0, float(config.get("vision.player_tracker.global_rescan_interval_sec", 0.35)))
        now_mono = time.monotonic()

        with self._lock:
            tpl = self._nameplate_template
            last_box = self._last_pill_box
            verified = self._template_verified_by_name

        # If HUD name resolved after a tentative solo lock, verify once (never wipe on unreadable OCR)
        target_name = self.get_target_name()
        if tpl is not None and not verified and target_name and last_box is not None:
            if sync_ocr:
                sim, readable = self._verify_candidate_with_ocr_detail(frame, NameplateCandidate(last_box), target_name)
                if sim >= 0.68:
                    with self._lock:
                        self._template_verified_by_name = True
                        verified = True
                elif readable and sim < 0.40:
                    self.reset(keep_hud_name=True)
                    tpl = None
            else:
                self._maybe_start_async_solo_verify(frame, last_box, target_name)

        if tpl is not None:
            ref_h = max(360.0, float(config.get("vision.player_tracker.reference_frame_height", 1080)))
            scale = max(0.5, fh / ref_h)
            radius = max(120, int(round(float(config.get("vision.player_tracker.search_radius_px", 260)) * scale)))

            if last_box is not None:
                cx_prev = (last_box[0] + last_box[2]) * 0.5
                cy_prev = (last_box[1] + last_box[3]) * 0.5
                if camera_prior is not None and self._last_cam_prior is not None:
                    cx_prev += camera_prior[0] - self._last_cam_prior[0]
                    cy_prev += camera_prior[1] - self._last_cam_prior[1]
                # Slice local ROI from BGR frame BEFORE grayscale conversion (<0.5ms vs 5.3ms full-frame cvtColor)
                score, cand_box = self._match_template_in_region(
                    frame,
                    tpl,
                    (int(cx_prev - radius), int(cy_prev - radius), int(cx_prev + radius), int(cy_prev + radius)),
                    minimap_rect,
                )
                if score >= threshold and cand_box is not None:
                    matched_box = cand_box
                    self._last_match_score = score

            if matched_box is None and (sync_ocr or (now_mono - self._last_global_scan_time) >= rescan_gap):
                self._last_global_scan_time = now_mono
                global_thr = max(threshold + 0.05, 0.75)
                score, cand_box = self._match_template_in_region(_get_gray(), tpl, (0, 0, fw, fh), minimap_rect)
                if score >= global_thr and cand_box is not None:
                    jump_dist = 0.0
                    if last_box is not None:
                        jump_dist = (
                            ((cand_box[0] - last_box[0]) ** 2 + (cand_box[1] - last_box[1]) ** 2) ** 0.5
                        )
                    # Guard against snapping far away onto random scenery/bushes or another player
                    if jump_dist > 280.0 * scale:
                        local_pills = detect_nameplate_pills(
                            frame,
                            minimap_rect=minimap_rect,
                            search_roi=(
                                cand_box[0] - 18,
                                cand_box[1] - 12,
                                cand_box[2] + 18,
                                cand_box[3] + 12,
                            ),
                        )
                        if not local_pills:
                            cand_box = None
                        elif len(detected_strangers) > 0 and not verified:
                            if target_name and sync_ocr:
                                if self._verify_candidate_with_ocr(frame, NameplateCandidate(cand_box), target_name) < 0.65:
                                    cand_box = None
                            else:
                                cand_box = None
                    if cand_box is not None:
                        matched_box = cand_box
                        self._last_match_score = score
        elif sync_ocr or (now_mono - self._last_global_scan_time) >= rescan_gap:
            self._last_global_scan_time = now_mono
            matched_box = self._acquire_nameplate_sync_or_async(
                frame,
                _get_gray(),
                minimap_rect=minimap_rect,
                camera_prior=camera_prior,
                detected_strangers=detected_strangers,
                sync_ocr=sync_ocr,
            )

        self._last_cam_prior = camera_prior

        if matched_box is not None:
            ref_h = max(360.0, float(config.get("vision.player_tracker.reference_frame_height", 1080)))
            scale_now = max(0.5, fh / ref_h)
            with self._lock:
                self._last_pill_box = matched_box
                score_now = float(self._last_match_score)
                if self._nameplate_preview_bgr is None:
                    self._nameplate_preview_bgr = frame[matched_box[1] : matched_box[3], matched_box[0] : matched_box[2]].copy()
                src = self.get_name_source(locked=True)
                context.set_nameplate_state(target_name, src, True, score=score_now, preview_bgr=self._nameplate_preview_bgr)
            if facing_enabled:
                min_margin = max(0.005, float(config.get("vision.player_tracker.facing_min_confidence", 0.03)))
                f_dir, f_conf, f_src, f_pose = self._facing_estimator.estimate_pose(
                    _get_gray(),
                    matched_box,
                    scale=scale_now,
                    vel_dir=vel_dir,
                    vel_pose=vel_pose,
                    facing_hint=facing_hint,
                    min_margin=min_margin,
                )
                if f_dir == "climbing":
                    context.set_facing("climbing", source=f_src, confidence=f_conf)
                elif f_dir in ("left", "right"):
                    context.set_player_pose(f_pose)
                    context.set_facing(f_dir, source=f_src, confidence=f_conf)
                elif f_pose in ("stand", "prone"):
                    context.set_player_pose(f_pose)
            anchor = self._apply_smoothing(self._compute_torso_anchor(matched_box, fh))
            context.player_tracking_mode = "visual"
            return anchor

        if facing_enabled:
            if vel_pose == "climbing":
                context.set_facing("climbing", source="velocity", confidence=0.80)
            elif vel_dir in ("left", "right"):
                context.set_player_pose("stand")
                context.set_facing(vel_dir, source="velocity", confidence=0.70)
        context.player_tracking_mode = "camera"
        return None
