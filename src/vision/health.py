"""
Fast, robust pixel-based HP/MP/EXP bar analyzer with resolution-independent
dynamic geometric pair search, anchor snapping, and fail-safe HUD validation.
"""

from __future__ import annotations
import logging
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.core.config import config
from src.core.context import DetectionBox, context
from src.core.event_bus import event_bus, HealthChangedEvent
from src.vision.stat_checker import OcrTextBox, run_ocr_on_frame

logger = logging.getLogger("MSAP.Vision.Health")

_SLASH_PAIR_RE = re.compile(r"(\d{1,7})\s*[/\\|]\s*(\d{1,7})")
_EXP_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s*%")
_INT_TOKEN_RE = re.compile(r"(\d{1,9})")


def health_numbers_match_bar(current: int, maximum: int, bar_pct: Optional[float]) -> bool:
    if maximum <= 0 or not 0 <= current <= maximum:
        return False
    return bar_pct is None or abs(current * 100.0 / maximum - bar_pct) <= 30.0


def _parse_ratio_pair_from_text(text: str, bar_pct: Optional[float] = None) -> Optional[Tuple[int, int]]:
    """Parse `(current, maximum)` from OCR text such as `'HP [344/344]'`, tolerating slash artifacts."""
    cleaned = (text or "").replace(",", "").strip()
    if not cleaned:
        return None

    m = _SLASH_PAIR_RE.search(cleaned)
    if m:
        cur = int(m.group(1))
        mx = int(m.group(2))
        return (cur, mx) if health_numbers_match_bar(cur, mx, bar_pct) else None

    # Recover rare cases where '/' rendered as '7' or '1' (e.g. '3447344' for '344/344')
    digits_only = "".join(ch for ch in cleaned if ch.isdigit())
    if len(digits_only) >= 5 and bar_pct is not None and bar_pct >= 1.0:
        best_pair: Optional[Tuple[int, int]] = None
        best_err = 999.0
        for idx in range(1, len(digits_only) - 1):
            if digits_only[idx] not in ("7", "1"):
                continue
            cur = int(digits_only[:idx])
            mx = int(digits_only[idx + 1 :])
            if mx < 10 or cur > mx:
                continue
            est_pct = (cur / float(mx)) * 100.0
            err = abs(est_pct - bar_pct)
            if err <= 10.0 and err < best_err:
                best_err = err
                best_pair = (cur, mx)
        if best_pair is not None:
            return best_pair

    return None


def parse_hud_bar_numbers_from_boxes(
    boxes: Sequence[OcrTextBox],
    hp_span: Tuple[float, float],
    mp_span: Tuple[float, float],
    exp_span: Tuple[float, float],
    hp_pct: Optional[float] = None,
    mp_pct: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """
    Extract `{hp_current, hp_max, mp_current, mp_max, exp_value, exp_ocr_pct}` from OCR boxes
    inside the horizontal text strip directly above the HP, MP, and EXP bars.
    """
    out: Dict[str, Optional[float]] = {
        "hp_current": None,
        "hp_max": None,
        "mp_current": None,
        "mp_max": None,
        "exp_value": None,
        "exp_ocr_pct": None,
    }
    if not boxes:
        return out

    hp_tokens: List[str] = []
    mp_tokens: List[str] = []
    exp_tokens: List[str] = []

    hp_mid_end = (hp_span[1] + mp_span[0]) * 0.5
    mp_mid_end = (mp_span[1] + exp_span[0]) * 0.5

    for b in sorted(boxes, key=lambda item: item.cx):
        cx = float(b.cx)
        if cx <= hp_mid_end:
            hp_tokens.append(b.text)
        elif cx <= mp_mid_end:
            mp_tokens.append(b.text)
        else:
            exp_tokens.append(b.text)

    hp_pair = _parse_ratio_pair_from_text(" ".join(hp_tokens), bar_pct=hp_pct)
    if hp_pair is not None:
        out["hp_current"], out["hp_max"] = hp_pair

    mp_pair = _parse_ratio_pair_from_text(" ".join(mp_tokens), bar_pct=mp_pct)
    if mp_pair is not None:
        out["mp_current"], out["mp_max"] = mp_pair

    exp_text = " ".join(exp_tokens).replace(",", "")
    if exp_text:
        m_pct = _EXP_PCT_RE.search(exp_text)
        prefix = exp_text
        if m_pct:
            pct_val = float(m_pct.group(1))
            if 0.0 <= pct_val <= 100.0:
                out["exp_ocr_pct"] = pct_val
            prefix = exp_text[: m_pct.start()]
        # RapidOCR may render the thousands separator as a period on the compact HUD.
        prefix = re.sub(r"(?<=\d)[. ](?=\d{3}(?!\d))", "", prefix)
        m_vals = _INT_TOKEN_RE.findall(prefix)
        if m_vals:
            out["exp_value"] = int(m_vals[0])

    return out


class HealthBarReader:
    """
    Robust reader for HP, MP, and EXP percentage bars.
    Combines resolution-independent dynamic pair detection with profile fallback,
    throttled async HUD numeric OCR, and safety validation to prevent false 0.0% potion spamming.
    """

    def __init__(self, ocr_fn: Optional[Callable[[np.ndarray], List[OcrTextBox]]] = None) -> None:
        self.last_hp: float = 100.0
        self.last_mp: float = 100.0
        self.last_exp: float = 0.0
        self.last_valid_time: float = 0.0
        self._ocr_fn: Callable[[np.ndarray], List[OcrTextBox]] = ocr_fn or run_ocr_on_frame
        self._ocr_lock = threading.RLock()
        self._ocr_running: bool = False
        self._last_num_ocr_time: float = 0.0

        # Cached pixel bounding boxes: (hp_box, mp_box, exp_box), each as (x, y, w, h)
        self._cached_boxes: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
        self._cached_frame_size: Optional[Tuple[int, int]] = None
        self._cached_miss_streak: int = 0
        self._last_ocr_hp: float = -100.0
        self._last_ocr_mp: float = -100.0
        self._last_ocr_exp: float = -100.0
        self._pending_exp: Optional[int] = None

    def get_cached_boxes(
        self,
    ) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
        """Return currently cached `(hp_box, mp_box, exp_box)` pixel rects if detected/resolved."""
        return self._cached_boxes

    def read_hud_numbers_sync(
        self,
        frame: np.ndarray,
        hp_box: Tuple[int, int, int, int],
        mp_box: Tuple[int, int, int, int],
        exp_box: Tuple[int, int, int, int],
        hp_pct: Optional[float] = None,
        mp_pct: Optional[float] = None,
    ) -> Dict[str, Optional[float]]:
        """OCR the compact text strip directly above `(hp_box, mp_box, exp_box)` and update context."""
        empty: Dict[str, Optional[float]] = {
            "hp_current": None,
            "hp_max": None,
            "mp_current": None,
            "mp_max": None,
            "exp_value": None,
            "exp_ocr_pct": None,
        }
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return empty

        fh, fw = frame.shape[:2]
        strip_ratio = max(0.015, min(0.08, float(config.get("vision.health_bar.text_strip_height_ratio", 0.028))))
        strip_h = max(14, int(round(fh * strip_ratio)))
        pad_x = max(8, int(round(fw * 0.008)))

        sx1 = max(0, min(hp_box[0], mp_box[0]) - pad_x)
        sx2 = min(fw, max(exp_box[0] + exp_box[2], mp_box[0] + mp_box[2]) + pad_x)
        bar_top = min(hp_box[1], mp_box[1], exp_box[1])
        sy1 = max(0, bar_top - strip_h)
        sy2 = min(fh, bar_top + 4)
        if sx2 - sx1 < 30 or sy2 - sy1 < 10:
            return empty

        crop = frame[sy1:sy2, sx1:sx2]
        scale = 3.0 if fh < 950 else 2.0
        up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        boxes = self._ocr_fn(up)

        parsed = parse_hud_bar_numbers_from_boxes(
            boxes,
            hp_span=((hp_box[0] - sx1) * scale, (hp_box[0] + hp_box[2] - sx1) * scale),
            mp_span=((mp_box[0] - sx1) * scale, (mp_box[0] + mp_box[2] - sx1) * scale),
            exp_span=((exp_box[0] - sx1) * scale, (exp_box[0] + exp_box[2] - sx1) * scale),
            hp_pct=hp_pct,
            mp_pct=mp_pct,
        )
        # A misread bracket can append the percentage to the XP digits. Require
        # a second OCR sample before publishing a jump of two orders of magnitude.
        value, previous = parsed["exp_value"], context.exp_value
        if (value is not None and previous is not None and value >= 100 * max(1, previous)
                and (self._pending_exp is None or len(str(value)) != len(str(self._pending_exp)))):
            self._pending_exp = value
            parsed["exp_value"] = parsed["exp_ocr_pct"] = None
        else:
            self._pending_exp = None
        context.set_health_numbers(
            hp_current=int(parsed["hp_current"]) if parsed["hp_current"] is not None else None,
            hp_max=int(parsed["hp_max"]) if parsed["hp_max"] is not None else None,
            mp_current=int(parsed["mp_current"]) if parsed["mp_current"] is not None else None,
            mp_max=int(parsed["mp_max"]) if parsed["mp_max"] is not None else None,
            exp_value=int(parsed["exp_value"]) if parsed["exp_value"] is not None else None,
            exp_ocr_pct=parsed["exp_ocr_pct"],
        )
        return parsed

    def _maybe_start_async_numbers_ocr(
        self,
        frame: np.ndarray,
        hp_box: Tuple[int, int, int, int],
        mp_box: Tuple[int, int, int, int],
        exp_box: Tuple[int, int, int, int],
        hp_pct: float,
        mp_pct: float,
        exp_pct: float = 0.0,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        long_interval = max(1.0, float(config.get("vision.health_bar.ocr_interval_sec", 5.0)))
        min_change_gap = max(0.5, float(config.get("vision.health_bar.ocr_min_change_interval_sec", 2.5)))
        needs_initial = (context.hud_numbers_updated_at <= 0.0) or (self._last_num_ocr_time <= 0.0)
        changed = (
            abs(hp_pct - self._last_ocr_hp) >= 1.5
            or abs(mp_pct - self._last_ocr_mp) >= 1.5
            or abs(exp_pct - self._last_ocr_exp) >= 0.3
        )
        with self._ocr_lock:
            if self._ocr_running:
                return
            elapsed = (now - self._last_num_ocr_time) if self._last_num_ocr_time > 0.0 else long_interval
            if not force:
                if not needs_initial and not (changed and elapsed >= min_change_gap) and elapsed < long_interval:
                    return
            elif self._last_num_ocr_time > 0.0 and elapsed < 0.25:
                return
            self._last_num_ocr_time = now
            self._last_ocr_hp = hp_pct
            self._last_ocr_mp = mp_pct
            self._last_ocr_exp = exp_pct
            self._ocr_running = True

        bar_top = min(hp_box[1], mp_box[1], exp_box[1])
        fh, fw = frame.shape[:2]
        # Copy only the compact horizontal strip above the HUD bars
        strip_ratio = max(0.015, min(0.08, float(config.get("vision.health_bar.text_strip_height_ratio", 0.028))))
        pad_x = max(12, int(round(fw * 0.012)))
        sx1 = max(0, min(hp_box[0], mp_box[0]) - pad_x)
        sx2 = min(fw, max(exp_box[0] + exp_box[2], mp_box[0] + mp_box[2]) + pad_x)
        y_start = max(0, bar_top - max(18, int(round(fh * strip_ratio))) - 6)
        snap = frame[y_start : min(fh, bar_top + 8), sx1:sx2].copy()
        adj_hp = (hp_box[0] - sx1, hp_box[1] - y_start, hp_box[2], hp_box[3])
        adj_mp = (mp_box[0] - sx1, mp_box[1] - y_start, mp_box[2], mp_box[3])
        adj_exp = (exp_box[0] - sx1, exp_box[1] - y_start, exp_box[2], exp_box[3])

        def _worker() -> None:
            try:
                self.read_hud_numbers_sync(snap, adj_hp, adj_mp, adj_exp, hp_pct=hp_pct, mp_pct=mp_pct)
            except Exception as e:
                logger.debug(f"HUD numeric OCR skipped: {e}")
            finally:
                with self._ocr_lock:
                    self._ocr_running = False

        threading.Thread(target=_worker, name="HudNumbersOcrWorker", daemon=True).start()

    def analyze(self, frame: np.ndarray) -> Tuple[float, float, float]:
        """
        Analyze current frame and return (hp_pct, mp_pct, exp_pct).
        Dynamically locates health bars regardless of resolution (1920x1080, 1366x768, etc.).
        """
        if frame is None or frame.size == 0:
            context.set_health(self.last_hp, self.last_mp, self.last_exp, valid=False)
            return self.last_hp, self.last_mp, self.last_exp

        h, w = frame.shape[:2]

        # Reset cache if frame dimensions changed
        if self._cached_frame_size != (w, h):
            self._cached_boxes = None
            self._cached_frame_size = (w, h)
            self._cached_miss_streak = 0

        # 1. Fast-path: validate cached bar geometry first (`~0.02ms`) before full bottom scan
        hud_valid = False
        if self._cached_boxes is not None:
            hp_box, mp_box, exp_box = self._cached_boxes
            if self._verify_box_activity(frame, hp_box, mp_box):
                hud_valid = True
                self._cached_miss_streak = 0
            else:
                self._cached_miss_streak += 1

        # 2. Only run full bottom-strip bar discovery initially or after consecutive misses
        if not hud_valid and (self._cached_boxes is None or self._cached_miss_streak >= 3):
            detected_pair = self._find_dynamic_bar_pair(frame)
            if detected_pair is not None:
                hp_box, mp_box = detected_pair
                if self._cached_boxes is not None:
                    c_hp, c_mp, _ = self._cached_boxes
                    if abs(hp_box[0] - c_hp[0]) <= 4 and abs(hp_box[1] - c_hp[1]) <= 4:
                        full_w = max(c_hp[2], c_mp[2], hp_box[2], mp_box[2])
                        hp_box = (hp_box[0], hp_box[1], full_w, max(hp_box[3], c_hp[3]))
                        if abs(mp_box[0] - c_mp[0]) <= 4:
                            mp_box = (mp_box[0], mp_box[1], full_w, max(mp_box[3], c_mp[3]))
                gap = mp_box[0] - (hp_box[0] + hp_box[2])
                # EXP bar is immediately adjacent to the right of MP bar
                exp_box = (mp_box[0] + mp_box[2] + max(1, gap), mp_box[1], max(hp_box[2], mp_box[2]), hp_box[3])
                self._cached_boxes = (hp_box, mp_box, exp_box)
                self._cached_miss_streak = 0
                hud_valid = True
            elif self._cached_boxes is None:
                # Fall back to profile configured ratios
                hp_box, mp_box, exp_box = self._resolve_boxes_from_config(w, h)
                hud_valid = self._verify_box_activity(frame, hp_box, mp_box)

        if hud_valid:
            prev_hp, prev_mp = self.last_hp, self.last_mp
            hp_pct = self._measure_bar_fill(frame, hp_box, color="red")
            mp_pct = self._measure_bar_fill(frame, mp_box, color="blue")
            exp_pct = self._measure_bar_fill(frame, exp_box, color="yellow")

            self.last_hp = hp_pct
            self.last_mp = mp_pct
            self.last_exp = exp_pct

            context.set_health(hp_pct, mp_pct, exp_pct, valid=True)

            # Fire event on significant change relative to prior reading
            significant = abs(hp_pct - prev_hp) > 2.0 or abs(mp_pct - prev_mp) > 2.0
            if significant:
                event_bus.publish(HealthChangedEvent(hp=hp_pct, mp=mp_pct, exp=exp_pct))

            self._maybe_start_async_numbers_ocr(
                frame,
                hp_box,
                mp_box,
                exp_box,
                hp_pct=hp_pct,
                mp_pct=mp_pct,
                exp_pct=exp_pct,
                force=False,
            )
            return hp_pct, mp_pct, exp_pct
        else:
            # When HUD is missing (dialogs, menus, map transition), maintain last valid HP/MP
            # Defensively prevent false 0.0% triggering runaway potion drinking
            context.set_health(self.last_hp, self.last_mp, self.last_exp, valid=False)
            return self.last_hp, self.last_mp, self.last_exp

    def _find_dynamic_bar_pair(
        self, frame: np.ndarray
    ) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
        """
        Dynamically find adjacent red HP bar and blue MP bar on the bottom baseline.
        Resolution-independent (works seamlessly across 1366x768, 1920x1080, etc.).
        """
        h, w = frame.shape[:2]
        roi_y = int(h * 0.86)
        roi = frame[roi_y:, :]
        if roi.size == 0:
            return None

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Red mask
        m1 = cv2.inRange(hsv, (0, 75, 75), (10, 255, 255))
        m2 = cv2.inRange(hsv, (170, 75, 75), (180, 255, 255))
        red_mask = cv2.bitwise_or(m1, m2)

        # Blue mask
        blue_mask = cv2.inRange(hsv, (95, 75, 75), (135, 255, 255))

        n_r, _, s_r, _ = cv2.connectedComponentsWithStats(red_mask)
        n_b, _, s_b, _ = cv2.connectedComponentsWithStats(blue_mask)

        # Dynamically scale dimension filters based on actual frame resolution
        min_bar_h = max(4, int(h * 0.007))
        max_bar_h = max(22, int(h * 0.035))
        min_bar_w = max(25, int(w * 0.035))

        # Health bars are slender horizontal strips (aspect ratio >= 2.2)
        reds = [
            s_r[i] for i in range(1, n_r)
            if s_r[i][2] >= min_bar_w and min_bar_h <= s_r[i][3] <= max_bar_h and s_r[i][2] / max(1, s_r[i][3]) >= 2.2
        ]
        blues = [
            s_b[i] for i in range(1, n_b)
            if s_b[i][2] >= min_bar_w and min_bar_h <= s_b[i][3] <= max_bar_h and s_b[i][2] / max(1, s_b[i][3]) >= 2.2
        ]

        # In MapleStory UI, MP bar is always on the same horizontal baseline directly to the right of HP bar
        for rx, ry, rbw, rbh, _ in sorted(reds, key=lambda x: x[1], reverse=True):
            for bx, by, bbw, bbh, _ in sorted(blues, key=lambda x: x[1], reverse=True):
                if abs(ry - by) <= max(4, int(h * 0.008)) and 0 <= (bx - (rx + rbw)) <= max(25, int(w * 0.03)):
                    hp_box = (rx, roi_y + ry, rbw, rbh)
                    mp_box = (bx, roi_y + by, bbw, bbh)
                    return hp_box, mp_box

        return None

    def _resolve_boxes_from_config(
        self, w: int, h: int
    ) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]:
        """Resolve pixel boxes from profile config ratio fallback."""
        hp_ratio = config.get("vision.health_bar.hp_box", [0.367, 0.976, 0.078, 0.020])
        mp_ratio = config.get("vision.health_bar.mp_box", [0.446, 0.976, 0.079, 0.020])
        exp_ratio = config.get("vision.health_bar.exp_box", [0.526, 0.976, 0.078, 0.020])

        hp_box = (int(hp_ratio[0] * w), int(hp_ratio[1] * h), int(hp_ratio[2] * w), int(hp_ratio[3] * h))
        mp_box = (int(mp_ratio[0] * w), int(mp_ratio[1] * h), int(mp_ratio[2] * w), int(mp_ratio[3] * h))
        exp_box = (int(exp_ratio[0] * w), int(exp_ratio[1] * h), int(exp_ratio[2] * w), int(exp_ratio[3] * h))
        return hp_box, mp_box, exp_box

    def _verify_box_activity(
        self, frame: np.ndarray, hp_box: Tuple[int, int, int, int], mp_box: Tuple[int, int, int, int]
    ) -> bool:
        """Verify that at least one of the health/mana bar regions contains valid in-game color pixels."""
        x, y, bw, bh = hp_box
        h, w = frame.shape[:2]
        if bw <= 0 or bh <= 0 or x + bw > w or y + bh > h:
            return False

        crop_hp = frame[y : y + bh, x : x + bw]
        if crop_hp.size == 0:
            return False

        hsv_hp = cv2.cvtColor(crop_hp, cv2.COLOR_BGR2HSV)
        m_red = cv2.bitwise_or(
            cv2.inRange(hsv_hp, (0, 70, 70), (10, 255, 255)),
            cv2.inRange(hsv_hp, (170, 70, 70), (180, 255, 255)),
        )

        mx, my, mbw, mbh = mp_box
        if mbw > 0 and mbh > 0 and mx + mbw <= w and my + mbh <= h:
            crop_mp = frame[my : my + mbh, mx : mx + mbw]
            hsv_mp = cv2.cvtColor(crop_mp, cv2.COLOR_BGR2HSV)
            m_blue = cv2.inRange(hsv_mp, (90, 70, 70), (135, 255, 255))
            if np.count_nonzero(m_blue) > 10:
                return True

        return np.count_nonzero(m_red) > 10

    def _measure_bar_fill(
        self, frame: np.ndarray, box: Tuple[int, int, int, int], color: str
    ) -> float:
        """Calculate percentage fill of a horizontal bar."""
        x, y, bw, bh = box
        h, w = frame.shape[:2]
        if bw <= 0 or bh <= 0 or x + bw > w or y + bh > h:
            return 100.0

        crop = frame[y : y + bh, x : x + bw]
        if crop.size == 0:
            return 100.0

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        if color == "red":
            mask = cv2.bitwise_or(
                cv2.inRange(hsv, (0, 65, 65), (10, 255, 255)),
                cv2.inRange(hsv, (170, 65, 65), (180, 255, 255)),
            )
        elif color == "blue":
            mask = cv2.inRange(hsv, (90, 65, 65), (135, 255, 255))
        elif color == "yellow":
            mask = cv2.inRange(hsv, (14, 65, 65), (55, 255, 255))
        else:
            return 100.0

        # Damage flashes tint a thin horizontal highlight across the empty bar.
        excess = config.get("vision.health_bar.hp_red_excess", 0) if color == "red" else 0
        if excess:
            red = crop[:, :, 2].astype(np.int16) - crop[:, :, :2].max(axis=2)
            col_presence = np.median(red, axis=0) >= excess
        else:
            col_presence = np.max(mask > 0, axis=0)
        filled_count = np.count_nonzero(col_presence)
        pct = (filled_count / bw) * 100.0
        return round(max(0.0, min(100.0, pct)), 1)


def detect_mob_hp_ratio(frame: Optional[np.ndarray], mob: DetectionBox) -> Optional[float]:
    """
    Estimate remaining HP ratio `[0.0, 1.0]` from a monster's overhead HP bar after it has been hit.
    Returns `None` when no bordered horizontal HP bar is visible above the target mob.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return None

    fh, fw = frame.shape[:2]
    x1, y1, x2, _ = mob.bbox
    rx1 = max(0, int(x1) - 14)
    rx2 = min(fw, int(x2) + 14)
    ry1 = max(0, int(y1) - 28)
    ry2 = min(fh, int(y1) + 10)
    if rx2 - rx1 < 22 or ry2 - ry1 < 4:
        return None

    roi = frame[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2]

    green_fill = cv2.inRange(hsv, (24, 95, 115), (90, 255, 255)) > 0
    red_fill = (cv2.inRange(hsv, (0, 115, 115), (18, 255, 255)) > 0) | (
        cv2.inRange(hsv, (165, 115, 115), (180, 255, 255)) > 0
    )
    fill_mask = green_fill | red_fill
    dark_mask = v_chan <= 78
    bar_mask = fill_mask | dark_mask

    best_score = -1.0
    best_ratio: Optional[float] = None
    rh, rw = roi.shape[:2]

    for y0 in range(1, max(1, rh - 3)):
        row_valid = np.mean(bar_mask[y0 : min(rh, y0 + 3), :], axis=0) >= 0.66
        # Find contiguous horizontal runs that match valid bar pixels
        idx = 0
        while idx < rw:
            if not row_valid[idx]:
                idx += 1
                continue
            start = idx
            while idx < rw and row_valid[idx]:
                idx += 1
            end = idx
            span_w = end - start
            if not (24 <= span_w <= 110):
                continue

            band_fill = fill_mask[y0 : min(rh, y0 + 3), start:end]
            band_dark = dark_mask[y0 : min(rh, y0 + 3), start:end]
            col_has_fill = np.mean(band_fill, axis=0) >= 0.34
            filled_cols = int(np.count_nonzero(col_has_fill))
            if filled_cols <= 0:
                continue

            # Allow up to 2px of left outer border frame before filled bar starts
            first_fill = int(np.argmax(col_has_fill))
            if first_fill > 2:
                continue
            eff_w = span_w - first_fill
            if eff_w < 20:
                continue

            # Reject uniform background patches without either depleted dark side or dark horizontal border
            has_depleted_dark = int(np.count_nonzero(np.mean(band_dark, axis=0) >= 0.66)) >= 2
            top_border_dark = float(np.mean(v_chan[max(0, y0 - 1), start:end])) <= 115.0
            bot_border_dark = float(np.mean(v_chan[min(rh - 1, y0 + 3), start:end])) <= 115.0
            if not (has_depleted_dark or (top_border_dark and bot_border_dark)):
                continue

            # Classic MapleStory bar drains from right -> left, so filled pixels concentrate on left side
            left_density = float(np.mean(col_has_fill[first_fill : min(span_w, first_fill + filled_cols)]))
            if left_density < 0.70:
                continue

            purity = float(np.mean(bar_mask[y0 : min(rh, y0 + 3), start:end]))
            score = purity * 100.0 + (15.0 if has_depleted_dark else 0.0) + min(span_w, 60) * 0.2
            if score > best_score:
                best_score = score
                best_ratio = max(0.0, min(1.0, filled_cols / float(eff_w)))

    return best_ratio


def scan_combat_zone_mob_hp_bars(
    frame: Optional[np.ndarray],
    player_anchor: Tuple[float, float],
    existing_mobs: List[DetectionBox],
    reach_x: float = 135.0,
    reach_up: float = 90.0,
    reach_down: float = 55.0,
) -> List[DetectionBox]:
    """
    Scan the player's immediate combat zone for overhead monster HP bars:
    1. Attaches `hp_ratio` onto any matching `existing_mobs`;
    2. Synthesizes `status="hp_bar_locked"` mob boxes when a hit monster overlaps the player
       and is transiently missed by YOLO.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return []

    fh, fw = frame.shape[:2]
    psx, psy = player_anchor
    if psx <= 0.0 and psy <= 0.0:
        psx = fw * 0.5
        psy = fh * float(config.get("vision.camera.player_screen_y_ratio", 0.54))

    # First annotate any existing nearby mobs via their individual overhead ROIs
    for mob in existing_mobs:
        if mob.hp_ratio is None and abs(mob.center[0] - psx) <= max(reach_x * 2.2, 280.0):
            mob.hp_ratio = detect_mob_hp_ratio(frame, mob)

    zx1 = max(0, int(round(psx - reach_x - 36)))
    zx2 = min(fw, int(round(psx + reach_x + 36)))
    zy1 = max(0, int(round(psy - reach_up - 42)))
    zy2 = min(int(fh * 0.88), int(round(psy + reach_down + 12)))
    if zx2 - zx1 < 32 or zy2 - zy1 < 16:
        return []

    # Exclude minimap rectangle if it overlaps the scan window
    mm_x, mm_y, mm_w, mm_h = context.minimap_rect or (0, 0, 0, 0)

    roi = frame[zy1:zy2, zx1:zx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2]

    green_fill = cv2.inRange(hsv, (24, 100, 120), (88, 255, 255)) > 0
    red_fill = (cv2.inRange(hsv, (0, 120, 120), (16, 255, 255)) > 0) | (
        cv2.inRange(hsv, (166, 120, 120), (180, 255, 255)) > 0
    )
    fill_mask = green_fill | red_fill
    dark_mask = v_chan <= 76
    bar_mask = fill_mask | dark_mask

    rh, rw = roi.shape[:2]
    candidates: List[Tuple[float, int, int, int, float]] = []  # (score, fx1, fx2, fy, ratio)

    for y0 in range(1, max(1, rh - 3)):
        row_valid = np.mean(bar_mask[y0 : min(rh, y0 + 3), :], axis=0) >= 0.72
        idx = 0
        while idx < rw:
            if not row_valid[idx]:
                idx += 1
                continue
            start = idx
            while idx < rw and row_valid[idx]:
                idx += 1
            end = idx
            span_w = end - start
            if not (28 <= span_w <= 86):
                continue

            band_fill = fill_mask[y0 : min(rh, y0 + 3), start:end]
            band_dark = dark_mask[y0 : min(rh, y0 + 3), start:end]
            col_has_fill = np.mean(band_fill, axis=0) >= 0.50
            filled_cols = int(np.count_nonzero(col_has_fill))
            if filled_cols < 2:
                continue

            first_fill = int(np.argmax(col_has_fill))
            if first_fill > 2:
                continue
            eff_w = span_w - first_fill
            if eff_w < 24:
                continue

            # Require dark top & bottom horizontal borders (1~4px interior height) and dark side cap or depleted dark tail
            top_slice = v_chan[max(0, y0 - 1) : min(rh, y0 + 1), start:end]
            bot_slice = v_chan[min(rh - 1, y0 + 2) : min(rh, y0 + 6), start:end]
            top_border_dark = top_slice.size > 0 and float(np.min(np.mean(top_slice, axis=1))) <= 105.0
            bot_border_dark = bot_slice.size > 0 and float(np.min(np.mean(bot_slice, axis=1))) <= 105.0
            left_slice = v_chan[y0 : min(rh, y0 + 3), max(0, start - 1) : min(rw, start + 2)]
            right_slice = v_chan[y0 : min(rh, y0 + 3), max(0, end - 2) : min(rw, end + 1)]
            left_cap_dark = left_slice.size > 0 and float(np.min(np.mean(left_slice, axis=0))) <= 110.0
            right_cap_dark = right_slice.size > 0 and float(np.min(np.mean(right_slice, axis=0))) <= 110.0
            if not (top_border_dark and bot_border_dark and (left_cap_dark or right_cap_dark)):
                continue

            has_depleted_dark = int(np.count_nonzero(np.mean(band_dark, axis=0) >= 0.66)) >= 2
            left_density = float(np.mean(col_has_fill[first_fill : min(span_w, first_fill + filled_cols)]))
            if left_density < 0.78:
                continue

            fx1 = zx1 + start
            fx2 = zx1 + end
            fy = zy1 + y0
            if mm_w > 0 and mm_h > 0 and (mm_x <= fx1 <= mm_x + mm_w) and (mm_y <= fy <= mm_y + mm_h):
                continue

            ratio = max(0.02, min(1.0, filled_cols / float(eff_w)))
            purity = float(np.mean(bar_mask[y0 : min(rh, y0 + 3), start:end]))
            score = purity * 100.0 + (20.0 if has_depleted_dark else 0.0)
            candidates.append((score, fx1, fx2, fy, ratio))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    synthesized: List[DetectionBox] = []
    used_centers: List[Tuple[int, int]] = []

    for _, bx1, bx2, by0, ratio in candidates:
        bcx = (bx1 + bx2) // 2
        if any(abs(bcx - ux) <= 32 and abs(by0 - uy) <= 18 for ux, uy in used_centers):
            continue
        used_centers.append((bcx, by0))

        # Check if an existing YOLO mob already sits underneath this HP bar
        matched_existing = False
        for mob in existing_mobs:
            mx1, my1, mx2, _ = mob.bbox
            if (mx1 - 24 <= bcx <= mx2 + 24) and abs(my1 - by0) <= 36:
                if mob.hp_ratio is None:
                    mob.hp_ratio = ratio
                matched_existing = True
                break
        if matched_existing:
            continue

        # Synthesize locked mob box directly beneath the detected overhead HP bar
        half_w = max(20, (bx2 - bx1) // 2)
        my1 = min(fh - 8, by0 + 4)
        my2 = min(fh - 1, by0 + 46)
        mcx = bcx
        mcy = (my1 + my2) // 2
        dist = float(np.hypot(mcx - psx, mcy - psy))
        synthesized.append(
            DetectionBox(
                class_name="mob",
                confidence=0.92,
                bbox=(max(0, mcx - half_w), my1, min(fw, mcx + half_w), my2),
                center=(mcx, mcy),
                distance_to_player=dist,
                status="hp_bar_locked",
                track_id=0,
                hp_ratio=ratio,
                is_moving_x=True,
            )
        )

    return synthesized
