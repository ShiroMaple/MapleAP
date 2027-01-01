"""
One-shot OCR reader for the in-game CHARACTER STAT window (`SPEED` & `JUMP` base values).

Follows MSAP Version Decoupling Principle: zero hardcoded window coordinates; locates labels
dynamically by configurable keywords (`vision.stat_checker.*`) and spatial alignment.
"""

from __future__ import annotations
from dataclasses import dataclass
import logging
import re
from threading import Lock
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple
import numpy as np

from src.capture.base import BaseCapturer
from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Vision.StatChecker")

_OCR_INSTANCE: Any = None
_OCR_LOCK = Lock()
_PCT_PATTERN = re.compile(r"(\d{2,3})\s*%?")


@dataclass(frozen=True)
class OcrTextBox:
    """Normalized OCR detection entry."""

    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5


@dataclass(frozen=True)
class StatCheckResult:
    """Result returned from checking unbuffed character SPEED and JUMP stats."""

    success: bool
    speed_pct: Optional[float] = None
    jump_pct: Optional[float] = None
    detail_clicked: bool = False
    toggled_panel: bool = False
    reason: str = ""


def _get_ocr_engine() -> Any:
    """Lazily initialize RapidOCR once with CPU thread caps and safe image scaling."""
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        threads = max(1, min(6, int(config.get("vision.stat_checker.ocr_cpu_threads", 2))))
        # Note: RapidOCR's `UpdateParameters` overwrites per-module thread counts with the
        # top-level `intra_op_num_threads` / `inter_op_num_threads`, and `det_limit_type="min"`
        # with `det_limit_side_len=736` massively upscales thin HUD strips before DBNet.
        # Setting `det_limit_type="max"` & `use_cls=False` eliminates ~90% of CPU overhead.
        _OCR_INSTANCE = RapidOCR(
            use_cls=False,
            intra_op_num_threads=threads,
            inter_op_num_threads=1,
            det_limit_type="max",
            det_limit_side_len=960,
        )
        # Disable ONNX intra-op spin-wait on loaded sessions so worker cores yield cleanly.
        for sub_name in ("text_det", "text_rec"):
            sub = getattr(_OCR_INSTANCE, sub_name, None)
            infer = getattr(sub, "infer", None)
            sess = getattr(infer, "session", None)
            if sess is not None and hasattr(sess, "get_session_options"):
                try:
                    sess.get_session_options().add_session_config_entry("session.intra_op.allow_spinning", "0")
                except Exception:
                    pass
    return _OCR_INSTANCE


def prepare_ocr_engine() -> None:
    """Load the same profile-configured engine without evaluating any frame."""
    with _OCR_LOCK:
        _get_ocr_engine()


def run_ocr_on_frame(frame: np.ndarray) -> List[OcrTextBox]:
    """Run OCR on a BGR frame and return normalized `OcrTextBox` detections."""
    if frame is None or frame.size == 0:
        return []
    with _OCR_LOCK:
        raw, _ = _get_ocr_engine()(frame)
    if not raw:
        return []
    boxes: List[OcrTextBox] = []
    for item in raw:
        poly, text, score = item[0], str(item[1]).strip(), float(item[2])
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        boxes.append(
            OcrTextBox(
                text=text,
                score=score,
                x1=min(xs),
                y1=min(ys),
                x2=max(xs),
                y2=max(ys),
            )
        )
    return boxes


def _matches_any(text: str, keywords: Sequence[str]) -> bool:
    norm = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", text.upper())
    if not norm:
        return False
    for kw in keywords:
        kw_norm = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", str(kw).upper())
        if kw_norm and (kw_norm == norm or kw_norm in norm):
            return True
    return False


def _find_row_percentage(label_box: OcrTextBox, boxes: Sequence[OcrTextBox], row_tol_px: float) -> Optional[float]:
    """Find numeric percentage text positioned to the right of `label_box` on the same horizontal row."""
    candidates: List[Tuple[float, float]] = []
    for box in boxes:
        if box is label_box:
            continue
        if abs(box.cy - label_box.cy) > row_tol_px:
            continue
        if box.cx <= label_box.x2 - 4.0:
            continue
        m = _PCT_PATTERN.search(box.text)
        if not m:
            continue
        val = float(m.group(1))
        if 50.0 <= val <= 200.0:
            dx = box.x1 - label_box.x2
            candidates.append((abs(dx), val))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parse_stat_panel_boxes(boxes: Sequence[OcrTextBox]) -> Tuple[Optional[float], Optional[float], Optional[Tuple[int, int]]]:
    """
    Extract `(speed_pct, jump_pct, detail_button_center)` purely from OCR bounding boxes.
    Returns `(speed, jump, detail_center)` without hardcoded coordinates.
    """
    speed_kws = config.get("vision.stat_checker.speed_keywords", ["SPEED", "移动速度", "移速"])
    jump_kws = config.get("vision.stat_checker.jump_keywords", ["JUMP", "跳跃力", "跳跃"])
    detail_kws = config.get("vision.stat_checker.detail_keywords", ["DETAIL"])
    row_tol = float(config.get("vision.stat_checker.row_tolerance_px", 18.0))

    speed_val: Optional[float] = None
    jump_val: Optional[float] = None
    detail_center: Optional[Tuple[int, int]] = None

    for box in boxes:
        if speed_val is None and _matches_any(box.text, speed_kws):
            speed_val = _find_row_percentage(box, boxes, row_tol)
        elif jump_val is None and _matches_any(box.text, jump_kws):
            jump_val = _find_row_percentage(box, boxes, row_tol)
        elif detail_center is None and _matches_any(box.text, detail_kws):
            detail_center = (int(round(box.cx)), int(round(box.cy)))

    return speed_val, jump_val, detail_center


class CharacterStatChecker:
    """
    Performs a safe one-shot check of unbuffed `SPEED` and `JUMP` percentages from CHARACTER STAT.
    """

    def __init__(
        self,
        ocr_runner: Optional[Callable[[np.ndarray], List[OcrTextBox]]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._ocr_runner = ocr_runner or run_ocr_on_frame
        self._sleep = sleep_fn

    @staticmethod
    def resolve_stat_hotkey() -> str:
        override = str(config.get("vision.stat_checker.stat_key", "") or "").strip()
        if override:
            return override
        return str(config.get("keybindings.ability", "s") or "s").strip()

    @staticmethod
    def _grab_frame(capturer: Optional[BaseCapturer]) -> Tuple[Optional[np.ndarray], dict[str, int]]:
        rect = dict(context.window_rect or {})
        if context.is_capturing and context.latest_frame is not None and context.latest_frame.size > 0:
            return context.latest_frame.copy(), rect
        if capturer is None:
            return None, rect
        hwnd = capturer.window_handle or capturer.find_window()
        if not hwnd:
            return None, rect
        fresh_rect = capturer.get_window_rect(hwnd) or rect
        frame = capturer.grab()
        if frame is not None and frame.size > 0:
            context.update_frame(frame, fresh_rect)
        return frame, fresh_rect

    def check_unbuffed_stats(
        self,
        capturer: Optional[BaseCapturer],
        input_ctrl: Optional[BaseInput],
        save: bool = True,
    ) -> StatCheckResult:
        """
        Capture frame, open CHARACTER STAT & DETAIL if absent, read SPEED/JUMP%, and restore panel.
        """
        frame, rect = self._grab_frame(capturer)
        if frame is None or frame.size == 0:
            return StatCheckResult(success=False, reason="no_frame")

        boxes = self._ocr_runner(frame)
        speed_val, jump_val, detail_center = parse_stat_panel_boxes(boxes)
        if speed_val is not None and jump_val is not None:
            if save:
                config.save_user_overrides(
                    {
                        "combat.character_stats.base_speed_pct": float(speed_val),
                        "combat.character_stats.base_jump_pct": float(jump_val),
                    }
                )
            return StatCheckResult(
                success=True,
                speed_pct=float(speed_val),
                jump_pct=float(jump_val),
                reason="already_visible",
            )

        if input_ctrl is None:
            return StatCheckResult(success=False, reason="no_input_controller")

        if capturer is not None:
            hwnd = capturer.window_handle or capturer.find_window()
            if hwnd:
                capturer.focus_window(hwnd)
                rect = capturer.get_window_rect(hwnd) or rect
                self._sleep(0.08)

        stat_key = self.resolve_stat_hotkey()
        open_delay = float(config.get("vision.stat_checker.panel_open_delay_ms", 350.0)) / 1000.0
        detail_delay = float(config.get("vision.stat_checker.detail_click_delay_ms", 320.0)) / 1000.0

        toggled_panel = False
        detail_clicked = False

        try:
            # 1. If neither detail values nor DETAIL button were visible, press Ability/Stat key once
            if detail_center is None:
                input_ctrl.press(stat_key)
                toggled_panel = True
                self._sleep(max(0.05, open_delay))
                frame, rect = self._grab_frame(capturer)
                if frame is not None and frame.size > 0:
                    boxes = self._ocr_runner(frame)
                    speed_val, jump_val, detail_center = parse_stat_panel_boxes(boxes)

            # 2. If panel is open in compact mode (`DETAIL` button visible), click `DETAIL` center dynamically
            if (speed_val is None or jump_val is None) and detail_center is not None:
                win_left = int(rect.get("left", 0))
                win_top = int(rect.get("top", 0))
                input_ctrl.click((win_left + detail_center[0], win_top + detail_center[1]), button="left")
                detail_clicked = True
                self._sleep(max(0.05, detail_delay))
                frame, _ = self._grab_frame(capturer)
                if frame is not None and frame.size > 0:
                    boxes = self._ocr_runner(frame)
                    speed_val, jump_val, _ = parse_stat_panel_boxes(boxes)
        finally:
            if toggled_panel:
                # Close the panel back cleanly whether parsing succeeded or failed
                input_ctrl.press(stat_key)
                self._sleep(0.08)

        if speed_val is not None and jump_val is not None:
            if save:
                config.save_user_overrides(
                    {
                        "combat.character_stats.base_speed_pct": float(speed_val),
                        "combat.character_stats.base_jump_pct": float(jump_val),
                    }
                )
            return StatCheckResult(
                success=True,
                speed_pct=float(speed_val),
                jump_pct=float(jump_val),
                detail_clicked=detail_clicked,
                toggled_panel=toggled_panel,
                reason="ok",
            )

        return StatCheckResult(
            success=False,
            speed_pct=speed_val,
            jump_pct=jump_val,
            detail_clicked=detail_clicked,
            toggled_panel=toggled_panel,
            reason="stat_not_found",
        )
