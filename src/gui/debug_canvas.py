"""
Interactive Debug Canvas projecting live CV detections, minimap overlay, calibrated ropes,
interactive attack reach handles, and HUD elements.
"""

from __future__ import annotations
from typing import Optional, Tuple
import cv2

from src.combat.reach_calibrator import compute_mob_edge_distances, resolve_player_screen_anchor
from src.core.config import config
from src.core.context import context
from src.core.i18n import tr
from src.gui.qt_compat import QColor, QImage, QPainter, QPixmap, Qt, QWidget, Signal
from src.gui.theme import make_ui_font


class DebugCanvas(QWidget):
    """Paints real-time video frames with perception overlays and interactive attack-reach editing."""

    reach_edited = Signal(float, float, float)
    reach_edit_committed = Signal(float, float, float)

    _EDGE_TOL_FRAME_PX: float = 14.0
    _MIN_REACH_PX: float = 20.0
    _MAX_REACH_X_PX: float = 950.0
    _MAX_REACH_Y_PX: float = 500.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(580, 360)
        self.setMouseTracking(True)
        self.setStyleSheet("background-color: #121417; border-radius: 8px;")
        self._frame_size: Tuple[int, int] = (0, 0)
        self._draw_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h) in widget coords
        self._drag_edge: Optional[str] = None  # "left" | "right" | "top" | "bottom"
        self._debug_overlay: bool = False
        self._cached_pixmap: Optional[QPixmap] = None
        self._cached_sig: Optional[tuple] = None

    def set_debug_overlay(self, enabled: bool) -> None:
        """Toggle drawing of low-threshold raw YOLO debug candidates on the live canvas."""
        self._debug_overlay = bool(enabled)
        self.update()

    def _widget_to_frame(self, wx: float, wy: float) -> Optional[Tuple[float, float]]:
        fw, fh = self._frame_size
        dx, dy, dw, dh = self._draw_rect
        if fw <= 0 or fh <= 0 or dw <= 0 or dh <= 0:
            return None
        fx = (wx - dx) * (fw / float(dw))
        fy = (wy - dy) * (fh / float(dh))
        return max(0.0, min(float(fw - 1), fx)), max(0.0, min(float(fh - 1), fy))

    @staticmethod
    def _current_reach() -> Tuple[float, float, float]:
        return (
            float(config.get("combat.attack_reach_x", 135.0)),
            float(config.get("combat.attack_reach_up", 90.0)),
            float(config.get("combat.attack_reach_down", 55.0)),
        )

    def _hit_test_reach_edge(self, fx: float, fy: float) -> Optional[str]:
        psx, psy = context.player_screen_pos
        if psx <= 0.0 or psy <= 0.0:
            return None
        reach_x, reach_up, reach_down = self._current_reach()
        rx1, ry1 = psx - reach_x, psy - reach_up
        rx2, ry2 = psx + reach_x, psy + reach_down
        tol = self._EDGE_TOL_FRAME_PX

        if ry1 - tol <= fy <= ry2 + tol:
            if abs(fx - rx1) <= tol:
                return "left"
            if abs(fx - rx2) <= tol:
                return "right"
        if rx1 - tol <= fx <= rx2 + tol:
            if abs(fy - ry1) <= tol:
                return "top"
            if abs(fy - ry2) <= tol:
                return "bottom"
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and context.reach_drag_edit_enabled:
            pos = event.position() if hasattr(event, "position") else event.pos()
            pt = self._widget_to_frame(float(pos.x()), float(pos.y()))
            if pt is not None:
                edge = self._hit_test_reach_edge(*pt)
                if edge is not None:
                    self._drag_edge = edge
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position() if hasattr(event, "position") else event.pos()
        pt = self._widget_to_frame(float(pos.x()), float(pos.y()))
        if self._drag_edge and pt is not None:
            fx, fy = pt
            psx, psy = resolve_player_screen_anchor()
            reach_x, reach_up, reach_down = self._current_reach()
            if self._drag_edge in ("left", "right"):
                reach_x = round(max(self._MIN_REACH_PX, min(self._MAX_REACH_X_PX, abs(fx - psx))), 1)
            elif self._drag_edge == "top":
                reach_up = round(max(self._MIN_REACH_PX, min(self._MAX_REACH_Y_PX, psy - fy)), 1)
            elif self._drag_edge == "bottom":
                reach_down = round(max(self._MIN_REACH_PX, min(self._MAX_REACH_Y_PX, fy - psy)), 1)

            config.set("combat.attack_reach_x", reach_x)
            config.set("combat.attack_reach_up", reach_up)
            config.set("combat.attack_reach_down", reach_down)
            self.reach_edited.emit(reach_x, reach_up, reach_down)
            self.update()
            event.accept()
            return

        if context.reach_drag_edit_enabled and pt is not None:
            edge = self._hit_test_reach_edge(*pt)
            if edge in ("left", "right"):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif edge in ("top", "bottom"):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
            else:
                self.unsetCursor()
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_edge:
            self._drag_edge = None
            rx, rup, rdn = self._current_reach()
            self.reach_edit_committed.emit(rx, rup, rdn)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(18, 20, 24))

        frame = context.latest_perception_frame if context.latest_perception_frame is not None else context.latest_frame
        if frame is None or frame.size == 0:
            self._frame_size = (0, 0)
            self._draw_rect = (0, 0, 0, 0)
            self._cached_pixmap = None
            self._cached_sig = None
            painter.setPen(QColor(160, 165, 175))
            painter.setFont(make_ui_font("Segoe UI", 16))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("canvas.no_frame"))
            return

        show_raw_debug = bool(self._debug_overlay or config.get("vision.detection.debug_log_all_candidates", False))
        reach_snap = (
            round(float(config.get("combat.attack_reach_x", 135.0)), 1),
            round(float(config.get("combat.attack_reach_up", 90.0)), 1),
            round(float(config.get("combat.attack_reach_down", 55.0)), 1),
        )
        sig = (
            id(frame),
            context.perception_seq,
            context.latest_frame_seq,
            len(context.detected_mobs),
            len(context.detected_items),
            context.minimap_rect,
            (round(context.player_pos[0], 1), round(context.player_pos[1], 1)),
            (round(context.player_screen_pos[0], 1), round(context.player_screen_pos[1], 1)),
            context.facing_direction,
            context.facing_source,
            round(float(context.facing_confidence or 0.0), 2),
            context.current_platform_bounds,
            context.minimap_map_id,
            bool(context.minimap_is_safe_zone),
            context.minimap_scan_status,
            len(context.minimap_platforms),
            bool(context.reach_drag_edit_enabled),
            show_raw_debug,
            reach_snap,
            self.width(),
            self.height(),
        )
        if self._drag_edge is None and sig == self._cached_sig and self._cached_pixmap is not None:
            painter.drawPixmap(self._draw_rect[0], self._draw_rect[1], self._cached_pixmap)
            return

        viz = frame.copy()
        h, w = viz.shape[:2]
        self._frame_size = (w, h)

        # 1. Draw Minimap Box, Calibrated Ropes & Markers
        if context.minimap_rect and context.minimap_rect[2] > 0:
            mx, my, mw, mh = context.minimap_rect
            cv2.rectangle(viz, (mx, my), (mx + mw, my + mh), (255, 200, 0), 2)
            raw_lbl = tr("canvas.minimap")
            minimap_lbl = raw_lbl if raw_lbl.isascii() else "MINIMAP"
            cv2.putText(viz, minimap_lbl, (mx, max(12, my - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

            for rope in getattr(context, "ropes", []):
                rx = int(round(mx + rope.x))
                ry1 = int(round(my + rope.y_top))
                ry2 = int(round(my + rope.y_bottom))
                cv2.line(viz, (rx, ry1), (rx, ry2), (255, 80, 255), 2)
                cv2.line(viz, (rx - 3, ry1), (rx + 3, ry1), (0, 255, 180), 2)
                cv2.line(viz, (rx - 3, ry2), (rx + 3, ry2), (0, 255, 180), 2)

            px, py = context.player_pos
            if px > 0 and py > 0:
                cv2.circle(viz, (int(mx + px), int(my + py)), 4, (0, 255, 255), -1)

            for sx, sy in context.detected_strangers:
                cv2.circle(viz, (int(mx + sx), int(my + sy)), 4, (0, 0, 255), -1)

            bx, by, bw, bh = context.minimap_content_bounds
            if bw > 0 and bh > 0:
                cv2.rectangle(viz, (mx + bx, my + by), (mx + bx + bw, my + by + bh), (140, 220, 255), 1)

            for plat in getattr(context, "minimap_platforms", []):
                pts = plat.get("points") or []
                if len(pts) < 2:
                    continue
                is_slope = plat.get("kind") == "slope"
                plat_color = (0, 175, 255) if is_slope else (70, 175, 95)
                for idx in range(len(pts) - 1):
                    p0 = (mx + int(round(pts[idx][0])), my + int(round(pts[idx][1])) + 2)
                    p1 = (mx + int(round(pts[idx + 1][0])), my + int(round(pts[idx + 1][1])) + 2)
                    cv2.line(viz, p0, p1, plat_color, 1)

            if context.minimap_is_safe_zone:
                cv2.putText(
                    viz,
                    "SAFE",
                    (mx + max(4, mw - 42), my + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (80, 220, 255),
                    1,
                )

            plat_bounds = context.current_platform_bounds
            if plat_bounds is not None and plat_bounds[1] > plat_bounds[0]:
                pl, pr, pfy = plat_bounds
                ix1 = mx + int(round(pl))
                ix2 = mx + int(round(pr))
                iy_line = my + int(round(pfy)) + 2
                cv2.line(viz, (ix1, iy_line), (ix2, iy_line), (0, 235, 160), 2)
                margin = max(0.0, float(config.get("navigation.generic_patrol.cliff_margin_px", 4.5)))
                sl = mx + int(round(min(pr, pl + margin)))
                sr = mx + int(round(max(pl, pr - margin)))
                cv2.line(viz, (sl, iy_line - 3), (sl, iy_line + 3), (0, 180, 255), 2)
                cv2.line(viz, (sr, iy_line - 3), (sr, iy_line + 3), (0, 180, 255), 2)

        # 1.5 Draw Camera-Estimated Player Screen Position & Weapon Reach Box (+ Drag Handles when active)
        psx, psy = context.player_screen_pos
        if psx > 0.0 and psy > 0.0:
            ix, iy = int(round(psx)), int(round(psy))
            reach_x, reach_up, reach_down = self._current_reach()
            rx1 = max(0, ix - int(round(reach_x)))
            ry1 = max(0, iy - int(round(reach_up)))
            rx2 = min(w - 1, ix + int(round(reach_x)))
            ry2 = min(h - 1, iy + int(round(reach_down)))
            drag_active = bool(context.reach_drag_edit_enabled)
            box_color = (80, 255, 180) if drag_active else (0, 220, 255)
            thickness = 2 if drag_active else 1
            cv2.rectangle(viz, (rx1, ry1), (rx2, ry2), box_color, thickness)
            if drag_active:
                hs = 5
                for hx, hy in (
                    (rx1, (ry1 + ry2) // 2),
                    (rx2, (ry1 + ry2) // 2),
                    ((rx1 + rx2) // 2, ry1),
                    ((rx1 + rx2) // 2, ry2),
                ):
                    cv2.rectangle(viz, (hx - hs, hy - hs), (hx + hs, hy + hs), (80, 255, 180), -1)
                cv2.putText(
                    viz,
                    f"REACH X:{int(reach_x)} U:{int(reach_up)} D:{int(reach_down)}",
                    (rx1 + 4, max(16, ry1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (80, 255, 180),
                    1,
                )
            cv2.drawMarker(viz, (ix, iy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            f_dir = context.facing_direction
            f_src = str(getattr(context, "facing_source", "none") or "none")
            f_conf = float(getattr(context, "facing_confidence", 0.0) or 0.0)
            if f_dir == "climbing":
                climb_col = (240, 130, 255)
                cv2.arrowedLine(viz, (ix, iy + 14), (ix, iy - 16), climb_col, 2, tipLength=0.38)
                tag = f"CLIMB {int(round(f_conf * 100))}%" if f_conf > 0 else "CLIMB"
                cv2.putText(
                    viz,
                    tag,
                    (max(4, min(w - 78, ix + 12)), max(14, iy - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    climb_col,
                    1,
                )
            elif f_dir in ("left", "right"):
                if f_src == "visual":
                    arrow_col = (80, 255, 160)
                elif f_src == "velocity":
                    arrow_col = (0, 230, 255)
                else:
                    arrow_col = (255, 190, 90)
                dx_arrow = -26 if f_dir == "left" else 26
                cv2.arrowedLine(viz, (ix, iy), (ix + dx_arrow, iy), arrow_col, 2, tipLength=0.38)
                tag = "<L" if f_dir == "left" else "R>"
                if str(getattr(context, "player_pose", "stand")) == "prone":
                    tag = f"P:{tag}"
                if f_src in ("visual", "velocity"):
                    tag = f"{tag} {int(round(f_conf * 100))}%"
                tx = ix - 64 if f_dir == "left" else ix + 14
                cv2.putText(
                    viz,
                    tag,
                    (max(4, min(w - 78, tx)), max(14, iy - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    arrow_col,
                    1,
                )
            else:
                cv2.putText(
                    viz,
                    "F:?",
                    (min(w - 30, ix + 12), max(14, iy - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (170, 175, 185),
                    1,
                )

        # 2. Draw YOLO Detections (Mobs with live relative dx/dy readout, Items, and optional debug candidates)
        anchor = resolve_player_screen_anchor()
        show_raw_debug = self._debug_overlay or bool(config.get("vision.detection.debug_log_all_candidates", False))
        near_roi = context.yolo_near_roi_rect
        if near_roi is not None and show_raw_debug:
            nx1, ny1, nx2, ny2 = near_roi
            cv2.rectangle(viz, (nx1, ny1), (nx2, ny2), (210, 175, 60), 1)
            cv2.putText(
                viz,
                "NEAR ROI",
                (nx1 + 4, max(14, ny1 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (210, 175, 60),
                1,
            )

        if show_raw_debug:
            for cand in context.raw_yolo_detections:
                if cand.status != "below_threshold":
                    continue
                x1, y1, x2, y2 = cand.bbox
                cv2.rectangle(viz, (x1, y1), (x2, y2), (160, 160, 160), 1)
                cv2.putText(
                    viz,
                    f"{cand.class_name} {cand.confidence:.2f} [low]",
                    (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (180, 180, 180),
                    1,
                )

        for mob in context.detected_mobs:
            x1, y1, x2, y2 = mob.bbox
            if mob.status == "hp_bar_locked" or mob.hp_ratio is not None:
                box_color = (255, 60, 220)
            elif mob.status == "ghost":
                box_color = (0, 140, 255)
            else:
                box_color = (0, 0, 255)
            cv2.rectangle(viz, (x1, y1), (x2, y2), box_color, 2)
            dx_edge, dy_up, dy_dn = compute_mob_edge_distances(mob, anchor)
            dy_tag = f"U{int(dy_up)}" if mob.center[1] < anchor[1] else f"D{int(dy_dn)}"
            hp_tag = f" HP:{int(round(mob.hp_ratio * 100))}%" if mob.hp_ratio is not None else ""
            status_tag = (
                f" [{mob.status}]"
                if (mob.status == "hp_bar_locked" or (show_raw_debug and mob.status in ("tracked", "ghost")))
                else ""
            )
            label = f"{mob.class_name} {mob.confidence:.2f} [dx={int(dx_edge)},{dy_tag}]{hp_tag}{status_tag}"
            cv2.putText(viz, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)

        for item in context.detected_items:
            x1, y1, x2, y2 = item.bbox
            cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{item.class_name} {item.confidence:.2f}"
            cv2.putText(viz, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        rgb = cv2.cvtColor(viz, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)

        scaled = qimg.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        pixmap = QPixmap.fromImage(scaled)
        target_x = (self.width() - pixmap.width()) // 2
        target_y = (self.height() - pixmap.height()) // 2
        self._draw_rect = (target_x, target_y, pixmap.width(), pixmap.height())
        self._cached_pixmap = pixmap
        self._cached_sig = sig if self._drag_edge is None else None

        painter.drawPixmap(target_x, target_y, pixmap)
