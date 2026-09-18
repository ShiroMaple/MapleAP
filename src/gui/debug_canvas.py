"""
Interactive Debug Canvas projecting live CV detections, minimap overlay, and HUD elements.
"""

from __future__ import annotations
import cv2
import numpy as np

from src.core.context import context
from src.core.i18n import tr
from src.gui.qt_compat import QColor, QFont, QImage, QPainter, QPen, QPixmap, Qt, QWidget


class DebugCanvas(QWidget):
    """Paints real-time video frames with perception bounding boxes and HUD stats."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background-color: #121417; border-radius: 8px;")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(18, 20, 24))

        frame = context.latest_frame
        if frame is None or frame.size == 0:
            painter.setPen(QColor(160, 165, 175))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("canvas.no_frame"))
            return

        # Annotated visualization frame copy
        viz = frame.copy()
        h, w = viz.shape[:2]

        # 1. Draw Minimap Box
        if context.minimap_rect and context.minimap_rect[2] > 0:
            mx, my, mw, mh = context.minimap_rect
            cv2.rectangle(viz, (mx, my), (mx + mw, my + mh), (255, 200, 0), 2)
            cv2.putText(viz, tr("canvas.minimap"), (mx, my - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

            # Draw Player marker on minimap
            px, py = context.player_pos
            if px > 0 and py > 0:
                cv2.circle(viz, (int(mx + px), int(my + py)), 4, (0, 255, 255), -1)

            # Draw Strangers on minimap
            for sx, sy in context.detected_strangers:
                cv2.circle(viz, (int(mx + sx), int(my + sy)), 4, (0, 0, 255), -1)

        # 2. Draw YOLO Detections (Mobs, Items)
        for mob in context.detected_mobs:
            x1, y1, x2, y2 = mob.bbox
            cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"{mob.class_name} {mob.confidence:.2f}"
            cv2.putText(viz, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        for item in context.detected_items:
            x1, y1, x2, y2 = item.bbox
            cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{item.class_name} {item.confidence:.2f}"
            cv2.putText(viz, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # Convert to QImage and draw
        rgb = cv2.cvtColor(viz, cv2.COLOR_BGR2RGB)
        bytes_per_line = 3 * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        # Scale keeping aspect ratio
        scaled = qimg.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        target_x = (self.width() - scaled.width()) // 2
        target_y = (self.height() - scaled.height()) // 2

        painter.drawImage(target_x, target_y, scaled)
