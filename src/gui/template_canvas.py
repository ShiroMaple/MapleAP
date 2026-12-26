"""Source and alpha-mask editing widgets. All coordinates refer to source pixels."""
from __future__ import annotations

import cv2
import numpy as np

from src.gui.qt_compat import Qt, QtCore as C, QtGui as G, QtWidgets as W, Signal


def pixmap(image):
    fmt = G.QImage.Format.Format_BGR888 if image.shape[2] == 3 else G.QImage.Format.Format_RGBA8888
    data = image if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    data = np.ascontiguousarray(data)
    h, w = data.shape[:2]
    return G.QPixmap.fromImage(G.QImage(data.data, w, h, data.strides[0], fmt).copy())


class FrameCanvas(W.QGraphicsView):
    selected = Signal(int, int, int, int)

    def __init__(self, placeholder):
        super().__init__()
        self.setScene(W.QGraphicsScene(self))
        self.setBackgroundBrush(G.QColor("#0e1219"))
        self.placeholder = placeholder
        self.setMinimumSize(220, 140)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image = self.scene().addPixmap(G.QPixmap())
        self.box = self._outline("#66ffe3", Qt.PenStyle.SolidLine)
        self.hit = self._outline("#ffd757", Qt.PenStyle.DashLine)
        self.start = None
        self.fitted = True

    def _outline(self, color, style):
        pen = G.QPen(G.QColor(color), 2, style)
        pen.setCosmetic(True)
        return self.scene().addRect(C.QRectF(), pen)

    def set_frame(self, frame):
        previous = self.image.boundingRect()
        self.image.setPixmap(pixmap(frame) if frame is not None else G.QPixmap())
        self.setSceneRect(self.image.boundingRect())
        self.start = None
        self.box.setRect(C.QRectF())
        self.hit.setRect(C.QRectF())
        if self.fitted or previous != self.image.boundingRect():
            self.fit()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.image.pixmap().isNull():
            painter = G.QPainter(self.viewport())
            painter.setPen(G.QColor("#9ab0c6"))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            painter.end()

    def fit(self):
        self.fitted = True
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    def wheelEvent(self, event):
        if self.image.pixmap().isNull():
            return
        zoom = 1.25 if event.angleDelta().y() > 0 else .8
        if zoom < 1 and self.fitted:
            return
        if zoom < 1 and self.transform().m11() * zoom < min(
                self.viewport().width() / self.sceneRect().width(),
                self.viewport().height() / self.sceneRect().height()):
            self.fit()
        elif zoom < 1 or self.transform().m11() < 20:
            self.fitted = False
            self.scale(zoom, zoom)
        event.accept()

    def mousePressEvent(self, event):
        point = self.mapToScene(event.pos())
        if event.button() == Qt.MouseButton.LeftButton and self.sceneRect().contains(point):
            self.start = point
            self.box.setRect(C.QRectF())
            self.hit.setRect(C.QRectF())

    def mouseMoveEvent(self, event):
        if self.start is not None:
            rect = C.QRectF(self.start, self.mapToScene(event.pos())).normalized()
            self.box.setRect(rect.intersected(self.sceneRect()))

    def mouseReleaseEvent(self, event):
        if self.start is not None:
            self.mouseMoveEvent(event)
            self.start = None
            rect = self.box.rect().toRect()
            if rect.width() >= 3 and rect.height() >= 3:
                self.selected.emit(rect.x(), rect.y(), rect.width(), rect.height())
            else:
                self.box.setRect(C.QRectF())


class SpritePreview(W.QWidget):
    """Checkerboard preview. A left/right drag erases/restores source alpha."""
    edited = Signal()

    def __init__(self, placeholder, *, editable=False):
        super().__init__()
        self.placeholder = placeholder
        self.setMinimumSize(110, 76)
        self.sprite = None
        self.original = None
        self.brush_size = 3
        self.previous = None
        self.history = []
        tile = G.QPixmap(16, 16)
        tile.fill(G.QColor("#313b48"))
        painter = G.QPainter(tile)
        for start in (0, 8):
            painter.fillRect(start, start, 8, 8, G.QColor("#465567"))
        painter.end()
        self.background = G.QBrush(tile)
        if editable:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def reset(self, sprite, original=None):
        self.sprite = sprite
        self.original = original
        self.previous = None
        self.history.clear()
        self.update()

    def target(self):
        h, w = self.sprite.shape[:2]
        size = C.QSizeF(w, h).scaled(C.QSizeF(self.size()), Qt.AspectRatioMode.KeepAspectRatio)
        return C.QRectF((self.width()-size.width()) / 2, (self.height()-size.height()) / 2,
                        size.width(), size.height())

    def paintEvent(self, event):
        painter = G.QPainter(self)
        painter.fillRect(self.rect(), self.background)
        if self.sprite is None:
            painter.setPen(G.QColor("#eef4ff"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        else:
            painter.drawPixmap(self.target().toRect(), pixmap(self.sprite))
        painter.end()

    def mousePressEvent(self, event):
        if self.original is None or not self.target().contains(event.position()):
            return
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return
        self.restore = event.button() == Qt.MouseButton.RightButton
        self.history = self.history[-9:] + [self.sprite[..., 3].copy()]
        self._stroke(event)

    def _stroke(self, event):
        h, w = self.sprite.shape[:2]
        rect = self.target()
        p = event.position() - rect.topLeft()
        point = int(p.x() * w / rect.width()), int(p.y() * h / rect.height())
        mask = np.zeros((h, w), np.uint8)
        cv2.line(mask, self.previous or point, point, 1, self.brush_size)
        dirty = mask > 0
        self.sprite[dirty, 3] = self.original[dirty] if self.restore else 0
        self.previous = point
        self.update()

    def mouseMoveEvent(self, event):
        if self.previous is not None:
            self._stroke(event)

    def mouseReleaseEvent(self, event):
        if self.previous is not None:
            self._stroke(event)
            self.previous = None
            self.edited.emit()

    def undo(self):
        if self.history:
            self.sprite[..., 3] = self.history.pop()
            self.edited.emit()
            self.update()
