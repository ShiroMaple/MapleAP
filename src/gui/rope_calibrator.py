"""
Interactive Zoomed Minimap Rope Calibrator Window.

Provides pixel-perfect zoomed minimap inspection (2x-12x), direct canvas dragging
for creation/endpoint tuning/right-click deletion, two-point live in-game hotkey
coordinate capture, undo stack (Ctrl+Z), and automatic .ropes.yaml persistence.
"""

from __future__ import annotations
import logging
import sys
import threading
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.core.config import config
from src.core.context import context
from src.gui.theme import make_ui_font
from src.gui.qt_compat import (
    QAbstractItemView,
    QCheckBox,
    QColor,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QImage,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPainter,
    QPen,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTimer,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)
from src.navigation.components import RopeRegion

logger = logging.getLogger("MSAP.GUI.RopeCalibrator")

try:
    from src.input.windows import is_vk_pressed, key_name_to_vk
except ImportError:
    def key_name_to_vk(key_name: str) -> int:
        return 0

    def is_vk_pressed(vk: int) -> bool:
        return False


def _play_tone_async(freq: int, duration_ms: int) -> None:
    if sys.platform != "win32":
        return

    def _beep() -> None:
        try:
            import winsound
            winsound.Beep(freq, duration_ms)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


class ZoomedMinimapCanvas(QWidget):
    """
    High-magnification nearest-neighbor minimap canvas supporting smooth wheel zoom,
    cursor crosshair coordinates, drag-to-create ropes, handle adjustment, and deletion.
    """

    rope_created = Signal(float, float, float)       # x, y_top, y_bottom
    rope_selected = Signal(int)                      # selected index (-1 if none)
    rope_modified = Signal(int, float, float, float) # idx, x, y_top, y_bottom
    rope_edit_started = Signal()                     # emitted before handle drag mutates rope
    rope_deleted = Signal(int)                       # right-click quick delete index
    status_hint = Signal(str)

    MIN_ZOOM = 1.5
    MAX_ZOOM = 12.0
    HIT_RADIUS_PX = 9.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("background-color: #101216; border: 1px solid #2b303b; border-radius: 6px;")

        self._ropes: List[RopeRegion] = []
        self._selected_idx: int = -1
        self._pending_anchor: Optional[Tuple[float, float]] = None

        self._user_zoom: Optional[float] = None
        self._pan_offset: Tuple[float, float] = (0.0, 0.0)
        self._last_scale: float = 1.0
        self._last_geom: Optional[Tuple[float, float, float, float, int, int]] = None  # ox, oy, dw, dh, mw, mh

        self._hover_mm: Optional[Tuple[float, float]] = None
        self._drag_mode: Optional[str] = None  # "create"|"move_top"|"move_bottom"|"move_x"|"pan"|None
        self._drag_origin_mm: Optional[Tuple[float, float]] = None
        self._drag_cur_mm: Optional[Tuple[float, float]] = None
        self._pan_last_widget: Optional[Tuple[float, float]] = None

    def set_ropes(self, ropes: List[RopeRegion], selected_idx: int = -1) -> None:
        self._ropes = ropes
        self._selected_idx = selected_idx if 0 <= selected_idx < len(ropes) else -1
        self.update()

    def set_pending_anchor(self, anchor: Optional[Tuple[float, float]]) -> None:
        self._pending_anchor = anchor
        self.update()

    def set_zoom_preset(self, zoom: Optional[float]) -> None:
        """Set explicit zoom multiplier or None for auto-fit centered view."""
        self._user_zoom = None if zoom is None else max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(zoom)))
        if zoom is None:
            self._pan_offset = (0.0, 0.0)
        self.update()

    @staticmethod
    def get_minimap_image() -> Optional[np.ndarray]:
        crop = context.minimap_crop
        if crop is not None and crop.size > 0:
            return crop
        frame = context.latest_frame
        rect = context.minimap_rect
        if frame is not None and frame.size > 0 and rect and rect[2] > 0 and rect[3] > 0:
            x, y, w, h = rect
            if x >= 0 and y >= 0 and x + w <= frame.shape[1] and y + h <= frame.shape[0]:
                return frame[y : y + h, x : x + w]
        return None

    def _compute_geometry(self, mw: int, mh: int) -> Tuple[float, float, float, float, float]:
        pad = 24.0
        avail_w = max(64.0, self.width() - pad * 2.0)
        avail_h = max(64.0, self.height() - pad * 2.0)
        fit_scale = min(avail_w / max(1, mw), avail_h / max(1, mh))
        scale = self._user_zoom if self._user_zoom is not None else max(self.MIN_ZOOM, fit_scale)
        scale = max(self.MIN_ZOOM, min(self.MAX_ZOOM, scale))

        dw = mw * scale
        dh = mh * scale
        ox = (self.width() - dw) * 0.5 + self._pan_offset[0]
        oy = (self.height() - dh) * 0.5 + self._pan_offset[1]
        self._last_scale = scale
        self._last_geom = (ox, oy, dw, dh, mw, mh)
        return ox, oy, dw, dh, scale

    def widget_to_minimap(self, wx: float, wy: float, clamp: bool = True) -> Optional[Tuple[float, float]]:
        """Convert widget pixel coordinates to local minimap coordinates."""
        if not self._last_geom:
            return None
        ox, oy, dw, dh, mw, mh = self._last_geom
        if dw <= 0 or dh <= 0:
            return None
        scale = dw / float(mw)
        mx = (wx - ox) / scale
        my = (wy - oy) / scale
        if not clamp and not (0.0 <= mx <= mw and 0.0 <= my <= mh):
            return None
        return (max(0.0, min(float(mw), mx)), max(0.0, min(float(mh), my)))

    def minimap_to_widget(self, mx: float, my: float) -> Optional[Tuple[float, float]]:
        """Convert local minimap coordinates to widget pixel coordinates."""
        if not self._last_geom:
            return None
        ox, oy, dw, _dh, mw, _mh = self._last_geom
        scale = dw / float(mw)
        return (ox + mx * scale, oy + my * scale)

    @staticmethod
    def _event_xy(event) -> Tuple[float, float]:
        pos = event.position() if hasattr(event, "position") else event.pos()
        return float(pos.x()), float(pos.y())

    def _hit_test(self, wx: float, wy: float) -> Tuple[int, Optional[str]]:
        """Return (rope_index, part) where part is 'move_top'|'move_bottom'|'move_x'."""
        if not self._last_geom:
            return -1, None
        # Test selected rope first for intuitive handle grabbing
        order = list(range(len(self._ropes)))
        if 0 <= self._selected_idx < len(self._ropes):
            order.remove(self._selected_idx)
            order.insert(0, self._selected_idx)

        r_sq = self.HIT_RADIUS_PX ** 2
        for idx in order:
            rope = self._ropes[idx]
            top_pt = self.minimap_to_widget(rope.x, rope.y_top)
            bot_pt = self.minimap_to_widget(rope.x, rope.y_bottom)
            if top_pt is None or bot_pt is None:
                continue
            tx, ty = top_pt
            bx, by = bot_pt
            if (wx - tx) ** 2 + (wy - ty) ** 2 <= r_sq:
                return idx, "move_top"
            if (wx - bx) ** 2 + (wy - by) ** 2 <= r_sq:
                return idx, "move_bottom"
            if abs(wx - tx) <= self.HIT_RADIUS_PX and (ty - 4.0) <= wy <= (by + 4.0):
                return idx, "move_x"
        return -1, None

    def wheelEvent(self, event) -> None:
        if not self._last_geom:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return

        ox, oy, dw, dh, mw, mh = self._last_geom
        wx, wy = self._event_xy(event)
        mx_anchor = (wx - ox) / (dw / float(mw))
        my_anchor = (wy - oy) / (dh / float(mh))

        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        new_scale = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self._last_scale * factor))
        self._user_zoom = new_scale
        self._pan_offset = (
            wx - self.width() * 0.5 - (mx_anchor - mw * 0.5) * new_scale,
            wy - self.height() * 0.5 - (my_anchor - mh * 0.5) * new_scale,
        )
        self.update()

    def mousePressEvent(self, event) -> None:
        self.setFocus()
        wx, wy = self._event_xy(event)

        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            self._drag_mode = "pan"
            self._pan_last_widget = (wx, wy)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.RightButton:
            hit_idx, _ = self._hit_test(wx, wy)
            if hit_idx >= 0:
                self.rope_deleted.emit(hit_idx)
            else:
                self.status_hint.emit("右键需点击在绳索线段或其端点上才能删除。")
            return

        if event.button() == Qt.MouseButton.LeftButton:
            hit_idx, part = self._hit_test(wx, wy)
            if hit_idx >= 0 and part is not None:
                self._selected_idx = hit_idx
                self.rope_selected.emit(hit_idx)
                self.rope_edit_started.emit()
                self._drag_mode = part
                self.update()
                return

            mm_pt = self.widget_to_minimap(wx, wy, clamp=True)
            if mm_pt is not None:
                self._selected_idx = -1
                self.rope_selected.emit(-1)
                self._drag_mode = "create"
                self._drag_origin_mm = mm_pt
                self._drag_cur_mm = mm_pt
                self.update()

    def mouseMoveEvent(self, event) -> None:
        wx, wy = self._event_xy(event)

        if self._drag_mode == "pan" and self._pan_last_widget is not None:
            dx = wx - self._pan_last_widget[0]
            dy = wy - self._pan_last_widget[1]
            self._pan_offset = (self._pan_offset[0] + dx, self._pan_offset[1] + dy)
            self._pan_last_widget = (wx, wy)
            self.update()
            return

        mm_pt = self.widget_to_minimap(wx, wy, clamp=True)
        self._hover_mm = mm_pt

        if self._drag_mode == "create" and mm_pt is not None:
            self._drag_cur_mm = mm_pt
            self.update()
            return

        if self._drag_mode in ("move_top", "move_bottom", "move_x") and 0 <= self._selected_idx < len(self._ropes) and mm_pt is not None:
            rope = self._ropes[self._selected_idx]
            rx, ry_top, ry_bot = rope.x, rope.y_top, rope.y_bottom
            if self._drag_mode == "move_x":
                rx = round(mm_pt[0], 1)
            elif self._drag_mode == "move_top":
                ry_top = round(min(mm_pt[1], ry_bot - 2.0), 1)
            elif self._drag_mode == "move_bottom":
                ry_bot = round(max(mm_pt[1], ry_top + 2.0), 1)
            self.rope_modified.emit(self._selected_idx, rx, ry_top, ry_bot)
            self.update()
            return

        # Hover cursor hints
        hit_idx, part = self._hit_test(wx, wy)
        if hit_idx >= 0 and part in ("move_top", "move_bottom"):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        elif hit_idx >= 0 and part == "move_x":
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode == "pan":
            self._drag_mode = None
            self._pan_last_widget = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            return

        if self._drag_mode == "create" and self._drag_origin_mm is not None and self._drag_cur_mm is not None:
            x = round(self._drag_origin_mm[0], 1)
            y1 = round(self._drag_origin_mm[1], 1)
            y2 = round(self._drag_cur_mm[1], 1)
            self._drag_mode = None
            self._drag_origin_mm = None
            self._drag_cur_mm = None
            if abs(y2 - y1) >= 2.5:
                self.rope_created.emit(x, min(y1, y2), max(y1, y2))
            else:
                self.status_hint.emit("垂直拖拽过短 (<2.5px)，未创建新绳索。")
            self.update()
            return

        if self._drag_mode in ("move_top", "move_bottom", "move_x"):
            self._drag_mode = None
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(16, 18, 22))

        img = self.get_minimap_image()
        if img is None or img.size == 0:
            self._last_geom = None
            painter.setPen(QColor(175, 180, 190))
            painter.setFont(make_ui_font("Segoe UI", 14))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "等待获取游戏小地图画面...\n请确认游戏窗口已打开且未被最小化",
            )
            return

        mh, mw = img.shape[:2]
        ox, oy, dw, dh, scale = self._compute_geometry(mw, mh)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, mw, mh, 3 * mw, QImage.Format.Format_RGB888)
        scaled_pix = qimg.scaled(
            int(round(dw)),
            int(round(dh)),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        painter.drawImage(int(round(ox)), int(round(oy)), scaled_pix)

        # Draw pixel grid when zoomed deep (>= 5x) for sub-pixel visual alignment
        if scale >= 5.0:
            painter.setPen(QPen(QColor(255, 255, 255, 22), 1))
            for gx in range(mw + 1):
                px = int(round(ox + gx * scale))
                painter.drawLine(px, int(round(oy)), px, int(round(oy + dh)))
            for gy in range(mh + 1):
                py = int(round(oy + gy * scale))
                painter.drawLine(int(round(ox)), py, int(round(ox + dw)), py)

        # Outer minimap frame border
        painter.setPen(QPen(QColor(80, 190, 255, 160), 1))
        painter.drawRect(int(round(ox)), int(round(oy)), int(round(dw)), int(round(dh)))

        # Render all calibrated ropes
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for idx, rope in enumerate(self._ropes):
            is_sel = (idx == self._selected_idx)
            p1 = self.minimap_to_widget(rope.x, rope.y_top)
            p2 = self.minimap_to_widget(rope.x, rope.y_bottom)
            if p1 is None or p2 is None:
                continue
            x_w, y1_w = int(round(p1[0])), int(round(p1[1]))
            y2_w = int(round(p2[1]))
            ym_w = (y1_w + y2_w) // 2

            line_color = QColor(255, 215, 64) if is_sel else QColor(235, 85, 245)
            painter.setPen(QPen(line_color, 3 if is_sel else 2))
            painter.drawLine(x_w, y1_w, x_w, y2_w)

            if is_sel:
                painter.setBrush(QColor(0, 230, 180))
                painter.setPen(QPen(QColor(20, 20, 20), 1))
                painter.drawEllipse(x_w - 5, y1_w - 5, 10, 10)
                painter.drawEllipse(x_w - 5, y2_w - 5, 10, 10)
                painter.setBrush(QColor(255, 215, 64))
                painter.drawRect(x_w - 4, ym_w - 4, 8, 8)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                painter.setPen(QPen(QColor(0, 240, 200), 2))
                painter.drawLine(x_w - 5, y1_w, x_w + 5, y1_w)
                painter.drawLine(x_w - 5, y2_w, x_w + 5, y2_w)

            painter.setPen(line_color)
            painter.setFont(make_ui_font("Consolas", 12, bold=True))
            tag = f"#{idx + 1}" + (f" {rope.label}" if rope.label else "")
            painter.drawText(x_w + 7, y1_w + 10, tag)

        # Render rubber-band preview while dragging a new rope
        if self._drag_mode == "create" and self._drag_origin_mm and self._drag_cur_mm:
            sp = self.minimap_to_widget(*self._drag_origin_mm)
            ep = self.minimap_to_widget(self._drag_origin_mm[0], self._drag_cur_mm[1])
            if sp and ep:
                painter.setPen(QPen(QColor(0, 255, 160), 2, Qt.PenStyle.DashLine))
                painter.drawLine(int(round(sp[0])), int(round(sp[1])), int(round(ep[0])), int(round(ep[1])))

        # Render live player position crosshair ring
        px, py = context.player_pos
        if px > 0 and py > 0:
            pw = self.minimap_to_widget(px, py)
            if pw:
                pwx, pwy = int(round(pw[0])), int(round(pw[1]))
                painter.setPen(QPen(QColor(0, 255, 255), 2))
                painter.drawEllipse(pwx - 6, pwy - 6, 12, 12)
                painter.drawLine(pwx - 9, pwy, pwx + 9, pwy)
                painter.drawLine(pwx, pwy - 9, pwx, pwy + 9)

        # Render two-point hotkey capture anchor & dashed preview toward player
        if self._pending_anchor is not None:
            ap = self.minimap_to_widget(*self._pending_anchor)
            if ap:
                ax, ay = int(round(ap[0])), int(round(ap[1]))
                painter.setPen(QPen(QColor(120, 255, 80), 2))
                painter.drawEllipse(ax - 7, ay - 7, 14, 14)
                painter.drawText(ax + 10, ay, "起点")
                if px > 0 and py > 0:
                    pw = self.minimap_to_widget(px, py)
                    if pw:
                        painter.setPen(QPen(QColor(120, 255, 80, 190), 2, Qt.PenStyle.DashLine))
                        painter.drawLine(ax, ay, int(round(pw[0])), int(round(pw[1])))

        # Render subtle hover cursor crosshair guide
        if self._hover_mm is not None:
            hw = self.minimap_to_widget(*self._hover_mm)
            if hw:
                hx, hy = int(round(hw[0])), int(round(hw[1]))
                painter.setPen(QPen(QColor(255, 255, 255, 75), 1, Qt.PenStyle.DotLine))
                painter.drawLine(hx, int(round(oy)), hx, int(round(oy + dh)))
                painter.drawLine(int(round(ox)), hy, int(round(ox + dw)), hy)

        # Bottom coordinate & zoom overlay bar
        painter.fillRect(0, self.height() - 24, self.width(), 24, QColor(12, 14, 18, 210))
        painter.setPen(QColor(210, 220, 235))
        painter.setFont(make_ui_font("Consolas", 12))
        mouse_txt = f"({self._hover_mm[0]:.1f}, {self._hover_mm[1]:.1f})" if self._hover_mm else "(-, -)"
        hud = f"Zoom: {scale:.1f}x | 鼠标: {mouse_txt} | 角色: ({px:.1f}, {py:.1f}) | Shift+左键或中键拖拽平移"
        painter.drawText(8, self.height() - 7, hud)


class RopeCalibratorWindow(QWidget):
    """Non-modal side-by-side workspace for high-precision rope calibration & deletion."""

    MAX_UNDO = 30
    ropes_changed = Signal(str)

    def __init__(
        self,
        preview_starter: Optional[Callable[[], None]] = None,
        preview_stopper: Optional[Callable[[], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("MSAP 地图绳索 / 梯子高精度标定器")
        self.setWindowFlags(Qt.WindowType.Window)
        self.resize(980, 620)

        self._preview_starter = preview_starter
        self._preview_stopper = preview_stopper

        self._ropes: List[RopeRegion] = []
        self._selected_idx: int = -1
        self._pending_anchor: Optional[Tuple[float, float]] = None
        self._undo_stack: List[Tuple[List[Dict[str, object]], int]] = []
        self._block_inspector_signals: bool = False
        self._last_hotkey_down: bool = False
        self._dirty: bool = False

        self._init_ui()
        self.reload_from_context()

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._on_tick)
        self._poll_timer.start(30)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)

        # Top Zoom & Instruction Ribbon
        top_bar = QHBoxLayout()
        lbl_tip = QLabel("左键拖线新建 | 点击选中拖手柄精修 | 右键线体或按 Delete 删除 | Ctrl+Z 撤销")
        lbl_tip.setStyleSheet("color: #9aa5b4;")
        top_bar.addWidget(lbl_tip)
        top_bar.addStretch()

        for text, z in (("适应窗口", None), ("2x", 2.0), ("4x", 4.0), ("6x", 6.0), ("8x", 8.0)):
            btn = QPushButton(text)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.clicked.connect(lambda _chk=False, scale=z: self.canvas.set_zoom_preset(scale))
            top_bar.addWidget(btn)
        root.addLayout(top_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Zoomed Minimap Canvas
        self.canvas = ZoomedMinimapCanvas()
        self.canvas.rope_created.connect(self._on_canvas_create)
        self.canvas.rope_selected.connect(self._on_select_rope)
        self.canvas.rope_edit_started.connect(self._push_undo_snapshot)
        self.canvas.rope_modified.connect(self._on_canvas_modify)
        self.canvas.rope_deleted.connect(self._delete_at)
        self.canvas.status_hint.connect(self._set_status)
        splitter.addWidget(self.canvas)

        # Right: Live Capture + Table + Property Inspector
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_panel.setMinimumWidth(330)

        # 1. Two-Point Live Player Capture Group
        hotkey_name = str(config.get("keybindings.record_rope", "f8")).upper()
        cap_group = QGroupBox(f"实机角色定位采集 (热键: {hotkey_name})")
        cap_vbox = QVBoxLayout(cap_group)

        self.chk_hotkey = QCheckBox(f"启用全局热键 [{hotkey_name}] 两点式采点")
        self.chk_hotkey.setChecked(True)
        self.chk_hotkey.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        cap_vbox.addWidget(self.chk_hotkey)

        self.lbl_capture_state = QLabel("待命：站于/抓到绳端按热键记录第1点")
        self.lbl_capture_state.setWordWrap(True)
        self.lbl_capture_state.setStyleSheet("color: #80e5ff;")
        cap_vbox.addWidget(self.lbl_capture_state)

        cap_btns = QHBoxLayout()
        self.btn_capture_point = QPushButton("手动采点 (起点/成绳)")
        self.btn_capture_point.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_capture_point.clicked.connect(self.capture_player_point)
        self.btn_cancel_anchor = QPushButton("取消起点")
        self.btn_cancel_anchor.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_cancel_anchor.setEnabled(False)
        self.btn_cancel_anchor.clicked.connect(self._cancel_pending_anchor)
        self.btn_snap_x = QPushButton("选中X对齐角色")
        self.btn_snap_x.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_snap_x.clicked.connect(self._snap_selected_x_to_player)
        cap_btns.addWidget(self.btn_capture_point)
        cap_btns.addWidget(self.btn_cancel_anchor)
        cap_btns.addWidget(self.btn_snap_x)
        cap_vbox.addLayout(cap_btns)
        right_layout.addWidget(cap_group)

        # 2. Rope List Table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "X", "Y顶", "Y底", "跳抓"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        right_layout.addWidget(self.table)

        # 3. Selected Rope Inspector
        prop_group = QGroupBox("选中绳索数值精修")
        prop_vbox = QVBoxLayout(prop_group)

        coord_row = QHBoxLayout()
        self.spin_x = QDoubleSpinBox()
        self.spin_x.setRange(0.0, 2000.0)
        self.spin_x.setSingleStep(0.2)
        self.spin_x.setDecimals(1)
        self.spin_x.valueChanged.connect(self._on_inspector_changed)

        self.spin_y_top = QDoubleSpinBox()
        self.spin_y_top.setRange(0.0, 2000.0)
        self.spin_y_top.setSingleStep(0.2)
        self.spin_y_top.setDecimals(1)
        self.spin_y_top.valueChanged.connect(self._on_inspector_changed)

        self.spin_y_bot = QDoubleSpinBox()
        self.spin_y_bot.setRange(0.0, 2000.0)
        self.spin_y_bot.setSingleStep(0.2)
        self.spin_y_bot.setDecimals(1)
        self.spin_y_bot.valueChanged.connect(self._on_inspector_changed)

        coord_row.addWidget(QLabel("X:"))
        coord_row.addWidget(self.spin_x)
        coord_row.addWidget(QLabel("顶:"))
        coord_row.addWidget(self.spin_y_top)
        coord_row.addWidget(QLabel("底:"))
        coord_row.addWidget(self.spin_y_bot)
        prop_vbox.addLayout(coord_row)

        meta_row = QHBoxLayout()
        self.chk_require_jump = QCheckBox("需跳跃抓绳")
        self.chk_require_jump.toggled.connect(self._on_inspector_changed)
        self.edit_label = QLineEdit()
        self.edit_label.setPlaceholderText("备注标签（可选）")
        self.edit_label.editingFinished.connect(self._on_inspector_changed)
        meta_row.addWidget(self.chk_require_jump)
        meta_row.addWidget(self.edit_label)
        prop_vbox.addLayout(meta_row)

        right_layout.addWidget(prop_group)

        # 4. Action Buttons (Delete, Clear, Undo, Save)
        ops_row = QHBoxLayout()
        self.btn_delete = QPushButton("删除选中 (Del)")
        self.btn_delete.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_delete.clicked.connect(self._delete_selected)

        self.btn_clear = QPushButton("清空全部")
        self.btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_clear.clicked.connect(self._confirm_clear_all)

        self.btn_undo = QPushButton("撤销 (Ctrl+Z)")
        self.btn_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_undo.clicked.connect(self.undo)

        self.btn_save = QPushButton("保存绳索")
        self.btn_save.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_save.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold;")
        self.btn_save.clicked.connect(self.save_ropes)

        ops_row.addWidget(self.btn_delete)
        ops_row.addWidget(self.btn_clear)
        ops_row.addWidget(self.btn_undo)
        ops_row.addWidget(self.btn_save)
        right_layout.addLayout(ops_row)

        self.lbl_status = QLabel("就绪")
        self.lbl_status.setStyleSheet("color: #b0bec5;")
        right_layout.addWidget(self.lbl_status)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter)

        self._update_inspector_state()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.reload_from_context()
        if self._preview_starter:
            self._preview_starter()

    def closeEvent(self, event) -> None:
        if self._dirty:
            self.save_ropes()
        if self._preview_stopper:
            self._preview_stopper()
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:
        focused = self.focusWidget()
        in_text_editor = isinstance(focused, (QLineEdit, QDoubleSpinBox))
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and not in_text_editor:
            self._delete_selected()
            return
        if event.key() == Qt.Key.Key_Z and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.undo()
            return
        super().keyPressEvent(event)

    def reload_from_context(self) -> None:
        """Load active ropes from `context.routine` or `context.ropes`."""
        source = context.routine.ropes if context.routine is not None else getattr(context, "ropes", [])
        self._ropes = [RopeRegion.from_dict(r.to_dict()) for r in source]
        self._selected_idx = 0 if self._ropes else -1
        self._undo_stack.clear()
        self._dirty = False
        self._refresh_views()

    def _push_undo_snapshot(self) -> None:
        snap = ([r.to_dict() for r in self._ropes], self._selected_idx)
        self._undo_stack.append(snap)
        if len(self._undo_stack) > self.MAX_UNDO:
            self._undo_stack.pop(0)
        self.btn_undo.setEnabled(True)

    def undo(self) -> bool:
        """Revert the most recent rope add/edit/delete operation."""
        if not self._undo_stack:
            self._set_status("没有可撤销的操作。")
            return False
        raw_list, prev_sel = self._undo_stack.pop()
        self._ropes = [RopeRegion.from_dict(item) for item in raw_list]
        self._selected_idx = prev_sel if 0 <= prev_sel < len(self._ropes) else (-1 if not self._ropes else len(self._ropes) - 1)
        self._sync_to_context(dirty=True)
        self._refresh_views()
        self._set_status("已撤销上一步操作。")
        return True

    def _sync_to_context(self, dirty: bool = True) -> None:
        self._dirty = dirty
        if context.routine is not None:
            context.routine.ropes = list(self._ropes)
            context.routine.dirty = dirty
        context.set_ropes(self._ropes)

    def _refresh_views(self) -> None:
        self.canvas.set_ropes(self._ropes, self._selected_idx)
        self.canvas.set_pending_anchor(self._pending_anchor)

        self.table.blockSignals(True)
        self.table.setRowCount(len(self._ropes))
        for idx, rope in enumerate(self._ropes):
            self.table.setItem(idx, 0, QTableWidgetItem(str(idx + 1)))
            self.table.setItem(idx, 1, QTableWidgetItem(f"{rope.x:.1f}"))
            self.table.setItem(idx, 2, QTableWidgetItem(f"{rope.y_top:.1f}"))
            self.table.setItem(idx, 3, QTableWidgetItem(f"{rope.y_bottom:.1f}"))
            self.table.setItem(idx, 4, QTableWidgetItem("是" if rope.require_jump else "否"))
        if 0 <= self._selected_idx < len(self._ropes):
            self.table.selectRow(self._selected_idx)
        else:
            self.table.clearSelection()
        self.table.blockSignals(False)

        self._update_inspector_state()

    def _update_inspector_state(self) -> None:
        valid = 0 <= self._selected_idx < len(self._ropes)
        for w in (self.spin_x, self.spin_y_top, self.spin_y_bot, self.chk_require_jump, self.edit_label, self.btn_delete, self.btn_snap_x):
            w.setEnabled(valid)
        self.btn_undo.setEnabled(len(self._undo_stack) > 0)
        self.btn_clear.setEnabled(len(self._ropes) > 0)

        if not valid:
            return
        rope = self._ropes[self._selected_idx]
        self._block_inspector_signals = True
        self.spin_x.setValue(rope.x)
        self.spin_y_top.setValue(rope.y_top)
        self.spin_y_bot.setValue(rope.y_bottom)
        self.chk_require_jump.setChecked(rope.require_jump)
        self.edit_label.setText(rope.label)
        self._block_inspector_signals = False

    def _on_canvas_create(self, x: float, y_top: float, y_bottom: float) -> None:
        self._push_undo_snapshot()
        rope = RopeRegion(x=x, y_top=y_top, y_bottom=y_bottom, require_jump=True)
        self._ropes.append(rope)
        self._selected_idx = len(self._ropes) - 1
        self._sync_to_context(dirty=True)
        self._refresh_views()
        msg = f"已新增绳索 #{self._selected_idx + 1}: X={rope.x:.1f}, Y=[{rope.y_top:.1f} -> {rope.y_bottom:.1f}]"
        self._set_status(msg)
        self.ropes_changed.emit(msg)

    def _on_select_rope(self, idx: int) -> None:
        self._selected_idx = idx if 0 <= idx < len(self._ropes) else -1
        self._refresh_views()

    def _on_table_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        idx = rows[0].row() if rows else -1
        if idx != self._selected_idx:
            self._selected_idx = idx
            self.canvas.set_ropes(self._ropes, self._selected_idx)
            self._update_inspector_state()

    def _on_canvas_modify(self, idx: int, x: float, y_top: float, y_bottom: float) -> None:
        if not (0 <= idx < len(self._ropes)):
            return
        rope = self._ropes[idx]
        rope.x = float(x)
        rope.y_top = min(float(y_top), float(y_bottom))
        rope.y_bottom = max(float(y_top), float(y_bottom))
        self._selected_idx = idx
        self._sync_to_context(dirty=True)
        self._refresh_views()

    def _on_inspector_changed(self) -> None:
        if self._block_inspector_signals or not (0 <= self._selected_idx < len(self._ropes)):
            return
        self._push_undo_snapshot()
        rope = self._ropes[self._selected_idx]
        y1 = float(self.spin_y_top.value())
        y2 = float(self.spin_y_bot.value())
        rope.x = round(float(self.spin_x.value()), 1)
        rope.y_top = round(min(y1, y2), 1)
        rope.y_bottom = round(max(y1, y2), 1)
        rope.require_jump = self.chk_require_jump.isChecked()
        rope.label = self.edit_label.text().strip()
        self._sync_to_context(dirty=True)
        self._refresh_views()

    def _delete_at(self, idx: int) -> None:
        if not (0 <= idx < len(self._ropes)):
            return
        self._push_undo_snapshot()
        removed = self._ropes.pop(idx)
        if self._ropes:
            self._selected_idx = min(idx, len(self._ropes) - 1)
        else:
            self._selected_idx = -1
        self._sync_to_context(dirty=True)
        self._refresh_views()
        msg = f"已删除绳索 X={removed.x:.1f}, Y=[{removed.y_top:.1f} -> {removed.y_bottom:.1f}]"
        self._set_status(msg)
        self.ropes_changed.emit(msg)

    def _delete_selected(self) -> None:
        if 0 <= self._selected_idx < len(self._ropes):
            self._delete_at(self._selected_idx)

    def _confirm_clear_all(self) -> None:
        if not self._ropes:
            return
        ans = QMessageBox.question(
            self,
            "确认清空",
            f"确定要删除当前路线的全部 {len(self._ropes)} 条绳索标定吗？\n（删除后仍可通过 Ctrl+Z 撤销恢复）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._push_undo_snapshot()
            self._ropes.clear()
            self._selected_idx = -1
            self._sync_to_context(dirty=True)
            self._refresh_views()
            msg = "已清空全部绳索。"
            self._set_status(msg)
            self.ropes_changed.emit(msg)

    def _snap_selected_x_to_player(self) -> None:
        if not (0 <= self._selected_idx < len(self._ropes)):
            return
        px, _py = context.player_pos
        if px <= 0:
            self._set_status("未检测到当前角色坐标，无法对齐 X。")
            return
        self._push_undo_snapshot()
        self._ropes[self._selected_idx].x = round(px, 1)
        self._sync_to_context(dirty=True)
        self._refresh_views()
        msg = f"绳索 #{self._selected_idx + 1} X 已对齐到当前角色 ({px:.1f})。"
        self._set_status(msg)
        self.ropes_changed.emit(msg)

    def _cancel_pending_anchor(self) -> None:
        self._pending_anchor = None
        self.btn_cancel_anchor.setEnabled(False)
        hotkey_name = str(config.get("keybindings.record_rope", "f8")).upper()
        self.lbl_capture_state.setText(f"待命：站于/抓到绳端按 [{hotkey_name}] 记录第1点")
        self.canvas.set_pending_anchor(None)

    def capture_player_point(self) -> Optional[RopeRegion]:
        """
        Two-point live capture using current `context.player_pos`:
        1st call locks anchor point 1; 2nd call completes a RopeRegion from point 1 to 2.
        """
        px, py = context.player_pos
        if px <= 0 and py <= 0:
            self._set_status("未读取到有效角色小地图坐标，请确保游戏可见且小地图已识别。")
            return None

        hotkey_name = str(config.get("keybindings.record_rope", "f8")).upper()
        if self._pending_anchor is None:
            self._pending_anchor = (px, py)
            self.btn_cancel_anchor.setEnabled(True)
            self.lbl_capture_state.setText(
                f"已锁定第1点 ({px:.1f}, {py:.1f}) -> 请移动到另一端再按 [{hotkey_name}]"
            )
            self.canvas.set_pending_anchor(self._pending_anchor)
            self._set_status(f"实机采点第1点完成: ({px:.1f}, {py:.1f})")
            _play_tone_async(1000, 90)
            return None

        x1, y1 = self._pending_anchor
        if abs(py - y1) < 2.5:
            self._set_status(f"垂直跨度过小 ({abs(py - y1):.1f}px < 2.5px)，请爬至绳索另一端再采第2点。")
            return None

        # Average X when both endpoints were captured on/aligned with the rope; otherwise keep entry X
        x_final = round((x1 + px) * 0.5, 1) if abs(px - x1) <= 2.5 else round(x1, 1)
        y_top = round(min(y1, py), 1)
        y_bottom = round(max(y1, py), 1)

        self._pending_anchor = None
        self.btn_cancel_anchor.setEnabled(False)
        self.lbl_capture_state.setText(f"待命：站于/抓到绳端按 [{hotkey_name}] 记录第1点")

        self._push_undo_snapshot()
        rope = RopeRegion(x=x_final, y_top=y_top, y_bottom=y_bottom, require_jump=True)
        self._ropes.append(rope)
        self._selected_idx = len(self._ropes) - 1
        self._sync_to_context(dirty=True)
        self._refresh_views()
        _play_tone_async(1500, 120)

        msg = f"实机采点完成 #{self._selected_idx + 1}: X={rope.x:.1f}, Y=[{rope.y_top:.1f} -> {rope.y_bottom:.1f}]"
        self._set_status(msg)
        self.ropes_changed.emit(msg)
        return rope

    def save_ropes(self) -> bool:
        """Persist current calibrated ropes to `.ropes.yaml` via active routine."""
        self._sync_to_context(dirty=self._dirty)
        if context.routine is not None and hasattr(context.routine, "save_ropes"):
            ok = context.routine.save_ropes()
            if ok:
                self._dirty = False
                msg = f"已保存 {len(self._ropes)} 条绳索至 {context.routine.default_ropes_path()}"
                self._set_status(msg)
                self.ropes_changed.emit(msg)
            else:
                self._set_status("保存绳索文件失败，请检查权限或路径。")
            return ok
        return False

    def _poll_global_hotkey(self) -> None:
        if not self.isVisible() or not self.chk_hotkey.isChecked():
            self._last_hotkey_down = False
            return
        key_name = str(config.get("keybindings.record_rope", "f8"))
        vk = key_name_to_vk(key_name)
        down = is_vk_pressed(vk) if vk > 0 else False
        if down and not self._last_hotkey_down:
            self.capture_player_point()
        self._last_hotkey_down = down

    def _on_tick(self) -> None:
        self._poll_global_hotkey()
        if self.isVisible():
            self.canvas.update()

    def _set_status(self, text: str) -> None:
        self.lbl_status.setText(text)
