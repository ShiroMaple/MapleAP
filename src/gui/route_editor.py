"""Native, modeless route editing. Only the owner can persist a submitted route."""
from __future__ import annotations

import base64
import math

from src.core.i18n import i18n
from src.decision.patrol_bounds import _MIN_INNER_WIDTH_PX, default_patrol_interval
from src.gui.patrol_theme import MAPLE, console_style, symbol
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W, Signal
from src.gui.theme import make_ui_font

_TEXT = {
    "same": ("单平台巡航范围", "單平台巡航範圍", "Single platform"),
    "paired": ("双平台巡航范围", "雙平台巡航範圍", "Paired platforms"),
    "library": ("地图库", "地圖庫", "Map library"),
    "live": ("当前画面", "目前畫面", "Current frame"),
    "map": ("地图", "地圖", "Map"),
    "frame": ("游戏原帧", "遊戲原幀", "Game frame"),
    "fit": ("适应窗口", "符合視窗", "Fit"),
    "focus": ("定位至当前游戏视窗", "定位至目前遊戲視窗", "Zoom to the current game viewport"),
    "zoom_in": ("放大", "放大", "Zoom in"),
    "zoom_out": ("缩小", "縮小", "Zoom out"),
    "player": ("黄点", "黃點", "Player"),
    "adjust": ("微调", "微調", "Adjust"),
    "outer": ("画平台", "畫平台", "Draw platform"),
    "inner": ("画内圈", "畫內圈", "Draw patrol"),
    "rope": ("标绳索", "標繩索", "Rope"),
    "rope_x": ("绳索 X", "繩索 X", "Rope X"),
    "upper": ("上层", "上層", "Upper"),
    "lower": ("下层", "下層", "Lower"),
    "grid": ("网格", "網格", "Grid"),
    "grid_help": ("地图放大到 4 倍及以上时显示像素网格。", "地圖放大到 4 倍及以上時顯示像素網格。",
                  "The grid appears at four screen pixels per map pixel."),
    "bands": ("容差带", "容差帶", "Tolerance"),
    "snap": ("吸附 0.5 px", "吸附 0.5 px", "Snap 0.5 px"),
    "anchor": ("角色锚点", "角色錨點", "Anchor"),
    "platform": ("平台外圈", "平台外圈", "Platform edges"),
    "inside": ("巡航内圈", "巡航內圈", "Patrol interval"),
    "auto": ("自动内缩", "自動內縮", "Auto inset"),
    "auto_hint": ("外圈变化时，自动重算内圈。", "外圈變動時，自動重算內圈。", "Recalculate patrol when the platform changes."),
    "left": ("外左", "外左", "Left edge"),
    "right": ("外右", "外右", "Right edge"),
    "patrol_left": ("内左", "內左", "Patrol left"),
    "patrol_right": ("内右", "內右", "Patrol right"),
    "pick": ("在图中点选{field}", "在圖中點選{field}", "Click the map to set {field}"),
    "y": ("高度 Y", "高度 Y", "Height Y"),
    "tolerance": ("水平容差", "水平容差", "X tolerance"),
    "height_tolerance": ("高度容差", "高度容差", "Y tolerance"),
    "rebase": ("改用当前黄点高度", "改用目前黃點高度", "Use current player height"),
    "review_left": ("确认左端", "確認左端", "Confirm left"),
    "review_right": ("确认右端", "確認右端", "Confirm right"),
    "preview": ("建议虚线", "建議虛線", "Show guide"),
    "use": ("填入建议", "填入建議", "Use suggestion"),
    "no_guide": ("无法可靠推断平台，请手动画线。", "無法可靠推斷平台，請手動畫線。",
                 "No reliable suggestion. Draw the platform manually."),
    "marker_uncertain": ("黄点被遮挡或位置不确定，请手动画线。", "黃點遭遮擋或位置不確定，請手動畫線。",
                         "Player position unclear. Draw the platform manually."),
    "no_support": ("脚下缺少连续地形，请手动画线。", "腳下缺少連續地形，請手動畫線。",
                   "No continuous terrain below the player. Draw the platform manually."),
    "ambiguous_support": ("附近有多条平台，请手动画线。", "附近有多條平台，請手動畫線。",
                          "Multiple possible platforms. Draw the correct one manually."),
    "too_narrow": ("平台过窄或黄点过于靠边，请核对后画线。", "平台過窄或黃點過於靠邊，請核對後畫線。",
                   "Check the platform width and the player's distance from the edges."),
    "manual": ("外圈 {a} px  ·  内圈 {b} px", "外圈 {a} px  ·  內圈 {b} px",
               "Platform {a} px  ·  Patrol {b} px"),
    "margins": ("距左 {a}  ·  距右 {b} px", "距左 {a}  ·  距右 {b} px", "Left margin {a}  ·  Right {b} px"),
    "turns": ("转向区间 {a} – {b}", "轉向區間 {a} – {b}", "Turn points {a} – {b}"),
    "extent": ("水平容许范围 {a} – {b}", "水平容許範圍 {a} – {b}", "X limits {a} – {b}"),
    "reset": ("重置", "重設", "Reset"),
    "cancel": ("取消", "取消", "Cancel"),
    "save": ("保存范围", "儲存範圍", "Save route"),
    "saving": ("正在校验并保存…", "正在驗證並儲存…", "Checking and saving…"),
    "failed": ("保存未完成，请重试。", "儲存未完成，請重試。", "Could not save. Try again."),
    "same_hint": ("横向拖出平台两端。高度沿用基准线，内圈自动内缩。",
                  "橫向拖出平台兩端。高度沿用基準線，內圈自動內縮。",
                  "Drag across the platform. Height stays fixed. Patrol points are inset automatically."),
    "upper_hint": ("先在上层平台按下，横向拖出两端。起点决定高度。",
                   "先在上層平台按下，橫向拖出兩端。起點決定高度。",
                   "Drag across the upper platform. The starting point sets its height."),
    "lower_hint": ("在下层平台按下，横向拖出两端。起点决定高度。",
                   "在下層平台按下，橫向拖出兩端。起點決定高度。",
                   "Drag across the lower platform. The starting point sets its height."),
    "inner_hint": ("在平台两端之间横向拖出巡航内圈。", "在平台兩端之間橫向拖出巡航內圈。",
                   "Drag between the platform edges to set the patrol interval."),
    "rope_hint": ("点选连接两层的绳索，可左右拖动调整。", "點選連接兩層的繩索，可左右拖曳調整。",
                  "Click the rope connecting the platforms. Drag horizontally to adjust."),
    "adjust_hint": ("拖动菱形调整平台两端，拖动圆点调整内圈。", "拖曳菱形調整平台兩端，拖曳圓點調整內圈。",
                    "Drag diamonds to adjust platform edges and circles to adjust patrol points."),
    "pair_hint": ("拖动菱形或圆点调整边界，拖动线段调整高度或绳索位置。",
                  "拖曳菱形或圓點調整邊界，拖曳線段調整高度或繩索位置。",
                  "Drag diamonds or circles to adjust edges. Drag a line to move a platform or rope."),
    "pan": ("滚轮缩放 · 右键拖动平移", "滾輪縮放 · 右鍵拖曳平移", "Wheel zoom · Right-drag to pan"),
    "fixed": ("画布坐标 · 1 px 对应游戏 {n} px", "畫布座標 · 1 px 對應遊戲 {n} px",
              "1 map px = {n} game px"),
    "review": ("草稿仅供定位。请画平台，或逐一核对两端。", "草稿僅供定位。請畫平台，或逐一核對兩端。",
               "Draft only. Draw a platform or confirm each endpoint."),
    "one": ("还需核对{side}。", "還需核對{side}。", "Confirm the remaining endpoint  ·  {side}"),
    "incomplete": ("请补全{layer}平台边界和高度。", "請補全{layer}平台邊界和高度。",
                   "Set both edges and height  ·  {layer}"),
    "narrow": ("平台过窄，请向两侧延伸。", "平台過窄，請向兩側延伸。", "The platform is too narrow. Extend the edges."),
    "nested": ("内圈须严格位于平台两端之间。", "內圈須嚴格位於平台兩端之間。",
               "Keep both patrol points strictly inside the platform."),
    "turn": ("内圈过窄，无法安全转向。", "內圈過窄，無法安全轉向。", "The patrol interval is too short for turns."),
    "outside": ("黄点必须位于平台左右边界内。", "黃點必須位於平台左右邊界內。",
                "Include the player between the platform edges."),
    "height": ("黄点超出高度容差，请检查基准高度。", "黃點超出高度容差，請檢查基準高度。",
               "The player is outside the height band. Check the reference height."),
    "limits": ("请检查坐标及容差范围。", "請檢查座標及容差範圍。", "Check the coordinates and tolerance limits."),
    "order": ("上层应在下层上方，Y 轴向下递增。", "上層應在下層上方，Y 軸向下遞增。",
              "The upper platform needs a smaller Y value than the lower one."),
    "no_rope": ("请标出连接绳索。", "請標出連接繩索。", "Mark the connecting rope."),
    "rope_margin": ("绳索须在两层外圈内，距两端至少 {n} px。", "繩索須在兩層外圈內，距兩端至少 {n} px。",
                    "Keep the rope at least {n} px inside both platforms."),
    "overlap": ("两层高度容差带不能相接或重叠。", "兩層高度容差帶不能相接或重疊。",
                "Leave a gap between the two height bands."),
    "start": ("角色须在其中一层或连接绳上，请核对高度和范围。",
              "角色須在其中一層或連接繩上，請核對高度和範圍。",
              "Place the player on either platform or the connecting rope."),
    "check": ("保存前请核对平台缺口和转向余量。", "儲存前請核對平台缺口和轉向餘裕。",
              "Check for gaps and turning space before saving."),
    "image": ("无法读取标定画面。", "無法讀取標定畫面。", "Could not load the calibration image."),
}


def _tr(key, **fields):
    return _TEXT[key][{"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)].format(**fields)


def _decode(url, width, height):
    if not isinstance(url, str):
        raise ValueError(_tr("image"))
    kind, _, encoded = url.partition(",")
    if kind not in ("data:image/png;base64", "data:image/jpeg;base64", "data:image/jpg;base64"):
        raise ValueError(_tr("image"))
    image = QtGui.QImage.fromData(base64.b64decode(encoded, validate=True))
    if image.isNull() or image.width() != width or image.height() != height:
        raise ValueError(_tr("image"))
    return image


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


_OUTER = ("left", "right")
_INNER = ("patrol_left", "patrol_right")
_COORDS = _OUTER + _INNER
_FIELDS = _COORDS + ("y", "tolerance", "height_tolerance")
_Point = QtCore.QPointF
_Rect = QtCore.QRectF


def _inset(layer, settings, paired):
    left, right = layer["left"], layer["right"]
    if left is None or right is None or left >= right:
        return None, None
    if not paired or "turn_margin_px" in settings:
        try:
            return default_patrol_interval(left, right, settings)
        except ValueError:
            return None, None
    # Paired annotation allows a smaller patrol interval than single-platform movement.
    width = right - left
    margin = settings["patrol_inset_px"] / settings["pixels_per_minimap_px"]
    desired = margin if width > 2 * margin else width / 4
    inset = min(desired, (width - min(_MIN_INNER_WIDTH_PX, width * .5)) / 2)
    for precision in (2, 4):
        a, b = round(left + inset, precision), round(right - inset, precision)
        if left < a < b < right:
            return a, b
    return None, None


class _Number(W.QDoubleSpinBox):
    """Blank until placed. Never coerce a missing rope or height to coordinate zero."""

    def __init__(self, maximum):
        super().__init__()
        self.setDecimals(4)
        self.setRange(-1, maximum)
        self.setSpecialValueText("—")
        self.setSingleStep(.5)
        self.setKeyboardTracking(False)
        self.setMinimumWidth(86)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
        self.setLocale(QtCore.QLocale.c())

    def textFromValue(self, value):
        return f"{value:.4f}".rstrip("0").rstrip(".")

    def show_number(self, value):
        if self.value() == (-1 if value is None else round(value, self.decimals())):
            return
        with QtCore.QSignalBlocker(self):
            self.setValue(-1 if value is None else value)

    def stepBy(self, steps):
        if self.value() < 0 and steps > 0:
            self.setValue(0.)
        elif self.value() + steps * self.singleStep() < 0:
            if self.value() >= 0:
                self.setValue(0.)
        else:
            super().stepBy(steps)


class _Surface(W.QWidget):
    """One view of the route. Both views share map coordinates and independent zoom."""

    def __init__(self, editor, image, frame=False):
        super().__init__()
        self.editor = editor
        self.image = image
        self.frame = frame
        self.zoom = 1.
        self.pan = _Point()
        self.drag = None
        self.setMinimumSize(230, 155)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def _bounds(self):
        w, h = self.image.width(), self.image.height()
        scale = min((self.width() - 30) / w, (self.height() - 36) / h) * self.zoom
        dx, dy = (self.width() - w * scale) / 2, (self.height() - h * scale) / 2
        self.pan.setX(max(min(dx, 0), min(max(-dx, 0), self.pan.x())))
        self.pan.setY(max(min(dy, 0), min(max(-dy, 0), self.pan.y())))
        return _Rect(dx + self.pan.x(), dy + self.pan.y(), w * scale, h * scale)

    def _transform(self):
        target = self._bounds()
        scale = target.width() / self.image.width()
        trans = QtGui.QTransform.fromTranslate(target.x(), target.y()).scale(scale, scale)
        if self.frame:
            e = self.editor
            ratio = e.settings["pixels_per_minimap_px"]
            trans.translate(e.plate["x"], e.plate["y"] - e.settings["plate_offset"])
            trans.scale(ratio, ratio)
            trans.translate(-e.player["x"], -e.player["y"])
        return trans

    def zoom_by(self, factor, at=None):
        if self.drag:
            return
        point = at if at is not None else _Rect(self.rect()).center()
        delta = point - self._bounds().center()
        before = self.zoom
        self.zoom = max(1., min(32., self.zoom * factor))
        self.pan = self.pan - delta * (self.zoom / before - 1) if self.zoom > 1 else _Point()
        self.update()

    def focus_viewport(self):
        viewport = _Rect(*self.editor.model["viewport"])
        self.zoom_by(0)
        framed = self._transform().mapRect(viewport)
        if framed.isEmpty():
            return
        factor = min((self.width() - 36) / framed.width(), (self.height() - 36) / framed.height())
        self.zoom_by(factor)
        self.pan += _Rect(self.rect()).center() - self._transform().map(viewport.center())
        self.update()

    def wheelEvent(self, event):
        self.zoom_by(1.25 if event.angleDelta().y() > 0 else .8, event.position())
        event.accept()

    def _coord(self, pos):
        point = self._transform().inverted()[0].map(pos)
        step = 2 if self.editor.snap.isChecked() else 100
        x, y = (math.floor(v * step + .5) / step for v in (point.x(), point.y()))
        return max(0., min(x, self.editor.width_px)), max(0., min(y, self.editor.height_px))

    def _handles(self, transform):
        for name, layer in self.editor.layers.items():
            if layer["y"] is None:
                continue
            for field in _COORDS:
                if layer[field] is not None:
                    pos = transform.map(_Point(layer[field], layer["y"]))
                    shift = -12 if field in _OUTER else 12
                    yield name, field, pos, pos + _Point(0, shift)

    def _hit(self, pos):
        t = self._transform()
        hits = []
        for name, field, center, marker in self._handles(t):
            distance = min((pos - marker).manhattanLength(), (pos - center).manhattanLength() + 3)
            if distance <= 13:
                hits.append((distance, name, field))
        if hits:
            return min(hits)[1:]
        e = self.editor
        if e.rope is not None and abs(pos.x() - t.map(_Point(e.rope, 0)).x()) <= 7:
            return e.active, "rope_x"
        if e.paired:
            for name, layer in e.layers.items():
                if None not in (layer["y"], layer["left"], layer["right"]):
                    a, b = (t.map(_Point(layer[k], layer["y"])) for k in _OUTER)
                    if a.x() <= pos.x() <= b.x() and abs(pos.y() - a.y()) <= 7:
                        return name, "y"
        return None

    def mousePressEvent(self, event):
        pos, e = event.position(), self.editor
        if self.drag or e.busy:
            return
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.drag = ("pan", pos, self.pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        # Grabbing a draft marker selects just that endpoint, even on first use.
        if not e.paired and e.tool == "outer":
            for _, field, _, marker in self._handles(self._transform()):
                if (pos - marker).manhattanLength() <= 8:
                    self.drag = ("handle", field, pos)
                    e.set_tool("adjust")
                    return
        if e.tool != "adjust" and not self._bounds().contains(pos):
            return
        x, y = self._coord(pos)
        if e.tool == "adjust":
            hit = self._hit(pos)
            if not hit:
                self.drag = ("pan", pos, self.pan)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return
            e.set_layer(hit[0])
            self.drag = ("handle", hit[1], pos)
        elif e.tool in ("outer", "inner"):
            layer = e.layers[e.active]
            if e.tool == "inner" and any(layer[k] is None for k in ("left", "right", "y")):
                e.set_tool("outer")
                return
            self.drag = (e.tool, (x, y if e.paired and e.tool == "outer" else layer["y"]), x)
        else:
            target = "rope_x" if e.tool == "rope" else e.tool
            self.drag = ("pick", target, pos)
            e.change(target, x)
        e.sync()

    def mouseMoveEvent(self, event):
        pos = event.position()
        x, y = self._coord(pos)
        self.editor.coords.setText(f"X {_fmt(x)}   Y {_fmt(y)}")
        if self.drag is not None:
            self._move(pos)
        elif self.editor.tool == "adjust":
            hit = self._hit(pos)
            cursor = Qt.CursorShape.OpenHandCursor
            if hit:
                cursor = Qt.CursorShape.SizeVerCursor if hit[1] == "y" else Qt.CursorShape.SizeHorCursor
            self.setCursor(cursor)

    def _move(self, pos):
        action, start, previous = self.drag
        if action == "pan":
            self.pan = previous + pos - start
        else:
            x, y = self._coord(pos)
            if action in ("outer", "inner"):
                self.drag = action, start, x
            elif action == "pick" or (pos - previous).manhattanLength() >= 2:
                layer = self.editor.layers[self.editor.active]
                value = y if start == "y" else x
                if action == "pick" or layer.get(start) != value:
                    self.editor.change(start, value)
        self.update()

    def mouseReleaseEvent(self, event):
        if not self.drag:
            return
        self._move(event.position())
        action, start, end = self.drag
        self.drag = None
        e = self.editor
        if action in ("outer", "inner"):
            e.draw_interval(action, min(start[0], end), max(start[0], end), start[1])
        elif action == "pick":
            e.set_tool("adjust")
        else:
            e.sync()

    def leaveEvent(self, event):
        self.editor.show_player()
        super().leaveEvent(event)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        e, t, target = self.editor, self._transform(), self._bounds()
        p.fillRect(self.rect(), QtGui.QColor(e.theme.low))
        if self.image.hasAlphaChannel():
            tile = QtGui.QPixmap(20, 20)
            tile.fill(QtGui.QColor(e.theme.panel))
            grid = QtGui.QPainter(tile)
            grid.fillRect(0, 0, 10, 10, QtGui.QColor(e.theme.line))
            grid.fillRect(10, 10, 10, 10, QtGui.QColor(e.theme.line))
            grid.end()
            p.fillRect(target, QtGui.QBrush(tile))
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, t.m11() < 1 or self.frame)
        p.drawImage(target, self.image)
        p.save()
        p.setClipRect(target)
        if e.grid.isChecked() and not self.frame and t.m11() >= 4:
            p.setPen(QtGui.QPen(QtGui.QColor(160, 164, 175, 72)))
            visible = t.inverted()[0].mapRect(_Rect(self.rect()))
            for x in range(int(visible.left()), int(visible.right()) + 1):
                p.drawLine(t.map(_Point(x, 0)), t.map(_Point(x, e.height_px)))
            for y in range(int(visible.top()), int(visible.bottom()) + 1):
                p.drawLine(t.map(_Point(0, y)), t.map(_Point(e.width_px, y)))
        if e.model.get("viewport") and not self.frame:
            viewport = t.mapRect(_Rect(*e.model["viewport"]))
            p.setPen(QtGui.QPen(Qt.GlobalColor.black, 2))
            p.drawRect(viewport)
            p.setPen(QtGui.QPen(Qt.GlobalColor.white, 1, Qt.PenStyle.DashLine))
            p.drawRect(viewport)
        if e.suggestion and e.guide.isChecked():
            path = e.proposal.get("path") or [(e.suggestion[k], e.player["y"]) for k in _OUTER]
            p.setPen(QtGui.QPen(QtGui.QColor("#b687ff"), 3, Qt.PenStyle.DashLine))
            p.drawPolyline(QtGui.QPolygonF([t.map(_Point(*pt)) for pt in path]))
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        dark = QtGui.QColor("#142a37")
        rope = QtGui.QColor("#75f5a7")
        if e.rope is not None:
            points = [t.map(_Point(e.rope, e.layers[key]["y"] if e.layers[key]["y"] is not None else limit))
                      for key, limit in (("upper", 0), ("lower", e.height_px))]
            p.setPen(QtGui.QPen(dark, 5))
            p.drawLine(*points)
            p.setPen(QtGui.QPen(rope, 3, Qt.PenStyle.DashLine))
            p.drawLine(*points)
        for name, layer in e.layers.items():
            y, l, r = layer["y"], layer["left"], layer["right"]
            if None in (l, r, y):
                continue
            color = self._color(name)
            if e.bands.isChecked() and None not in (layer["tolerance"], layer["height_tolerance"]):
                tol, height = layer["tolerance"], layer["height_tolerance"]
                band = t.mapRect(_Rect(l - tol, y - height, r - l + 2 * tol, 2 * height))
                tint = QtGui.QColor(color)
                tint.setAlpha(48)
                p.fillRect(band, tint)
                p.setPen(QtGui.QPen(color, 1, Qt.PenStyle.DotLine))
                p.drawRect(band)
            a, b = (t.map(_Point(x, y)) for x in (l, r))
            p.setPen(QtGui.QPen(dark, 5))
            p.drawLine(a, b)
            p.setPen(QtGui.QPen(color, 3 if name == e.active else 2))
            p.drawLine(a, b)
            if None not in (layer["patrol_left"], layer["patrol_right"]):
                p.setPen(QtGui.QPen(dark, 4))
                patrol = [t.map(_Point(layer[k], y)) + _Point(0, 12) for k in _INNER]
                p.drawLine(*patrol)
                p.setPen(QtGui.QPen(Qt.GlobalColor.white, 2))
                p.drawLine(*patrol)
        if self.drag and self.drag[0] in ("inner", "outer"):
            _, (start, y), end = self.drag
            p.setPen(QtGui.QPen(self._color(e.active), 4, Qt.PenStyle.DashLine))
            p.drawLine(t.map(_Point(start, y)), t.map(_Point(end, y)))
        if e.anchor.isChecked():
            dot = t.map(_Point(e.player["x"], e.player["y"]))
            p.setPen(QtGui.QPen(dark, 2))
            p.setBrush(QtGui.QColor("#ffdf36"))
            p.drawEllipse(dot, 6., 6.)
        p.restore()
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        for name, field, center, mark in self._handles(t):
            if not target.contains(center):
                continue
            p.setPen(QtGui.QPen(dark, 2))
            p.drawLine(center, mark)
            p.setBrush(self._color(name))
            if field in _OUTER:
                p.drawPolygon(QtGui.QPolygonF([mark + _Point(*xy) for xy in ((0, -7), (7, 0), (0, 7), (-7, 0))]))
            else:
                p.drawEllipse(mark, 5., 5.)

    @staticmethod
    def _color(layer):
        return QtGui.QColor("#ffad50" if layer == "lower" else "#45e1ea")


def _row(*items):
    layout = W.QHBoxLayout()
    layout.setSpacing(7)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def _label(role="", wrap=False):
    label = W.QLabel()
    label.setObjectName(role)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    return label


class RouteEditorDialog(W.QDialog):
    """Edit in canvas pixels throughout. The owner handles world offsets and storage."""

    submitted = Signal(dict)

    def __init__(self, parent, model: dict, theme=MAPLE):
        super().__init__(parent)
        self.model = model
        self.theme = theme
        self.paired = model["mode"] == "paired"
        self.settings = model["options" if self.paired else "settings"]
        self.player = model["player"]
        self.plate = model.get("plate")
        self.proposal = model.get("suggestion") or {}
        self.suggestion = self.proposal.get("bounds")
        self.initial = model.get("initial_bounds")
        self.width_px = model["minimap_width" if self.paired else "width"]
        self.height_px = model["minimap_height" if self.paired else "height"]
        self.busy = False
        self._typing = None
        self._error = ""
        self._labels = {}
        self.setObjectName("routeEditor")
        self.setFont(make_ui_font(pixel_size=13))
        self.resize(1000, 650)
        self.setMinimumSize(800, 510)
        self._build()
        self.apply_theme(theme)
        self.reset()
        self.retranslate_ui()

    def _button(self, key, action, toggle=False):
        button = W.QPushButton()
        button.setAutoDefault(False)
        button.setCheckable(toggle)
        button.clicked.connect(action)
        self._labels[button] = key
        return button

    def _check(self, key, checked=True):
        box = W.QCheckBox()
        box.setChecked(checked)
        box.clicked.connect(self.sync)
        self._labels[box] = key
        return box

    def _build(self):
        m = self.model
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(15, 12, 15, 12)
        layout.setSpacing(10)
        heading, source = _label("routeTitle"), _label("routeBadge")
        self._labels[heading] = m["mode"]
        self._labels[source] = m["map_source"]
        self.alias = _label("routeCaption")
        self.alias.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        dims = _label("routeCaption")
        dims.setText(f"{self.width_px} × {self.height_px} px")
        header = _row(heading, source, self.alias, dims)
        header.setStretch(2, 1)
        layout.addLayout(header)
        self.workspace = W.QWidget()
        body = W.QHBoxLayout(self.workspace)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        layout.addWidget(self.workspace, 1)
        stage = W.QFrame()
        stage.setObjectName("routeCard")
        body.addWidget(stage, 1)
        view = W.QVBoxLayout(stage)
        view.setSpacing(8)
        self.stack = W.QStackedWidget()
        image = _decode(m["minimap_data_url" if self.paired else "image_data_url"], self.width_px, self.height_px)
        self.canvas = _Surface(self, image)
        self.stack.addWidget(self.canvas)
        self.frame = None
        if self.paired:
            frame = _decode(m["frame_data_url"], m["frame_width"], m["frame_height"])
            self.frame = _Surface(self, frame, frame=True)
            self.stack.addWidget(self.frame)
        self.map_tab = self._button("map", lambda: self._view(0), True)
        self.frame_tab = self._button("frame", lambda: self._view(1), True)
        self.frame_tab.setVisible(self.paired)
        self.map_tab.setChecked(True)
        self.map_tab.setVisible(self.paired)
        self.coords = _label("routeCaption")
        self.coords.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        self.coords.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.focus_map = self._button("", self.canvas.focus_viewport)
        self.focus_map.setVisible(bool(m.get("viewport")))
        self.zoom_out = self._button("−", lambda: self.stack.currentWidget().zoom_by(.8))
        self.zoom_in = self._button("+", lambda: self.stack.currentWidget().zoom_by(1.25))
        self.fit = self._button("fit", lambda: self.stack.currentWidget().zoom_by(0))
        toolbar = _row(self.map_tab, self.frame_tab, self.coords, self.focus_map, self.zoom_out, self.zoom_in, self.fit)
        toolbar.setStretch(2, 1)
        view.addLayout(toolbar)
        view.addWidget(self.stack, 1)
        self.tools = {key: self._button(key, lambda _=False, k=key: self.set_tool(k), True)
                      for key in ("outer", "inner", "adjust", "rope")}
        self.tools["rope"].setVisible(self.paired)
        view.addLayout(_row(*self.tools.values(), None))
        self.hint = _label("routeHint", True)
        self.hint.setMinimumHeight(36)
        view.addWidget(self.hint)
        self.grid = self._check("grid")
        self.bands = self._check("bands")
        self.snap = self._check("snap", not self.paired)
        self.anchor = self._check("anchor")
        view.addLayout(_row(self.grid, self.bands, self.snap, self.anchor, None))
        self.instruction = _label("routeCaption", True)
        view.addWidget(self.instruction)
        self._build_panel(body)
        self.message = _label("routeMessage", True)
        self.reset_button = self._button("reset", self.reset)
        self.cancel = self._button("cancel", self.reject)
        self.save = self._button("save", self._submit)
        self.save.setObjectName("routeSave")
        self.save.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        bottom = _row(self.message, self.reset_button, self.cancel, self.save)
        bottom.setStretch(0, 1)
        layout.addLayout(bottom)

    def _build_panel(self, body):
        scroll = W.QScrollArea()
        scroll.setObjectName("routePanel")
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(308)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = W.QFrame()
        panel.setObjectName("routeCard")
        scroll.setWidget(panel)
        body.addWidget(scroll)
        right = W.QVBoxLayout(panel)
        right.setSpacing(8)
        right.setContentsMargins(11, 12, 11, 12)
        self.tabs = {}
        if self.paired:
            self.tabs = {key: self._button(key, lambda _=False, k=key: self.set_layer(k), True)
                         for key in ("upper", "lower")}
            right.addLayout(_row(*self.tabs.values()))
        self.fields = {}
        self.picks = {}
        limits = {"y": self.height_px, "tolerance": self.settings.get("max_tolerance_px", 1e6),
                  "height_tolerance": self.settings.get("max_height_tolerance_px", 1e6)}
        for key in _FIELDS + (("rope_x",) if self.paired else ()):
            box = _Number(limits.get(key, self.width_px))
            box.valueChanged.connect(lambda value, k=key: self.change(k, None if value < 0 else value))
            box.lineEdit().textEdited.connect(lambda text, k=key: self._typed(k, text))
            box.editingFinished.connect(self.sync)
            self.fields[key] = box
        self.auto = self._button("auto", self.auto_inset)
        self.review_boxes = {}
        for title, keys in (("platform", _OUTER), ("inside", _INNER)):
            label = _label("routeSection")
            self._labels[label] = title
            right.addLayout(_row(label, None, self.auto) if keys == _INNER else _row(label))
            row = W.QHBoxLayout()
            for key in keys:
                col = W.QVBoxLayout()
                caption = _label("routeCaption")
                self._labels[caption] = key
                col.addWidget(caption)
                pick = self._button("", lambda _=False, k=key: self.set_tool(k), True)
                pick.setFixedWidth(27)
                pick.setObjectName("routePick")
                self.picks[key] = pick
                col.addLayout(_row(self.fields[key], pick))
                if keys == _OUTER and not self.paired:
                    confirm = W.QCheckBox()
                    self._labels[confirm] = "review_" + key
                    confirm.clicked.connect(lambda checked, k=key: self._review(k, checked))
                    self.review_boxes[key] = confirm
                    col.addWidget(confirm)
                row.addLayout(col)
            right.addLayout(row)
        form = W.QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(7)
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for key in ("y", "tolerance", "height_tolerance") + (("rope_x",) if self.paired else ()):
            caption = _label("routeCaption")
            self._labels[caption] = key
            form.addRow(caption, self.fields[key])
        right.addLayout(form)
        self.fields["y"].setReadOnly(not self.paired)
        if not self.paired:
            self.fields["y"].setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.rebase = self._button("rebase", self._use_height, not self.paired)
        self.rebase.setVisible(self.paired or bool(self.initial and self.initial["y"] != self.player["y"]))
        right.addWidget(self.rebase)
        self.guide = self._check("preview")
        self.use = self._button("use", self._use_suggestion)
        self.guide.setVisible(bool(self.suggestion))
        self.use.setVisible(bool(self.suggestion))
        right.addLayout(_row(self.guide, None, self.use))
        self.stats = _label("routeStats", True)
        right.addWidget(self.stats)
        right.addStretch()

    def apply_theme(self, theme):
        self.theme = theme
        self.setPalette(theme.palette())
        self.focus_map.setIcon(symbol("target", theme.accent))
        for pick in self.picks.values():
            pick.setIcon(symbol("target", theme.accent))
        self.setStyleSheet(console_style(theme) + f"""
            QDialog#routeEditor {{ background: {theme.desk}; }}
            QScrollArea#routePanel {{ border: none; background: transparent; }}
            QFrame#routeCard {{ border: 1px solid {theme.line}; background: {theme.panel};
                                border-radius: {5 if theme.pixel else 10}px; }}
            QLabel#routeTitle {{ font-size: 19px; font-weight: bold; }}
            QLabel#routeCaption, QLabel#routeStats {{ color: {theme.muted}; font-size: 12px; }}
            QLabel#routeSection {{ color: {theme.accent}; font-size: 14px; font-weight: bold; }}
            QLabel#routeBadge, QLabel#routeHint {{ background: {theme.tint}; color: {theme.accent};
                                                   border-radius: 5px; padding: 4px 7px; }}
            QLabel#routeStats {{ background: {theme.low}; border-radius: 6px; padding: 7px; }}
            QPushButton#routePick {{ padding: 4px; }}
            QPushButton:checked {{ background: {theme.tint}; border-color: {theme.accent}; color: {theme.accent}; }}
            QPushButton#routeSave:enabled {{ background: {theme.solid}; color: {theme.on_solid}; font-weight: bold; }}
        """)
        if hasattr(self, "layers"):
            self.sync()

    def retranslate_ui(self):
        self.setWindowTitle(_tr(self.model["mode"]))
        for item, key in self._labels.items():
            item.setText(_tr(key) if key in _TEXT else key)
        for field, box in self.fields.items():
            box.setAccessibleName(_tr(field))
        for field, pick in self.picks.items():
            pick.setToolTip(_tr("pick", field=_tr(field)))
            pick.setAccessibleName(pick.toolTip())
        self.auto.setToolTip(_tr("auto_hint"))
        self.grid.setToolTip(_tr("grid_help"))
        scale = _fmt(self.settings["pixels_per_minimap_px"])
        self.instruction.setText(_tr("pan") + "   ·   " + _tr("fixed", n=scale))
        text = "  ·  ".join(str(self.model[k]) for k in ("alias", "character") if self.model.get(k))
        self.alias.setText(text)
        self.alias.setToolTip(text if not text.startswith("<") else "")
        for button, key in ((self.focus_map, "focus"), (self.zoom_in, "zoom_in"), (self.zoom_out, "zoom_out")):
            button.setToolTip(_tr(key))
            button.setAccessibleName(_tr(key))
        self.show_player()
        self.sync()

    def show_player(self):
        x, y = _fmt(self.player["x"]), _fmt(self.player["y"])
        self.coords.setText(f"{_tr('player')}  {x}, {y}")

    def _view(self, index):
        self.stack.setCurrentIndex(index)
        self.map_tab.setChecked(index == 0)
        self.frame_tab.setChecked(index == 1)
        self.grid.setEnabled(index == 0)
        self.focus_map.setVisible(index == 0 and bool(self.model.get("viewport")))
        self.show_player()
        self.sync()

    def _layer(self, source, height):
        values = {key: source.get(key) for key in _FIELDS}
        values["y"] = height
        values["height_tolerance"] = source.get("height_tolerance", self.settings["same_layer_y_px"])
        values["tolerance"] = source.get("tolerance", self.settings["default_tolerance_px"])
        if values["patrol_left"] is None:
            values["patrol_left"], values["patrol_right"] = _inset(values, self.settings, self.paired)
        return values

    def reset(self):
        if self.busy:
            return
        self._error = ""
        self.rope = None
        self.rebase.setChecked(False)
        if self.paired:
            previous = self.model.get("previous") or {}
            self.layers = {k: self._layer(previous.get(k, {}), previous.get(k, {}).get("y")) for k in self.tabs}
            self.active = "upper"
            self.rope = previous.get("rope_x")
            self.custom = {key: bool(previous) for key in self.layers}
        else:
            previous = self.initial or {}
            layer = self._layer(previous or self.model["draft"], previous.get("y", self.player["y"]))
            self.layers = {"same": layer}
            self.active = "same"
            self.custom = {"same": previous.get("patrol_left") is not None}
            self.review = {k: "saved" if previous else None for k in _OUTER}
        self.set_tool("adjust" if previous else "outer")

    def set_layer(self, name):
        if self.active != name and self.tool in _COORDS:
            self.tool = "adjust"
        self.active = name
        self.sync()

    def set_tool(self, key):
        self.tool = key
        self.sync()

    def _review(self, side, checked):
        self.review[side] = "manual" if checked else None
        self._error = ""
        self.sync()

    def _use_height(self):
        layer = self.layers[self.active]
        if self.paired:
            self.change("y", self.player["y"])
        else:
            layer["y"] = self.player["y"] if self.rebase.isChecked() else self.initial["y"]
            self.review = {side: None for side in _OUTER}
            self._error = ""
            self.sync()

    def _use_suggestion(self):
        self.layers["same"] = self._layer(self.suggestion, self.player["y"])
        self.custom["same"] = False
        self.review = {side: "suggestion" for side in _OUTER}
        self.rebase.setChecked(True)
        self._error = ""
        self.set_tool("adjust")

    def auto_inset(self):
        layer = self.layers[self.active]
        layer["patrol_left"], layer["patrol_right"] = _inset(layer, self.settings, self.paired)
        self.custom[self.active] = False
        self._error = ""
        self.sync()

    def _typed(self, key, text):
        # A blank field invalidates the draft immediately, including while a
        # previously reviewed spin box still owns the keyboard focus.
        try:
            value = float(text)
        except ValueError:
            value = None
        if value is not None and not 0 <= value <= self.fields[key].maximum():
            value = None
        self._typing = key
        try:
            self.change(key, value)
        finally:
            self._typing = None

    def change(self, field, value):
        if self.busy:
            return
        self._error = ""
        if field == "rope_x":
            self.rope = value
        else:
            layer = self.layers[self.active]
            layer[field] = value
            if field in _OUTER:
                if not self.paired:
                    self.review[field] = "manual" if value is not None else None
                if not self.custom[self.active]:
                    layer["patrol_left"], layer["patrol_right"] = _inset(layer, self.settings, self.paired)
            elif field in _INNER:
                self.custom[self.active] = True
        self.sync()

    def draw_interval(self, action, left, right, y):
        layer = self.layers[self.active]
        self._error = ""
        if action == "inner":
            if None in (layer["left"], layer["right"], layer["y"]):
                self._error = _tr("incomplete", layer=_tr(self.active))
            elif not layer["left"] < left < right < layer["right"]:
                self._error = _tr("nested")
            else:
                layer.update(patrol_left=left, patrol_right=right)
                self.custom[self.active] = True
                self.tool = "adjust"
        elif right - left < .5:
            self._error = _tr("narrow")
        else:
            layer.update(left=left, right=right, y=y if self.paired else layer["y"])
            layer["patrol_left"], layer["patrol_right"] = _inset(layer, self.settings, self.paired)
            self.custom[self.active] = False
            self.tool = "adjust"
            if not self.paired:
                self.review = {k: "manual" for k in _OUTER}
            elif self.active == "upper" and self.layers["lower"]["left"] is None:
                self.active, self.tool = "lower", "outer"
            elif self.rope is None:
                self.tool = "rope"
        self.sync()

    def _validation(self):
        if not self.paired:
            unreviewed = [k for k in _OUTER if not self.review[k]]
            if unreviewed:
                return _tr("review") if len(unreviewed) == 2 else _tr("one", side=_tr(unreviewed[0]))
        s = self.settings
        for name, layer in self.layers.items():
            if any(layer[k] is None for k in ("left", "right", "y")):
                return _tr("incomplete", layer=_tr(name))
            l, r, y = layer["left"], layer["right"], layer["y"]
            if l >= r or r - l < s.get("min_width_px", 0.) - 1e-9:
                return _tr("narrow")
            pl, pr = layer["patrol_left"], layer["patrol_right"]
            if pl is None or pr is None or not (l + 1e-9 < pl < pr - 1e-9 and pr < r - 1e-9):
                return _tr("nested")
            tol, ht = layer["tolerance"], layer["height_tolerance"]
            if (tol is None or ht is None or not 0 <= l < r <= self.width_px or not 0 <= y <= self.height_px
                    or not 0 <= tol <= s.get("max_tolerance_px", math.inf)
                    or not 0 <= ht <= s.get("max_height_tolerance_px", math.inf)):
                return _tr("limits")
            if not self.paired:
                if not l <= self.player["x"] <= r:
                    return _tr("outside")
                if abs(self.player["y"] - y) > ht + 1e-9:
                    return _tr("height")
            if "turn_margin_px" in s and (pr - pl < _MIN_INNER_WIDTH_PX - 1e-9
                                          or pr - pl <= 2 * s["turn_margin_px"] + 1e-9):
                return _tr("turn")
        if self.paired:
            upper, lower = self.layers["upper"], self.layers["lower"]
            if upper["y"] >= lower["y"] - 1e-9:
                return _tr("order")
            if self.rope is None or not 0 <= self.rope <= self.width_px:
                return _tr("no_rope")
            if "turn_margin_px" in s:
                margin = s["turn_margin_px"]
                if any(min(self.rope - b["left"], b["right"] - self.rope) < margin
                       for b in (upper, lower)):
                    return _tr("rope_margin", n=_fmt(margin))
                if upper["y"] + upper["height_tolerance"] >= lower["y"] - lower["height_tolerance"]:
                    return _tr("overlap")
                x, y = self.player["x"], self.player["y"]
                on_platform = any(b["left"] <= x <= b["right"] and abs(y - b["y"]) <= b["height_tolerance"]
                                  for b in (upper, lower))
                on_rope = upper["y"] < y < lower["y"] and abs(x - self.rope) <= margin
                if not (on_platform or on_rope):
                    return _tr("start")
        return ""

    def _summary(self, layer):
        parts = []
        if not self.paired and self.proposal and not self.suggestion:
            reason = self.proposal.get("reason")
            parts.append(_tr(reason if reason in ("no_support", "marker_uncertain", "too_narrow",
                                                  "ambiguous_support") else "no_guide"))
        if None not in (layer[k] for k in _COORDS):
            l, r = layer["left"], layer["right"]
            pl, pr = layer["patrol_left"], layer["patrol_right"]
            parts.append(_tr("manual", a=_fmt(r - l), b=_fmt(pr - pl)))
            if not self.paired:
                x, margin = self.player["x"], self.settings["turn_margin_px"]
                parts.append(_tr("margins", a=_fmt(x - l), b=_fmt(r - x)))
                parts.append(_tr("turns", a=_fmt(pl + margin), b=_fmt(pr - margin)))
            if layer["tolerance"] is not None:
                tol = layer["tolerance"]
                parts.append(_tr("extent", a=_fmt(l - tol), b=_fmt(r + tol)))
        self.stats.setText("\n".join(parts))
        self.stats.setVisible(bool(parts))

    def sync(self):
        layer = self.layers[self.active]
        for name, tab in self.tabs.items():
            tab.setChecked(name == self.active)
        for name, button in {**self.tools, **self.picks}.items():
            button.setChecked(name == self.tool)
        for name, check in self.review_boxes.items():
            check.setChecked(bool(self.review[name]))
            check.setEnabled(layer[name] is not None)
        for name, box in self.fields.items():
            if name != self._typing:
                box.show_number(self.rope if name == "rope_x" else layer[name])
        self._summary(layer)
        key = self.tool
        if key in _COORDS:
            hint = _tr("pick", field=_tr(key))
        else:
            if key == "outer":
                key = self.active
            elif key == "adjust" and self.paired:
                key = "pair"
            hint = _tr(key + "_hint")
        self.hint.setText(hint)
        current = self.stack.currentWidget()
        if not current.drag:
            current.setCursor(Qt.CursorShape.OpenHandCursor if self.tool == "adjust" else Qt.CursorShape.CrossCursor)
        current.update()
        invalid = self._validation()
        self.save.setEnabled(not (self.busy or invalid or current.drag))
        self.message.setText(_tr("saving") if self.busy else self._error or invalid or _tr("check"))
        tone = self.theme.danger if self._error else self.theme.warn if invalid else self.theme.good
        style = f"color: {tone}; font-size: 13px;"
        if self.message.styleSheet() != style:
            self.message.setStyleSheet(style)

    def _payload(self):
        if self.paired:
            return dict(upper=dict(self.layers["upper"]), lower=dict(self.layers["lower"]), rope_x=self.rope)
        data = dict(self.layers["same"])
        review = {key: dict(value=data[key], source=self.review[key]) for key in _OUTER}
        data["review"] = dict(review, id=self.model["review_id"], y=data["y"])
        return data

    def _submit(self):
        if self.busy or self.stack.currentWidget().drag:
            return
        # Commit a typed value before a keyboard shortcut can submit stale coordinates.
        focused = self.focusWidget()
        if isinstance(focused, _Number):
            focused.interpretText()
        if self._validation():
            self.sync()
            return
        self.busy = True
        self._lock(True)
        self.submitted.emit(self._payload())

    def _lock(self, locked):
        self.workspace.setEnabled(not locked)
        self.reset_button.setEnabled(not locked)
        self.cancel.setEnabled(not locked)
        self.sync()

    def saved(self):
        if self.busy:
            self.busy = False
            self.accept()

    def failed(self, error):
        self.busy = False
        self._error = error or _tr("failed")
        self._lock(False)

    def reject(self):
        if not self.busy:
            super().reject()
