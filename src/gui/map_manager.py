"""Browse the current client's local map archive without starting capture."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.i18n import i18n, tr
from src.gui.patrol_theme import MAPLE, console_style, symbol
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W, QTimer
from src.gui.theme import make_ui_font


_TEXT = {
    "title": ("本地地图", "本機地圖", "Local maps"),
    "collect": ("自动采集地图", "自動擷取地圖", "Collect maps automatically"),
    "scope": ("采集开关控制所有地图，单张地图的暂停设置会保留。",
              "擷取開關控制所有地圖，單張地圖的暫停設定會保留。",
              "Applies to all maps. Maps you paused individually stay paused."),
    "unsupported": ("当前客户端尚未校准", "目前用戶端尚未校準", "Client not calibrated"),
    "off": ("采集已关闭", "擷取已關閉", "Collection off"),
    "waiting": ("等待识别地图", "等待辨識地圖", "Waiting for a map"),
    "ok": ("正在采集", "正在擷取", "Collecting"),
    "paused": ("当前地图已暂停", "目前地圖已暫停", "Current map paused"),
    "uncertain": ("等待确认位置", "等待確認位置", "Waiting for a reliable position"),
    "busy": ("正在处理地图", "正在處理地圖", "Processing map"),
    "error": ("地图采集异常", "地圖擷取異常", "Map collection error"),
    "refresh": ("刷新", "重新整理", "Refresh"),
    "list": ("{client} · {n} 张", "{client} · {n} 張", "{client} · {n}"),
    "here": ("当前", "目前", "Here"),
    "stopped": ("已暂停", "已暫停", "Paused"),
    "naming": ("正在识别地图名…", "正在辨識地圖名…", "Reading map name…"),
    "untitled": ("未识别到地图名", "未辨識到地圖名", "Name unavailable"),
    "alias": ("别名（选填）", "別名（選填）", "Optional alias"),
    "alias_tip": ("最多 40 字。清空并保存即可恢复小地图上的名称。",
                  "最多 40 字。清空並儲存即可恢復小地圖上的名稱。",
                  "Up to 40 characters. Clear and save to restore the minimap name."),
    "save": ("保存别名", "儲存別名", "Save alias"),
    "empty": ("暂无地图。开启自动采集并获取游戏画面后，识别到的地图会显示在这里。",
              "暫無地圖。開啟自動擷取並取得遊戲畫面後，辨識到的地圖會顯示在這裡。",
              "No maps yet. Turn on automatic collection and capture game frames to see recognized maps here."),
    "pending": ("等待这张地图的下一帧有效画面", "等待這張地圖的下一幀有效畫面",
                "Waiting for a usable frame of this map"),
    "held": ("已保留上一版。恢复采集后，将从下一帧有效画面开始重建。",
             "已保留上一版。恢復擷取後，將從下一幀有效畫面開始重建。",
             "Previous version saved. Resume collection to rebuild from the next usable frame."),
    "player": ("当前位置", "目前位置", "Position"),
    "window": ("当前视窗", "目前視窗", "Viewport"),
    "fit": ("适应窗口", "符合視窗", "Fit"),
    "larger": ("放大", "放大", "Zoom in"),
    "smaller": ("缩小", "縮小", "Zoom out"),
    "legend": ("方格表示未观测区域，放大后可拖动。", "方格表示未觀測區域，放大後可拖曳。",
               "The checkerboard marks unseen areas. Zoom in and drag to pan."),
    "coverage": ("已观测画布的 {pct:.1%}", "已觀測畫布的 {pct:.1%}", "{pct:.1%} of canvas observed"),
    "coverage_tip": ("仅统计当前画布内的已观测像素，不代表全图探索进度。",
                     "僅統計目前畫布內的已觀測像素，不代表全圖探索進度。",
                     "The fraction of the current canvas observed, not progress across the entire map."),
    "export": ("导出透明 PNG", "匯出透明 PNG", "Export PNG"),
    "raw": ("保留未观测区域的透明度，不含位置和视窗标记。",
            "保留未觀測區域的透明度，不含位置和視窗標記。",
            "Keep unseen areas transparent and omit position and viewport markers."),
    "saved": ("已导出透明 PNG", "已匯出透明 PNG", "Transparent PNG exported"),
    "pause": ("暂停此图", "暫停此圖", "Pause map"),
    "resume": ("恢复此图采集", "恢復此圖擷取", "Resume map"),
    "rebuild": ("重建此图", "重建此圖", "Rebuild map"),
    "restore": ("撤销重建", "復原重建", "Undo rebuild"),
    "ask_pause": ("暂停地图 {id} 的采集？已拼接的地形会保留。",
                  "暫停地圖 {id} 的擷取？已拼接的地形會保留。",
                  "Pause collection for {id}? Existing terrain will be kept."),
    "ask_rebuild": ("重建地图 {id}？仅保留上一版。开启采集并解除本图暂停后，从下一帧有效画面开始重建。",
                    "重建地圖 {id}？僅保留上一版。開啟擷取並解除本圖暫停後，從下一幀有效畫面開始重建。",
                    "Rebuild {id}? Only the previous version will be kept. "
                    "Rebuilding starts on the next usable frame when collection is enabled for this map."),
    "ask_restore": ("恢复地图 {id} 的上一版？当前重建进度会被替换。",
                    "還原地圖 {id} 的上一版？目前重建進度會被取代。",
                    "Restore the previous version of {id}? This replaces the rebuilt map."),
    "ask_discard": ("还有未保存的地图别名。放弃修改并关闭？", "還有未儲存的地圖別名。放棄修改並關閉？",
                    "Discard unsaved map aliases and close?"),
    "discard": ("放弃修改", "放棄修改", "Discard changes"),
    "cancel": ("取消", "取消", "Cancel"),
    "close": ("关闭", "關閉", "Close"),
    "failure": ("无法读取本地地图，请刷新重试。", "無法讀取本機地圖，請重新整理後再試。",
                "Could not read local maps. Try refreshing."),
    "write_failed": ("地图设置未保存，请检查后重试。", "地圖設定未儲存，請檢查後再試。",
                     "Could not save map changes. Check the settings and try again."),
    "export_failed": ("导出失败，请检查文件路径及写入权限。", "匯出失敗，請檢查檔案路徑和寫入權限。",
                      "Could not export. Check the destination and write permissions."),
    "exists": ("同名 PNG 已存在。请另选文件名，或直接选择原文件确认覆盖。",
               "同名 PNG 已存在。請另選檔案名稱，或直接選擇原檔確認覆寫。",
               "A PNG with this name already exists. Rename it or select the existing file to replace it."),
}


def _text(key, **fields):
    index = {"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)
    return _TEXT[key][index].format(**fields)


def _map_title(row):
    return row.get("auto_name") or _text("naming" if row.get("naming") else "untitled")


def _image(array, channels):
    """Own the pixels after the service releases its snapshot."""
    if (not isinstance(array, np.ndarray) or array.dtype != np.uint8 or array.ndim != 3
            or array.shape[2] != channels or not array.size):
        return QtGui.QImage()
    data = np.ascontiguousarray(array)
    fmt = QtGui.QImage.Format
    if channels == 3:
        kind = fmt.Format_BGR888
    else:
        # BGRA bytes are native ARGB32 on all supported little-endian targets.
        kind = fmt.Format_ARGB32
    return QtGui.QImage(data.data, data.shape[1], data.shape[0], data.strides[0], kind).copy()


class _Terrain(W.QWidget):
    """Keep map pixels separate from the grid and world-coordinate overlays."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 160)
        self.theme = MAPLE
        self.image = QtGui.QImage()
        self.viewport_rect = self.player = None
        self.show_player = self.show_window = True
        self.empty_key = "empty"
        self.origin = QtCore.QPointF()
        self.viewport_size = QtCore.QSizeF()
        self.zoom = 1.
        self.pan = QtCore.QPointF()
        self._drag = None

    def set_map(self, preview, reset):
        self.image = _image(preview.get("image"), 4)
        self.origin = QtCore.QPointF(*preview.get("origin", (0, 0)))
        self.viewport_size = QtCore.QSizeF(*preview.get("size", (0, 0)))
        if reset or self.image.isNull():
            self.zoom_by(0)
        self.update()

    def set_location(self, player=None, offset=None):
        self.player = player
        self.viewport_rect = (QtCore.QRectF(QtCore.QPointF(*offset) - self.origin, self.viewport_size)
                              if offset is not None else None)
        self.update()

    def zoom_by(self, factor):
        old = self.zoom
        self._drag = None
        self.zoom = max(1., min(old * factor, 16.))
        self.pan = self.pan * (self.zoom / old) if self.zoom > 1 else QtCore.QPointF()
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.zoom > 1:
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            self.pan += event.position() - self._drag
            self._drag = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(self.theme.low))
        if self.image.isNull():
            painter.setPen(QtGui.QColor(self.theme.muted))
            painter.drawText(self.rect().adjusted(30, 10, -30, -10),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, _text(self.empty_key))
            return
        w, h = self.image.width(), self.image.height()
        scale = min((self.width() - 24) / w, (self.height() - 24) / h) * self.zoom
        dx, dy = (self.width() - scale * w) / 2, (self.height() - scale * h) / 2
        self.pan.setX(max(min(dx, 0), min(max(-dx, 0), self.pan.x())))
        self.pan.setY(max(min(dy, 0), min(max(-dy, 0), self.pan.y())))
        target = QtCore.QRectF(dx + self.pan.x(), dy + self.pan.y(), scale * w, scale * h)
        tile = QtGui.QPixmap(20, 20)
        tile.fill(QtGui.QColor(self.theme.panel))
        pattern = QtGui.QPainter(tile)
        pattern.fillRect(0, 0, 10, 10, QtGui.QColor(self.theme.line))
        pattern.fillRect(10, 10, 10, 10, QtGui.QColor(self.theme.line))
        pattern.end()
        painter.fillRect(target, QtGui.QBrush(tile))
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, scale < 1)
        painter.drawImage(target, self.image)
        painter.setClipRect(target)
        transform = QtGui.QTransform.fromTranslate(target.x(), target.y()).scale(scale, scale)
        if self.show_window and self.viewport_rect is not None:
            area = transform.mapRect(self.viewport_rect)
            painter.setPen(QtGui.QPen(Qt.GlobalColor.black, 3))
            painter.drawRect(area)
            painter.setPen(QtGui.QPen(Qt.GlobalColor.white, 2, Qt.PenStyle.DashLine))
            painter.drawRect(area)
        if self.show_player and self.player is not None:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(QtGui.QPen(Qt.GlobalColor.black, 2))
            painter.setBrush(QtGui.QColor("#ffdf3b"))
            painter.drawEllipse(transform.map(QtCore.QPointF(*self.player) - self.origin), 6., 6.)


def _label(name):
    label = W.QLabel()
    label.setObjectName(name)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


def _row(*widgets):
    layout = W.QHBoxLayout()
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


class MapManagerDialog(W.QDialog):
    """One modeless, client-scoped archive browser owned by the console."""

    def __init__(self, parent, service, theme=MAPLE):
        super().__init__(parent)
        self.service = service
        self.setObjectName("mapManager")
        self.setFont(make_ui_font(pixel_size=13))
        self.resize(940, 606)
        self.setMinimumSize(800, 490)
        self._rows = {}
        self._status = {}
        self._signature = self._version = None
        self._name_revision = -1
        self._selected = ""
        self._drafts = {}
        self._pending = None
        self._preview_position = self._preview_offset = None
        self._texts = {}
        self._notice = ""
        self._timer = QTimer(self)
        self._timer.setInterval(2200)
        self._timer.timeout.connect(self._tick)
        self._build()
        self.apply_theme(theme)
        self.retranslate_ui()

    def _button(self, key, callback):
        button = W.QPushButton()
        button.setAutoDefault(False)
        button.clicked.connect(callback)
        self._texts[button] = key
        return button

    def _build(self):
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)
        heading = _label("mapHeading")
        self.auto_collect = W.QCheckBox()
        self.auto_collect.clicked.connect(self._set_enabled)
        self.status = _label("mapStatus")
        self.reload = self._button("refresh", self.refresh)
        layout.addLayout(_row(heading, self.status, None, self.auto_collect, self.reload))

        body = W.QHBoxLayout()
        body.setSpacing(12)
        layout.addLayout(body, 1)
        left = W.QFrame()
        left.setObjectName("mapPanel")
        left.setFixedWidth(248)
        sidebar = W.QVBoxLayout(left)
        sidebar.setContentsMargins(8, 10, 8, 8)
        self.count = _label("mapCount")
        sidebar.addWidget(self.count)
        self.maps = W.QListWidget()
        self.maps.setIconSize(QtCore.QSize(74, 42))
        self.maps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.maps.setVerticalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.maps.currentItemChanged.connect(self._select)
        sidebar.addWidget(self.maps)
        body.addWidget(left)

        panel = W.QFrame()
        panel.setObjectName("mapPanel")
        right = W.QVBoxLayout(panel)
        right.setSpacing(10)
        right.setContentsMargins(12, 12, 12, 12)
        body.addWidget(panel, 1)
        self.map_name = _label("mapName")
        self.map_name.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        self.map_name.setWordWrap(True)
        self.map_name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.short_id = _label("mapId")
        self.short_id.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.alias = W.QLineEdit()
        self.alias.setMaxLength(40)
        self.alias.textEdited.connect(self._edit)
        self.alias.returnPressed.connect(self._save)
        self.save = self._button("save", self._save)
        sidebar.addLayout(_row(self.alias, self.save))
        header = _row(self.map_name, self.short_id)
        header.setStretch(0, 1)
        right.addLayout(header)

        self.canvas = _Terrain()
        right.addWidget(self.canvas, 1)
        self.position, self.viewport = W.QCheckBox(), W.QCheckBox()
        for box in (self.position, self.viewport):
            box.setChecked(True)
            box.toggled.connect(self._overlays)
        self.zoom_out = self._button("−", lambda: self.canvas.zoom_by(0.5))
        self.zoom_in = self._button("+", lambda: self.canvas.zoom_by(2))
        self.fit = self._button("fit", lambda: self.canvas.zoom_by(0))
        right.addLayout(_row(self.position, self.viewport, None, self.zoom_out, self.zoom_in, self.fit))
        self.stats = _label("mapStats")
        self.modified = _label("mapModified")
        right.addLayout(_row(self.stats, None, self.modified))
        self.pause = self._button("pause", self._pause)
        self.rebuild = self._button("rebuild", lambda: self._ask("rebuild"))
        self.restore = self._button("restore", lambda: self._ask("restore"))
        self.export = self._button("export", self._export)
        right.addLayout(_row(self.pause, self.rebuild, self.restore, None, self.export))

        self.footer = W.QWidget()
        self.note = _label("mapNote")
        self.note.setWordWrap(True)
        close = self._button("close", self.reject)
        actions = _row(self.note, close)
        actions.setStretch(0, 1)
        actions.setContentsMargins(0, 0, 0, 0)
        self.footer.setLayout(actions)
        layout.addWidget(self.footer)
        self.confirmation = W.QFrame()
        self.confirmation.setObjectName("mapConfirm")
        self.prompt = _label("mapPrompt")
        self.prompt.setWordWrap(True)
        self.cancel = self._button("cancel", self._cancel)
        self.confirm = W.QPushButton()
        self.confirm.setAutoDefault(False)
        self.confirm.clicked.connect(self._commit)
        controls = _row(self.prompt, self.cancel, self.confirm)
        controls.setStretch(0, 1)
        self.confirmation.setLayout(controls)
        self.confirmation.hide()
        layout.addWidget(self.confirmation)
        self._texts.update({heading: "title", self.auto_collect: "collect",
                            self.position: "player", self.viewport: "window"})

    def apply_theme(self, theme):
        self.setPalette(theme.palette())
        self.canvas.theme = theme
        self.canvas.update()
        self.export.setIcon(symbol("layers", theme.accent))
        self.reload.setIcon(symbol("history", theme.accent))
        self.setStyleSheet(console_style(theme) + f"""
            QDialog#mapManager {{ background: {theme.desk}; }}
            QFrame#mapPanel {{ background: {theme.panel}; border: 1px solid {theme.line};
                               border-radius: {5 if theme.pixel else 11}px; }}
            QLabel#mapHeading {{ font-size: 19px; font-weight: bold; padding-right: 8px; }}
            QLabel#mapName {{ font-size: 16px; font-weight: bold; }}
            QLabel#mapCount {{ color: {theme.accent}; font-weight: bold; padding: 3px; }}
            QLabel#mapId, QLabel#mapStats, QLabel#mapModified, QLabel#mapNote {{ color: {theme.muted}; font-size: 12px; }}
            QLabel#mapStatus {{ color: {theme.accent}; background: {theme.tint}; padding: 4px 8px;
                                border-radius: 5px; font-size: 12px; }}
            QListWidget {{ background: {theme.panel}; color: {theme.text}; border: none; font-size: 13px; }}
            QListWidget::item {{ padding: 3px; margin-bottom: 3px; border-radius: 5px; }}
            QListWidget::item:hover {{ background: {theme.low}; }}
            QListWidget::item:selected {{ background: {theme.tint}; color: {theme.accent}; }}
            QFrame#mapConfirm {{ background: {theme.warn_bg}; border-radius: 6px; }}
            QLabel#mapPrompt {{ color: {theme.warn}; }}
        """)

    def retranslate_ui(self):
        self.setWindowTitle(_text("title"))
        for widget, key in self._texts.items():
            widget.setText(key if key in ("+", "−") else _text(key))
        self.alias.setPlaceholderText(_text("alias"))
        self.alias.setAccessibleName(_text("alias"))
        self.alias.setToolTip(_text("alias_tip"))
        for control, key in ((self.stats, "coverage_tip"), (self.auto_collect, "scope"),
                             (self.export, "raw"), (self.zoom_in, "larger"), (self.zoom_out, "smaller")):
            control.setToolTip(_text(key))
        self._signature = None
        self._sync_list()
        self._describe()
        self.canvas.update()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self):
        if not self._pending and not self.isMinimized():
            self._read(force=False)

    def refresh(self):
        self._notice = ""
        self._signature = None
        self._read(force=True)

    def _read(self, force):
        try:
            enabled = bool(self.service.enabled)
            status = self.service.status()
            # Position and viewport can move without a new pixel being written.
            # A cheap in-memory status poll suffices on idle or unchanged revisions.
            same = all(status.get(k) == self._status.get(k) for k in ("reason", "map_id", "revision"))
            idle = not enabled or status.get("reason") in {"waiting", "paused", "off"}
            # Capture can be off while the archive is still naming earlier entries.
            name_revision = getattr(self.service, "name_revision", 0)
            if (not force and same and self._name_revision == name_revision
                    and enabled == self.auto_collect.isChecked()
                    and (idle or "revision" in status) and self._notice != "failure"):
                if status != self._status:
                    self._status = status
                    self._locate()
                return
            rows = {row["map_id"]: row for row in self.service.maps()}
        except (OSError, ValueError):
            self._notice = "failure"
            self._status = {"reason": "error"}
            self.canvas.set_location()
            self._describe()
            return
        self.auto_collect.setChecked(enabled)
        self.auto_collect.setEnabled(getattr(self.service, "available", True))
        self._status = status
        self._rows = rows
        self._name_revision = name_revision
        if self._notice == "failure":
            self._notice = ""
        if self._selected not in rows:
            current = status.get("map_id")
            self._selected = current if current in rows else next(iter(rows), "")
            self._cancel()
        self._sync_list()
        self._load_preview(force)

    def _sync_list(self):
        here = self._status.get("map_id")
        signature = tuple((key, row.get("alias"), row.get("auto_name"), row.get("naming"),
                           row.get("paused"), key == here)
                          for key, row in self._rows.items())
        if self._signature == signature:
            return
        self._signature = signature
        scroll = self.maps.verticalScrollBar()
        position = scroll.value()
        with QtCore.QSignalBlocker(self.maps):
            self.maps.clear()
            for key, row in self._rows.items():
                full = _map_title(row)
                region, _, location = full.rpartition(" · ")
                alias = row.get("alias")
                title = alias or location
                subtitle = region
                if alias and row.get("auto_name") and alias.casefold() != location.casefold():
                    subtitle = location
                flags = [subtitle or key[:8]]
                if key == here:
                    flags.append(_text("here"))
                if row.get("paused"):
                    flags.append(_text("stopped"))
                item = W.QListWidgetItem(title + "\n" + " · ".join(flags))
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setToolTip(full + "\n" + key)
                item.setSizeHint(QtCore.QSize(190, 56))
                if not row.get("auto_name"):
                    image = _image(row.get("title"), 3)
                    if not image.isNull():
                        item.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))
                self.maps.addItem(item)
                if key == self._selected:
                    self.maps.setCurrentItem(item)
            scroll.setValue(position)

    def _select(self, item, previous):
        if item is not None:
            self._selected = item.data(Qt.ItemDataRole.UserRole)
            self._notice = ""
            self._cancel()
            self._load_preview(force=True)

    def _load_preview(self, force):
        key = self._selected
        row = self._rows.get(key, {})
        active = self._status.get("map_id") == key and self._status.get("reason") == "ok"
        revision = self._status.get("revision") if active else None
        version = key, row.get("updated_at"), row.get("width"), row.get("height"), active, revision
        if force or version != self._version:
            try:
                preview = (self.service.preview(key) if key else None) or {}
                changed = not self._version or key != self._version[0]
                self.canvas.set_map(preview, changed)
                self._preview_position = preview.get("world_xy")
                self._preview_offset = preview.get("offset")
                self._version = version
            except (OSError, ValueError):
                self._notice = "failure"
                self._version = self._preview_position = self._preview_offset = None
                self.canvas.set_map({}, True)
        self._locate()
        self._describe()

    def _locate(self):
        key = self._selected
        # The archive can change between status() and preview(). MapSurvey
        # withholds both overlays if the returned pixels have a newer revision.
        matched = ("revision" not in self._status or self._preview_position is not None
                   or self._preview_offset is not None)
        if (key and self._status.get("map_id") == key and self._status.get("reason") == "ok"
                and not self._rows[key].get("paused") and self.auto_collect.isChecked()
                and matched and not self.canvas.image.isNull()):
            self.canvas.set_location(self._status.get("world_xy", self._preview_position),
                                     self._status.get("offset", self._preview_offset))
        else:
            self.canvas.set_location()

    def _describe(self):
        key = self._selected
        row = self._rows.get(key, {})
        reason = self._status.get("reason", "waiting")
        if not self.auto_collect.isEnabled():
            reason = "unsupported"
        elif not self.auto_collect.isChecked():
            reason = "off"
        self.status.setText(_text(reason))
        client = getattr(self.service, "client", "")
        client_name = tr("patrol_ui.client_cn") if client == "classic_cn" else client.upper() or _text("title")
        self.count.setText(_text("list", client=client_name, n=len(self._rows)))
        name = _map_title(row) if key else ""
        self.map_name.setText(name)
        self.map_name.setToolTip(name)
        self.short_id.setText(key[:8])
        self.short_id.setToolTip(key)
        self.alias.setEnabled(bool(key))
        value = self._drafts.get(key, row.get("alias") or "")
        if value != self.alias.text():
            self.alias.setText(value)
        self.save.setEnabled(key in self._drafts)
        self.pause.setText(_text("resume" if row.get("paused") else "pause"))
        self.restore.setVisible(bool(row.get("can_restore")))
        for button in (self.pause, self.restore):
            button.setEnabled(bool(key) and not self._pending)
        self.rebuild.setEnabled(bool(row.get("width")) and not self._pending)
        if self._notice == "failure":
            self.canvas.empty_key = "failure"
        elif reason == "unsupported":
            self.canvas.empty_key = "unsupported"
        elif row.get("can_restore") and (row.get("paused") or not self.auto_collect.isChecked()):
            self.canvas.empty_key = "held"
        else:
            self.canvas.empty_key = "pending" if key else "empty"
        for widget in (self.export, self.zoom_in, self.zoom_out, self.fit, self.position, self.viewport):
            widget.setEnabled(not self.canvas.image.isNull())
        self.stats.setText(f"{row['width']} × {row['height']} px  ·  " + _text("coverage", pct=row["coverage"])
                           if row.get("width") and row.get("height") and row.get("coverage") is not None else "")
        stamp = row.get("updated_at")
        self.modified.setText(QtCore.QDateTime.fromSecsSinceEpoch(int(stamp)).toString("yyyy-MM-dd HH:mm")
                              if stamp else "")
        self.note.setText(_text(self._notice or "legend"))
        if self._pending:
            action, target = self._pending
            self.prompt.setText(_text("ask_" + action, id=target[:8]))
            self.confirm.setText(_text(action))

    def _overlays(self):
        self.canvas.show_player = self.position.isChecked()
        self.canvas.show_window = self.viewport.isChecked()
        self.canvas.update()

    def _edit(self, value):
        key = self._selected
        if value == (self._rows[key].get("alias") or ""):
            self._drafts.pop(key, None)
        else:
            self._drafts[key] = value
        self.save.setEnabled(key in self._drafts)

    def _save(self):
        key = self._selected
        if key in self._drafts:
            self._write(self.service.set_alias, key, self._drafts[key].strip(), saved_alias=True)

    def _set_enabled(self, value):
        self._write(self.service.set_enabled, value)

    def _pause(self):
        if self._rows[self._selected].get("paused"):
            self._write(self.service.set_paused, self._selected, False)
        else:
            self._ask("pause")

    def _write(self, operation, *args, saved_alias=False):
        try:
            operation(*args)
            if saved_alias:
                self._drafts.pop(self._selected, None)
            self.refresh()
        except (ValueError, OSError):
            self._notice = "write_failed"
            self._read(force=True)

    def _ask(self, action):
        self._pending = (action, self._selected)
        self._describe()
        self.footer.hide()
        self.confirmation.show()
        self.cancel.setFocus()

    def _cancel(self):
        self._pending = None
        self.confirmation.hide()
        self.footer.show()
        self._describe()

    def _commit(self):
        if not self._pending:
            return
        action, key = self._pending
        self._cancel()
        if action == "discard":
            self._drafts.clear()
            super().reject()
        elif key == self._selected and key in self._rows:
            if action == "pause":
                self._write(self.service.set_paused, key, True)
            elif action == "rebuild":
                self._write(self.service.rebuild, key)
            elif action == "restore":
                self._write(self.service.restore, key)

    def reject(self):
        if self._pending:
            self._cancel()
        elif self._drafts:
            self._ask("discard")
        else:
            super().reject()

    def _export(self):
        image = self.canvas.image
        path, _ = W.QFileDialog.getSaveFileName(self, _text("export"), f"map-{self._selected[:8]}.png", "PNG (*.png)")
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".png":
            destination = Path(path + ".png")
            # The native save dialog did not ask before replacing this other path.
            if destination.exists():
                self._notice = "exists"
                self._describe()
                return
        output = QtCore.QSaveFile(str(destination))
        if (output.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
                and image.save(output, "PNG") and output.commit()):
            self._notice = "saved"
        else:
            self._notice = "export_failed"
        self._describe()
