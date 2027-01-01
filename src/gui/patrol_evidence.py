"""Evidence drawn on the view only. Geometry always comes from the same capture."""
from __future__ import annotations

from src.core.i18n import i18n, tr
from src.gui.qt_compat import QtCore, QtGui, QtWidgets as W, Qt, Signal
from src.gui.theme import make_ui_font
from src.replay.incidents_archive import MAX_DIM, project, valid_id
from src.telemetry.schema import number


LAYERS = ("player", "monsters", "combat", "terrain", "patrol", "reason")
_COLORS = dict(player="#4be4ff", monsters="#ffc45a", combat="#ff6586", terrain="#63efab",
               patrol="#cbb2ff", reason="#f8ffff")
_TEXT = {
    "layer_player": ("角色", "角色", "Player"),
    "layer_monsters": ("怪物", "怪物", "Monsters"),
    "layer_combat": ("战斗", "戰鬥", "Combat"),
    "layer_terrain": ("地形", "地形", "Terrain"),
    "layer_patrol": ("巡航", "巡航", "Patrol"),
    "layer_reason": ("原因", "原因", "Reason"),
    "layer_menu": ("选择识别图层", "選擇辨識圖層", "Choose evidence layers"),
    "layer_all": ("全部显示", "全部顯示", "Show all"),
    "layer_none": ("未选择图层", "尚未選擇圖層", "No layers selected"),
    "layer_live": ("单击开关识别图层，右键选择图层。", "按一下切換辨識圖層，右鍵選擇圖層。",
                   "Click to toggle evidence. Right-click to choose layers."),
    "layer_no_data": ("所选图层在此帧没有数据", "選取的圖層在此幀沒有資料", "No evidence for the selected layers on this frame"),
    "layer_bad_size": ("原始尺寸不符，已隐藏图层", "原始尺寸不符，已隱藏圖層", "Frame size mismatch. Layers hidden."),
    "layer_bad_frame": ("已忽略与本帧不符的记录", "已忽略與本幀不符的紀錄", "Ignored mismatched frame data"),
    "help_player": ("定位与已知朝向", "定位與已知朝向", "Position and observed facing"),
    "help_monsters": ("本帧检测框", "本幀偵測框", "Detections on this frame"),
    "help_combat": ("目标、计划方向与参考射程", "目標、計畫方向與參考射程", "Target, planned direction and nominal reach"),
    "help_terrain": ("支撑范围与落脚点", "支撐範圍與落腳點", "Support span and contact point"),
    "help_patrol": ("已记录的阶段、小地图坐标与移动意向", "已記錄的階段、小地圖座標與移動意向",
                    "Recorded phase, minimap coordinates and movement intent"),
    "help_reason": ("决策与等待原因", "決策與等待原因", "Decision and reason for waiting"),
    "minimap": ("小地图", "小地圖", "Minimap"),
    "phase_combat": ("战斗阶段", "戰鬥階段", "Combat phase"),
    "phase_observe": ("观察阶段", "觀察階段", "Observing"),
    "phase_explore": ("探索", "探索", "Exploring"),
    "phase_ledge": ("平台边缘", "平台邊緣", "Ledge"),
    "phase_stationary": ("原地", "原地", "Stationary"),
    "phase_return": ("返回", "返回", "Returning"),
    "phase_patrol": ("巡航", "巡航", "Patrolling"),
    "phase_reset": ("重置", "重設", "Reset"),
    "phase_drop": ("下跳", "下跳", "Dropping"),
    "phase_switch": ("换层", "換層", "Changing floors"),
    "phase_depart": ("出发", "出發", "Departing"),
    "back": ("背向", "背向", "Back"),
    "why_warning_startup": ("等待首次警报检查", "等待首次警報檢查", "Initial alert check"),
    "why_confirm_start": ("等待启动确认", "等待啟動確認", "Confirming readiness"),
    "why_unconfirmed": ("尚未确认", "尚未確認", "Unconfirmed"),
    "why_approach": ("接近目标", "接近目標", "Approaching target"),
    "why_local_hold": ("保持位置", "保持位置", "Holding position"),
    "why_local_attack": ("局部目标", "局部目標", "Local target"),
    "why_wait": ("等待", "等待", "Waiting"),
    "why_wait_ocr": ("等待文字识别", "等待文字辨識", "Waiting for text recognition"),
    "why_buff_wait": ("等待增益技能", "等待增益技能", "Waiting for a buff"),
    "why_buff_wait_attack": ("等攻击结束再施放增益", "等攻擊結束再施放增益", "Waiting for the attack before buffing"),
    "why_buff_wait_ready": ("等待增益技能就绪", "等待增益技能就緒", "Waiting for the buff to be ready"),
    "why_buff_wait_ground": ("等落地再施放增益", "等落地再施放增益", "Waiting to land before buffing"),
    "why_buff_lockout": ("增益动作锁定中", "增益動作鎖定中", "Buff action locked"),
    "why_position_lost": ("角色位置丢失", "角色位置遺失", "Player position lost"),
    "why_stale_frame": ("画面已过期", "畫面已過期", "Frame expired"),
    "why_bounds_return": ("返回巡航范围", "返回巡航範圍", "Returning inside patrol bounds"),
    "why_camera_recovery": ("等待视角稳定", "等待視角穩定", "Waiting for a stable camera"),
    "why_position_recovery": ("重新确认角色位置", "重新確認角色位置", "Rechecking player position"),
    "why_minimap_recovery": ("重新确认小地图位置", "重新確認小地圖位置", "Rechecking minimap position"),
    "why_await_fresh": ("等待新画面", "等待新畫面", "Waiting for a fresh frame"),
    "why_await_landing": ("等待落地", "等待落地", "Waiting to land"),
    "why_await_apex_target": ("等待起跳后的目标", "等待起跳後的目標", "Waiting for a target after the jump"),
    "why_recheck_target": ("复核目标", "複核目標", "Rechecking target"),
    "why_confirm_crowd_side": ("确认攻击方向", "確認攻擊方向", "Checking attack direction"),
    "why_no_target": ("未见目标", "未見目標", "No target"),
    "why_stationary_wait": ("原地等待", "原地等待", "Waiting in place"),
    "why_unknown": ("原因未记录", "原因未記錄", "Reason unavailable"),
    "receipt_hold_left": ("持续向左", "持續向左", "Holding left"),
    "receipt_hold_right": ("持续向右", "持續向右", "Holding right"),
    "receipt_buff_haste": ("已施放轻功", "已施放輕功", "Haste sent"),
    "receipt_buff_booster": ("已施放快速技能", "已施放快速技能", "Booster sent"),
    "receipt_buff_recovery": ("等待增益动作结束", "等待增益動作結束", "Waiting for buff recovery"),
    "receipt_deadline": ("到达时限", "達到時限", "Time limit reached"),
    "receipt_stale_result": ("结果已过期", "結果已過期", "Result expired"),
    "receipt_health": ("生命值保护停机", "生命值保護停機", "Health safeguard stopped the run"),
    "receipt_simulated": ("模拟", "模擬", "Simulated"),
    "missing_capture": ("采集记录", "擷取紀錄", "Capture"),
    "missing_time": ("时间戳", "時間戳", "Timestamp"),
    "missing_decision": ("决策", "決策", "Decision"),
    "missing_execution": ("执行回执", "執行回報", "Receipt"),
    "missing_image": ("原图", "原圖", "Image"),
    "review_unreadable": ("原图损坏或无法读取，仅显示记录", "原圖損毀或無法讀取，僅顯示紀錄",
                          "Unreadable frame. Showing recorded data only."),
    "review_native": ("按原始尺寸显示，可滚动查看", "按原始尺寸顯示，可捲動檢視", "View at original size. Scroll to pan."),
    "review_hint": ("打开含 trial.json、trial.jsonl 或 incidents 的本地记录目录。可在运行前在「更多」菜单开启异常片段录制。",
                    "開啟含 trial.json、trial.jsonl 或 incidents 的本機紀錄資料夾。可在執行前在「更多」選單開啟異常錄影。",
                    "Choose a run folder containing trial.json, trial.jsonl or incidents. Enable incident recording under More before a run."),
    "review_shortened": ("长间隔已缩短", "長間隔已縮短", "Long gap shortened"),
    "review_no_timing": ("缺少可靠计时，按固定间隔播放", "缺少可靠計時，按固定間隔播放",
                         "No reliable timing. Using a fixed interval."),
    "review_stopped": ("停机", "停機", "Stopped"),
}


def label(key, **values):
    if key in _TEXT:
        return _TEXT[key][{"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)].format(**values)
    return tr("patrol_ui." + key, **values)


def live_layer_tip():
    return label("show_evidence") + "\n" + label("layer_live")


class LayerMenu(W.QMenu):
    """Per-view drawing preferences. Never change the worker or persistent settings."""

    changed = Signal(object)

    def __init__(self, parent, preview):
        super().__init__(parent)
        self.setFont(make_ui_font(pixel_size=13))
        self.preview = preview
        self.choices = {}
        for key in LAYERS:
            action = self.addAction("")
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(self._apply)
            self.choices[key] = action
        self.addSeparator()
        self.all = self.addAction("")
        self.all.triggered.connect(self._all)
        self.aboutToShow.connect(self._translate)
        self._translate()
        self._apply()

    def _translate(self):
        self.setTitle(label("layer_menu"))
        for name, action in self.choices.items():
            action.setText(label("layer_" + name) + "    " + label("help_" + name))
        self.all.setText(label("layer_all"))

    def _all(self):
        for action in self.choices.values():
            with QtCore.QSignalBlocker(action):
                action.setChecked(True)
        self._apply()

    def _apply(self):
        active = frozenset(k for k, action in self.choices.items() if action.isChecked())
        # Several Qt styles hide the native checkmark when an action has an icon.
        for key, action in self.choices.items():
            icon = QtGui.QPixmap(16, 16)
            icon.fill(Qt.GlobalColor.transparent)
            p = QtGui.QPainter(icon)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            p.setPen(QtGui.QColor("#536471"))
            if key in active:
                p.setBrush(QtGui.QColor(_COLORS[key]))
            p.drawRoundedRect(1, 1, 14, 14, 3, 3)
            if key in active:
                p.setPen(QtGui.QPen(QtGui.QColor("#172738"), 2))
                p.drawLine(4, 8, 7, 11)
                p.drawLine(7, 11, 12, 5)
            p.end()
            action.setIcon(QtGui.QIcon(icon))
        self.preview.evidence_layers = active
        self.all.setEnabled(len(active) < len(LAYERS))
        self.preview.update()
        self.changed.emit(active)


def install_live_layers(button, preview):
    """Keep the original click action. The context menu changes painting only."""
    if getattr(button, "_evidence_menu", None) is None:
        menu = button._evidence_menu = LayerMenu(button, preview)
        button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        button.customContextMenuRequested.connect(lambda p: menu.popup(button.mapToGlobal(p)))
        button.setToolTip(live_layer_tip())
    return button._evidence_menu


def _dimensions(size):
    return (isinstance(size, (list, tuple)) and len(size) == 2
            and all(type(x) is int and 0 < x <= MAX_DIM for x in size))


def view_for(packet, *, image_size=None):
    """Validate against the original size and, when known, the resized live JPEG."""
    if not isinstance(packet, dict) or not _dimensions(packet.get("size")):
        return None
    w, h = packet["size"]
    if image_size is not None:
        if not _dimensions(image_size):
            return None
        x, y = image_size
        # The worker rounds the shorter side when downsampling. A different
        # aspect ratio would put measurements on the wrong screen pixels.
        if x > w or y > h or abs(x*h - y*w) > max(w, h):
            return None
    raw = packet.get("decision")
    if not isinstance(raw, dict) or ("frame" in raw and not valid_id(raw["frame"])):
        return None
    if "frame" in packet and (not valid_id(packet["frame"]) or raw.get("frame", packet["frame"]) != packet["frame"]):
        return None
    at, observed = packet.get("time"), raw.get("time")
    if ((at is not None and number(at) is None) or (observed is not None and number(observed) is None)
            or (at is not None and observed is not None and at != observed)):
        return None
    row = project(raw, decision=True, size=(w, h))
    if not row:
        return None
    return dict(size=(w, h), decision=row)


def _why(reason):
    if reason in ("attack_cooldown", "cooldown_wait"):
        reason = "cooldown"
    elif reason == "waiting":
        reason = "wait"
    elif reason == "frame_stale":
        reason = "stale_frame"
    explanation = label("why_" + reason)
    return reason if explanation.startswith("patrol_ui.") else explanation


def describe(row):
    main, reason = row.get("supply") or row.get("action"), row.get("reason")
    parts = [f"#{row['frame']}"] if "frame" in row else []
    if main:
        name = label("view_" + main)
        parts.append(main if name.startswith("patrol_ui.") else name)
    if reason and reason != main:
        parts.append(_why(reason))
    return "  ·  ".join(parts) or "—"


def receipt(sent):
    if not sent or sent == "unknown":
        return label("review_unknown")
    if sent.startswith("dry_"):
        return label("receipt_simulated") + " · " + describe({"action": sent[4:]})
    message = label("receipt_" + sent)
    if message.startswith("patrol_ui."):
        return _why(sent)
    return message


def _patrol(row, *, compact=False):
    """Minimap values and platform coordinates do not share a coordinate system."""
    tokens = []
    phase = row.get("phase")
    if phase and "phase_" + phase in _TEXT and not (compact and "minimap" in row):
        tokens.append(label("phase_" + phase))
    if row.get("action") in ("left", "right"):
        tokens.append(label("view_" + row["action"]))
    if "minimap" in row:
        x, y = row["minimap"]
        tokens.append(f"{label('minimap')}  {x:g}, {y:g}")
    return "  ·  ".join(tokens)


def available_layers(view):
    """Return the layers with evidence on this frame, independent of visibility."""
    if not view:
        return frozenset()
    row = view["decision"]
    data = row.get("overlay", {})
    visible = {
        "player": data.get("position"),
        "monsters": data.get("targets"),
        "combat": (data.get("target") or data.get("origin") and data.get("reach")
                   or data.get("position") and data.get("planned_side") in ("left", "right")),
        "terrain": data.get("floor"),
        "patrol": _patrol(row),
        "reason": row.get("action") or row.get("reason") or row.get("supply"),
    }
    return frozenset(key for key, value in visible.items() if value)


def paint_evidence(painter, bounds, view, *, caption=True, layers=None):
    if not view or bounds.isEmpty():
        return
    selected = available_layers(view)
    if layers is not None:
        selected = selected.intersection(layers)
    if not selected:
        return
    w, h = view["size"]
    row = view["decision"]
    data = row.get("overlay", {})
    left, top = bounds.left(), bounds.top()
    fx, fy = bounds.width()/w, bounds.height()/h
    point = lambda x, y: QtCore.QPointF(left+x*fx, top+y*fy)
    panel = QtCore.QRectF(bounds)
    device = painter.device()
    if isinstance(device, W.QWidget):
        panel = panel.intersected(QtCore.QRectF(device.visibleRegion().boundingRect()))
    painter.save()
    painter.setClipRect(bounds, Qt.ClipOperation.IntersectClip)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    def pen(color, width=1.5, dash=False):
        stroke = QtGui.QPen(QtGui.QColor(color))
        stroke.setWidthF(width)
        if dash:
            stroke.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(stroke)

    def arrow(at, side, color, length, dy):
        if side not in ("left", "right"):
            return
        sign = 1 if side == "right" else -1
        a = at + QtCore.QPointF(0, dy)
        b = a + QtCore.QPointF(length*sign, 0)
        pen(color, 2.5)
        painter.drawLine(a, b)
        for y in (-4, 4):
            painter.drawLine(b, b+QtCore.QPointF(-6*sign, y))

    def chip(text, color, y, *, centered):
        painter.setFont(make_ui_font(pixel_size=13, bold=True))
        m = painter.fontMetrics()
        short = m.elidedText(text, Qt.TextElideMode.ElideRight, int(panel.width()-42))
        width = m.horizontalAdvance(short)+20
        x = (panel.width()-width)/2 if centered else 8
        rect = QtCore.QRectF(panel.left()+x, panel.top()+y, width, m.height()+9)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(10, 23, 34, 216))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QtGui.QColor(color))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, short)

    try:
        if "terrain" in selected:
            l, r, x, y = data["floor"]
            pen(_COLORS["terrain"], 2)
            painter.drawLine(point(l, y), point(r, y))
            for edge in (l, r):
                at = point(edge, y)
                painter.drawLine(at - QtCore.QPointF(0, 10), at + QtCore.QPointF(0, 5))
            painter.drawEllipse(point(x, y), 3, 3)
        if "monsters" in selected:
            pen(_COLORS["monsters"], 1.4)
            for l, t, r, b in data["targets"]:
                painter.drawRect(QtCore.QRectF(point(l, t), point(r, b)))
        pos = data.get("position")
        if "player" in selected:
            base = point(*pos)
            pen(_COLORS["player"], 2.4)
            painter.drawEllipse(base, 5, 5)
            arrow(base, data.get("facing"), _COLORS["player"], 23, -9)
            if data.get("facing") == "back":
                painter.setFont(make_ui_font(pixel_size=12, bold=True))
                painter.drawText(base+QtCore.QPointF(8, -6), label("back"))
        if "combat" in selected:
            origin, reach = data.get("origin"), data.get("reach")
            if origin and reach:
                x, y = origin
                rx, above, below = reach
                pen("#7ed8ff", 1.4, True)
                painter.drawRect(QtCore.QRectF(point(x-rx, y-above), point(x+rx, y+below)))
            if pos:
                arrow(point(*pos), data.get("planned_side"), "#ffe376", 35, 10)
            if data.get("target"):
                aim = point(*data["target"])
                pen(_COLORS["combat"], 2)
                painter.drawEllipse(aim, 9, 9)
                if origin:
                    pen(_COLORS["combat"], 1.4, True)
                    painter.drawLine(point(*origin), aim)
        if panel.width() >= 110 and panel.height() >= 40:
            reason = caption and "reason" in selected
            if reason:
                chip(describe(row), _COLORS["reason"], 8, centered=True)
            if "patrol" in selected and (not reason or panel.height() >= 80):
                chip(_patrol(row, compact=panel.width()<305), _COLORS["patrol"], panel.height()-35, centered=False)
    finally:
        painter.restore()
