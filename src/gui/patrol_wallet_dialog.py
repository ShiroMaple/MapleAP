"""Local, explicit wallet digit calibration from a user-selected console PNG."""
from __future__ import annotations

from pathlib import Path

from src.core.i18n import i18n
from src.earnings.wallet import WalletCalibration, WalletError
from src.gui.patrol_theme import MAPLE, symbol
from src.gui.qt_compat import Qt, QtGui, QtWidgets as W
from src.gui.theme import make_ui_font


_TEXT = {
    "title": ("金币数字校准", "金幣數字校準", "Wallet calibration"),
    "local_hint": ("打开背包并露出余额和经验条，用「更多 → 保存当前画面」保存原图。首次选择时请按提示框选两处。",
                   "開啟背包並露出餘額及經驗條，使用「更多 → 儲存目前畫面」儲存原圖。首次選擇時請依提示框選兩處。",
                   "Show the balance and EXP bar. Save a frame via More, then mark the two regions on your first image."),
    "regions": ("请重新选择清晰的原图，确保背包标识唯一、金额四周留白。已保存的区域不合适时可先重置。",
                "請重新選擇清晰的原圖，確保背包標識唯一、金額四周留白。已儲存的區域不合適時可先重設。",
                "Choose a clear image with a unique label and space around the amount. Reset to reselect the regions."),
    "anchor_box": ("1 / 2   滚轮放大，框选固定的背包标题或金币标签。避开数量、物品和背景。",
                   "1 / 2   以滾輪放大，框選固定的背包標題或金幣標籤。避開數量、物品與背景。",
                   "1 / 2   Zoom with the wheel and drag over a unique inventory heading or currency label. Avoid numbers and items."),
    "amount_box": ("2 / 2   框选整个余额栏内部，留出金额变长的空间。避开边框、单位和图标。",
                   "2 / 2   框選整個餘額欄內部，保留金額變長所需的空間。避開邊框、單位與圖示。",
                   "2 / 2   Drag inside the entire balance field. Leave room for more digits. Exclude borders, units and icons."),
    "continue": ("下一步", "下一步", "Next"),
    "back": ("重选标识", "重選標識", "Reselect label"),
    "apply": ("使用选区", "使用選區", "Use regions"),
    "cancel_regions": ("取消", "取消", "Cancel"),
    "bounds": ("建议尺寸  {a}–{b} × {c}–{d} px", "建議尺寸  {a}–{b} × {c}–{d} px",
               "Selection size  {a}–{b} × {c}–{d} px"),
    "first": ("请使用 {w} × {h} 原图，首次尽量选含多种数字的金额。", "請使用 {w} × {h} 原圖，首次請選含多種數字的金額。",
              "Choose a {w} × {h} screenshot. Start with a balance that shows several different digits."),
    "local_privacy": ("本机保存选区位置、标签和数字的二值字形，不保存原图和余额。下轮生效。",
                      "本機儲存選區位置、標籤和數字的二值字形，不儲存原圖和餘額。下一輪生效。",
                      "Only region coordinates and label and digit masks are saved locally. No screenshot or balance is stored."),
    "hint": ("打开背包，露出标题、MESOS 白框和经验条。在仅获取画面时用「更多 → 保存当前画面」保存原图。",
             "開啟背包，露出標題、MESOS 白框與經驗條。僅擷取畫面時用「更多 → 儲存目前畫面」儲存原圖。",
             "Show the inventory title, MESOS field and EXP bar. In preview only, choose More → Save current frame."),
    "builtins": ("内置", "內建", "Built in"),
    "local": ("本机新增", "本機新增", "Added locally"),
    "missing": ("待采集", "待擷取", "Missing"),
    "choose": ("选择原始 PNG", "選擇原始 PNG", "Choose original PNG"),
    "preview": ("在这里核对背包中的金币余额", "在這裡核對背包中的金幣餘額", "Check the inventory balance here"),
    "amount": ("截图中的余额", "截圖中的餘額", "Balance in screenshot"),
    "input": ("输入完整金额，可省略千位逗号", "輸入完整金額，可省略千位逗號", "Type the full amount, with or without commas"),
    "checked": ("我已核对原图中的每一位数字", "我已核對原圖中的每一位數字", "I checked every digit against the original screenshot"),
    "save": ("保存新数字", "儲存新數字", "Save new digits"),
    "reset": ("重置本机校准", "重設本機校準", "Reset calibration"),
    "closer": ("关闭", "關閉", "Close"),
    "cancel": ("取消重置", "取消重設", "Cancel reset"),
    "erase": ("确认重置", "確認重設", "Reset digits"),
    "reset_check": ("我确认移除本机的钱包校准", "我確認移除本機的錢包校準", "Remove this device’s wallet calibration"),
    "reset_help": ("将移除此版本的本地标识和数字校准，保留内置数字、原始截图和历史记录。",
                   "將移除此版本的本機標識和數字校準，保留內建數字、原始截圖和歷史記錄。",
                   "This removes local wallet labels and digits for this client. Built-in digits, screenshots and history stay intact."),
    "privacy": ("校准文件仅保存本机确认的字形，不含截图或余额。下轮生效。",
                "校準檔只儲存本機確認的字形，不含截圖或餘額。下一輪生效。",
                "Only confirmed digits are saved locally. Screenshots and balances stay out of the file. Changes apply next run."),
    "ready": ("请选用 {w} × {h} 原图，金额中至少包含一个已知数字。",
              "請選用 {w} × {h} 原圖，金額中至少包含一個已知數字。",
              "Choose a {w} × {h} screenshot with at least one known digit in the balance."),
    "complete": ("已内置全部数字。可选择 {w} × {h} 原图核对余额。",
                 "已內建全部數字。可選擇 {w} × {h} 原圖核對餘額。",
                 "All digits are built in. Choose a {w} × {h} screenshot to check a balance."),
    "new": ("核对后可新增  {digits}", "核對後可新增  {digits}", "Check these new digits  {digits}"),
    "saved": ("已保存  {digits}。可继续选择其他原图。", "已儲存  {digits}。可繼續選擇其他原圖。",
              "Saved  {digits}. You can choose another screenshot."),
    "done": ("已重置本地校准，下轮生效。", "已重設本機校準，下一輪生效。", "Calibration reset for the next run."),
    "unsupported": ("当前版本或布局未开放金币校准。", "目前版本或配置尚未開放金幣校準。",
                    "Wallet calibration is unavailable for this version or layout."),
    "invalid_png": ("请选择本机保存的原始 PNG，不能裁剪、缩放或转换格式。",
                    "請選擇本機儲存的原始 PNG，不能裁切、縮放或轉換格式。",
                    "Choose the original local PNG. Cropped, resized or converted images are unsupported."),
    "inventory": ("无法核对背包。请露出标题、余额栏和经验条，避开快捷键栏。",
                  "無法核對背包。請露出標題、餘額欄與經驗條，避開快捷鍵欄。",
                  "Show the inventory title, balance and EXP bar clear of the hotkey panel."),
    "number": ("请按图输入完整的 0–9 数字，检查千位逗号和位数。",
               "請按圖輸入完整的 0–9 數字，檢查千位逗號和位數。",
               "Check the number of digits and comma positions. Use digits 0–9."),
    "conflict": ("输入与已知字形或重复数字不符，请重新核对。",
                 "輸入與已知字形或重複數字不符，請重新核對。",
                 "The balance conflicts with known or repeated digits. Check it again."),
    "anchor": ("请换一张余额包含已知数字的原图。", "請換一張餘額包含已知數字的原圖。",
               "Choose a screenshot whose balance contains at least one known digit."),
    "unchanged": ("这些数字都已识别，无需保存。", "這些數字都已辨識，無需儲存。",
                  "All these digits are known. There is nothing new to save."),
    "digit_shape": ("数字或分隔符不完整，请换一张清晰的原图。", "數字或分隔符不完整，請換一張清晰的原圖。",
                    "A digit or separator is unclear. Choose a clearer screenshot."),
    "storage": ("无法核对本机校准文件，请检查文件权限或重置本机字形。",
                "無法核對本機校準檔，請檢查檔案權限或重設本機字形。",
                "Cannot verify the local file. Check file permissions or reset local digits."),
    "stale": ("本机字形已更改，请重新打开校准窗口。", "本機字形已變更，請重新開啟校準視窗。",
              "Local digits have changed. Reopen wallet calibration."),
}


def label(key, **fields):
    index = {"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)
    return _TEXT[key][index].format(**fields)


def _label(text="", role="", wrap=False):
    item = W.QLabel()
    item.setObjectName(role)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setText(text)
    item.setWordWrap(wrap)
    return item


def _button(key, callback):
    item = W.QPushButton(label(key))
    item.setAutoDefault(False)
    item.clicked.connect(callback)
    return item


class _WalletRegions(W.QDialog):
    def __init__(self, frame, limits, parent):
        super().__init__(parent)
        from src.gui.template_canvas import FrameCanvas
        self.setObjectName("walletDialog")
        self.setWindowTitle(label("title"))
        self.resize(940, 600)
        self.limits = limits
        self.regions = []
        layout = W.QVBoxLayout(self)
        self.note = _label(wrap=True)
        layout.addWidget(self.note)
        self.canvas = FrameCanvas("")
        layout.addWidget(self.canvas, 1)
        self.canvas.set_frame(frame)
        self.canvas.selected.connect(self._selected)
        row = W.QHBoxLayout()
        self.status = _label(role="muted")
        row.addWidget(self.status, 1)
        self.back = _button("back", self._restart)
        self.next = _button("continue", self._next)
        self.next.setObjectName("primary")
        row.addWidget(self.back)
        row.addWidget(_button("cancel_regions", self.reject))
        row.addWidget(self.next)
        layout.addLayout(row)
        self._restart()

    def _restart(self):
        self.regions.clear()
        self._prompt()

    def _prompt(self):
        first = not self.regions
        self.note.setText(label("anchor_box" if first else "amount_box"))
        self.back.setVisible(not first)
        self.next.setText(label("continue" if first else "apply"))
        self.next.setEnabled(False)
        self.bounds = self.limits["anchor_size" if first else "balance_size"]
        a, c, b, d = self.bounds
        self.status.setText(label("bounds", a=a, b=b, c=c, d=d))
        self.canvas.box.setRect(0., 0., 0., 0.)
        self.canvas.fit()

    def _selected(self, x, y, w, h):
        self.region = (x, y, w, h)
        a, c, b, d = self.bounds
        self.next.setEnabled(a <= w <= b and c <= h <= d)
        self.status.setText(f"{w} × {h} px   ·   "+label("bounds", a=a, b=b, c=c, d=d))

    def _next(self):
        self.regions.append(self.region)
        if len(self.regions) == 2:
            self.accept()
        else:
            self._prompt()


class WalletCalibrationDialog(W.QDialog):
    """No live sampling, automatic submission or implicit replacement."""

    def __init__(self, profile: dict, parent=None, *, root: Path | None = None):
        super().__init__(parent)
        t = getattr(getattr(parent, "appearance", None), "theme", MAPLE)
        self.setPalette(t.palette())
        self.setObjectName("walletDialog")
        self.setWindowIcon(symbol("camera", t.accent))
        self.setWindowTitle(label("title"))
        self.setFont(make_ui_font())
        self.setStyleSheet(_style(t))
        self.resize(620, 490)
        self.lesson = None
        self.resetting = False
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        head = W.QHBoxLayout()
        head.addWidget(_label(label("title"), "title"), 1)
        self.choose = _button("choose", self._pick)
        self.choose.setIcon(symbol("camera", t.accent))
        head.addWidget(self.choose)
        layout.addLayout(head)
        earnings = profile.get("earnings") if isinstance(profile, dict) else None
        local = isinstance(earnings, dict) and bool(earnings.get("local_wallet"))
        layout.addWidget(_label(label("local_hint" if local else "hint"), "muted", wrap=True))
        card = W.QFrame()
        card.setObjectName("card")
        layout.addWidget(card)
        body = W.QVBoxLayout(card)
        body.setContentsMargins(14, 13, 14, 13)
        body.setSpacing(9)
        digits = W.QHBoxLayout()
        digits.setSpacing(6)
        self.chips = []
        for i in range(10):
            chip = _label(str(i), "digit")
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            digits.addWidget(chip, 1)
            self.chips.append(chip)
        body.addLayout(digits)
        legend = W.QHBoxLayout()
        for name in ("builtins", "local", "missing"):
            legend.addWidget(_label(label(name), name))
        legend.addStretch()
        body.addLayout(legend)
        self.preview = _label(label("preview"), "preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(68)
        body.addWidget(self.preview)
        row = W.QHBoxLayout()
        name = _label(label("amount"))
        self.amount = W.QLineEdit()
        self.amount.setPlaceholderText(label("input"))
        self.amount.setAccessibleName(label("amount"))
        self.amount.textChanged.connect(self._check)
        name.setBuddy(self.amount)
        row.addWidget(name)
        row.addWidget(self.amount, 1)
        body.addLayout(row)
        self.status = _label(role="status", wrap=True)
        self.status.setMinimumHeight(38)
        body.addWidget(self.status)
        self.confirm = W.QCheckBox(label("checked"))
        self.confirm.toggled.connect(self._enabled)
        body.addWidget(self.confirm)
        layout.addWidget(_label(label("local_privacy" if local else "privacy"), "muted", wrap=True))
        layout.addStretch()
        footer = W.QHBoxLayout()
        self.reset = _button("reset", self._switch_reset)
        self.save = _button("save", self._save)
        self.save.setObjectName("primary")
        footer.addWidget(self.reset)
        footer.addStretch()
        footer.addWidget(_button("closer", self.reject))
        footer.addWidget(self.save)
        layout.addLayout(footer)
        self.finished.connect(self._clear)
        try:
            self.lesson = WalletCalibration(profile, root=root)
            self._ready()
        except WalletError as exc:
            self._ready()
            self._note(str(exc), error=True)

    def _note(self, key, *, error=False, **fields):
        self.status.setText(label(key if key in _TEXT else "storage", **fields))
        self.status.setProperty("error", error)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _clear(self, *_):
        if self.lesson:
            self.lesson.clear()
        self.preview.setText(label("preview"))
        self.amount.setEnabled(False)
        self.amount.setReadOnly(False)
        self.amount.setText("")  # Discard the balance and the line edit's undo history.
        self.confirm.setChecked(False)
        self.confirm.setEnabled(False)
        self.save.setEnabled(False)

    def _ready(self):
        self._clear()
        self.resetting = False
        self.confirm.setText(label("checked"))
        self.save.setText(label("save"))
        self.reset.setText(label("reset"))
        data = self.lesson
        self.choose.setEnabled(bool(data and not data.damaged))
        self.reset.setEnabled(bool(data and (data.learned or data.damaged)))
        for item in self.chips:
            key = ("builtins" if data and item.text() in data.builtins else
                   "local" if data and item.text() in data.learned else "missing")
            item.setProperty("state", key)
            item.setToolTip(label(key))
            item.style().unpolish(item)
            item.style().polish(item)
        if data and data.damaged:
            self._note("storage", error=True)
        elif data:
            w, h = data.cfg["frame_size"]
            self._note("first" if data.needs_regions else
                       "complete" if len(data.builtins) == 10 else "ready", w=w, h=h)

    def _choose_regions(self, frame):
        picker = _WalletRegions(frame, self.lesson.cfg["local_wallet"], self)
        try:
            if picker.exec() == W.QDialog.DialogCode.Accepted:
                return picker.regions
        finally:
            picker.canvas.set_frame(None)
            picker.deleteLater()

    def _pick(self):
        if not self.lesson or self.resetting or self.lesson.damaged:
            return
        self.confirm.setChecked(False)
        name, _ = W.QFileDialog.getOpenFileName(self, label("choose"), "", "PNG (*.png *.PNG)")
        if not name:
            return
        self._ready()
        try:
            crop = self.lesson.select(Path(name), choose_regions=self._choose_regions)
        except WalletError as exc:
            self._note(str(exc), error=True)
            return
        h, w = crop.shape[:2]
        image = QtGui.QImage(crop.data, w, h, crop.strides[0], QtGui.QImage.Format.Format_BGR888)
        self.preview.setPixmap(QtGui.QPixmap.fromImage(image.copy()).scaledToWidth(w*3))
        self.amount.setEnabled(True)
        if self.lesson.detected is not None:
            self.amount.setReadOnly(True)
            self.amount.setText(f"{self.lesson.detected:,}")
            self._note("unchanged")
            return
        self.amount.setFocus()
        self._note("input")

    def _check(self, text):
        self.confirm.setChecked(False)
        self.confirm.setEnabled(False)
        self.save.setEnabled(False)
        if not self.lesson or not self.amount.isEnabled() or self.amount.isReadOnly():
            return
        if not text:
            self._note("input")
            return
        try:
            digits = self.lesson.check(text)
        except WalletError as exc:
            self._note(str(exc), error=str(exc) not in ("unchanged", "number"))
            return
        self._note("new", digits="  ".join(digits))
        self.confirm.setEnabled(True)

    def _switch_reset(self):
        was_resetting = self.resetting
        self._ready()
        if not was_resetting:
            self.resetting = True
            self.choose.setEnabled(False)
            self.confirm.setText(label("reset_check"))
            self.confirm.setEnabled(True)
            self.reset.setText(label("cancel"))
            self.save.setText(label("erase"))
            self._note("reset_help")

    def _enabled(self, checked):
        self.save.setEnabled(bool(checked and self.confirm.isEnabled()))

    def _save(self):
        if not self.lesson or not self.confirm.isEnabled() or not self.confirm.isChecked():
            return
        try:
            if self.resetting:
                self.lesson.reset(confirmed=True)
                self._ready()
                self._note("done")
            else:
                digits = self.lesson.save(self.amount.text(), confirmed=True)
                self._ready()
                self._note("saved", digits="  ".join(digits))
        except WalletError as exc:
            self.confirm.setChecked(False)
            self._note(str(exc), error=True)


def _style(t):
    r = 2 if t.pixel else 9
    return f"""
    QDialog#walletDialog {{ background: {t.desk}; color: {t.text}; }}
    #walletDialog QLabel, #walletDialog QCheckBox {{
        background: transparent; color: {t.text}; border: none; font-size: 13px; }}
    #walletDialog QLabel#title {{ font-size: 21px; font-weight: 700; }}
    #walletDialog QFrame#card {{ background: {t.panel}; border: 1px solid {t.line}; border-radius: {r}px; }}
    #walletDialog QLabel#digit {{ border-radius: {r//2}px; background: {t.low}; color: {t.muted};
        border: 1px dashed {t.rim}; font-size: 17px; font-weight: 700; padding: 5px 0; }}
    #walletDialog QLabel#digit[state="builtins"], #walletDialog QLabel#builtins {{
        background: {t.tint}; color: {t.accent}; border: 1px solid {t.tint}; }}
    #walletDialog QLabel#digit[state="local"], #walletDialog QLabel#local {{
        background: {t.warn_bg}; color: {t.warn}; border: 1px solid {t.warn_bg}; }}
    #walletDialog QLabel#local, #walletDialog QLabel#builtins, #walletDialog QLabel#missing {{
        padding: 2px 7px; font-size: 12px; border-radius: {r//2}px; }}
    #walletDialog QLabel#muted, #walletDialog QLabel#missing {{ color: {t.muted}; }}
    #walletDialog QLabel#preview {{ color: {t.muted}; background: {t.low}; border-radius: {r}px; }}
    #walletDialog QLabel#status {{ color: {t.accent}; }}
    #walletDialog QLabel#status[error="true"] {{ color: {t.danger}; }}
    #walletDialog QLineEdit {{ font-size: 15px; color: {t.text}; background: {t.panel};
        border: 1px solid {t.rim}; border-radius: {r//2}px; padding: 7px; }}
    #walletDialog QLineEdit:focus {{ border-color: {t.accent}; }}
    #walletDialog QPushButton {{ font-size: 13px; background: {t.panel}; color: {t.accent};
        border: 1px solid {t.rim}; border-radius: {r//2}px; padding: 7px 12px; }}
    #walletDialog QPushButton:hover {{ border-color: {t.accent}; background: {t.tint}; }}
    #walletDialog QPushButton#primary {{ background: {t.solid}; border-color: {t.solid};
        color: {t.on_solid}; font-weight: 700; }}
    #walletDialog QPushButton:disabled, #walletDialog QPushButton#primary:disabled,
    #walletDialog QLineEdit:disabled {{ color: {t.disabled}; background: {t.low}; border-color: {t.line}; }}
    #walletDialog QCheckBox:disabled {{ color: {t.disabled}; }}
    """
