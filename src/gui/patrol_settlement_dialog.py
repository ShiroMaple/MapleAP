"""Review a single completed run. Editing never accesses a live reader."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re

from src.core.config import config
from src.core.i18n import i18n
from src.earnings.settlement import MAX_ITEMS, SettlementError, apply_settlement, normalize_settlement
from src.earnings.wallet import WalletError, read_wallet_png, wallet_png_supported
from src.gui.patrol_theme import MAPLE, symbol
from src.gui.qt_compat import Qt, QtWidgets as W
from src.gui.theme import make_ui_font


_TEXT = {
    "title": ("本轮收益结算", "本輪收益結算", "Run settlement"),
    "intro": ("只调整本轮金币与物品估值，经验和时长保持原始记录。",
              "只調整本輪楓幣與物品估值，經驗和時長保留原始紀錄。",
              "Adjust the wallet and items for this run. Recorded experience and duration are preserved."),
    "wallet": ("钱包", "錢包", "Wallet"),
    "automatic": ("使用自动读数", "使用自動讀數", "Automatic readings"),
    "manual_range": ("填写起止余额", "填寫起訖餘額", "Start and end balances"),
    "manual_change": ("只填余额差额", "只填餘額差額", "Balance change only"),
    "start": ("起始余额", "起始餘額", "Start balance"),
    "end": ("结束余额", "結束餘額", "End balance"),
    "png": ("PNG", "PNG", "PNG"),
    "start_short": ("起始", "起始", "Start"),
    "end_short": ("结束", "結束", "End"),
    "png_hint": ("可分别选本轮同一角色的起止背包原图，点击 PNG 填入余额。核对后再保存。",
                 "可分別選本輪同一角色的起訖背包原圖，點選 PNG 填入餘額。核對後再儲存。",
                 "Use PNG to fill each balance from this run’s inventory screenshots. Check both show the same character."),
    "png_start": ("从本机原始 PNG 读取起始余额", "從本機原始 PNG 讀取起始餘額", "Read start balance from a local PNG"),
    "png_end": ("从本机原始 PNG 读取结束余额", "從本機原始 PNG 讀取結束餘額", "Read end balance from a local PNG"),
    "png_done": ("{field}已填入草稿。请核对起止截图属于本轮同一角色，确认金额后再保存。",
                 "{field}已填入草稿。請核對起訖截圖屬於本輪同一角色，確認金額後再儲存。",
                 "{field} entered in the draft. Check the amounts, character and run before saving."),
    "png_failed": ("{reason} {field}保持原值，可手填。",
                   "{reason} {field}保留原值，可手動填寫。",
                   "{reason} {field} unchanged. Enter it manually."),
    "invalid_png": ("请选择本机未裁剪、未缩放的原始 PNG。", "請選擇本機未裁切、未縮放的原始 PNG。",
                    "Choose a local, uncropped PNG at original size."),
    "unsupported": ("仅支持已校准的 Windows 和 macOS 布局。", "僅支援已校準的 Windows 和 macOS 配置。",
                    "Requires a calibrated layout on Windows or macOS."),
    "inventory": ("无法核对布局。请露出背包标题、余额和经验条。", "無法核對配置。請露出背包標題、餘額與經驗條。",
                  "Show the inventory title, balance and EXP bar."),
    "unknown_digit": ("金额含未核对的字形，可先用「金币数字校准」。", "金額含未核對的字形，可先用「金幣數字校準」。",
                      "Unknown digit. Use Wallet calibration to review it."),
    "digit_shape": ("金额有遮挡或分隔符不完整。", "金額被遮擋或分隔符不完整。", "Unclear digits or separators."),
    "difference": ("本轮差额", "本輪差額", "Balance change"),
    "signed": ("减少时填负数", "減少時填負數", "Use a minus sign for a loss"),
    "observed": ("自动记录的余额变化  {value}", "自動記錄的餘額變化  {value}", "Recorded change  {value}"),
    "unobserved": ("本轮没有余额读数，可切换为手动填写。", "本輪沒有餘額讀數，可切換為手動填寫。",
                   "No balance recorded. Select a manual entry option."),
    "items": ("物品明细", "物品明細", "Items"),
    "drops": ("掉落", "掉落", "Drop"),
    "consumables": ("消耗", "消耗", "Cost"),
    "add_drop": ("＋ 掉落物", "＋ 掉落物", "+ Add drop"),
    "add_cost": ("＋ 消耗品", "＋ 消耗品", "+ Add cost"),
    "kind": ("类别", "類別", "Type"),
    "name": ("物品名称", "物品名稱", "Item name"),
    "quantity": ("数量", "數量", "Quantity"),
    "price": ("单价", "單價", "Unit price"),
    "total": ("小计", "小計", "Subtotal"),
    "paid": ("已计入钱包", "已計入錢包", "In wallet"),
    "remove": ("删除", "刪除", "Remove"),
    "blank": ("未知留空", "未知留空", "Optional"),
    "hint": ("已出售的掉落物、已从本轮余额扣款的消耗品，请勾选「已计入钱包」。未知单价留空。",
             "已售出的掉落物、已從本輪餘額扣款的消耗品，請勾選「已計入錢包」。未知單價請留空。",
             "Check “In wallet” for sold drops and costs already paid from this run’s balance. Leave unknown prices blank."),
    "meso_change": ("余额变化", "餘額變化", "Balance change"),
    "drop_value": ("掉落物估值", "掉落物估值", "Drop value"),
    "consumption_cost": ("消耗成本", "消耗成本", "Total costs"),
    "net_estimate": ("净收益估计", "淨收益估計", "Estimated net"),
    "net_per_hour": ("每小时净收益", "每小時淨收益", "Net per hour"),
    "complete": ("钱包外另计掉落 {extra}，扣除消耗 {cost}。", "錢包外另計掉落 {extra}，扣除消耗 {cost}。",
                 "Outside the wallet, add {extra} in drops and deduct {cost} in costs."),
    "included": ("已计入钱包的未定价物品不再加减。", "已計入錢包的未定價物品不再加減。",
                 "Unpriced items in the wallet already count toward the net."),
    "wallet_only": ("仅按钱包差额估计，尚未登记其他掉落或消耗。", "僅按錢包差額估計，尚未登記其他掉落或消耗。",
                    "The estimate uses the wallet change alone. No other adjustments were entered."),
    "wallet_missing": ("可先保存物品，补充钱包差额后再估算净收益。", "可先儲存物品，補上錢包差額後再估算淨收益。",
                       "Save the items now and enter the wallet change later to estimate the net."),
    "wallet_gap": ("钱包读数有中断，请手动填写整轮差额后再估算净收益。",
                   "錢包讀數有中斷，請手動填寫整輪差額後再估算淨收益。",
                   "Wallet coverage is incomplete. Enter the full run’s balance change to estimate the net."),
    "unpriced": ("有未计入钱包的物品缺少单价，净收益待定。", "有未計入錢包的物品缺少單價，淨收益待定。",
                 "Some items outside the wallet need prices before the net can be estimated."),
    "empty": ("没有手动调整，保存后仅保留原始记录。", "沒有手動調整，儲存後只保留原始紀錄。",
              "No manual adjustments. Saving keeps only the recorded values."),
    "invalid": ("结算数据无效，请清空后重新填写。", "結算資料無效，請清空後重新填寫。",
                "Invalid settlement. Clear it and enter the details again."),
    "snapshot": ("本轮读数格式无效，无法估算收益。", "本輪讀數格式無效，無法估算收益。",
                 "Invalid recorded values. The estimate is unavailable."),
    "range": ("请填写起始和结束余额，均为非负整数。", "請填寫起始及結束餘額，均為非負整數。",
              "Enter start and end balances as non-negative whole numbers."),
    "change": ("请填写整数差额，减少时用负数。", "請填寫整數差額，減少時用負數。",
               "Enter a whole-number change. Use a minus sign for a loss."),
    "line_error": ("第 {n} 行请检查物品名称、正整数数量和非负整数单价。单价可留空。",
                   "第 {n} 列請檢查物品名稱、正整數數量和非負整數單價。單價可留空。",
                   "Row {n} needs a name, a positive whole quantity and a non-negative whole price or a blank."),
    "limit": ("物品最多 {n} 行。", "物品最多 {n} 列。", "The limit is {n} items."),
    "overflow": ("数值过大，请检查位数。", "數值過大，請檢查位數。", "Amount too large. Check the number of digits."),
    "clear": ("清空手动明细", "清空手動明細", "Clear adjustments"),
    "cancel": ("取消", "取消", "Cancel"),
    "save": ("保存结算", "儲存結算", "Save settlement"),
}


def label(key, **fields):
    return _TEXT[key][{"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)].format(**fields)


def _text(value, role="", wrap=False):
    widget = W.QLabel(value)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(role)
    widget.setWordWrap(wrap)
    return widget


def _button(key, callback):
    button = W.QPushButton(label(key))
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    return button


def _edit(key, value=None):
    field = W.QLineEdit()
    field.setAccessibleName(label(key))
    field.setPlaceholderText(label("blank" if key == "price" else key))
    if key != "name":
        field.setAlignment(Qt.AlignmentFlag.AlignRight)
    if value is not None:
        field.setText(str(value))
    return field


def _number(field, reason, *, row=None, optional=False):
    text = field.text().strip()
    if not text and optional:
        return None
    if len(text) > 24 or not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", text):
        raise SettlementError(reason, row)
    return int(text.replace(",", ""))


def _amount(value, signed=False):
    if type(value) not in (float, int):
        return "—"
    if type(value) is int:
        return format(value, "+,d" if signed and value else ",d")
    precision = 2 if abs(value) >= 1 else 6
    return format(value, ("+" if signed and value else "") + f",.{precision}f").rstrip("0").rstrip(".")


class _Amount(W.QLabel):
    """An oversized value must not look like a different, smaller amount."""

    def __init__(self, role=""):
        super().__init__()
        self.setObjectName(role)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)

    def display(self, value):
        self.setToolTip(value)
        self.setAccessibleName(value)
        self.setText(self.fontMetrics().elidedText(value, Qt.TextElideMode.ElideMiddle,
                                                   max(0, self.contentsRect().width()-4)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.display(self.toolTip())


def _style(t):
    radius = 3 if t.pixel else 8
    return f"""
        QDialog#settlement {{ background: {t.panel}; color: {t.text}; }}
        QLabel, QLineEdit, QCheckBox, QPushButton, QComboBox, QTableWidget,
        QHeaderView::section {{ font-size: 13px; color: {t.text}; }}
        QLabel#muted {{ color: {t.muted}; }}
        QLabel#title {{ font-size: 20px; font-weight: 700; }}
        QLabel#section {{ font-weight: 600; color: {t.accent}; }}
        QLabel#amount, QLabel#net {{ font-size: 16px; font-weight: 600; }}
        QLabel#net {{ color: {t.accent}; }}
        QFrame#card {{ background: {t.low}; border: 1px solid {t.line}; border-radius: {radius}px; }}
        QPushButton, QLineEdit, QComboBox {{ background: {t.panel}; border: 1px solid {t.rim};
            padding: 5px 9px; border-radius: {radius}px; min-height: 18px; }}
        QLineEdit:focus, QPushButton:hover:enabled, QPushButton:focus, QComboBox:focus {{
            border-color: {t.accent}; background: {t.tint}; }}
        QPushButton#save:enabled {{ color: {t.on_solid}; background: {t.solid}; font-weight: 600; }}
        QPushButton:disabled {{ color: {t.disabled}; border-color: {t.line}; background: {t.low}; }}
        QPushButton#delete {{ padding: 0; border: none; background: transparent; color: {t.danger}; }}
        QTableWidget {{ border: 1px solid {t.line}; border-radius: {radius}px; background: {t.panel};
            alternate-background-color: {t.low}; }}
        QHeaderView::section {{ color: {t.muted}; background: {t.low}; padding: 6px 2px;
            border: none; border-bottom: 1px solid {t.line}; }}
        QTableWidget QLineEdit {{ padding: 3px 5px; margin: 2px; }}
        QToolTip {{ font-size: 12px; color: {t.text}; background: {t.panel}; }}
    """


class SettlementDialog(W.QDialog):
    """Pass the original ledger snapshot. Only saving replaces the stored value."""

    def __init__(self, parent, snapshot: dict, settlement: dict | None = None, *, profile: str | None = None):
        super().__init__(parent)
        self._profile = profile
        self.png_buttons = {}
        self.snapshot = deepcopy(snapshot)
        self.theme = t = getattr(parent, "theme", None) or getattr(getattr(parent, "appearance", None), "theme", MAPLE)
        self.setWindowTitle(label("title"))
        self.setObjectName("settlement")
        self.setWindowIcon(symbol("activity", t.accent))
        self.setPalette(t.palette())
        self.setFont(make_ui_font())
        self.setStyleSheet(_style(t))
        self.resize(850, 562)
        self._invalid = self._loading = False
        self.preview = {}
        try:
            self.value = normalize_settlement(settlement)
        except SettlementError:
            self.value, self._invalid = {}, True
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(10)
        outer.addWidget(_text(label("title"), "title"))
        self.intro = _text(label("intro"), "muted", True)
        outer.addWidget(self.intro)
        self._build_wallet(outer)
        self._build_items(outer)
        self._build_totals(outer)
        buttons = W.QHBoxLayout()
        self.clear_button = _button("clear", lambda: self._load({}))
        self.cancel_button = _button("cancel", self.reject)
        self.save_button = _button("save", self._save)
        self.save_button.setObjectName("save")
        buttons.addWidget(self.clear_button)
        buttons.addStretch()
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.save_button)
        outer.addLayout(buttons)
        self._load(self.value, invalid=self._invalid)

    def _build_wallet(self, outer):
        card = W.QFrame()
        card.setObjectName("card")
        row = W.QHBoxLayout(card)
        row.addWidget(_text(label("wallet"), "section"))
        self.mode = W.QComboBox()
        self.mode.setAccessibleName(label("wallet"))
        for kind in ("automatic", "manual_range", "manual_change"):
            self.mode.addItem(label(kind), kind)
        row.addWidget(self.mode)
        self.wallet = W.QStackedWidget()
        change = self.snapshot.get("meso_change")
        observed = label("unobserved") if change is None else label("observed", value=_amount(change, True))
        self.wallet.addWidget(_text(observed, "muted", True))
        self.start_input, self.end_input = _edit("start"), _edit("end")
        self.change_input = _edit("difference")
        self.change_input.setPlaceholderText(label("signed"))
        for fields in ((self.start_input, self.end_input), (self.change_input,)):
            page = W.QWidget()
            line = W.QHBoxLayout(page)
            line.setContentsMargins(4, 0, 0, 0)
            for field in fields:
                with_png = field is not self.change_input and wallet_png_supported(self._profile)
                key = "start" if field is self.start_input else "end"
                caption = _text(label(key + "_short") if with_png else field.accessibleName())
                caption.setBuddy(field)
                line.addWidget(caption)
                line.addWidget(field, 1)
                field.textChanged.connect(self._refresh)
                if with_png:
                    read = _button("png", lambda _=False, key=key: self._read_balance(key))
                    read.setIcon(symbol("camera", self.theme.accent))
                    read.setAccessibleName(label("png_" + key))
                    read.setToolTip(read.accessibleName())
                    self.png_buttons[key] = read
                    line.addWidget(read)
                    field.textEdited.connect(self._wallet_hint)
            self.wallet.addWidget(page)
        row.addWidget(self.wallet, 1)
        outer.addWidget(card)
        self.mode.currentIndexChanged.connect(self.wallet.setCurrentIndex)
        self.mode.currentIndexChanged.connect(self._refresh)
        self.mode.currentIndexChanged.connect(self._wallet_hint)

    def _wallet_hint(self, *_):
        importing = self.png_buttons and self.mode.currentData() == "manual_range"
        self.intro.setStyleSheet("")
        self.intro.setText(label("png_hint" if importing else "intro"))

    def _read_balance(self, key):
        if (self._invalid or key not in self.png_buttons or self.mode.currentData() != "manual_range"
                or not wallet_png_supported(self._profile)):
            return
        selected, _ = W.QFileDialog.getOpenFileName(
            self, label("png_" + key), "", "PNG (*.png *.PNG)", options=W.QFileDialog.Option.DontResolveSymlinks)
        if not selected:
            return
        # Route by the saved report's layout, never by the current game's profile.
        try:
            profile = config.profile_data(self._profile)
            balance = read_wallet_png(profile, Path(selected))
        except (WalletError, ValueError, TypeError, KeyError, OSError) as error:
            reason = str(error) if isinstance(error, WalletError) else "unsupported"
            if reason not in ("unsupported", "invalid_png", "inventory", "unknown_digit", "digit_shape", "overflow"):
                reason = "inventory"
            self.intro.setStyleSheet(f"color: {self.theme.danger}; font-size: 13px;")
            self.intro.setText(label("png_failed", field=label(key), reason=label(reason)))
            return
        field = self.start_input if key == "start" else self.end_input
        field.setText(str(balance))
        field.setFocus()
        self.intro.setStyleSheet("")
        self.intro.setText(label("png_done", field=label(key)))

    def _build_items(self, outer):
        bar = W.QHBoxLayout()
        bar.addWidget(_text(label("items"), "section"))
        bar.addStretch()
        self.add_drop_button = _button("add_drop", lambda: self._add("drops"))
        self.add_cost_button = _button("add_cost", lambda: self._add("consumables"))
        bar.addWidget(self.add_drop_button)
        bar.addWidget(self.add_cost_button)
        outer.addLayout(bar)
        self.table = table = W.QTableWidget(0, 7)
        keys = ("kind", "name", "quantity", "price", "total", "paid", "remove")
        table.setHorizontalHeaderLabels([label(k) for k in keys])
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(39)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setSelectionMode(W.QAbstractItemView.SelectionMode.NoSelection)
        table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        head = table.horizontalHeader()
        head.setMinimumSectionSize(42)
        for i, width in enumerate((70, 170, 90, 120, 124, 100, 68)):
            table.setColumnWidth(i, width)
        head.setSectionResizeMode(1, W.QHeaderView.ResizeMode.Stretch)
        outer.addWidget(table, 1)
        outer.addWidget(_text(label("hint"), "muted", True))

    def _build_totals(self, outer):
        card = W.QFrame()
        card.setObjectName("card")
        grid = W.QGridLayout(card)
        self.metrics = {}
        for col, key in enumerate(("meso_change", "drop_value", "consumption_cost", "net_estimate", "net_per_hour")):
            caption = _text(label(key), "muted")
            amount = _Amount("net" if key.startswith("net_") else "amount")
            self.metrics[key] = amount
            grid.setColumnStretch(col, 1)
            grid.addWidget(caption, 0, col)
            grid.addWidget(amount, 1, col)
        outer.addWidget(card)
        self.status = _text("", "status", True)
        outer.addWidget(self.status)

    def _load(self, data, *, invalid=False):
        self._loading, self._invalid = True, invalid
        self.table.setRowCount(0)
        self.mode.setCurrentIndex(1 if data.get("meso_start") is not None else
                                  2 if data.get("meso_change") is not None else 0)
        for field, key in ((self.start_input, "meso_start"), (self.end_input, "meso_end"),
                           (self.change_input, "meso_change")):
            field.setText("" if data.get(key) is None else str(data[key]))
        for key in ("drops", "consumables"):
            for entry in data.get(key, ()):
                self._add(key, entry)
        self._loading = False
        self._wallet_hint()
        self._refresh()

    def _add(self, kind, entry=None):
        row = self.table.rowCount()
        if row >= MAX_ITEMS:
            return
        if kind == "drops" and not self._loading:
            row = next((i for i in range(row) if self.table.cellWidget(i, 0).property("kind") != kind), row)
        entry = entry or {}
        self.table.insertRow(row)
        category = _text(label(kind), "section" if kind == "drops" else "muted")
        category.setProperty("kind", kind)
        category.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name = _edit("name", entry.get("name"))
        quantity = _edit("quantity", entry.get("quantity", 1))
        price = _edit("price", entry.get("unit_price"))
        amount = _Amount()
        amount.setAlignment(Qt.AlignmentFlag.AlignCenter)
        paid = W.QCheckBox()
        paid.setAccessibleName(label("paid"))
        paid.setToolTip(label("hint"))
        paid.setChecked(entry.get("in_wallet", False))
        wrapper = W.QWidget()
        center = W.QHBoxLayout(wrapper)
        center.setContentsMargins(0, 0, 0, 0)
        center.addWidget(paid, 0, Qt.AlignmentFlag.AlignCenter)
        remove = W.QPushButton("×")
        remove.setAccessibleName(label("remove"))
        remove.setToolTip(label("remove"))
        remove.setObjectName("delete")
        remove.setAutoDefault(False)
        for col, widget in enumerate((category, name, quantity, price, amount, wrapper, remove)):
            self.table.setCellWidget(row, col, widget)
        remove.clicked.connect(lambda: self._remove(remove))
        for field in (name, quantity, price):
            field.textChanged.connect(self._refresh)
        paid.toggled.connect(self._refresh)
        if not self._loading:
            self.table.scrollTo(self.table.model().index(row, 1))
            name.setFocus()
            self._refresh()

    def _remove(self, button):
        for row in range(self.table.rowCount()):
            if self.table.cellWidget(row, 6) is button:
                self.table.removeRow(row)
                break
        self._refresh()

    def _record(self):
        if self._invalid:
            raise SettlementError()
        raw = dict(drops=[], consumables=[])
        if self.mode.currentData() == "manual_range":
            raw.update(meso_start=_number(self.start_input, "range"), meso_end=_number(self.end_input, "range"))
        elif self.mode.currentData() == "manual_change":
            raw["meso_change"] = _number(self.change_input, "change")
        for row in range(self.table.rowCount()):
            kind, name, quantity, price, _, check = (self.table.cellWidget(row, c) for c in range(6))
            line = dict(name=name.text(), quantity=_number(quantity, "quantity", row=row+1),
                        unit_price=_number(price, "price", row=row+1, optional=True),
                        in_wallet=check.findChild(W.QCheckBox).isChecked())
            raw[kind.property("kind")].append(line)
        return normalize_settlement(raw)

    def _refresh(self):
        if self._loading:
            return
        can_add = self.table.rowCount() < MAX_ITEMS and not self._invalid
        self.add_drop_button.setEnabled(can_add)
        self.add_cost_button.setEnabled(can_add)
        self.mode.setEnabled(not self._invalid)
        for row in range(self.table.rowCount()):
            total = self.table.cellWidget(row, 4)
            try:
                count, price = (_number(self.table.cellWidget(row, col), "invalid") for col in (2, 3))
                text = _amount(count*price) if count > 0 and price >= 0 else "—"
            except SettlementError:
                text = "—"
            total.display(text)
        try:
            data = self._record()
            self.preview = apply_settlement(self.snapshot, data)
        except SettlementError as error:
            self.preview = {}
            key = error.reason
            if key in ("name", "quantity", "price"):
                key = "line_error"
            message = label(key if key in _TEXT else "invalid", n=error.row or MAX_ITEMS)
            color = self.theme.danger
            self.save_button.setEnabled(False)
        else:
            state = self.preview["settlement_status"] if data else "empty"
            message = label(state, extra=_amount(self.preview.get("added_drop_value")),
                            cost=_amount(self.preview.get("deducted_cost")))
            if state == "complete" and (self.preview["unpriced_quantity"] or self.preview["unpriced_drop_quantity"]):
                message += " " + label("included")
            color = self.theme.warn if state in ("wallet_missing", "wallet_gap", "unpriced") else self.theme.muted
            self.save_button.setEnabled(True)
        self.status.setText(message)
        self.status.setStyleSheet(f"color: {color}; font-size: 13px;")
        for key, widget in self.metrics.items():
            value = _amount(self.preview.get(key), key == "meso_change" or key.startswith("net_"))
            widget.display(value)

    def _save(self):
        if self.save_button.isEnabled():
            self.value = self._record()
            self.accept()
