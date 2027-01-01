"""Preview portable profile changes before explicitly applying or undoing them."""
from __future__ import annotations

from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Thread

from src.core.i18n import i18n
from src.core.profile_archive import ArchiveError, ProfileArchive
from src.gui.patrol_theme import MAPLE, symbol
from src.gui.qt_compat import Qt, QtCore, QtGui, QtWidgets as W, Signal
from src.gui.theme import make_ui_font


_TEXT = {
    "title": ("角色档案与迁移", "角色檔案與移轉", "Character profiles and backups"),
    "subtitle": ("角色形象、键位、巡航范围、私有模板和外观",
                 "角色外觀、按鍵、巡航範圍、私人範本與介面樣式",
                 "Character samples, bindings, patrol areas, custom templates and appearance"),
    "export": ("导出备份", "匯出備份", "Export backup"),
    "directory": ("选择旧版目录", "選擇舊版目錄", "Choose old folder"),
    "zip": ("选择备份 ZIP", "選擇備份 ZIP", "Choose backup ZIP"),
    "undo": ("预览上次变更的恢复", "預覽還原上次變更", "Preview undo"),
    "none": ("暂无可恢复的自动备份", "尚無可還原的自動備份", "No automatic backup yet"),
    "source": ("来源", "來源", "Source"),
    "pick": ("请选择旧版程序所在目录或 MapleAP 备份文件",
             "請選擇舊版程式所在目錄或 MapleAP 備份檔",
             "Select the old app folder or a MapleAP backup"),
    "preview": ("变更预览", "變更預覽", "Preview"),
    "counts": ("{files} 个文件  ·  {characters} 份角色资料", "{files} 個檔案  ·  {characters} 份角色資料",
               "{files} files  ·  {characters} character profiles"),
    "stats": ("新增 {new}  ·  冲突 {conflicts}  ·  已相同 {same}  ·  移除 {remove}",
              "新增 {new}  ·  衝突 {conflicts}  ·  已相同 {same}  ·  移除 {remove}",
              "{new} new  ·  {conflicts} conflicts  ·  {same} identical  ·  {remove} removals"),
    "empty": ("选择来源后，可逐项核对档案", "選擇來源後，可逐項核對檔案", "Choose a source to review each file"),
    "scope": ("日志、录像、截图、本机性能和观测设置留在原设备。请在新设备上重新选择外部地图文件。",
              "記錄檔、錄影、截圖、本機效能和觀測設定留在原裝置。請在新裝置上重新選擇外部地圖檔。",
              "Logs, recordings, screenshots, performance and monitoring settings stay local. Select external map files again on the new device."),
    "optional": ("导入和导出可选", "匯入及匯出可選", "Optional for import and export"),
    "appearance": ("外观偏好", "外觀偏好", "Appearance"),
    "appearance_note": ("如旧版外观文件无法读取，可取消勾选后迁移其余档案。",
                        "如舊版外觀檔案無法讀取，可取消勾選後移轉其餘檔案。",
                        "If the old appearance file is unreadable, uncheck to migrate the other files."),
    "wallet": ("钱包标识与数字校准", "錢包標識與數字校準", "Wallet label and digit calibration"),
    "history": ("收益历史与结算", "收益歷史與結算", "Run history and settlements"),
    "history_note": ("收益历史含余额和手填物品，每批最多 500 轮、16 MiB。备份未加密，请妥善保管。",
                     "收益歷史含餘額和手填物品，每批最多 500 輪、16 MiB。備份未加密，請妥善保管。",
                     "History includes wallet balances and item names. Limit 500 runs and 16 MiB. Keep the unencrypted ZIP private."),
    "history_limit": ("收益历史超过 500 轮或 16 MiB。请取消勾选收益历史后重试。",
                      "收益歷史超過 500 輪或 16 MiB。請取消勾選收益歷史後再試。",
                      "History exceeds 500 runs or 16 MiB. Uncheck history and try again."),
    "wallet_invalid": ("钱包校准已损坏或与当前布局不符。请取消勾选后重试。",
                       "錢包校準已損壞或與目前配置不符。請取消勾選後再試。",
                       "Wallet calibration is invalid or incompatible. Uncheck wallet digits and try again."),
    "history_invalid": ("收益记录或结算明细不一致、未完成或不受支持。请取消勾选后重试。",
                        "收益紀錄或結算明細不符、未完成或不受支援。請取消勾選後再試。",
                        "A report or settlement is incomplete, invalid or incompatible. Uncheck history and try again."),
    "no_files": ("所选范围内没有可迁移的档案。", "所選範圍內沒有可移轉的檔案。", "No files match these choices."),
    "report": ("收益记录", "收益紀錄", "Run report"),
    "settlement": ("结算明细", "結算明細", "Settlement"),
    "digits": ("钱包校准", "錢包校準", "Wallet digits"),
    "protected": ("锁定保留", "鎖定保留", "Protected"),
    "protected_note": ("已锁定 {n} 项。矛盾的数字校准及同编号不同内容的记录与明细不会被覆盖。",
                       "已鎖定 {n} 項。互有矛盾的數字校準、同編號不同內容的紀錄與明細不會被覆蓋。",
                       "{n} protected. Conflicting digit labels and different runs with the same ID and their items are never replaced."),
    "runs": ("{n} 轮", "{n} 輪", "{n} runs"),
    "privacy": ("备份 ZIP 含个人资料、未经加密，请妥善保存。仅导入可信来源的档案。",
                "備份 ZIP 內含個人資料、未經加密，請妥善保存。僅匯入可信來源的檔案。",
                "The ZIP contains unencrypted private data. Keep it safe and import only from trusted sources."),
    "action": ("操作", "操作", "Action"),
    "category": ("类别", "類別", "Category"),
    "path": ("相对路径", "相對路徑", "Relative path"),
    "character": ("角色形象", "角色外觀", "Portrait"),
    "draft": ("角色草稿", "角色草稿", "Draft"),
    "templates": ("私有模板", "私人範本", "Templates"),
    "bounds": ("巡航标注", "巡航標記", "Patrol area"),
    "settings": ("偏好设置", "偏好設定", "Preferences"),
    "new": ("新增", "新增", "Add"),
    "conflicts": ("保留本机", "保留本機", "Keep local"),
    "unchanged": ("已相同", "已相同", "Identical"),
    "remove": ("移除新增项", "移除新增項目", "Remove addition"),
    "replace": ("覆盖本机", "覆蓋本機", "Replace local"),
    "rollback": ("还原", "還原", "Revert"),
    "overwrite": ("用导入值覆盖本机冲突项", "以匯入值覆蓋本機衝突項", "Replace conflicting local values"),
    "keep": ("默认保留本机冲突项。写入前将自动备份现有档案。",
             "預設保留本機衝突項。寫入前將自動備份現有檔案。",
             "Conflicts keep local files by default. An automatic backup is made before writing."),
    "replace_hint": ("将覆盖冲突项，保留其他角色与键位布局。写入前会自动备份。",
                     "將覆蓋衝突項，保留其他角色與按鍵配置。寫入前會自動備份。",
                     "Conflicts will be replaced after a backup. Other characters and keyboard layouts are preserved."),
    "undo_hint": ("恢复按上次变更的实际范围进行，不受勾选项影响。将先备份，再还原旧值并移除当时新增且未修改的文件。",
                  "還原依照上次變更的實際範圍，不受勾選項目影響。會先備份，再還原舊值並移除當時新增且未修改的檔案。",
                  "Undo ignores optional checkboxes. After a fresh backup, it restores previous values and removes unchanged additions."),
    "apply": ("导入 {n} 项", "匯入 {n} 項", "Import {n}"),
    "restore": ("恢复 {n} 项", "還原 {n} 項", "Undo {n}"),
    "close": ("关闭", "關閉", "Close"),
    "busy": ("正在校验和处理档案，请稍候…", "正在驗證與處理檔案，請稍候…", "Checking and processing files…"),
    "saved": ("已导出 {n} 个文件。请妥善保管备份。",
              "已匯出 {n} 個檔案。請妥善保管備份。", "Exported {n} files. Keep the backup private."),
    "done": ("已写入 {n} 项，移除 {removed} 项。原档案已自动备份。请重新启动 MapleAP 并核对键位。",
             "已寫入 {n} 項，移除 {removed} 項。原檔案已自動備份。請重新啟動 MapleAP 並核對按鍵。",
             "Wrote {n} files and removed {removed}. Previous data was backed up. Restart MapleAP and verify the bindings."),
    "same": ("本机档案无需修改。", "本機檔案無須變更。", "Local files already match."),
    "error": ("无法处理档案，请检查来源、文件完整性和读写权限。",
              "無法處理檔案，請檢查來源、檔案完整性及讀寫權限。",
              "Check the source, file integrity and permissions before trying again."),
    "changed": ("文件已变化，请重新预览。", "檔案已變更，請重新預覽。", "Files changed. Preview again before applying."),
    "exists": ("请使用新的 ZIP 文件名。", "請使用新的 ZIP 檔名。", "Choose a new ZIP file name."),
    "failed": ("部分档案未能回滚，请保留自动备份，检查权限后重启并核对档案。",
               "部分檔案未能復原，請保留自動備份，檢查權限後重新啟動並核對檔案。",
               "Rollback was incomplete. Keep the automatic backup, check permissions and restart to review your files."),
}


def label(key, **fields):
    return _TEXT[key][{"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)].format(**fields)


def _text(text, name="", wrap=False):
    widget = W.QLabel(text)
    widget.setObjectName(name)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    return widget


def _button(key, callback):
    button = W.QPushButton(label(key))
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    return button


def _style(t):
    radius = 3 if t.pixel else 8
    return f"""
        QDialog#archiveDialog {{ background: {t.panel}; color: {t.text}; }}
        QLabel, QCheckBox, QPushButton, QTableWidget, QLineEdit, QHeaderView::section {{
            color: {t.text}; font-size: 13px; }}
        QLabel#title {{ font-size: 20px; font-weight: 700; }}
        QLabel#muted, QLabel#status {{ color: {t.muted}; }}
        QLabel#counts {{ font-weight: 600; color: {t.accent}; }}
        QLabel#icon {{ background: {t.tint}; border-radius: {radius}px; }}
        QFrame#sourceBox, QFrame#empty {{ border: 1px solid {t.line}; border-radius: {radius}px;
            background: {t.low}; }}
        QLineEdit {{ color: {t.muted}; border: none; background: transparent; }}
        QPushButton {{ background: {t.panel}; border: 1px solid {t.rim}; padding: 5px 12px;
            border-radius: {radius}px; min-height: 19px; }}
        QPushButton:hover:enabled, QPushButton:focus {{ border-color: {t.accent}; color: {t.accent};
            background: {t.tint}; }}
        QPushButton#apply:enabled {{ color: {t.on_solid}; background: {t.solid}; font-weight: 600; }}
        QPushButton:disabled {{ background: {t.low}; color: {t.disabled}; border-color: {t.line}; }}
        QTableWidget {{ border: 1px solid {t.line}; border-radius: {radius}px; background: {t.panel};
            alternate-background-color: {t.low}; selection-background-color: {t.tint};
            selection-color: {t.text}; }}
        QHeaderView::section {{ color: {t.muted}; background: {t.low}; padding: 6px 4px;
            border: none; border-bottom: 1px solid {t.line}; }}
        QTableWidget::item {{ padding-left: 6px; padding-right: 6px; }}
        QToolTip {{ font-size: 12px; color: {t.text}; background: {t.panel}; }}
    """


class _Result(QtCore.QObject):
    done = Signal(object)


def _work(signals, operation):
    try:
        result = operation()
    except ArchiveError as exc:
        result = exc
    except Exception:
        result = ArchiveError("")
    try:
        signals.done.emit(result)
    except RuntimeError:
        pass  # The application has already destroyed its Qt objects.


class ArchiveDialog(W.QDialog):
    """Import, export and restore. A write ends the dialog so the host can exit."""

    def __init__(self, parent, runtime_root: Path):
        super().__init__(parent)
        self.changed = False
        self.store = ProfileArchive(runtime_root)
        self.plan = self.source = self._job = None
        self._signals = _Result(self)
        self._signals.done.connect(self._complete, Qt.ConnectionType.QueuedConnection)
        self.theme = t = getattr(getattr(parent, "appearance", None), "theme", MAPLE)
        self.setObjectName("archiveDialog")
        self.setWindowTitle(label("title"))
        self.setWindowIcon(symbol("layers", t.accent))
        self.setPalette(t.palette())
        self.setFont(make_ui_font())
        self.setStyleSheet(_style(t))
        self.resize(800, 580)
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(12)
        header = W.QHBoxLayout()
        icon = _text("", "icon")
        icon.setPixmap(self.windowIcon().pixmap(26, 26))
        icon.setFixedSize(42, 42)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(icon)
        titles = W.QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(_text(label("title"), "title"))
        titles.addWidget(_text(label("subtitle"), "muted", True))
        header.addLayout(titles, 1)
        self.export_button = _button("export", self._export)
        self.export_button.setToolTip(label("privacy"))
        header.addWidget(self.export_button)
        outer.addLayout(header)

        source_box = W.QFrame()
        source_box.setObjectName("sourceBox")
        source_layout = W.QVBoxLayout(source_box)
        source_layout.setContentsMargins(12, 10, 12, 8)
        choices = W.QHBoxLayout()
        self.folder_button = _button("directory", self._folder)
        self.zip_button = _button("zip", self._zip)
        self.restore_button = _button("undo", self._undo)
        choices.addWidget(self.folder_button)
        choices.addWidget(self.zip_button)
        choices.addStretch()
        choices.addWidget(self.restore_button)
        source_layout.addLayout(choices)
        scopes = W.QHBoxLayout()
        scopes.addWidget(_text(label("optional"), "muted"))
        self.include_wallet = W.QCheckBox(label("wallet"))
        self.include_history = W.QCheckBox(label("history"))
        self.include_appearance = W.QCheckBox(label("appearance"))
        self.include_appearance.setChecked(True)
        self.include_appearance.setToolTip(label("appearance_note"))
        for box in (self.include_appearance, self.include_wallet, self.include_history):
            box.toggled.connect(self._scope_changed)
            scopes.addWidget(box)
        scopes.addStretch()
        source_layout.addLayout(scopes)
        self.history_note = _text(label("history_note"), "muted", True)
        self.history_note.hide()
        source_layout.addWidget(self.history_note)
        self.path = W.QLineEdit()
        self.path.setReadOnly(True)
        self.path.setPlaceholderText(label("pick"))
        self.path.setAccessibleName(label("source"))
        source_layout.addWidget(self.path)
        outer.addWidget(source_box)

        summary = W.QHBoxLayout()
        self.counts = _text(label("preview"), "counts")
        self.stats = _text("", "muted")
        summary.addWidget(self.counts)
        summary.addStretch()
        summary.addWidget(self.stats)
        outer.addLayout(summary)
        self.stack = W.QStackedWidget()
        empty = W.QFrame()
        empty.setObjectName("empty")
        body = W.QVBoxLayout(empty)
        body.setContentsMargins(32, 16, 32, 16)
        body.addStretch()
        for key in ("empty", "scope"):
            line = _text(label(key), "counts" if key == "empty" else "muted", True)
            line.setAlignment(Qt.AlignmentFlag.AlignCenter)
            body.addWidget(line)
        body.addStretch()
        self.stack.addWidget(empty)
        self.table = W.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([label(k) for k in ("action", "category", "path")])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        head = self.table.horizontalHeader()
        head.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        head.setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(1, W.QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(2, W.QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.stack.addWidget(self.table)
        outer.addWidget(self.stack, 1)
        self.status = _text(label("privacy"), "status", True)
        outer.addWidget(self.status)
        bottom = W.QHBoxLayout()
        self.overwrite = W.QCheckBox(label("overwrite"))
        self.overwrite.toggled.connect(self._options)
        self.overwrite.hide()
        bottom.addWidget(self.overwrite)
        bottom.addStretch()
        self.close_button = _button("close", self.reject)
        self.apply_button = W.QPushButton(label("apply", n=0))
        self.apply_button.setObjectName("apply")
        self.apply_button.setAutoDefault(False)
        self.apply_button.clicked.connect(self._apply)
        bottom.addWidget(self.close_button)
        bottom.addWidget(self.apply_button)
        outer.addLayout(bottom)
        self._controls()

    def _controls(self):
        idle = not self._job
        for widget in (self.folder_button, self.zip_button, self.export_button, self.close_button,
                       self.include_appearance, self.include_wallet, self.include_history, self.overwrite):
            widget.setEnabled(idle)
        self.apply_button.setEnabled(False)
        self.restore_button.setEnabled(False)
        if idle:
            try:
                backup = self.store.latest_backup()
            except ArchiveError:
                backup = None
            self.restore_button.setEnabled(backup is not None)
            self.restore_button.setToolTip(backup.name if backup else label("none"))
            self._options()

    def _scope(self):
        result = {name: True for name, button in (("include_wallet", self.include_wallet),
                                                  ("include_history", self.include_history)) if button.isChecked()}
        if not self.include_appearance.isChecked():
            result["include_appearance"] = False
        return result

    def _scope_changed(self):
        self.history_note.setVisible(self.include_history.isChecked())
        if self.source and not self._job and (self.plan or {}).get("kind") != "rollback":
            self.preview(self.source)

    def _folder(self):
        folder = W.QFileDialog.getExistingDirectory(
            self, label("directory"), str(self.store.root.parent),
            W.QFileDialog.Option.ShowDirsOnly | W.QFileDialog.Option.DontResolveSymlinks)
        if folder:
            self.preview(Path(folder))

    def _zip(self):
        file, _ = W.QFileDialog.getOpenFileName(
            self, label("zip"), str(self.store.root.parent), "MapleAP (*.zip)",
            options=W.QFileDialog.Option.DontResolveSymlinks)
        if file:
            self.preview(Path(file))

    def _undo(self):
        try:
            backup = self.store.latest_backup()
        except ArchiveError:
            backup = None
        if backup:
            self.preview(backup)
        else:
            self.status.setText(label("none"))

    def _export(self):
        name = "MapleAP-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".zip"
        file, _ = W.QFileDialog.getSaveFileName(
            self, label("export"), str(self.store.root.parent / name), "MapleAP (*.zip)",
            options=W.QFileDialog.Option.DontConfirmOverwrite | W.QFileDialog.Option.DontResolveSymlinks)
        if file:
            path = Path(file if file.lower().endswith(".zip") else file+".zip")
            self._start("export", partial(self.store.export, path, **self._scope()))

    def preview(self, path):
        if not self._job:
            self.source, self.plan = Path(path), None
            self.path.setText(str(self.source))
            self.stack.setCurrentIndex(0)
            self.table.setRowCount(0)
            self.apply_button.setText(label("apply", n=0))
            self.overwrite.setChecked(False)
            self.overwrite.hide()
            self.counts.setText(label("preview"))
            self.stats.clear()
            self._start("preview", partial(self.store.preview, self.source, **self._scope()))

    def _start(self, job, callback):
        self._job = job
        self.status.setText(label("busy"))
        self._controls()
        try:
            Thread(target=_work, args=(self._signals, callback), name="MapleAP-Profiles").start()
        except RuntimeError:
            self._complete(ArchiveError(""))

    def _complete(self, result):
        job, self._job = self._job, None
        if isinstance(result, ArchiveError):
            if result.changed:
                self.changed = True
                W.QMessageBox.warning(self, self.windowTitle(), label("failed"))
                self.accept()
                return
            if job != "export":
                self.plan = None
                self.stack.setCurrentIndex(0)
                self.table.setRowCount(0)
                self.apply_button.setText(label("apply", n=0))
                self.overwrite.hide()
                self.counts.setText(label("preview"))
                self.stats.clear()
            self._controls()
            text = str(result)
            self.status.setText(text if i18n.current_language == "zh_CN" and text else label(result.reason))
            return
        if job == "preview":
            self.plan = result
            self._populate()
        self._controls()
        if job == "export":
            self.status.setText(label("saved", n=result["files"]))
        elif job == "apply":
            if not (result["written"] or result["removed"]):
                self.status.setText(label("same"))
                return
            self.changed = True
            W.QMessageBox.information(self, self.windowTitle(),
                                      label("done", n=result["written"], removed=result["removed"]))
            self.accept()

    def _populate(self):
        plan = self.plan
        counts = label("counts", files=plan["files"], characters=plan["characters"])
        if plan["reports"]:
            counts += "  ·  " + label("runs", n=plan["reports"])
        self.counts.setText(counts)
        self.stats.setText(label("stats", new=len(plan["new"]), conflicts=len(plan["conflicts"]),
                                 same=len(plan["unchanged"]), remove=len(plan["remove"])))
        self.overwrite.setVisible(bool(plan["conflicts"]) and plan["kind"] != "rollback")
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(plan["files"])
        row = 0
        for key in ("conflicts", "protected", "remove", "new", "unchanged"):
            for name in plan[key]:
                section = {"local_characters": "character", "characters": "draft",
                           "local_templates": "templates", "classic_cn": "templates", "maps": "bounds", "wallet": "digits",
                           "efficiency": "settlement" if name.endswith(".items.json") else "report"
                           }.get(name.split("/")[1], "settings")
                for col, text in enumerate((label(key), label(section), name)):
                    item = W.QTableWidgetItem(text)
                    item.setToolTip(name)
                    if col == 0:
                        color = {"new": self.theme.good, "remove": self.theme.danger,
                                 "protected": self.theme.warn}.get(key, self.theme.muted)
                        item.setForeground(QtGui.QColor(color))
                    self.table.setItem(row, col, item)
                row += 1
        self.table.setUpdatesEnabled(True)
        self.stack.setCurrentIndex(1)
        self.table.scrollToTop()

    def _options(self):
        plan = self.plan
        if not plan or self._job:
            return
        undo = plan["kind"] == "rollback"
        replace = self.overwrite.isChecked()
        n = len(plan["new"]) + len(plan["remove"]) + (len(plan["conflicts"]) if undo or replace else 0)
        for row in range(len(plan["conflicts"])):
            item = self.table.item(row, 0)
            item.setText(label("rollback" if undo else "replace" if replace else "conflicts"))
            item.setForeground(QtGui.QColor(self.theme.warn if undo or replace else self.theme.info))
        message = label("undo_hint" if undo else "replace_hint" if replace else "keep")
        if plan["protected"]:
            message += " " + label("protected_note", n=len(plan["protected"]))
        self.status.setText(message)
        self.apply_button.setText(label("restore" if undo else "apply", n=n))
        self.apply_button.setEnabled(n > 0)

    def _apply(self):
        if not self.plan or self._job or not self.apply_button.isEnabled():
            return
        if self.plan["kind"] == "rollback":
            operation = partial(self.store.restore, self.source, token=self.plan["token"])
        else:
            operation = partial(self.store.apply, self.source, overwrite=self.overwrite.isChecked(),
                                token=self.plan["token"], **self._scope())
        self._start("apply", operation)

    def reject(self):
        if not self._job:
            super().reject()

    def closeEvent(self, event):
        if self._job:
            event.ignore()
        else:
            super().closeEvent(event)
