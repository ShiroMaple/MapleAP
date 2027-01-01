"""Offline performance comparison for the patrol console. Never persists options."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import sys
from threading import Event, Thread
from time import monotonic

from src.core.i18n import i18n
from src.core.paths import get_bundle_root, is_frozen
from src.core.patrol_performance import PRESETS, STAGES, benchmark as _local, offline_request, preset
from src.gui.patrol_theme import MAPLE, symbol
from src.gui.qt_compat import Qt, QtCore, QtWidgets as W, Signal
from src.gui.theme import make_ui_font


# A 24-trial diagnostic still works via the public API. The interactive
# comparison uses enough samples to separate P99 from the slowest result.
_TRIALS = 100


_TEXT = {
    "title": ("本机性能检测", "本機效能檢測", "Local performance check"),
    "intro": ("离线对比三个档位，选用合适的画面处理设置。", "離線比較三種模式，選用適合的畫面處理設定。",
              "Compare three profiles offline and choose how to process frames."),
    "current": ("当前 · {name}", "目前 · {name}", "Current · {name}"),
    "balanced": ("均衡", "均衡", "Balanced"),
    "low": ("低占用", "低負載", "Low usage"),
    "performance": ("性能优先", "效能優先", "Performance"),
    "sample": ("检测样本", "檢測樣本", "Sample"),
    "synthetic": ("合成画面", "合成畫面", "Synthetic"),
    "use_synthetic": ("用合成画面", "用合成畫面", "Use synthetic"),
    "recording": ("录像目录", "錄影資料夾", "Recording folder"),
    "image": ("本地图片", "本機圖片", "Local image"),
    "files": ("图片", "圖片", "Images"),
    "start": ("开始检测", "開始檢測", "Run check"),
    "again": ("重新检测", "重新檢測", "Run again"),
    "stop": ("取消检测", "取消檢測", "Stop check"),
    "running": ("正在测量画面匹配、预览和片段编码…", "正在測量畫面比對、預覽與片段編碼…",
                "Measuring image matching, preview and clip encoding…"),
    "cancelling": ("正在取消…", "正在取消…", "Stopping…"),
    "cancelled": ("检测已取消。", "檢測已取消。", "Check cancelled."),
    "failed": ("无法完成检测。请换一张有效图片或使用合成画面。", "無法完成檢測。請改用有效圖片或合成畫面。",
               "Check failed. Choose another image or use the synthetic sample."),
    "ready": ("可直接选择档位，也可先检测。检测期间只读取本地样本。", "可直接選擇模式，也可先檢測。檢測期間只讀取本機樣本。",
              "Choose a profile now or run a check. Only local samples are read."),
    "recommend": ("推荐", "建議", "Suggested"),
    "latency": ("匹配耗时更低", "比對耗時較低", "Lower matching latency"),
    "efficiency": ("耗时接近，CPU 用时更少", "耗時接近，CPU 用時較少", "Similar latency with less CPU time"),
    "default": ("综合表现接近，建议使用均衡档", "整體表現接近，建議使用均衡模式", "No clear advantage over Balanced"),
    "basis": ("{source} · {frames} 张 · 每档 {count} 次", "{source} · {frames} 張 · 每種模式 {count} 次",
              "{source} · {frames} {unit} · {count} trials per profile"),
    "fallback": ("未找到可用录像帧，已改用合成画面", "找不到可用的錄影畫面，已改用合成畫面",
                 "No usable frames found. Used the synthetic sample"),
    "p95": ("匹配耗时 P95", "比對耗時 P95", "Matching P95"),
    "stage_match": ("匹配", "比對", "Match"),
    "stage_preview": ("预览", "預覽", "Preview"),
    "stage_encode": ("编码", "編碼", "JPEG"),
    "isolated": ("已按各档线程上限检测", "已依各模式的執行緒上限測試", "Tested with separate thread caps"),
    "shared": ("未能单独测试 OpenCV 上限，各档共用现有设置", "無法單獨測試 OpenCV 上限，所有模式共用現有設定",
               "Could not test separate OpenCV limits. All profiles used current settings"),
    "p95_help": ("该环节约 95% 的耗时不超过此值，越低越好。", "此步驟約 95% 的耗時不超過此值，越低越好。",
                 "About 95% of trials finish this step within this time. Lower is better."),
    "percentiles_help": ("P50 为中间值。每档采样少于 100 次时，P99 为最大值。",
                         "P50 為中間值。每種模式取樣少於 100 次時，P99 為最大值。",
                         "P50 is the midpoint. With fewer than 100 trials, P99 equals the maximum."),
    "cpu": ("CPU 用时", "CPU 用時", "CPU time"),
    "cpu_help": ("每次匹配、预览和片段编码的进程 CPU 总用时，按各线程累加。", "每次比對、預覽與片段編碼的處理程序 CPU 總用時，按各執行緒累加。",
                 "Mean process CPU time across threads for a match, a preview and one JPEG."),
    "stage_match_help": ("画面转换、任务调度与匹配", "畫面轉換、工作排程與比對", "Conversion, dispatch and matching"),
    "stage_preview_help": ("缩放、压缩及生成预览数据", "縮放、壓縮與產生預覽資料", "Resize, compress and prepare preview data"),
    "stage_encode_help": ("仅编码一张片段图片，不含写盘", "僅編碼一張片段圖片，不含寫入磁碟", "One incident JPEG, excluding disk I/O"),
    "threads": ("视觉 / OpenCV", "視覺 / OpenCV", "Vision / OpenCV"),
    "threads_help": ("视觉线程数与 OpenCV 上限。完成检测后显示实测设置。",
                     "視覺執行緒數與 OpenCV 上限。完成檢測後顯示實測設定。",
                     "Vision workers and OpenCV cap. Results show the settings actually measured."),
    "preview": ("预览上限", "預覽上限", "Preview cap"),
    "quality": ("片段画质", "片段畫質", "Clip quality"),
    "scope": ("每档 {count} 次。仅测图片处理，不含采集与操作，结果会随本机负载波动。",
              "每種模式 {count} 次。僅測圖片處理，不含擷取與操作，結果會隨本機負載變化。",
              "{count} trials per profile. Image processing only, excluding capture and actions. Results vary with system load."),
    "close": ("关闭", "關閉", "Close"),
    "apply": ("应用档位", "套用模式", "Apply profile"),
}


def label(key, **fields):
    column = {"zh_CN": 0, "zh_TW": 1}.get(i18n.current_language, 2)
    return _TEXT[key][column].format(**fields)


class _Signals(QtCore.QObject):
    progress = Signal(int, int, int)
    result = Signal(int, object)


def _isolated(request, cancel, progress):
    """Use only the application itself and private pipes, never a shell or a file."""
    process = QtCore.QProcess()
    process.setWorkingDirectory(get_bundle_root())
    process.setStandardErrorFile(QtCore.QProcess.nullDevice())
    args = (["--offline-performance"] if is_frozen()
            else ["-B", "-E", "-s", "-m", "src.core.patrol_performance"])
    try:
        process.start(sys.executable, args)
        if not process.waitForStarted(5000):
            return None
        if process.write(request) != len(request):
            return None
        process.closeWriteChannel()
        deadline, pending, size = monotonic()+90, bytearray(), 0
        report, done = None, -1
        total = len(PRESETS)*json.loads(request)["samples"]
        while True:
            if cancel.is_set():
                return {"cancelled": True}
            if monotonic() > deadline:
                raise TimeoutError("Offline check timed out")
            if process.state() != QtCore.QProcess.ProcessState.NotRunning:
                process.waitForReadyRead(40)
            chunk = bytes(process.readAllStandardOutput())
            size += len(chunk)
            if size > 65536:
                raise ValueError("Oversized response")
            pending.extend(chunk)
            while b"\n" in pending:
                line, _, pending = pending.partition(b"\n")
                message = json.loads(line.decode("ascii"))
                if done < total and message == {"progress": [done+1, total]}:
                    done += 1
                    progress(done, total)
                    if cancel.is_set():
                        return {"cancelled": True}
                elif done == total and report is None and set(message) == {"report"}:
                    report = message["report"]
                else:
                    raise ValueError("Invalid response")
            if process.state() == QtCore.QProcess.ProcessState.NotRunning:
                break
        # A missing pipe on windowed builds may use the ordinary local path.
        # Never re-decode a sample in the GUI process after a native crash.
        if process.exitStatus() != QtCore.QProcess.ExitStatus.NormalExit:
            raise RuntimeError("Offline process stopped")
        if not size and process.exitCode() == 1:
            return None
        if (process.exitCode() or pending or not report or report.get("isolated") is not True
                or report.get("recommended") not in PRESETS or set(report["results"]) != set(PRESETS)
                or report["source"] not in ("image", "recording", "synthetic")
                or report["reason"] not in ("latency", "default", "efficiency")):
            raise ValueError("Invalid offline result")
        return report
    finally:
        if process.state() != QtCore.QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(3000)


def benchmark(source, *, cancel, progress):
    if cancel.is_set():
        return {"cancelled": True}
    result = _isolated(offline_request(source, _TRIALS), cancel, progress)
    if result is None:
        result = _local(source, samples=_TRIALS, cancel=cancel, progress=progress)
    return result


def _run(signals, token, source, cancel):
    """No dialog reference or Qt widget access is held by this thread."""
    try:
        report = benchmark(source, cancel=cancel,
                           progress=lambda done, total: signals.progress.emit(token, done, total))
    except Exception:
        report = None
    try:
        signals.result.emit(token, report)
    except RuntimeError:
        pass  # Parent was destroyed while a native image operation was finishing.


def _label(text, role="", *, wrap=False):
    item = W.QLabel()
    item.setObjectName(role)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setText(text)
    item.setWordWrap(wrap)
    return item


def _button(text, callback):
    button = W.QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    return button


class _Card(W.QFrame):
    """A keyboard-accessible radio option with directly comparable measurements."""

    def __init__(self, key, group):
        super().__init__()
        self.setObjectName("choice")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.options = options = preset(key)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(14, 13, 14, 14)
        body.setSpacing(7)
        head = W.QHBoxLayout()
        self.radio = W.QRadioButton(label(key))
        group.addButton(self.radio)
        self.radio.toggled.connect(self._style)
        self.badge = _label(label("recommend"), "badge")
        self.badge.hide()
        head.addWidget(self.radio)
        head.addStretch()
        head.addWidget(self.badge)
        body.addLayout(head)
        body.addSpacing(4)
        headline = W.QHBoxLayout()
        self.value = _label("—", "value")
        metric = _label(label("p95"), "muted")
        metric.setToolTip(label("p95_help"))
        headline.addWidget(self.value)
        headline.addStretch()
        headline.addWidget(metric)
        body.addLayout(headline)
        self.bar = W.QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setFixedHeight(5)
        self.bar.setTextVisible(False)
        self.bar.setToolTip(label("p95_help"))
        body.addWidget(self.bar)
        metrics = W.QGridLayout()
        metrics.setHorizontalSpacing(5)
        metrics.setVerticalSpacing(5)
        self.cells = {}
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for column, name in enumerate(("ms", "P50", "P95", "P99")):
            tag = _label(name, "muted")
            tag.setToolTip(label("p95_help" if name == "P95" else "percentiles_help"))
            if column:
                tag.setAlignment(right)
                metrics.setColumnStretch(column, 1)
            metrics.addWidget(tag, 0, column)
        for index, stage in enumerate(STAGES, start=1):
            title = _label(label("stage_"+stage), "muted")
            title.setToolTip(label("stage_"+stage+"_help"))
            metrics.addWidget(title, index, 0)
            self.cells[stage] = {}
            for column, q in enumerate((50, 95, 99), start=1):
                cell = _label("—")
                cell.setAlignment(right)
                cell.setMinimumWidth(30)
                cell.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
                metrics.addWidget(cell, index, column)
                self.cells[stage][f"p{q}_ms"] = cell
        body.addLayout(metrics)
        self.fields = {}
        settings = {
            "threads": f"{options.vision_workers} / {options.opencv_threads}",
            "preview": f"{1/options.preview_interval:g} Hz · {options.preview_max_edge} px",
            "quality": f"{options.incident_quality} / 100",
        }
        for key in ("cpu", *settings):
            if key == "threads":
                rule = W.QFrame()
                rule.setObjectName("rule")
                rule.setFixedHeight(1)
                body.addWidget(rule)
            line = W.QHBoxLayout()
            name = _label(label(key), "muted")
            field = _label(settings.get(key, "—"))
            if key + "_help" in _TEXT:
                name.setToolTip(label(key + "_help"))
                field.setToolTip(name.toolTip())
            line.addWidget(name)
            line.addStretch()
            line.addWidget(field)
            self.fields[key] = field
            body.addLayout(line)
        body.addStretch()
        self.update_metrics()

    def _style(self, selected):
        self.setProperty("picked", selected)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.radio.click()
        super().mouseReleaseEvent(event)

    def update_metrics(self, data=None, maximum=1., recommended=False):
        self.badge.setVisible(recommended)
        self.bar.setValue(round(1000 * data["p95_ms"] / maximum) if data else 0)
        self.value.setText(f"{data['p95_ms']:.1f} ms" if data else "—")
        stages = data.get("stages", {"match": data}) if data else {}
        for stage, columns in self.cells.items():
            for field, cell in columns.items():
                value = stages.get(stage, {}).get(field)
                cell.setText((f"{value:.2f}" if value < 10 else f"{value:.1f}") if value is not None else "—")
                cell.setToolTip(f"{value:.3f} ms" if value is not None else "")
        self.fields["cpu"].setText(f"{data['cpu_ms']:.1f} ms" if data else "—")
        threads = data.get("opencv_threads", self.options.opencv_threads) if data else self.options.opencv_threads
        self.fields["threads"].setText(f"{self.options.vision_workers} / {threads}")


class PerformanceDialog(W.QDialog):
    """A draft profile is committed only via Apply. Closing cancels the current check."""

    def __init__(self, parent, current: str, source: Path | None = None):
        super().__init__(parent)
        self.selected = preset(current).name
        self.source = None
        self.report = None
        self._token = 0
        self._cancel = None
        self._signals = _Signals(self)
        self._signals.progress.connect(self._step, Qt.ConnectionType.QueuedConnection)
        self._signals.result.connect(self._complete, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(self._dismiss)
        t = getattr(getattr(parent, "appearance", None), "theme", MAPLE)
        self.setWindowTitle(label("title"))
        self.setWindowIcon(symbol("activity", t.accent))
        self.setObjectName("performanceDialog")
        self.setPalette(t.palette())
        self.setFont(make_ui_font())
        self.setStyleSheet(_style(t))
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        header = W.QHBoxLayout()
        icon = _label("", "icon")
        icon.setPixmap(symbol("activity", t.accent).pixmap(26, 26))
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFixedSize(42, 42)
        header.addWidget(icon)
        titles = W.QVBoxLayout()
        titles.setSpacing(1)
        titles.addWidget(_label(label("title"), "title"))
        titles.addWidget(_label(label("intro"), "muted"))
        header.addLayout(titles, 1)
        header.addWidget(_label(label("current", name=label(self.selected)), "badge"),
                         0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(header)

        tools = W.QFrame()
        tools.setObjectName("samples")
        source_box = W.QVBoxLayout(tools)
        source_box.setContentsMargins(14, 11, 14, 10)
        source_box.setSpacing(7)
        row = W.QHBoxLayout()
        sample = W.QVBoxLayout()
        sample.setSpacing(2)
        sample.addWidget(_label(label("sample"), "muted"))
        self.source_label = _label("", "sampleName")
        self.source_label.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        self.source_label.setMinimumWidth(110)
        self.source_label.installEventFilter(self)
        sample.addWidget(self.source_label)
        row.addLayout(sample, 1)
        self.synthetic = _button(label("use_synthetic"), lambda: self._set_source(None))
        self.folder = _button(label("recording"), self._pick_folder)
        self.image = _button(label("image"), self._pick_image)
        self.run_button = _button(label("start"), self._run_or_cancel)
        self.run_button.setObjectName("start")
        self.run_button.setIcon(symbol("activity", t.accent))
        for button in (self.synthetic, self.folder, self.image, self.run_button):
            row.addWidget(button)
        source_box.addLayout(row)
        self.progress = W.QProgressBar()
        self.progress.setFixedHeight(5)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        source_box.addWidget(self.progress)
        self.status = _label("", "muted", wrap=True)
        source_box.addWidget(self.status)
        layout.addWidget(tools)

        self.group = W.QButtonGroup(self)
        self.cards = {}
        comparison = W.QHBoxLayout()
        comparison.setSpacing(10)
        for key in PRESETS:
            card = _Card(key, self.group)
            self.cards[key] = card
            comparison.addWidget(card, 1)
        self.cards[self.selected].radio.setChecked(True)
        layout.addLayout(comparison, 1)

        footer = W.QHBoxLayout()
        footer.addWidget(_label(label("scope", count=_TRIALS), "muted", wrap=True), 1)
        self.close_button = _button(label("close"), self.reject)
        self.apply_button = _button(label("apply"), self._apply)
        self.apply_button.setObjectName("primary")
        footer.addWidget(self.close_button)
        footer.addWidget(self.apply_button)
        layout.addLayout(footer)
        self._set_source(Path(source) if source is not None else None)
        self.resize(808, 562)

    def _pick_folder(self):
        value = W.QFileDialog.getExistingDirectory(self, label("recording"))
        if value:
            self._set_source(Path(value))

    def _pick_image(self):
        value, _ = W.QFileDialog.getOpenFileName(self, label("image"), "", label("files") + " (*.png *.jpg *.jpeg)")
        if value:
            self._set_source(Path(value))

    def _set_source(self, source):
        if self._cancel is not None:
            return
        self.source = source
        self.synthetic.setVisible(source is not None)
        self.source_label.setToolTip(escape(str(source)) if source is not None else "")
        self._elide_source()
        self._clear()
        self._status(label("ready"))
        self.run_button.setText(label("start"))

    def _elide_source(self):
        name = self.source.name if self.source is not None else label("synthetic")
        self.source_label.setText(self.source_label.fontMetrics().elidedText(
            name or str(self.source), Qt.TextElideMode.ElideMiddle, max(110, self.source_label.width())))

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.Resize and watched is self.source_label:
            self._elide_source()
        return super().eventFilter(watched, event)

    def _clear(self):
        self.report = None
        self.progress.setValue(0)
        for card in self.cards.values():
            card.update_metrics()

    def _status(self, text, *, error=False):
        self.status.setText(text)
        self.status.setProperty("error", error)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _busy(self, busy):
        for widget in (self.folder, self.image, self.synthetic, self.apply_button):
            widget.setEnabled(not busy)
        self.run_button.setEnabled(True)
        self.run_button.setText(label("stop" if busy else "again"))

    def _run_or_cancel(self):
        if self._cancel is not None:
            self._cancel.set()
            self._status(label("cancelling"))
            self.run_button.setEnabled(False)
            return
        self._clear()
        self._busy(True)
        self._status(label("running"))
        self._token += 1
        self._cancel = Event()
        self.destroyed.connect(self._cancel.set)
        try:
            Thread(target=_run, args=(self._signals, self._token, self.source, self._cancel),
                   name="PatrolOfflineCheck", daemon=False).start()
        except RuntimeError:
            self._complete(self._token, None)

    def _step(self, token, done, total):
        if token == self._token and self._cancel is not None and not self._cancel.is_set():
            self.progress.setRange(0, total)
            self.progress.setValue(done)

    def _complete(self, token, data):
        if token != self._token or self._cancel is None:
            return
        cancelled = self._cancel.is_set()
        self._cancel = None
        self._busy(False)
        if cancelled or (data and data["cancelled"]):
            self._clear()
            self._status(label("cancelled"))
            return
        if not data:
            self._clear()
            self._status(label("failed"), error=True)
            return
        self.report = data
        self.progress.setValue(self.progress.maximum())
        maximum = max(.001, *(row["p95_ms"] for row in data["results"].values()))
        for key, card in self.cards.items():
            card.update_metrics(data["results"][key], maximum, key == data["recommended"])
        basis = label("basis", source=label(data["source"]), frames=data["source_frames"],
                      count=data["samples"], unit="frame" if data["source_frames"] == 1 else "frames")
        if self.source is not None and data["source"] == "synthetic":
            basis = label("fallback") + "  ·  " + basis
        mode = label("isolated" if data.get("isolated") else "shared")
        self._status(basis + "    ·    " + mode + "    ·    " + label(data["reason"]))

    def _dismiss(self, *_):
        if self._cancel is not None:
            self._cancel.set()
            self._cancel = None
            self._token += 1
            self._busy(False)
            self._clear()
            self._status(label("cancelled"))

    def _apply(self):
        if self._cancel is None:
            self.selected = next(key for key, card in self.cards.items() if card.radio.isChecked())
            self.accept()


def _style(t):
    r = 2 if t.pixel else 10
    return f"""
        QDialog#performanceDialog {{ background: {t.desk}; color: {t.text}; }}
        QDialog#performanceDialog QLabel, QDialog#performanceDialog QRadioButton {{
            font-size: 13px; color: {t.text}; background: transparent; border: 0; }}
        QDialog#performanceDialog QLabel#title {{ font-size: 21px; font-weight: 700; }}
        QDialog#performanceDialog QLabel#value {{ font-size: 22px; font-weight: 700; color: {t.accent}; }}
        QDialog#performanceDialog QLabel#muted {{ color: {t.muted}; font-size: 12px; }}
        QDialog#performanceDialog QLabel#error, QDialog#performanceDialog QLabel#muted[error="true"] {{ color: {t.danger}; }}
        QDialog#performanceDialog QFrame#rule {{ background: {t.line}; border: 0; }}
        QDialog#performanceDialog QFrame#samples, QDialog#performanceDialog QFrame#choice {{
            background: {t.panel}; border: 1px solid {t.line}; border-radius: {r}px; }}
        QDialog#performanceDialog QFrame#choice[picked="true"] {{
            border: 1px solid {t.accent}; background: {t.panel}; }}
        QDialog#performanceDialog QRadioButton, QDialog#performanceDialog QLabel#sampleName {{
            font-weight: 700; font-size: 14px; }}
        QDialog#performanceDialog QRadioButton::indicator {{
            width: 12px; height: 12px; border-radius: {1 if t.pixel else 7}px;
            background: {t.panel}; border: 1px solid {t.rim}; }}
        QDialog#performanceDialog QRadioButton::indicator:checked {{
            background: {t.solid}; border-color: {t.solid}; }}
        QDialog#performanceDialog QLabel#badge, QDialog#performanceDialog QLabel#icon {{
            background: {t.tint}; color: {t.accent}; border-radius: {r//2}px; font-weight: 700; }}
        QDialog#performanceDialog QLabel#badge {{ padding: 3px 6px; font-size: 12px; }}
        QDialog#performanceDialog QProgressBar {{
            background: {t.line}; border: 0; border-radius: 2px; }}
        QDialog#performanceDialog QProgressBar::chunk {{ background: {t.solid}; border-radius: 2px; }}
        QDialog#performanceDialog QPushButton {{
            color: {t.accent}; background: {t.panel}; font-size: 13px; padding: 7px 12px;
            border: 1px solid {t.rim}; border-radius: {r//2}px; }}
        QDialog#performanceDialog QPushButton:hover {{ border-color: {t.accent}; background: {t.tint}; }}
        QDialog#performanceDialog QPushButton#start {{ background: {t.tint}; font-weight: 700; }}
        QDialog#performanceDialog QPushButton#primary {{
            background: {t.solid}; color: {t.on_solid}; border-color: {t.solid}; font-weight: 700; }}
        QDialog#performanceDialog QPushButton:disabled, QDialog#performanceDialog QPushButton#primary:disabled {{
            color: {t.disabled}; border-color: {t.line}; background: {t.low}; }}
    """
