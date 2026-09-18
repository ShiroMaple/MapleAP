"""
Interactive YAML settings hierarchy editor with live update and persistence.
"""

from __future__ import annotations
from typing import Any, Dict
from src.core.config import config
from src.core.event_bus import event_bus
from src.core.i18n import i18n, tr, LanguageChangedEvent
from src.gui.qt_compat import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)


class SettingsWidget(QWidget):
    """Dynamic tree view for browsing, editing, and persisting configuration options."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._init_ui()
        self.retranslate_ui()
        event_bus.subscribe(LanguageChangedEvent, lambda _: self.retranslate_ui())

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Header controls
        ctrl_layout = QHBoxLayout()

        # Language switcher
        self.lbl_lang = QLabel()
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("Auto (跟随系统 / OS)", "auto")
        self.combo_lang.addItem("简体中文", "zh_CN")
        self.combo_lang.addItem("繁體中文", "zh_TW")
        self.combo_lang.addItem("English", "en_US")

        # Set initial combo selection
        current_cfg_lang = config.get("system.language", "auto")
        idx = self.combo_lang.findData(current_cfg_lang)
        if idx >= 0:
            self.combo_lang.setCurrentIndex(idx)
        self.combo_lang.currentIndexChanged.connect(self._on_lang_combo_changed)

        ctrl_layout.addWidget(self.lbl_lang)
        ctrl_layout.addWidget(self.combo_lang)
        ctrl_layout.addSpacing(20)

        self.btn_reload = QPushButton()
        self.btn_reload.clicked.connect(self._on_reload)
        self.btn_save = QPushButton()
        self.btn_save.clicked.connect(self._on_save)

        ctrl_layout.addWidget(self.btn_reload)
        ctrl_layout.addWidget(self.btn_save)
        ctrl_layout.addStretch()
        layout.addLayout(ctrl_layout)

        # Settings Tree
        self.tree = QTreeWidget()
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.tree)

    def retranslate_ui(self) -> None:
        """Refresh static texts when language changes."""
        self.lbl_lang.setText(tr("labels.language"))
        self.btn_reload.setText(tr("buttons.reload_defaults"))
        self.btn_save.setText(tr("buttons.save_config"))

        # Synchronize combo selection without triggering change handler
        self.combo_lang.blockSignals(True)
        current_code = config.get("system.language", "auto")
        idx = self.combo_lang.findData(current_code)
        if idx >= 0:
            self.combo_lang.setCurrentIndex(idx)
        self.combo_lang.blockSignals(False)

        headers = tr("settings_tree.headers")
        if isinstance(headers, list) and len(headers) == 2:
            self.tree.setHeaderLabels(headers)
        else:
            self.tree.setHeaderLabels(["Configuration Key", "Value"])

        self.populate_tree()

    def _on_lang_combo_changed(self) -> None:
        selected_code = self.combo_lang.currentData()
        if not selected_code:
            return

        if selected_code == "auto":
            config.set("system.language", "auto")
            config.save_user_config()
            target = i18n.detect_system_language()
            i18n.set_language(target)
        else:
            i18n.set_language(selected_code)

    def populate_tree(self) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        raw_cfg = config.raw
        self._add_dict_nodes(self.tree, "", raw_cfg)
        self.tree.expandAll()
        self.tree.blockSignals(False)

    def _add_dict_nodes(self, parent_item: Any, prefix: str, data: Dict[str, Any]) -> None:
        for k, v in data.items():
            full_path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                item = QTreeWidgetItem(parent_item, [k, ""])
                item.setData(0, 32, full_path)
                self._add_dict_nodes(item, full_path, v)
            else:
                item = QTreeWidgetItem(parent_item, [k, str(v)])
                item.setData(0, 32, full_path)
                from src.gui.qt_compat import Qt
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if column == 1:
            full_path = item.data(0, 32)
            if not full_path:
                return

            new_val_str = item.text(1).strip()
            # Type casting heuristic
            if new_val_str.lower() == "true":
                typed_val: Any = True
            elif new_val_str.lower() == "false":
                typed_val = False
            elif new_val_str.isdigit():
                typed_val = int(new_val_str)
            else:
                try:
                    typed_val = float(new_val_str)
                except ValueError:
                    typed_val = new_val_str

            config.set(full_path, typed_val)

    def _on_reload(self) -> None:
        config.reload()
        self.populate_tree()

    def _on_save(self) -> None:
        if config.save_user_config():
            QMessageBox.information(self, "Success", tr("settings_tree.save_success"))
        else:
            QMessageBox.warning(self, "Error", tr("settings_tree.save_error"))
