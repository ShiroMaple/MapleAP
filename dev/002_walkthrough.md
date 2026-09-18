# MaplePilot 多语言本地化（i18n）架构升级与验证报告

## 1. 任务背景与完成概述

在完成 GUI 图形化控制台修复之后，为了满足国际化与跨语言用户群体（简体中文、繁體中文、English）的使用需求，我们在 MaplePilot 体系中设计并实施了**双层深度本地化架构（Dual-Layer Localization Architecture）**：
1. **界面多语言（UI Localization）**：提供 `zh_CN`（简体中文）、`zh_TW`（繁體中文）与 `en_US`（English）三种语言字典，支持 OS 系统语言自动探测识别，并在「设置」选项卡中提供热切换下拉选框，所有修改实时生效并自动持久化写入用户配置 `config/config_user.yaml`。
2. **游戏视觉资产语言路由（Game Vision Template Routing）**：针对 Unity / Artale 客户端不同语言版本的登录按钮、确认弹窗等图像差异，提供自动根据当前语言后缀（如 `_cn.png`、`_eng.png`）解析匹配的模板加载接口。

---

## 2. 核心实现与架构设计

| 层次/模块 | 核心文件与链接 | 实现亮点 |
| :--- | :--- | :--- |
| **翻译字典** | [zh_CN.yaml](file:///g:/CodeSpace/MapleAP/resources/i18n/zh_CN.yaml)<br>[zh_TW.yaml](file:///g:/CodeSpace/MapleAP/resources/i18n/zh_TW.yaml)<br>[en_US.yaml](file:///g:/CodeSpace/MapleAP/resources/i18n/en_US.yaml) | 独立 YAML 结构化字典，支持点分层级键检索（如 `tabs.monitor`、`settings.general.language`）。 |
| **i18n 核心单例** | [i18n.py](file:///g:/CodeSpace/MapleAP/src/core/i18n.py) | 基于 `locale.getdefaultlocale()` 自动探测系统区域；支持点分键查找与缺省后备（Fallback）；提供 `get_game_asset_suffix()` 动态映射视觉资产后缀。 |
| **GUI 响应式热重绘** | [main_window.py](file:///g:/CodeSpace/MapleAP/src/gui/main_window.py)<br>[routine_editor.py](file:///g:/CodeSpace/MapleAP/src/gui/routine_editor.py)<br>[settings_widget.py](file:///g:/CodeSpace/MapleAP/src/gui/settings_widget.py) | 各组件实现 `retranslate_ui()` 接口，统一监听 `LANGUAGE_CHANGED` 全局事件，无须重启窗口即可完成所有 Label、Button、Tab Title、Table Header 与 ComboBox 的全量刷新。 |
| **持久化与安全保护** | [config.py](file:///g:/CodeSpace/MapleAP/src/core/config.py)<br>[session.py](file:///g:/CodeSpace/MapleAP/src/safety/session.py) | 语言变更即时保存至 `config_user.yaml`；视觉会话看门狗与自动重连模块自动使用当前语言模板。 |

---

## 3. 界面实机渲染展示

````carousel
![简体中文界面](file:///C:/Users/shiro/.gemini/antigravity-ide/brain/dd4b635f-a7ce-40da-a7e7-227387b5e9fe/gui_zh_CN.png)
<!-- slide -->
![繁體中文界面](file:///C:/Users/shiro/.gemini/antigravity-ide/brain/dd4b635f-a7ce-40da-a7e7-227387b5e9fe/gui_zh_TW.png)
<!-- slide -->
![English Settings Tab](file:///C:/Users/shiro/.gemini/antigravity-ide/brain/dd4b635f-a7ce-40da-a7e7-227387b5e9fe/gui_en_US_settings.png)
````

---

## 4. 自动化测试与质量验证

针对本次多语言重构，我们新增了专门的 [test_i18n.py](file:///g:/CodeSpace/MapleAP/tests/test_i18n.py) 单元测试，并全面升级了 [test_gui.py](file:///g:/CodeSpace/MapleAP/tests/test_gui.py) 的热重绘与交互断言。

执行 `python -m pytest tests/ -v`，全套 **22 项自动化测试 100% 全部通过**（耗时 3.74s）：
- `tests/test_i18n.py`:
  - `test_i18n_translation_keys` ✅（验证 3 种语言键值一致性与后备机制）
  - `test_i18n_language_switching` ✅（验证动态语言切换与事件派发）
  - `test_game_asset_suffix` ✅（验证视觉模板语言后缀路由）
- `tests/test_gui.py`:
  - `test_main_window_instantiation` ✅（验证窗口初始化、Canvas 监视器绘制）
  - `test_main_window_language_switch` ✅（验证运行时在 `zh_CN`、`zh_TW`、`en_US` 间热切换时 UI 组件文本同步刷新）
- `tests/test_core_and_input.py` (5 项测试全部通过) ✅
- `tests/test_navigation_and_combat.py` (4 项测试全部通过) ✅
- `tests/test_safety.py` (3 项测试全部通过) ✅
- `tests/test_vision.py` (4 项测试全部通过) ✅

---

## 5. 快速上手

启动 GUI 界面并体验多语言：
```powershell
python src/main.py
```
- 进入界面的「设置 / Settings」选项卡。
- 在「界面语言 / Language」下拉选框中自由切换：
  - **简体中文** (`zh_CN`)
  - **繁體中文** (`zh_TW`)
  - **English** (`en_US`)
- 切换后界面将即时重绘，无需重启，且设置会自动保存至 `config/config_user.yaml`。
