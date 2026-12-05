# MSAP (MapleStoryAutoPilot) Agent Guidelines & Engineering Rules

## 核心设计法则：全链路版本解耦原则 (Version Decoupling Principle)

> **最高约束**：
> 严禁盲目断言或预设任何游戏模板、UI组件、坐标、颜色阈值或交互机制在不同游戏版本间天然通用！
> 尤其是即将上线的 **MSCW (MapleStory Classic Worlds)**，客户端在 UI、机制、系统生态上存在重大变动，所有具体参数与视觉资产必须等待正式上线抓取实机后确认。

---

### 1. 变量与配置隔离 (Profile-First Configuration)
- **零硬编码 (Zero Hardcoding)**：
  - 严禁在 Python 代码中硬编码进程名、窗口标题、分辨率坐标、血条/蓝条像素切片、小地图边界、HSV 阈值或按键绑定。
  - 所有版本相关变量必须统一定义在 `config/profiles/{profile_name}.yaml`（如 `classic_cn.yaml`、`mscw.yaml`）。
- **动态 Profile 切换**：
  - 系统核心通过 `config.switch_profile(profile_name)` 平滑切换运行环境，切换过程不得污染用户持久化配置。

### 2. 视觉资产分层与隔离 (Template & Asset Architecture)
- **严禁假设通用机制**：
  - 即使看似“标准”的系统机制（例如符文解轮 Rune、组队按钮 Party、登录按钮 Login、掉落物标记），在不同引擎版本（Unity vs 原版）、不同定制服、或 MSCW 正式服中，其渲染精度、UI 设计、交互流程均可能存在巨大差异。
- **目录资产划分规范**：
  - `assets/templates/profiles/{profile_name}/`：各客户端版本的专属实机采集模板（如怀旧服 `classic_cn/`、正式服 `mscw/`）。
  - `assets/templates/legacy/`：旧参考项目（如 Artale 或旧客户端）的历史遗留资产，仅作为逆向与算法开发的参考基准，不得直接被业务核心作为默认通用模板引用。
  - 未经正式服实机验证的机制模板，禁止直接放入全局共享区。

### 3. 行为与逻辑可插拔 (Pluggable Mechanics)
- **能力契约与策略模式 (Strategy Pattern)**：
  - 解轮算法（Rune Solver）、小地图追踪器（Minimap Tracker）、巡航路线（Routines）、职业指令集（Command Books）必须基于抽象接口开发。
  - 当新版本客户端出现全新机制或变体时，通过新增/替换对应的策略实现，而不得在通用流程中堆砌 `if-else` 分支。

### 4. 稳健的资源寻址与防御性设计 (Defensive Asset Resolution)
- 资源查找遵循清晰的回退层级：
  `Profile 专属目录` -> `用户指定目录` -> `优雅报错/安全降级`。
- 若目标版本缺失某项关键模板（例如 MSCW 尚未采集小地图模板），系统必须安全上报降级提示，禁止静默崩溃或盲目套用错误版本的模板导致误操作。

---

### 5. 界面排版规范 (Minimum UI Font Size >= 12px)
- **全局最小字号红线 (`>= 12px`)**：
  - 所有 GUI 文本（包括主窗口、独立工具 `buff_app`、表格、日志、提示标签、按钮、输入框与 Tooltip）**严格禁止使用小于 `12px`（或等效 `< 9pt`）的字体**。
  - 新增或修改样式表时，所有 `font-size` 必须明确不低于 `12px`；编程式创建字体统一使用 `src/gui/theme.py` 提供的 `make_ui_font()` / `clamp_font_px()`（底层通过 `setPixelSize` 强制遵循 `MIN_UI_FONT_PX = 12`）。
  - 每次调整 UI 后须保持 `tests/test_gui.py` 中的字号底线自动化回归测试通过。
