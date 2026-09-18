# 🍁 MaplePilot

> **专为基于 Unity 引擎的 MapleStory Worlds（如 Artale 等世界）打造的下一代工业级自动化框架。**

本项目以 **[auto-maple](file:///g:/CodeSpace/MapleAP/reference/auto-maple)** 的多线程组件化、虚拟机/解释器架构（Routine + CommandBook + QuadTree/A*）为核心骨架，深度融合 **[MapleStoryAutoLevelUp](file:///g:/CodeSpace/MapleAP/reference/MapleStoryAutoLevelUp)** 在 Artale 游戏生态中的成熟闭环（独立喝药、血条读取、小地图特征、掉线重登、防封换频），并吸收 **[maplestory-worlds-automation](file:///g:/CodeSpace/MapleAP/reference/maplestory-worlds-automation)** 的现代轻量深度学习（YOLOv8-Nano / ONNX Runtime）目标检测能力。

---

## ✨ 核心特性

- 🧠 **混合分层视觉感知系统 (Hybrid Perception)**
  - **小地图与血条**：纯 CPU 极速 OpenCV 模板匹配与 HSV 区域二值化，毫秒级响应，开销微乎其微。
  - **怪物与动态目标**：集成 `ONNX Runtime` 驱动的轻量 **YOLOv8-Nano** 模型，精准识别形变怪物、掉落物品与 NPC。
  - **智能符文解题**：HSV 色彩过滤与模板匹配多重验证，自动识别 4 方向箭头序列并模拟输入解谜。

- ⚡ **拟人化跨平台硬件级输入 (Humanized DirectInput)**
  - **Windows 原生支持**：使用 `user32.dll` `SendInput` 发送底层 **DirectInput 硬件扫描码（ScanCode）**，有效穿透 Unity 窗口捕获。
  - **拟人化抖动引擎**：按键时长（`down_time`）与操作间歇遵循正态分布（Gaussian Distribution）随机微抖动，打破机械节奏，降低特征检测风险。
  - **跨平台适配**：封装统一的抽象基类，Windows 与 macOS 均可平滑运行。

- 🗺️ **双模态导航与动作编排系统 (Dual-Mode Navigation)**
  - **声明式 Routine 引擎**：支持 CSV 脚本定义（`Point`, `Label`, `Jump`, `Setting`, `Wait`），逻辑与表现彻底解耦。
  - **空间四叉树与 A\* 寻路**：自主学习地图运动拓扑，利用 A* 启发式搜索自动规划平台间最优连贯路径。
  - **动态猎杀插队 (Dynamic Hunting Hook)**：巡航沿途检测到视距内怪物时支持局部微偏航击杀，完成后平滑复轨继续巡航。
  - **插件化 CommandBook**：每个职业技能连招独立成包，动态反射加载，新增职业无需修改任何引擎代码。

- 🛡️ **全套自主防护闭环 (Autonomous Safeguards)**
  - **独立血蓝守护线程 (`HealthMonitor`)**：20Hz 独立后台循环，一旦血量/蓝量跌破阈值立即插队补药。
  - **他人防封告警 (`Notifier`)**：小地图检测到其他玩家时支持警报、进入“怯场模式（模拟真人失误）”及超时自动换频。
  - **防卡死看门狗 (`Watchdog`)**：长时间无位移自动触发脱困脱困机动（反向跳跃、按键释放）。
  - **掉线自动重连 (`SessionManager`)**：支持连续运行时间上限限制与客户端重登弹窗自动点击。

- 🖥️ **双模态用户界面 (PyQt6/PySide6 GUI & Headless CLI)**
  - **现代暗色桌面客户端**：包含实时视觉感知画板（绘制小地图、YOLO 框、血条）、可视化路线编辑器、YAML 参数动态树与日志控制台。
  - **无界面静默模式 (`--no-gui`)**：适合后台、多开或低功耗挂机，支持全局热键（`Insert` 启动/停止、`Pause` 暂停）。
  - **多语言国际化 (i18n)**：原生支持简体中文（`zh_CN`）、繁體中文（`zh_TW`）和英语（`en_US`），支持系统语言自适应、运行时零重启热切换与游戏多语言视觉模板自动路由。

---

## 🏛️ 系统整体架构

MaplePilot 采用**事件驱动、松耦合、多线程分层架构**，设计目标是保证高帧率视觉感知的实时性、战斗巡航的灵活性，以及安全守护策略对游戏异常状态的毫秒级拦截介入。

### 1. 系统分层拓扑架构图

```mermaid
graph TB
    subgraph Client ["🎮 游戏客户端 (Unity / Artale)"]
        GameWin["Unity 窗口客户区 (排除边框/标题栏)"]
        DInput["DirectInput 消息接收队列"]
    end

    subgraph UI_Layer ["🖥️ 表现与交互层 (UI & Presentation)"]
        GUI["MainWindow 暗色控制台"]
        CLI["Headless CLI 终端模式 (--no-gui)"]
        Canvas["DebugCanvas 实时画面感知视窗"]
        Editor["RoutineEditor 路线编排器"]
        I18n["i18n 多语言引擎 (简中 / 繁中 / 英语)"]
    end

    subgraph Core_Bus ["⚡ 核心中枢与总线 (Core Infrastructure)"]
        EventBus["EventBus 线程安全响应式事件总线"]
        Context["AppContext 全局共享运行时上下文"]
        ConfigMgr["ConfigManager (YAML 分层配置与用户覆盖)"]
    end

    subgraph Perception_Layer ["🧠 混合分层视觉感知层 (Vision System)"]
        Capture["ScreenCapturer (Win32 API + MSS 极速捕获)"]
        Minimap["MinimapTracker (OpenCV 模板匹配 + 坐标映射)"]
        Health["HealthReader (HSV 阈值二值化毫秒级血蓝解析)"]
        Yolo["YoloDetector (ONNX Runtime YOLOv8-Nano 动态目标检测)"]
        Rune["RuneSolver (色彩过滤 + 4方向符文序列识别)"]
    end

    subgraph Control_Layer ["🗺️ 决策与导航引擎 (Control & Combat)"]
        Engine["Engine 主协调中枢调度器"]
        Routine["Routine 声明式解释器 (Point / Jump / Wait / Setting)"]
        Planner["A* 寻路规划器 + QuadTree 空间拓扑四叉树"]
        Combat["CombatEngine + 动态猎杀插队策略 (HuntingStrategy)"]
        CommandBook["CommandBook 职业技能插件包 (动态反射装载)"]
    end

    subgraph Safety_Loop ["🛡️ 独立安全守护层 (Autonomous Safeguards)"]
        HealthMonitor["HealthMonitor (独立 20Hz 线程: 毫秒级救急补药)"]
        Notifier["Notifier (他人进图告警 / 怯场模拟 / 超时换频)"]
        Watchdog["Watchdog (坐标卡死看门狗 & 智能脱困)"]
        Session["SessionManager (连续运行时长控制 & 掉线自动重连)"]
    end

    subgraph Input_Layer ["🕹️ 拟人化硬件输入层 (Input Execution)"]
        Controller["InputController 跨平台适配器"]
        WinInput["WindowsDirectInput (ctypes SendInput 硬件扫描码)"]
        Humanizer["Humanizer 拟人化抖动引擎 (高斯正态时序微扰)"]
    end

    %% 交互关联与数据流
    GameWin -->|"零拷贝截屏"| Capture
    Capture -->|"原始画面 BGR"| Perception_Layer
    Perception_Layer -->|"发布感知事件 / 更新上下文"| Core_Bus
    UI_Layer <-->|"状态同步 / 用户交互"| Core_Bus

    Core_Bus -->|"感知状态流"| Control_Layer
    Core_Bus -->|"感知状态流"| Safety_Loop

    Safety_Loop -->|"高优先级抢占 (紧急补药/脱困)"| Controller
    Control_Layer -->|"巡航移动 / 技能释放"| Controller
    Controller --> Humanizer
    Humanizer --> WinInput
    WinInput -->|"硬件级按键脉冲"| DInput
```

---

### 2. 运行时协同与数据流时序图

系统主循环采用**感知-分发-决策-执行**闭环，同时并行运行独立的**安全守护线程**，确保角色在任何时候均受到毫秒级生命保护：

```mermaid
sequenceDiagram
    autonumber
    participant Game as 游戏客户端 (Unity)
    participant Capture as 屏幕捕获 (Capture)
    participant Vision as 混合视觉感知 (Vision)
    participant Bus as 共享上下文与事件总线 (Core)
    participant Safety as 独立守护线程 (Safety 20Hz)
    participant Engine as 导航与战斗引擎 (Engine)
    participant Input as 拟人化输入 (Input)

    loop 每秒 30~60 帧
        Game->>Capture: 捕获 Unity 客户区画面
        Capture->>Vision: 原始画面帧 (BGR)
        par CPU 极速特征
            Vision->>Vision: MinimapTracker 定位角色当前坐标与边界
            Vision->>Vision: HealthReader 计算当前 HP/MP 百分比
        and 异步轻量深度学习
            Vision->>Vision: YOLOv8-Nano 检测视距内怪物/掉落物/玩家
        end
        Vision->>Bus: 更新 AppContext 并派发检测事件
    end

    par 独立高频安全守护循环 (20Hz 并发线程)
        loop 每 50ms 周期
            Bus->>Safety: 读取当前 HP / MP 与环境状态
            alt HP 跌破安全阈值 (紧急情况)
                Safety->>Input: 立即插队发送补药键脉冲
                Input->>Game: DirectInput 扫描码
            else 检测到陌生玩家进图
                Safety->>Bus: 触发他人告警 / 激活怯场模式 / 超时请求换频
            end
        end
    and 主决策巡航与战斗循环 (10~20Hz 引擎线程)
        loop 动作编排与路线追踪
            Bus->>Engine: 读取角色当前坐标与怪物检测结果
            alt 巡航沿途发现视距内怪物 (动态猎杀激活)
                Engine->>Engine: 局部动态偏航: 锁定目标并释放职业连招
                Engine->>Input: 发送位移微调与攻击组合指令
                Input->>Game: 经高斯抖动的按键脉冲
                Engine->>Engine: 怪物清除后平滑复轨继续巡航
            else 正常执行 Routine 脚本步骤
                Engine->>Engine: A* 规划平台间跳转与位移
                Engine->>Input: 执行 Point / Jump / Wait / Setting
                Input->>Game: 硬件级按键输入
            end
        end
    end
```

---

### 3. 六大核心子系统设计与实现详解

#### ① 表现与交互层 (UI & Presentation Layer)
- **双模态无缝切换**：采用 PyQt6/PySide6 编写桌面客户端，内置支持 60FPS 实时绘制的 `DebugCanvas`（实时渲染小地图视窗、YOLO 目标框、玩家坐标与状态条）。同时提供完全无依赖界面的 Headless CLI 模式（`--no-gui`），便于在无桌面服务器或后台挂机。
- **全链路本地化 (i18n)**：内置独立 YAML 结构化字典（`zh_CN`、`zh_TW`、`en_US`），支持根据操作系统区域自动初始化，并在界面设置中提供**无需重启的热重绘切换**。同时将语言后缀路由至底层视觉模版（如 `_cn.png` 与 `_eng.png`），自动适配不同语言客户端界面的细微美术差异。

#### ② 核心中枢与事件总线 (Core Infrastructure)
- **响应式解耦**：基于 `EventBus` 构建发布/订阅机制，视觉层产生新状态后以事件（`PLAYER_MOVED`、`HEALTH_UPDATED`、`STRANGER_DETECTED` 等）对外广播，各业务模块互不强引用。
- **线程安全全局上下文 (`AppContext`)**：作为单例状态容器，保存角色实时坐标、生命魔法状态、运行模式、看门狗心跳等，提供线程安全的原子级读写。
- **分层配置管理 (`ConfigManager`)**：支持点分键（`window.title`、`safety.hp_threshold`）读取，底层采用 YAML 文件持久化，将系统默认值（`config_default.yaml`）与用户运行时修改（`config_user.yaml`）干净隔离。

#### ③ 混合分层视觉感知系统 (Hybrid Perception System)
- **轻重分离的算力架构**：将高频计算（小地图坐标定位、血蓝状态条读取）与目标检测分离：
  - **小地图与坐标**：采用纯 CPU 模板匹配定位小地图左上/右下边界，利用 HSV 色彩掩膜毫秒级提取黄色玩家标记像素质心，开销小于 2ms。
  - **血蓝状态条**：基于固定相对坐标的 HSV 颜色空间二值化与形态学过滤，实时计算白色/红色 HP 和蓝色 MP 填充百分比。
  - **动态目标识别**：集成 ONNX Runtime 驱动的 **YOLOv8-Nano** 轻量模型，单次推理耗时 15~25ms，精准输出视距内怪物（Mob）、掉落物（Item）与 NPC 的包围盒。
  - **符文方向解密**：结合轮廓分析与 4 方向箭头模板（上/下/左/右）交叉比对，秒级完成防挂机符文交互。

#### ④ 决策、寻路与战斗引擎 (Decision & Combat Engine)
- **声明式 Routine 解释器**：通过简洁的 CSV 脚本将地图漫游流程标准化。支持 `Point`（坐标移动）、`Label`/`Jump`（循环与跳转）、`Wait`（延时）、`Setting`（动态修改巡航容差）等原子指令。
- **拓扑四叉树与 A\* 寻路**：自主分析地图平台碰撞拓扑，利用 A* 算法计算跨平台攀爬、跳跃的最优动作序列，彻底摆脱传统机械按键死循环。
- **动态猎杀插队机制 (Dynamic Hunting Hook)**：当角色在前往目标路径点途中，若 YOLO 检测到视线内有密集怪物，可触发局部打怪偏航分支，就地释放职业连招；怪物清空后自动复轨继续巡航。
- **模块化职业技能书 (CommandBook)**：每个职业作为独立的 Python 脚本存放在 `resources/command_books/`，包含专属攻击宏、Buff 技能与被动冷却管理。

#### ⑤ 独立高优先级安全守护闭环 (Autonomous Safeguards)
- **防暴毙守护 (`HealthMonitor`)**：独立 20Hz 高频线程独立运行，不受主战斗线程阻塞影响。一旦血量低于安全阈值，立即插队发送喝药按键，确保生命安全。
- **环境安全与防封检测 (`Notifier`)**：当小地图视野内出现陌生玩家黄点时，系统会立即触发音频报警，并可配置进入“怯场模式”（降低打怪频次、模拟真人失误）；若他人停留超过预设时间，自动执行换频或安全回城。
- **脱困看门狗 (`Watchdog`)**：监控角色位移历史，当判定卡在死角或梯子超过时限时，自动执行随机机动指令（反向跳跃、连续按键释放）实现自愈脱困。
- **会话持久守护 (`SessionManager`)**：管理挂机时长上限与游戏掉线重登检测，自动识别登录/断线提示并模拟重连。

#### ⑥ 底层拟人化硬件输入执行层 (Humanized Input Execution)
- **穿透 Unity 消息队列**：在 Windows 平台采用原生 `ctypes` 调用 Win32 `SendInput`，直接发送 **DirectInput 硬件扫描码（ScanCode）**，彻底解决虚拟按键（VK_CODE）在 Unity 窗口失效或被过滤的问题。
- **拟人化高斯微抖动 (`Humanizer`)**：按键按下持续时间（Down Time）与释放间隔引入高斯正态分布（Gaussian Distribution）随机扰动，模拟真人手指操作的自然节奏与微瑕疵，有效防御服务端按键特征频域检测。

---

## 🚀 快速上手

### 1. 环境准备

推荐使用 **Python 3.10 ~ 3.12**：

```bash
# 克隆/进入项目根目录
cd MapleAP

# 安装依赖项
pip install -r requirements.txt
```

### 2. 系统自检诊断

运行自检命令，检查当前窗口、ONNX 目标检测模型、输入驱动与默认配置是否就绪：

```bash
python src/main.py --test
```

诊断通过后将输出类似以下状态：
```text
============================================================
[MaplePilot] System Diagnostics
============================================================
✅ Python Runtime: 3.12.6 (win32)
✅ YOLOv8 ONNX Model: assets/models/mob_yolov8n.onnx (11.6 MB)
✅ Input Controller: WindowsDirectInput
✅ Default CommandBook: default (4 commands)
✅ Sample Routine: sample (5 components)
============================================================
```

### 3. 启动应用

#### 方式 A：启动现代桌面端 GUI（推荐）
```bash
python src/main.py
```
- 在界面顶部选择当前职业与地图路线；
- 点击 **▶ START (Insert)** 或按下键盘上的 `Insert` 键即可启动/停止；
- 实时视觉视窗可直观查看小地图框、怪物识别框与血条状态。

#### 方式 B：启动无界面 CLI 模式
```bash
# 运行指定路线与职业
python src/main.py --no-gui --job default --routine resources/routines/sample.csv
```

---

## 📁 目录结构与架构分工

```
MapleAP/
├── assets/                       # 视觉资源与模型
│   ├── models/                   # YOLOv8-Nano ONNX 目标检测权重
│   └── templates/                # 小地图定位标记、符文箭头模版等
├── config/                       # 配置文件
│   ├── config_default.yaml       # 基础默认配置（窗口名、按键映射、阈值）
│   └── config_user.yaml          # 用户个性化配置（自动保存与热重载）
├── reference/                    # 归档参考项目（只读历史参考库）
│   ├── MapleStoryAutoLevelUp/
│   ├── auto-maple/
│   └── maplestory-worlds-automation/
├── resources/                    # 扩展插件库
│   ├── command_books/            # 职业连招库（如 default.py, cleric.py）
│   └── routines/                 # 声明式地图路径 CSV 文件
├── src/                          # 核心源码包
│   ├── core/                     # 基础设施（ConfigManager, EventBus, AppContext）
│   ├── capture/                  # 跨平台屏幕捕获层（Windows MSS/Win32, macOS）
│   ├── input/                    # 拟人化键鼠模拟层（DirectInput 扫描码, Humanizer）
│   ├── vision/                   # 混合视觉感知（小地图跟踪, 血条读取, YOLO检测, 符文解密）
│   ├── navigation/               # 导航寻路系统（QuadTree, A*, Routine 解释器）
│   ├── combat/                   # 战斗策略引擎（CommandBook 加载器, 双模态猎杀策略）
│   ├── safety/                   # 守护子系统（独立喝药, 他人告警换频, 看门狗, 重登）
│   ├── gui/                      # PyQt6/PySide6 现代桌面界面
│   ├── engine.py                 # 全局中枢调度协调器
│   └── main.py                   # 启动入口（GUI / CLI / Test）
├── tests/                        # 单元测试集（全套自动化测试）
├── pyproject.toml                # 项目元数据与打包构建配置
└── requirements.txt              # 依赖清单
```

---

## 🛠️ 二次开发与扩展指南

### 1. 新增职业技能连招 (CommandBook)
在 `resources/command_books/` 目录下新建 Python 脚本（例如 `cleric.py`）：
```python
from src.combat.base import Command, Buff

class Key:
    HEAL = "1"
    HOLY_ARROW = "ctrl"
    BLESS = "2"

class Heal(Command):
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.HEAL)

class JobBuff(Buff):
    def __init__(self, input_controller=None):
        super().__init__(interval_seconds=120.0, input_controller=input_controller)
    def cast_buffs(self):
        if self.input_ctrl:
            self.input_ctrl.press(Key.BLESS)
```
系统启动时将自动反射装载，无需配置任何代码即可直接在 Routine 中调用 `heal` 动作。

### 2. 编写地图路线 (Routine)
在 `resources/routines/` 目录下创建 CSV 文件（如 `my_map.csv`）：
```csv
label,start
point,100,80,adjust=False
attack
point,140,80,adjust=False
heal
point,120,60,adjust=True
attack
jump,start
```

---

## 🧪 运行自动化测试

```bash
python -m pytest tests/ -v
```

---

## ⚖️ 许可声明

本项目遵循 MIT 开源许可证。仅用于计算机视觉与自动化技术的学习与学术研究，请遵守相关游戏平台服务协议。
