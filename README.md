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
