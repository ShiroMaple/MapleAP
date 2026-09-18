# MapleStory Worlds (Unity/Artale) 现代自动化框架设计与实施计划

## 1. 项目背景与目标

本项目旨在构建一个高工程化、高扩展性、跨平台的 **MapleStory Worlds（以 Unity 引擎驱动的 Artale 等子世界）外部计算机视觉与键鼠自动化机器人框架**。
在设计上，以 **[auto-maple](file:///g:/CodeSpace/MapleAP/reference/auto-maple)** 的多线程组件化、虚拟机/解释器架构（Routine + CommandBook + QuadTree/A*）为核心骨架，深度融合 **[MapleStoryAutoLevelUp](file:///g:/CodeSpace/MapleAP/reference/MapleStoryAutoLevelUp)** 在 Artale 游戏生态中的成熟功能闭环（独立喝药、血条读取、小地图特征、掉线重登、防封换频），并吸收 **[maplestory-worlds-automation](file:///g:/CodeSpace/MapleAP/reference/maplestory-worlds-automation)** 的现代深度学习（YOLOv8-Nano / ONNX Runtime）目标检测能力。

---

## 2. 核心架构设计

### 2.1 整体分层架构图

```mermaid
graph TD
    subgraph UI_Layer [用户交互层 (PySide6 / CLI)]
        GUI[MainWindow 桌面客户端]
        CLI[--no-gui 无界面终端模式]
        DebugCanvas[实时检测 Debug 视窗]
        RoutineEditor[可视化路线与动作编辑器]
    end

    subgraph Core_Bus [核心中枢与上下文]
        Context[AppContext 共享运行时上下文]
        EventBus[EventBus 响应式事件总线]
        ConfigMgr[ConfigManager YAML 分层配置]
    end

    subgraph Perception_Layer [混合分层视觉感知系统 (Vision)]
        Capture[ScreenCapturer 窗口采集 (Windows/macOS)]
        MinimapTracker[小地图与玩家坐标定位 (CV 模板匹配)]
        HealthReader[HP/MP/EXP 状态条采样 (HSV 区域二值化)]
        YoloDetector[YOLOv8-Nano 物体检测 (ONNX Runtime: Mob/Item/NPC)]
        RuneVision[符文箭头识别 (Canny + ONNX 分类器)]
    end

    subgraph Control_Layer [决策控制与导航引擎]
        Navigator[QuadTree + A* 路径规划器]
        RoutineEngine[Routine 解释执行器 (Point/Jump/Label)]
        CommandBook[CommandBook 职业技能抽象与连招系统]
        HuntingHook[近邻怪物诱捕与动态偏航/复轨策略]
    end

    subgraph Safety_Loop [安全防护与独立守护线程 (Safety)]
        HealthMonitor[独立线程: 毫秒级血蓝监控与自动补药]
        Notifier[他人进图告警 / 怯场模式 / 自动换频]
        Watchdog[防卡死移动看门狗]
        Reconnect[掉线识别与自动重登]
    end

    subgraph Input_Layer [拟人化输入执行层 (Input)]
        InputAdapter[InputController 跨平台适配器]
        WinDirectInput[Windows: DirectInput 扫描码 (SendInput)]
        MacInput[macOS: Quartz / pynput]
        JitterEngine[拟人化高斯时序抖动引擎]
    end

    %% 数据与控制流
    UI_Layer <--> Core_Bus
    Capture --> Core_Bus
    Core_Bus --> Perception_Layer
    Perception_Layer --> Control_Layer
    Control_Layer --> Input_Layer
    Perception_Layer --> Safety_Loop
    Safety_Loop --> Input_Layer
```

---

## 3. 详细模块设计与实现规划

### 3.1 工程目录结构

```
g:/CodeSpace/MapleAP/
├── assets/                       # 模板、图标与 ONNX 模型
│   ├── icons/                    # UI 图标
│   ├── templates/                # 小地图定位点、血条、名牌等 CV 模板
│   │   ├── minimap_corner.png
│   │   ├── player_tag.png
│   │   └── party_red_bar.png
│   └── models/                   # 预训练轻量模型
│       ├── mob_yolov8n.onnx      # 怪物检测轻量 ONNX 模型
│       └── rune_arrow.onnx       # 符文箭头方向分类模型
├── config/                       # 配置文件
│   ├── config_default.yaml       # 基础默认配置（窗口名、阈值、按键映射等）
│   ├── config_user.yaml          # 用户覆写配置（不纳入 Git 追踪）
│   └── maps/                     # 地图元数据与怪物绑定
├── reference/                    # 归档参考项目（只读）
├── resources/                    # 扩展资源
│   ├── command_books/            # 职业动作库插件（如 cleric.py, hero.py 等）
│   └── routines/                 # 声明式地图路径 CSV 脚本
├── src/                          # 核心源码包
│   ├── __init__.py
│   ├── main.py                   # 启动入口（解析 CLI 参数并决定启动 GUI 或 CLI）
│   ├── core/                     # 框架核心基础设施
│   │   ├── __init__.py
│   │   ├── context.py            # AppContext 单例与状态封装
│   │   ├── event_bus.py          # 线程安全的事件发布/订阅总线
│   │   └── config.py             # YAML 配置管理器（支持热重载与点分访问）
│   ├── capture/                  # 屏幕捕获抽象与平台实现
│   │   ├── __init__.py
│   │   ├── base.py               # 抽象 BaseCapturer 接口
│   │   ├── windows.py            # Win32 / MSS / PrintWindow 高性能抓取
│   │   └── macos.py              # macOS ScreenCaptureKit / Quartz 抓取
│   ├── input/                    # 拟人化键鼠输入层
│   │   ├── __init__.py
│   │   ├── base.py               # 抽象 BaseInput 接口
│   │   ├── windows.py            # DirectInput 硬件级扫描码 (ctypes SendInput)
│   │   ├── macos.py              # macOS Quartz 模拟
│   │   └── humanizer.py          # 正态分布按键时长与间歇抖动引擎
│   ├── vision/                   # 混合视觉感知系统
│   │   ├── __init__.py
│   │   ├── minimap.py            # 小地图边界锁定与玩家坐标换算
│   │   ├── health.py             # HP/MP/EXP 像素百分比解析
│   │   ├── detector.py           # ONNX Runtime YOLOv8-Nano 目标检测封装
│   │   └── rune_solver.py        # 符文弹窗检测与箭头顺序识别器
│   ├── navigation/               # 路径规划与动作解释
│   │   ├── __init__.py
│   │   ├── quadtree.py           # 四叉树地图拓扑空间索引
│   │   ├── astar.py              # A* 最短路径搜索算法
│   │   ├── routine.py            # Routine 序列管理器与 CSV 解释器
│   │   └── components.py         # Point, Jump, Label, Setting 等元指令
│   ├── combat/                   # 职业技能与战斗抽象
│   │   ├── __init__.py
│   │   ├── base.py               # Command, Buff, Move, Attack 基类
│   │   ├── loader.py             # 动态反射加载 CommandBook 插件
│   │   └── hunting_strategy.py   # 巡航打怪与近距动态偏航击杀编排
│   ├── safety/                   # 安全机制与守护线程
│   │   ├── __init__.py
│   │   ├── health_monitor.py     # 独立后台毫秒级补药守护线程
│   │   ├── notifier.py           # 危险事件、精英怪及其他玩家告警系统
│   │   ├── watchdog.py           # 位置卡滞与动作超时看门狗
│   │   └── session.py            # 断线检测与自动重新登录流程
│   └── gui/                      # PySide6 现代桌面图形界面
│       ├── __init__.py
│       ├── app.py                # Qt Application 启动器与主题加载
│       ├── main_window.py        # 主窗口（集成控制栏、状态看板）
│       ├── debug_canvas.py       # 实时 CV 图像与边界框绘制画布
│       ├── routine_editor.py     # 声明式路线可视化编辑面板
│       └── settings_widget.py    # 动态 YAML 配置树与编辑保存控件
├── tests/                        # 单元测试与基准测试
├── requirements.txt              # 依赖管理清单
└── pyproject.toml                # 工程元数据与构建定义
```

---

## 4. 关键技术细节与实现规范

### 4.1 核心设计模式与解耦
1. **Context + EventBus 解耦模式**：
   - 彻底摒弃以往直接修改公共全局变量（如 `config.player_pos = (x, y)`）引起的无序耦合。
   - 所有感知事件（如 `PlayerMovedEvent`、`HealthLowEvent`、`RuneDetectedEvent`、`OtherPlayerEnteredEvent`）通过线程安全的 `EventBus` 分发。
2. **跨平台输入适配器 (Adapter Pattern)**：
   - Windows 平台强制使用 `user32.SendInput` 并发送 DirectInput ScanCode（非 VK_CODE），突破 Unity 窗口在特定模式下的键盘拦截。
   - 配合 `Humanizer` 类，对每次按键的按下时长（如 `mean=55ms, std=8ms`）和技能衔接间隔应用高斯分布微抖动，模拟真人手感，破除简单机械特征检测。
3. **分层视觉架构**：
   - 高频基础感知（小地图 30 FPS、血条 10 FPS）：采用 CPU 密集但极轻量的纯 NumPy/OpenCV 切片计算，保证极低资源消耗。
   - 目标级感知（怪物检测、符文箭头）：封装基于 `onnxruntime` 的多后端加速推理器（自动匹配 DirectML / CPU / CUDA），告别体积庞大的 TensorFlow 历史包袱。
4. **独立喝药守护线程 (`HealthMonitor`)**：
   - 作为完全独立于主导航和打怪循环的高优先级守护线程，保证即便在寻路或释放复杂技能组合时，只要血量/蓝量跌破阈值，立即插队触发补药指令。

---

## 5. 实施阶段与步骤规划

### 阶段一：基础架构与平台抽象层构建
- [ ] 创建项目规范目录树及 `pyproject.toml` / `requirements.txt`；
- [ ] 实现 `ConfigManager`，支持点分访问与 YAML 读写；
- [ ] 实现跨平台 `ScreenCapturer`（Windows PrintWindow/MSS + macOS 适配）；
- [ ] 实现跨平台 `InputController`（Windows DirectInput 扫描码 + 拟人化抖动引擎）。

### 阶段二：视觉感知系统开发与验证
- [ ] 实现基于小地图模板匹配与角色标记（名牌/队伍红血条）的坐标解析器；
- [ ] 实现 `HealthReader` 像素百分比分析器；
- [ ] 封装 `onnxruntime` 统一目标检测器（支持 YOLOv8-Nano 与符文分类）；
- [ ] 编写模拟图像测试用例，验证定位与血条解析精度。

### 阶段三：导航寻路与动作编排系统
- [ ] 移植并优化 `QuadTree` 拓扑构图与 `A*` 寻路模块；
- [ ] 实现 `Routine` 序列解释器，支持 CSV 与指令语法（Point, Jump, Label, Setting）；
- [ ] 实现 `CommandBook` 职业抽象反射加载机制，编写模板职业技能样例；
- [ ] 实现双模态导航调度（主干巡航 + 局部动态怪物击杀插队）。

### 阶段四：安全机制与完整自动化闭环
- [ ] 实现独立的 `HealthMonitor` 喝药线程；
- [ ] 实现符文解谜执行状态机（发现符文 -> 导航接近 -> 解码箭头 -> 自动输入）；
- [ ] 实现其他玩家感知防封策略（告警音效 / 怯场模式 / 自动换频）；
- [ ] 实现防卡死看门狗（`Watchdog`）与掉线自动点击重登。

### 阶段五：PySide6 桌面前端与系统联调
- [ ] 构建 PySide6 现代暗色主题界面，支持日志流与状态面板；
- [ ] 实现实时感知视窗 `DebugCanvas`（小地图叠加、YOLO 边界框实时投影）；
- [ ] 集成可视化 `RoutineEditor` 与 YAML 动态参数树；
- [ ] 支持 `--no-gui` 命令行静默启动，完成全链路端到端综合测试。

---

## 6. 验证计划与测试方案

### 6.1 单元与模块自动化测试
- **输入层**：运行 `tests/test_input.py`，测试 DirectInput 扫描码分发与高斯抖动时序分布是否合理。
- **图像与视觉层**：在 `tests/test_vision.py` 中利用预置的 Artale 游戏截图资产，验证小地图截取、坐标计算、血条百分比测量的准确率（目标 >99%）。
- **寻路算法**：针对非连通图与典型平台结构运行 A* 路径生成，断言避障与最短路径有效性。

### 6.2 模块联调与端到端实机验证
- **CLI 模式自检**：执行 `python -m src.main --test`，自动检查窗口获取、依赖加载、输入驱动是否正常就绪。
- **实机运行**：在 MapleStory Worlds (Artale) 窗口下运行 `--no-gui` 与完整 GUI 两种模式，验证小地图跟踪、Routine 循环走位、独立补药、符文解决及换频流程。
