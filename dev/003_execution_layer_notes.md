# MSAP 执行层现状记录与单平台巡航优先整改清单

> 记录日期：2026-11-13  
> 背景：暂停多平台梯子/绳索专项攻坚，优先确保「单平台左右巡航 + 自动索敌清怪 + 安全防护」闭环稳定可用。

---

## 一、暂缓归档：绳索/梯子坐标基准偏置问题

### 1.1 实机发现的现象
在 `Snail Hunting Ground I` 实机使用 [rope_calibrator.py](file:///g:/CodeSpace/MapleAP/src/gui/rope_calibrator.py) 采集与手绘对比时发现：
- 使用 **`F8` 实机两点采集** 记录的 `1#`（`X=157.0, Y顶=175.3, Y底=209.1`），整体高度明显高于在小地图底图上直接描梯子贴图得到的 `2#~8#`。
- **根因**：MSCW 小地图的绿色草坪线条代表**地面脚底轮廓**，但小地图上的**玩家黄点中心渲染在角色躯干/头顶附近，固定比脚底地面偏高约 `10 ~ 12 px`**（对照图可见 `1#` 的 `Y顶=175.3` 高于上层草坪 `~186` 约 `11px`，`Y底=209.1` 高于下层平台 `~220` 约 `11px`）。
- 运行时 `MinimapTracker` 与常规路线点位（`F7`）读取的都是**黄点坐标**；而纯视觉手绘描的是**地形/梯子贴图坐标**，两者存在约 `11px` 基准差。

### 1.2 对运行时爬绳代码的影响
- [base.py](file:///g:/CodeSpace/MapleAP/src/combat/base.py#L120-L139) 中 `Move._climb_rope` 设定 `goal_y = max(self.target_y, rope.y_top)` 且满足 `cur_y <= goal_y + 1.0` 即松开上方向键。当手绘 `rope.y_top` 画在草坪表面（例如 `#4` 为 `184.8`）时，人物真实登顶所需黄点坐标约为 `173.8`，导致会在 `185.8` **提前松手悬停在半截梯子上**。
- [components.py](file:///g:/CodeSpace/MapleAP/src/navigation/components.py#L28-L35) 中 `RopeRegion.spans_vertical_move` 使用 `reach_tolerance = 12.0` 判断 `self.y_top <= to_y + reach_tolerance`，约 `11px` 的基准差接近容差极限，可能导致漏匹配。

### 1.3 后续恢复该专项时的既定方案
1. 在 Profile 配置（`config/profiles/*.yaml`）的 `vision.minimap` 或 `physics` 中引入版本解耦常量 `player_dot_y_offset_px`（MSCW 约为 `11.0`，待各版本实机校验）。
2. 在高倍标定窗增加「按贴图画法自动上移 `Y顶` 补偿」开关或预览参考线，使鼠标手绘结果与 `F8` 黄点基准保持同一坐标系。
3. 改造 `_climb_rope` 退出条件：不再被偏低的 `rope.y_top` 截断，而是围绕 `target_y`（黄点目标层高）与小地图垂直移动停滞共同判定登顶。

---

## 二、执行层优先排查结果（面向单平台巡航清怪）

在不考虑梯子上下层的当前阶段，通过对执行、感知与安全闭环源码的逐行核查，梳理出以下按优先级排序的实际缺陷：

### 【P0】1. 动态索敌打怪与巡航路线存在严重脱节与假定错误
- **涉及代码**：[hunting_strategy.py](file:///g:/CodeSpace/MapleAP/src/combat/hunting_strategy.py#L40-L117)、[detector.py](file:///g:/CodeSpace/MapleAP/src/vision/detector.py#L178-L204)、[config_default.yaml](file:///g:/CodeSpace/MapleAP/config/config_default.yaml#L83)
- **具体问题**：
  1. **参数默认值过小**：`config_default.yaml` 中 `navigation.max_hunt_deviation_pixels: 30`（仅 30 屏幕像素，甚至小于一只怪物边框宽度），直接按默认配置运行几乎无法触发动态打怪。
  2. **假设角色永远在屏幕正中心**：`detector.py` 计算 `distance_to_player` 以 `(orig_w // 2, orig_h // 2)` 为基准，`hunting_strategy.py` 也直接拿 `mob_x` 与 `screen_w // 2 ± 30` 比较决定左转/右转。当角色靠近地图边界（相机锁定）时，角色不在屏幕中心，会出现**朝反方向转身空挥**。
  3. **跨层误触发与只会原地空挥**：未过滤与角色存在明显垂直像素差（处于上方或下方平台）的怪物，也不会控制角色**走向怪物攻击射程**后再出手，仅在原地按一下转身并立即挥击。
  4. **阻塞巡航**：只要命中 `close_mobs`，`DualModeNavigator.cycle()` 直接 `return True`，不断重复 `0.4s` 原地空挥，导致 `_progress_routine()` 被永久饿死。

### 【P0】2. 非前台/失焦暂停期间，`HealthMonitor` 仍可能向外部窗口发送吃药按键
- **涉及代码**：[health_monitor.py](file:///g:/CodeSpace/MapleAP/src/safety/health_monitor.py#L43-L69)
- **具体问题**：`_monitor_loop` 只检查 `context.hud_valid` 与血蓝阈值，**未检查 `context.is_running` 与 `not context.is_paused`**。当 `FocusGuard` 检测到玩家切出游戏（进入 `PAUSED_FOCUS_LOST`）或用户按 `F9` 暂停时，后台喝药线程依然可能通过 `SendInput` 向浏览器/聊天窗发送 `PageUp`/`PageDown`。

### 【P0】3. 命令书（CommandBook）硬编码/冻结键位，Profile 切换后按键失效
- **涉及代码**：[beginner.py](file:///g:/CodeSpace/MapleAP/resources/command_books/beginner.py#L11-L52)、[default.py](file:///g:/CodeSpace/MapleAP/resources/command_books/default.py#L9-L26)
- **具体问题**：
  - `beginner.py` 在类定义加载期就把 `Key.JUMP = config.get("keybindings.jump", "alt")` 读入类属性静态缓存；运行时从 `mscw_classic` 切换到 `mscw_modern`（跳跃键变为 `space`）后，`JumpAttack` 依然在按旧的 `alt`。`default.py` 则完全硬编码字面量 `"ctrl"`/`"1"`。
  - 技能输入（如 `JumpAttack`）也未复用 `PhysicsController` 精确时序。

### 【P1】4. 单平台水平移动策略：短窄平台/斜坡边缘默认“跳跃前进”易跌落，且 `Adjust` 尚未切入物理控制
- **涉及代码**：[base.py](file:///g:/CodeSpace/MapleAP/src/combat/base.py#L186-L231)
- **具体问题**：
  1. **窄平台易跳飞**：`Move._execute_horizontal` 当水平距 `>= ~5.8 px` 时默认允许起跳飞跃（`use_jump_for_horizontal` 默认为 `True`）。在短小平台或边缘巡航点来回走位时，受斜坡与帧定量化误差影响，起跳容易直接掉出平台下层（失去爬梯能力后将无法自己上来）。单平台模式默认应支持纯行走与安全边距约束（如接近区间两端改为步行）。
  2. **`Adjust` 未接入高精度原语**：`base.py` 中的 `Adjust` 仍是固定的 `press(move_key, down_time=0.04)` 盲拍，未复用 `PhysicsController.micro_step` 和朝向状态维护。

### 【P1】5. `Watchdog` 防卡死恢复机制未适配 Profile 按键且会盲跳下平台
- **涉及代码**：[watchdog.py](file:///g:/CodeSpace/MapleAP/src/safety/watchdog.py#L41-L58)
- **具体问题**：
  1. 恢复逻辑写死 `random.choice(["left", "right"])`，未按 `config.get("keybindings.left/right")` 解析（`mscw_modern` 为 `a`/`d`）。
  2. 恢复动作固定连按两次跳跃键，未适配没有二段跳的职业/怀旧服机制，且随机方向大跳极易直接把角色跳出当前安全挂机平台。
  3. 当角色正在原地站桩打怪、读条或等待（`Wait` 组件阻塞休眠）超过 `stuck_threshold_seconds`（5秒）时，看门狗仍会判定为卡死并强制打断当前动作。

### 【P1】6. 职业定时 `Buff` 机制未接入主循环调度
- **涉及代码**：[loader.py](file:///g:/CodeSpace/MapleAP/src/combat/loader.py#L85-L88)、[engine.py](file:///g:/CodeSpace/MapleAP/src/engine.py)、[hunting_strategy.py](file:///g:/CodeSpace/MapleAP/src/combat/hunting_strategy.py)
- **具体问题**：`CommandBookLoader` 虽然解析并实例化了 `cb.buffs`（`Buff` 子类），但无论是 `MSAPEngine._main_loop` 还是 `DualModeNavigator.cycle()` 全程都没有调用 `command_book.buffs.execute()`。

### 【P2】7. 次要执行与感知联动隐患
- **`HealthChangedEvent` 永不触发**：[health.py](file:///g:/CodeSpace/MapleAP/src/vision/health.py#L78-L86) 先将 `self.last_hp = hp_pct` 覆盖，随后又比较 `abs(hp_pct - self.last_hp) > 2.0`，导致事件永远无法发出。
- **解轮与换频按键未按 Profile 映射**：[rune_solver.py](file:///g:/CodeSpace/MapleAP/src/vision/rune_solver.py#L149-L150) 直接发送字面方向键，[notifier.py](file:///g:/CodeSpace/MapleAP/src/safety/notifier.py#L71-L84) 的 `change_channel` 硬编码老式菜单序列（而 Profile 中已定义 `keybindings.channel: ","`）。
- **单平台“防跌落电子围栏”缺失**：如果只刷一个平台，当前没有配置「安全 Y 轴平台区间 / 越界报警或走回检测」，一旦被怪撞下平台脚本仍会尝试原方向硬走。

---

## 三、已完成修复记录（P0-1 ~ P2-7）

> 以下全部整改均已按「版本与 Profile 解耦」原则落地实现，并通过单元测试验证：

1. **【已修复 P0-1】2D 相机边界夹紧 + 射程可达性判定**：
   - 在 [minimap.py](file:///g:/CodeSpace/MapleAP/src/vision/minimap.py) 新增 `_detect_content_bounds` 自动裁出小地图有效游玩区域并计算 `estimate_player_screen_pos`，将估算坐标实时写入 [context.py](file:///g:/CodeSpace/MapleAP/src/core/context.py) 的 `player_screen_pos`；[detector.py](file:///g:/CodeSpace/MapleAP/src/vision/detector.py) 优先以此锚点计算怪距；[debug_canvas.py](file:///g:/CodeSpace/MapleAP/src/gui/debug_canvas.py) 叠加十字准星与 `attack_reach_*` 射程框便于实机核验。
   - [hunting_strategy.py](file:///g:/CodeSpace/MapleAP/src/combat/hunting_strategy.py) 改为基于 `combat.attack_reach_x / attack_reach_up / attack_reach_down` 做 AABB 边到边判距（摸得到才转身出手，摸不到或达到 `max_stationary_attacks` 上限则继续巡航），并按 `context.facing_direction` 避让重复方向微移。
2. **【已修复 P0-2】后台喝药线程暂停防泄漏**：
   - [health_monitor.py](file:///g:/CodeSpace/MapleAP/src/safety/health_monitor.py) 在 `_monitor_loop` 头部强制拦截 `not context.is_running or context.is_paused`，杜绝失焦/暂停时误向桌面或聊天窗发送药水快捷键。
3. **【已修复 P0-3】CommandBook 动态 Profile 键位与物理时序对齐**：
   - [beginner.py](file:///g:/CodeSpace/MapleAP/resources/command_books/beginner.py)、[default.py](file:///g:/CodeSpace/MapleAP/resources/command_books/default.py) 与 [loader.py](file:///g:/CodeSpace/MapleAP/src/combat/loader.py) 改为每次执行时动态读取当前 Profile 的 `keybindings.*` 与 `physics.*` 参数；且连击/捡物休眠均支持暂停与停止立即打断。
4. **【已修复 P1-4】单平台纯走位策略、`Adjust` 物理重构、可中断 `Wait` 与跌落保护**：
   - Profile 配置默认关闭水平盲跳（`navigation.use_jump_for_horizontal: false`）并启用 `navigation.single_platform_guard: true`（`py - ty > platform_drop_tolerance` 且无桥接绳索时自动释放按键、安全暂停并播报状态事件）。
   - [base.py](file:///g:/CodeSpace/MapleAP/src/combat/base.py) 中 `Adjust` 已重构接入 `PhysicsController.micro_step` 与朝向同步；[components.py](file:///g:/CodeSpace/MapleAP/src/navigation/components.py) 中 `Wait` 已切片轮询并保活 `last_move_time`。
5. **【已修复 P1-5 & P1-6】`Watchdog` 安全恢复与主循环定时 Buff 调度**：
   - [watchdog.py](file:///g:/CodeSpace/MapleAP/src/safety/watchdog.py) 改为优先朝活跃路线 `Point` 方向按当前 Profile 键位（`a`/`d` 或 `left`/`right`）平地轻拉回，且受 `navigation.watchdog_allow_jump`（默认 `false`）约束，禁止默认双跳跌落。
   - `DualModeNavigator.cycle()` 已接入 `command_book.buffs.execute()` 定时施放并在施放/攻击/等待期间同步刷新 `last_move_time`。
6. **【已修复 P2-7】事件差值顺序、`RuneSolver` / `Notifier` Profile 开关**：
   - [health.py](file:///g:/CodeSpace/MapleAP/src/vision/health.py) 修复了先记录 `prev_hp/prev_mp` 再更新 `self.last_*` 的时序缺陷；[rune_solver.py](file:///g:/CodeSpace/MapleAP/src/vision/rune_solver.py) 增加 `safety.rune_solver.use_movement_keybindings` 开关；[notifier.py](file:///g:/CodeSpace/MapleAP/src/safety/notifier.py) 增加 `safety.player_alert.use_channel_hotkey`（默认调用 `keybindings.channel`）。
