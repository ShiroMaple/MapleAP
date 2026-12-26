# Assassin 实战复盘与主线回流指南

适用于 MSCW Classic、macOS、V0.14 系列巡航。对照点是 `codex/assassin-dev` 的 `7bad633` 和主开发线 `codex/patrol-dev` 的 `8842fc8`，共同基线为 `90e716c`。下文的文件链接指向 Assassin 工作树，主线独有文件用提交号定位。启动与采样见[交接说明](ASSASSIN_HANDOFF.md)。

**建议主线先吸收三件事。** 让补给和可确认的攻击不再等待完整地形，让空闲任务共用可中断的按键执行器，让单平台等怪同时检查左右端点。保留 V0.14.1 的跨层探索记忆。投掷角度、跳跃时间、宠物和场景素材按需启用，不能直接套给 ShiftGolf。

## 一、先检查入口，避免策略生效一半

主线的 `tools/trial_v141.py` 通过 `MemoryPlatform → PriorityPlatform` 继承决策，通过 `MemoryTrip → PriorityTrip` 扩展换层。其 `variant()` 仍构造 `PassageExecutor`，两端只共享 `strikes`。如果直接移入 Assassin 的决策代码，路线测试可以全过，但执行器没有接收喂食和出镖反馈，也没有采用新的原地攻击、Buff 仲裁和失位短按时长。

建议保留 `MemoryPlatform.route_class = MemoryTrip`。在引入相应功能后，从 [V0.14 入口](tools/trial_v14.py) 导入 `PriorityExecutor`，将 V0.14.1 的工厂接成下面的形式。每次运行独立创建队列，同一轮的决策端和执行端必须拿到相同实例。

```python
def variant():
    shared = dict(strikes=SimpleQueue(), feed_events=SimpleQueue(), shot_events=SimpleQueue())
    return partial(MemoryPlatform, **shared), partial(PriorityExecutor, **shared), TailImages
```

| 事件 | 产生与消费 | 漏接后的表现 |
|---|---|---|
| `strikes` | 执行器反馈攻击，`FocusPolicy` 消费 | 集火策略缺少已出手记录 |
| `feed_events` | 执行器确认发键，`PriorityPlatform.step` 更新 `PetFeed` | 当前实现连饥饿检测也会跳过 |
| `shot_events` | `PriorityExecutor.tap` 投递 `Attempt`，`ShotFeedback.update` 对照怪物血条 | 决策仍可选高跳，但缺少连续未命中的反馈 |

在 `7bad633` 的临时副本中，仅叠加 `8842fc8` 的入口和 `tests/test_v141.py`，原接法 12 项全过，检查实例仍是 `PassageExecutor` 且 `feed_events is None`。仅在副本中改用上面的接法后，分别构造 Assassin 和 ShiftGolf，两者均保留 `MemoryTrip`，分别使用 `ThrowPolicy` 和 `CrowdPolicy`。已检查队列同轮共享、跨轮隔离。文末组合测试 181 项通过，2 项缺历史录像跳过。此实验未修改主线，也未对两个职业进行联机实测。

建议主线把上述实例检查加入 `tests/test_v141.py`。后续可让两个版本共用工厂，仅注入平台类，减少新增事件时漏接的风险。

## 二、战斗期间，按动作需要的证据做决定

### 1. 被蝙蝠群包围时出手稀疏、掉血过快

录像中的长间隔有几种来源。远处旧目标仍占用集火方向，击退或起跳让脚下支撑短暂消失，受击闪光又让空血条看起来像已填满。排查时同时看 `reason`、`target_dx`、`facing`、`platform`、`hp`、`supply` 和 `sent`，先确认哪一步阻止了动作，再决定是否调冷却。

| 条件 | 应允许的动作 | 必须保留的限制 |
|---|---|---|
| 急停、失焦、低血量停机、测谎或人工接管 | 停止输出并释放按键 | 所有策略均不得绕过安全检查 |
| 需要补给且允许用药 | 优先用药，可打断跳镖 | 保留库存、读数有效性、冷却与停机阈值 |
| 角色和朝向明确，正面有本帧确认的可打目标，暂缺脚下支撑 | 开启对应职业能力时，只按攻击键 | 禁止据此转身、走动或起跳。仅有头部线索也不放行 |
| 脚下可靠，近处出现威胁 | 近敌可抢占远处旧目标，优先持续输出 | 不沿用过期目标。扩大索敌范围不扩大行走范围 |
| 暂无可打目标 | 复查后再处理喂食、Buff、搜索或换层 | 刚出手或刚放 Buff 仍须遵守互斥时间 |

- **近敌与方向**　[FocusPolicy](src/decision/v124.py) 和 [CrowdPolicy](src/decision/v126.py) 把近敌窗口扩到两倍步距，并结合距离、逼近趋势和当前朝向选边。两边都有怪时观察 `two_sided`，击退后看 `reacquired`。仅缩短全局攻击间隔无法消除等待支撑或往返转身。
- **移动和射击解耦**　[ThrowPolicy.step / prioritize](src/decision/throw_policy.py) 只给战斗逻辑一份扩大后的参考区间，原平台继续约束移动。[PriorityExecutor.stationary_attack](tools/trial_v14.py) 再核对最新帧、朝向、生命值和冷却。短时 `combat_lock` 能推迟杂务，不能授权下一次盲打。
- **血量和补给**　[HealthBarReader](src/vision/health.py) 可按列取红色优势的中位数，避免一条受击亮线把整列算满。[SupplyGuard.evaluate](src/decision/v10.py) 可在连续快速掉血时提前补红，并允许红药冷却期间继续检查蓝药。前者依赖客户端配色，后两项由职业配置启用。勿降低硬停机阈值来掩盖误读。

回归重点见 [围攻与受击](tests/test_assassin_patrol.py) 和 [原地输出与补给](tests/test_throw_priority.py)。主线应单独验证魔法师的施法硬直、朝向判定和药品冷却。

### 2. 搜得到目标，飞镖却被坡面挡住

将判断拆成三步，方便区分漏检、弹道受阻与输出无效。

1. **能否选中**　[ThrowCone.targets](src/decision/throw_cone.py) 只选当前观测且已确认的目标，按水平距离和高度差筛选。Assassin 试用水平射程 400 px，上下各 20°，并保留近距离容差和死区。400 是配置值，实际还扣除死区。全屏巡航扫描只能引导靠近。
2. **能否穿过地形**　[Surface.classify](src/scene/surface.py) 在已观测范围内检查射线端点及坡面折点。普通路径畅通选 `normal`，抬高出手点后才畅通选 `high`，两者都受阻为 `blocked`。目标中心落在当地地面或以下为 `buried`，本帧剔除，露头即重新评估。未知区域没有地形保证，不能据此外推可走距离。
3. **是否值得继续打**　[ShotFeedback.update](src/decision/shot_feedback.py) 从实际发键时间起，在镜头补偿后的同种、近位置、近高度区域比较血条。约 0.65 秒后若仅有一个匹配目标且未见掉血，才累计一次。目标消失或群怪混杂时不记漏打，迟到的掉血证据会清除记录。相同方式累计两次后，符合上坡条件可改高跳，否则短暂 `retry_later`，有安全空间时再换位。记录约 3 秒过期，不给怪物永久贴标签。

**低跳**从 Alt 按下起等待 25±10 ms，出手前复核新的同侧目标证据。**高跳**按原地跳跃校准值 325±15 ms 定时出手，390 ms 超时。高跳在起跳时授权，容忍腾空时支撑短暂丢失，仍检查最新画面时效、补给、阶段切换和安全中断。两种都在退出路径释放按键。见 [Executor.publish / tap](src/decision/v09.py)、[高跳与反馈测试](tests/test_trajectory.py)。Ctrl 普攻不自动升级为跳镖。

实机记录 `record_20261222_001959` 中按 `sent == "attack"` 过滤得 149 次普通模式、12 次高跳，后者 `apex_elapsed_ms` 为 326–346 ms。配置抖动控制请求延迟，实际调度可能更晚。该记录出现过 `buried`、`blocked`、`retry_later`。这些数据能证明分支和发键路径运行过，命中率仍需逐次对照目标血条、伤害与遮挡。

## 三、定位、地形与空闲行为

### 3. 名牌被挡、卡绳、脚下纹理断裂

先区分“角色在哪”和“脚下能不能走”。两个问题的恢复方式不同。

| 现象 | 处理办法 | 代码入口 |
|---|---|---|
| 名牌被遮住一部分，姿态难辨 | 用最近可靠位置限制局部搜索，检查字形残片、头部与独立朝向区域。歧义时放弃，保留 `head_only` 标记 | [RecoveringPlate](src/decision/recovery_v132.py)、[Pose](src/decision/v09.py) |
| 镜头跟随跳跃，单块背景被怪物盖住 | 分散采样背景块并投票估计平移。镜头不可靠时清理相关目标和地形记忆 | [MeasuredCamera.patch_shift](src/decision/v112.py)、[ThrowPolicy.step](src/decision/throw_policy.py) |
| 被击退后意外挂绳 | 连续确认背向再限时向上，落地需恢复朝向和支撑，重新绑定平台。超时停机 | [HangRecovery](src/decision/hang_recovery.py)、[PriorityTrip.step](tools/trial_v14.py) |
| 岩石地面或草坡被分成两段 | 岩石同时检查重复纹理、间距和连续暗影。斜坡需匹配坡纹及两侧平面，受遮挡时核对原世界坐标。沿坡更新当前层高度 | [TexturedSupport / RampSupport](src/scene/support.py)、[斜坡测试](tests/test_ramp_support.py) |
| 地铁扳杆与梯子完全盖住角色 | 稳定镜头下取上次可靠平台与本帧支撑的交集，扣除边缘余量和已试探的位移不确定性。先试空间较大的一侧，再试反向 | [OcclusionProbe](src/decision/occlusion_probe.py)、[recover_position / publish](tools/trial_v14.py) |

失位试探的当前参数为距最后可靠定位约 0.4 秒开始，单次按键 0.16 秒，两次间隔至少 0.85 秒，最多两次，锚点超过 2.4 秒失效。重新识别后取消试探，即使正常巡航仍想向同侧走。无当前支撑、换层中、镜头重建或安全保护触发时不试。保留原 3 秒失位停机。**移动估计值、制动距离和边缘余量需按角色速度复测**，尤其是开轻功后。

### 4. 黄金蝙蝠漏检，角落僵尸蘑菇只露半个

- `--include-candidates` 扩大到[候选目录](assets/templates/profiles/mscw_classic/monsters/catalog.json)。未收录的外观仍要采样。黄金蝙蝠 `golden_stirge` 用实机飞行姿态加入候选组，亮度匹配同时检查颜色证据。见 [TemplateProbe](src/vision/mob_templates.py) 和[模板回归](tests/test_template_speed_regression.py)。后台发现名单尚空时，不能由此判定全层清空。
- 左边缘僵尸蘑菇只露菌盖，完整模板无法落在画面内。[corner_hit](tools/trial_v14.py) 在限定区域匹配局部模板，[CrowdPolicy](src/decision/v126.py) 结合物种、地形和高度补充攻击证据。搜索最多引向已知安全边界。勿全图降低模板阈值或把怪物位置当作地面边界。

采集工具化与半透明云层漏检的复现、验收条件见 [怪物模板工具 TODO](TODO_MONSTER_TEMPLATES.md)。

### 5. 长平台提前等怪，短平台反复走动

地铁信号灯会把连续地面切成两个可见片段。若直接把当前片段的左右边界当作平台端点，角色会长期停在灯柱前。反过来，无条件补齐所有断点可能把真实缺口当成地面。两种判断需要不同的证据。

- **是否继续巡查**　[visible_floor](tools/trial_v14.py) 检查边界历史、画面留白和 UI 遮挡，[endpoints_visible](src/scene/foreground.py) 在两端外侧分别寻找同高度支撑。任一端疑似被截断就放弃等怪。这个否决只说明还需巡查，不授予跨缺口移动权限。
- **能否连通地面**　[ForegroundSupport.span](src/scene/foreground.py) 仅在单平台模式下对已校准的信号灯做拼接，要求两侧同高支撑、缺口宽度和遮挡范围都合格。未知前景仍可能造成误判。新增素材应同时提供真缺口、缺一侧和相似背景的反例。
- **何时停步**　仅 `--floor-strategy same` 在整段可见、怪物名单可用且全层扫描无目标后进入 `await_spawn`。坡顶、坡底和坡面都要扫。可见性变化或战斗恢复时清掉旧扫描目标。主线 `auto` 保留换层选择，不能用单个平台空闲代替跨层清场证据。
- **捡取前先看是否仍空闲**　[FloorDrops](src/vision/floor_drops.py) 按局部地面高度筛选，[DropApproach](src/decision/drop_approach.py) 两次观测后靠近最近一堆，到达、超时或遇边缘即停。同一堆仍可见时抑制重复追逐，刷怪后让出控制。此功能只负责走近，不发送拾取键，也不能确认物品归属。

以下是原始 `trial.json` 与新代码在同一批 JPEG 帧上的对照。回放保留旧路线，使用模拟按键，关闭依赖实际行走进度的执行判断。

| 本地记录 | 原运行 | 新版离线结果 | 仍需实机观察 |
|---|---|---|---|
| `record_20261222_004317`，1295 帧 | `await_spawn` 1057 帧，终止于 `exploration_stalled` | 等怪 0 帧，第 540 帧右端支撑延至画面边缘 | 能否经过信号灯并在折返后持续前进，防停滞保护是否仍触发 |
| `record_20261222_004447`，930 帧 | `await_spawn` 528 帧，终止于 `position_lost` | 等怪 0 帧，第 886、901 帧依次模拟右、左短按 | 移动能否让名牌露出，是否及时松键且不掉台 |

另抽查 `record_20261222_002540` 的 28 帧完整草坡画面，均通过端点检查。端点检查通过只代表可以继续评估空闲条件。反例见 [前景与失位测试](tests/test_foreground_patrol.py)、[单平台与掉落物测试](tests/test_v14.py)。

### 发掘场缓坡让巡航、转身和喂食同时停住

在 `record_20261222_104740` 第 1986 帧，右边有目标，角色面向左。原记录中脚下的连续水平段向右只剩 53 px，低于行走保护距离。第 2020 帧目标已靠近到 291 px，仍然被同一条件拦住。第 12 帧则没有战斗锁，角色有支撑，巡航暂停却连喂食也一起挡住了。

- **走路**　[extend_grade](src/scene/grade.py) 从当前支撑向外跟踪局部地面轮廓和下方材质。两帧按镜头偏移对齐，取共同支持的范围。遇到明显缺口、陡坎或界面遮挡就停止延伸。单平台巡航没把握长按时，可以在连续确认的空间内短走一步再看。新增范围不能证明整个平台可见，也不能单独授权攻击。
- **转身和输出**　[PriorityExecutor](tools/trial_v14.py) 对持续出现的反向目标允许短按转身，仍需新画面确认朝向才出手。连续未出手且朝向受阻时清掉旧转身意图，重看目标并给到期的空闲任务一次机会。能出手的目标和紧急补给保留优先权。
- **原地任务**　只在脚下有支撑、定位和朝向可信时放宽 `narrow_support`、`edge_guard` 两类行走限制。失位、镜头恢复和落地确认期间仍然等待。参数在 [v09.yaml](config/profiles/mscw_classic/v09.yaml)，反例见 [缓坡测试](tests/test_grade.py) 和 [动作测试](tests/test_patrol_recovery.py)。

回流时用同一批帧分别检查 `grade_span`、`short_step`、`edge_turn`、`combat_recheck` 和 `sent`。录像无法响应新按键，实际转身、击中、喂食成功和掉台风险都要另外实测。

## 四、发键、定时任务与停机

### 6. 日志显示施放，但游戏里的 1、2、5 没有效果

先区分三层证据。决策字段 `action` 说明脚本想做什么，`sent` 说明执行器返回了什么，Buff 图标、宠物姿态或物品数量变化才说明客户端接受了动作。此次同时处理了数字键映射、战斗互斥和饥饿提示短暂消失的问题。

| 问题 | 落地办法 | 参考 |
|---|---|---|
| 数字键落到小键盘 | macOS 输入层将数字映射到主键盘物理数字行，职业配置仍使用字符串 | [KEY_MAP](src/input/macos.py)、[数字键测试](tests/test_macos_digits.py) |
| Buff 与攻击互相打断 | 计时器只提供到期任务，统一执行器检查支撑、朝向、帧时效、补给及战斗锁。攻击后及 Buff 后各留恢复窗口，逐个释放 | [BuffTimers](src/decision/buff_timers.py)、[PriorityExecutor.apply](tools/trial_v14.py)、[互斥测试](tests/test_trial_buffs.py) |
| 战斗结束时饥饿图案已消失 | 两次确认后短时保留待办，收到发键回执后进入冷却。持续饥饿需重新确认才允许一次重试，食物与 Buff 错开 | [PetFeed](src/vision/pet_feed.py)、[喂食测试](tests/test_assassin_patrol.py) |

当前角色用 1 放轻功（300 秒），2 放快速镖（100 秒），5 喂黑猪。攻击后和 Buff 后均留 0.8 秒。饥饿待办保留 5 秒，可被新观测续期。用户实机确认 Buff 和喂食恢复正常。长时间连续战斗时，仍应检查到期任务在下一段合格空闲窗口是否执行。

### 7. 终端退出慢，异常停机不醒目

先释放按键，再由 [announce_stop](src/safety/notifier.py) 输出红色终止原因。macOS 通知和三声顺序提示交给独立进程，主程序无需等待音频结束。指定角色警报保留独立提示，测谎提示尊重声音开关。集成时检查正常到时、失焦和异常路径是否只通知一次。见 [停机测试](tests/test_stop_notice.py)。

## 五、配置归属与回流顺序

| 放置位置 | 应随什么变化 |
|---|---|
| [职业配置](config/profiles/mscw_classic/jobs/assassin.yaml) | 射程、攻击方式白名单、扇形、跳跃时序、补给策略、Buff 周期 |
| [角色配置](config/profiles/mscw_classic/characters/assassin_main.yaml) 与[角色素材](assets/templates/profiles/mscw_classic/characters/assassin_main/) | 键位、名牌、朝向、头部、药品阈值、宠物 |
| [客户端配置](config/profiles/mscw_classic.yaml) 与[场景配置](config/profiles/mscw_classic/v09.yaml) | 血条颜色、相机投票、地形、掉落物、前景模板和失位试探参数。共享配置会影响同客户端其他职业，需做对照 |

[loadout.resolve / select_attack](src/decision/loadout.py) 区分能解析的键位和允许实机执行的模式。当前 `verified_modes` 只有 `basic` 和 `jump_throw`。实机显式选择 `--attack-key ctrl` 或 `--attack-key jump+a`。C 是[手动触发器](tools/manual_jump.py)使用的快捷键，也可作为巡航参数别名，实际发出 Alt 后接 A。单 A 和跳 Ctrl 可解析，尚未列入当前实机白名单。角色配置的默认 A 不能代替显式选择。

下表是**代码审查索引**，按回流价值分组，不能照表连续 cherry-pick。多次提交会修改同一入口。建议按主题提取最终差异、配套测试和可选配置，逐批在两职业各自默认策略上验收。

| 批次 | 提交参考 | 主线处理建议 |
|---|---|---|
| 已有 | `90e716c`、`7ed24b1` | 职业解耦已共享。未知落点修复与主线 `7e47929` 补丁等价，跳过重复移植 |
| 1 输入与安全 | `1db9775`、`02b2ffd`、`9ff456d`、`fabe410`、`4163f06`、`153c894` | 分开验数字行、红条闪光、异步通知。通知取最终实现，覆盖调用点和回退路径 |
| 2 战斗与空闲调度 | `76b6208`、`fd24de4`、`213bd6b`、`c4be4c1`、`40a9cb5` | 先接执行器和事件，再引入优先级。拆开通用近敌策略、职业扇形与宠物功能。`fd24de4` 同时涉及近敌、宠物、跳跃中换目标及角落识别 |
| 3 定位与地形 | `b6ba688`、`5d60ad0`、`154eb33`、`3effcef`、`b5feffd`、`e203cbd` | 分开验证名牌、挂绳、相机、坡面和失位。试探移动需先验证速度及边界 |
| 4 单平台空闲 | `6b8b4f1`、`1c681f9`、`e203cbd` | 等怪和双端点判断一起评审。掉落物可单独启用，保留 `auto` 跨层记忆 |
| 5 职业扩展 | `f55d65d`、`1f34dda`、`4dee05e`、`c1ffc34`、`70c0dd2`、`d311edc` | 保留攻击模式校验和可中断组合输入。最后一项混有职业参数与通用反馈代码，分开评审 |
| 实机样本及配置 | 岩石 `efcbb22`、`a0e7b04`，坡面与角落 `272c1d0`、`cffae9d`，蝙蝠 `3d7fd1c`、`221c5a2`，掉落 `cef5c2c`，地铁 `7bad633` | 模板与引用配置成对引入。亮度匹配算法可独立评审。缺样本时不要启用相应能力 |

## 六、最小验收流程

1. 在候选集成分支检查 `git diff 90e716c..7bad633 -- tools/trial_v14.py` 和 `git show 8842fc8:tools/trial_v141.py`，对照第一节检查实际工厂。先用无游戏输入的测试确认两种职业，再做录像回放。
2. 下列组合命令用于同时具备两条线代码的副本。仅在 Assassin 分支运行时去掉 `tests/test_v141.py`。仅运行 Assassin 侧用例时，169 项通过，2 项因缺少本地历史录像跳过。两套结果有重叠，不能相加。

```bash
.venv/bin/python -m pytest -q -rs \
  tests/test_v141.py tests/test_v14.py tests/test_assassin_patrol.py \
  tests/test_attack_combo.py tests/test_buff_timers.py tests/test_floor_drops.py \
  tests/test_foreground_patrol.py tests/test_macos_digits.py tests/test_occluded_support.py \
  tests/test_occlusion_probe.py tests/test_ramp_support.py tests/test_recovery_v132.py \
  tests/test_stop_notice.py tests/test_surface.py tests/test_throw_priority.py \
  tests/test_trajectory.py tests/test_trial_buffs.py tests/test_trial_loadout.py
```

3. 本地录像在 `build/assassin/record_*/`，不随 Git 分发。先读 `trial.json` 的 `stats.stop`、`floor_strategy`、`attack_mode`、`include_candidates` 和 `rows`，再按 `frame` 对齐同目录 JPEG。下面命令统计原运行，不会重新决策。

```bash
.venv/bin/python - build/assassin/record_20261222_001959/trial.json <<'PY'
from collections import Counter
import json, sys

with open(sys.argv[1]) as f:
    trial = json.load(f)
rows = trial["rows"]
print(trial["stats"]["stop"], trial["floor_strategy"], trial["attack_mode"])
print(Counter(r.get("reason") for r in rows).most_common(10))
print(Counter(r.get("throw_mode") for r in rows if r.get("sent") == "attack"))
print([(r["frame"], r["sent"]) for r in rows if r.get("buff") or r.get("sent") == "pet_food"])
PY
```

4. 有人值守且仅一个工作树控窗时，分别短测。长平台看实际位移和过灯折返，短平台看清场停步、掉落靠近和刷怪恢复。围攻看攻击间隔与最低血量，坡下看出手后的掉血证据。最后用 ShiftGolf 验证跨层仍按实测落点更新记忆，重定位清除旧记忆，战斗期间不会被探索打断。每轮只改一个变量，保留原版作对照。
