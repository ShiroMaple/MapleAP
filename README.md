# 🍁 MSAP (MapleStoryAutoPilot)

## V0.30.1 · MSCW 与国服怀旧服

两端保留各自原有功能，共用 22 个职业方案入口、三种战斗模式、运行中调整、录像回放和效率统计。技能校准状态、HUD 识别、角色样本和本地按键按所选客户端读取。见[功能对照与复测范围](VERSION_PARITY.md)。

## V0.30.0 · 单平台回撤与手动矮跳镖

单平台被击退到巡航内圈外时，确认落脚和向内空间后优先回撤，重新进入安全范围再恢复攻击。清场时连续检测到同侧局部边缘，会检查另一侧并重新规划方向。

MSCW Classic 刺客手动长按 C 的矮跳镖以 700 毫秒攻击间隔为目标。自动巡航和高跳仍使用原有冷却。使用说明见 [Assassin 运行命令](ASSASSIN_RUN.md)。

## V0.29.1 · MSCW 地铁地图命名

「本地地图」现在可以识别地铁分区名，例如 `Line 1 <Area 4>`。升级后打开地图库，程序会从已保存的标题图片自动补全缺失的名称。无需重新采集，已有别名和平台标注会保留。

## V0.29.0 · 角色定位

国服和 MSCW 的巡航、原地模式共用角色定位判断。名牌暂时被遮住时，仍会跟踪同一地图上的黄点。黄点消失时，清晰的名牌可配合地图标题、状态栏或朝向确认屏幕位置。只有推算值时先松开方向键，等待实测恢复。详见[定位与动作条件](V019_INTEGRATION.md)。

## V0.28.12 · 等待恢复

国服和 MSCW 在运行中失焦、断帧或暂时读不到血量时，会松开按键，保留原来的自动或手动模式。回到游戏后会重新核验画面和角色，巡航还会核对地图及路线。**如果不希望回到游戏时继续执行，请先按 F12。** 等待时间计入本轮时限。详见[恢复条件和停机边界](V019_INTEGRATION.md)。

## V0.28.11 · MSCW 连续运行

小地图被透光背景或鼠标干扰时，程序会排除光标并核对地形细节。原地模式可在名牌贴边或与文字重叠时重新确认字形。地图库单平台定位分低但地图标题和黄点仍清晰，或原地模式短暂找不到名牌时，最多等待 6 秒。等待期间暂停移动和攻击。macOS 窗口只差一个像素时会先核对三个界面锚点，再校正画面读取血量。

## V0.28.10 · 小地图自动命名

打开「更多 → 地图管理」，列表显示小地图上的地点和区域。新图自动命名，旧图利用已保存的标题补名，无需重新进图。别名可选，清空并保存即可恢复识别名。识别只在本机后台按图执行，已有名称直接读取，巡航仍按原有地图标识和地形定位。

## V0.28.9 · 独立选择技能配置

职业默认按角色匹配。在国服怀旧服或 MSCW 手选另一职业，即可为当前角色使用其技能、键位和射程。例如一转飞侠可选刺客，在手动接管时使用已配置的跳镖键。请核对技能、增益和按键。职业菜单顶部可恢复自动匹配。换角色后自动匹配，角色识别与安全检查仍按本人进行。

「采集形象 → 读取当前画面」会按需获取游戏画面。保存或取消后自动结束临时取图，保留原先已开启的画面。

## V0.28.8 · 国服定位与按需看图

国服怀旧服现在能同时识别两种尺寸的角色黄点，改善了天空背景和较长角色名的名牌定位。启动时若漏读黄点，会在同一窗口再取一帧。多个黄点、缺失边框或标题不清时会提示具体原因并停止。没有可靠平台边界时，请先绘制实际可行走的范围。

Windows 版可在「更多 → MCP 画面授权」临时共享小地图或完整游戏画面。默认关闭，10 分钟后自动结束。仅为查看画面时，按 F7 获取画面即可，勿启动巡航。完整画面可能含聊天。见[启动诊断与临时共享](OBSERVATION.md)。

## V0.28.6 · 共用巡航控制台

国服怀旧服与 MSCW 共用职业面板、采集形象、路线、补给、录像和安全收尾。Classic 与 Modern 分开保存键位。游戏窗口、角色样本、地图、宠物和怪物素材由客户端独立校验。国服实机适配 Windows。

- 两个系统默认按 F7 获取或暂停画面、F8 切换自动与手动、F12 全局停机。低血量保护默认开启，HP ≤ 10% 时停止发键。可在「安全收尾」选择回城卷轴，默认键为 `=`。
- 新配置默认执行，HP、MP 补给线各 50%。请先核对游戏内实际绑定，初次核验建议切到只读。详见[工作台与升级说明](V019_INTEGRATION.md)。

## V0.28.5 驻点复位、平台边缘与背包读数

- MSCW 刺客在「原地 → 复位」旁可调「优先复位距离」，默认 64 个游戏画面像素。超过时先核对同层和回程路径，在范围内优先打怪。运行中调节不会重设驻点。
- Forbidden Entrance 增加 macOS 实测的横向滚动校准。单平台被推到内圈外时，能安全回撤就先走回，缓冲区内不再起跳攻击。角色确实前进时刷新无进展计时。
- MSCW Classic 可在已校准的画面中定位移动过的背包。请保持背包标题、余额和底部经验条完整可见。macOS 也可在「获取画面 → 效率」中选择「只计收益」。
- 「安全收尾 → 一键回城（卷轴）」需另设游戏中的卷轴键。低血量复核通过后按一次并停机，保留原有收尾选择。
- [只读观测](OBSERVATION.md)增加驻点偏移、优先距离、复位状态和地形对齐结果。详见[操作说明](ASSASSIN_RUN.md)和[效率统计](EFFICIENCY.md)。

## V0.28.4 弹窗关闭

「模板管理」、回放和效率历史的右上角均可直接关闭窗口。macOS 上即便没有系统标题栏，也可以用 Esc 或 ⌘W 返回控制台。

## V0.28.3 平台高度容差

单平台和双平台新标注默认采用 ±10 个小地图像素，已有标注保留保存值。双平台上下层的容差之和必须小于层高差。国服未手绘时自动识别的临时平台仍沿用原来的高度限制。

## V0.28.2 地图采集与定位

在「更多 → 地图管理」查看地图、暂停某张图、重建或导出透明 PNG。「自动采集地图」默认开启，复用获取画面和运行时的图像，不会主动走图。采集先移除动态角色点，再用其他帧拍到的真实地形补齐。MSCW 和国服使用各自的识别配置和地图库。

单平台和双平台在程序内直接标注，默认使用已定位的地图库底图，保存后自动关闭。双平台可切换游戏原帧辅助标记绳索。**旧版的局部范围首次切换到地图库时需重新划定。** MSCW 的 Forbidden Entrance 另有固定地形复核，关闭采集仍可定位。详见[地图与标注](V019_INTEGRATION.md#地图管理)。

MSCW 可选择尚未校准的职业，核对身份并采集形象。若该职业没有动作，可手选已有技能配置。开启自动喂宠时请按提示在「模板管理 → 宠物状态」中验证饥饿图。

## 本机运行观测与离线回放

巡航、原地和手动辅助支持实时状态、分段耗时与异常事件。独立的 [MCP 只读服务](OBSERVATION.md) 无需打开预览、开启录像或等待巡航结束。Windows 的 MCP 程序单独提供。不开启 Agent 也能照常使用控制台。

在项目根目录运行 `python -m tools.replay_patrol summary 记录目录` 可复盘旧日志。MSCW 支持从本地完整录像和异常尾帧重算决策，详见[离线对照与回归](REPLAY.md)。

MSCW 优先检查补给。负载上升时降低预览和部分候选扫描频率，按键前重新核对当前指令、血量、冷却和画面时效。

V0.23 可查看名牌复核、黄点、朝向、落脚点和镜头证据。在名牌候选等待确认期间暂停黄点恢复横移。可通过 `get_metrics` 和日志复盘分别查看可攻时段、按键间隔、定位恢复与补给回升。游戏结果缺少独立证据时显示未知。

自动与手动模式使用当前选定权限直接启动。主动全局停机后等待松键并结束，安全警报仍需人工处理。MSCW 在本轮中可调整功能开关及快捷键。拖动 HP、MP 条设置用药阈值，点击右侧键帽指定药键。修改按键会先松键并重新校验。失焦后会先松键。回到游戏并通过核验后恢复原模式。

Windows 上的 MSCW 巡航修复了桌面句柄持续增长的问题。文字识别模型在预热阶段加载，截图前后的窗口核对、目标检测和缓坡判断也有提速。同一帧的警报、镜头跟踪与目标匹配可以并行计算。安全时限和警报检查保持原配置。停机时打开本轮记录，查看 `trial.json` 里的 `stats.stop_timing`。分段耗时见[使用说明](V019_INTEGRATION.md#mscw-巡航耗时)。

新配置默认选择执行，HP 和 MP 用药阈值均为 50%，输入 0 关闭对应自动用药。默认不限时、启用本版本候选模板，录像选择「仅末帧 + 异常留尾」。已有本机设置优先。

桌面端的「安全收尾」默认开启，HP ≤ 10% 时停止发键。启动前可调整警戒线、单独关闭低血量触发，或改成尝试隐身（需已校准）或回城（需绑定卷轴键）。画面不可靠时只停机。按键回执不能证明已到达安全区。

Windows 和 macOS 默认用 **F7** 切换「获取画面」和「暂停画面」，可在「更多 → 画面快捷键」中改键或关闭。F8 切换模式时自动复用运行所需的画面。需要停机请按 F12。游戏版本和游戏语言一同选择，软件语言在「外观与语言 → 软件界面语言」中设置。

MSCW 用户请在解压目录双击 `Open-MSCW-Classic.cmd` 或 `Open-MSCW-Modern.cmd`。获取画面时画面会适应剩余空间。首次使用新角色或更换装扮后，请用顶部的「采集形象」核对脚下名牌和三张朝向。名牌核对后可手动接管。完整采集后再试自动模式。个人样本只存于本机，详细步骤见[使用说明](V019_INTEGRATION.md)。

完整解压 `release/MapleAP-v0.30.1-Windows-x64.zip`，双击 `Open-Classic-CN.cmd`，程序与素材已经配套。国服与 MSCW 默认选择执行，首次运行前请核对键位，或先在底栏切换为只读。点击「自动模式」或按 F8 均遵循已选权限。运行中点「手动接管」或按 F8 可切换模式，F12 全局停机。见[使用与复测](V019_INTEGRATION.md)和[Windows 构建](WINDOWS_HANDOFF.md)。

工作台默认跟随系统切换枫林与月影，在「外观」中可选择像素手册或贴边助手。国服会在旧方向指令到期时松键，拿到新画面后重新判断。详见[国服对接说明](WINDOWS_PATROL_V0191.md)。

MSCW 保留 Classic、Modern 两种布局。macOS 的 MSCW 手动跳镖和焦点复测见 [V0.18.1 整合记录](V018_INTEGRATION.md)。通用设置见 [版本切换、素材更新和角色草稿](V017_INTEGRATION.md)。

**模板管理** 支持从本地截图和录像提取怪物与物品，按版本复核。同一图像可以复用，使用状态和验证证据独立保存。见 [模板管理](TEMPLATE_MANAGER.md)。

**MSCW 已校准职业默认执行。** 控制台读取游戏左下角职业和名字，匹配角色模板后选择职业。首次接入建议先在底栏 F8 右侧选择「只读」。用 **F8** 切换自动模式和手动接管，用 **F12** 全局停机。进入自动模式约 1 秒后切到目标窗口。失焦松键并转入手动，回焦只恢复已选辅助。详见 [控制台说明、离线自检和验收步骤](V015_GUI.md)。

飞侠可在开跑前或运行中点击「绘制单平台范围」或「绘制双层路线」。运行中绘图会先停键，保存后本轮自动使用新标注。长时间运行建议选「仅末帧 + 异常留尾」。

## 旧版 GUI 的 MSCW Classic 单平台战斗

本节只记录历史版本的操作。当前整合树切换任何客户端配置都使用上面的控制台。

在主窗口选择 `mscw_classic`，开启巡航并勾选「单平台战斗」。先让角色站稳在水平平台上，确保名牌清晰可见。无需设置地图或路线。默认保留原巡航模式，只有主动选择才会使用这项策略。

- 选择单平台战斗后可勾选「启用未验证模板」，默认关闭。V0.13.2 试跑使用 `--include-candidates`。开启后在 8 类已验证模板之外分批检查 45 类候选模板。候选图像来自其他版本，可能误识别。
- V0.13.2 测试脚本可用 `--hp-pct 50 --mp-pct 50` 设置补给百分比，两者默认均为 50，支持 0–100 及小数。低于阈值才补给，0 关闭对应补给。HP 不高于 25% 或读数无效时优先停机，因此回血阈值应高于 25% 才会生效。此处只影响测试脚本。
- 单平台战斗和 V0.13.2 每次启动时建立临时怪物名单。后台只取最新画面，轮询未发现的类型（每批最多 40 个候选姿态）。新怪物可能数秒后才被发现。前台只匹配名单内的怪物，每一帧重新确认位置。名单不保存地图或路线。连续 60 秒未再确认的类型会退出名单，后续仍可重新发现。试跑日志的 `stats.probe` 记录最后的名单和首次发现耗时。
- 使用 V0.12.7 的 OpenCV 观测、场景推理、巡航和群怪战斗。只允许水平移动、主攻击和补给。关闭「自动索敌打怪」可以只巡航。离开当前平台会停机。不会自行爬绳、下跳、施放定时增益或拾取。
- 主程序从当前配置读取攻击、HP 和 MP 键。默认分别是 A、Page Down、Page Up。请按实际游戏键位设置。曾用测试脚本的玩家请特别确认 Shift 和 End。药量识别限已校准的快捷栏槽位，未知库存不能保证药水充足。默认水平射程 300 px，参数位于 `navigation.single_platform.attack_reach_px`。
- 仍需在场。F9 暂停或重新定位后恢复，F10 终止。保持焦点保护与测谎预警开启，检测到提示后人工接管。启动后失焦、低血量或无法识别画面时停止。该模式遵守应用的会话时限，未设置两分钟测试倒计时。
- macOS 的校准样本是含标题栏的 1366 × 796 窗口。Windows 首轮请用 1366 × 768 的游戏客户区，不含标题栏。适配按底部对齐，不缩放。Windows 实际角色名牌、朝向模板和血条需在客户端复核。如提示 startup_unconfirmed，请先确认同一角色、名牌无遮挡和客户端尺寸。主程序日志位于 Windows 可执行文件旁的 logs/msap.log。
- 可用 `MSAP.exe --check-platform mscw_classic` 在不操作游戏的情况下单独检查旧版策略和模板。Windows 构建方法见 [巡航控制台](V015_GUI.md)。macOS 使用下文的 DEBUG 构建流程。

## V0.15.0 双职业整合（macOS 命令行）

入口为 `tools.trial_v15`，与新控制台共用运行器。参见 [双职业检查和实机步骤](V015_INTEGRATION.md) 与 [飞侠完整命令](ASSASSIN_RUN.md)。保留下方 V0.14 和 V0.14.1 入口作对照。安装包另行验收。

- `magician / shiftgolf` 使用矩形范围和 Magic Claw，停机释放按键并报警。 `assassin / assassin_main` 按选定模式使用扇形范围，隐身依赖职业、角色与图标校准。
- `--predict-attacks` 对应「允许仅凭预测出手」，默认关闭。两个职业共用观察与执行反馈，技能、节奏和停机动作分别校验。

## V0.14.1 平台探索记忆（巡航开发分支）

沿用下方试跑参数，模块名改为 `tools.trial_v141`，推荐输出到 `build/v141/`。对照组仍可运行 `tools.trial_v14`。两者均可用 `--check-loadout` 离线检查。

`auto` 在上楼后优先考虑能到达且确有目标的更高一层，短期内避免跳回刚清理的平台。下跳后要立即回爬时，需在两次通路扫描中观察到原层目标。记忆使用相机补偿后的楼层高度，沿用现有重试时长，到期解除限制，重建场景即清空。日志中的 `departed_floor`、`explore_bias`、`drop_suppressed` 和 `reclimb_pending` 可用于复盘。`same` 保持同层探索。

## V0.14 按画面决策的巡航试跑（macOS）

保留 `tools.trial_v132` 作为对照。V0.14 默认运行 180 秒，沿用原有攻击、补给和录像参数。可用以下命令只读检查，不发送按键。需要本人在场实战时将 `--read-only` 换为 `--execute`。

```bash
.venv/bin/python -m tools.trial_v14 --profile mscw_classic --read-only \
  --floor-strategy auto --seconds 180 --final-only --no-tail \
  --output "build/v14/manual_$(date +%Y%m%d_%H%M%S)"
```

V0.14 起，`--job` 和 `--character` 分别选择职业、角色。两者均省略时使用 `magician / shiftgolf`。只指定职业时读取其默认角色，只指定角色时使用绑定职业。显式命令行射程和补药阈值优先。可离线运行 `.venv/bin/python -m tools.trial_v14 --profile mscw_classic --job magician --character shiftgolf --check-loadout`。

- `config/profiles/mscw_classic/loadouts.yaml` 指定默认组合。`jobs/` 存放技能、射程、冷却和输入间隔，`characters/` 存放按键、补给、每种怪物的施法次数和朝向识别区域。
- `assets/templates/profiles/mscw_classic/characters/<角色ID>/` 存放 `plate.png`、`left.png`、`right.png`、`back.png`。角色素材缺失时停止，绳梯、怪物等仍使用版本专属资源。
- 两份配置均需完成校准。`pending` 为待采集，`provisional` 允许离线和只读检查，实战要求两份均为 `verified`。角色状态由开发者根据实测填写。离线检查只能确认配置与素材可读取，无法确认客户端键位或技能效果。新补药键还需核对库存槽位。
- `trial.json` 记录职业、角色、主攻技能和输入间隔。配置指纹包含角色图片内容摘要。上述选择仅作用于当前试跑，不更改桌面端或早期对照版本的默认配置。

每处理一张新画面就重新决策。优先处理保护、恢复和已经开始的跨层动作，交战中保留施法冷却和受击跟进。空场时立即扫描当前可见平台，远处目标只引导移动。巡航时继续扫描，不再原地等候倒计时。

- `--floor-strategy auto`（默认）会在移动后再次扫描。两次都没找到同层目标才考虑切层。平台过窄时允许原地复核。没有合适的通路就继续同层巡航。
- `--floor-strategy same` 禁止为找怪主动切层，保留绳索起步和意外跌落恢复。
- `trial.json` 的 `floor_strategy` 记录本轮策略。逐帧 `floor_scan` 记录扫描结果或缓存使用情况，`reason` 是最终决策依据，`sent` 是执行结果。只读模式无法验证移动、命中和经验收益。

> **专为基于 Unity 引擎的 MapleStory Worlds（如 Artale 等世界）打造的下一代工业级自动化框架。**

本项目以 **auto-maple** 的多线程组件化、虚拟机/解释器架构（Routine + CommandBook + QuadTree/A*）为核心骨架，深度融合 **[MapleStoryAutoLevelUp](./reference/MapleStoryAutoLevelUp)** 在 Artale 游戏生态中的成熟闭环（独立喝药、血条读取、小地图特征、掉线重登、防封换频），并吸收 **[maplestory-worlds-automation](./reference/maplestory-worlds-automation)** 的现代轻量深度学习（YOLOv8-Nano / ONNX Runtime）目标检测能力。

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

MSAP 采用经典智能体控制理论中的 **“感 - 决 - 行 (Sense-Think-Act)”** 核心控制闭环，并在外围构筑了高可观测性的 **“表现与交互层 (Presentation & Interaction)”**，形成职责边界极其清晰的四层体系：

```
┌────────────────────────────────────────────────────────────────────────┐
│                   🖥️ 表现与交互层 (Presentation & Interaction)           │
│       MainWindow 控制台 / DebugCanvas 视窗 / CLI 模式 / i18n 国际化     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ 观测与控制
┌───────────────────────────────────▼────────────────────────────────────┐
│                       🧠 感知层 (Perception Layer · Sense)              │
│       Win32/MSS 客户区捕获 / OpenCV 小地图与血蓝 / YOLOv8-Nano / 符文解析 │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ 结构化世界状态
┌───────────────────────────────────▼────────────────────────────────────┐
│                       🧠 决策层 (Decision Layer · Think)               │
│  状态中枢 (Context/Bus) │ 业务决策 (Routine/A*/Combat) │ 安全仲裁 (20Hz 守护) │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ 动作意图指令
┌───────────────────────────────────▼────────────────────────────────────┐
│                       🕹️ 执行层 (Execution Layer · Act)                │
│       DirectInput 硬件扫描码 (SendInput) / Humanizer 拟人化高斯微抖动     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ 硬件脉冲穿透
                                    ▼
                         🎮 游戏客户端 (Unity / Artale)
```

---

### 1. 系统分层拓扑架构图

```mermaid
graph TB
    subgraph UI_Layer ["🖥️ 表现与交互层 (Presentation & Interaction Layer)"]
        GUI["MainWindow 暗色控制台 & DebugCanvas 实时视窗"]
        CLI["Headless CLI 终端模式 (--no-gui)"]
        Editor["RoutineEditor 可视化路线编排器"]
        I18n["i18n 多语言引擎 (简中 / 繁中 / 英语)"]
    end

    subgraph Perception_Layer ["🧠 感知层 (Perception Layer · Sense) · 采集与特征解析"]
        Capture["ScreenCapturer (Win32 API + MSS 极速无边框捕获)"]
        Minimap["MinimapTracker (CPU 模板匹配 & 坐标映射)"]
        Health["HealthReader (HSV 阈值毫秒级血蓝解析)"]
        Yolo["YoloDetector (ONNX Runtime YOLOv8-Nano 动态目标检测)"]
        Rune["RuneSolver (色彩过滤 & 4方向符文序列识别)"]
    end

    subgraph Decision_Layer ["🧠 决策层 (Decision Layer · Think) · 状态驱动与意图仲裁"]
        subgraph Sub_State ["中枢总线与全局状态容器"]
            EventBus["EventBus 响应式事件总线"]
            Context["AppContext 共享状态上下文"]
            ConfigMgr["ConfigManager (分层配置与热生效)"]
        end
        subgraph Sub_Safety ["安全决策与仲裁抢占 (Arbiter 20Hz 并发)"]
            HealthMonitor["HealthMonitor (独立毫秒级补药守护)"]
            Notifier["Notifier (他人进图告警 / 怯场模拟 / 换频避险)"]
            Watchdog["Watchdog (坐标卡死看门狗 & 自愈脱困机动)"]
            Session["SessionManager (运行限时 & 掉线自动重登)"]
        end
        subgraph Sub_Action ["主战斗与寻路决策引擎 (10~20Hz)"]
            Routine["Routine 声明式解释器 (Point / Jump / Wait)"]
            Planner["A* 寻路规划器 + QuadTree 空间拓扑四叉树"]
            Combat["CombatEngine + 动态猎杀插队策略 (HuntingStrategy)"]
            CommandBook["CommandBook 职业技能插件 (反射装载)"]
        end
    end

    subgraph Execution_Layer ["🕹️ 执行层 (Execution Layer · Act) · 拟人化硬件输入"]
        Controller["InputController 调度器"]
        Humanizer["Humanizer 拟人化时序微抖动引擎 (高斯正态分布)"]
        WinInput["WindowsDirectInput (ctypes SendInput 硬件扫描码)"]
    end

    Client["🎮 游戏客户端 (Unity / Artale)"]

    %% 数据与控制流向
    Client -->|"客户区零拷贝捕获"| Capture
    Capture --> Perception_Layer
    Perception_Layer -->|"发布感知事件 / 更新上下文"| Sub_State

    UI_Layer <-->|"状态同步 / 配置下发 / 手动启停"| Sub_State

    Sub_State -->|"环境状态"| Sub_Safety
    Sub_State -->|"位移与视距目标"| Sub_Action

    Sub_Safety -->|"高优先级抢占 (紧急补药/脱困/换频)"| Controller
    Sub_Action -->|"常规动作指令 (移动/跳跃/连招)"| Controller

    Controller --> Humanizer
    Humanizer --> WinInput
    WinInput -->|"硬件级脉冲穿透"| Client
```

---

### 2. 运行时协同与数据流时序图 (Sense-Think-Act 闭环)

系统采用多线程并发架构：感知层高频采集并发布世界状态；决策层中，**高优先级安全仲裁器（20Hz 并发线程）** 与 **主战斗巡航引擎（10~20Hz 引擎线程）** 协同工作，既保证了主流程的灵活性，又实现了异常状态的毫秒级拦截：

```mermaid
sequenceDiagram
    autonumber
    participant Game as 游戏客户端 (Unity)
    participant Sense as 感知层 (Perception)
    participant State as 决策层·状态中枢 (Core Context/Bus)
    participant Safety as 决策层·安全仲裁 (Safety 20Hz)
    participant Action as 决策层·行动规划 (Engine 10~20Hz)
    participant Act as 执行层 (Execution)

    loop 感知采集 (30~60 FPS)
        Game->>Sense: 抓取 Unity 客户区画面帧 (BGR)
        par CPU 极速特征解析
            Sense->>Sense: MinimapTracker 定位角色坐标与小地图边界
            Sense->>Sense: HealthReader 二值化计算当前 HP/MP 百分比
        and 异步轻量深度学习
            Sense->>Sense: YOLOv8-Nano 检测怪物/掉落物/玩家包围盒
        end
        Sense->>State: 原子更新 AppContext 并发布检测事件
    end

    par 决策·高频安全守护与抢占 (20Hz 独立线程)
        loop 每 50ms 周期
            State->>Safety: 轮询当前 HP/MP 与环境玩家状态
            alt HP 跌破安全阈值 (生命告急)
                Safety->>Act: 【立即抢占】发送补药按键脉冲
                Act->>Game: DirectInput 扫描码穿透注入
            else 检测到陌生玩家在场
                Safety->>State: 触发他人告警 / 激活怯场模式 / 超时请求换频
            end
        end
    and 决策·主业务巡航与战斗规划 (10~20Hz 引擎线程)
        loop 路线追踪与动态猎杀
            State->>Action: 读取当前角色坐标与视距内目标
            alt 巡航沿途检测到视距内怪物 (动态猎杀激活)
                Action->>Action: 局部动态偏航: 锁定目标并调度技能连招
                Action->>Act: 发送微调位移与攻击技能序列
                Act->>Game: 经高斯拟人微抖动的按键脉冲
                Action->>Action: 怪物清除后平滑复轨继续巡航
            else 正常执行 Routine 脚本步骤
                Action->>Action: A* 算法规划平台间跳跃与位移
                Action->>Act: 执行 Point / Jump / Wait / Setting
                Act->>Game: 硬件级按键输入
            end
        end
    end
```

---

### 3. 四大层级核心机制与设计详解

#### ① 表现与交互层 (Presentation & Interaction Layer)
- **职责**：人机协同、运行观测与参数配置，**严格与底层决策执行解耦**，即使无界面环境也可完整运行。
- **双模态运行**：
  - **Qt 现代桌面控制台**：内置 60FPS 实时绘制的 `DebugCanvas`，直观呈现小地图视窗、YOLO 目标包围框、玩家坐标与状态条；包含可视化路线编辑器 `RoutineEditor` 与分层配置树。
  - **Headless CLI 模式**：通过 `--no-gui` 启动，无任何桌面窗口依赖，适合低功耗服务器、Docker 容器或后台多开挂机，支持 `Insert`/`Pause` 全局热键。
- **多语言国际化 (i18n)**：内置独立 YAML 结构化字典（`zh_CN`、`zh_TW`、`en_US`），支持系统语言自动探测与**运行时免重启热切换**，同时负责游戏本地化模板（如 `_cn.png`、`_eng.png`）的自动语言路由。

#### ② 感知层 (Perception Layer · Sense)
- **职责**：作为智能体的“眼睛”，负责从游戏窗口客户区高效采集原始图像，并提炼为结构化的数字世界状态。
- **混合分层算力架构 (Hybrid Computing)**：
  - **窗口捕获 (`ScreenCapturer`)**：调用 Win32 API 排除窗口边框与标题栏偏移，结合 MSS 实现 30~60 FPS 低延迟客户区截屏。
  - **极速低开销特征提取**：纯 CPU 模板匹配小地图边界，利用 HSV 掩膜毫秒级提取黄色玩家标记像素质心（单次耗时 <2ms）；结合形态学二值化实时读取血蓝百分比。
  - **动态目标检测 (`OnnxYoloDetector`)**：每个感知周期通过 ONNX Runtime 对全图运行一次 YOLOv8-Nano。MSCW Classic 的 1366 × 796 原始窗口另有实机校准的红蜗牛和橙蘑菇外观识别，配置位于 `vision.detection.mob_appearance`。
  - **符文方向解密 (`RuneSolver`)**：HSV 色彩过滤结合 4 方向箭头模板轮廓匹配，秒级完成防挂机符文交互。

#### ③ 决策层 (Decision Layer · Think)
- **职责**：作为智能体的“大脑”，维护全局状态容器，权衡常规业务决策与安全防御，实施指令仲裁。
- **状态中枢与事件分发**：
  - `AppContext` 单例容器维护线程安全的原子级共享数据（坐标、血蓝、运行状态等）。
  - `EventBus` 响应式总线实现感知、决策与界面的发布/订阅解耦。
  - `ConfigManager` 支持点分键访问与 YAML 配置文件自动热重载。
- **主业务决策 (Action Planning)**：
  - **Routine 解释器**：解析标准化 CSV 地图脚本（`Point`、`Label`/`Jump`、`Wait`、`Setting`）。
  - **拓扑四叉树与 A\* 寻路**：自主构建平台跳跃与攀爬拓扑图，计算最优位移连贯序列。
  - **动态猎杀插队策略 (HuntingStrategy)**：巡航沿途检测到视距内怪物时，计算偏航收益并插队击杀，怪物清空后平滑复轨。
  - **CommandBook 插件化技能书**：独立 Python 文件封装每个职业的技能宏、连招与 Buff 循环。
- **安全仲裁与抢占机制 (Safety Arbiter)**：
  - **防暴毙守护 (`HealthMonitor`)**：独立 20Hz 并发守护线程，血蓝危急时**无视主战斗循环，立即抢占执行层插队补药**。
  - **防封告警 (`Notifier`)**：他人进图触发警报、激活“怯场模式”（模拟真人操作失误）、超时自动换频。
  - **脱困看门狗 (`Watchdog`)**：长时间坐标无位移时自动执行自愈脱困动作。
  - **持久会话 (`SessionManager`)**：挂机时长安全限额与掉线重登弹窗自动识别。

#### ④ 执行层 (Execution Layer · Act)
- **职责**：作为智能体的“手脚”，接收决策层下发的动作意图，将其转换为穿透 Unity 客户端的硬件物理信号。
- **DirectInput 扫描码穿透**：通过 Windows 原生 `ctypes` 调用 `user32.dll` `SendInput`，发送底层 **DirectInput 硬件扫描码（ScanCode）**，彻底攻克常规虚拟按键（VK_CODE）在 Unity 窗口失效的问题。
- **拟人化高斯抖动引擎 (`Humanizer`)**：按键按下时长与释放间歇遵循高斯正态分布（Gaussian Distribution）随机微抖动，打破机械节奏，降低服务端按键特征频域检测风险。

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
[MSAP] System Diagnostics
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

## macOS DEBUG 构建

在 macOS 的项目虚拟环境安装依赖和 PyInstaller。开发时先运行相关源码测试，实机验收时使用固定 DEBUG 包。
DEBUG 与发行版使用独立的名称、Bundle ID 和用户配置。

自 V0.29.0 构建 2901 起，解压后可单独移动并打开 `MSAP Debug.app`。应用在签名前内置经清单校验的发行素材，macOS 隔离启动时也能读取。个人配置、角色样本与本地模板继续保存在 `~/Library/Application Support/MSAP Debug/`。旧版放在应用旁或用户目录的 `assets` 不会覆盖随应用更新的素材。如需改用独立素材包，可显式设置 `MSAP_ASSETS_DIR` 为绝对路径。

```bash
python -m pip install pyinstaller
python tools/build_macos_debug.py --init-local-signing
python tools/build_macos_debug.py
python tools/build_macos_debug.py --verify-only
```

初始化只做一次。脚本在当前用户的 `~/Library/Keychains/MSAP Debug Signing` 保存专用本地签名身份，
独立于默认钥匙串与系统证书信任。后续构建固定使用 `io.github.shiromaple.msap.debug` 和同一证书。
每次替换前会检查旧进程，而且只发布通过签名校验的包。需要保留签名身份时，请保留该目录。
正式构建和 `--verify-only` 都会复制单独的应用到临时目录，在空白用户目录下离线检查 MSCW Classic、MSCW Modern 和国服。检查失败时不替换旧应用。
本地证书供开发机使用。跨机器分发需要单独的发行签名。

```bash
# 用与正常启动相同的应用身份读取权限
diagnostics=$(mktemp -d)
touch "$diagnostics/permissions.json"
open -n -g -W --stdout "$diagnostics/permissions.json" \
  "$PWD/build/macos/Debug/MSAP Debug.app" --args --permissions
cat "$diagnostics/permissions.json"
# 实机验收时，用完整路径打开唯一的 DEBUG 包
open "$PWD/build/macos/Debug/MSAP Debug.app"
```

通过 `open` 运行诊断可以查询 App 自身的权限。终端直接运行包内可执行文件时，macOS 可能返回不同的权限状态。
首次实机验收时，按系统提示为 **MSAP Debug** 开启录屏和输入权限。输入授权在「隐私与安全」中的
「设备控制和数据访问」页面，旧版 macOS 将它显示为「辅助功能」。

## 怪物采集、标注与离线基准

选中 `mscw_classic` 后，点击标签栏右侧「怪物采集与标注」进行只读采集或导入 PNG。支持近似帧去重、候选框复核、复用已审姿态以及独立盲测。保持自动运行关闭。

参见[基准运行、数据标注和自训指南](benchmarks/mobs/README.md)及[首轮比较](benchmarks/mobs/baseline.md)。
可以分别评估指定 YOLO 权重、当前 OpenCV 模板、V0.3 混合检测与外部候选模板，无需启动客户端。

## 局部巡航 DEMO（MSCW Classic）

1. 站到一段有怪的连续平地，展开小地图，检查主攻、补血和补蓝键。在主程序选 `mscw_classic`。
2. 勾选「巡航模式」，选择「局部 / Local」。关闭主攻可测试纯往返（V0.1）。勾选「V0.3 仅打有怪」「按需主攻」和「怪物YOLO识别」开启按需攻击。取消「V0.3 仅打有怪」并开启「V0.2 定时主攻」可切回对照组。切换策略会停止当前运行。
3. 点击「运行 / Run」，让游戏保持前台。运行会自动开始采集。点击「暂停」松键，点击「停止采集」结束本次运行。换平台后重新运行。

无需选择 CSV 或填写地图 ID。程序在本次运行中锁定起始位置和自动识别的地图，只在同一层水平行走。
两帧地形稳定后，以起点左右各 12 个小地图像素为限，在平台边缘内收 4 像素。无法确认边界、区间太短、
离开原层、画面过期或失焦时停止输入。卡住时暂停，不跳跃脱困。参数位于当前 Profile 的
`navigation.local_patrol`，其他未校准的 Profile 不启用该模式。

V0.2 每隔至少 1.25 秒主攻一次，空场也会消耗法力。V0.3 需要锁定角色铭牌，并在连续两次新鲜观测中
直接识别到行进方向前方、同层且在射程内的怪物。失去目标、关掉检测或转向后需重新确认，不回退到定时攻击。
当前 Profile 的 `navigation.local_target` 设置最短间隔为 0.85 秒。检测可能漏掉被遮挡或尚未采样的怪物。
两种策略都受职业冷却约束，补药优先，跳过追击、补刀、拾取和定时 Buff。
顶部显示完整往返圈数、主攻指令数和 OCR 经验增量。首次到端点后开始计圈。
主攻次数不代表命中，经验读数缺失或升级回绕时需对照游戏 HUD。实测见[局部模式验收](tests/decision/README.md#局部巡航实测)。

### 遇到测谎或其他需要人工处理的提示

**请全程在场。** 定时主攻会空放，存在触发测谎的风险。先关闭「定时主攻」检查走位和接管。
看到提示时立即点红色「人工接管 / Take Over」，或使用配置的急停键（默认 F10，部分 Mac 需配合 fn）。
如果按键没有触发停机，直接点击按钮。普通失焦保护在焦点恢复后会继续运行，请使用人工接管。

局部模式下开启「测谎预警」后，程序在游戏窗口内查找当前 Profile 的标题样本，并异步检查文字。
命中疑似提示或识别报错、超时都会松键，停止移动、攻击和补药，锁定运行并发出界面提醒。开启测谎声音时会重复响铃。
在游戏中自行处理后，点「已手动处理 / Handled」解锁。确认安全后另点「运行」才能开始新一轮。
程序不会操作测谎内容。现有样例仅覆盖两种英文倒计时提示，缩放、遮挡和其他形式都可能漏报，聊天文字也可能误报。

## 战斗地图决策巡航

在目标客户端的 Profile 下设置 `navigation.decision_runtime.enabled`，并将实测战斗地图 ID
填入 `navigation.decision_preview.battle_map_id`。在主窗口选择路线巡航和对应的 CSV 路线，
启动捕获后点击「运行」。现有 Profile 默认沿用原巡航方式。地图未确认、画面过期或游戏失焦时，
决策巡航会释放移动按键。

战斗期间按 AutoPotion 配置随时检查 HP 和 MP。只有确认药水耗尽后才提示手动回城补给。
地图识别、快捷栏校准与复测流程见 [决策层验收说明](tests/decision/README.md)。

## 🧪 运行自动化测试

安装 `requirements.txt` 里的依赖后，在 Windows 或 macOS 上从仓库根目录运行。

```bash
python -m pytest -ra
```

默认运行共享用例和当前系统的专属用例，并报告其他系统的跳过原因。Qt 测试默认使用离屏模式，无需启动游戏。

- 共享用例无需平台标记，在两个系统上运行。测试核心行为时，可用替身隔离平台 API。
- 直接使用 Windows API 或依赖独立 Buff 工具的用例标记 `windows`。macOS 应用包路径和适配器用例标记 `macos`。平台专属导入放在用例或夹具内，保证另一系统也能收集测试。
- 使用 `python -m pytest -m "not windows and not macos"` 单独运行共享层。在对应系统上使用 `-m windows` 或 `-m macos` 单独运行该平台层。

macOS 捕获和输入测试使用替身，无需屏幕录制或辅助功能权限。实机权限与游戏窗口捕获仍需手动验证。

---

## ⚖️ 许可声明

本项目遵循 MIT 开源许可证。仅用于计算机视觉与自动化技术的学习与学术研究，请遵守相关游戏平台服务协议。

## 本机工具

使用「更多 → 本机性能检测」可在停止运行时比较三个档位，按需应用。使用「更多 → 角色档案与迁移」可从旧目录或 ZIP 导入角色校准、按键和地图标记。私有数据只在本机迁移。升级方法见 [Windows 构建与交接](WINDOWS_HANDOFF.md)。
