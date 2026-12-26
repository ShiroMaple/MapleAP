# V0.15.0 双职业整合与实机验收

V0.16.1 沿用本页的命令行和职业策略。Windows x64 单文件版与 macOS 共用巡航控制台，启动及只读验收见 [控制台说明](V015_GUI.md)。

当前工作树为 `$HOME/Documents/ChatGPT/MapleAP-integration`，分支为 `codex/integration-v015`。[macOS 控制台与双模式清单](V015_GUI.md) 和命令行共用 `tools.trial_v15`。已校准职业的 GUI 默认执行、不限时、仅末帧与异常留尾。首次执行需确认。F8 切换模式，F12 全局停机。自动运行失焦后松键并转到手动接管，同一游戏窗口回焦后只恢复已选辅助。再次自动运行会复核窗口、角色和本轮最新的地图配置。命令行仍按一次运行结束。安装包另行验收。保留原有开发树和 `codex/assassin-v015-snapshot` 供回归对照。

## 先检查启动条件

使用本工作树自己的 Python 环境。以下两条检查不读取游戏画面、不发送按键，不要求同时登录两个角色。

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic --job magician --character shiftgolf --attack-key a --floor-strategy same --check-loadout && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic --job assassin --character assassin_main --attack-key jump+a --floor-strategy same --predict-attacks --check-loadout
```

| 项目 | Magician / shiftgolf | Assassin / assassin_main |
| --- | --- | --- |
| 选招 | `direct`，Magic Claw，A | `throw`，本轮选 `jump+a`，共用手动跳镖执行模块 |
| 范围 | 矩形，水平 300 px，上 90 px、下 55 px，需同层 | 扇形，水平 400 px，上下各 20°，脚底向上高差上限 220 px |
| 运动稳定 / 巡航支撑确认 | 0.16 秒 / 3 帧 | 0.10 秒 / 2 帧 |
| 冷却 / 跟进 / 重复出手 | 0.45 / 0.55 / 0.85 秒 | 0.70 / 0.85 / 0.80 秒 |
| 允许仅凭预测出手 | GUI 默认开，命令行默认关。开启时要求当帧位置、朝向和同平台证据，只能原地施法 | GUI 默认开，命令行默认关。下面的飞侠命令显式开启，怪物短暂消失时可按预测位置攻击 |
| 停机 | `release`，松键并报警，玩家负责角色安全 | `dark_sight`，松键后按安全条件复查隐身状态，再决定是否尝试一次主键盘 4，最终人工确认 |

- 水平距离是配置值。选目标会扣除朝向死区，并检查高度和地形。`--attack-reach` 仅覆盖本轮水平距离。移动点按、转身及攻击按住时长可按职业独立调整，目前两职业保留相同的已用时长。
- `--predict-attacks` 只允许用短时轨迹作为攻击证据。`--no-predict-attacks` 或省略该选项可关闭。预测不能单独授权走路、转身、跳跃或换层。飞侠标注内圈可以提供独立起跳依据。当前帧的有效目标和血条按各职业原条件处理。
- `--one-shot` 需要同时打开 `--predict-attacks`，仅在实际出手后取消对该轨迹的盲攻。飞侠驻点模式只按当帧目标出手，不能开启「允许仅凭预测出手」或「秒杀模式」。
- `same` 在当前层巡航，`auto` 使用短期楼层记忆。手绘边界、指定双层的 `paired`、飞侠跳镖驻点与回位拾取按已校准能力开放。当前法师没有标注与驻点校准。见 [飞侠七组命令](ASSASSIN_RUN.md)。
- 失焦、急停、人工接管、输入锁等保护不允许额外发送隐身键。隐身键是切换键。飞侠收尾时，先看右上角图标和人物状态，已隐身时不要再按 4。
- GUI 的「手动接管」只在前台处理已选定时增益和职业宏。「全局停机」同时禁止手动辅助。交接仅保留同窗口身份、下次增益时间和最近攻击时间，定位与待执行命令全部重建。
- GUI 关闭限时对应 `--unlimited`，启用时用 `--seconds N`。只统计自动段。命令行兼容原先的默认时长，飞侠执行时可加 `--jump-macros`。不限时的逐帧日志用 `iter_trial_rows` 读取，不能只看 `trial.json` 内嵌的 `rows`。

## 第一轮实机

以下命令会向游戏发键，由玩家或受托的 Skydive 执行。每次只运行一条，使用与命令匹配的角色，保持人在场。先确认没有其他脚本控窗、画面尺寸为已标定的 1366×796、药品充足、快捷键正确。两职业各录 120 秒，出现足以定位的问题或安全风险即可提前结束。首轮先检查同层巡航。确认实机结果后再扩展到多层、驻点或长时间非录像运行。

### 飞侠先跑 120 秒录像

先站稳并确认隐身，展开小地图。原工作树的私人地图标注没有迁移。首次遇到无可用标注的地图时，按页面提示标出平台与巡航区。要主动重画则加 `--edit-bounds`。

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy same --include-candidates --predict-attacks \
  --hp-pct 60 --mp-pct 50 --seconds 120 --scene v015_assassin --execute \
  --output "build/v015/assassin_record_$(date +%Y%m%d_%H%M%S)"
```

关注同层贴身连跳是否被迫等落地、上坡有高差时是否改用高跳、上层或地下不可达目标是否被排除。观察巡航到达内圈端点后的折返、补给是否及时以及停机隐身图标。地图没有相应场景时记为未观察。收尾未确认隐身时由玩家处理。

### 法师另跑 120 秒录像

切换到 shiftgolf 后再执行。选择可连续步行、有同层怪物的安全平台。法师收尾后需要玩家接手，提前准备安全位置。

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job magician --character shiftgolf --attack-key a \
  --floor-strategy same --include-candidates --no-predict-attacks \
  --hp-pct 50 --mp-pct 50 --seconds 120 --scene v015_magician --execute \
  --output "build/v015/magician_record_$(date +%Y%m%d_%H%M%S)"
```

关注同层索敌、转向、A 施法与追击。不能有飞侠攻击连招、飞侠 Buff 或收尾隐身。下方法师命令默认不允许只凭消失的怪物轨迹出手。若以后单独验证法师试攻，将 `--no-predict-attacks` 换为 `--predict-attacks`，其余条件保持不变。

保留输出目录和异常的大致秒数，说明是否主动切焦。核对 `trial.json` 中的 `version`、`job`、`attack_strategy`、`predict_attacks`、`support_settle_frames`、`exit_strategy` 和停机记录。先看决策 `action`，再看实际执行 `sent`、`jump_press_time`、`attack_press_time`，最后用录像确认命中与位移。其他玩家的伤害不能算入本角色。

## 代码与离线证据

| 范围 | 入口 |
| --- | --- |
| 桌面控制台 | [职业与环境设置](src/gui/patrol_panel.py)、[运行和暂停](src/gui/patrol_window.py)、[状态映射](src/gui/patrol_state.py)、[子进程](tools/patrol_worker.py) |
| 模式切换与长时记录 | [手动辅助](tools/patrol_assist.py)、[执行器内的物理宏](tools/patrol_macros.py)、[窗口与冷却交接](tools/patrol_handoff.py)、[日志读写](tools/patrol_journal.py) |
| 配置、校准和退出权限 | [loadout.py](src/decision/loadout.py)、[职业设置](config/profiles/mscw_classic/jobs/)、[退出保护](src/decision/exit_hide.py) |
| 统一范围和独立选招 | [attack_strategy.py](src/decision/attack_strategy.py)、[throw_policy.py](src/decision/throw_policy.py) |
| 预测与当帧证据 | [patrol_options.py](src/decision/patrol_options.py)、[local_battle.py](src/decision/local_battle.py) |
| 入口与执行反馈 | [trial_v15.py](tools/trial_v15.py)、[试跑循环](tools/trial_v111.py)、[共用执行器](tools/trial_v14.py)、[楼层记忆](tools/trial_v141.py) |

执行 `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q tests/test_v15*.py tests/test_attack_strategy.py tests/test_job_capabilities.py tests/test_exit_hide.py` 检查两职业、预测授权、命令和收尾。完整回归使用 `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -ra`。

- 本地对照采用巡航分支 `beda315` 的法师和飞侠快照 `9a64719`。分别取 4 段、8 段连续 100 帧，按相同窗口重放。固定已发现的物种，使用日志中的生命、魔力和补药反馈，使用既有 JPEG 回放对比度。校正职业支撑确认帧数后，1,200 帧所比较的动作、原因、方向、目标、攻击模式、证据和补给一致。回放中只有 6 次攻击决策，不能评估完整的识别召回或实战收益。
- 再对上述录像选取有战斗的片段，使用已有 JPEG 回放颜色容差，起始帧分别为法师 1300 和飞侠 2365、5404，各取 100 条，和上组存在重叠。两版在这三段的所比字段一致，攻击决策分别为 9、7、10 次。仅切换 V0.15.0 飞侠的预测权限后，纯轨迹攻击决策从 13 次变为 0 次，4 次画面直接支持的攻击帧号不变。没有修改实机阈值。压缩帧会损失颜色信息，不能据此推算实机漏检率。
- [历史目标复核](tests/test_v15_replays.py) 使用法师 119 条水平距离记录和飞侠 832 条水平与垂直距离记录。其中 228 条飞侠直接目标记录具有有效平台及瞄点，重算得到普通跳镖模式 221 条、高跳模式 7 条。日志复核不证明实际按键或伤害。
- 历史录像和个人地图留在本地。部分早期台阶录像已经裁剪，缺图时只能核对已有决策反馈。没有本地样本的检出会跳过相应历史用例。工作树内的配置与按键模拟不依赖私人录像。

## 整合范围与对照版本

源工作树的未提交内容在独立工作树中整理。验收时可直接按下列提交查看差异。各批测试有重叠，不能累加为回归总数。

| 批次 | 内容与独立验收 |
| --- | --- |
| 巡航 `8842fc8` → `beda315` | 保留命令约定，迁移仍有样本的恢复用例。已清理的旧爬梯截图无法回放，保留模拟爬梯验证。巡航与恢复测试 58 项通过。 |
| 飞侠 `7fb79d0` → `e25cfb2` | 整理驻点跳镖、前景遮挡与截断名牌、锚点回位、拾取和地标素材。驻点测试 65 项通过。 |
| 飞侠快照 `9a64719` | 迁移保留的录像和日志引用，补齐三种语言的配置说明。相关回归 383 项通过。云层原型保存在 [离线对照工具](tools/cloud_match.py) 和同版本配置中，相关 20 项通过。巡航不调用该原型。 |
| 合并 `8186305` 后 | 补齐楼层记忆与实际执行器之间的移动、出手、台阶与喂食反馈，按职业拆分配置、范围、策略和退出权限。联调问题先用相同角色、地图和相同预测开关与原工作树对比。 |

原分支与快照可继续用于定位回归。个人录像、地图标注、日志和本机 Python 环境均未提交。正式并入主分支前还需完成实机验收。
