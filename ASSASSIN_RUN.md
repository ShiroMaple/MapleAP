# Assassin 运行命令

适用于 V0.19.2。使用桌面控制台时，新角色请先通过「采集形象」核对名牌、朝左、朝右和挂绳背面。确认默认键位与当前角色一致。下文命令示范使用内置角色。MSCW 沿用 `tools.trial_v15` 命令行入口和原有输出目录。旧工作树的 `tools.trial_v14` 继续保留原有行为。双职业切换和验收步骤见 [V0.15.0 整合说明](V015_INTEGRATION.md)。

Windows 国服怀旧服使用[国服单平台控制台](V019_INTEGRATION.md)。以下七组 MSCW 命令保持不变，国服单独配置攻击与补给，不套用跳镖或隐身按键。

桌面版标飞手动接管需要选择「执行」并保持游戏在前台。等「手动辅助已激活」和「触发键监听中」出现，松开触发键后再按 C 矮跳镖或 V 高跳镖。按住连续触发，两个按键共享冷却。改为地面普通攻击时手动跳镖仍可用，输出键跟随当前攻击键。两枚触发键须在游戏中留空。失焦时取消未发出的攻击并松键，切回游戏后须先松开旧触发键。按 F12 全局停机。

macOS 首次复测先用「只读」手动接管。将游戏切到前台再切回控制台，完整往返三次。游戏置前后应显示「只读监测中」，切出后应回到「等待游戏获得焦点」。验证画面可能很快，事件记录中可查 `verifying_frame` 和 `manual focused=true/false`。持续等待时请保留包含 `focus_stage`、`focus_cause` 和窗口编号的日志行。只读不监听跳镖，也不发键。切换焦点未通过时先停在这一步。

若手动跳镖没有反应，先看「事件记录」中的监听、按键、冷却和发键反馈。收到触发或发键回执都不能证明游戏命中。低血量或状态栏无法读取会终止手动辅助，记录中分别显示 `health_low` 和 `health_unreadable`。macOS 可使用包内 `--permissions` 只读检查屏幕录制、辅助功能和输入监控权限。

以下示例保留 MSCW Classic 的按键。Modern 用 `--profile mscw_modern` 并将跳跃技能改为 `--attack-key jump+q`，游戏中对应空格 + Q。两者共用旧标注，按键设置独立。程序包须配套外置素材，见 [安装与复核](V017_INTEGRATION.md)。

Windows x64 请双击 `MSAP.exe`，确认「飞侠 → 刺客」后，在决策区切为只读并核对 1366 × 768 游戏客户区。下方七条命令供 macOS 源码版使用。Windows 的离线检查、标注和失焦接管说明见 [巡航控制台](V015_GUI.md)。

轻功、快速镖及喂宠按校准默认启用。可按需添加 `--disable-buff haste`、`--disable-buff booster`、`--no-pet-food` 分别关闭，允许组合，仅对本轮生效。原有七条命令无需修改。若要临时重绑，可给 `tools.trial_v15` 添加 `--attack-binding b` 或 `--pet-food-key 6`。要启用并更改手动触发键，可追加 `--jump-macros --low-trigger j --high-trigger k`。逻辑攻击仍由 `--attack-key` 选择，原有校准和冲突检查继续生效。

**用界面运行同一套策略**

打开 V0.17.0 控制台，或在整合树运行 `.venv/bin/python -m src.main --profile mscw_classic`。露出游戏左下方等级旁边的两行文字。控制台会显示职业和角色名，再按同一客户端的名牌模板选择「飞侠 → 刺客」。显示“待核对”时先移开遮挡名字的鼠标，再检查窗口尺寸和校准素材。未配置的职业不会借用别人的模板。

**GUI 默认执行。** 初始为单平台、跳镖 A、400 px、HP 和 MP 各 50%、不限时、仅末帧与异常留尾。候选模板、同向免转身、允许仅凭预测出手、轻功、快速镖和喂宠默认开启，秒杀模式关闭。右侧决策区可切为只读，任何辅助都不发键。要对齐下方 120 秒示例，启用限时，按命令核对 HP、录像、同向免转身和手动触发键。原地模式仅攻击当前目标，按需勾选拾取和复位。

**F8** 在自动模式和手动接管之间切换。首次授权执行后约 1 秒自动切到目标窗口，失焦松键转为手动。回到游戏仅恢复已选辅助。**F12 全局停机**取消待启动、停止当前段及辅助，检查角色安全后按界面提示确认。急停不能保证按 4 隐身。限时只累计自动巡航时间。

点攻击键直接录入新键，Esc 取消。跳镖的实际出手键由自动选择弹道和手动矮跳、高跳共用。默认 C 和 V 是脚本触发键，游戏内请留空。改为已配置的 Ctrl 后默认跳跃普攻，取消「起跳」改用平地普通攻击。自动喂宠在公共栏，默认主键盘 5，当前识别黑猪。手动接管不自动补给、喂宠或打怪。

展开小地图，选择「单平台 → 绘制单平台范围」或「指定双层 → 绘制双层路线」。双层还要露出角色名牌。待机时可直接绘制。运行中调图先停止输入，保存后本轮自动采用新配置。主动切回自动时重新核对窗口、地图和起点。下方命令行中的 `--edit-bounds` 仍在启动流程内重画，保存后继续启动。

全局停机或失焦时请立即检查角色，不能假定已隐身。继续前再次确认。界面按段写入 `build/v015/gui/assassin_main/`，详见 [控制台操作和验收](V015_GUI.md)。

**收尾与异常复查**

- 单平台运行时，标题不符先停键。1 秒内恢复原图就继续。macOS 本地 OCR 读到相同标题时，最多等到 3 秒，期间不靠 OCR 单独放行。黄点被挡时，若仍能确认地图标题和当前人物名牌，可原地朝已确认的方向攻击、补给。镜头稳定、脚下空间足够且能从最近一次共同定位确认内侧方向时，短时允许向巡航区中央移动。黄点恢复后正常巡航。若连续 3 秒既没有黄点，也无法用同图名牌定位，则保护停机。建议把鼠标移出小地图。
- 常规巡航移动超时会立即松键并丢弃旧指令。当前配置下，短时连续过期允许等待新画面重新决策，恢复窗口从首次过期算起最多 1.10 秒。移动指令本身仍只有 240 毫秒有效期，持续超时及断流仍会停机。
- 非录像模式也会按需保存最近一次地图复查起始帧 `map_review.png` 和决策层异常停机帧 `incident.png`。查看 `trial.json` 对应字段，`final.jpg` 可能晚于实际触发帧。
- 仅在职业明确配置 `dark_sight`、职业与角色匹配且均已验证、本版本隐身图标通过校验时启用隐身收尾。法师使用 `release`，停机松键并提示，无隐身动作。
- 巡航异常时先松键并复核焦点、安全提示、血量和右上角图标。已有隐身不按 4。仍存活且血量过低时，若可用则先尝试一次回血，再重新检查。最多按一次 4，等待图标确认。未确认时请人工查看，避免重复按键解除隐身。失焦、人工接管、急停、输入被锁或画面不可靠时不强行按键。

适用于 macOS 上的 `MapleAP-integration` 工作树、`mscw_classic` 和角色 `assassin_main`。每段都可独立复制到终端执行，一次只运行一段。

**以下命令会向游戏发送按键。** 先站稳、确认隐身并保持人在场，结束后检查是否已恢复隐身。示例运行 120 秒，按需修改 `--seconds`。只观察时将 `--execute` 替换为 `--read-only`。

V0.15 命令行可用 `--unlimited` **替换** `--seconds 120`，不能同时指定。省略两者保留原试跑时长。长时间建议用非录像示例，保留整个日志目录内的 `trial.json` 和 `rows/` 分片。执行时可选 `--jump-macros`，支持按住 C 矮跳镖或 V 高跳镖。原命令未启用物理宏，自动跳镖仍按职业策略选高度。不要并行启动 `tools.manual_jump`。独立命令行失焦仍结束进程，需要自动转手动请用控制台。

| 策略 | 参数 | 启动时是否打开平台标注页 |
| --- | --- | --- |
| 单平台巡航 | `--floor-strategy same` | 展开小地图。自动复用同图同平台最近确认的有效标注。没有可用记录或加 `--edit-bounds` 时打开。读不到小地图或黄点会中止 |
| 指定双层 | `--floor-strategy paired` | 首次打开双层标注页，复用时可用 `--edit-bounds` 重画 |
| 多平台巡航 | `--floor-strategy auto` | 不打开。清场后允许探索其他平台，能否跨层取决于现场地形 |
| 原地挂机 | `--stationary --stationary-loot --stationary-return` | 不打开。示例开启定期拾取和驻点复位，不巡航、不追怪。请勿搭配 `--edit-bounds` 或 `--platform-atlas` |

- **录像**采用默认设置，保存编号 JPG 帧和 `trial.json`，可用于复盘。输出目录按策略、录像方式和启动时间区分。
- **非录像**加 `--final-only --no-tail`，保留 `trial.json` 和最后一张有效画面 `final.jpg`，不保存连续帧或异常尾帧。启动失败时仍可能留下诊断截图。
- 命令行「允许仅凭预测出手」默认关闭，GUI 巡航默认开启。五组巡航命令显式添加 `--predict-attacks`，怪物短暂消失时可根据刚才的移动估计位置并尝试攻击，可能打空。去掉该参数或改为 `--no-predict-attacks` 后，当前可见目标、已验证的当帧血条和遮挡复核仍可出手。预测不授予移动、转身和跳跃权限。原地挂机不接收预测参数。
- 飞侠的巡航支撑确认是 2 帧，移动稳定时间 0.10 秒，出镖后的连跳间隔 0.80 秒。原地挂机沿用独立的驻点确认。
- 以下各组均沿用跳镖、定时 BUFF、角色补给和安全保护。`--include-candidates` 沿用近期试跑设置，会加载未验证的候选怪物模板，可能误识别。只使用已验证模板时删去该项。
- 原地挂机按当帧可见、射程内的目标选择矮跳或高跳，无目标时等待。背后有怪时允许短点转向，默认受击后不会自动走回起点，建议远离平台边缘。

原地挂机支持在画面左右边缘启动，无需额外参数。完整名牌无法匹配时，可用唯一匹配的内侧半段名牌定位。脸部被挡、朝向不明时等待，不盲目转身或出镖。名牌完全被挡时仍可能无法启动。

### 标注平台近身跳镖

`same` 和 `paired` 共用近身判断。跳镖模式下，当帧确认人物位置、朝向和标注内圈安全空间时，近身同层的直接目标、已采用的有效短期预测或当帧实测血条目标都可触发原地矮跳。预测不授权追赶、转向或换层。保留高跳选择、边缘保护和已有连跳节奏。日志中 `cast_reason=marked_prediction` 表示预测目标触发了矮跳，`marked_close` 和 `paired_close` 分别对应单层和双层近身出手，血条目标另看 `inference.evidence=bar`。没有独立起跳依据时仍允许原地试攻。

### 可选秒杀模式

确定当前怪物通常一轮就能击杀时，保留巡航命令里的 `--predict-attacks` 并加上 `--one-shot`。默认关闭，每次启动独立选择。适用于 Assassin 的 same、paired 和 auto 巡航。原地挂机仅按当帧可见目标出手，不使用此参数。

实际出手后不再仅凭同一轨迹的预测位置补镖。当前仍能看见怪物或有效血条时允许补攻，其他怪物不受影响。轨迹丢失后重新识别可能视为新怪。日志查看 `one_shot` 和 `inference.feedback_events`。需要多次攻击的地图省略此参数。

### 攻击高度和收尾判断

- 跳镖使用飞侠的扇形范围。默认水平射程为 400 px，实际候选需扣除朝向死区。`--attack-reach` 只修改本轮水平距离。按角色脚底到怪物脚底的画面高度差限制向上索敌，`throw_cone.max_rise_px` 暂定 220 px。高跳只改变弹道，不额外放宽楼层限制。斜坡与低台阶仍可用高跳。
- 巡航按怪物种类保留最近 12 次有效掉血样本。样本少于 3 次用 15%，之后取中位数的 80%，限制在 15% 到 40%。首次直接命中才出现血条时，以满血估算掉血，多人同图可能高估。每次运行重新学习。
- 实际出手前须有实测低血量。出手后 0.65–1.10 秒内，如果看不到该怪和血条，暂时排除这条轨迹的预测攻击，日志记为 `finishing_guard`。保留迎面贴身 32 px 内的遮挡预测。其他目标无需等待。原有 15% 低血量持续消失判定独立保留。

## 单平台巡航

**重画当前平台**时，在下面任一单平台命令中将 `--floor-strategy same` 换成 `--floor-strategy same --edit-bounds`。站在目标平台上，保持小地图展开，鼠标移开小地图标题。标注页预填上次保存的外圈、内圈、基准高度、水平和高度容差。坡上重画时仍显示实时黄点，默认保留原基准高度，如需更换可勾选“改用当前黄点高度作为基准”。保存后脚本会复核起点并进入所选运行模式。下一次去掉 `--edit-bounds` 即可复用。

- 外圈标出实际可走平台，内圈标出巡航范围。巡航两端必须严格位于平台内。默认每端内缩 200 个游戏像素，本配置相当于 12.5 个小地图像素。窄平台留不下有效内圈时自动减小内缩量。旧单区间按平台外圈读取。
- 平台内、巡航区外可启动。空闲时向内返回，靠近巡航端点时折返。内圈宽度小于 400 个游戏像素时清场后原地等怪，仍可走向范围内确认的掉落物。达到 400 像素就继续巡逻。阈值在 `config/profiles/mscw_classic/jobs/assassin.yaml` 的 `patrol_bounds.idle_width_px`。
- 宽巡航区以小地图内圈端点为折返目标。请先确认外圈内全程可连续步行，不能含断崖。当前黄点在同图、外圈和标注高度范围内时，水平行走以人工标注为准，地面遮挡、坡面截断不阻止行走，内圈外只向内走。黄点失效或超高时停止这种授权。历史同图记录只为短期地形记忆提供参考，依据本轮黄点位移复核。清怪后继续原方向。日志中 `patrol_target` 为当前方向，`patrol_reached` 为到达端点，`local_edge` 为局部边缘提示，`marked_walk` 为黄点授权方向，`terrain_pause` 为被覆盖的局部等待原因，`platform_memory` 为地形推断，`steep_grade` 为陡坡通路。
- 首次标注时高度容差以启动黄点为中心，默认上下各 5 个小地图像素。斜坡可按两端站稳时相对起点的最大高度差调整，避开相邻层。水平越界容差只影响超出平台后的恢复计时，不扩大巡航范围。

### 单平台巡航 · 录像

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy same --include-candidates --predict-attacks \
  --execute --seconds 120 \
  --output "build/assassin/same_record_$(date +%Y%m%d_%H%M%S)"
```

### 单平台巡航 · 非录像

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy same --include-candidates --predict-attacks \
  --execute --seconds 120 --final-only --no-tail \
  --output "build/assassin/same_log_$(date +%Y%m%d_%H%M%S)"
```

## 多平台巡航

V0.15.0 的自动探索集成 V0.14.1 的楼层记忆，沿用完整巡航执行器。巡航位置、实际出手、台阶动作与宠物喂食的反馈按本次启动独立记录。

**指定双层**适合长期重复跑同一对平台。`auto` 适合射手村训练场等可自动发现通路的地形。两者共用战斗与执行层，一次运行仅选一种路线。双层标注失效时不会切换到自动探索。首次会自动打开标注页。需要重画时加 `--edit-bounds`，会预填上一次保存的两层与绳索。该模式与单平台标注分开保存，不使用 `--platform-atlas`、驻点或自动选梯。保留 `--include-candidates` 以识别红花怪 Rafflesia。

1. 展开小地图，在两层都能看清的位置打开。Rotting Shaft I 可站在传送门所在底层，也可挂在连接两层的左侧细绳中段。开跑前确认隐身、药量和飞镖库存。
2. 在截图上沿上层和下层的脚底分别拖一条黄线，标出各自实际能走的范围。默认内缩各 200 游戏像素，可再用上层巡航和下层巡航工具调整内圈。两层的高度容差不能重叠。
3. 用“绳索 X”点击左侧细绳。绿线须穿过两条黄线，允许落在内圈外。右侧通往更高层的梯子不参与换层。若从绳上起步，不要把下层高度对齐当前黄点。
4. 保存后会重新核对地图和起点，执行命令会自动开始。绳上起步先确认挂绳再爬上层。宽平台巡查、窄平台原地索敌，清场后上行对准指定绳索，刹停再起跳抓绳。下行在两层安全重叠区内单次下跳，未下去则恢复上层巡航，稍后重试，不沿绳下滑。连续确认目标层黄点、人物位置和脚下支撑后才切换边界。意外掉层记为 paired_fall，不计换层成功。
5. 首轮用录像命令。检查 `trial.json` 中 `paired_floor`、`paired_target`、`paired_xy` 与 `paired_arrivals`。核对下行 `drop_jump`、上行 `mount_up`、`switch_landed` 及两次实际落地画面。挂绳起步不计完整换层。结束确认隐身。

### Rotting Shaft I 指定双层 · 120 秒录像

沿用 `record_20261224_233544` 的配置。复用标注时不加 `--edit-bounds`。

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy paired --include-candidates --predict-attacks \
  --hp-pct 60 --mp-pct 50 --seconds 120 --scene idle_test --execute \
  --output "build/assassin/record_$(date +%Y%m%d_%H%M%S)"
```

本轮标注以小地图像素计。上层外圈 56.43–99.18，内圈 57.69–86.68，高度 147.71。下层外圈 37.92–101.90，内圈 50.42–89.40，高度 166.75。高度容差均为 ±5，水平容差 2，绳索 X 为 58.58。数据仅供本图复核，命令从本机标注读取。

上绳落地后短暂向内走，`paired_inward` 的目标记为 `entry_target`，不会改写内圈。战斗跳跃短时标记为 `paired_airborne`。查看 `sent=attack` 行的 `cast_mode`（ground、low、high）和 `cast_reason` 分辨出手方式和原因。按键次数不能代表命中次数。

### 多平台巡航 · 录像

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy auto --include-candidates --predict-attacks \
  --execute --seconds 120 \
  --output "build/assassin/auto_record_$(date +%Y%m%d_%H%M%S)"
```

### 多平台巡航 · 非录像

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy auto --include-candidates --predict-attacks \
  --execute --seconds 120 --final-only --no-tail \
  --output "build/assassin/auto_log_$(date +%Y%m%d_%H%M%S)"
```

## 原地挂机

原地出手、拾取和复位分别验收。离线回放能确认遮挡时的定位与返回方向，实际回到驻点和物品入包还要看实机画面。

**下方录像和非录像命令均开启定期拾取和驻点复位。** 启动前请在目标位置站稳并展开小地图，无需标注。脚本用首次稳定站位作驻点，能读到小地图时也记录地图特征和黄点。原地挂机仍不巡航、不跨层。

- `--stationary-return` 持续检查偏移，不要求再次掉血。偏离驻点后优先复位，回到附近才允许发起下一轮拾取。
- 只在当前帧确认角色、同层和连续通路时短按移动。短暂遮挡时停键并保留目标。小地图换图、明显跨层或路径不明时不会强行走回。开跑时未能读取小地图的场次只能依据稳定镜头判断。
- 当前 Assassin 配置下，回程范围为 420 像素，距驻点 26 像素内算到达。复位每次最多 4 秒，失败后冷却 5 秒，连续两次失败会停走。日志出现 `max_attempts` 时请手动回到驻点，确认到达后会重置次数。
- `trial.json` 中用 `return_origin` 和 `position` 对照驻点和实际位置，结合 `return_status`、`sent` 中的 `return_left` / `return_right` 检查是否到达。

如需关闭其中一项，可按下表替换整组原地挂机参数。首次使用请站稳再启动，确认游戏内拾取键与当前 Profile 的 `keybindings.loot` 一致。所有组合均跳过平台标注页。

| 需要的行为 | 参数 |
| --- | --- |
| 只在原地打怪 | `--stationary` |
| 原地打怪，仅开启驻点复位 | `--stationary --stationary-return` |
| 原地打怪，定期捡物并回到驻点 | `--stationary --stationary-loot` |
| 同时开启拾取和驻点复位 | `--stationary --stationary-loot --stationary-return` |

在 [Assassin 职业配置](config/profiles/mscw_classic/jobs/assassin.yaml) 的 `stationary_loot` 中调整参数。

- 首轮确认可达掉落后开始计时，空闲约 1 秒可提前出发。持续战斗时等到 60 秒，仍须有当前可达的掉落才出发。两次出发至少间隔 `interval_sec`（默认 60 秒），避免反复追捡同一堆。这是试跑间隔，掉落实际寿命尚未测定。
- 到达后等宠物 0.8 秒，仍看见目标时每堆最多补按 3 次。去程与复查合计最多 12 秒，拾取流程的回程预算为 4 秒。超时后由驻点复位接管本次回程，即使单独开启拾取也无需再受击。
- 在 `trial.json` 查看 `stats.stationary_loot` 的触发、实际按键、拒绝和退出汇总。逐帧 `stationary_loot.status` 说明当前判断，`sent` 中的 `loot_approach_*`、`loot_pick`、`loot_return_*` 分别记录接近、补捡和回程。核对 `returned` 与角色位置确认到达。

拾取模式只在确认与驻点同层、地面连续且有停步余量时短按走动。接近后先给宠物拾取机会，仍能看到掉落时再尝试按拾取键。拾取结束后独立回程，无需开启驻点复位。无法确认安全路径时不强行走回，不会为坡下的物品跳下平台。按过拾取键或物品消失都不能证明已入包。

### 原地挂机 · 录像

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --stationary --stationary-loot --stationary-return --include-candidates \
  --execute --seconds 120 \
  --output "build/assassin/stationary_record_$(date +%Y%m%d_%H%M%S)"
```

### 原地挂机 · 非录像

```bash
cd "$HOME/Documents/ChatGPT/MapleAP-integration" && \
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --stationary --stationary-loot --stationary-return --include-candidates \
  --execute --seconds 120 --final-only --no-tail \
  --output "build/assassin/stationary_log_$(date +%Y%m%d_%H%M%S)"
```
