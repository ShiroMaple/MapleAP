# 新会话交接提示词 · MSCW 二转 Assassin

V0.15.0 整合在 `$HOME/Documents/ChatGPT/MapleAP-integration` 的 `codex/integration-v015` 分支内进行。先阅读 `AGENTS.md`、`rules.md`、[整合说明](V015_INTEGRATION.md)，执行 `pwd`、`git status -sb` 和 `git worktree list`，用本树的 `.venv/bin/python`。保留 `MapleAP-assassin` 和巡航开发树作对照。不要切换或改动其他工作树。

单平台巡航、多平台巡航和原地挂机的录像与非录像命令见 [Assassin 运行命令](ASSASSIN_RUN.md)。[V0.16.1 控制台](V015_GUI.md) 使用左下角职业和姓名识别角色，按 F8 在自动与手动之间切换。进入自动时延迟 1 秒切窗。失焦松键并转手动，回焦只恢复所选的定时增益和跳镖宏。按 F12 全局停机，巡航中触发后须在界面确认，禁止接着发送隐身键。计时器默认关闭，开启后只计自动段。运行中可改标注，切回自动时读新范围，重新定位，不沿用旧指令。

## 当前战斗约定

目标是尽快打出有机会命中的一镖。补给和有效输出优先于巡航定位。减少出手前的空等，同时保留高跳镖起跳后到出镖之间的必要时差。

| 场景 | 已确定的取舍 | 回归测试 |
| --- | --- | --- |
| 地图库或滚动地图单平台，角色被推离内圈 | 优先回撤至内圈转向余量以内，脚下支撑缺失时停步复核，保留补给。朝向未知时须有当帧双重定位和向内空间。清场时连续检测到局部边缘先刹车，反侧足够宽才换向复核。 | test_knockback、test_patrol_interval |
| MSCW Classic 刺客自动巡航，已授权跳镖 | 默认 `shadow` 对照。校准后可设 `adaptive`，当帧同层实测、平射路径完整畅通且最近怪的预计间距安全时，在执行器最终复核后将矮跳改为直接攻击。不覆盖已选高跳、击退回避和安全限制。 | test_adaptive_throw |
| 近身预测试攻 | 标记内圈等独立依据仍按原规则授权矮跳。启用已校准的自适应策略后，若无起跳授权且预测近身风险高，仅放弃本次盲攻，不消耗冷却。缺失体型、速度等必要证据时保留原策略。 | test_adaptive_throw、test_paired_combat |
| 跳镖模式，同层近身、当帧看见怪、起跳安全 | 冷却允许就矮跳镖。不要为等落地或等模板再次出现统一增加等待。 | test_close_throw |
| MSCW Classic 刺客手动接管，持续按住矮跳镖键 | 按上次攻击键发出后的时间加 `manual_low_repeat_sec`，扣除本次抽取的起跳延迟来安排起跳。攻击按键仍受冷却限制。松键、切高跳、失焦、增益和交接均放弃连发计划。 | test_manual_macro_livepath、test_jump_sequence |
| 自动战斗已成功矮跳，仍在原处同向作战 | 以实际出镖时间和职业 repeat_sec 计下一次出手。目标当帧可见、仍在原起跳区域时直接续跳，不等平台重建。此权限只允许原地续跳，不能用于走路、转身或越阶。 | test_repeat_throw |
| same / paired 近身同层，显式开启 `--predict-attacks` | 当前人物、朝向、标注内圈与高度独立确认安全时，直接目标、已采用的有效预测与实测血条目标均可原地矮跳。预测本身不授权跳跃、走路或转向。无起跳依据时仍可站地试攻。 | test_paired_combat、test_close_throw、test_local_battle |
| 巡航显式启用 `--predict-attacks --one-shot` | 实际出手才取消该轨迹的盲攻。保留当帧直接目标、有效血条和其他怪物。默认关闭。 | test_local_battle、test_v14_cli |
| 预计击杀或目标在高层 | 仅短时排除该轨迹的盲攻，保留迎面贴身遮挡预测。高跳不得叠加到脚底高度差上限。 | test_finishing_shot、test_step_throw |
| 靠边且同层内侧怪物即将贴身 | 只在出手时用已有怪物轨迹、朝向和背后空间检查击退。只凭当前落脚证据朝平台内部短移，危险仍在时允许站地出手。不得用预测授权走路。200px 是击退风险估计，不能当作全局禁跳或禁走距离。 | test_knockback |
| 台阶或上坡挡住低弹道 | 结合怪物中心、脚底和路径选择高跳镖。近身距离不能覆盖已选的高跳。目标短暂被挡时避免对已知障碍平射。 | test_step_throw、test_close_throw |
| 地下、弹道被挡、连续未确认命中 | 按地形和反馈换打法或跳过该目标。目标重新露出后恢复评估。 | test_trajectory |

修改前检查 `src/decision/attack_strategy.py`、`src/decision/throw_policy.py` 和 `tools/trial_v14.py` 的选招与执行顺序。先说明这次要改变哪个场景、保留哪些例外。若改变已有取舍，同步记录新依据和回归用例，避免下次从单段录像推导全局规则。始终遵守 rules.md 的安全保护。

离线检查用 `.venv/bin/python -m pytest -q tests/test_{close_throw,knockback,home_return,repeat_throw,jump_sequence,step_throw,trajectory,local_battle,throw_priority}.py`。按同层、台阶、遮挡分别复核录像，区分决策、实际按键和命中。对照提交 `5b4efb1` 的近身改动只做过离线验证。实机由 Skydive 负责，开始前及结束后确认隐身。

### 原地挂机（独立可选）

把角色放在适合原地跳镖的位置，确认开跑前已隐身。以下命令只读观察 30 秒，有人在场实测时将 `--read-only` 换成 `--execute`。

```bash
.venv/bin/python -m tools.trial_v15 --profile mscw_classic \
  --job assassin --character assassin_main --stationary --attack-key jump+a --include-candidates \
  --read-only --seconds 30 --output "build/assassin/still_$(date +%Y%m%d_%H%M%S)"
```

示例沿用近期试跑的 `--include-candidates`，会加载未验证的候选怪物模板，可能误识别。只用已验证模板时去掉该参数。

仅用当帧可见的怪物选目标，按相对高度和射程选矮跳或高跳。背后有目标时可短点转向，无目标时等待。保留定时 BUFF、补给和安全停机。默认不判断脚下平台、边缘或弹道障碍，不巡航、默认不走去拾取，默认不会在受击位移后自动走回起点。可选复位见 [运行命令](ASSASSIN_RUN.md)。请避开边缘，结束时确认隐身。恢复单平台巡航时把 `--stationary` 换为 `--floor-strategy same`。

### 驻点复位与拾取

`--stationary-return` 记录首次稳定站位，持续维护同层驻点。地图和黄点可用时复核地图身份、层高及镜头偏移。Shallow Passage 左墙按实录处理黄点裁切和石柱纵向偏移。禁止用旧通路或小地图黄点单独授权走路。验证用例见 `test_stationary_anchor.py`，可选录像 `stationary_record_20261224_010605` 的 1507 至 1596 帧覆盖坡口回程，第 3832 帧覆盖落到下层。

`--stationary-loot` 只配合 `--stationary` 使用，独立于 `--stationary-return`。两项同时开启时，拾取期间由拾取流程独占移动，回程超时交给驻点复位，未回位前禁止再次出发。参数组合与验收要点见 [运行命令](ASSASSIN_RUN.md#原地挂机)。回放时应分别检查目标确认、实际方向键、拾取尝试、返回驻点和物品入包，不能仅凭决策行认定成功。

### 手动和自动跳镖

GUI 的 C / V 辅助可在自动和手动两种模式使用。自动运行时由唯一的执行线程处理玩家触发，避免与自动出招和增益重叠。CLI 的 `--jump-macros` 为可选执行参数。不要再开一份独立宏。切换沿用同一窗口与进程的增益计时和出手冷却，回焦时仍按住的触发键要先松开。回归见 `test_patrol_handoff`、`test_patrol_assist` 和 `test_patrol_modes`。

手动工具 `tools.manual_jump` 独立运行，C 矮跳、V 高跳，游戏里两键留空。按住重复，松手停止后续动作。自动巡航仍用 `--attack-key jump+a`，策略选高度。不要同时运行手动和巡航工具。2027-01-01 的 Windows 录屏中，V0.28.11 与旧宏各 10 跳，平均起跳间隔分别约 841 和 700 毫秒。旧宏松键后的 620 毫秒还要加起跳延迟和持键时间。手动矮跳连发以 700 毫秒攻击间隔为目标，高跳延迟仍从跳键按下算起。

回归样本 `record_20261223_013528` 第 341 帧在原高度但导航平台尚未恢复，直接目标允许续跳。第 957 帧已落往下层，不能继承上层连跳。只在出手时检查作战区域，不计算逐帧落地状态。命中率、最短可用周期和掉台原因仍需实机核对。

### 单平台巡航范围

Assassin 的 `trial_v15 --floor-strategy same` 默认启用，不需要新增参数。先把角色放到要巡航的那层，站稳并展开小地图。标注使用小地图窗口内部的原生像素，和浏览器缩放无关。不要根据角色在另一层时的截图保存底层范围。

- 启动时按客户端、角色、标题特征、小地图尺寸、黄点高度和横坐标查找唯一范围。首次标注或找不到唯一匹配时会打开本地 HTML，分别标出平台和巡航区间，设置水平与高度容差并保存。旧区间作平台外圈，巡航内圈默认两侧各缩 200 游戏像素，过窄时自动缩减。内圈宽度小于 400 游戏像素才在清场后原地等待，配置见职业 patrol_bounds.idle_width_px。可用 `--edit-bounds` 主动重画。关闭或超时会中止启动。保存后复核窗口和起始位置，标注时间不计入巡航。用户数据在忽略目录 `config/maps/patrol_bounds/`，不提交到仓库。
- `--check-loadout` 只检查离线配置，不能证明地图有标注。`--check-startup` 不创建标注。地图标题、UI 尺寸或站立层变化可能要求重画。重画时以当前站立高度为基准，注意高度带重叠时的层级选择。
- 运行中距巡航端点 1.5 像素限制向外移动，超出内圈向内纠偏。默认超出平台外圈 2 像素后启动恢复计时。偏离起始高度超过所选高度容差时限制走动。向上腾空且暂时没有落脚证据时，按已校准的跳高给出余量，落地后仍按原高度带检查，已有的相邻台阶返回逻辑仍须看到真实落脚证据。越界 4 秒未恢复、连续 3 秒无法通过黄点或同图名牌定位、或复核后仍确认地图不匹配时保护停机。结束时目视确认隐身，人工接管时禁止继续发键。
- 单平台黄点被挡时，检查当帧地图标题和名牌。`patrol_bounds.source=nameplate` 表示仅用主画面定位，不伪造黄点。允许原地攻击、补给。镜头稳定、最近共同定位仍有效且脚下有空间时，允许向巡航区内侧短移，不靠旧坐标续按或跨台阶。回归见 `test_marker_fallback.py`。
- 常规巡航移动过期一律松键丢弃。短时波动记为 `await_fresh` 并重新决策，不延长按键有效期。当前相邻复核间隔须小于 0.55 秒，恢复窗口从首次过期计最多 1.10 秒。回归见 `test_patrol_expiry.py`。
- 范围内沿用坡道跟随和连接台阶检测。内圈清场时连续看到同侧局部边缘，停步并核对反方向余量，下一帧重新确认后才移动，不计作到达端点。台阶和足够宽的落脚区需在标注内，接近和起跳仍受输入时效、执行反馈和落地验证约束。中段连续矮跳和高跳镖的冷却与出手延迟不变。发生受击位移仍可越界。
- 查看 `trial.json` 顶层及逐帧的 `patrol_bounds`，结合 `sent`、`ledge_*` 和录像区分提议、实际按键和成功落地。离线回归包括 `test_patrol_bounds`、`test_bounded_patrol`、`test_ledge_move`、`test_walk36`、`test_v14_cli`。
- Excavation Site III 参考旧录像 `record_20261222_012258/1.jpg` 的 156 × 177 小地图，底层约 Y=145.5，按用户红箭头覆盖整段地面，实存配置为 X=24 到 131.5，容差 2。必须复核当前地图和黄点所在层，禁止作为其它地图默认值。

### 单平台右端受击样本

`record_20261223_020549` 第 1486 帧背后空间足够，应保留矮跳。第 1621 帧角色朝左，右侧仅余 104px。第 1625 帧出现紫色 265，随后角色向右移动约 193px。第 1644 帧原逻辑把主平台高度 363 重置为 423。复核时同时检查原始按键时刻和整段重放，后者可能提前数帧选招。新指令不能改变已录制的落点，返回成功须用真实后续落地验收。

未加载 atlas 的 Assassin 单平台模式在意外落到相邻下方台阶后保留原平台世界范围。补给继续优先。先核对当前画面中的原平台边缘，再向内靠近并上跳。动作进度以执行反馈为准，余量不足被拒不能算跳过。至少连续两帧回到原高度和原水平区间才恢复巡航。返跳限 4 秒、最多两次实际起跳，超时或再次落到其他层时停机接管。见 `src/decision/home_return.py`。保留正常斜坡和计划内台阶路线。

验收分开记录防掉台和掉台后恢复。固定录像的下层画面不会响应新按键，触发返跳超时符合预期。模拟上层画面只能验证状态切换。实机记录实际位置、`knockback_inward`、`home_return`、`ledge_confirmed_hold_ms` 和 `home_return_landed`。没有发生掉台时应注明返跳未覆盖。

## 目标与边界

以冻结的 `v0.14`（`78c5193`）为实战对照，两个分支已共享职业和角色配置提交 `90e716c`。本线目标是让一名二转 Assassin 在没有地图数据、预设路线的情况下高效、稳定地练级，先验证单层战斗，再测跨层。魔法师 ShiftGolf 由另一个会话在 `codex/patrol-dev` 推进 V0.14.1。不要直接合并整条开发线。通用修复、职业参数、角色素材请分别提交，记录适合回流的提交号和验证结果。未经要求不推送远端。

Python 3.12.12 独立环境已就绪。Antigravity CLI 使用 `agy --model gemini-helium-xhigh -p "任务描述"`，必要时用 `$HOME/.local/bin/agy`。代码委派后由你验收。当前没有本会话的游戏操作授权，不要自行向客户端发送按键。约定实机采集时先确认另一个会话已停止控制同一游戏窗口，保留失焦保护、急停、低血量保护、测谎提醒和人工接管。用户一般愿意自己执行测试命令并让你分析录像。

## 首次建档步骤（历史，已建档角色无需重复）

1. 离线核对以下命令。第一条在未校准时应明确退出，第二条应通过。不要为消除提示而直接修改校准状态。

   ```bash
   .venv/bin/python -m tools.trial_v15 --profile mscw_classic --job assassin --character assassin_main --attack-key jump+a --check-loadout
   .venv/bin/python -m pytest -q tests/test_trial_loadout.py tests/test_v14_cli.py tests/test_v14.py
   ```
2. 先检查已有只读截图工具。缺少能力就准备一个不依赖名牌定位的只读采样入口，减少手工裁剪。请用户确认角色名称、主攻技能及键位、跳跃键、HP/MP 药键、是否有近身普攻切换、飞镖和增益需求。需要实机画面时再通知用户。采集原始分辨率的站立、左右朝向、背向爬绳和攻击姿势。不要假定与魔法师的判定框、节奏或键位相同。
3. 只在 `config/profiles/mscw_classic/jobs/assassin.yaml` 填技能、水平和垂直射程、冷却及输入间隔。在 `config/profiles/mscw_classic/characters/assassin_main.yaml` 填角色键位、补给、朝向区域、背面可见高度和按怪物种类的施放次数。`assassin_main` 是本地标识，实际名牌由图像决定。素材放在 `assets/templates/profiles/mscw_classic/characters/assassin_main/`，使用二值字形 `plate.png`、灰度 `left.png`、`right.png`、`back.png`，名牌尺寸自动读取。若药键变化，需核对 `mscw_classic.yaml` 的库存槽位校准。不要复制魔法师图片或把未知值当成实测值。
4. 入口为 `src/decision/loadout.py`、`tools/trial_v14.py` 和共享运行器 `tools/trial_v111.py`。两份配置初始为 `pending`。有实际样本和初始参数后才改为 `provisional`，先通过离线检查和只读录像，核验定位、真实朝向和目标距离。确认校准并标为 `verified` 后再安排有人在场的短测。命令要始终显式传两项 ID，省略时仍默认魔法师。不要沿用旧命令里的 `--attack-reach 300` 覆盖职业射程。
5. 建议首次只读命令如下，采集前先与用户约定时间。保留完整帧，后续授权实测时换用 `--execute`。默认时长为 180 秒，首次建议短测。

   ```bash
   .venv/bin/python -m tools.trial_v15 --profile mscw_classic \
     --job assassin --character assassin_main --floor-strategy same \
     --read-only --seconds 30 --scene assassin_first \
     --output "build/assassin/manual_$(date +%Y%m%d_%H%M%S)"
   ```

## 验收与回流

实战问题、代码入口、提交取舍和 V0.14.1 接入验证见 [Assassin 实战复盘与主线回流指南](ASSASSIN_LESSONS.md)。

先看 `trial.json` 的版本、职业、角色、技能、射程、运行时间、停止原因，再对照关键帧。区分攻击决策、真实按键和伤害反馈。重点关注近距离攻击是否变招、远距离命中、受击后恢复、换向、群怪处理、空放和补给。短测先确认能打、能走、能补给，避免陷入像素级校准。两层以上测试改用 `--floor-strategy auto`。对比时注明地图、时长、怪物密度及其他玩家影响。只需提交代码、必要素材和简短结论，录像及环境留在本地。

### Excavation Site III 岩石台阶回归

- 上层交接点小地图高度 103.5，用户已有区间 41.5–101。实测 `record_20261223_032132` 在旧版 8c30463 按 120 秒 deadline 正常结束，实际横向 52.5–82.5，不能据此声称已走完全程。收尾按 4 后目视灰色半透明。
- 帧 926–935 的右侧斜台阶被旧识别器漏掉。启用 `ledge_move.bounded_rock_step` 后，仅在已标注的巡航模式下按岩面、台阶连接、上沿坡度和宽度核实落点。连续两帧确认再接近，仍按当前真实距离判断起跳。区间缩短到 87 时应拒绝落点。帧 1769、1777、1781 左侧枝条和木堆引发误跳，1808 落在原高度。此类负例须保留。见 `tests/test_bounded_rock_step.py`。
- 底层围栏遮挡见 `run_20261223_030719/final.jpg`。只在连续观测的平地交集足够宽、当前小地图位置符合、无真实台阶或斜坡证据时，允许跨越局部材质线。见 `tests/test_bounded_flat.py`。
- 后续复测使用已有起点配置与录像，确认右台阶接近、起跳、落地和反向下阶，并核对两侧折返。不能把离线重放中的接近意图当作游戏里已落地。

### 底层遮挡与移动优先级

- 保留 `run_20261223_071607` 作为反例。快速检查完整名牌失败 1426 次，其中同帧主定位仍有效 1419 次。把 `track_renew.auth_at/side` 对回原行的 `time/action`，可定位 633 次由此造成的 `track_vetoed`。另有真实边缘、朝向和垂直位移拦截，避免追求否决总数归零。
- Assassin 已标注范围的 `same` 巡航中，先检查安全与时效。黄点在同图同层安全方向时，快速匹配漏检只放弃续按，记录 `track_renew.status=hold_only`，让主定位接手。主定位也丢失时看 `patrol_bounds.minimap_recovery`，只允许当帧黄点支持的水平短移。黄点无进展、越界、掉层或失效时不能持续盲走。名牌恢复后立即清除本轮停步状态，保留正常战斗节奏。
- 修改局部策略时跑 `tests/test_move_evidence_priority.py`，同时检查连续跳镖、边缘和时效回归。实测看右侧遮挡区能否双向穿过、恢复后能否继续打怪、端点能否向内折返。按键日志不能证明人物完成位移。
