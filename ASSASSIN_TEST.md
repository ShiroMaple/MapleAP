# Assassin 底层台阶实测交接

由 Skydive 负责实机。Codex 只改代码和离线验收。本轮使用 **5 分钟跳 A 录像版**，在备忘录命令中增加一项 `--platform-atlas assets/templates/profiles/mscw_classic/maps/burnt-land-v.draft.json`。不带这项仍是自动判地的对照组。

## 开始前

- 确认没有其他脚本控窗。角色在 The Burnt Land V 底层，能看到相邻台阶，药品充足、游戏内无对话框且聊天框未激活。
- 先在游戏画面确认人物已经隐身。若明确未隐身，在游戏前台单按主键盘 4，待人物持续半透明并确认未再受碰撞伤害。避免把受击闪烁当成隐身。状态不明先不要启动，已隐身不要再按。
- 先核对 [标注草稿](build/assassin/phases/map/annotate.html) 与当前地图。它只覆盖底层与右侧相邻一级，最左界是录像覆盖边界。场景、地标、分辨率或落脚线不符时先记录偏差，勿盲跑。若已重新导出，命令中的路径改用校验过的新文件。
- 离线检查可用下面命令去掉 `--execute`，加 `--check-loadout`。实测只启动一次。

```bash
cd $HOME/Documents/ChatGPT/MapleAP-assassin &&
.venv/bin/python -m tools.trial_v14 --profile mscw_classic \
  --job assassin --character assassin_main --attack-key jump+a \
  --floor-strategy same --seconds 300 --include-candidates \
  --platform-atlas assets/templates/profiles/mscw_classic/maps/burnt-land-v.draft.json \
  --hp-pct 60 --mp-pct 50 --scene idle_test --execute \
  --output "build/assassin/record_$(date +%Y%m%d_%H%M%S)"
```

## 本轮重点

1. 以本角色名牌为准，先看底层中段能否走出上一轮的短折返区。无怪时选两处相距较远的固定地标，记录经过它们的秒数和方向。相机滚动时结合小地图，不能只看人物在屏幕中的横坐标。
2. 有怪时区分三种情况。远处同层单侧有怪应朝它接近或等它进入射程，射程内优先攻击，清场后恢复巡航。若连续背离目标、在空地反复折返或有行走动作却不前进，记录起止秒数、目标方向、受击及遮挡情况。
3. 重点盯右侧上阶和反向下阶。记录接近、起跳、落脚、继续移动的时间，注明是否遇到怪物或被击退。台阶下攻击高台目标时，区分起跳、投掷特效、飞镖经过阶沿、怪物受击四个时刻。旁人伤害和单独的按键记录不能证明命中。
4. 回报终端的 `stop`、`jump_combo`、录像目录和上述时间点。若出现 `exploration_stalled`，保留停机前至少 5 秒的录像及日志，说明人物是被墙挡住、受击后退、原地站立还是确实在走。不要为了复现连续重启。
5. 同时记录滚屏或遮挡时的地标偏移、人物相对岩壁的位置和方向。定位中断、方向突然反转、走向边界却没有起跳均标明秒数。弱候选只试投一次普通站立 A，注意与正常跳 A 区分。记录云层、受击数字、重叠、宠物或前景遮挡下的空投及漏打。
6. 保留完整的 `trial.json` 和编号 JPG。回看对照 `atlas.status/offset/floor/landmarks`、`ledge_candidate`、`ledge_token`、`ledge_reject_reason`、`ledge_hold_ms`、`sent`、`occlusion_review`、`inference.evidence`。跳过隐身时同时回报 `exit_hide.reason`。详见 [实施与离线证据](ASSASSIN_PHASES.md)。

## 观察和收尾

- 全程有人看护，正常时保持游戏前台。不要手动帮角色越阶。观察开始后能否正常攻击，清怪后是否恢复巡航，在阶前是否反复折返、原地跳或停住。记录异常发生在开跑后第几秒、有无可攻击目标。
- 至少记录一次向上越阶和一次反向下阶，以角色落在相邻台面并继续移动或战斗为准。跳攻、单次按键或下落到另一层都不能算越阶成功。没有遇到台阶就记为未覆盖。
- 遇到危险立即急停并接管。正常到时保持游戏前台直至收尾结束。脚本会在安全检查通过后尝试隐身。Skydive 必须目视复核，未生效时待动作结束、确认窗口和角色状态后按主键盘 4 并复查，已经隐身切勿重复按键。失焦、急停、低血或特殊警报时脚本不补按，优先人工处理危险和警报，再确认隐身。确认安全后再切换到终端。
- 回报录像目录、实际时长、停机原因、开始与结束隐身状态、上下阶时间点及异常。主动切焦点单独标记。跑满 300 秒、无异常停机和长时间无故呆立、没有离开底层、上下阶均有画面证据才能判定本轮通过。本轮只跑录像版。回看通过后再另行安排不录像版稳定性复查。
