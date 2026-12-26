# V0.19.1 国服巡航与 Windows 控制台对接

本文记录巡航修复分支的原始对接约定。Windows 分支已完成合入与共用控制台接线，构建及离线验收请见 [Windows 构建与交接](WINDOWS_HANDOFF.md)。两端继续使用同一个 `classic_cn` 配置标识，不新增 `cn_classic` 或另一份游戏配置。

## 仅限尚未合入的旧分支

修复分支 `codex/cn-patrol-v0191` 基于公开快照 `352a2480ab27158d5015855f0d036d8fff3f26a8`。在 Windows 界面工作分支、工作区干净时执行以下命令。若已合入同一补丁，跳过这一步。

```powershell
git fetch origin codex/cn-patrol-v0191
git log --oneline 352a2480ab27158d5015855f0d036d8fff3f26a8..FETCH_HEAD
git cherry-pick -x 5228fb04a60a9146cb7078651dc796f8fa632a0b
```

本次公开交接只有一个提交。如果 Windows 分支已另行升级版本号，冲突时保留该端更新的版本号。沿用 V0.19.0 的外置素材。构建和原生 Windows 自检见源码根目录的 `WINDOWS_HANDOFF.md`。

## 统一界面的分工

| 入口 | Windows 端接法 |
| --- | --- |
| 版本与按键布局 | 沿用顶部选择器。只有 MSCW 展示 Classic / Modern。切换版本先结束旧执行器和监听，清除旧窗口绑定，按版本读回设置。 |
| 共用控制台 | 复用 `PatrolPanel`、模式拨动、决策区、事件记录、计时、录像、补给和全局停机。仅国服单平台已接通，其他策略和职业宏按能力禁用。 |
| 游戏 HUD | 国服用自身的小地图、职业与角色名、HP/MP、主画面名牌和模板审核记录。保留 `src/vision/classic_*.py` 和 `config/profiles/classic_cn.yaml`。版本规则留在配置和策略中。 |
| 职业与运行 | 实测身份来自 `identify_player`。用户选择与识别不一致时提示重新确认。职业建议射程传 0。仅巡航、同层索敌、定时攻击分别映射到 `walk`、`target`、`timed`。 |
| 标注与工具 | 公共范围按钮可独立标注。截图识别、保存当前画面、运行检查、角色草稿放回「工具」。模板管理沿用现有入口。 |

V0.19.0 的 `src/gui/patrol_tools.py::build_hud` 隐藏公共面板、模式开关和运行方式，再创建 `ClassicPanel`。统一布局时移除这条替换路径。同步调整 `src/gui/patrol_window.py` 的 `_available`、`_sync` 和 `_shortcut`，将可用性按版本能力计算。保留 `src/gui/classic_panel.py` 中现有的设置读写、角色复核和命令构造逻辑，可将其移到无界面的适配器。

**F8 和鼠标共用同一个启动入口。** 选择只读时一定传 `--read-only`。Windows 端已移除国服快捷键直接调用 `classic.start("execute")` 的旧分支。执行模式继续走用户确认、目标窗口身份复核和焦点检查。切回手动、失焦或收到停止回执后，等待原子进程释放输入和退出，禁止自动重启。F12 必须能打断启动等待与执行，不能代替人工解除安全锁。

## 与巡航进程通信

继续使用当前的桌面进程通信、心跳和停止通道。下列参数序列交给 `tools.patrol_worker`。预检调用 `tools.classic_session.validate_options(argv[1:], config.profile_data("classic_cn"))`，其中 `argv[0]` 为 `--classic-patrol`。工作进程会再次校验。没有新增启动参数。

| 参数组 | 约束 |
| --- | --- |
| 操作 | `--edit`、`--read-only`、`--execute` 三选一。标注不传战斗、时长、录像或补给。 |
| 窗口 | `--window`、`--pid` 和 `--identity` 同时给出，最后一项用 `identity_key(识别结果)` 生成。仅离线标注可改用 `--edit --image 文件`。 |
| 巡航 | 明确传 `--combat`。同层索敌和定时攻击均传用户配置的 `--attack`。仅巡航省略攻击键。只有同层索敌可传 `--range-px` 和 `--include-candidates`。 |
| 公共选项 | `--seconds 0` 表示不限时，启用定时器时传正整数秒。仅勾选录像时传 `--record`。HP、MP 按开关成对传 `--hp-key` 与 `--hp-pct`、`--mp-key` 与 `--mp-pct`。保留键位冲突校验。 |

## 决策与执行反馈

按 `classic_ready`、`classic`、`final` 接收范围与输出目录、帧级结果和结束状态。显示动作看 `sent`，意图看 `action` 和 `reason`。只有实际按键回执才参与执行计数。方向续按不等于再次按下，攻击回执也不能证明命中。兼容旧记录中没有 `timing` 和 `hold` 的情况。

| 反馈 | 建议显示与处理 |
| --- | --- |
| `wait_ocr` | 正在检查游戏画面。首次安全识别完成前不发键。 |
| `await_fresh` | 已松键，等待新画面。保留自动模式，无需重启。 |
| `dry_*` | 只读模拟。不要计为实际按键。 |
| `sent=left/right` 且 `reason=approach` | 正在接近同层目标。其他巡航、折返和返回内圈按 `reason` 细分。 |
| `attack`、`face_*`、`potion_*` | 分别显示攻击、转向、补给。冷却或未配置的回执单独展示。 |
| `hold.walk_expired` 或 `hold.tap_expired` 增加 | 旧方向到期松键或短按由看门狗松开。该帧可能已按新目标出手，不要据此给整轮报错。 |
| `stop=stale_frame` 且 `detail=recovery_timeout:*` | 持续无法得到有效新画面，已结束巡航。检查逐帧耗时。 |
| `human_required`、`global_stop`、`focus`、`health`、`input_error` 等 | 保留停止原因和人工确认流程，不绕过保护。 |

`trial.jsonl` 原有 `age_ms` 仍从本轮抓图流程开始计至进入执行器。新增 `timing` 中 `gap_ms` 为前后两轮起点间隔，`lookup_ms` 为请求像素前的准备，`capture_ms` 含采集与采集后窗口复核，`route_ms` 含血蓝、黄点和路线，`decision_ms` 含目标检测与决策，`actuator_ms` 含最终校验和短按等待。`frame_age_ms` 是进入执行器时当前画面的年龄，`prior_walk_age_ms` 是上一条方向依据的画面年龄。执行器发键前还会复核时间。

`hold` 在数值发生变化时写入帧记录，在 `summary.json` 给出最终累计。`walk_expired`、`tap_expired`、`stale_dropped` 和 `recoveries` 分别计方向到期、短按兜底松键、丢弃过期或无效授权、恢复次数。`last_expiry` 记录动作、原因、持键时长、超时量和依据画面的年龄。同一方向经多帧有效续按时，持键总时长可超过单帧有效期。

## 最小验收

1. 离线运行 `python -m pytest -q tests/test_classic_actuator.py tests/test_classic_hold_v191.py tests/test_classic_lease_replay.py tests/test_classic_supply_actuator.py tests/test_classic_session_v19.py`。合并界面后再测两种客户端切换、只读 F8、执行 F8、F12 与失焦松键。
2. 在 Windows 上用有同层目标的平地测试 60 秒，先不录像。检查能否超过启动几秒、实际移动、接近后出手，确认没有反复停在 `await_fresh`。再做一次 120 秒录像，核对两端折返、实际攻击和松键。
3. 发生中断时保留同目录的 `summary.json` 和 `trial.jsonl`。仅需核对过期时序时不要求录像。
