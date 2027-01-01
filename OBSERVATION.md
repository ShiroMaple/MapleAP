# MapleAP 本机运行观测

## V0.30.1 · 运行模式和战斗回执

两端新记录按 `manual`、`stationary`、`patrol` 区分手动、原地和巡航，客户端单独标识。旧国服记录仍可按 `route_mode` 还原。国服的 `inference` 复用本帧目标和脚底位置核对血条，不授权任何按键。前后目标不唯一、跟踪重置、血条缺读或没有执行回执时，不能据此推断命中。回看缺证据的旧记录时，保留实际发键计数。

## V0.29.0 · 位置证据

MSCW 巡航遇到地形不确定时，查看决策记录 `minimap_terrain`。其中 `timeout_sec` 是地形重试时限，`deadline` 是生效的单调时钟截止时间，`deadline_source` 和 `retry_remaining_sec` 标明计时来源与剩余秒数。只有已配准且具备独立滚动校验的地图才能复核偏弱的原图匹配。`detail_retry=pending` 表示仍在等第二帧，`confirmed` 表示两帧独立复核一致。初次配准和地图库写入仍使用原校验。

进入会话恢复后，决策日志会暂停。可在同一运行目录查看 `recovery.jsonl`。`waiting` 记录触发帧（若有）、决策层与执行器的原因和地形时限，`checking` 约每秒记录当前复核阶段，`first_fix` 记录首次有效观察，`confirmed` 表示复核通过，`ended` 表示等待终止。按 `elapsed_sec` 查看耗时。此文件仅保存在本机。

遇到平台等待时，`player_evidence.support_wait` 可区分高于平台或跳跃中（`airborne`）、正在确认落地（`landing`）、同层但未测得脚下平台（`platform_missing`）、边缘保护（`edge_guard`）和证据不足（`unknown`）。这些分类只用于诊断，不参与发键。

自动和原地模式的决策记录增加 `localization`。先看 `state`，再看 `source`、`measured_screen` 和 `measured_map`。`confirmed` 表示名牌和黄点同时核对成功，`map` 保留地图定位，`screen` 保留屏幕定位，`estimated` 仅有短期推算，`lost` 缺少定位证据，`conflict` 表示证据冲突。最后三种都不计为已定位。

`screen` 是游戏客户区坐标，`minimap` 使用当前地图或已配准的巡航坐标。两者可能包含推算值，实测标志只对对应字段有效。`marker_avatar` 表示黄点引导下的当前形象复核，`marker_camera` 和 `plate_camera` 表示通过镜头位移推算另一组坐标。`anchor_ms` 为联合实测距本帧的毫秒数。状态中不包含姓名、截图或模板。

## V0.28.12 · 运行中等待

当状态为 `waiting` 时，`reason` 为本次等待的触发原因。此时旧读数和旧决策失效。收到 `resumed` 后同一轮回到 `running`。先检查观测文件的新鲜度，避免把已断开的实例当作正在等待。自动巡航日志的 `wait_reasons` 按进入等待的次数统计。

V0.20 起，桌面版自动、原地、国服及手动辅助都可在运行中查询。MSCW 命令行通过 `tools.trial_v15` 进入。预览、地图编辑和配置检查不代表巡航启动。观测只复制运行数据，不连接游戏，不参与控制台的心跳、授权或停机。

## 启动诊断

Windows 的 `MapleAP-Diagnose.exe` 可在没有远程服务的电脑上运行。把它放到本次使用的 `MSAP.exe` 旁，以运行 MapleAP 的同一账号双击。它在进程内调用只读 MCP，检查最近 24 小时内最多三轮，另从同目录的 `logs/msap.log` 末尾提取时间、版本、已知错误类别和少量数值。它不启动游戏、监听网络、上传文件或改写配置。生成的 `MapleAP-Diagnosis-*.json` 默认放在工具旁。目录不可写时，改存到用户主目录。

报告中的 `selection` 是导出时的选择。请按 `snapshot_utc`、`status.run_id` 和应用日志的本地时间核对故障轮次。报告是历史资料，停止后的读数不能作为当前血量。若 `log.state` 为 `absent`，请确认工具与主程序在同一个文件夹中。若 `runs` 为空，查看 `log.signals`。错误类别仅能辅助定位，无法恢复未保存的记录。原始日志、画面、用户名、角色名和按键不会写入报告。运行指标、时间、屏幕坐标和随机会话编号仍会保留，分享前请确认收件人。

V0.28.7 起，桌面端尝试启动自动或手动模式，在产生工作进程快照前失败时会记录单独的 `stopped` 快照，`reason` 为 `startup_failed`。最后的 `terminal.phase` 和 `terminal.status` 标明失败阶段和已知错误。旧版的 `minimap / marker_missing` 合并了小地图边框、标记和标题校验失败，`bounds / bounds_missing` 表示未能确定平台范围，`capture / invalid_frame` 表示画面尺寸不符。无法识别的错误保留为通用启动错误，请查看程序旁的日志。执行开关仅代表申请的权限，此类快照没有实际发键回执。只看预览、单独编辑范围和用户取消均不产生启动失败记录。已有工作进程快照时优先保留它。设置 `MAPLEAP_TELEMETRY=0` 同时关闭启动快照。

V0.28.8 起，国服怀旧服在启动检查中保留具体原因。只有初次缺少黄点才会在原窗口复取一次新帧，多个候选时不猜测。复查仍需通过身份、地图和安全判定。

| 阶段 | 状态 | 推荐检查 |
| --- | --- | --- |
| `capture` | `capture_none`、`invalid_frame` | 游戏窗口是否可见，分辨率与画面格式是否符合所选客户端 |
| `minimap` | `canvas_missing` | 展开小地图，露出四周边框 |
| `minimap` | `marker_missing`、`marker_ambiguous` | 检查黄点是否可见，是否被遮挡或出现多个候选 |
| `minimap` | `title_missing` | 露出地图标题 |
| `bounds` | `bounds_missing` | 先在控制台绘制当前平台的可走范围 |

源码环境在独立的 MCP 环境里运行 `python -m tools.mapleap_diagnose`。Windows 可用 `python tools/build_mapleap_mcp.py --diagnose` 打包并验证导出工具。常规 MCP 命令和通信方式均保持不变。

## 临时共享游戏画面

V0.28.8 在本机标准输入输出和专用 OpenSSH 读取器提供 `get_screenshot`。诊断报告、局域网单次分享和常规运行快照均不含图像。旧读取器只有四项查询，需升级读取器和游戏端主程序，并将新工具加入读取端的 `enabled_tools`。

1. 在运行 MapleAP 的电脑上选择「更多 → MCP 画面授权 → 仅小地图」。完整游戏画面可能包含角色、聊天和其他玩家，仅在需要时另行授权。
2. 需要时按 F7 获取画面。无需开启录像或按 F8。界面显示「更多 · MCP」时，可在同一菜单选择「不共享」。暂停获取画面、F12 全局停机或关闭控制台也会结束共享，最长 10 分钟。设置 `MAPLEAP_TELEMETRY=0` 可关闭观测和共享。
3. 读取端请求 `get_screenshot`，默认 `region="minimap"`。只在完整画面已获许可时才可用 `region="game"`。返回状态为 `ok` 时附 PNG 和采集时间、`age_ms`、尺寸及客户端标识。只能查看当前授权期间的最近画面，不能浏览磁盘文件、选择桌面区域或启动采集。

共享复用按窗口采集的已有画面，授权期间后台最多约每 3 秒更新一次，忙时跳过。观测目录为每个获准的范围暂存最新 PNG，撤销时清理，不写入历史报告。超过 8 秒的帧拒绝返回。共享期满后需重新授权，客户端已经收到的图像无法撤回。

| 返回状态 | 处理 |
| --- | --- |
| `not_shared` | 未获授权、已撤销或请求超出范围 |
| `no_frame`、`stale` | 确认正在获取画面，等待下一次更新 |
| `minimap_not_visible` | 小地图边框不可见，不会自动改发整张游戏画面 |
| `window_only` | 桌面区域采集可能含其他窗口。仅支持按窗口采集的 PrintWindow 或 ScreenCaptureKit |
| `invalid_frame`、`frame_unavailable` | 当前图片无效或编码失败，稍后重试 |

## Windows 原生 OpenSSH 长期只读查询

本方案给一台专用于 MapleAP 诊断的 Windows 电脑启用系统自带的 OpenSSH Server。需要目标机的本地管理员权限，安装前请核对两台电脑的局域网地址和运行游戏助手的账号。已有独立 SSH 服务、自动启动或自定义配置时，安装工具会停止，请保留原来的管理方式。Windows 功能和本地账号的支持范围见 [微软安装说明](https://learn.microsoft.com/zh-cn/windows-server/administration/openssh/openssh_install_firstuse) 和 [Windows SSH 密钥管理](https://learn.microsoft.com/zh-cn/windows-server/administration/openssh/openssh_keymanagement)。

1. 读取端准备一把只用于该目标机的 Ed25519 密钥，在独立 MCP 环境中用 `python tools/build_mapleap_mcp.py --ssh` 生成带日志分类的只读工具。用 `python -m tools.package_mapleap_ssh 192.168.1.20 192.168.1.30 C:/Users/me/.ssh/mapleap.pub build/MapleAP-SSH-test.zip` 生成专用安装包。示例第一个地址是目标机，第二个是读取端。只分发该压缩包，私钥留在读取电脑。
2. 在目标机本地解压到出错的 `MSAP.exe` 旁，或在它运行时安装。用同一 Windows 管理员账号右键 `Install.cmd`，选择以管理员身份运行，核对账号和地址后输入 Y。若出现错误请检查终端提示，不要清空原有 SSH 配置。安装工具会添加缺少的 Windows 可选组件，限定防火墙来源，核对服务生效配置，设置自动启动。生成的 `MapleAP-SSH-Ready.json` 仅含地址、账号、公钥、版本标记与程序校验值。通过可信渠道把它交回读取电脑。
3. 读取电脑从自己的安装包提取原始 `MapleAP-SSH-Pair.json`，运行 `python -m tools.mapleap_ssh_client Ready.json MapleAP-SSH-Pair.json C:/Users/me/.ssh/mapleap build/remote-check --label mapleap_windows`，用实际回执路径替换 `Ready.json`。程序只接受本次配对的地址、端口、客户端公钥和程序校验值。目标机公钥单独保存在私钥旁的 `.known_hosts` 文件。主机公钥发生变化时应重新核对电脑和安装记录。首次查询成功后会写入脱敏报告和可附加到 Codex 项目配置的 TOML。不同电脑应使用不同的服务名。
4. 读取端 SSH 使用无终端模式。目标机将所有会话固定到 `MapleAP-MCP-SSH.exe`。提供四项运行查询和单独授权的画面查询，不提供远程终端、任意文件传输、密码登录或转发。未指定运行编号的 `get_status` 会附带目标机当前应用日志中已识别的信号和最近运行编号。游戏未启动、运行账号变化、程序目录更换或没有观测文件时，应核对新旧记录的时间。SSH 安装不需要再次启动巡航。
5. 升级时退出旧版，将同一配对的新安装包解压到新版 `MSAP.exe` 旁或直属子目录。以管理员身份运行 `Install.cmd`，检查更新提示并输入 Y。升级会核对原有账号、地址、程序和公钥，更新读取器及日志来源，保留主机身份、服务和防火墙。读取端重新连接即可，原主机公钥保持不变。如果需要重新运行回执校验，应使用新版生成的回执和对应配对文件。
6. 在目标机上以管理员身份运行 `Remove.cmd` 可撤销这次配对和专用防火墙规则，恢复此前保存的服务启动方式和配置。Windows OpenSSH 可选组件保留。地址或账号改变时，先撤销原有专用设置再按新信息配对。

## Windows 同一局域网单次查询

正常启动 MapleAP 不会监听局域网。若两台电脑尚未开启远程服务，可以单独使用配对工具。只需要离线报告时，直接运行上面的 `MapleAP-Diagnose.exe`。

1. 在诊断电脑的独立 MCP 环境中运行 `python tools/build_mapleap_mcp.py --share`。该命令会编译工具，并在本机回环地址用模拟数据检查一次连接。
2. 用实际的局域网 IPv4 地址替换下例，目录要用全新的名称。第一个地址是运行游戏的电脑，第二个是诊断电脑。执行 `python -m tools.mapleap_pair issue 192.168.1.20 192.168.1.30 build/session-01`。默认有效 60 分钟。`--minutes` 可指定最多 1,440 分钟。
3. **只将新目录里的 MapleAP-Share.zip 交给目标电脑**。不要发送目录、`MapleAP-Reader.json` 或单独的配对文件。配对包只供本次私人排查使用，请勿发布到仓库或公共下载页。
4. 目标电脑将压缩包里的两个文件解压到出错的 `MSAP.exe` 旁。用同一账号运行 `MapleAP-Share.exe`，核对屏幕中的两台电脑地址。输入 Y 并回车，才会在指定的本机地址等待配对。直接回车取消。连接受阻可改用离线报告，程序不会修改防火墙。
5. 出现等待连接提示后，诊断电脑运行 `python -m tools.mapleap_pair fetch build/session-01`。读取成功会在该目录生成报告，`source_ip` 标明来源。用目标机时间、程序版本和运行编号核对最近一次故障。

每次打开最多接受一个通过双向 TLS 校验且来源地址相符的连接。等待上限 3 分钟，查询上限 45 秒，关闭窗口可提前结束。工具只提供既有的四个只读查询，首次状态附带本次程序目录的已知日志信号和最近运行编号。收集器最多读取三轮。目标机不接受远端指定文件路径、按键或控制指令。配对身份不会安装到系统。运行结束后请删除两侧配对材料，避免有效期内被重复使用。配对文件过期或地址改变后应重新生成。

## 连接同机 Agent

Windows 单独提供普通权限的 `MapleAP-MCP.exe`。在可信项目的 `.codex/config.toml` 中加入以下设置，把示例路径换成本机实际绝对路径。服务由客户端启动，不能双击后等它弹窗。

```toml
[mcp_servers.mapleap]
command = 'C:/MapleAP/MapleAP-MCP.exe'
enabled_tools = ["get_status", "get_metrics", "wait_events", "explain_event", "get_screenshot"]
startup_timeout_sec = 20
tool_timeout_sec = 40
```

在项目目录用 `codex mcp get mapleap` 核对。配置生效后，先向 Agent 询问当前状态。若当前会话尚未发现服务，在该项目新建会话。[Codex 项目配置](https://learn.chatgpt.com/docs/config-file/config-basic)和[MCP 连接方式](https://learn.chatgpt.com/docs/extend/mcp?surface=desktop)说明了可信项目、标准输入输出与工具许可列表。

macOS 和源码开发者可在独立 Python 3.12 环境安装 `requirements-mcp.txt`，使用该环境的 Python 绝对路径作为 command，设置 `args = ["-m", "tools.mapleap_mcp"]` 及项目根目录的 `cwd`。这套环境无需安装游戏端的 Qt 或视觉库。Windows 独立打包请参照 `tools/build_mapleap_mcp.py`。MCP 包独立于日常巡航应用。

## 从 Windows 读取同一局域网的 Mac

在 Mac 上使用运行 MapleAP 的同一用户，准备源码和独立 MCP 环境。确认已有 SSH 主机别名、主机密钥和免交互登录可用后，Windows 可将下面的服务与本机 `mapleap` 并列配置。替换示例别名和路径。SSH 直接承载标准输入输出，无须开放 MCP 网络端口。

```toml
[mcp_servers.mapleap_mac]
command = 'C:/Windows/System32/OpenSSH/ssh.exe'
args = ['-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', 'MyMac', 'cd /path/to/MapleAP && exec /path/to/.venv-mcp/bin/python -B -u -m tools.mapleap_mcp']
enabled_tools = ["get_status", "get_metrics", "wait_events", "explain_event", "get_screenshot"]
startup_timeout_sec = 20
tool_timeout_sec = 40
```

先用 Mac 服务的 `get_status` 核对版本、运行编号、状态和快照时效。切换运行后使用新编号。已停止的快照仅供复盘。Windows 和 Mac 观测服务应分别查询。

V0.28.5 起，`decision.return_dx` 是经复核的水平偏移，正数在驻点右侧。`return_priority_px` 是优先复位距离，单位同为游戏画面像素。`return_status`、`return_cause` 和 `return_attempts` 可解释为何等待、进攻或回程。单平台看 `decision.patrol_state`。有地形校准时，`decision.minimap_terrain` 可提供对齐结果和小地图横移像素 `shift_x`。缺测字段不能当成零。耗时 `return_ms` 已包含前景核对的 `return_ground_ms`。核实实际发键还需看 `execution`。

## 工具与使用方式

| 只读工具 | 常用参数 | 解释 |
| --- | --- | --- |
| `get_status` | 可省略 `run_id` | 查看运行状态、最近决策和执行、血蓝有效性与画面年龄。若多开返回 `select_run`，需明确选择 |
| `get_metrics` | `run_id`、`window_sec` 取 10、30 或 60 | `window` 为最近时间窗，`total` 为本轮累计。分段包括截图、等待、识别、决策与实际下发 |
| `wait_events` | `run_id`、`after_seq`、`timeout_sec`、`limit` | 一次最多 50 条，最长 30 秒，超时返回空批。正常等待可取消，互不抢占事件 |
| `explain_event` | `run_id`、`seq` | 查看该事件和前后的证据。参数为事件序号，不能用游戏帧号替代 |
| `get_screenshot` | 可省略 `region`，默认 `minimap` | 读取一张当前获准共享的游戏画面。先核对授权范围和画面年龄，详见[临时共享游戏画面](#临时共享游戏画面) |

建议对 Agent 说「帮我观察这轮巡航，重点看连续慢扫描、补给被拦、定位丢失和恢复，异常时告诉我，停机后总结，不控制游戏」。只有 Agent 在执行该任务时才会持续等待，MapleAP 自己保留所有现场警报和保护。

1. 先读状态，核对 `execute`、`profile`、`readings_current`，记下 `run_id` 和 `seq`。用最近的 `seq` 只等新事件，或者从 0 开始补读保留的历史。
2. 每批用 `next_seq` 继续，`more` 为真时立即续读。`gap` 指游标之前被覆盖的事件，`dropped` 指发布端漏掉的观测。两者都不是游戏的漏按次数。连续慢扫描只发起止事件，实际次数在统计中。
3. 多个窗口或工作进程用随机 `console_id` 分组。同一窗口切换自动与手动后，无参数查询按最大的有效 `segment_id` 选择新段，允许中间跳号。即使旧段最后写入或来不及写停机，也优先看已经发布的新段。不同窗口各自独立。先重新查询 `run_id` 再等待，不要复用旧游标。指定原 `run_id` 可回查该段最后发布的内容。
4. `idle` 表示没有可用快照。超过 2 秒未刷新标为 `stale`，超过 8 秒标为 `disconnected`，两者都不能证明角色状态或程序已停。收到明确的 `stopped` 后查看终止原因和该事件。被时效检查直接拦下的帧无普通决策行，单独记录在事件里。过期提示只用于观测。
5. 分位数按最近秩计算。窗口额外容量耗尽时会标注 `truncated`，累计耗时超过 4096 个样本后有界抽样，见每段 `sampled` 和 `n`。累计次数及最大值不抽样。并行耗时有重叠。不可直接把各段或各段的 P95 相加。收到 `stopping` 时固定统计时间窗，后续保存录像不会把停机前的数据挤出窗口。

## 补给与调度

MSCW 的 `timing.supply_check_age_ms` 从截图请求算到库存与补给判断完成。`stock_ms` 与 `supply_ms` 分别表示库存识别和补给判断耗时。回执中的 `supply_discarded` 只统计过期，`supply_cooldown` 表示按键前复核发现同种药仍在冷却，`superseded` 表示更新决策已取代旧请求。三种情况都不新增用药冷却。

`timing.load_level` 为 0、1、2 时，预览最短间隔依次为正常的 1、2、4 倍。判断依据是决策耗时占既有指令有效期的比例。负载持续下降后逐级恢复。前景近期有明确目标且有充足时间完成轮转时，才允许降低纯候选批次的扫描频率。跳过一个时段不会前移批次游标，后台统计中的 `candidate_deferrals` 记录实际推迟次数。已验证模板、现场警报、时效、录像和控制心跳照常处理。启动前设置 `MAPLEAP_LOAD_BUDGET=0` 可对照原始扫描与预览节奏。

## 记录边界

只读模式的模拟按键单列。实际下发回执也不能证明命中或实际回血。状态、决策、执行和最近事件分开呈现。每段保留 96 个事件与最近 24 条决策或执行明细。旧事件仍有自身证据，邻近明细可能已覆盖。完整回溯仍用原来的分片和日志。

后台通常每秒发布两次，重要变化短时合并。写入失败或读者退出不会阻塞输入。Windows 的目录为 `%LOCALAPPDATA%\MapleAP\observations\v1`，macOS 为 `~/Library/Application Support/MapleAP/observations/v1`。只读取最近一天的快照，下一次启动时清理过期快照。设置绝对路径 `MAPLEAP_TELEMETRY_DIR` 可隔离测试，需让客户端和游戏端使用同一目录。在游戏端设置 `MAPLEAP_TELEMETRY=0` 可关闭发布。

常规数据快照不含角色姓名、聊天原文、截图、磁盘路径、窗口标题和真实按键。经单独授权取得的完整游戏画面可能包含以上可见信息。服务不监听网络、不支持远程控制或读取任意文件。Agent 客户端会按自身设置处理工具返回的数据。Windows 端的工具不会自动连接 Mac 上的会话。

## 怎么判断角色为什么停下

在 `get_status` 中同时检查 `readings_current`、`decision`、`execution` 和 `terminal`。最后一次决策和最后一条按键回执可能分属不同帧。停机也可能发生在新画面形成决策之前。若终止帧是血量过低或读数无效，顶层血量以终止证据为准，历史决策保留原读数。

MSCW 的 `decision.player_evidence` 用不同字段描述定位。

| 字段 | 如何解读 |
| --- | --- |
| `plate`、`plate_score`、`confirmations` | 完整名牌、边缘残片、等待复核、匹配歧义、缺失或未知。单帧高分不能代替确认帧数 |
| `fresh_plate`、`prior_plate_ms` | 是否在当前画面确认了名牌，距上次可信定位多久。切换场景、间隔过长或地图冲突会清空连续性 |
| `marker`、`minimap` | 小地图证据与黄点坐标。`position` 是屏幕坐标，两者不能互换 |
| `head`、`facing` | 头部线索与当前朝向。被攻击动作遮住时可能无法确认 |
| `camera`、`platform` | 镜头和落脚点是否有当帧依据。镜头未恢复时，局部找到的名牌不会自动恢复场景坐标 |
| `recovery_blocked` | 唯一名牌仍在复核，这一帧没有按黄点发起横移。原定位超时继续计算 |

角色未动时还应核对目标是否存在、`eligible`、`target_dx`、`target_dy`、`target_evidence`、决策理由和按键回执。缺字段表示此模式没有提供该观察。国服独立报告黄点和屏幕位置，补给帧未检查屏幕位置时不计为丢失名牌。

## 怎么判断打怪和补给效率

`get_metrics` 的 `window.effectiveness` 与 `total.effectiveness` 分别表示选定时间窗和本轮累计。离线日志复盘也输出 `total.effectiveness`。时间以毫秒计，每项带样本量、分位数和总和。只有明确的采集、决策和按键时间才能用于计算。没有样本时返回空值，旧快照可能没有这组指标。

- `attack.eligible_episodes` 是连续可攻击时段数。`first_press_ms` 从首个可攻击画面计到本段首次实际按下攻击。`interval_ms` 为相邻有效攻击按键间隔。跨帧跳攻可能在决策为等待时才按下攻击，单看攻击意图次数会漏掉这些回执。
- `cooldown_ms`、`facing_wait_ms` 和 `review_wait_ms` 按相邻观察时间计算。最后一项只列可攻、有明确未发送回执并已排除冷却、转向确认和补给优先的待查时段，详见 `wait_reasons`。没有新帧时不外推等待时长。
- `turn_sent` 仅计有转身依据的实际按键。`same_side_turns` 是连续同侧转向次数，普通巡航步行不算。命中、击杀、空放和经验没有独立证据时均为 `unavailable`。
- `hp` 与 `mp` 分别给出低值、请求、拒绝、发出和后续观察。重点看 `below_to_press_ms`、`rejection_to_press_ms` 和 `press_to_rise_ms`。按键后 2 秒内只有新采集的读数能作为回升证据。观察中断、下一剂替换或时钟缺失会单列为未知。库存变化另列，持续受伤也可能掩盖回血。2 秒只是统计窗口，不改变补给策略。
- `position.recovery_ms` 需要明确的丢失与恢复。`integrity` 标明缺失、重复和过迟到达的数据。时间窗统计会更新尚在观察中的补给结果，补给结果归入对应回执的时间窗。

`wait_events` 可收到 `health_low`、`health_recovered`、`supply_requested` 和实际补给回执。健康事件按当时生效的回血阈值判断，不能代替游戏端的紧急血量保护。阈值热改会断开前一段低值记录，避免把移动滑块误报成回血。

## 补给复核事件

`health_falling` 表示两秒内四次有效 HP 读数连续下降且已低于用户补给线。`supply_blocked` 表示同类补给连续两次被拦截，不含冷却、只读模拟和旧决策被替代。实际按键后两秒的观测窗内未见回升，且下一笔仍未回升时，分为库存减少 `supply_stock_used`、未见减少 `supply_stock_unchanged`、缺库存对照 `supply_no_rise`。持续受伤也会抵消药效。缺键时、缺读数或被下次用药打断时不能认定药品失效。程序只根据原有耗尽检查报告药品用完。以上均只表示观察结果，不触发额外按键。自动模式同步到事件记录。

`supply_to_decision_ms` 是提出需求后到决策结束的耗时。`supply_dispatch_age_ms` 和 `supply_press_age_ms` 均从采集时间算起，分别到开始执行与确认按下对应药键。镜头预计算只引用同一帧及其原始遮罩。可设 `MAPLEAP_CAMERA_PREFETCH=0` 做离线对照。

## 经验、经济和战斗证据

开启记录后，`get_metrics` 在原有的 `window` 和 `total` 之外附带可选的 `efficiency`。该段按运行编号累计，最多每秒刷新一次，切换工作进程后重新计时。读取 `earnings.exp_per_hour`、`exp_per_hour_5m`、`eta_sec`、`meso_change`、`meso_per_hour` 前，先检查 `quality` 中的 `partial`、`meso_partial`、`small_sample`、`stale` 和各项覆盖时长。手动接管另看 `paused`。没有读数时值为空。MCP 不含绝对钱包余额、历史分组、图表点、人物、手动明细或目录。

`efficiency.reader` 可核对采样、复用、跳过、字节量和耗时。`combat.hp_drop` 是同目标后续血量下降次数，不能直接归为命中。可用 `activity` 复核连续区间内的时间分布、首攻和用药回执。数据缺失时不跨段推断。手动标记只在本地回放显示。详细口径见 [效率说明](EFFICIENCY.md)。

## 补给优先和性能档位

`supply_yield_ms` 计入撤销旧动作、等待执行器锁的用时，包含在 `supply_to_decision_ms` 中。`settings_notify_ms` 是设置变更消息的耗时，`publish_ms` 是提交到进入单槽队列之前的用时。这两段与 `queue_ms` 存在重叠。已有的 `supply_dispatch_age_ms` 与 `supply_press_age_ms` 均以画面时间为起点。各阶段不可直接相加。

若按住期间停机，原日志的 `sent` 保留停止原因，`supply_pressed` 和 `supply_press_time` 独立记录已派送的剂量和时间。对同一回执只统计一次，按键派送无法证明药已生效。通过读数、库存和失败提示交叉核对。

本机检测只比较离线像素任务。均衡、低占用和性能优先的视觉线程数分别为 6、3、8，OpenCV 上限依次为 8、2、8。设置同时控制预览频率、尺寸、预览与异常片段的 JPEG 质量。高负载下仍会降频。实际巡航请结合 `decision_age_ms`、`late_scans` 和补给延迟复核。
