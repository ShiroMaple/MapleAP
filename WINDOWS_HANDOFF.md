# MapleAP V0.28.8 · Windows 构建与交接

本版国服小地图定位、名牌识别和错误分类的回归见 `tests/test_classic_minimap_start.py`。小地图两种黄点的视觉条件仅写入国服配置。原生编辑器保存后应能从地图库复读同一张地图。未能可靠检测到连续平台时，需先手动画线。

[临时共享游戏画面](OBSERVATION.md#临时共享游戏画面)需要匹配的新版主程序和读取端。主程序、独立本机读取器和配对后的 SSH 读取器分别打包。针对具体主机生成的配对包只交给对应设备，不要随桌面版分发。用模拟窗口检查授权、撤销、切换运行模式和过期，桌面区域采集应拒绝返回画面。验收见 `tests/test_game_view.py`、`tests/test_mcp_view.py`、`tests/test_mcp_stdio.py` 和 `tests/test_mcp_ssh.py`。

两端共用 PatrolPanel 和 patrol_preferences.json，国服由 ClassicPanel 适配独立执行器。先在 1160 × 800 检查四个路线标签、采集形象、图层、Classic 与 Modern 切换，再检查新角色药键和旧配置迁移。F7 获取画面，F8 切换模式，F12 停机。低血量默认松键停机，回城键预填 `=`。模拟进程切换的回归在 tests/test_classic_console_v191.py。国服实机需另行核验职业、朝向、热键和绳索动作。

V0.28.2 在预览线程低频提取原尺寸小地图，负载上升时让出采集机会。界面进程在独立线程拼图，按客户端保存到 `config/maps/survey/`，不要把本机数据库打进发布包。回归时检查三个配置的「更多 → 地图管理」、自动采集开关、单图暂停、重建和撤销。检查导出 PNG 不含标记，未观测区域透明。

窗口内的单平台和双平台编辑器通过现有工作进程交换图像、坐标与保存回执，便携包无需 HTML 文件或本机网页服务。地图库按画布、角色标识摘要和模式保存范围。跨轮次的提交、重建中或已被替换的底图都须拒绝。用临时目录复测上移与左移扩图、撤销重建、保存失败、F12 和模式交接。

Forbidden Entrance 的单平台、双平台和原地复位按当前参考地形独立校正，日志字段为 `minimap_terrain` 和 `return_observation`。先用原图和录像核对地形偏移、原始黄点和校正后坐标，再验证边缘和中段切换。地图库的二维配准结果不能直接授权走位。

桌面端共用 `config/config_default.yaml` 的 `patrol_desktop` 默认值，HP 警戒线 10%，药品阈值各 50%。应用只在启动时传入本轮收尾选择，原命令行未传参时仍按原配置。低血量记录中的 `health_exit.pressed` 仅代表发键，不能用于推断安全区。测试无需让角色进入危险血量。

参见[本机运行观测](OBSERVATION.md)。MCP 以独立普通权限进程运行，巡航主程序无需安装 MCP SDK。

实机不可用时，优先用[离线回放](REPLAY.md)对照同一套录像。纯日志复核、像素重算和真实出招结果要分开报告。

V0.23 在名牌信号等待复核时暂停黄点恢复横移。用 `pixels --published-only` 复核跳帧，检查 `player_evidence` 和同帧回执。没有独立证据时保留命中、空放、击杀和经验为未知。角色证据在 `src/decision/player_evidence.py`，观测和离线复盘共用 `src/telemetry/effectiveness.py`。

原地巡航和平台搜索分别移至 `src/decision/stationary_pipeline.py`、`src/decision/platform_search.py`。补给判定和边缘目标识别移至 `src/safety/supply.py`、`src/vision/edge_targets.py`。旧版命令仍从原入口加载。交付时分别验证桌面包和独立 MCP，保留两个环境的依赖隔离。

V0.22 在同一帧内共享血蓝读数。警报通过后优先检查库存与补给，移动巡航保留镜头、地形、名牌和地图核对，按键前再次核对冷却和最新指令。短边缘的坡度与岩层轮廓可在现有工作线程中并行，结果只对当前画面有效。负载档位及关闭方法见[观测说明](OBSERVATION.md#补给与调度)。

V0.19.5 缩短 Windows 窗口核对、同帧目标匹配与坡面追踪的耗时。保留截图请求时刻、警报优先级和全部原有安全阈值。桌面版支持 MSCW 在一轮内调整选项、补给阈值和快捷键，沿用 V0.19.3 的耗时诊断与时效保护。启动使用当前选定权限。主动停机与人工警报分开处理。个人记录保存在可写目录 `config/local_characters/`，发布包不能带入该目录、截图、用户设置或日志。在旧版本旁新建解压目录，先检查干净包，再按需复制个人记录和对应版本的地图标注。

Windows 分支 `codex/windows-v0191` 从界面版 UI1 的 `d28079e` 继续开发，已合入 `codex/cn-patrol-v0191` 的 `5228fb04a60a9146cb7078651dc796f8fa632a0b`。本地对应提交为 `9d3849a`，请勿重复应用。原始巡航协议和验收目标保留在 [Windows 巡航对接说明](WINDOWS_PATROL_V0191.md)。开发前阅读 [AGENTS.md](AGENTS.md) 和 [rules.md](rules.md)。

## Windows 性能复核

- 截图前后都枚举可见窗口。按当前配置筛选标题，核对全部候选进程。任一进程名读取失败时，整组退回进程快照。保留唯一窗口、固定窗口句柄和进程号以及前台检查。不要缓存上次的检查结果。
- 检查窗口前先查采集线程所在桌面。已在 Default 时直接复用，不再每帧打开新桌面句柄。其他线程确需绑定时在进程内共享一个已成功绑定的句柄。长测同时看进程句柄数和 GDI 对象数，二者统计范围不同。
- Windows 版 MSCW 在原有预热时限内加载文字识别模型，期间持续检查停机和焦点。加载过程不读取画面、不解除首次识别前的输入锁。完成预热后重新截图并以这张图定位角色。启动数据保存在 `stats.startup_timing`。
- Windows 版 MSCW 在下一次截图前按采集器的帧率上限等待，可被停机事件打断。在旧版 Windows 计时精度下，过快采样可能得到相同的单调时钟值。日志里的 `request_interval_ms` 使用独立高精度时钟。
- `src/core/frame_work.py` 只在当前决策内共享只读像素。警报确认、更新怪物清单、相机投票以及发布指令仍在决策线程完成。帧、裁剪、姿态集合或参数变化时重新匹配。检查 `pose_match_ms` 与 `detect_ms` 时留意二者可能重叠。
- 比较 `stats.timing.stages.decision_age_ms`、`late_scan` 与执行回执。只读测试请分开记录实机截图和按日志耗时回放两种条件。区分 `MSS` 与 `PrintWindow`，前者可能拍到其他窗口。
- 回归覆盖 `test_patrol_windows`、`test_windows_capture`、`test_map_species`、`test_occluded_mobs`、`test_grade`、`test_camera_ground`、`test_startup_plate`、`test_appearance` 和 `test_realtime_scene`，另需检查相应职业及打包入口。

## 界面入口

- `src/main.py` 和 `src/gui/app.py` 选择客户端并创建巡航控制台。
- `src/gui/patrol_window.py` 组织主窗口，游戏画面、状态、血蓝和记录在 `patrol_dashboard.py`。各版本共用 `PatrolPanel`、`PatrolForm`、只读与执行选择器、模式切换和全局停机。国服的可用字段、参数与校验由 `classic_panel.py` 提供。MSCW 保留自己的职业、路线和辅助能力。
- `config/config_default.yaml` 的 `patrol_desktop` 统一桌面初始权限、用药阈值、候选模板开关与录像选项。客户端仅从自己的配置中解析实际药键、停机阈值和校准素材。恢复默认设置不会更改当前权限或启动进程。
- `patrol_appearance.py` 管理跟随系统、枫林、月影、像素手册及贴边助手。选择独立存入 `config/appearance.json`。换肤与收展复用原有控件和运行会话。窗口切到贴边时置顶，恢复工作台时还原原窗口位置。贴边状态不会覆盖工作台的保存尺寸。
- `patrol_theme.py` 定义配色、图标和样式。`resources/ui/` 的装饰图只供桌面界面使用，随程序打包。预览关闭时显示插画，识别与操作始终使用各版本的实机数据。桌面图像清单在 `tools/_desktop_package.py`。
- `patrol_entry.py` 处理窗口和热键。`patrol_transport.py` 处理 Qt 与子进程通信。在 Windows 同步触发启动回调时，先让界面处理同一轮的立即暂停或停机，再发送第一次心跳。国服和 MSCW 在可执行的桌面环境中默认选择执行，离线自检不授予执行权限，F8 和鼠标均走 `_choose_mode`。执行在身份和配置检查后绑定本轮参数，焦点回调会复查权限。运行时切换到手动会结束本轮，等待子进程松键退出。F12 可打断扫描、等待焦点、改键交接和巡航，主动停机无需解除安全锁。若同时发生安全警报，仍需人工处理。
- `tools/classic_session.py` 串联国服定位、同层索敌、补给和录像。`tools/classic_actuator.py` 校验执行条件。方向指令到期立即松键。有效新画面可重新决策，`await_fresh` 在工作台及贴边助手中显示等待，保持自动模式。持续 4 秒无法恢复时本轮结束，事件记录保留 `stale_frame` 的具体原因。保留失焦松键、全局停机、人工接管和低血量保护。
- `config/profiles/classic_cn.yaml` 与 `config/profiles/mscw.yaml` 分开维护。`config/layouts/mscw/modern.yaml` 仅覆盖 MSCW Modern。三种语言在 `resources/i18n/` 下，界面字号下限为 12 px。
- [国服单平台操作说明](V019_INTEGRATION.md)和[模板管理说明](TEMPLATE_MANAGER.md)包含各自的操作及复测方法。

## Windows x64 离线构建

在仓库根目录打开 PowerShell。下面使用 Python 3.12、项目的 Windows 约束和一个新虚拟环境。默认生成单文件程序和完整便携 ZIP。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt -c constraints-windows-x64.txt rapidocr-onnxruntime pyinstaller pytest
& $py -m pip check
& $py tools/build_msap.py
& $py tools/build_msap.py --verify-only
```

发布 `release/MapleAP-v0.28.8-Windows-x64.zip` 即可。解压到新目录后，双击 `Open-Classic-CN.cmd` 打开国服控制台。保留旧版本和个人设置以便回退。

- `tools/_windows_bundle.py` 从源码单独导出素材到临时目录，只收入已验证的程序、三份启动脚本、三份说明和素材清单列出的文件。完成逐项校验后才替换同版本 ZIP。不会遍历已安装的客户端目录或收集个人设置。
- `--verify-only` 校验程序与 ZIP。维护单个程序时可追加 `--exe-only`。仅更新素材或文档时可用 `--bundle-only` 复用现有的同版本程序。
- 保留独立导出能力。下面的目标需为空或尚未创建。不要覆盖在用的素材目录。

```powershell
& $py -m tools.build_assets --output release/standalone/assets
& $py -m tools.build_assets --output release/standalone/assets --verify-only
```

早期包中的 VC++ 14.26 会使 ONNX Runtime 1.23.2 在部分 Windows 主机上初始化失败。构建时 `tools/_msvc_runtime.py` 从 `%SystemRoot%\System32` 选取同版本的 x64 运行库。也可在运行构建命令前将 `MSAP_VC_REDIST_DIR` 指向同一套 Microsoft x64 发行文件所在目录。最低版本为 14.40，本次在 Windows 上验收的版本为 14.51.36247.0。

构建会统一根目录与 Qt 目录的同名 DLL，并从最终 EXE 读取文件验证架构和版本。缺件、版本混用或位数错误会终止打包。仓库不存放运行库。源码调试时也需要确保虚拟环境中的 Qt 运行库兼容，打包设置只作用于输出文件。

## 离线自检

以下示例从完整 ZIP 解压到新的临时目录。自检保留程序的管理员权限清单，若系统请求提升权限，请先核对路径和来源。

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
& $py -m pytest -q tests/test_classic_session_v19.py tests/test_classic_panel_v19.py tests/test_classic_combat.py tests/test_image_io.py tests/test_i18n.py tests/test_gui.py
& $py -m pytest -q tests/test_classic_hold_v191.py tests/test_classic_lease_replay.py tests/test_classic_console_v191.py tests/test_windows_bundle.py
& $py -m pytest -q tests/test_patrol_appearance.py tests/test_patrol_window.py tests/test_patrol_transport.py tests/test_patrol_panel_redesign.py tests/test_msvc_runtime.py tests/test_windows_package.py
$name = "MapleAP-v0.28.8-Windows-x64"
$checkDir = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
Expand-Archive -LiteralPath ".\release\$name.zip" -DestinationPath $checkDir
$portable = Join-Path $checkDir $name
$exe = Join-Path $portable "MSAP.exe"
foreach ($profile in "classic_cn","mscw_classic","mscw_modern") {
    foreach ($check in "--check-desktop","--check-platform") {
        $p = Start-Process -FilePath $exe -WorkingDirectory $portable -WindowStyle Hidden -ArgumentList $check,$profile -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "$profile $check failed with exit code $($p.ExitCode)" }
    }
}
Remove-Item Env:QT_QPA_PLATFORM
```

私有截图和原始录像未放入仓库，依赖这些外部样本的用例可能跳过。不要把用户素材、配置、日志或构建目录提交到分支。Windows 平台交互、窗口捕获与游戏实际效果仍需用户实机验收。

## V0.28 升级与验证

保留原版目录。解压干净 ZIP 后，在停止运行时打开「更多 → 角色档案与迁移」，先预览再应用。默认保留冲突，选择覆盖前核对来源和角色。可取消外观偏好，钱包字形、收益历史和手工账目需主动勾选。个人 ZIP 没有加密，勿提交到版本库或公开分发。最近一次本机变更可以在同一窗口预览恢复，导入后变动过的目标文件需要人工确认，不会强行覆盖。日志、游戏截图、录像、本机性能档位和观测开关不随档案迁移。

封装自检依次运行 `python tools/build_msap.py --verify-only`、Windows 包测试和 `python tools/build_mapleap_mcp.py --verify-only`。后者在独立 MCP 环境运行。控制台的性能测试子进程使用标准输入输出，无须查找游戏或发送按键。
