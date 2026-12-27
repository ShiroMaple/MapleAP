# MapleAP V0.19.2 · Windows 构建与交接

V0.19.2 加入 MSCW 人物形象采集和预览布局修复。个人记录保存在可写目录 `config/local_characters/`，发布包不能带入该目录、截图、用户设置或日志。在旧版本旁新建解压目录，先检查干净包，再按需复制个人记录。

Windows 分支 `codex/windows-v0191` 从界面版 UI1 的 `d28079e` 继续开发，已合入 `codex/cn-patrol-v0191` 的 `5228fb04a60a9146cb7078651dc796f8fa632a0b`。本地对应提交为 `9d3849a`，请勿重复应用。原始巡航协议和验收目标保留在 [Windows 巡航对接说明](WINDOWS_PATROL_V0191.md)。开发前阅读 [AGENTS.md](AGENTS.md) 和 [rules.md](rules.md)。

## 界面入口

- `src/main.py` 和 `src/gui/app.py` 选择客户端并创建巡航控制台。
- `src/gui/patrol_window.py` 组织主窗口，游戏画面、状态、血蓝和记录在 `patrol_dashboard.py`。各版本共用 `PatrolPanel`、`PatrolForm`、只读与执行选择器、模式切换和全局停机。国服的可用字段、参数与校验由 `classic_panel.py` 提供。MSCW 保留自己的职业、路线和辅助能力。
- `patrol_appearance.py` 管理跟随系统、枫林、月影、像素手册及贴边助手。选择独立存入 `config/appearance.json`。换肤与收展复用原有控件和运行会话。窗口切到贴边时置顶，恢复工作台时还原原窗口位置。贴边状态不会覆盖工作台的保存尺寸。
- `patrol_theme.py` 定义配色、图标和样式。`resources/ui/` 的装饰图只供桌面界面使用，随程序打包。预览关闭时显示插画，识别与操作始终使用各版本的实机数据。桌面图像清单在 `tools/_desktop_package.py`。
- `patrol_entry.py` 处理窗口和热键。`patrol_transport.py` 处理 Qt 与子进程通信。在 Windows 同步触发启动回调时，先让界面处理同一轮的立即暂停或停机，再发送第一次心跳。国服默认只读，F8 和鼠标均走 `_choose_mode`。执行在确认后绑定本轮参数，焦点回调会复查权限。运行时切换到手动会结束本轮，等待子进程松键退出。F12 可打断扫描、对话框、等待焦点和巡航，安全锁需人工解除。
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

发布 `release/MapleAP-v0.19.2-Windows-x64.zip` 即可。解压到新目录后，双击 `Open-Classic-CN.cmd` 打开国服控制台。保留旧版本和个人设置以便回退。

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
$name = "MapleAP-v0.19.2-Windows-x64"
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
