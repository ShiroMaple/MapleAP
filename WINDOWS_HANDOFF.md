# MapleAP V0.19.0 Windows 界面交接

Windows 界面版 UI1 基于 `codex/windows-ui-v0190` 的 `352a2480`，开发分支为 `codex/windows-appearance`。程序版本与工作进程协议保持 V0.19.0。先阅读 [AGENTS.md](AGENTS.md) 和 [rules.md](rules.md)。快照不包含安装包、个人配置、运行记录或者原始实机录像。

## 界面入口

- `src/main.py` 和 `src/gui/app.py` 选择客户端并创建巡航控制台。
- `src/gui/patrol_window.py` 组织主窗口，游戏画面、状态、血蓝和记录在 `patrol_dashboard.py`。各版本共用 `patrol_form.py` 的补给、时长、选项、职业和路线分区。国服的字段与校验保留在 `classic_panel.py`，MSCW 的保留在 `patrol_panel.py`。
- `patrol_appearance.py` 管理跟随系统、枫林、月影、像素手册及贴边助手。选择独立存入 `config/appearance.json`。换肤与收展复用原有控件和运行会话。窗口切到贴边时置顶，恢复工作台时还原原窗口位置。贴边状态不会覆盖工作台的保存尺寸。
- `patrol_theme.py` 定义配色、图标和样式。`resources/ui/` 的装饰图只供桌面界面使用，随程序打包。预览关闭时显示插画，识别与操作始终使用各版本的实机数据。桌面图像清单在 `tools/_desktop_package.py`。
- `patrol_entry.py` 处理窗口和热键。`patrol_transport.py` 处理 Qt 与子进程通信。在 Windows 同步触发启动回调时，先让界面处理同一轮的立即暂停或停机，再发送第一次心跳。国服 `hold_expired` 在工作台和贴边助手中显示为按键保持超时，保留原始代码。此版未调整巡航、续按或保护判定。
- `tools/classic_session.py` 串联国服定位、同层索敌、补给和录像。`tools/classic_actuator.py` 校验执行条件。保留失焦松键、全局停机、人工接管和低血量保护。
- `config/profiles/classic_cn.yaml` 与 `config/profiles/mscw.yaml` 分开维护。`config/layouts/mscw/modern.yaml` 仅覆盖 MSCW Modern。三种语言在 `resources/i18n/` 下，界面字号下限为 12 px。
- [国服单平台操作说明](V019_INTEGRATION.md)和[模板管理说明](TEMPLATE_MANAGER.md)包含各自的操作及复测方法。

## Windows x64 离线构建

在仓库根目录打开 PowerShell。下面使用 Python 3.12、项目的 Windows 约束和一个新虚拟环境。程序和素材分别生成。首次构建要求输出素材目录为空。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt -c constraints-windows-x64.txt rapidocr-onnxruntime pyinstaller pytest
& $py -m pip check
& $py -m tools.build_assets --output release/assets
& $py -m tools.build_assets --output release/assets --verify-only
& $py tools/build_msap.py
& $py tools/build_msap.py --verify-only
```

发布时让 `MSAP.exe` 与独立的 `assets` 目录并列。本文的源码构建直接运行 `MSAP.exe --profile classic_cn` 即可打开国服控制台。发行 ZIP 里的便捷启动脚本不是运行依赖。

早期包中的 VC++ 14.26 会使 ONNX Runtime 1.23.2 在部分 Windows 主机上初始化失败。构建时 `tools/_msvc_runtime.py` 从 `%SystemRoot%\System32` 选取同版本的 x64 运行库。也可在运行构建命令前将 `MSAP_VC_REDIST_DIR` 指向同一套 Microsoft x64 发行文件所在目录。最低版本为 14.40，UI1 在 Windows 上验收的版本为 14.51.36247.0。

构建会统一根目录与 Qt 目录的同名 DLL，并从最终 EXE 读取文件验证架构和版本。缺件、版本混用或位数错误会终止打包。仓库不存放运行库。源码调试时也需要确保虚拟环境中的 Qt 运行库兼容，打包设置只作用于输出文件。

## 离线自检

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
& $py -m pytest -q tests/test_classic_session_v19.py tests/test_classic_panel_v19.py tests/test_classic_combat.py tests/test_image_io.py tests/test_i18n.py tests/test_gui.py
& $py -m pytest -q tests/test_patrol_appearance.py tests/test_patrol_window.py tests/test_patrol_transport.py tests/test_patrol_panel_redesign.py tests/test_msvc_runtime.py tests/test_windows_package.py
foreach ($profile in "classic_cn","mscw_classic","mscw_modern") {
    foreach ($check in "--check-desktop","--check-platform") {
        $p = Start-Process .\release\MSAP.exe -ArgumentList $check,$profile -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "$profile $check failed with exit code $($p.ExitCode)" }
    }
}
Remove-Item Env:QT_QPA_PLATFORM
```

私有截图和原始录像未放入仓库，依赖这些外部样本的用例可能跳过。不要把用户素材、配置、日志或构建目录提交到分支。Windows 平台交互、窗口捕获与游戏实际效果仍需用户实机验收。
