# MapleAP V0.19.0 Windows 界面交接

本分支是 V0.19.0 的源码快照。后续界面开发可从 `codex/windows-ui-v0190` 新建分支。先阅读 [AGENTS.md](AGENTS.md) 和 [rules.md](rules.md)。快照不包含安装包、个人配置、运行记录或者原始实机录像。

## 界面入口

- `src/main.py` 和 `src/gui/app.py` 选择客户端并创建巡航控制台。
- `src/gui/patrol_window.py` 负责控制台与运行状态。国服面板在 `src/gui/classic_panel.py`，MSCW 面板在 `src/gui/patrol_panel.py`。决策区、窗口与热键分别在 `patrol_dashboard.py` 和 `patrol_entry.py`。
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

构建前检查虚拟环境中 PyQt6 携带的 x64 VC++ 运行库。早期包内的 14.26 会让 ONNX Runtime 1.23.2 在部分原生 Windows 环境中加载失败。本次验证使用 14.51.36247.0，根目录与 Qt 目录中同名文件一致。仓库不分发系统运行库。打包检查不能替代原生 Windows 启动检查。

## 离线自检

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
& $py -m pytest -q tests/test_classic_session_v19.py tests/test_classic_panel_v19.py tests/test_classic_combat.py tests/test_image_io.py tests/test_i18n.py tests/test_gui.py
foreach ($profile in "classic_cn","mscw_classic","mscw_modern") {
    foreach ($check in "--check-desktop","--check-platform") {
        $p = Start-Process .\release\MSAP.exe -ArgumentList $check,$profile -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "$profile $check failed with exit code $($p.ExitCode)" }
    }
}
Remove-Item Env:QT_QPA_PLATFORM
```

私有截图和原始录像未放入仓库，依赖这些外部样本的用例可能跳过。不要把用户素材、配置、日志或构建目录提交到分支。Windows 平台交互、窗口捕获与游戏实际效果仍需用户实机验收。
