# MapleAP V0.17.0 安装与验收

## 两个下载包

1. 选择 Windows x64 或 macOS arm64 程序包，解压到可写目录。程序包内有应用、界面语言、OCR 运行依赖、按键和职业配置，不带游戏模板、地图或怪物检测模型。
2. 将独立的 `MapleAP-assets-20261226.zip` 解压到同一目录。最终 `assets/manifest.json` 应和 `MSAP.exe` 或 `MSAP Debug.app` 同处一个父目录下的 `assets/` 中。避免解压为 `assets/assets/`。已有素材时先把旧目录改名备份，再换入新目录，重启应用。
3. 启动后在顶部选择客户端，再点「工具 → 运行检查」。首次接入先核对游戏窗口和角色，执行模式下开始前会要求确认。打开「模板管理」和读取离线截图不需要启动巡航。

也可以把 `MSAP_ASSETS_DIR` 指向存放 `manifest.json` 的绝对目录。显式路径无效时会报告错误。macOS 也可从 `~/Library/Application Support/MSAP/assets/` 读取素材，应用旁的同名目录优先。Windows 的用户文件保存在程序目录，macOS 调试包保存在 `~/Library/Application Support/MSAP/`，源码版保存在当前项目根目录。

## 版本和按键

| 游戏版本 | 布局 | 方向 | 跳跃 | 默认技能 | 当前支持 |
|---|---|---|---|---|---|
| MSCW | Classic | 方向键 | Alt | A | 已校准的飞侠、法师 |
| MSCW | Modern | WASD | 空格 | Q | 共用 MSCW 校准，需核对游戏实际绑定 |
| 国服怀旧服 | 无布局选择 | 待校准 | 待校准 | 图中普攻为 Ctrl | 界面预览、截图识别、角色草稿和模板管理 |

`config/profiles/mscw.yaml` 与 `classic_cn.yaml` 是两份游戏配置。Modern 差异位于 `config/layouts/mscw/modern.yaml`。原命令行的 `mscw_classic`、`mscw_modern` 继续有效。`--profile mscw` 等同于 Classic。MSCW 两种布局共用角色视觉、地图和巡航边界。为继续读取旧标注，校准目录保留原名 `mscw_classic`。正在进行的会话不跨布局恢复。

飞侠 C / V 分别触发矮跳和高跳，自动和手动使用同一出手模块。默认分别对应 Classic 的 Alt + A 或 Modern 的空格 + Q。Ctrl 普攻与跳跃普攻仍由职业配置区分。编辑按键时会检查方向、跳跃、攻击、补给、拾取、增益、隐身、宏及全局快捷键。F8 和 F12 留给模式切换和全局停机。

## 识别和设置

- 国服选择「打开截图并识别」可核对 Windows 1366 × 768 客户区，或本次包含标题栏的 1368 × 800 原图。右侧显示角色、等级、HP、MP、地图名和黄点。地图文字仅供参考，尚无国服的巡航、职业和安全机制实机校准。
- MSCW 在「工具」中打开截图。离线图片不会取得游戏控制权。实时预览连续两次读到同一名未校准角色与职业时，保存本地草稿。离线图片要明确点击「角色草稿」才会建档。按布局保存攻击、跳跃和补给键，核对模板和技能前不能启用巡航。
- 日常选项自动写入 `config/patrol_preferences.json`。公共设置、客户端、角色和布局分开保存。选择「工具 → 恢复默认设置」可重置公共项和当前配置。程序不会自动恢复运行、执行授权、焦点或手动接管快照。角色草稿在 `config/characters/`。
- 「保存当前画面」保留原始画面分辨率，放入 `screenshots/<版本>/`。模板管理可打开截图、图片序列、视频和 `trial.json` 所在目录。仅末帧模式不能还原未保存的过程。

## 模板与更新

1. 在「模板管理」选择游戏版本和怪物或物品。先搜索已有条目，在不同画面试匹配。完整操作见 [模板管理](TEMPLATE_MANAGER.md)。
2. 同一图片按 SHA-256 共享存储。每个客户端分别维护启用状态和证据。另一个版本可预览已收录图像，确认后可单独启用为候选，不能自动继承验证。界面、小地图、警告、名牌、朝向等客户端素材继续隔离。
3. MSCW 当前有 16 类已验证怪物、42 类候选、5 类地面物品。勾选候选模板时会增加识别对象。物品只有验证后才进入地面拾取识别。保持 8 类新增已验证怪物原有严格分数下限和分批扫描。历史命中和漏检见 [样本复核](MONSTER_EVIDENCE.md)。
4. 本地新增和状态写入 `config/local_templates/`，更新程序或素材包请保留该目录。发布包中的姿态变化会让依赖旧图的本地验证退回候选。试匹配结果用于复核，不会自动验证。启动新一轮时读取已保存的变更。
5. 程序和素材可分别升级。同一格式的素材包可以独立替换，校验失败时请恢复备份。文件摘要检查可发现误改和缺失，不验证发布者身份。

## 维护者离线复核

以下命令不采集游戏，不发送按键。第一条只在需要生成新包时运行，使用新的输出目录。原始采集目录仍供开发、复盘使用。

```bash
.venv/bin/python -m tools.build_assets --output build/export/assets --zip build/export/MapleAP-assets.zip
export MSAP_ASSETS_DIR="$PWD/build/export/assets"
.venv/bin/python -m tools.build_assets --verify-only --output "$MSAP_ASSETS_DIR"
.venv/bin/python -m tools.audit_monster_evidence --library
.venv/bin/python -m src.main --check-desktop classic_cn
.venv/bin/python -m src.main --check-desktop mscw_classic
.venv/bin/python -m src.main --check-desktop mscw_modern
.venv/bin/python -m src.main --check-platform mscw_modern
```

Windows 打包机应使用已核对的同版 x64 VC++ 运行库。V0.16.0 的旧补丁单独存档，未应用。构建脚本沿用打包环境中的运行库，发布前须再核对 EXE 内版本并在原生 Windows 离线启动。Wine 检查不能证明原生 Windows 的 DLL 加载结果。

## 实机验收仍由使用者或 Skydive 执行

先不开巡航，切换客户端、检查预览和设置回读。国服先核对不同角色、血蓝变化和地图名。MSCW 确认键位、窗口尺寸和角色正确后先只读。飞侠在实机开始与结束时均目视确认隐身。未明确交接时不接管，不自动重启。观察 F8、F12、失焦停键、自动转手动、跳镖和两种布局下的边界复用。任何异常先停机并保留记录。
