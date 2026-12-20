# MSCW 怪物姿态库 · V0.12.7

来源为用户提供的跨版本 PNG 合集。保留原图字节和重复文件。[catalog.json](catalog.json) 按物种记录英文名、原始目录、验证分组、文件数与摘要。摘要算法见 [归档测试](../../../../../tests/test_v127.py)。同名的两批僵尸蘑菇分别使用 zombie_mushroom 和 zombie_mushroom_alt 前缀。

- `verified/` 收录 8 类、64 张。每类至少有一种姿态在 MSCW 实机画面中获得过匹配证据。该标志不保证所有姿态、遮挡情况或其他版本可用。
- `candidates/` 收录 45 类、611 张。只供离线核对。使用 MSCW 原帧验证并记录证据后，再将相应目录移到 verified、更新目录清单、Profile 白名单和回归用例。
- `appearance.json` 属于原有的外观检测器，保持独立。

英文名参照 [NiaDB 英文资料站](https://meowdb.com/msclassic/monsters)，以小写下划线形式归档。原“僵尸猴2”对应 [Faust](https://meowdb.com/msclassic/monsters/700008)，原“怪猫”按外观归为 Wild Kargo。Ice Drake、Skelegon、Skelosaurus 未核实到对应的 MSCW 资料页，沿用原文件英文名并标为 legacy。名称来源与实机识别验证分别记录。运行时无需联网。

## 实机画面依据

| 物种 | 证据 |
|---|---|
| Red Snail、Blue Snail、Octopus、Orange Mushroom、Stump | [早期标注帧对照的 external 行](../../../../../benchmarks/mobs/baseline.md) |
| Shroom、Red Snail、Blue Snail | [V0.8 第二、三轮实战](../../../../../benchmarks/mobs/v08/acceptance/README.md) |
| Slime | [V0.11.3 边缘目标回放](../../../../../benchmarks/mobs/v113/README.md) |
| Green Mushroom、Stump | [V0.12.6 群怪测试](../../../../../benchmarks/mobs/v126/README.md) 与下方录像复核 |

## 离线回归

V0.12.6 标签 72890b4 与 V0.12.7 的 8 类姿态按种类和文件内容去重后均为 51 张。包括水平镜像共 102 组，顺序、名称、尺寸、颜色锚点及采样数组完全相同。保留旧扫描顺序以复现同分候选的筛选结果。

使用本机 build/v126 下 20261220 的 trial.json 和 JPEG 序列。两版使用相同的实战阈值、记录的角色中心与采集时间，固定 PYTHONHASHSEED=0，逐帧比较 detect 返回的完整直接观测和部分匹配候选。未重放按键。

| 场次 | 战斗阶段帧 | 有直接观测的帧 | 输出差异帧 |
|---|---:|---:|---:|
| 214737 | 1418 | 76 | 0 |
| 231026 | 664 | 290 | 0 |
| 231444 | 349 | 0 | 0 |

214625 在上绳时停止，未进入战斗。回放中的直接观测覆盖 Green Mushroom 和 Stump。此比较验证迁移一致性，不能推断新地图上的识别率或击杀效率。
