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

## Echopus 候选补录

`candidates/echopus/face_636.png` 来自本机 `build/assassin/run_20261223_010442/final.jpg` 的 Lv.45 Echopus 名牌上方。该次只留末帧。多个个体重叠，截取前排可见的叶冠、眼部和蓝色身体，透明部分不参与匹配。保留到脚底的空间用于估计落脚高度。与原有 Octopus 分开，需启用 `--include-candidates`。沿用候选匹配阈值，蓝色锚点和亮度校验见 MSCW Classic Profile。

来源图、镜像及 JPEG 重压缩均能定位前排一个目标。旧地图 004838 的 3626 张决策帧没有匹配 Echopus。尚缺独立的同地图正样本，无法验证其他姿态和群体计数。当前归档以 catalog.json 为准，共 56 类、679 张，含 48 类候选。

### Echopus 多姿态更新

后续 `record_20261223_011635` 的第 1、4、236 帧提供了三个行走及眼部姿态，第 603 帧用于受击姿态。后者的遮罩只保留叶冠、眼睛和两侧轮廓，排除了伤害数字与攻击特效。与末帧模板合计 5 张、含镜像 10 个匹配姿态。Echopus、Fire Boar 都在首批候选中，无需改变启动参数。当前归档 56 类、683 张。

[独立录像标注](../../../../../benchmarks/mobs/occlusion/012007.json) 取自 012007 每隔 70 个决策帧抽样的前 32 张图。固定上层区域内 21 个实例，人工框为近似位置。按同类 IoU ≥ 0.4 配对，旧版 face_636 单模板检出 4 个，新版检出 15 个，两者在所标区域均未发现误报。新版仍漏掉受击特效下的 3 个、重叠的 2 个及局部遮挡的 1 个。旧地图 004838 的 3626 张决策帧未发现 Echopus 误报。用 `tools.evaluate_occlusions` 复核时，旧版对照只传 `face_636.png` 的两个镜像姿态，不能用 `--baseline` 代替旧模板库。

### Rotting Shaft I · Rafflesia

[地图物种资料](https://planet-helper.com/gmsclassic/maps/10006141-rotting-shaft-i/)用于核对名称。候选模板源自本机 `record_20261224_222909` 第 1、7、11、15、20 帧的红花怪，保留站立和四种步态的前景。镜像后共 10 个姿态。使用红色花瓣作定位锚点、亮度作复核，沿用候选阈值 0.82。与 Echopus、Fire Boar 同在首批候选。归档共 57 类、688 张，运行时共 1088 个姿态，启用方式为 `--include-candidates`。

独立的 `record_20261224_222813` 有 46 张决策帧，每帧至少检出一个目标，首帧上下两层合计定位到 6 只。另取 26 段之前的录像首帧，没有检出 Rafflesia。该对照只验证这些画面，不能推断遮挡时的逐只召回率。

### Forbidden Entrance · Duskmander

从 `norecord_20261225_120125` 和 `norecord_20261225_120239` 的 incident.png 提取三种姿态，每种保留全身和头部躯干掩膜。后者沿用全身尺寸以保持脚底位置。启用 `--include-candidates` 时首批包含六个双向头部姿态，候选通过比例仍为 0.82。单独测试本物种时，在未用于采集的 `norecord_20261225_115905/final.jpg` 检出两个目标。40 张历史录像首帧中有 5 张共 9 个匹配，逐个目视为同外观蜥蜴。重叠、受击或被遮住眼睛时仍有漏检，未验证完整实战召回率。
