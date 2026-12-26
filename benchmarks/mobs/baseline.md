# 怪物识别离线基准

Profile `mscw_classic` · 权重 `mob_yolov8n.onnx` · 输入 [1, 3, 320, 320] · 置信度 0.55 · 评估 IoU ≥ 0.5

模型 SHA-256 `06c933f9290c5683af26b110ff8c1ba40a4b023de2f3dea07b401def8879310a`

fixture 为黑底局部图，replay 为模板校准相关原帧。只有 test 表示独立留出集。
synthetic_25pct 将标注框四侧分别遮住约四分之一。可见性分组沿用原始标注。

| 数据 | 条件 | 路径 | 帧 | TP / FP / FN | 精确率 | 召回率 | 原无遮挡命中 | 原遮挡命中 | 负帧误报 | 中位 / P95 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixture | original | yolo | 5 | 0 / 0 / 6 | — | 0.0% | 0/3 | 0/3 | 0/1 | 7.174 / 7.299 |
| fixture | original | opencv | 5 | 5 / 0 / 1 | 100.0% | 83.3% | 3/3 | 2/3 | 0/1 | 3.463 / 4.536 |
| fixture | original | v0.3 | 5 | 5 / 0 / 1 | 100.0% | 83.3% | 3/3 | 2/3 | 0/1 | 10.699 / 12.006 |
| fixture | original | external | 5 | 4 / 0 / 2 | 100.0% | 66.7% | 2/3 | 2/3 | 0/1 | 50.121 / 53.759 |
| fixture | synthetic_25pct | yolo | 16 | 0 / 0 / 24 | — | 0.0% | 0/12 | 0/12 | — | 7.172 / 7.379 |
| fixture | synthetic_25pct | opencv | 16 | 7 / 0 / 17 | 100.0% | 29.2% | 3/12 | 4/12 | — | 3.214 / 3.537 |
| fixture | synthetic_25pct | v0.3 | 16 | 7 / 0 / 17 | 100.0% | 29.2% | 3/12 | 4/12 | — | 10.535 / 10.838 |
| fixture | synthetic_25pct | external | 16 | 16 / 0 / 8 | 100.0% | 66.7% | 8/12 | 8/12 | — | 50.697 / 54.225 |
| replay | original | yolo | 2 | 0 / 0 / 11 | — | 0.0% | 0/3 | 0/8 | — | 7.157 / 7.186 |
| replay | original | opencv | 2 | 4 / 0 / 7 | 100.0% | 36.4% | 2/3 | 2/8 | — | 7.889 / 7.915 |
| replay | original | v0.3 | 2 | 4 / 0 / 7 | 100.0% | 36.4% | 2/3 | 2/8 | — | 15.736 / 15.855 |
| replay | original | external | 2 | 9 / 0 / 2 | 100.0% | 81.8% | 3/3 | 6/8 | — | 66.864 / 69.961 |
| replay | synthetic_25pct | yolo | 8 | 0 / 0 / 44 | — | 0.0% | 0/12 | 0/32 | — | 7.208 / 7.37 |
| replay | synthetic_25pct | opencv | 8 | 9 / 0 / 35 | 100.0% | 20.5% | 4/12 | 5/32 | — | 7.661 / 7.96 |
| replay | synthetic_25pct | v0.3 | 8 | 9 / 0 / 35 | 100.0% | 20.5% | 4/12 | 5/32 | — | 15.331 / 15.617 |
| replay | synthetic_25pct | external | 8 | 27 / 0 / 17 | 100.0% | 61.4% | 12/12 | 15/32 | — | 64.747 / 69.314 |

各路径预热后每帧重复 5 次，按每帧耗时中位数汇总。样本少时 P95 仅供参考。
YOLO 禁用掉落物改判。v0.3 使用现有混合规则。无分母的比例用 — 表示。

external 为独立候选库，共 53 个目录、675 张 PNG，按文件内容去重后 516 张。本次仅测所选目录的 26 个不同姿态文件。前景采样匹配比例门槛为 0.55，与模型置信度含义不同。

## 按原图标注种类统计命中数

按框重叠评估是否发现怪物。种类来自人工标注，模型只需输出 mob。

| 数据 | 路径 | blue_snail | octopus | orange_mushroom | red_snail | stump |
|---|---|---:|---:|---:|---:|---:|
| fixture | yolo | 0/2 | — | 0/1 | 0/2 | 0/1 |
| fixture | opencv | 1/2 | — | 1/1 | 2/2 | 1/1 |
| fixture | v0.3 | 1/2 | — | 1/1 | 2/2 | 1/1 |
| fixture | external | 1/2 | — | 0/1 | 2/2 | 1/1 |
| replay | yolo | 0/3 | 0/4 | 0/2 | — | 0/2 |
| replay | opencv | 2/3 | 0/4 | 0/2 | — | 2/2 |
| replay | v0.3 | 2/3 | 0/4 | 0/2 | — | 2/2 |
| replay | external | 3/3 | 3/4 | 1/2 | — | 2/2 |

## 原图错例

- yolo · classic_blue_snail_holdout.png · 漏检 blue_snail · 误报 0
- yolo · classic_snail_holdout.png · 漏检 red_snail, red_snail · 误报 0
- yolo · classic_mushroom_holdout.png · 漏检 orange_mushroom, blue_snail · 误报 0
- opencv · classic_mushroom_holdout.png · 漏检 blue_snail · 误报 0
- v0.3 · classic_mushroom_holdout.png · 漏检 blue_snail · 误报 0
- external · classic_mushroom_holdout.png · 漏检 orange_mushroom, blue_snail · 误报 0
- yolo · classic_stump_replay.png · 漏检 stump · 误报 0
- yolo · construction-25.png · 漏检 orange_mushroom, octopus, blue_snail, stump · 误报 0
- opencv · construction-25.png · 漏检 orange_mushroom, octopus · 误报 0
- v0.3 · construction-25.png · 漏检 orange_mushroom, octopus · 误报 0
- yolo · construction-45.png · 漏检 octopus, orange_mushroom, octopus, octopus, blue_snail, blue_snail, stump · 误报 0
- opencv · construction-45.png · 漏检 octopus, orange_mushroom, octopus, octopus, blue_snail · 误报 0
- v0.3 · construction-45.png · 漏检 octopus, orange_mushroom, octopus, octopus, blue_snail · 误报 0
- external · construction-45.png · 漏检 orange_mushroom, octopus · 误报 0

## 2026-12-19 实机采集验收

MSCW Classic，Hidden Street / Caution Falling Down。使用签名 DEBUG 应用的「新建只读采集」，30.08 秒内保存 30 张不同的 1366 × 796 原帧，达到张数上限后自动停止。没有启动角色自动操作。场次 `20261219-115252-697af6bb` 属于训练组。原图、`original-candidates.json` 和补框后的 `draft.json` 均留在本机。工作台中的帧号从 001 开始，磁盘文件编号从 00000 开始。

这是训练草稿诊断。逐帧查看了原画面、平台局部和边缘，沿用与目标吻合的预标注，补 7 框，调整 3 个已有框的可见边界，为 8 个已有框加上遮挡标志。共 181 个目标实例，含 119 个章鱼、61 个花蘑菇和 1 个疑似蓝蘑菇。重复出现的怪物按帧计数。建议优先复核以下画面。

| 工作台帧号 | 需要核对的地方 |
|---|---|
| 001、019 | 左下角窗口截断的蘑菇，019 的蓝色种类待核。001 快捷栏边只露出极少量紫色像素，未单列目标 |
| 003、006、015 | 蘑菇后方或同类重叠的章鱼。006 只有局部轮廓，边界不确定 |
| 022、028 | 章鱼遮住的花蘑菇 |

相同画面逐帧离线推理，单次 CPU 计时，按单类 mob 进行 IoU ≥ 0.5 的一对一匹配。V0.3 这里只测单帧候选，不含多帧跟踪、战斗状态或攻击决策。

| 方案 | 对上草稿的框 | 清晰 | 遮挡或截断 | 中位耗时 |
|---|---:|---:|---:|---:|
| 社区 YOLO 整帧 | 0/181 | 0/166 | 0/15 | 7.2 ms |
| 当前 Profile 稀疏模板 | 54/181 | 54/166 | 0/15 | 6.4 ms |
| V0.3 单帧混合 | 54/181 | 54/166 | 0/15 | 14.0 ms |
| 外部模板候选 | 174/181 | 166/166 | 8/15 | 75.8 ms |

外部模板参与生成草稿，数据来自同一固定视角，样本中没有空场。上述匹配数仅衡量本轮复核工作量，不能用来估计独立召回率、空场误报率或打怪效率。真实场次保持待确认，未加入训练。仅在临时副本完成逐帧确认、导出与读取一致性检查，训练准备正确拒绝缺少独立验证场次的数据。

使用同一社区权重和 0.55 阈值复查，整帧最高 mob 分数 0.018。每帧分 6 个 640 像素方块后最高 0.489，分 18 个 320 像素方块后最高 0.557。后者有两处框只覆盖花蘑菇的一部分，均未达到 IoU 门槛。这个结果只适用于该权重和输入方式。

### 去重回归

旧版在纵坐标 620 处截断比较区，遗漏下层平台。新版保留整个游戏内容区，仅在比较副本上遮掉已确认的底栏与快捷栏，四个区域都近似时才跳过。两个版本都保留了本轮全部 30 张实机原帧。用连续帧构造 29 对仅下部变化的对照画面，旧版保留 0 对变化，新版保留 29 对。修复后采用离线回放验收，未再次操作游戏。
