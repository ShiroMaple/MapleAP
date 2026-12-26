# Assassin 底层巡航的四阶段改动

适用于本工作树的 MSCW Classic 实测尺寸 1366×796，地图为 The Burnt Land V。实测负责人和启动命令见 [Skydive 交接](ASSASSIN_TEST.md)。本页数字来自离线录像，尚未验收 300 秒巡航或实际登阶。

## 一　以执行反馈判断进展

`record_20261222_232229` 只运行约 217 秒。最后三次过期行走触发 `expired`，不能按 300 秒到时处理。原来 35 个台阶动作中 24 个因余量不足被拒。约 192 秒的 8 次接近只有第 3495 帧真正按键，7 次遭拒。一次移动后只前进约 9 像素，旧逻辑就按不足 12 像素判停滞。

- [决策与执行时间](src/decision/scene_loop.py) 分开记录采集到决策、扫描后耗时、排队、执行和真实按键。过期、抢占和按键没有保持够久各有回执，台阶动作按唯一编号回收。日志字段见交接。
- [行走保护](tools/trial_v112.py) 立即释放过期移动，连续过期只在有限时间内等待新画面重算。保留原 240 毫秒有效期、持续过期和断流停机。到达输入层时再查余量。没有实际按下的接近指令不计行走进度，等待也有上限。
- [收尾](src/decision/exit_hide.py) 允许 expired 后独立重新检查窗口、警报、画面与血量。仅安全时尝试隐身。失焦、急停等不补按。任何输出都不能替代真人确认。

## 二　可选的手工地图

[地图草稿](assets/templates/profiles/mscw_classic/maps/burnt-land-v.draft.json) 以第 1606 帧为原点，第 3481、703 帧分别向右 377、549 像素。底层草稿为 x=0 至 1349、脚底 y=606，右阶为 x=1349 至 1792、y=546。边界为人工估计，尤其两端没有完整实测。只允许显式连接的这一对台面往返。

[本地标注页](build/assassin/phases/map/annotate.html) 可在浏览器中检查平台、连接与地标并导出 JSON。原图保留在本机。换图后用有重叠的截图重新拼接，地标选静止岩壁、结构转角等，避开云、角色、怪物和 HUD。每个视野至少留两个有间距的地标。运行中切勿覆盖正在使用的配置。

```bash
P=.venv/bin/python
D=build/assassin/phases/map
R=build/assassin/record_20261222_232229
A=assets/templates/profiles/mscw_classic/maps/burnt-land-v.draft.json
"$P" -m tools.platform_atlas stitch --profile mscw_classic --map-id burnt-land-v --record-dir "$R" --frames 1606,3481,703 --out-dir "$D"
"$P" -m tools.platform_atlas html --profile mscw_classic --map-id burnt-land-v --image "$D/canvas.png" --stitch-meta "$D/stitch.json" --atlas "$A" --out "$D/annotate.html"
"$P" -m tools.platform_atlas check --profile mscw_classic --size 1366x796 --atlas "$A" --canvas "$D/canvas.png" --record-dir build/assassin/record_20261222_230303 --frames 327,356,912,1196
```

新建标注时省略 html 的 `--atlas`。校验新文件时把 A 指向导出文件。校验前确认原始捕获尺寸和比例一致。地图模式下，视觉定位地标和角色，平台范围及连接来自标注。怪物、药量、警报等仍按原来的画面检测。未传地图参数时继续自动判地。

[定位实现](src/scene/platform_atlas.py) 使用灰度模板和多地标一致性，按上一帧位置缩小搜索。启动时不能确认标注平台就中止。[平台投影](src/scene/atlas_support.py) 遇到歧义或位置冲突清除边界。短时丢失只允许在平台内部借助已有相机位移延续几帧，禁止用它确认越阶或落地。

最终 7 地标版逐帧独立定位在 232229 为 2153/2153，230303 为 1025/1031，最长连续丢失 6 帧。分别有 1668、779 帧能与原相机坐标比较，统一原点后水平差为 0。两者使用同一画面，这只能说明一致性。地标误差仍需现场对照。按新指令回放旧录像时曾出现模拟向右、历史人物向左导致停滞的片段，不能据此断言实机卡住或已经恢复。

## 三　台阶试跳与落地

第 703 帧距阶沿约 84 像素起跳，水平只前进约 75 像素，第 721 帧回到底层。将标注高阶首次起跳上限和自动判地同一台阶失败后的重试上限暂定为 56 像素。下阶保留 76 像素。见 [职业配置](config/profiles/mscw_classic/jobs/assassin.yaml)。沿用两帧目标确认和转向检查。实际越过边缘、站在目标区间且高度连续稳定才计落地。走近、跳攻、按键、原地升高均不算。

[自动判地](src/decision/ledge_move.py) 缩小材质扫描范围。35 个真实台阶动作帧的新旧候选相同，单次抽测中位耗时约 14.1 → 10.0 毫秒。双向落地仅通过合成序列。若仍未登阶，优先区分未发按键、按住过短、水平位移不足和落地判定失败。

## 四　遮挡识别与试投

[离线评估](tools/evaluate_occlusions.py) 使用两次录像的 81 个手标区域，共 47 个目标实例。同一只怪跨帧重复计数，类别包含火野猪、猴子和斧树。按同种、框 IoU 至少 0.4 配对。两个模式用相同样本，统计包含弱候选。重跑需保留原编号 JPG。

```bash
mkdir -p build/assassin/phases
for n in 232229 230303; do
  for mode in --baseline ''; do
    .venv/bin/python -m tools.evaluate_occlusions --labels "benchmarks/mobs/occlusion/$n.json" $mode --output "build/assassin/phases/$n$mode.json"
  done
done
```

| 样本 | 旧版检出 | 加入弱候选 | 仍漏检 |
|---|---:|---:|---:|
| 232229 | 10/36 | 27/36 | 9 |
| 230303 | 2/11 | 6/11 | 5 |
| 其中云层，两轮合并 | 0/19 | 18/19 | 1 |
| 其中特效 | 0/3 | 1/3 | 2 |
| 其中局部遮挡 | 0/2 | 2/2 | 0 |

两组所标区域都未计到误报，强检出仍为 12。没有证明全图无误报。伤害数字、重叠、猴子和斧树仍有漏检。全屏扩大到三种模板时开销增加且部分方案挤占火野猪预算，本轮仅为火野猪启用额外复核。没有修改全局强命中门槛。

[通用匹配](src/vision/occluded_mobs.py) 先找亮度梯度，再看多个局部块、轮廓和亮度一致性。[实战路径](src/decision/occlusion_review.py) 在空闲时复核面前的小区域，最多两个提议，预算 14 毫秒，超时丢弃。需要新鲜画面、有落脚依据、连续观测、已面向目标、同层且在射程内。只允许一次站立试投，真实发出后抑制重复。弱候选不进入强检测轨迹，不驱动转身、行走或跳跃。第 3525、3527 帧的离线复核找到目标但仍超距，第 3529 帧进入射程才提出试投。这是离线片段结果，实际检测受画面时效、遮挡及优先级影响。

### 时间预算复核

对 3370 至 3555 的连续片段，以历史画面和决策时刻模拟执行，另加 15 毫秒排队，预设向右巡航。余量偏低时跳过可选识别并记录 `travel_budget`。3495 和 3504 获准向右接近，3502 不再提前判无进展。3508 仍触发 `approach_wait_timeout`，3514 向左巡航，3529 提出并模拟发出站立攻击。这个片段仍未完成上阶。历史时钟不会因当前代码变快而改变，也不会让录像人物跟随新指令移动。

另一段 560 至 729 在第 698 帧出现模拟向左而历史人物往右后原地停留，触发 `exploration_stalled`。离线分析程序分段继续检查后续画面，实机保留停机保护。下一轮须查实际按键后的地图位移、连续拒绝的原因、起跳距阶沿距离和落脚高度。
