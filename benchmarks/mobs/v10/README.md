# V0.10 实时续航、提速与同绳双层换层

V0.10 在不修改任何 V0.5–V0.9 冻结文件的前提下，通过独立覆写配置 [v10.yaml](../../../config/profiles/mscw_classic/v10.yaml) 与独立模块实现以下能力：

- **P0 战斗自动补红/蓝**：`potion_hp: "shift"`（`< 72%` 单次补血、`<= 45%` 硬停 `health`）、`potion_mp: "end"`（`< 35%` 单次补蓝），独立冷却 `1.4s`，接入 `PotionStockMonitor` 确认断药时硬停报警。补药不破坏 `pending` 攻击转向状态，且仍受 `240ms` 过期丢弃与焦点/急停守卫约束。
- **P0 启动预热与活跃物种提速**：`warmup_frame` 在正式计时与 `stalled` 监控前预热 OpenCV/测谎/姿态缓存；`ActiveSpeciesProbe` 优先扫描近 `12s` 内活跃物种姿态，每 `5` 帧执行一次全量扫描以发现新怪（`detect()` 远端/出发/换层发现始终全量扫描）。
- **P1 同绳双层换层清怪**：`V10Trip` 在当前平台连续空场满 `8.5s` 且直连绳索另一端检测到怪物时，自动发起同绳上下换层（保留战斗总截止时间；站立在平台上的超时/抓绳失败安全回退 `combat`）。
- **长测稳定性加固**：
  - `runtime.max_gap_sec: 0.55`（同步至 `self.tracker`、`self.scene.tracker` 与 `self.policy.cfg.gap`），避免 macOS 长测单帧捕获抖动误触发 `capture_gap` / `camera_lost`，同时严守 `grace=0.24s` 动作新鲜度红线（`12e3fad`, `dac2c43`）。
  - `V10Pose` 单独针对爬绳背面帧使用 `back_similarity: 0.70, back_separation: 0.25`（`left`/`right` 攻击朝向阈值严格维持 `0.76 / 0.15`），并在 `V10Trip._step_switch` 攀爬阶段防 `facing=None` 闪烁停滞（`47f2074`）。
  - `floor_switch.depart_fallback_sec: 3.0`：绳上出发若上下相连平台连续 `3s` 空场，安全上爬至 `rope.top` 再由 `floor_switch`/巡逻继续寻怪（`205829e`）。
- **长测关键帧保存**：`tools/trial_v10.py` 支持 `--save-every N`，始终完整保留开局、末帧、每次攻击后 5 帧、每次补药后 3 帧及全部 `depart`/`switch`/`return` 过渡帧。

## 冻结基线与回归

```sh
shasum -a 256 -c benchmarks/mobs/v05/files.sha256
shasum -a 256 -c benchmarks/mobs/v06/files.sha256
shasum -a 256 -c benchmarks/mobs/v07/frozen/files.sha256
shasum -a 256 -c benchmarks/mobs/v08/frozen/files.sha256
shasum -a 256 -c benchmarks/mobs/v09/frozen/files.sha256
.venv/bin/pytest -q
```

- `tests/test_v10.py`：**15 passed**
- `tests/` 全量回归：**`361 passed, 7 skipped in 66.61s`**
- 5 份冻结清单（`v05`–`v09`）：**全部 `OK`**

## V0.8 vs V0.9 vs V0.10 核心指标对比

| 指标 | V0.8 冻结基线 | V0.9 冻结基线 | V0.10 `smoke60`（60s） | V0.10 `long300_v5`（300s 零干预） |
|---|---|---|---|---|
| 结束状态 (`stop`) | 无自动回绳 | `clean_r1b`: `parked`（4 轮中 1 轮完整 `parked`） | **`parked`** | **`parked`**（5m18s 墙钟） |
| 战斗时长 | `180.0s`（3×60s） | `210.71s`（4 轮） | `53.123s` | **`299.995s`**（满 300s） |
| 帧率 (`FPS`) | `16.40 / 17.41 / 17.25` | `13.63`（`r1b`） | **`16.72`** | `13.16` |
| `detect_ms` 中位 / P95 | — | `34.58 / 50.89 ms`（`r1b`） | **`13.79 / 39.81 ms`** | `31.03 / 38.91 ms` |
| `process_ms` 中位 / P95 | — | `71.55 / 98.83 ms`（`r1b`） | **`50.86 / 75.69 ms`** | `64.92 / 168.58 ms` |
| `age_ms` 中位 / P95 | — | `165.54 / 205.52 ms`（`r1b`） | **`115.43 / 160.94 ms`** | `147.01 / 248.55 ms` |
| 命中 / 挥空率 | `13/14`（`7.14%`） | `21/21`（`0.00%`） | **`18/18`（`0.00%`）** | `0` 攻击（中层空场） |
| EXP 收益 | `+70`（`23.33/min`） | `+112`（`31.89/min`） | **`+88`**（`1,777 → 1,865`） | `0`（`1,919 → 1,919`） |
| 空场占比 | `86.3%` | `48.36%` | **`22.17%`** | `79.0%` |
| 自动绳索往返 | ❌ | ✅ | ✅（`depart 5.71s`, `return 5.54s`） | ✅（`depart 6.48s`, `return 6.36s`） |
| 同绳双层换层 | ❌ | ❌ | ✅ **`1/1` 成功**（`6.87s`） | `0`（见 V0.10.1 说明） |
| 战斗自动补药 (`shift`/`end`) | ❌ | ❌ | 未触发（最低 HP `74.5%`） | 未触发（HP `98.1%`；已在 `long300` 实测触发） |
| 磁盘节省 (`--save-every 3`) | — | — | `1192/1192`（全存） | **`1497/4119`（省 `63.7%`）** |
| 冷启动 `stalled` / 测谎 / 异常 | — | 偶发冷启动 `stalled` | `0 / 0 / 0`（`warmed: 4`） | `0 / 0 / 0`（`warmed: 4`） |

> V0.10 全轮次战斗累计（`smoke60` + `long300` + `long300_v2` + `long300_v5`）：**28 次攻击 / 28 命中 / 0 挥空（`0.00%`）**，累计 **`+142 EXP`（`1,777 → 1,919`）**。结构化数据见 [acceptance/summary.json](acceptance/summary.json)。

## 实机关键证据与迭代修复记录

1. **自动补血实机验证（`long300`）**：`f52`（`3.228s`）HP 降至 `71.7%` 自动触发 `shift` → 实测血量从 `296/392` 恢复至 `392/392`（`98.1%`），红药库存 `44 → 43`；同轮 `6/6` 命中、`+34 EXP`（`1,865 → 1,899`）。于 `178.13s` 触发 `capture_gap` → 提交 `12e3fad` 放宽 `runtime.max_gap_sec: 0.55`（严守 `grace=0.24s`）。
2. **爬绳背面姿态与防闪烁加固（`long300_v2`）**：`154.7s` 战斗 `4/4` 命中、`+20 EXP`（`1,899 → 1,919`），零 `capture_gap`；换层上爬第 2 帧姿态分 `back=0.751`（分离度 `0.48–0.52`）距冻结阈值 `0.76` 差 `0.009` 触发 `switch_timeout` → 提交 `47f2074` 新增 `V10Pose` 与攀爬 `facing=None` 防停滞，离线复核 `long300_v2/{2925,3014}.jpg` 全中且 `smoke60` 战斗帧 `0` 误报。
3. **空场出发回退（`long300_v3`）**：`V10Pose` 100% 识别 `back`，但当时上下相连双层均无怪导致 `depart_timeout` → 提交 `205829e` 新增 `depart_fallback_sec: 3.0`。
4. **单帧抖动同步（`long300_v4`）**：`depart_fallback_sec` 正常登台后于 `1m6s` 触发 `camera_lost`；根因为 `12e3fad` 未同步 `self.scene.tracker` 与 `self.policy.cfg.gap` → 提交 `dac2c43` 完整同步，随后的 `long300_v5` 顺利跑满 `299.995s` 战斗并安全回绳 `parked`。

## 离线性能与逻辑回放

使用 V0.9 实机录像 `build/v09/acceptance-clean-20261219-235728/{r1b,r2c}` 及原生截图 `build/v09/rounds/end1.png` 验证：

| 验证项 | 结果 |
|---|---|
| `TemplateProbe` vs `ActiveSpeciesProbe`（`r2c` 80 帧） | 中位 `27.83 ms` → **`10.21 ms`（2.73× 提速）**，强检出一致率 **`10/10`（100%）** |
| `V10Pipeline` 端到端回放（`r2c` 前 180 帧） | `process_ms` 中位 **`39.6 ms`** / P95 `68.9 ms`（V0.9 实机 `85.2 / 110.0 ms`），`fast_scans: 144/180` |
| `V10Pipeline` 端到端回放（`r1b` 前 180 帧） | `process_ms` 中位 **`29.0 ms`** / P95 `64.5 ms`（V0.9 实机 `71.6 / 98.8 ms`），`fast_scans: 144/180` |
| `SmartFrameSaver(save_every=3)` | 保留比例 `33.9%–35.6%`，关键帧不漏存 |
| `SupplyGuard`（`r2c` 末 120 帧） | HP < `72%` 按 `1.4s` 冷却准确触发 4 次 `potion_hp`（`f580`, `f603`, `f627`, `f651`） |
| `PotionStockMonitor`（无损原生 `end1.png`） | `layout: True`, `hp_item: True`, `mp_item: True`, `read: (51, None)` |
| `V10RopeVision.destination_excluding`（`r1b/1123.jpg`） | 准确排除空上层（`481`），检出有怪下层（`727`） |

## 后续建议（V0.10.1）

上层绳结局部遮挡问题的两阶段落地方案（仍严格封装在 `V10RopeVision` / `V10Trip` 独立层内，不修改任何 V0.5–V0.9 冻结文件）：

1. **阶段① 起爬前自底向上兜底发现（`V10RopeVision`）**：`Henesys Hunting Ground II` 上层绳尾 `end_sky.png = 0.945` 可稳定检出，但上方草坪绳结受怪物/背景局部遮挡时 `knot_grass.png ≈ 0.84 < 0.92`，导致常规自顶向下匹配失败、角色不会起跳。新增兜底路径：从高置信度绳尾（如 `end_sky >= 0.90`）沿垂直绳轴高对比度连续性向上追溯，碰到上方草坪 `support.span(frame, x, y)` 即反推出 `(rope.x, approx_top)`，使角色可正常对齐并起跳抓绳。
2. **阶段② 攀爬中“背对 → 非背对”登顶判定（`V10Trip`）**：在向上攀爬阶段解耦对精确 `rope.top` 像素坐标的强依赖（适配自底向上反推的 `approx_top` 误差与镜头滚动累积误差），改用角色形态从 **背对（`back`）转变为非背对（`left`/`right`）** 叠加 3 项安全护栏判定成功：
   - **已确认真正挂绳**：必须先观测到 `ever_hung = True`（出现过 `facing == "back"` 且对齐绳轴），避免起跳未抓到绳即误判；
   - **高度变化校验**：转为 `facing in ("left", "right")` 且踩实平台（`ref is not None`）时，校验世界坐标高度显著上升（如 `origin_world_feet - cur_world_feet >= 60px`）→ 判定 `switch_landed`；若落回出发平台附近（`abs(cur - origin) <= align`）→ 判定攀爬中断并安全回退 `combat`；
   - **短稳态防抖**：保持连续 `stable_frames`（3 帧）处于 `facing in ("left", "right")` 且 `ref is not None`，过滤受击瞬帧或动画切换闪烁。

## V0.10.1 绳结遮挡和登顶验收

### 识别与状态转换

- 保留 V0.9 常规绳结检测。在绳尾相似度不低于 0.90 时沿轴检查连续对比度和上方平台，优先采用当前草地实测的绳长，并在配置范围内寻找支撑。按轴及端点去重。最近的绳子通向空平台时继续检查其他直连绳索。
- 上爬先记录出发平台的世界高度，确认背对且对齐锁定绳索后，要求连续三帧有支撑、呈左或右侧身、世界高度增加至少 60 像素。若连续三帧回到原高度附近，则中止换层并返回战斗。中间闪烁会清除连续计数，短暂丢失朝向仍可继续攀爬。向下换层沿用原落点校验。
- 初次发现时只有确认背对且对齐才允许遮住绳轴中段，角色上下两段必须分别通过检查。已经配对的绳尾被身体遮挡时，额外复核镜头补偿后的局部绳结、上方连续绳轴和支撑面。局部跟踪阈值不能授权发现新绳索。

### 离线复核

[检测对照](acceptance/v10_1/fallback.json) 中两张历史图各保留原有的一条绳索，又找到一条上层绳索。人工复核未发现额外假绳。3180.jpg 的新增结果为 (806, 287, 463)，1089.jpg 为 (405, 277, 453)，依次为横坐标、估计顶端和尾端。绳尾相似度分别为 0.9448、0.9259。可在仓库根目录复现。

```sh
.venv/bin/python -m benchmarks.mobs.v10.verify_fallback --profile config/profiles/mscw_classic.yaml \
  build/v10/live-20261220-012038/long300/3180.jpg \
  build/v10/live-20261220-012038/long300_v4/1089.jpg \
  build/v10_1/smoke60/332.jpg
```

### 实机记录

使用 Henesys Hunting Ground II 原现场，日志与图像在本机 `build/v10_1/`。每次运行用 `benchmarks/mobs/v10/summarize.py` 汇总，空场比例的分母为 combat 阶段，换层时间单列。攻击用出手帧、后续伤害数字和 HUD 交叉复核。

- **smoke60** 在 61e1f70 上完整回绳。60 秒预算中战斗 49.037 秒，换层 10.939 秒。第 332 帧的旧检测只看到下层绳索，兜底检出上层绳索。该帧计算超龄，未按键。第 384、415 帧发出两次抓绳动作，第 424 帧确认背对，510–512 帧均为侧身且提升 240 像素，第 512 帧确认登顶。6 次攻击均有对应伤害，经验 1919 → 1961。空场 60.08%，高于 V0.10 历史短测的 22.17%，两次初始怪物分布不同。
- **long300** 角色遮挡绳轴中段，12 秒出发超时，无输入。9790b53 修复后按背对位置复核可见段，181 帧中 180 帧重获挂绳候选。
- **long300_v2** 向下出发时绳尾被身体遮住，约 2.56 秒后 rope_lost 停机。3de5ddb 增加已锁定绳索的局部复核，最后 18 个保存帧均通过。上述中断不拼入完整长测。

[实机验收摘要](acceptance/v10_1/summary.json) 保留各轮代码版本、出手帧和换层证据。当前全量回归 372 项通过、7 项跳过，V0.5–V0.9 五份冻结清单全部校验通过。300 秒完整长测待复验。
