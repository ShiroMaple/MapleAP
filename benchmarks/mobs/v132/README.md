# V0.13.2 通路扩展与定位恢复

对照组为本地标签 `v0.13.1`（057a07a），保留 `tools.trial_v131` 入口。新版复用原战斗、绳索和安全保护。以下结果仅来自离线回放与模拟输入。

## 回放结果

- `build/v131/manual_20261221_003625` 共 1260 帧。按原始名牌与镜头位移回放，未定位帧从 1201 降到 2。前 140 帧另经完整感知和决策流程复核，3.28 秒暂停，3.33 秒恢复定位，3.44 秒确认平台。连续丢失 3 秒停机，原因记为 `position_lost`。位置缺失时禁止移动和攻击，原补给与低血量保护独立生效。
- `manual_20261221_003744` 的 67 次原始通路扫描中，57 次检测到梯子，9 次同时满足通路和上层怪物条件。按时间顺序回放在第 389 帧首次选择上梯，第 392 帧决定向左对齐。梯头、长梯尾和草垛样本来自本段第 583 帧，短梯尾来自首帧，存于对应 profile 的 v132 目录。此结果为同一录像回归，跨地图可用性待测。
- `003855` 第 162 帧与 `004424` 第 706 帧的 JPEG 未直接复现怪物检测。按记录中的下层高度和支撑区间模拟怪物输入，重新检查画面地形。前者仍需横移，后者两侧同高且有支撑，可原地下跳。遮挡处仍可能有缺口。

## 手测

建议角色站在射手村狩猎场 I 底层左侧长梯附近，保持上层有怪，允许清场后自动探索。观察 `passage=ladder`、`ladder_step_jump`、`ladder_step_landed`、`mount_up`、`confirmed_hang`、`switch_landed` 与落地后的第一次有效攻击。需要连续跳两级草垛的通路暂不选择。模拟跳跃只验证输入顺序，实际高度、攀爬和落地需看新录像。

```bash
.venv/bin/python -m tools.trial_v132 --profile mscw_classic --scene ladder_recovery \
  --execute --skip-aligned-turn --attack-reach 300 \
  --output "build/v132/manual_$(date +%Y%m%d_%H%M%S)"
```

## 离线复核

```bash
.venv/bin/python -m tools.replay_v13 --v132 build/v131/manual_20261221_003744
.venv/bin/python -m pytest -q tests/test_v09.py tests/test_v1*.py tests/test_scene*.py tests/test_realtime_scene.py tests/test_recovery_v*.py
```
