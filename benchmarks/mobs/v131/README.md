# V0.13.1 离线复核

V0.13 的两次实测保存在 build/v13。保留 V0.13 入口。新版只在清场后扫描下层，选择可见落点、移动对齐或使用绳索。HUD 遮挡区域只有两侧同高度支撑均成立时才允许推断连续。可通过 mscw_classic/v131.yaml 的 allow_hud_bridge 关闭。遮挡下仍可能存在缺口。下跳一次后等待落地，未穿层则回退绳索，暂时屏蔽该起点与目标层组合。战斗需重新获取同层观测。

```bash
.venv/bin/python -m tools.replay_v13 --v131 build/v13/manual_20261221_001054
.venv/bin/python -m pytest -q tests/test_v09.py tests/test_v1*.py tests/test_scene*.py tests/test_realtime_scene.py tests/test_recovery_v131.py
```

- 沿用录制时的位置和本层战斗观察，重新扫描 JPEG。第 204 帧（11.70 秒）选择向右走至重叠区，目标世界高度 741。旧版 26.83 秒启动下绳，35.69 秒落地高度 740。15.13 秒是选路时间差。录像无法测定下跳耗时。
- 单独回放两次上绳时的绳轴相对位移，29.49 秒和 68.14 秒的末次左键改为松键。需要实测首次抓绳成功率。
- 第一轮 57.75 秒镜头共识不足，随后镜头与角色恢复可见。原 0.48 秒期限处仍无稳定支撑。新版允许在上述条件下等待至初次失配后 1 秒，等待期保持停键，仍需连续两帧确认。录像不足以确认最终恢复。
- 实机人工验收检查 drop_align、drop_jump 的实际 sent、drop_landed、后续施法。若无法穿层，检查 drop_no_pass 和 rope_fallback。实测前不得将模拟的按键或规划当成成功落地。
