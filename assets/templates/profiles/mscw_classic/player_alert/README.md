# MSCW Classic 标记外观

`blue_m_cap.png` 来自本机 V0.13.2 射手村狩猎场 I 第二轮录像（manual_20261221_014104，尾帧 1739）。画面中角色戴蓝色白字 M 帽、穿白衣、提手提箱。模板只取帽子和头部的 30 × 36 像素区域，避开名牌及动作变化较大的身体。它只能匹配相似外观，不能判断角色权限或身份。

V0.13.2 试跑和源码版单平台战斗读取当前 Profile 的 `safety.player_alert.appearance`。匹配后停止按键并提醒人工确认，试跑期间的记录包含 `stats.stop=appearance_alert` 和 `appearance_alert` 匹配信息。启动前检出时直接中止启动。不会自动恢复或切换频道。声音遵循 `safety.player_alert.alert_sound`。

样本来自 macOS 原生尺寸。同款外观可能触发，其他造型、缩放或遮挡可能漏检。
