# Phase 1 BiGym 2.0 冒烟测速与端到端验证报告

- **GPU**: NVIDIA GeForce RTX 4070 Ti SUPER
- **磁盘剩余空间**: `/` = 19.06 GB；`/mnt/kuorong` = 32.89 GB

## 1. 性能基准

| 场景 | 模式 | 冷启动 Reset (ms) | 热 Reset (ms) | 热外环 FPS (50 Hz=1.0x) | 推算 100 集×100 步耗时 |
|---|---|---:|---:|---:|---:|
| `reach_target_dual` | 无相机状态空间 + GR00T-WBC | 270.57 | 220.66 | 861.02 (17.22×) | 33.7 s |
| `pick_box` | 单头部 RGB (`head`) + 6D 配置注入 | — | — | 446.39 | — |

## 2. 配置注入、摔倒捕获与 MP4 导出验证

- `reach_target_dual` 目标坐标注入最大偏差: **0.0 m**
- `pick_box` 热身后箱子平面偏移偏差: **0.0 m**（RGB obs shape: `[1, 3, 84, 84]`）
- `GR00T-WBC` 原生摔倒锁存验证: `fell=True`, `severity=3`, 触发步数 `step=50`, 最大倾角 `2.636 rad`, 最低骨盆高度 `0.335 m`
- MP4 导出: `data/bigym2/smoke/smoke_reach_envelope.mp4` (132.9 KB), `data/bigym2/smoke/smoke_fall_detection.mp4` (131.2 KB)
