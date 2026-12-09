# BiGym 2.0 Phase 2 证据复核

2026-12-05 从公开给团队的仓库文件复核 [#10](https://github.com/benyinshisan/Mondayindago/issues/10) 的 12 月 3 日里程碑。实验环境为 MuJoCo/BiGym 仿真。

| 项目 | 归档核验 | 交接缺口 |
| --- | --- | --- |
| Envelope 主对照 | 从 9 种方法各 200 次记录重算，`hc_saliency_fail` 为 88/200、`hc_safety_archive_fail` 为 120/200、`sampling` 为 192/200。[逐次记录](../results/bigym2/reach_target_dual/raw_envelope_trials.json) · [汇总](../results/bigym2/reach_target_dual/summary_envelope.json) | 提供 checkpoint 和运行清单，供同一策略重新评估。 |
| PPO 训练 | 实验报告记录 1,806,336 步和 6,011 局。[报告](bigym2-empirical-findings.md) | 提供 `selected_checkpoint.json`、训练日志与对应权重的保管位置及 SHA-256。 |
| Filter 30/50 消融 | 仓库保存 0%、30%、50%、70% 的汇总。30% 和 50% 下，`hc_saliency_fail` 的记录分别为 46% 和 59%。[消融汇总](../results/bigym2/reach_target_dual/ablation_filter.json) | 提供逐配置结果、分组种子、代理权重标识和运行版本，供独立重算。 |
| 热力图与多样性 | 图和网格可读取。底色来自代理预测，散点来自模拟确认。[网格数据](../results/bigym2/reach_target_dual/spatial_heatmap_data.npz) · [热力图](../results/bigym2/reach_target_dual/figures/spatial_heatmap_saliency.png) | Envelope 逐次记录保留标量物理指标。要重算报告中的 15 维输出多样性，需要对应的轨迹特征或原始轨迹及提取参数。 |

里程碑证据交接需要对齐训练提交、环境版本、随机种子、模型及训练日志的 SHA-256。模型和大体量轨迹可由保管人通过团队共享存储交付，仓库记录访问方式及校验值。[复核指南](review-guide.md)

## 仓库内已归档产物 SHA-256 校验清单（2026-12-10 核验）

以下轻量化结果文件已随仓库版本化保存并完成完整性校验；Git 外的模型权重、完整训练日志、15 维原始轨迹及分屏 MP4 仍需原运行者补充交付：

| 文件路径 | SHA-256 |
| --- | --- |
| `results/bigym2/reach_target_dual/summary_envelope.json` | `b47ee247472b4aeacc8c503840974e12a56c9e838dcf8e8fcc2bc7f620bc558a` |
| `results/bigym2/reach_target_dual/summary_id.json` | `fda17439c665ba17835325b01b8bf7057129709490402c923ea9f2df505f3536` |
| `results/bigym2/reach_target_dual/ablation_filter.json` | `51e6135f79dccee70f775b32f935f2353215c262bb2726c7f4a245afbce63c58` |
| `results/bigym2/reach_target_dual/ablation_budget.json` | `f97b8e0fc189857c4cf455121eb88f1fb30d0f0e28810e9ea6b127ed8d32aeee` |
| `results/bigym2/reach_target_dual/surrogate_drift_audit.json` | `11f5301749860fd6cafba97f24895a4a47721f931840dfefee117839ea7b2358` |
| `results/bigym2/reach_target_dual/spatial_heatmap_data.npz` | `db14c40f29837c5d60282237e2ce442883c07d6b2af4be9b167fe93b8a263f0c` |
| `results/bigym2/reach_target_dual/table_main.md` | `9ff612d9b6dc24869bcb85c3ad7dd5d1f2bfaa5bb6ad70196c325cbd9dec2565` |
| `results/bigym2/pick_box/pick_box_astra_s2_summary.json` | `33ae478f86d0f82e97595f5a39a5c3bbba14dee76fc67450096a0f59c4f561e4` |
| `results/bigym2/pick_box/pick_box_opus_s2_summary.json` | `ba27e82310aba57db914cb5f5fa3a8f9db196beb6eb3825a3c8d9d4200c78647` |
| `results/bigym2/pick_box/table_phase3.md` | `c612d2429a0b295b1ad32ca6298586710864f41529dae68d7120c40ec46f0548` |
| `results/bigym2/cross_paradigm/reach_target_dual_astra_s2_summary.json` | `894676642f2549fb45ac3169832c8f819323d6728229dd9a53f3d9b2b77342ce` |
