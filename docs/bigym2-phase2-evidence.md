# BiGym 2.0 Phase 2 证据复核

2026-12-05 从公开给团队的仓库文件复核 [#10](https://github.com/benyinshisan/Mondayindago/issues/10) 的 12 月 3 日里程碑。实验环境为 MuJoCo/BiGym 仿真。

| 项目 | 归档核验 | 交接缺口 |
| --- | --- | --- |
| Envelope 主对照 | 从 9 种方法各 200 次记录重算，`hc_saliency_fail` 为 88/200、`hc_safety_archive_fail` 为 120/200、`sampling` 为 192/200。[逐次记录](../results/bigym2/reach_target_dual/raw_envelope_trials.json) · [汇总](../results/bigym2/reach_target_dual/summary_envelope.json) | 提供 checkpoint 和运行清单，供同一策略重新评估。 |
| PPO 训练 | 实验报告记录 1,806,336 步和 6,011 局。[报告](bigym2-empirical-findings.md) | 提供 `selected_checkpoint.json`、训练日志与对应权重的保管位置及 SHA-256。 |
| Filter 30/50 消融 | 仓库保存 0%、30%、50%、70% 的汇总。30% 和 50% 下，`hc_saliency_fail` 的记录分别为 46% 和 59%。[消融汇总](../results/bigym2/reach_target_dual/ablation_filter.json) | 提供逐配置结果、分组种子、代理权重标识和运行版本，供独立重算。 |
| 热力图与多样性 | 图和网格可读取。底色来自代理预测，散点来自模拟确认。[网格数据](../results/bigym2/reach_target_dual/spatial_heatmap_data.npz) · [热力图](../results/bigym2/reach_target_dual/figures/spatial_heatmap_saliency.png) | Envelope 逐次记录保留标量物理指标。要重算报告中的 15 维输出多样性，需要对应的轨迹特征或原始轨迹及提取参数。 |

里程碑证据交接需要对齐训练提交、环境版本、随机种子、模型及训练日志的 SHA-256。模型和大体量轨迹可由保管人通过团队共享存储交付，仓库记录访问方式及校验值。[复核指南](review-guide.md)
