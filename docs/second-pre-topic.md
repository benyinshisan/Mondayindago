# 第二次 pre 主题（换题后）：官方 Indago Parking 复现

> **2026-11-17 换题**：课程要求改为在**一个 case study** 上按官方 README 完整跑一遍，使用**预训练 agent + 已训 surrogate**，比较 **sampling 基线**与 **Indago 搜索**，记录失败数与多样性，并对照论文“Indago 多约 50% 失败”的结论。
>
> **旧方案（CartPole → 杀戮尖塔 / AlphaDefect）作废**，不再作为第二次 pre 的主线；STS2 只能作为“未来工作”的一句话，不能占据核心叙事。

---

## 1. 一句话

> 我们按官方工件在 **Parking** 上跑通了 Indago：用预训练 HER agent 和已训 24 维 AVF 分类器，比较 sampling 与 HC/GA 搜索在 100 个环境配置上的失败数、输入/输出多样性，并如实报告与论文“50% more failures”的差距和工程坑。

## 2. 为什么选 Parking

- 官方三个案例：Parking（HighwayEnv）、Humanoid（MuJoCo 2.0）、Driving（Unity DonkeyCar）。
- Humanoid 需要旧版 MuJoCo 许可证；Driving 需要 Unity 模拟器；课程机器上都不稳。
- Parking 只需要 Python + HighwayEnv + pygame，**官方提供了预训练 agent 和 surrogate**，可以在 CPU 上跑。
- 因此 Parking 是唯一能在截止时间前“完整跑一遍”的案例。

## 3. 官方工件

| 工件 | 文件 | 说明 |
|---|---|---|
| 预训练 agent | `best_model.zip` | HER + TQC，Parking 200k steps |
| 已训 surrogate | `best-avf-mlp-50-0.0-4.pkl` | 24 维输入，4 层 ×32，filter 50%，oversample 0.0 |
| 训练日志 | `training_logs.zip` | 5099 条；filter 50% 后 132 个失败 |

来源：<https://drive.switch.ch/index.php/s/pWku5M8uTCKwaZi>（README 的 Dropbox 链接已失效）。

## 4. 实验协议

- 每个方法 **100 个环境配置**：10 seeds × 10 episodes（单进程 100 episodes 会卡住，见 blockers）。
- 搜索预算：每个配置 **3 秒**（官方 README 示例）。
- 方法：
  - `random`：纯随机；
  - `sampling`：`nn`，1000 个随机候选，代理模型选 top-1；
  - `hc_saliency_rnd`：爬山 + saliency 变异，随机种子；
  - `ga_saliency_rnd`：遗传算法 + saliency 变异，随机种子。
- 失败判定：Parking episode 未成功停入目标车位。
- 多样性：k-means（silhouette 选 k，20% 提升规则）分别对失败配置（24 维）和车辆轨迹做聚类，计算 coverage/entropy；10 次聚类平均。

## 5. 结果

见 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md) 第 3 节。

| 方法 | 失败 / 100 | 每 10 seeds 均值 ± s.d. | 输入 coverage / entropy（k=5） | 输出 coverage / entropy（k=5） | 相对 sampling |
|---|---:|---:|---:|---:|---:|
| random | 4 | 0.40 ± 0.52 | 0.60 / 0.65 | 0.60 / 0.65 | 0.22x |
| sampling | 18 | 1.80 ± 1.48 | 0.20 / 0.00 | 0.40 / 0.22 | 1.00x |
| hc_saliency_rnd | 1 | 0.10 ± 0.32 | 0.20 / 0.00 | 0.20 / 0.00 | 0.06x |
| **hc_saliency_failure** | **20** | **2.00 ± 0.94** | **1.00 / 0.89** | **0.60 / 0.67** | **1.11x** |
| ga_saliency_rnd | 5 | 0.50 ± 0.53 | 0.20 / 0.00 | 0.40 / 0.31 | 0.28x |
| ga_saliency_failure | 16 | 1.60 ± 1.07 | 0.20 / 0.00 | 0.20 / 0.00 | 0.89x |

**一句话**：failure seeds 是 Indago 有效的关键（HC 1→20、GA 5→16）；HC+failure 只比 sampling 多 11%（p=0.875），不是 50%；但 HC 的失败明显更多样；GA 的 27 未复现。

## 6. 如何对照“50% more failures”

论文的 50% 是**跨三个案例、`hcsal+fail` 设置**的总体结论；本复现：

- 只跑 Parking；
- 用 `*_rnd` 而不是 `*_fail`（官方包只有 filter-50 surrogate，failure-based 会找 filter-30 模型）；
- 100 个配置、3s 预算、单次随机种子批次。

因此**不能要求 Parking 上必须出现 1.5×**。正确的说法：

> 我们在 Parking 上观察到 sampling 与 Indago 的失败数分别为 X 和 Y；这与论文 Parking 的 13 vs 13（hcsal+fail）方向一致/不一致。差异可能来自种子策略、代理模型版本、预算与编码。论文的 50% 是跨案例总体结论，不应在单案例上强行复刻。

如果 Indago 没有更多失败，这本身是有价值的复现结果：说明在 Parking 的失败地形上，sampling 已经很强，或者 surrogate 的 precision 不足以引导搜索。要如实写，不要为了对齐论文而调参。

## 7. 工程坑（答辩必须讲）

完整列表见 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md) 第 5 节，核心 6 条：

1. Docker 不可用（权限/磁盘）→ 本地 Python 3.8 环境。
2. gym 0.21 非法元数据 → pip<24.1 + setuptools 58。
3. MuJoCo 缺失 → 只跑 Parking；Humanoid 导入用 stub 绕过。
4. 官方 `ts` 分支的 Parking 编码是 4 维，与 24 维预训练 surrogate 不匹配 → 恢复 `42c477c` 的 Parking 文件。
5. 旧日志缺 `fitness_values`、`mutate_hot` 签名不匹配 → 小补丁。
6. 单进程 100 episodes 卡住 → 拆成 10 seeds × 10 episodes，记录为已知问题。

## 8. 第二次 pre 的 10–12 分钟结构

| 时间 | 内容 |
|---|---|
| 0:00–1:00 | 换题后的要求：一个 case study、预训练工件、sampling vs Indago |
| 1:00–2:30 | Indago 方法回顾（训练失败 → 代理模型 → saliency 搜索） |
| 2:30–4:00 | 为什么选 Parking；官方工件与设置 |
| 4:00–6:30 | 结果表：失败数、输入/输出多样性 |
| 6:30–8:00 | 对照论文 50%：一致/不一致及原因 |
| 8:00–10:00 | 工程坑：6 条 blocker（这是复现研究的价值） |
| 10:00–11:30 | 局限、下一步（fail seeds、Humanoid、统计检验） |
| 11:30–12:00 | Q&A 预告 |

## 9. Q&A 预案

1. **“为什么不用 Humanoid/Driving？”**
   MuJoCo 2.0 许可证与 Unity 模拟器在课程机器上不可行；Parking 是唯一能用官方预训练工件完整跑通的案例。
2. **“为什么 Indago 没有多 50%？”**
   50% 是跨三案例、`hcsal+fail` 的总体结论；我们只跑 Parking、用 `*_rnd`、100 配置。单案例不应强行对齐；差异本身是发现。
3. **“预训练 surrogate 靠谱吗？”**
   论文报告 Parking precision 24%/recall 17%；它只是方向，不是可靠判定器。我们的结果也说明 sampling/搜索都受限于这个 precision。
4. **“为什么单进程 100 episodes 会卡？”**
   观察到 56 次搜索后没有 episode 结束/JSON 写入；拆成 10×10 seeds 后稳定。具体根因未定位，作为 known issue 报告。
5. **“你的贡献是什么？”**
   一个可复现的官方 Parking 基线、完整的工程 blocker 清单、对 50% 结论的单案例检验；不是“又跑了一遍论文”。

## 10. 与旧方案的关系

- 旧方案 A（CartPole → STS2）**作废**；相关文档保留但标注 deprecated。
- STS2/AlphaDefect 只能作为“未来工作”一句话：更大规模、部分可观测、组合配置的游戏智能体是下一步。
- 当前所有答辩/论文数字以 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md) 为准。
