# 课程论文大纲（换题后）：官方 Indago Parking 复现

> 工作标题：**官方 Indago 的 Parking 复现：代理模型引导搜索是否优于 sampling？**
>
> 英文标题：*Reproducing Indago on Parking: Does Surrogate-Guided Search Beat Sampling?*
>
> 目标：8–12 页中文技术论文（>5 页硬要求）；主结果只使用 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md) 中的 Parking 数据。CartPole 早期探索不作为论文结果。

---

## 0. 论文定位

这是一篇**复现型实证论文**，不是新算法论文。贡献：

1. 用官方预训练 agent + 已训 surrogate，在 Parking 上跑通 Indago 的 sampling / HC / GA 全链路。
2. 给出 100 配置 × 6 方法的失败数与输入/输出多样性基线。
3. 发现 **failure seeds 是 Indago 有效的关键**；HC+failure 只比 sampling 多 11%，不是论文总体的 50%。
4. 系统记录官方复现的 11 条工程 blocker，给后续复现者一个可操作的 checklist。

**不要写**：

- “我们复现了论文三个案例”；
- “Indago 在 Parking 上多 50%”；
- 把 CartPole 的数字混进正式结果。

---

## 1. 摘要（250–350 字）

结构：

1. 背景：DRL 测试；Indago 用训练失败训练代理模型，引导搜索失败配置。
2. 工作：按官方 README 在 Parking 上复现；预训练 HER agent + 24 维 AVF；sampling / HC / GA × rnd/fail；100 配置/方法；失败数 + k-means 多样性 + Mann–Whitney。
3. 结果：sampling 18、HC+failure 20（1.11×，p=0.875）、GA+failure 16；failure seeds 使 HC 1→20、GA 5→16；HC+failure 的失败更多样（k=5 输入 coverage 1.00/entropy 0.89 vs sampling 0.20/0.00）。
4. 结论：Parking 单案例不支持“多 50%”，但与论文 Parking 表的 13 vs 13 持平方向一致；GA 的 27 未复现；官方复现的工程门槛很高。

关键词：深度强化学习；软件测试；代理模型；Indago；复现研究；Parking

---

## 2. 引言（约 1,000 字）

### 2.1 问题

- DRL 智能体在安全关键场景中的测试需求。
- 环境配置空间大、真实执行昂贵、失败稀疏。
- 随机测试与 sampling 的局限。

### 2.2 Indago 与缺口

- Indago：训练失败 → 分类器 → saliency + HC/GA。
- 原论文：三个案例，声称比 sampling 多 50% 失败、多样性高 78%/74%。
- 缺口：官方复现门槛高（Python 3.6、MuJoCo 2.0、Unity），独立复现证据少；Parking 单案例是否支持 50% 未知。

### 2.3 本文工作

- 官方 Parking 复现（预训练工件）。
- 6 种方法 × 100 配置；失败数、多样性、统计检验。
- 工程 blocker 清单。
- 主要发现预览（1.11×，不是 50%；failure seeds 关键；HC 更多样）。

---

## 3. 背景与相关工作（约 1,200 字）

### 3.1 DRL 与环境配置

- MDP、策略、episode、成功/失败。
- 环境配置作为测试输入；Parking 的 24 维编码（20 维 parked-vehicle one-hot + goal_lane + heading + position）。

### 3.2 DRL 测试

- 对抗攻击（观测扰动）vs 环境配置测试。
- 覆盖率/多样性驱动测试；搜索-based testing；代理模型。

### 3.3 Indago

- 方法概述；与 sampling 的区别；原论文三案例与结论。
- 官方复现包与工件。

### 3.4 复现研究

- 复现型论文的价值：验证结论、暴露工程门槛、报告偏差。
- 本文定位。

---

## 4. 方法（约 1,500 字）

### 4.1 问题形式化

- 配置空间 $E$；失败函数 $f^*:E\to\{0,1\}$。
- 预算 $B=3$s/配置；生成 $T=100$ 个配置；最大化失败数与多样性。

### 4.2 官方工件

- agent：HER + TQC，200k steps，`best_model.zip`。
- surrogate：24 维输入，4 层 ×32，filter 50%，oversample 0.0，`best-avf-mlp-50-0.0-4.pkl`。
- 训练日志：5099 条；filter 50% 后 132 个失败。

### 4.3 搜索方法

- random；
- sampling：1000 候选，代理模型 top-1；
- HC：邻域 50，saliency 变异，rnd/fail 种子；
- GA：种群 50，交叉率 0.75，saliency 变异，rnd/fail 种子；
- failure seeds：训练失败配置（filter 50 后）；代码把 `FILTER_FAILURE_BASED_APPROACHES` 设为 50 以匹配唯一可用 surrogate（与论文 filter 30 的偏差）。

### 4.4 指标

- 失败数/100；每 10 seeds 均值 ± s.d.。
- 输入多样性：24 维配置 k-means coverage/entropy（silhouette 选 k + 固定 k=5 敏感性）。
- 输出多样性：车辆轨迹零填充后 k-means coverage/entropy。
- 统计：Mann–Whitney U + Vargha–Delaney A12（每 seed 失败数，n=10）。

### 4.5 复现协议

- 官方代码 branch `ts`，Python 3.8，gym 0.21，SB3 1.0，torch 1.8.1 CPU。
- 10 seeds × 10 episodes；单进程 100 episodes 会卡住，拆批。
- 官方 JSON 日志 → `scripts/analyze_official_parking.py`。

---

## 5. 实验设置（约 1,000 字）

### 5.1 研究问题

- **RQ1（有效性）**：sampling / HC / GA 在 Parking 上各找到多少失败？
- **RQ2（种子策略）**：failure seeds vs random seeds 的差异？
- **RQ3（多样性）**：失败配置与轨迹是否更多样？
- **RQ4（50% 对照）**：Parking 单案例是否支持论文的 50%？若不一致，为什么？

### 5.2 案例与工件

- Parking / HighwayEnv；为什么不用 Humanoid/Driving。
- 预训练 agent + surrogate 的来源与版本。
- 24 维编码与 4 维分支不匹配的修复。

### 5.3 实验矩阵

| 方法 | 种子 | 代理模型 | 预算 |
|---|---|---|---|
| random | — | 否 | — |
| sampling | — | 是（1000 候选） | 3s |
| hc_saliency_rnd | 随机 | 是 | 3s |
| hc_saliency_failure | 训练失败 | 是 | 3s |
| ga_saliency_rnd | 随机 | 是 | 3s |
| ga_saliency_failure | 训练失败 | 是 | 3s |

### 5.4 可复现性

- 固定 seeds 0–9；官方日志保留；分析脚本独立于 Python 3.6 环境。
- 工程 blocker 11 条（见第 6 章/附录）。

---

## 6. 结果（约 2,000 字 + 图表）

### 6.1 RQ1：失败数

表：

| 方法 | 失败 / 100 | 均值 ± s.d. |
|---|---:|---:|
| random | 4 | 0.40 ± 0.52 |
| sampling | 18 | 1.80 ± 1.48 |
| hc_saliency_rnd | 1 | 0.10 ± 0.32 |
| hc_saliency_failure | 20 | 2.00 ± 0.94 |
| ga_saliency_rnd | 5 | 0.50 ± 0.53 |
| ga_saliency_failure | 16 | 1.60 ± 1.07 |

叙述：sampling 强；failure seeds 关键；HC+failure 略高但不显著；GA+failure 低于 sampling。

### 6.2 RQ2：种子策略

- HC：1 → 20（+19）；GA：5 → 16（+11）。
- random seeds 下 Indago 远不如 sampling（HC 0.06×、GA 0.28×）。
- 解释：Parking 的训练失败配置提供有效先验；没有 failure seeds，saliency 搜索容易在代理模型的高预测区域打转，但真实失败不多。

### 6.3 RQ3：多样性

- silhouette k=2 的粗指标 + 固定 k=5 敏感性。
- HC+failure：输入 coverage/entropy 1.00/0.89；输出 0.60/0.67。
- sampling：0.20/0.00；0.40/0.22。
- GA+failure：0.20/0.00；0.20/0.00。
- 叙述：HC 的失败更多样；GA 的失败集中在少数区域；sampling 数量多但集中。

### 6.4 RQ4：与论文 50% 对照

表：

| 方法 | 论文 Parking | 本复现 | 比值 |
|---|---:|---:|---:|
| random | 1 | 4 | 4.0× |
| sampling | 13 | 18 | 1.0× |
| hcsal+fail | 13 | 20 | 1.11× vs sampling |
| gasal+fail | 27 | 16 | 0.89× vs sampling |

叙述：

- 论文 50% 是跨三案例总体；Parking 表本身是 13 vs 13（持平），本复现 1.11× 与之一致。
- GA 的 27 未复现；可能原因：filter 50 vs 30、GA 种群修复、工件版本、种子数、预算。
- 不应为了对齐 50% 调参；偏差本身是复现结果。

### 6.5 统计检验

| 对比 | 均值差 | p | A12 |
|---|---:|---:|---:|
| random vs sampling | −1.40 | 0.034 | 0.77 |
| hc_rnd vs sampling | −1.70 | 0.005 | 0.83 |
| hc_fail vs sampling | +0.20 | 0.875 | 0.475 |
| ga_rnd vs sampling | −1.30 | 0.052 | 0.75 |
| ga_fail vs sampling | −0.20 | 0.726 | 0.55 |

### 6.6 工程 blocker（可作为一节或附录）

11 条：Docker、gym 0.21、MuJoCo stub、24 vs 4 维编码、日志字段、`mutate_hot` 签名、GA 种群断言、100 episodes 卡住、Dropbox 失效、filter-30 缺失、磁盘。

---

## 7. 讨论（约 1,000 字）

- 为什么 sampling 强：1000 候选 + 24 维低维空间；代理模型 top-1 已经能覆盖失败区域。
- 为什么 failure seeds 关键：训练失败提供“真实失败”的先验；random seeds 让 saliency 在代理模型高预测但非真实失败的区域搜索。
- 为什么 HC 比 GA 多样：HC 每次局部移动，保留种子多样性；GA 的精英/交叉会收敛到少数高适应度个体。
- 为什么 GA 没复现 27：filter 50 vs 30；GA 种群从 132 failures 截到 50 的修复可能改变多样性；种子数/预算差异。
- 对论文 50% 的解释：跨案例总体 vs 单案例；Parking 本身持平；不要把总体结论套到单案例。
- 对实践的启示：sampling 是必须的强基线；failure seeds 要先检查；多样性要单独报告。

---

## 8. 威胁与局限（约 600 字）

- **构念**：失败定义（未停入车位）；不同定义改变失败率。
- **内部**：filter 50 复用、GA 修复、10 seeds、3s 预算；未做完整 10 trials。
- **外部**：仅 Parking；不能外推到 Humanoid/Driving/其他 DRL。
- **结论**：失败样本少（4–20），聚类 k 选择敏感；固定 k=5 只是敏感性，不是唯一答案；Mann–Whitney n=10 功效有限。
- **可复现**：官方工件/代码版本不一致；11 条 blocker；日志保留。

---

## 9. 结论与未来工作（约 400 字）

- 官方 Parking 链路可跑通；failure seeds 是关键；HC+failure 20 vs sampling 18（1.11×，不显著），不是 50%。
- HC+failure 的失败更多样；GA 的 27 未复现。
- 未来：真正的 filter-30 surrogate；20×10 seeds；Humanoid/Driving；失败可解性；把工程 blocker 变成自动化补丁。

---

## 10. 图表清单

| 编号 | 内容 | 来源 |
|---|---|---|
| 图 1 | Indago 流程图 | 自绘 |
| 图 2 | Parking 配置/编码示意 | 自绘/论文 Figure 1 |
| 图 3 | 6 种方法失败数 | `results/official_parking/figures/failures.png` |
| 图 4 | 多样性（k=5） | `results/official_parking/figures/diversity_k5.png` |
| 表 1 | 工件与设置 | 文档 |
| 表 2 | 失败数/均值±s.d. | `summary.json` |
| 表 3 | 与论文 Parking 对照 | 文档 |
| 表 4 | 统计检验 | `summary.json` |
| 表 5 | 工程 blocker | `official-repro.md` |

---

## 11. 参考文献（建议）

1. Biagiola & Tonella. Testing of DRL Agents with Surrogate Models. TOSEM 2024.
2. Uesato et al. Rigorous Agent Evaluation. ICLR 2019.
3. Raffin et al. Stable-Baselines3. JMLR 2021.
4. Schulman et al. PPO. arXiv 2017.
5. Mnih et al. DQN. Nature 2015.
6. HighwayEnv / Parking.
7. MuJoCo / Gym.
8. Captum / saliency.
9. Mann–Whitney U / Vargha–Delaney.
10. 复现研究/实验软件工程相关文献（按需补）。

---

## 12. 写作顺序

1. 先写方法 + 实验设置（事实固定）。
2. 结果表/图先定稿（以 `summary.json` 为准）。
3. 讨论对照论文 RQ1–RQ4。
4. 引言/摘要最后写。
5. 全文检查：所有数字可追溯；不出现 CartPole 结果；不声称 50% 已复现。
