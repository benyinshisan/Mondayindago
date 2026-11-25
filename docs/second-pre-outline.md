# 第二次 pre 逐页大纲（换题后）

> 主题：**官方 Indago Parking 复现：sampling vs 代理模型搜索**
>
> 时长：10–12 分钟；数字以 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md) 为准。

---

## Slide 1 — 封面（0:00）

**标题**：官方 Indago Parking 复现
**副标题**：预训练 agent + 已训 surrogate 下的 sampling vs 搜索
**底部**：周一人工智能应用 · 第二次 pre · 姓名 / 日期

**讲稿**：
> 换题后，我们的目标不是再讲一遍论文，而是按官方 README 在一个案例上完整跑一遍。我们选了 Parking，用官方预训练 agent 和 surrogate，比较 sampling 与 Indago 搜索，并如实报告结果和踩过的坑。

---

## Slide 2 — 换题后的要求与结论（1:00）

**标题**：要求很具体：一个案例、预训练工件、sampling vs Indago

**要点**：
- 2026-11-17 换题到 Indago；μPRL CartPole pipeline 作废
- 一个 case study：Parking / Humanoid / Driving 三选一
- ① 预训练 agent + 已训 surrogate
- ② sampling vs Indago 搜索
- ③ 失败数 + 失败多样性（clustering）
- ④ 对照论文“Indago 多约 50% 失败”
- 产出：对比表 + 跑不通的地方

**讲稿**：
> 老师给的要求非常明确：不要自己搭一个新 pipeline，而是用官方 README 和官方工件，在一个案例上完整跑一遍。我们最后选了 Parking，因为它不需要 MuJoCo 和 Unity。下面先给结论：链路跑通了，结果表和工程坑都会给出来。

---

## Slide 3 — Indago 方法回顾（2:00）

**标题**：训练失败 → 代理模型 → saliency 搜索 → 真实执行

**要点**：
- 训练时记录 $(e_i,c_i)$：环境配置 + 成功/失败
- 训练分类器 $f(e)$ 预测失败
- 测试时 $f$ 作为适应度，HC/GA + saliency 变异
- 只在最可能失败的配置上执行真实 agent

**公式**：
$$
\hat e=\arg\max_e f(e)
$$

**讲稿**：
> Indago 的核心是：训练过程中已经有很多失败，这些是免费的标签。用它们训练一个失败分类器；测试时用分类器当适应度，爬山或遗传算法搜索，显著性变异只改对预测影响最大的参数。最后只把搜到的配置交给真实环境执行。

---

## Slide 4 — 为什么选 Parking（3:00）

**标题**：三个案例里，只有 Parking 能在课程机器上完整跑通

**表格**：
| 案例 | 仿真器 | 课程机器可行性 |
|---|---|---|
| Parking | HighwayEnv | ✅ 纯 Python/pygame，CPU 可跑 |
| Humanoid | MuJoCo 2.0 | ❌ 旧许可证 + mujoco-py |
| Driving | Unity DonkeyCar | ❌ 需要 Unity 二进制/图形环境 |

**讲稿**：
> 官方三个案例里，Humanoid 需要 MuJoCo 2.0 的旧许可证，Driving 需要 Unity 模拟器；在课程机器上都不稳。Parking 只需要 Python + HighwayEnv，而且官方提供了预训练 agent 和 surrogate，所以它是唯一能按时完整跑通的案例。

---

## Slide 5 — 官方工件与设置（4:00）

**标题**：预训练 HER agent + 24 维 AVF 分类器

**要点**：
- agent：`best_model.zip`，HER + TQC，Parking 200k steps
- surrogate：`best-avf-mlp-50-0.0-4.pkl`
  - 24 维输入（20 维 parked-vehicle one-hot + 4 维参数）
  - 4 层 ×32，filter 50%，oversample 0.0
- 训练日志：5099 条；filter 50% 后 132 个失败
- 来源：官方 Switch Drive 包（README 的 Dropbox 链接已失效）

**讲稿**：
> 工件是官方 Switch Drive 包里的 Parking 目录：预训练 HER agent 和 24 维 AVF 分类器。注意分类器输入是 24 维，不是 4 维；这一点很关键，因为官方最新分支把编码改成了 4 维，和预训练权重不兼容。我们后面会讲这个坑。

---

## Slide 6 — 实验协议（5:00）

**标题**：100 个配置 × 4 种方法 × 3 秒预算

**表格**：
| 方法 | 参数 | 说明 |
|---|---|---|
| random | `--avf-test-policy random` | 纯随机 |
| sampling | `nn`，1000 候选，budget 3s | 代理模型选 top-1 |
| Indago-HC | `hc_saliency_rnd`，budget 3s | 爬山 + saliency |
| Indago-GA | `ga_saliency_rnd`，budget 3s | GA + saliency |

**要点**：
- 每个方法 100 个配置：10 seeds × 10 episodes
- 失败：未成功停入目标车位
- 多样性：k-means coverage/entropy（输入 24 维 + 输出轨迹）

**讲稿**：
> 每个方法跑 100 个配置，对应论文的 T=100。我们用 10 个 seed，每个 10 个 episode；因为单进程 100 episodes 会卡住，拆开更稳。预算统一 3 秒，和 README 的 Parking 示例一致。失败判定就是没停进车位；多样性用 k-means 的 coverage/entropy。

---

## Slide 7 — 结果 1：失败数（6:00）

**标题**：sampling 18，HC+failure 20，GA+failure 16

**表**：

| 方法 | 失败 / 100 | 均值 ± s.d. |
|---|---:|---:|
| random | 4 | 0.40 ± 0.52 |
| sampling | 18 | 1.80 ± 1.48 |
| hc_saliency_rnd | 1 | 0.10 ± 0.32 |
| **hc_saliency_failure** | **20** | **2.00 ± 0.94** |
| ga_saliency_rnd | 5 | 0.50 ± 0.53 |
| ga_saliency_failure | 16 | 1.60 ± 1.07 |

**图**：`results/official_parking/figures/failures.png`

**讲稿**：
> 这是核心结果。random 4，sampling 18，HC+failure 20，GA+failure 16。两个最重要的点：第一，failure seeds 是决定性的，HC 从 1 到 20，GA 从 5 到 16；第二，HC+failure 只比 sampling 多 11%，不是 50%。统计上 p=0.875，没有显著差异。

---

## Slide 8 — 结果 2：多样性（7:00）

**标题**：HC+failure 的失败更多样；GA/sampling 更集中

**表（固定 k=5）**：

| 方法 | 输入 cov / ent | 输出 cov / ent |
|---|---:|---:|
| sampling | 0.20 / 0.00 | 0.40 / 0.22 |
| hc_saliency_failure | **1.00 / 0.89** | **0.60 / 0.67** |
| ga_saliency_failure | 0.20 / 0.00 | 0.20 / 0.00 |
| random | 0.60 / 0.65 | 0.60 / 0.65 |

**图**：`results/official_parking/figures/diversity_k5.png`

**讲稿**：
> 失败数会骗人：sampling 的 18 个失败只落在 1 个输入簇（entropy 0），HC+failure 的 20 个失败覆盖了全部 5 个簇，entropy 0.89；输出轨迹上 HC 也是 0.60/0.67，sampling 只有 0.40/0.22。GA+failure 的失败高度集中（0.20/0.00）。这与论文“HC 更多样、GA 更容易重复”的方向一致。

---

## Slide 9 — 对照论文“50%”（8:00）

**标题**：Parking 单案例不支持“多 50%”，但与论文 Parking 表的“持平”一致

**表**：

| 方法 | 论文 Parking | 本复现 |
|---|---:|---:|
| sampling | 13 | 18 |
| hcsal+fail | 13 | 20（1.11×） |
| gasal+fail | 27 | 16（0.89×） |
| random | 1 | 4 |

**要点**：
- 论文 50% 是跨三个案例的总体结论；Parking 表本身是 13 vs 13（持平）
- 本复现 HC 1.11×，与 Parking 持平方向一致
- GA 的 27 未复现：filter 50 vs 30、GA 种群修复、工件版本/种子/预算
- **不为了对齐数字调参**

**讲稿**：
> 这是最容易被问的点。论文说 Indago 多 50%，但那是三个案例的总体结论；论文自己的 Parking 表里，hcsal+fail 和 sampling 都是 13，是持平。我们复现出 20 vs 18，1.11 倍，和 Parking 的持平方向一致。GA 的 27 我们没复现出来，只有 16；这是最明显的偏差，我们在论文里会分析 filter 和 GA 修复的影响。

---

## Slide 10 — 工程坑（9:00）

**标题**：跑通官方复现，比跑算法难

**6 条 blocker**：
1. Docker 权限/磁盘不可用 → 本地 Python 3.8
2. gym 0.21 非法元数据 → pip<24.1 + setuptools 58
3. MuJoCo 缺失 → 只跑 Parking；Humanoid 导入用 stub
4. 官方 `ts` 分支 4 维编码 ≠ 24 维预训练 surrogate → 恢复旧版 Parking 文件
5. 旧日志缺字段 / `mutate_hot` 签名不匹配 / GA failure 种群断言 → 3 个小补丁
6. 单进程 100 episodes 卡住 → 10 seeds × 10 episodes

**讲稿**：
> 这些坑本身就是复现研究的产出。最典型的是第 4 条：官方最新分支把 Parking 编码从 24 维改成 4 维，但预训练 surrogate 还是 24 维，直接加载会 shape mismatch。我们恢复到旧版 Parking 文件才跑通。第 5 条里，GA failure 还有个断言 bug：初始种群 132 个 failures，但代码要求正好 50；我们把种群截到 50。第 6 条是单进程 100 episodes 会卡在某个 episode，拆成 10×10 就稳定。

---

## Slide 11 — 局限与下一步（10:30）

**标题**：这是单案例基线，不是论文总体结论的复刻

**局限**：
- 只跑 Parking；未跑 Humanoid/Driving
- failure-based 设置复用 filter-50 surrogate（论文用 filter 30）
- 100 配置、10 seeds；未做完整 10 trials × 100
- 失败样本少（4–20），聚类 k 选择敏感；固定 k=5 只是敏感性
- 官方 agent/surrogate 是 2021–2024 工件，代码分支不完全匹配

**下一步**：
- 重训/补真正的 filter-30 surrogate，复核 GA 的 27
- 加 seeds/trials，做更稳的统计检验
- 失败配置定性分析（哪些参数导致失败）
- 可选：Humanoid（如果 MuJoCo 能搭）

**讲稿**：
> 我们的结论边界很清楚：这是 Parking 单案例、10 seeds 的基线。它不能替代论文三个案例的总体结论，但足以回答“官方工件能不能跑通、sampling 和搜索在 Parking 上表现如何”。下一步是补真正的 filter-30 surrogate 和更多 seeds，确认 GA 的 27 是不是只是方差。

---

## Slide 12 — Q&A / 论文计划（11:30）

**标题**：论文计划与 Q&A

**论文结构**：
1. 引言：换题后的要求与复现研究定位
2. 背景：Indago、DRL 测试、sampling
3. 方法：官方 Parking 复现协议
4. 实验：100 配置 × 4 方法 × 多样性
5. 结果：失败数/多样性/50% 对照
6. 工程坑与可复现性
7. 威胁与局限；结论

**贡献**：
- 官方 Parking 的可复现基线
- 完整工程 blocker 清单
- 对“50%”的单案例检验与边界讨论

**Q&A 预案**：见 [second-pre-topic.md](/home/cgzzzz/.t3/projects/indago/docs/second-pre-topic.md) 第 9 节。

**讲稿**：
> 论文会围绕这次 Parking 复现写：不是提出新算法，而是可复现基线 + 工程坑 + 对 50% 结论的单案例检验。谢谢，欢迎提问。
