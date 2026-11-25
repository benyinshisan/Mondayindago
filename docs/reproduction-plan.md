# 复现方案：Indago on CartPole

> **已作废（2026-11-17 换题）**：本文档描述的是早期 CartPole 探索，**不是**正式复现，也不作为报告/论文基准。正式复现见 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md)。
>
> 目标：在课程算力与时间约束下，对 Biagiola & Tonella (TOSEM 2024) 的 Indago 方法做**方法级复现**，并补一组原论文没有的“代理模型保真度—搜索收益”分析，为第二次答辩与课程论文提供可运行证据。
>
> 说明：本仓库从零搭建，第一次 pre 的既有材料不在本仓库内；本方案可独立成立，也可以与第一次 pre 的幻灯片合并。

---

## 1. 为什么不是“原样复现三个案例”

官方复现包依赖：

- Python 3.6 + `stable-baselines3==1.0` + `gym==0.21`；
- MuJoCo 2.0（Humanoid，需要旧许可证与 `mujoco-py`）；
- Unity DonkeyCar 模拟器（Driving，需要图形环境/二进制）；
- Parking 需要 HighwayEnv 1.4 与预训练 HER 模型（官方提供 Dropbox 权重）。

在课程截止时间前，完整跑通三个案例的风险很高：旧依赖与 Python 3.12/CUDA 不兼容，MuJoCo 许可证与 Unity 渲染都可能阻塞。相比之下：

- CartPole 是 Gym/Gymnasium 自带的经典控制任务，**秒级 episode**；
- 状态/动作空间小，训练与搜索可在单机 CPU 完成；
- 初始状态可配置，天然对应论文的“环境配置”；
- 失败判定明确（在 200 步内杆倒/车出界）；
- 可以完整实现论文的代理模型、显著性变异、HC/GA、random/sampling 基线、输入/输出多样性。

因此选择 CartPole 作为**受控试验台（controlled testbed）**，重点验证方法的**机制与相对趋势**，而不是复刻论文的具体数值。

---

## 2. 复现保真度矩阵

| 论文要素 | 原论文 | 本复现 | 保真度 |
|---|---|---|---|
| 任务领域 | Parking / Humanoid / Driving | CartPole | 低（换领域） |
| 环境配置 | 24/47/24 维 | 4 维初始状态 | 低（更简单） |
| 训练数据 | 真实训练 episode 日志 | 中间 checkpoints 在测试分布上的评估 | 中（近似） |
| 失败标签 | episode 失败 | episode < 200 步 | 高 |
| 代理模型 | MLP + 类别权重 + 进度过滤 | 同左（PyTorch） | 高 |
| 显著性变异 | Captum Saliency | 手写输入梯度 | 高 |
| 搜索 | HC / GA × rnd/fail × random/saliency | 同左 | 高 |
| 预算 | 墙钟 5s/30s | 代理模型评估次数 800 | 中（更可复现） |
| 重复 | T=100，10 次 | T=30，5 次（可扩展到 100/10） | 中 |
| 多样性 | k-means + coverage/entropy | 同左 | 高 |
| 统计检验 | Mann–Whitney U + $\hat A_{12}$ | 描述统计 + 配对差值（可补检验） | 中 |

**结论**：这是一个“方法机制复现 + 小规模实证”，不是“论文数值复刻”。论文中会明确写出这一区分，避免审稿式质疑。

---

## 3. 研究问题（课程论文版）

- **RQ1（有效性）**：在 CartPole 上，Indago 式代理模型引导搜索能否比 random / sampling 找到更多失败配置？
- **RQ2（组件消融）**：显著性变异、失败种子、HC vs GA 各自贡献多少？
- **RQ3（代理模型）**：代理模型的 precision/recall/AUC 与搜索收益有什么关系？低 precision 是否仍然是“有用方向”？
- **RQ4（多样性）**：找到的失败在输入配置与输出轨迹上是否更多样？

这些 RQ 与原论文的 RQ1–RQ4 对应但有调整：原论文 RQ4 研究“失败种子失效”，我们在 CartPole 上保留 fail/rnd 对比；由于时间和失败样本限制，不单独构造“简化训练环境”的 RQ4 设置。

---

## 4. 实验设置

### 4.1 智能体

- 算法：PPO（Stable-Baselines3 2.x）。
- 训练：50,000 步，`n_steps=256`, `batch_size=64`, `lr=3e-4`, `gamma=0.99`。
- 训练分布（domain randomization）：
  - $x \in [-0.2, 0.2]$
  - $\dot x \in [-0.2, 0.2]$
  - $\theta \in [-0.08, 0.08]$ rad
  - $\dot\theta \in [-0.2, 0.2]$
- 测试分布（更宽的运行域，形成分布偏移）：
  - $x \in [-1.0, 1.0]$
  - $\dot x \in [-1.2, 1.2]$
  - $\theta \in [-0.15, 0.15]$ rad（小于 12° 终止阈值）
  - $\dot\theta \in [-1.2, 1.2]$
- 最终智能体在测试分布上的随机失败率约 **11%**（600 个配置的校准结果）。

> 为什么要分布偏移？如果训练与测试同分布且智能体收敛，CartPole 上几乎不会失败，无法比较搜索方法。更宽的初始速度提供了一个“仍有失败、但非平凡”的测试域；这对应论文中“训练随机化 vs 测试配置”的分布差异，也在论文的 threats to validity 中讨论。

### 4.2 训练交互数据（代理模型的监督信号）

- 每 2,500 步保存一个 checkpoint，共 20 个。
- 每个 checkpoint 在测试分布上评估 120 个随机配置，记录 `(config, failure, training_progress)`。
- 最终智能体额外评估 600 个配置，作为“真实测试集”，只用于评估搜索，不参与代理模型训练。
- 过滤最前面 30% 的训练进度（与论文一致），得到约 1,680 条样本，其中失败约 830 条（约 49%）。
- 代理模型在 60/20/20 的 train/val/test 划分上训练与评估；测试集不参与早停。

### 4.3 代理模型

- 输入：4 维配置，按测试空间归一化到 $[-1,1]$。
- 结构：1–3 个隐藏层 × 32 单元 + BatchNorm + ReLU + Dropout(0.5)。
- 损失：带类别权重的交叉熵，权重按 $N/(2\cdot\mathrm{hist})$。
- 早停：验证损失，patience=30，最多 400 epoch。
- 选择：验证集 precision 优先，要求 recall ≥ 10%；每个配置 5 个随机种子。
- 当前最佳：3 层，测试集 precision **82.0%**、recall **44.0%**、AUC **0.791**。

### 4.4 搜索方法

10 种方法，与论文 Table 2 对齐：

| 名称 | 代理模型 | 种子 | 变异 |
|---|---|---|---|
| random | 否 | — | — |
| sampling | 是（1000 候选） | — | — |
| hc_random_rnd | 是 | 随机 | 随机 |
| hc_random_fail | 是 | 训练失败 | 随机 |
| hc_saliency_rnd | 是 | 随机 | 显著性 |
| hc_saliency_fail | 是 | 训练失败 | 显著性 |
| ga_random_rnd | 是 | 随机 | 随机 |
| ga_random_fail | 是 | 训练失败 | 随机 |
| ga_saliency_rnd | 是 | 随机 | 显著性 |
| ga_saliency_fail | 是 | 训练失败 | 显著性 |

搜索参数：

- 每个方法生成 $T=30$ 个配置，重复 5 次（不同种子）。
- HC：邻域 50，最多 800 次代理模型评估/配置。
- GA：种群 50，交叉率 0.75，精英 5%，最多 800 次评估/配置。
- Sampling：每次 1000 个随机候选，选预测失败概率最高的一个。
- 所有配置在最终智能体上执行一次（CartPole 确定性），失败即 episode < 200 步。

### 4.5 指标

- **失败数**：30 个配置中失败的个数（均值 ± 标准差，5 次重复）。
- **失败率**：失败数 / 30。
- **输入多样性**：失败配置（归一化后）全局 k-means，silhouette 选 $k$（新 $k$ 需提升 20%），计算 coverage 与归一化 entropy。
- **输出多样性**：失败轨迹（cart position + pole angle，零填充）做同样聚类与指标。
- **代理模型保真度**：precision / recall / F1 / AUC（留出测试集）。
- **搜索成本**：代理模型评估次数、真实 episode 数。

---

## 5. 假设

- **H1**：所有使用代理模型的方法（sampling、HC、GA）都比 random 找到更多失败。
- **H2**：显著性变异优于随机变异，尤其在高维/敏感参数明显的配置空间。
- **H3**：失败种子在 CartPole 上带来的提升有限（因为训练分布与测试分布存在偏移，早期失败配置不一定仍有效）；这与论文 RQ4 的发现一致。
- **H4**：HC 的失败更少但更多样；GA 能找到更多失败但多样性较低（与论文 RQ3 一致）。
- **H5**：代理模型 precision 高并不自动意味着搜索收益高；搜索算子的局部性与配置空间几何同样重要。

---

## 6. 执行步骤

```bash
# 0. 安装
uv sync

# 1. 训练智能体、收集训练进度数据、训练代理模型
uv run python -m indago_lite.cli prepare \
  --config experiments/configs/cartpole.yaml \
  --out results/cartpole

# 2. 运行 10 种方法 × 5 次重复 × 30 个配置
uv run python -m indago_lite.cli search \
  --config experiments/configs/cartpole.yaml \
  --out results/cartpole

# 3. 聚合与画图
uv run python -m indago_lite.cli analyze --out results/cartpole
uv run python -m indago_lite.cli plot --out results/cartpole

# 4. 快速冒烟（约 1 分钟）
uv run python -m indago_lite.cli run \
  --config experiments/configs/cartpole_smoke.yaml \
  --out /tmp/indago_smoke --force
```

产物：

```
results/cartpole/
  cache/                 # 智能体、checkpoints、数据集、代理模型
  raw/trials.json        # 每次 trial 的配置、失败、轨迹、预测
  summary.json           # 聚合指标
  summary.csv            # 表格
  figures/               # 论文/答辩图
```

---

## 7. 与原论文的差异（写作时必须说明）

1. **领域**：CartPole 代替 Parking/Humanoid/Driving；配置维度 4 vs 24–47。
2. **训练数据**：用中间 checkpoint 在测试分布上的评估近似“训练 episode 日志”；不是实际训练轨迹。
3. **分布偏移**：测试域比训练域宽；原论文训练/测试配置同分布（但仍有失败）。
4. **预算**：代理模型评估次数代替墙钟时间；避免硬件差异。
5. **规模**：T=30、5 次重复；原论文 T=100、10 次。可在时间允许时扩展。
6. **统计**：当前以描述统计与配对差值为主；论文可补 Mann–Whitney U 与 $\hat A_{12}$。
7. **RQ4**：未单独构造“简化训练环境 + regressor”的设置；仅比较 fail/rnd 种子。

这些差异不影响对“代理模型引导是否有效”的机制性判断，但会限制对外部效度的声称。

---

## 8. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 失败太少，方法之间无差异 | 无法比较 | 已校准到 ~11% 失败率；可调宽 `eval` 速度边界 |
| 失败太多，所有方法饱和 | 天花板效应 | 可收窄 `eval` 或提高训练步数 |
| 代理模型 precision 过低 | 搜索无方向 | 增加训练数据/checkpoint 数；调层数、过滤比例 |
| 搜索太慢 | 赶不上答辩 | 已用 800 次评估/配置；可降到 400 |
| 多样性聚类不稳定 | 结论不稳 | 固定随机种子、10 次聚类平均；报告 $k$ |
| 分布偏移被质疑 | 外部效度 | 在论文/PPT 中明确说明，定位为“压力测试域” |

---

## 9. 时间安排（以周一答辩为终点）

| 时间 | 任务 |
|---|---|
| 周四 | 跑通主实验；生成 failure/diversity 图；写结果页 |
| 周五 | 完成第二次 pre 幻灯片与讲稿；补消融/案例图 |
| 周六 | 完成论文初稿（方法、实验、结果、讨论） |
| 周日 | 全文润色、图表统一、参考文献、排练 |
| 周一 | 答辩；根据反馈修论文 |

---

## 10. 参考

- 论文：`papers/2305.12751.pdf`；精读笔记：`docs/paper-notes.md`
- 官方复现包：<https://github.com/matteobiagiola/drl-testing-experiments>
- 代码：`src/indago_lite/`
- 配置：`experiments/configs/cartpole.yaml`
