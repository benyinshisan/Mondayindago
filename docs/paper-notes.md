# 论文精读：Testing of Deep Reinforcement Learning Agents with Surrogate Models

> Matteo Biagiola, Paolo Tonella. *ACM Transactions on Software Engineering and Methodology (TOSEM)*, 33(3), Article 73, March 2024. DOI: [10.1145/3631970](https://doi.org/10.1145/3631970). arXiv: [2305.12751](https://arxiv.org/abs/2305.12751).
>
> 本文件是课程答辩与论文写作的“事实底稿”：所有数字均来自论文正文、表 1–6 或官方复现包 README；二手推断会明确标注。

---

## 1. 一句话概括

Indago 把 DRL **训练过程中**产生的“环境配置—成功/失败”记录当作免费监督数据，训练一个**失败预测器（代理模型）**；测试时用该预测器作为适应度函数，配合**显著性引导的变异**和**爬山/遗传搜索**，只在最可能失败的环境配置上执行昂贵的智能体仿真，从而以更低成本找到更多、更多样的失败场景。

---

## 2. 问题与动机

### 2.1 为什么 DRL 测试困难

- DRL 智能体在训练中会与环境交互成千上万次；训练通常对环 境配置做随机化（domain randomization），以提高泛化。
- 训练过程中智能体会在某些配置下失败、某些配置下成功，这些记录天然带有标签。
- 测试时若继续**随机生成**环境配置：
  1. 失败很稀疏，随机采样很难命中；
  2. 每次执行都要跑仿真器，代价高；
  3. 找到的失败往往集中在少数“容易失败”的区域，多样性差。
- 已有工作（Uesato et al.）的 sampling 方法：随机生成大量配置，用分类器挑预测失败概率最高的一个。它比纯随机好，但仍是在**从零随机采样**，没有利用局部结构。

### 2.2 核心直觉

> 训练早期“较弱版本”的智能体失败过的环境配置，可能仍然是最终智能体的薄弱区域；对这些配置做**局部变异**，比从零随机生成更容易触发失败。

注意：训练失败并不是直接回放（RQ4 证明直接回放训练失败通常无效），而是作为**搜索起点/种子**，再由代理模型引导变异。

---

## 3. 方法

### 3.1 输入与符号

- 环境配置 $e \in E$：一个低维向量，例如 Parking 的 24 维、Humanoid 的 47 维、Driving 的 24 维。
- 训练交互数据 $D = \{(e_1,c_1),\dots,(e_N,c_N)\}$，$c_i \in \{0,1\}$ 表示该 episode 是否失败。
- 代理模型 $f: E \to [0,1]$，输出失败概率。
- 目标：$\hat e = \arg\max_e f(e)$，然后只在 $\hat e$ 上执行真实智能体，确认是否失败。

### 3.2 代理模型

**分类器版本（主）**

- 多层感知机（MLP）+ softmax，最小化交叉熵。
- 类别不平衡：训练早期失败多、后期失败少；用类别权重
  $$
  W = \frac{N}{|C|\cdot \mathrm{hist}(Y)}
  $$
  给少数类（失败）更高权重。
- 结构：1–4 个隐藏层，每层 32 个单元 + BatchNorm + ReLU + Dropout(0.5)；单层时不加 Dropout。
- 训练进度过滤：丢弃最前面 $p\%$ 的训练数据（$p \in \{5,10,20,\dots,80\}$），因为最初的数据来自近似随机策略，标签噪声大。
- 选择准则：**precision 优先**，同时要求 recall ≥ 10%（避免完全不召回失败）。
- 论文报告的最佳分类器：
  | 环境 | 隐藏层 | 过滤 | Precision | Recall |
  |---|---|---|---|---|
  | Parking | 4 | 50% | 24% | 17% |
  | Humanoid | 1 | 10% | 62% | 48% |
  | Driving | 4 | 30% | 25% | 12% |

**回归器版本（RQ4 备选）**

- 当失败样本太少、分类器学不动时，用连续“接近失败程度”作为标签训练回归器。
- Parking：episode 长度（越长越接近失败）；Humanoid：腹部坐标到边界的最近距离；Driving：最大横向误差。
- 连续值归一化到 $[0,1]$，0 表示失败；搜索目标改为**最小化**预测值。
- 用 Label Distribution Smoothing (LDS) 处理不平衡。

### 3.3 失败搜索

#### 爬山法（Algorithm 1）

1. 初始解 $e$：随机生成，或从训练失败配置 $e_f$ 中取一个。
2. 重复直到预算耗尽：
   - 生成 $NS$ 个邻居（每次变异一个参数，保证合法）；
   - 用 $f$ 评估所有邻居；
   - 移动到预测失败概率最高的邻居（保留历史最优）。
3. 返回历史最优 $\hat e$。

#### 遗传算法（Algorithm 2）

1. 初始种群：随机生成，或用训练失败配置填充。
2. 重复直到预算耗尽：
   - 精英保留（top 5%）；
   - 锦标赛选择父母；
   - 以交叉率 $cr$ 做单点交叉；
   - 对子代做变异；
   - 每若干代用随机个体/训练失败个体替换最差个体，避免停滞。
3. 返回种群中适应度最高的个体。

#### 两种变异策略

- **随机变异**：等概率选一个参数，在合法范围内随机取值（或按方向取）。
- **显著性变异（saliency）**：对代理模型求输入梯度
  $$
  \nabla_e f(e) = \left(\frac{\partial f}{\partial e_1},\dots,\frac{\partial f}{\partial e_d}\right)
  $$
  选 $|\partial f/\partial e_i|$ 最大的参数，按梯度符号决定增大还是减小；只在这个参数上变异。直觉：把搜索集中在对失败预测影响最大的维度上。

#### 种子策略

- `rnd`：随机初始解/种群。
- `fail`：用训练失败配置作为种子；对失败种子先过滤掉最前面 30% 的训练进度，避免早期随机失败。
- 论文的 8 种 Indago 设置 = {HC, GA} × {rnd, fail} × {random, saliency}。

### 3.4 与基线的区别

| 方法 | 是否用代理模型 | 是否利用训练失败 | 是否局部搜索 |
|---|---|---|---|
| random | 否 | 否 | 否 |
| sampling (Uesato et al.) | 是 | 否（从零随机采样） | 否 |
| Indago | 是 | 是（作为种子） | 是（HC/GA + saliency） |

---

## 4. 实验设计

### 4.1 三个案例

| 环境 | 仿真器 | 配置内容 | 状态/动作 | 失败判定 |
|---|---|---|---|---|
| Parking | HighwayEnv | 目标车道、车头朝向、停放车辆集合、自车位置（24 维编码） | 运动学状态 / 连续控制 | 未能在时限内停入目标车位 |
| Humanoid | MuJoCo | 关节初始位置 (24) + 速度 (23) | 376 维 / 17 维连续 | 腹部高度越界（摔倒） |
| Driving | DonkeyCar (Unity) | 赛道命令序列（12 组 command-value） | 160×120 RGB / 转向+油门 | 冲出赛道 |

### 4.2 训练数据规模（Table 1）

| 环境 | 算法 | 训练步数 | episode 数 | 过滤后失败数 |
|---|---|---|---|---|
| Parking | HER + TQC | 200k | 8789 | 206 |
| Humanoid | TQC | 1500k | 6965 | 270 |
| Driving | SAC | 1000k | 11274 | 194 |

RQ4 使用更简单的训练环境（更少失败）：Parking 80k/3159/17，Humanoid 300k/1141/318，Driving 500k/1445/13。

### 4.3 对比方法

- random：随机生成配置。
- sampling：随机生成 $T=1000$ 个候选，用分类器选预测失败概率最高的一个；每个待测配置都重复此过程。
- Indago 8 种设置（见上）。

### 4.4 预算与重复

- 每个环境配置的搜索预算 $B$：Parking/Humanoid 5 秒，Driving 30 秒。
- 每种方法生成 $T=100$ 个配置。
- Humanoid/Driving 非确定性：每个配置执行 10 次，失败概率 > 0.5 记为失败。
- 每种方法重复 10 次（不同随机种子）。
- 总计约 210k 次仿真。

### 4.5 指标

- **失败数**：$T$ 个配置中触发失败的个数。
- **输入多样性**：对所有方法找到的失败配置做 k-means 聚类（silhouette 选 $k$，新 $k$ 需比当前 silhouette 高至少 20%），再算：
  - coverage：方法覆盖的簇数 / $k$；
  - entropy：失败在簇上的分布熵 / $\log_2 k$。
- **输出多样性**：对失败配置诱导的轨迹（Parking/Driving 车辆轨迹，Humanoid 高度轨迹）做同样聚类与指标。
- **统计检验**：Mann–Whitney U，效应量 Vargha–Delaney $\hat A_{12}$。

---

## 5. 主要结果（Table 2）

| 环境 | random | sampling | 最好的 Indago 设置 | 失败数 |
|---|---|---|---|---|
| Parking | 1 | 13 | gasal+fail | 27 |
| Humanoid | 1 | 1 | hcsal+rnd / hcsal+fail | 4 / 3 |
| Driving | 1 | 5 | gasal+fail | 42 |

- **RQ1**：Indago 在所有案例上都能生成失败；平均失败数 3–24，sampling 平均 6。
- **RQ2**：`hcsal+fail` 综合最好：相比 sampling，失败数多约 50%，输入多样性高约 78%，输出多样性高约 74%（论文摘要与 RQ2 结论）。但注意 Table 2 中 Parking 的 `hcsal+fail` 与 sampling 失败数同为 13；优势主要体现在多样性与 Humanoid/Driving。
- **RQ3**：
  - saliency 变异几乎总是优于随机变异（大效应量）；
  - failure seeds 在 21/60 个比较中显著更好，随机种子从不显著更好；
  - 爬山法生成的失败**更多样**（平均输入多样性高 60%、输出多样性高 80%）；遗传算法更容易找到**更多**失败（如 Driving 42 个）。
- **RQ4**（失败种子失效时）：
  - 直接回放训练失败 ≈ random（Parking/Humanoid），Driving 略好；
  - 使用 regressor 的 Indago 仍能显著多于回放：Parking 3 vs 1，Humanoid 12 vs 1，Driving 10 vs 2。
- **可解性分析**：把找到的失败配置重新加入训练，智能体可以学会解决其中大部分，说明这些失败是“可修复的”而非不可能任务。
- **定性分析**：失败配置诱导的轨迹多样；Gini purity 分析显示失败分布在不同的行为簇中。

---

## 6. 贡献

1. **方法**：用训练交互数据训练代理模型，并以显著性引导的搜索最大化失败预测。
2. **工具**：Indago，开源，含三个训练好的 DRL 智能体与测试基础设施。
3. **实证**：三个复杂案例、10 种方法、约 210k 次仿真；失败数、输入/输出多样性、统计检验；并提出聚类多样性度量。
4. **分析**：失败种子有效性、分类器 vs 回归器、离散 vs 连续配置、失败可解性、定性轨迹分析。

---

## 7. 局限与威胁（论文自述 + 我们的补充）

### 论文自述

- **内部效度**：比较的公平性（预算、种子、过滤器选择）；不同方法的超参数未完全对齐。
- **外部效度**：只有三个案例，不能代表所有 DRL 任务；仿真器与真实世界仍有差距。
- **结论效度**：随机性、统计检验假设、聚类 $k$ 选择。
- **可复现性**：开源复现包，但依赖旧版 MuJoCo、Unity 模拟器，环境配置成本高。

### 我们的补充

- 分类器 precision 很低（Parking 24%、Driving 25%），说明代理模型只是“有噪声的方向”，不是可靠判定器；搜索的价值在于方向而非精确预测。
- 失败定义依赖任务（超时、摔倒、出界），不同定义会改变失败率与多样性。
- 训练失败与测试失败之间存在分布漂移：训练时的弱策略失败不一定代表最终策略的薄弱点（RQ4 的核心）。
- 搜索预算以墙钟时间计，硬件/实现不同会改变公平性；用“代理模型评估次数”更可复现。
- 多样性指标对聚类算法、$k$ 选择、轨迹长度敏感；论文用 silhouette + 20% 规则缓解，但仍非唯一答案。

---

## 8. 对我们复现的启示

1. **必须保留的训练信号**：配置、成功/失败标签、训练进度（用于过滤早期数据）。
2. **代理模型不需要很大**：低维输入、少量数据，MLP 足够；关键是类别权重与过滤。
3. **搜索算子要合法**：配置空间有约束（角度范围、赛道闭合等），变异/交叉后必须校验。
4. **比较要公平**：同一预算、同一测试配置集、同一失败判定；随机性要重复多次。
5. **多样性比失败数更难复现**：需要保存失败配置与轨迹，聚类流程要固定。
6. **官方复现包**：`matteobiagiola/drl-testing-experiments`，含 Parking/Humanoid/Donkey 的训练、分类器、实验、分析代码；依赖 Python 3.6、MuJoCo 2.0、Unity DonkeySim，直接跑通成本高。

---

## 9. 关键术语对照

| 英文 | 中文 | 备注 |
|---|---|---|
| surrogate model | 代理模型 | 这里是失败分类器/回归器 |
| environment configuration | 环境配置 | 搜索空间中的一个点 |
| failure seed | 失败种子 | 训练中失败过的配置 |
| saliency | 显著性 | 输入梯度，指示最敏感参数 |
| hill climbing | 爬山法 | 局部搜索 |
| genetic algorithm | 遗传算法 | 种群搜索 |
| coverage / entropy | 覆盖度 / 熵 | 多样性指标 |
| held-out test set | 留出测试集 | 不参与训练 |
| class imbalance | 类别不平衡 | 失败远少于成功 |

---

## 10. 可直接引用的句子（写作素材）

- “The classifier is used at testing time as a surrogate model for the DRL agent execution in the environment, predicting the extent to which a given environment configuration induces a failure of the DRL agent under test.”
- “Indago executes the DRL agent under test only on the most promising environment configurations, i.e., those with the highest failure predictions, hence saving computation time while maximizing failure exposures.”
- “The failures experienced during training by weaker versions of the DRL agent under test are representative of critical environment configurations of the DRL agent at the end of training.”
- “Failure search does not require perfect guidance toward optimal inputs, it just needs a direction where the search should be directed.”

---

## 11. 参考

- 论文 PDF：`papers/2305.12751.pdf`
- 官方复现包：<https://github.com/matteobiagiola/drl-testing-experiments>
- 论文中的工具/数据链接：[7]（复现包）、[37] HighwayEnv、[61] DonkeyCar、[62] MuJoCo。
