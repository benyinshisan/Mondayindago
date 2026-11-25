# 可迁移性分析：Indago × 杀戮尖塔 2 × AlphaDefect

> 目的：回答“CartPole 上的 Indago 复现，对游戏型 DRL 智能体有什么意义？”
>
> 定位：这是**分析 + 设计**，不是已完成的 STS2 实验。论文/答辩中必须明确这一点，避免把“计划”写成“结果”。

---

## 1. 两个参照系

### 1.1 我们的 STS2 项目（课程项目，未发表）

来自本地 `slay-the-spire-myself` 项目的已冻结结果：

- 环境：*Slay the Spire 2* `v0.113.1` / `Sts2Sim.Core v0.113.1.1`，Ironclad，Ascension 10。
- 约束：严格 human-fair `--no-peek`。
- 智能体：`EntitySetActorCritic`，**1,072,258** 参数；Pre-LN Set Transformer + PMA + candidate-to-inventory cross-attention。
- 训练：单卡 25–28 分钟/seed，6,000 episodes；~5.3–5.6×10^5 在线战略决策。
- 评测：锁定 `THESIS-EVAL-A10`；**0/600 A10 胜**；平均 **29.98 ± 1.10** 层；**79.8%** 进 Act 2+；**16.0%** 进 Act 3+。
- 最好的人类公平 A10 胜：1/120（`dev_a10_120`）与 1/600（锁定集）。

> 这些数字说明：智能体“能走很远”，但“赢不了”。这正是测试要解释的失败结构，而不是单一胜率。

### 1.2 AlphaDefect（arXiv 2611.31076）

- 作者：Qiyue Chen, Taian Yu, Junpei Komiyama, Haobo Huang。
- 每个角色一个 PPO 网络，覆盖战斗内外所有决策。
- A10、未见过的测试种子：**62–77%** greedy 胜率，**68–80%** 带 test-time search。
- 训练量：**1.3–6.7 billion decisions per character**；Ironclad 约 **1.37B** decisions。
- 人类玩家上传的对局：同难度 **11–20%** 胜率。
- 关键消融：去掉 entity identity，**一局都赢不了**；去掉 computed consequences，胜率降 **8.3 个百分点**。

> AlphaDefect 代表“训练时扩展”的路线：用海量算力把策略练强。Indago 代表“测试时搜索”的路线：在固定策略上找失败配置。两者不是替代关系，而是互补。

---

## 2. 五堵墙：为什么不能直接搬 CartPole 代码

| # | 挑战 | CartPole | STS2 | 对 Indago 的影响 |
|---|---|---|---|---|
| 1 | 部分可观测 | 完全可观测 | 抽牌顺序、未来奖励、敌人意图隐藏 | “配置”不再是完整的初始状态；同一 seed 的隐藏信息会影响结果 |
| 2 | 配置表示 | 4 维连续 | seed + 卡组 + 遗物 + 路线 + 商店/事件选择，离散组合 | 需要结构化编码（集合/序列/图），不能直接用 MLP |
| 3 | 失败稀疏性 | 11.3% | A10 胜率 0–1.7%（课程项目）/ 62–77%（AlphaDefect） | 课程项目的失败极稀疏；类别权重、regressor、分层采样都更重要 |
| 4 | 仿真成本 | 200 步，毫秒级 | ~50 层、数百决策、C#/Python 桥、分钟级 | 真实执行预算更紧；代理模型的“排序 + top-k”收益更大 |
| 5 | 非平稳性 | 固定最终策略 | 训练中策略持续变化；课程/阶段 | 训练失败与最终失败的分布漂移更严重（论文 RQ4 的极端版） |

---

## 3. 可迁移性矩阵

| Indago 组件 | 能否直接用 | 在 STS2 上需要什么 | 备注 |
|---|---|---|---|
| 训练失败标签 $(e_i,c_i)$ | ✅ 可用 | 从 run 日志提取失败/层数；按训练阶段过滤 | 课程项目的“早期随机策略”段要过滤 |
| 失败定义 | ⚠️ 需重定义 | 多阈值：未过 Act 1 / 未到 30 层 / 未过 A10 Boss | 单一“胜/负”太稀疏 |
| 代理模型 | ⚠️ 需改 | 集合/序列编码（卡组、遗物、路线）；类别权重；可选 regressor | AlphaDefect 的 entity encoder 可借鉴 |
| 随机变异 | ❌ 不适用 | 离散替换/插入/删除（卡牌、遗物、路线节点） | 要保证合法性（卡组大小、稀有度、路线连通） |
| saliency 变异 | ⚠️ 需改 | 离散 token 归因、遮挡、梯度近似；或直接对 embedding 做扰动 | 连续梯度在离散配置上没有定义 |
| HC | ✅ 框架可用 | 在 seed 空间做局部搜索；邻域 = 邻近 seed / 小幅卡组扰动 | 需要“相似性”定义 |
| GA | ✅ 框架可用 | 卡组/遗物/路线的单点或块交叉；合法性修复 | 交叉可能产生不可玩卡组 |
| 预算 | ⚠️ 需重定义 | 按真实 run 数/仿真分钟计；代理模型评估几乎免费 | 代理模型收益更大 |
| 多样性 | ✅ 可用 | 卡组/路线/层数轨迹聚类；coverage/entropy | 需要定义“行为表示” |

---

## 4. 一个可执行的 STS2 测试设计

### 4.1 先控制变量

固定策略（例如 `EntitySet-Curriculum-PPO s29`），只改变：

- **run seed**：影响抽牌、奖励、敌人意图、地图；
- **初始卡组/遗物**（可选）：固定一组“标准开局”，或小幅扰动；
- **路线策略参数**（可选）：先固定，避免把策略差异混入配置差异。

> 第一轮只变 seed，是最干净的“环境配置”测试；卡组/遗物扰动是第二轮。

### 4.2 失败定义（多阈值）

- $F_1$：未过 Act 1（层数 < 17）；
- $F_2$：未到 30 层；
- $F_3$：未过 A10 Boss（层数 < 48/49）；
- $F_4$：未获胜（层数 < 50）。

多阈值可以同时研究“早期崩盘”和“后期瓶颈”，避免单一胜率过于稀疏。

### 4.3 代理模型

- 输入：
  - run-level：角色、Ascension、seed 的派生特征、初始卡组/遗物；
  - 早期序列：前 N 个决策的卡牌/路线/商店选择（可选）。
- 输出：$P(F_k)$，每个阈值一个头，或按阈值训练多个分类器。
- 训练：从历史 run 日志（成功/失败）构建数据集；类别权重；按训练阶段过滤。
- 评价：precision/recall/AUC；**按层数分层**报告，避免只看总 AUC。

### 4.4 搜索

- **seed 空间**：HC。邻域 = 在 seed 的二进制/整数表示上翻转若干位；或用一个 learned seed embedding 的邻近采样。代理模型评估几乎免费，可评估数千个候选，只执行 top-k。
- **卡组/遗物空间**：离散 GA。变异 = 替换一张卡/一个遗物；交叉 = 交换卡组子集；合法性修复（卡组大小、稀有度、角色限制）。
- **代理模型排序 + top-k 执行**：这是与 CartPole 最大的不同；真实 run 太贵，不能每个候选都执行。

### 4.5 评价

- 失败数 / 失败率（按阈值）；
- 层数分布（mean、median、quantile）；
- 多样性：卡组/路线/层数轨迹聚类，coverage/entropy；
- 成本：代理模型评估数、真实 run 数、总仿真分钟；
- 与 baseline 对比：random seed、训练失败 replay、AlphaDefect 式 test-time search（如果可用）。

---

## 5. 可选的 pilot（如果时间允许）

**目标**：不跑完整搜索，只验证“STS2 日志能否训练出有用的失败预测器”。

- 数据：课程项目已有的 A10 评测日志（`THESIS-EVAL` / `dev_a10_120`）。
- 特征：角色、Ascension、初始卡组/遗物、前 N 步选择、地图路线。
- 标签：层数 < 30 / 未过 Act 2 / 未获胜。
- 模型：LightGBM 或小型 MLP；类别权重；按 seed 分组交叉验证（避免泄漏）。
- 评价：precision/recall/AUC；与“只猜多数类”的 baseline 比较。
- 产出：一张“STS2 失败预测器”小表；作为论文的“可行性证据”，不声称完整 Indago。

**风险**：日志特征不足、标签泄漏、样本量小；如果 AUC 接近 0.5，也是一种有价值的负结果（说明 run-level 特征不够，需要早期决策序列）。

---

## 6. 论文中怎么写

建议放在讨论章的一节，标题：

> **Towards Game Agents: What Transfers from CartPole to Slay the Spire 2?**

结构：

1. 动机：STS2 的失败结构（0/600 A10、29.98 层）与 AlphaDefect 的规模（1.37B decisions）。
2. 五堵墙（表）。
3. 可迁移性矩阵（表）。
4. 一个可执行的测试设计（图/列表）。
5. 边界：没有完成 STS2 实验；这是分析/设计，pilot 只验证可行性。

**不要写**：

- “我们把 Indago 应用到了 STS2 并取得了提升”（没有这回事）。
- “CartPole 的结论可以直接推广到 STS2”（外部效度不成立）。
- “AlphaDefect 不需要测试”（它同样需要失败分析；test-time search 也说明测试时计算有用）。

---

## 7. 参考文献

```bibtex
@article{biagiola2024testing,
  title   = {Testing of Deep Reinforcement Learning Agents with Surrogate Models},
  author  = {Biagiola, Matteo and Tonella, Paolo},
  journal = {ACM Transactions on Software Engineering and Methodology},
  volume  = {33},
  number  = {3},
  pages   = {1--34},
  year    = {2024},
  doi     = {10.1145/3631970}
}

@misc{chen2026alphadefect,
  title         = {AlphaDefect: Expert-Level AI for Slay the Spire 2},
  author        = {Chen, Qiyue and Yu, Taian and Komiyama, Junpei and Huang, Haobo},
  year          = {2026},
  eprint        = {2611.31076},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.31076}
}
```

> STS2 课程项目本身不是正式发表物；在论文中如需引用，注明 “course project, unpublished” 或放在致谢/附录，不要伪装成外部文献。
