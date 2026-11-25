# Indago Lite：面向 DRL 智能体的代理模型测试

> 周一「人工智能应用」课程 · 第二次答辩 + 课程论文
>
> 目标论文：**Testing of Deep Reinforcement Learning Agents with Surrogate Models**（Biagiola & Tonella, TOSEM 2024）
>
> 本仓库不是论文官方复现包的镜像，而是一个**可运行、可解释、可扩展的轻量复现**：在 CartPole 上完整实现 Indago 的“训练失败 → 失败代理模型 → 显著性引导搜索 → 真实执行”闭环，并补一组代理模型保真度与搜索收益的分析。

---

## 1. 现在有什么

| 模块 | 内容 | 状态 |
|---|---|---|
| 论文精读 | 方法、算法、实验设计、RQ1–RQ4、局限 | ✅ `docs/paper-notes.md` |
| 复现方案 | 为什么选 CartPole、保真度矩阵、实验矩阵、风险 | ✅ `docs/reproduction-plan.md` |
| 实验代码 | 可配置 CartPole、PPO、代理模型、HC/GA、sampling、多样性 | ✅ `src/indago_lite/` |
| 主实验 | 10 种方法 × 5 trials × 30 配置 | ✅ `results/cartpole/` |
| 图表 | 失败数、多样性、预测校准、失败地图、轨迹 | ✅ `results/cartpole/figures/` |
| 第二次 pre 主题 | 三个方案 + 推荐（结合 STS2 / AlphaDefect） | ✅ `docs/second-pre-topic.md` |
| 第二次 pre 大纲 | 14 页逐页内容 + 12 分钟讲稿 | ✅ `docs/second-pre-outline.md` |
| 可迁移性 | Indago × STS2 × AlphaDefect 的矩阵与测试设计 | ✅ `docs/transferability.md` |
| 项目计划 | 关键路径、日程、风险、答辩检查 | ✅ `docs/plan.md` |
| 可复现性 | 环境、命令、耗时、产物、已知差异 | ✅ `docs/reproducibility.md` |
| 课程论文 | 大纲、方法、实验、结果、讨论 | 🚧 `docs/paper-outline.md` |

---

## 2. 一分钟结果（预印版）

**设置**：PPO 50k 步；训练分布较窄，测试分布更宽（初始速度 ±1.2），最终智能体在 600 个测试配置上的失败率为 **11.3%**；代理模型在 336 个留出样本上 **precision 82.0% / recall 44.0% / AUC 0.791**；每种方法生成 30 个配置，重复 5 次。

| 方法 | 失败数（均值 ± s.d.） | 输入熵 | 输出熵 |
|---|---|---|---|
| random | 2.4 ± 1.1 | 0.38 | 0.38 |
| sampling | 30.0 ± 0.0 | 0.32 | 0.54 |
| hc_random_rnd | 30.0 ± 0.0 | 0.98 | 0.00 |
| hc_random_fail | 30.0 ± 0.0 | 0.98 | 0.11 |
| hc_saliency_rnd | 14.4 ± 2.9 | 0.98 | 0.93 |
| hc_saliency_fail | 18.4 ± 2.4 | 0.98 | 0.86 |
| ga_*（4 种） | 30.0 ± 0.0 | 0.00–0.41 | 0.81–0.95 |

**三个值得讲的发现**：

1. **天花板效应**：CartPole 的失败区域是初始速度平面上的“角落”，sampling、GA 和 HC-random 都能把失败数打满 30/30；方法差异从“数量”转向“多样性”和“成本”。
2. **数量 vs 多样性**：HC-random 找到满额失败，但输出熵为 0（几乎都是同一种早期倒杆）；HC-saliency 只找到 14–18 个失败，却覆盖了更丰富的行为（输出熵 0.86–0.93）。
3. **显著性变异不是万能**：在 4 维、单调的失败地形上，saliency 的局部移动比随机变异更慢，失败数反而更少；这与论文“saliency 几乎总是更好”的结论形成有条件的对照，值得在论文中讨论。

**预算敏感性**（50/100/200/400/800 evals，6 种代表方法，5 trials）：

- 50 evals 时 sampling 已经找到 **24.2/30**，HC-random 22.6，HC-saliency 16.8；GA 因失败种子初始化直接 **30/30**。
- 100 evals 时 HC-random 追上（29.4/30）；HC-saliency 始终在 **19–21** 左右平台，不饱和，但输出熵保持 **0.84–0.99**。
- 这说明：**低预算看 sampling，高预算看 HC；要多样性选 saliency，要数量选 GA/sampling。**
- 图：`results/cartpole/figures/budget_sweep.png`；表：`results/cartpole/budget_sweep.csv`。

> 这些是**方法级复现**的初步结果，不是论文数值复刻。详细差异见 `docs/reproduction-plan.md` 第 7 节。

---

## 3. 快速开始

```bash
# 安装（Python 3.11+，uv 会创建 .venv）
uv sync --extra dev

# 单元测试
uv run pytest -q

# 快速冒烟：约 1 分钟
uv run python -m indago_lite.cli run \
  --config experiments/configs/cartpole_smoke.yaml \
  --out /tmp/indago_smoke --force

# 主实验（已产出结果；重跑约 15–25 分钟，CPU）
uv run python -m indago_lite.cli run \
  --config experiments/configs/cartpole.yaml \
  --out results/cartpole --force

# 只用缓存重画图
uv run python -m indago_lite.cli plot --out results/cartpole
```

产物：

```
results/cartpole/
  cache/                 智能体、checkpoints、数据集、代理模型
  raw/trials.json        每次 trial 的配置、失败、轨迹、预测
  summary.json/.csv      聚合指标
  figures/*.png          论文/答辩图
```

---

## 4. 仓库地图

| 路径 | 说明 |
|---|---|
| `papers/2305.12751.pdf` | 目标论文 PDF |
| `docs/paper-notes.md` | 论文精读（方法、实验、结果、局限） |
| `docs/reproduction-plan.md` | 复现方案、保真度矩阵、实验矩阵 |
| `docs/second-pre-outline.md` | 第二次 pre 的逐页大纲与讲稿 |
| `docs/second-pre-topic.md` | 三个候选主题与推荐（结合 STS2 / AlphaDefect） |
| `docs/paper-outline.md` | 课程论文结构、图表清单、写作顺序 |
| `src/indago_lite/env.py` | 可配置 CartPole、配置空间、执行工具 |
| `src/indago_lite/agent.py` | PPO 训练、checkpoint、训练进度数据 |
| `src/indago_lite/surrogate.py` | 失败分类器、类别权重、saliency |
| `src/indago_lite/search.py` | random / sampling / HC / GA |
| `src/indago_lite/diversity.py` | k-means coverage / entropy |
| `src/indago_lite/experiment.py` | 端到端编排与聚合 |
| `src/indago_lite/plots.py` | 论文图 |
| `experiments/configs/` | 主实验与冒烟配置 |
| `tests/` | 15 个单元测试 |

---

## 5. 复现边界（必须知道）

- **领域**：CartPole，不是论文的 Parking / Humanoid / Driving。
- **配置**：4 维初始状态，不是 24–47 维的复杂环境配置。
- **训练数据**：用中间 checkpoint 在测试分布上的评估近似“训练 episode 日志”，不是真实训练轨迹。
- **分布偏移**：测试域比训练域宽；这是为了在 CartPole 上制造“非平凡但可复现”的失败。
- **预算**：用代理模型评估次数（800/配置）代替墙钟时间，保证跨机器可复现。
- **规模**：T=30、5 trials；论文是 T=100、10 trials。

因此，本仓库支持的是**机制性结论**（代理模型引导是否有效、组件如何取舍），而不是论文数值的逐项复刻。论文与答辩中会明确写出这一点。

---

## 6. 下一步

1. 完成第二次 pre 幻灯片与讲稿（`docs/second-pre-outline.md`）。
2. 补一轮 budget sweep（50/100/200/400/800 evals），把“数量 vs 成本”曲线做出来。
3. 写课程论文：方法、实验、结果、讨论、威胁。
4. 可选：用 STS2 / AlphaDefect 做“可迁移性”一节（见 `docs/second-pre-topic.md`）。

---

## 7. 引用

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
```

官方复现包：<https://github.com/matteobiagiola/drl-testing-experiments>
