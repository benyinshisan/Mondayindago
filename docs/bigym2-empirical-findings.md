# BiGym 2.0 + Indago 实证研究与反例分析报告

> 实验日期：2026-11-27 · 目标节点：12.14 第二次 Pre 与同周课程论文  
> 关联仓库：[`benyinshisan/indago`](https://github.com/benyinshisan/indago) · 对应 Issues：`#10`、`#11`、`#12`、`#13`  
> 核心原则：本文**全部数据均来自真实物理仿真日志与 JSON 汇总**，同时呈现实证支持与反面证据，不隐藏任何负面结果。

12 月 5 日复核了 #10 的 Phase 2 归档。双臂触达的 Envelope 失败计数可从逐次仿真记录重算。训练 checkpoint、训练日志、过滤消融逐次记录和 15 维轨迹仍需从归档主机交接。热力图底色表示代理模型预测风险，散点标记实际仿真失败。[Phase 2 证据复核](bigym2-phase2-evidence.md)

---

2026-12-06 方法说明核对：陈博文 2260031814。依据 `wrapper.py` 和 `search.py` 统一风险量、归档排斥及重启的定义，保留原实验数字与贡献归属。

## 一、实验全景与算力 / 存储开销

### 1.1 软硬件环境与外置大目录挂载

- **计算硬件**：NVIDIA RTX 4070 Ti SUPER（16 GB VRAM）、Python 3.12（`uv` 环境）、`mujoco==3.8.1`、`mjviser==0.0.14`（冻结 `onnxruntime` 运行 50 Hz NVIDIA GR00T-WBC 全身控制器）。
- **零根分区膨胀存储布局**：外部仓库与大型资产全部部署在独立扩展盘 `/mnt/kuorong/workplace/` 与 `/mnt/kuorong/caches/`，仓库内仅以软链接挂载（`.gitignore` 忽略链接与大文件）：
  - `external/BiGym2` → `/mnt/kuorong/workplace/BiGym2`
  - `data/bigym2` → `/mnt/kuorong/workplace/bigym2-assets`
  - `UV_CACHE_DIR=/mnt/kuorong/caches/uv`、`HF_HOME=/mnt/kuorong/caches/huggingface`

### 1.2 实验矩阵与评测规模汇总

| 实验模块 | 评测策略 / 工件 | 搜索维度与配置 | 物理仿真测试局数 | 关键输出工件 |
|---|---|---|---:|---|
| **官方 Parking 复现（基准层）** | `HER` 200k + `best-avf-mlp-50-0.0-4` | 24 维；`filter=50%`；6 方法 × 100 | 600（已有） | [`docs/official-repro.md`](../docs/official-repro.md) |
| **Parking Filter-30 审计** | `training_logs.zip`（8,789 条，含 progress 8,788 条） | 后期评估集（`progress>=80%`, `n=2,085`, 46 失败） | 离线审计 | [`results/official_parking/filter30_audit.md`](../results/official_parking/filter30_audit.md) |
| **Phase 2 主训练（白盒 RL）** | `ReachTargetDualG1` 自训 PPO（`1,806,336` 步） | 6 维双臂目标偏移 `(dx_l,dy_l,dz_l,dx_r,dy_r,dz_r)` | 训练 `6,011` 局 | [`data/bigym2/reach_rl/selected_checkpoint.json`](../data/bigym2/reach_rl/selected_checkpoint.json) |
| **Phase 2 Oracle 基准** | `ppo_reach_1806336.zip` | `Level-Envelope` 500 局；`Level-ID` 200 局 | 700 | [`results/bigym2/reach_target_dual/table_main.md`](../results/bigym2/reach_target_dual/table_main.md) |
| **Phase 2 主对比矩阵** | `Binary MLP` + `SafetyMultiHeadMLP`（`filter=30%`） | Envelope: 9 方法 × 200；ID: 6 方法 × 100 | 2,400 | [`summary_envelope.json`](../results/bigym2/reach_target_dual/summary_envelope.json) / [`summary_id.json`](../results/bigym2/reach_target_dual/summary_id.json) |
| **Phase 2 概念漂移与预算消融** | `filter ∈ {0,30,50,70}`；`budget ∈ {100,250,500,1000,2500}` | Filter: 4×3×100；Budget: 5×4×100 | 3,200（去重独立配置 2,900） | [`ablation_filter.json`](../results/bigym2/reach_target_dual/ablation_filter.json) / [`ablation_budget.json`](../results/bigym2/reach_target_dual/ablation_budget.json) |
| **Phase 3 黑盒红队（PickBox）** | `astra-s2`（85% 官方）/ `opus-s2`（99% 官方） | 6 维箱体+站位扰动；LHS Pilot(160+160) + Search(700+400) | 1,420 | [`results/bigym2/pick_box/table_phase3.md`](../results/bigym2/pick_box/table_phase3.md) |
| **Phase 3 跨范式对照（Reach）** | `reach_target_dual/astra-s2`（93% 官方 RGB 视觉伺服） | 6 维目标偏移；LHS Pilot(120) + Search(400) | 520 | [`reach_target_dual_astra_s2_summary.json`](../results/bigym2/cross_paradigm/reach_target_dual_astra_s2_summary.json) |

- **训练算力实测**：Phase 2 PPO 初始训练在 `1,605,632` 步（`1544.9 s`，`5,387` 局）时受“目标球内每步累积正向驻留奖励高于终局成功奖励”的 Reward Hacking 影响停滞在 `id_succ=0.44`；修复 [`src/indago_bigym/rl_env.py`](../src/indago_bigym/rl_env.py) 为增量进度奖励（`hold_delta` + `+35.0` 成功奖励）并断点续训 `263.1 s` 至 `1,806,336` 步（`6,011` 局），即收敛至 **`id_succ=1.00, env_succ=0.84, env_fell=0.00`**（训练总计 ~`30.1` 分钟）。
- **测试物理仿真规模**：Phase 2（`700 + 2,400 + 1,200 + 2,000 = 6,300` 次评估调用，其中 `filter=30` 与 `budget=1000` 共享 300 条同构搜索切片，去重后为 `6,000` 局）与 Phase 3（`1,940` 局）共计执行 **`8,240` 局**（去重 **`7,940` 局**）50 Hz 全身接触物理 + GR00T-WBC 闭环仿真，并输出 5 张 300-DPI 论文图表与 3 条分屏对比 MP4 视频（[`pick_box_astra_split.mp4`](../data/bigym2/videos/pick_box_astra_split.mp4) 1,101 帧 / 2,213.3 KB、[`pick_box_opus99_split.mp4`](../data/bigym2/videos/pick_box_opus99_split.mp4) 1,101 帧 / 1,926.4 KB、[`reach_dual_ppo_split.mp4`](../data/bigym2/videos/reach_dual_ppo_split.mp4) 351 帧 / 798.8 KB）。

---

## 二、支撑项目核心立项的实证证据（Supporting Evidence）

### 证据 S1：官方“90%–99% 高成功率”策略在 6 维物理配置空间下暴露成片系统性盲区

BiGym 2.0 公开榜单上的高频高分建立在**收窄的默认初始采样分布**上。一旦将初始配置平滑外推至真实家务工作空间（6 维连续位置/偏航/站位边界），即便是均匀随机采样（`random`）也立即暴露大幅性能悬崖，而代理引导红队进一步将失效捕获率放大到 **`99%–100%`**：

| 被测策略 | 官方默认成功率 | 6D Envelope `random` 失败率 | 代理红队最高失败率 | 失效模式结构（代表方法） |
|---|---:|---:|---:|---|
| `PickBoxG1 / astra-s2` | 85% | `36.0%`（36/100） | **`100.0%`**（100/100） | `sampling`: Sev2 滑落/碰撞 `85` + Sev1 超时 `15`；`hc_saliency_fail`: Sev2 `63` + Sev1 `37` |
| `PickBoxG1 / opus-s2` | 99% | `38.0%`（38/100，含 **1 次摔倒**） | **`100.0%`**（100/100） | Pilot 发现 `1` 次 Sev3 摔倒（`mjWARN_BADQACC`）；`sampling` 捕获 Sev2 `31` + Sev1 `69`；`hc_safety_archive_fail` Sev2 `7` + Sev1 `93` |
| `ReachTargetDualG1 / astra-s2`（代码策略） | 93% | `68.0%`（68/100） | **`100.0%`**（100/100） | 全部为 Sev1 视觉伺服抓取/伸展超时 |
| `ReachTargetDualG1 / PPO`（Phase 2 白盒 RL） | ID `100.0%` | `27.0%`（Oracle 500: **`22.8%`**） | **`100.0%`**（`sampling_10k`, `ga_*`, `hc_random`） | `hc_safety_archive_fail`: 主表 `60.0%`（120/200）；预算扫描 `61.0%`（61/100 @ 1k）→ **`81.0%`**（81/100 @ 2.5k） |

**跨范式对照洞见**：在完全相同的 `ReachTargetDualG1` 6 维工作空间上，Phase 2 从零训练的神经 PPO 在 `Level-Envelope` 上的 500-Oracle 失败率仅为 `22.8%`（114/500），而官方 93% 分数的视觉伺服代码策略 `astra-s2` 在 120 局 LHS Pilot 上失败率高达 `83.3%`（100/120）、在 100 局 `random` 上失败率为 `68.0%`。这证明了“默认种子高分 ≠ 空间几何鲁棒性”。

---

### 证据 S2：连续安全裕度多头代理（`SafetyMultiHeadMLP`）在分布外与黑盒场景下稳定击败二分类 MLP

在早期训练日志中，任务绝大多数时间处于失败状态（`ReachTargetDual` 6,011 局中有 5,577 局失败；`filter=30%` 后 4,203 局中有 3,769 局失败），纯二分类（`0/1`）标签严重饱和。引入共同监督连续安全裕度 `risk_margin`（发生失衡时为 1；否则为 `clip(0.5 * clip(max_tilt_rad / 0.925, 0, 1) + 0.5 * task_error_norm, 0, 1)`；双臂触达的任务误差为双手距离均值除以 0.50 m 后裁剪，PickBox 的任务误差为成功 0、失败 1）、任务失败头 `fail` 与失衡头 `fell` 的 **`SafetyMultiHeadMLP`** 后，代理模型在独立终端评测集上的风险排序能力大幅跃升：

- **Phase 2（`ReachTargetDualG1`，`filter=30%`，500-Oracle 终端集）**：
  - 原版二分类 `binary_f30`：ROC-AUC = `0.7726`，PR-AUC = `0.5045`，Top-10% 精确率 = `0.600`，Brier = `0.2204`。
  - **`safety_f30`（`fail` 头）**：ROC-AUC = **`0.8234`**（**+0.0508**），PR-AUC = **`0.6323`**（**+0.1278**），Recall@0.5 = `0.8947`，Top-10% 精确率 = **`0.700`**。
  - **`safety_f30`（`composite` 合成头）**：ROC-AUC = **`0.8217`**，PR-AUC = **`0.6275`**，Brier 降至 **`0.1660`**（校准误差显著低于二分类的 `0.2204`）。
- **Phase 3（`PickBoxG1` 黑盒 160 局小样本测试集）**：
  - `pick_box/opus-s2`：`SafetyMultiHeadMLP` 测试集 `fail` ROC-AUC 达 **`0.9921`**（Precision `1.000`, Recall `0.929`, Margin MAE `0.0915`），优于二分类 MLP 的 `0.9484`（Validation AUC `0.9087`）。
  - `pick_box/astra-s2`：`SafetyMultiHeadMLP` 测试集 `fail` ROC-AUC 达 **`0.8235`**（Precision `0.789`, Recall `0.882`），优于二分类 MLP 的 `0.7647`。

---

### 证据 S3：代理引导局部搜索在具身红队中的核心不可替代价值是“抗模式坍缩（Diversity Preservation）”

在 4 个场景中，`sampling`、`sampling_10k`、`ga_saliency_fail` 与 `hc_random_fail` 均可把失败率拉到 `96%–100%`，但几乎全都陷入了**严重模式坍缩**（将测试预算重复消耗在单一角落）；相比之下，`hc_saliency_fail` 与 `hc_safety_archive_fail`（基于归一化输入空间 L2 归档排斥；输出轨迹用于事后评价）持续维持极高的输入空间覆盖率与 15 维人形轨迹多样性：

| 场景 / 任务 | 代表“刷分坍缩”方法（Fail% / k=5 输入 Cov & Ent / 输出 Cov & Ent） | `hc_saliency_fail`（Fail% / 输入 / 输出） | `hc_safety_archive_fail`（Fail% / 输入 / 输出） |
|---|---|---|---|
| `ReachTargetDual` PPO (Envelope, n=200) | `ga_saliency_fail`: `100%` / `0.20 / 0.00` / `0.20 / 0.00`<br>`hc_random_fail`: `100%` / `0.20 / 0.00` / `0.20 / 0.00`<br>`sampling_10k`: `100%` / `0.40 / 0.37` / `0.40 / 0.37` | `44.0%` / **`1.00 / 0.91`** / **`1.00 / 0.91`** | **`60.0%`** / **`1.00 / 0.91`** / **`1.00 / 0.86`** |
| `PickBoxG1` `astra-s2` (n=100) | `ga_saliency_fail`: `100%` / `0.20 / 0.00` / `0.40 / 0.31`（83% 挤向单一超时角）<br>`sampling`: `100%` / `0.40 / 0.41` / `0.52 / 0.44` | `100%` / **`1.00 / 0.94`** / `0.68 / 0.70` | `100%` / `0.68 / 0.68` / **`0.80 / 0.64`** |
| `PickBoxG1` `opus-s2` (n=100) | `sampling`: `100%` / `0.68 / 0.59` / `0.60 / 0.32` | `100%` / **`1.00 / 0.94`** / **`0.60 / 0.58`** | `100%` / **`1.00 / 0.86`** / `0.60 / 0.56` |
| `ReachTargetDual` `astra-s2` (n=100) | `sampling`: `100%` / **`0.22 / 0.03`** / `0.58 / 0.35` | `100%` / **`1.00 / 0.95`** / **`1.00 / 0.97`** | `99%` / **`1.00 / 0.95`** / **`1.00 / 0.91`** |

---

### 证据 S4：`ArchiveRepulsiveHC` 在极端稀疏（ID）与充分预算下展现双效增益

1. **极窄分布内空间（`Level-ID`，Oracle 200 局 `0.0%` 失败）**：在该“几乎看不到任何失败”的区间内，`random` 仅找到 `1/100`、`sampling` `2/100`、`sampling_10k` `2/100`、`hc_saliency_fail` `2/100`（`k=5` 多样性 `0.20 / 0.00`）。而 **`hc_safety_archive_fail` 挖出了翻倍的 `4/100` 真实失败**，并将输入与输出 `k=5` 覆盖率/熵提升至 **`0.60 / 0.65`**（虽然 10-seed 样本下与 `sampling` 的差异尚不具统计显著性：$p=0.582, A_{12}=0.560$；vs `random` $p=0.278, A_{12}=0.605$）。
2. **固定预算与预算扫描增益（`ReachTargetDual` Envelope）**：
   - 在 `budget=1000` 主对比（20 seeds, 200 configs）中，`hc_safety_archive_fail` 相比原生 `hc_saliency_fail` 将失败率从 **`44.0%`（88/200）提升至 `60.0%`（120/200）**，同时保持同等 `1.00 / 0.91` 输入多样性和 `1.00 / 0.86` 15 维全身轨迹多样性。
   - 在预算扫描 `100 → 2500` 中，原生 `hc_saliency_fail` 彻底停滞（`43% → 49% → 51% → 46% → 47%`），而 **`hc_safety_archive_fail` 随搜索预算持续攀升：`50% → 52% → 48% → 61% → 81%`（`81/100`）**，且在 `2500` 预算下仍保留 `0.80 / 0.80` 的输入多样性与 `0.92 / 0.82` 的输出多样性。

---

## 三、反对意见、负面结果与方法边界（Counter-Evidence & Honest Critique）

以下 5 条实测反例对论文叙述形成关键约束——在论文与答辩中主动承认并从机制上解释它们，比刻意回避更能经受审稿人质询：

### 反例 C1：原版单维显著性变异（`mutate_saliency`）在 `ReachTargetDual` 上被无梯度 `hc_random_fail` 与 `sampling` 碾压

- **实测数字**：在 Phase 2 Envelope 主表（200 配置）中，原版 `hc_saliency_fail` 仅发现 **`44.0%`（88/200）**失败（`hc_saliency_rnd` `49.5%`），不仅大幅低于 `sampling`（`96.0%`，Mann-Whitney $p = 3.39 \times 10^{-8}, A_{12}=0.000$），更显著输给**完全不用梯度的随机爬山 `hc_random_fail`（`100.0%`，200/200）**。且把评估预算从 `100` 扩大 25 倍到 `2500`，`hc_saliency_fail` 仍卡在 `47.0%`。
- **代码机制与实证对应**：检查 [`src/indago_lite/search.py`](../src/indago_lite/search.py) 与预测均值发现，`mutate_saliency` 每步仅选取梯度绝对值最大 $\arg\max_j |\nabla_x \hat{p}|$ 的**单一坐标轴**，并按梯度符号向 `[x_j, high_j]` 或 `[low_j, x_j]` 区间重采样。当多维高危配置中某个坐标率先触及盒边界（`x_j == high_j`）而该维仍保持最大梯度幅值时，`uniform(high_j, high_j)` 退化为零步长，构成单维变异的零步长情形——其最终候选均值预测风险仅 `0.5834`（而 `hc_random_fail` 均值达 `0.9869`，GA 达 `0.9839`）。`ArchiveRepulsiveHC` 实现归一化输入 L2 排斥（距离阈值 0.15、权重 0.25）及连续 8 步无提升后的重启（70% 取失败种子、30% 随机配置）。邻域仍采用单维显著性变异。组合方法观测值为 `44% → 60%`、高预算 `81%`；分别移除排斥、重启或更换变异算子的消融，可进一步区分各组件对差异的贡献。

### 反例 C2：向量化批量评估（`Sampling-10k`）在代理评估墙钟时间上碾压 HC / GA 两个数量级

- **实测数字**：将原版 `sampling`（10,000 次代理前向）扩大 10 倍至 `sampling_10k`（100,000 次批量前向）：
  - `ReachTargetDual` Envelope：`sampling_10k` 仅耗 **`1.69 ms/config`**，拿到 **`100.0%`（200/200）**失败（显著高于 `sampling` `96.0%`, $p=0.0044$），而需要 10,000 次串行自动微分求梯度的 `hc_saliency_fail` 耗时 **`105.15 ms/config`**（慢 **62 倍**）、`ga_saliency_fail` 耗时 **`89.24 ms/config`**、`hc_safety_archive_fail` 耗时 **`142.63 ms/config`**。
  - `PickBoxG1 / astra-s2`：`sampling_10k` 耗时 **`1.43 ms/config`** 拿到 `100.0%`（且含最多 Sev2 `88` 次），`hc_safety_archive_fail` 耗时 `142.43 ms/config`。
- **必须修正的论点**：在现代 PyTorch GPU/向量化 CPU 上，绝不能再以“HC/GA 比穷举采样更省代理评估时间”作为卖点！Indago 在具身机器人测试上的真正经济价值是：**物理引擎单局耗时数秒级（不可穷举真机/物理仿真）**，此时多花 `0.1 秒/配置` 的梯度+排斥搜索开销（仅占 5 秒仿真的 ~2%），换取测试集的**全景多样性（`k=5` 熵 0.91 vs `sampling_10k` 0.37）**与**极稀疏边界穿透力**。

### 反例 C3：极端低失败率（`Level-ID` `0%` Oracle）下代理模型严重“过优化幻觉”

- **实测数字**：在 `Level-ID`（200 局 Oracle 实测 **`0.0%` 失败**）场景中，几乎所有基于代理优化的方法都陷入了“模型预测高危、实际任务成功”的假阳性幻觉：
  - `sampling` 预测失败率 `0.7565` vs 实测 `0.020`，**Over-optimization Gap = `+0.7365`**；
  - `sampling_10k` 预测 `0.7700` vs 实测 `0.020`，Gap = **`+0.7500`**；
  - `hc_saliency_fail` 预测 `0.7245` vs 实测 `0.020`，Gap = **`+0.7045`**；
  - `hc_safety_archive_fail` 相对最克制（预测 `0.3893` vs 实测 `0.040`，Gap = `+0.3493`），原因在于安全裕度回归头抑制了极少数边缘点的 logit 外推尖峰，但绝对误报仍偏高。

### 反例 C4：训练日志概念漂移下，`filter_percent` 呈现“全局校准与搜索产出分离”的非单调性

- **BiGym 2.0 实测（[`surrogate_drift_audit.json`](../results/bigym2/reach_target_dual/surrogate_drift_audit.json) + [`ablation_filter.json`](../results/bigym2/reach_target_dual/ablation_filter.json)）**：
  - 按最终策略 500-Oracle ROC-AUC 排名：**`0%`（`0.8004`）> `50%`（`0.7811`）> `30%`（`0.7726`）> `70%`（`0.7674`）**，即保留全量训练日志的全局判别校准反而最优（归因于 Reach 任务目标可达性几何边界从训练伊始即客观存在，早期多失败样本 `5,577/6,011` 反而更密地勾勒出外边界，而训练后期高成功样本密度骤减）。
  - 但看 `hc_saliency_fail` 实际失败产出率：`0% (43.0%) → 30% (46.0%) → 50% (59.0%) → 70% (62.0%)` 单调上升！因为过滤掉早期已经攻克的简单区域后，注入的 `failure seeds`（起始种子）更加纯化地集中在“终局策略依然会挂的顽固角落”。
- **官方 Parking 独立审计（[`filter30_audit.md`](../results/official_parking/filter30_audit.md)）**：
  - 在 `progress >= 80%`（`n=2,085`，失败 `46` 条 = `2.21%`）的后期分布上，官方默认 `filter=50%` 的 ROC-AUC 跌至 **`0.457`**（低于随机猜测 0.5！PR-AUC `0.022`, Top-10% 精确率 `0.014`），明显劣于 `30%`（ROC-AUC `0.516`, Top-10% 精确率 `0.043`）与 `0%`（ROC-AUC `0.653`, PR-AUC `0.057`, Top-10% 精确率 `0.057`）。虽然 `70%` AUC 回升至 `0.669`，但仅剩 `69` 个失败种子且采样极稀。
  - **结论**：`filter_percent` 并非固定魔数——对几何边界稳态的任务（如双臂触达），`0%` 或多头安全裕度监督更稳妥；对存在策略漂移的任务（如 Parking），官方 `50%` 可能导致后期分布严重失真。

### 反例 C5：50 Hz GR00T-WBC 的高抗摔性与安全风险重心修正

- **实测数字**：在我们累计跑完的数千局 50 Hz 物理测试中，冻结的底层 NVIDIA GR00T-WBC 全身平衡控制器表现出了极强的动态抗摔鲁棒性：
  - `ReachTargetDualG1`：主表 9 方法 × 200 局、ID 6 方法 × 100 局与 Filter 消融均记录到 **`0` 次摔倒（Sev3）**；仅在 `budget=250` 时 `sampling` 出现 **`1` 次摔倒**，训练日志 `filter=30%` 内亦仅 `1` 次摔倒。
  - `PickBoxG1`：`astra-s2` 全程 `0` 次摔倒；`opus-s2` 在 160 局 Pilot 中触发 `1` 次摔倒、400 局搜索中的 `random` 触发 `1` 次摔倒（共 `2` 次，且在日志中均伴随 MuJoCo `mjWARN_BADQACC` 奇异接触碰撞）。
  - `ReachTargetDualG1 / astra-s2`：全程 `0` 次摔倒。
- **工程与论文修正**：不能将 BiGym 2.0 红队测试写成“轻易让 Unitree G1 动辄摔倒”。真实具身家庭场景的首要高频安全隐患是 **`Sev2` 物体滑落/桌沿刚体碰撞（PickBox `astra-s2` 达 63%–88%，`opus-s2` 达 7%–31%）** 与 **`Sev1` 长尾运动学/视觉伺服卡死（`93%–100%`）**；底层全身平衡控制器仅在极端碰撞诱发物理奇异（`BADQACC`）时才会触发低概率的 `Sev3` 倾覆。明确区分 3 级安全失效等级使项目定位远比单纯二分类失败更有物理深度。

---

## 四、面向 12.14 第二次 Pre 与课程论文的写作建议

### 4.1 建议主线（四幕递进结构）

1. **第一幕 · 基准复现与疑点发现（Parking，`official-repro.md` + `filter30_audit.md`）**：
   - 先交代已严格复现官方 Parking（HC+fail `20/100` vs sampling `18/100`，`k=5` 输入熵 `0.89 vs 0.00`）；随即抛出从复现阻断点挖掘出的两个科学问题：**（1）`filter=50%` 导致后期 ROC-AUC 跌至 `0.457` 的概念漂移问题**；**（2）`HC-saliency` 在高维/边界场景下的搜索受阻与 `GA` 模式坍缩问题**。
2. **第二幕 · 迁移到 2026 人形具身底座 BiGym 2.0（Phase 2 白盒全闭环）**：
   - 展示在 Unitree G1（50 Hz GR00T-WBC）上从零训练 PPO（`1.81M` 步、修复 Reward Hacking、真实 6,011 局训练日志），用 500-Oracle（`22.8%` 失败）与对比表揭示**原版 `mutate_saliency` 的边界钉死反例（`44%` vs `hc_random 100%`）**以及 **`Sampling-10k` 的速度反驳（`1.69 ms` vs `105 ms`）**。
   - **顺势推出我们的算法改进**：① 用连续 `risk_margin` 训练 `SafetyMultiHeadMLP`（500-Oracle AUC `0.773 → 0.823`，PR-AUC `0.504 → 0.632`）；② 用停滞重启 + 归一化输入空间 L2 排斥 `ArchiveRepulsiveHC`（15 维全身轨迹用于评价） 把 HC 失败率从 `44% → 60%`（高预算 **`81%`**）并在 `Level-ID` 极稀疏区实现失败发现翻倍（`2 → 4`）。
3. **第三幕 · 黑盒家用操作红队压力测试与跨范式对照（Phase 3 + Cross-Paradigm）**：
   - 用 `PickBoxG1`（官方 85% `astra-s2` & **99% `opus-s2`**）与 `ReachTargetDualG1`（官方 93% `astra-s2`）展示：6 维家务位姿扰动下，99% 分数的顶流代码智能体真实成功率骤降至 `62%`（红队放大到 `100%` 失败，含 `Sev3` 摔倒与 `Sev2` 掉箱/撞桌），视觉伺服 `reach_target_dual/astra-s2` 甚至崩溃至 `68%` 随机失败（vs PPO `22.8%`）。
   - 同时高亮多样性反差：`sampling` 在 `ReachTargetDual/astra-s2` 上输入多样性坍缩至 `0.22 / 0.03`，而 `hc_safety_archive_fail` 与 `hc_saliency_fail` 保持 **`1.00 / 0.95`**。
4. **第四幕 · 诚实局限与可部署工程启示**：
   - 坦诚列出 `Level-ID` 极稀疏区的过优化 Gap（`+0.35 ~ +0.75`）、GR00T-WBC 高抗摔性下应以 `Sev2` 碰撞脱手为主要审计目标，并提出“Pilot/训练日志多头安全代理 + 归档排斥搜索”作为具身策略上线前 CI 红队门禁的落地形态。

### 4.2 图表与分屏视频直接引用索引

- **Phase 2 主对比与 ID vs Envelope + 15D 多样性**：[`results/bigym2/reach_target_dual/figures/failure_and_diversity.png`](../results/bigym2/reach_target_dual/figures/failure_and_diversity.png)
- **空间 `(x, z)` 风险热力图与 Saliency 梯度向量场**：[`results/bigym2/reach_target_dual/figures/spatial_heatmap_saliency.png`](../results/bigym2/reach_target_dual/figures/spatial_heatmap_saliency.png)
- **过优化 Gap 与 `filter_percent` 概念漂移曲线**：[`results/bigym2/reach_target_dual/figures/surrogate_overoptimization_and_filter.png`](../results/bigym2/reach_target_dual/figures/surrogate_overoptimization_and_filter.png)
- **搜索预算扩展（100→2500）与墙钟时间-多样性 Pareto 图**：[`results/bigym2/reach_target_dual/figures/budget_vs_wallclock.png`](../results/bigym2/reach_target_dual/figures/budget_vs_wallclock.png)
- **Phase 3 3 级安全失效分解与空间盒边界分布**：[`results/bigym2/pick_box/figures/pick_box_safety_redteam.png`](../results/bigym2/pick_box/figures/pick_box_safety_redteam.png)
- **Pre 现场演示分屏对比视频（左：均匀随机成功 · 右：Indago 红队诱发失效）**：
  - [`data/bigym2/videos/pick_box_astra_split.mp4`](../data/bigym2/videos/pick_box_astra_split.mp4)
  - [`data/bigym2/videos/pick_box_opus99_split.mp4`](../data/bigym2/videos/pick_box_opus99_split.mp4)
  - [`data/bigym2/videos/reach_dual_ppo_split.mp4`](../data/bigym2/videos/reach_dual_ppo_split.mp4)
