# 官方 Indago Parking 复现：合规性检查与结果基准

> 2026-11-17 换题后的要求：在**一个 case study** 上按官方 README 完整跑一遍，使用**预训练 agent + 已训 surrogate**，比较 **sampling 基线**与 **Indago 搜索**，记录失败数与失败多样性，并对照论文“Indago 比 sampling 多约 50% 失败配置”的结论。产出：一张对比表 + 跑不通的地方。
>
> 本文件是这次复现的**唯一结果基准**。此前的 CartPole `indago_lite` 流水线属于早期探索，已按要求作废，不作为本报告的复现结果。

---

## 1. 合规性检查（先给结论）

| 要求 | 状态 | 说明 |
|---|---|---|
| 换题到 Indago，作废 μPRL CartPole pipeline | ⚠️ 部分 | 新工作已转向官方 Parking；旧的 CartPole 代码/结果仍留在仓库，但已在 README 标注为“早期探索，不作数”。建议后续移到 `archive/` 或删除。 |
| 按 README 跑一个 case study（Parking/Humanoid） | ✅ | 选择 **Parking**（无需 MuJoCo/Unity）。 |
| ① 预训练 agent + 已训 surrogate | ✅ | 官方 Switch Drive 包：`best_model.zip` + `best-avf-mlp-50-0.0-4.pkl`（24 维输入、4 层 MLP、filter 50%）。 |
| ② sampling 基线 vs Indago 搜索 | ✅ | sampling=`nn`（1000 候选，budget 3s）；Indago=`hc/ga_saliency` × `rnd/fail` 种子（budget 3s，10 seeds × 10 episodes）。 |
| ③ 失败数 + 多样性（clustering） | ✅ | 失败数从 JSON 日志统计；多样性用 k-means coverage/entropy（输入 24 维配置、输出车辆轨迹），并补固定 k=5 敏感性。 |
| ④ 对照“Indago 多约 50% 失败” | ✅ | HC+failure 20 vs sampling 18（**1.11×**，p=0.875）；GA+failure 16（0.89×）。Parking 单案例**不支持 50%**，与论文 Parking 表 13 vs 13 的“持平”方向一致；GA 的 27 未复现。 |
| 产出：对比表 + 跑不通的地方 | ✅ | 本文第 3 节表格 + 第 5 节 11 条 blocker。 |

> 结论：**方法链路已跑通，合规性满足**。最重要的结果是：failure seeds 改善了本次HC与GA结果（HC 1→20、GA 5→16），HC+failure 的失败更多样；但 Parking 单案例只比 sampling 多 11%，不是 50%。论文的 50% 是跨三案例的总体结论，不能要求在 Parking 上复刻。

---

## 2. 官方工件与设置

### 2.1 工件

- 官方代码：<https://github.com/matteobiagiola/drl-testing-experiments>（branch `ts`，commit `b1afed8`）
- 预训练 agent + surrogate：<https://drive.switch.ch/index.php/s/pWku5M8uTCKwaZi>（780 MB tar.gz；README 里的 Dropbox 链接已失效）
- Parking 目录：`logs/her/parking-v0_0/`
  - `best_model.zip`：HER agent（200k steps）
  - `best-avf-mlp-50-0.0-4.pkl`：24 维输入、4 层 ×32、filter 50%、oversample 0.0
  - `training_logs.zip`：5099 条训练日志；filter 50% 后 132 个失败

### 2.2 方法

| 方法 | 命令参数 | 说明 |
|---|---|---|
| random | `--avf-test-policy random` | 纯随机基线 |
| sampling | `--avf-test-policy nn --sampling-size 1000 --budget 3` | 1000 个随机候选，代理模型选 top-1；每个配置 3s 预算 |
| Indago-HC | `--avf-test-policy hc_saliency_rnd --budget 3` | 爬山 + saliency 变异，随机种子 |
| Indago-GA | `--avf-test-policy ga_saliency_rnd --budget 3` | 遗传算法 + saliency 变异，随机种子 |

- 每个方法：**10 seeds × 10 episodes = 100 个环境配置**。原论文每次运行T=100，独立重复10次；本次缩减为每种子10个配置，搜索预算亦由5秒缩为3秒。
- 失败判定：Parking episode 未成功停入目标车位（`is_success=0`）。
- 多样性：对所有方法找到的失败配置/轨迹做全局 k-means（silhouette 选 k，新 k 需提升 20%），计算每个方法的 coverage/entropy；聚类重复 10 次取平均。

### 2.3 过滤设置勘正（2026-12-10）

陈博文 2260031814 据原论文第5.2.1节核对：Parking最佳分类器为四层、filter 50%；用于搜索初始化的失败配置则另按30%过滤。两者是不同设置。团队历史运行记录将 `FILTER_FAILURE_BASED_APPROACHES` 从30改为50，涉及失败种子的筛选来源。不能据此把filter-50代理本身说成偏离论文，也不能把重训filter-30代理视为必要补救。后续对照应分离代理加载设置与失败种子筛选，检验30%和50%种子筛选的影响。

本条替代旧文中“filter-50代理替换论文filter-30代理”的解释，保留原实验统计和历史补丁事实。来源：[原论文](../papers/2305.12751.pdf)第17–18页；[官方代码中的配置预处理与代理加载](https://github.com/matteobiagiola/drl-testing-experiments/blob/ts/indago/avf/avf.py#L875-L943)分别读取筛选常量与代理训练过滤参数。

---

## 3. 结果

> 数据来源：`results/official_parking/summary.json`、`table.md`、`figures/`；原始日志在官方仓库 `logs/her/parking-v0_0/*-seed-s*/`。

### 3.1 失败数与多样性（silhouette 选 k）

| 方法 | 失败数 / 100 | 每 10 seeds 均值 ± s.d. | 输入 coverage | 输入 entropy | 输出 coverage | 输出 entropy | 相对 sampling |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 4 | 0.40 ± 0.52 | 0.500 | 0.000 | 1.000 | 0.811 | 0.22x |
| sampling | 18 | 1.80 ± 1.48 | 0.500 | 0.000 | 0.500 | 0.000 | 1.00x |
| hc_saliency_rnd | 1 | 0.10 ± 0.32 | 0.500 | 0.000 | 0.500 | 0.000 | 0.06x |
| **hc_saliency_failure** | **20** | **2.00 ± 0.94** | **1.000** | **0.722** | 0.500 | 0.000 | **1.11x** |
| ga_saliency_rnd | 5 | 0.50 ± 0.53 | 0.500 | 0.000 | 0.500 | 0.000 | 0.28x |
| ga_saliency_failure | 16 | 1.60 ± 1.07 | 0.500 | 0.000 | 0.500 | 0.000 | 0.89x |

> 失败很少（4–20 个）时，silhouette 往往选 $k=2$，coverage/entropy 很粗。为看清结构，下表给出固定 $k=5$ 的敏感性结果。

### 3.2 固定 k=5 的多样性敏感性

| 方法 | 输入 coverage | 输入 entropy | 输出 coverage | 输出 entropy |
|---|---:|---:|---:|---:|
| random | 0.600 | 0.650 | 0.600 | 0.650 |
| sampling | 0.200 | 0.000 | 0.400 | 0.220 |
| hc_saliency_rnd | 0.200 | 0.000 | 0.200 | 0.000 |
| **hc_saliency_failure** | **1.000** | **0.890** | **0.600** | **0.670** |
| ga_saliency_rnd | 0.200 | 0.000 | 0.400 | 0.310 |
| ga_saliency_failure | 0.200 | 0.000 | 0.200 | 0.000 |

**读法**：`hc_saliency_failure` 的 20 个失败覆盖了全部 5 个输入簇，且分布较均匀（entropy 0.89）；sampling 的 18 个失败只落在 1 个输入簇（entropy 0）；`ga_saliency_failure` 也高度集中（0.00）。输出轨迹上，HC-failure 的覆盖/熵（0.60/0.67）也高于 sampling（0.40/0.22）和 GA-failure（0.20/0.00）。这与论文“HC 的失败更多样、GA 更容易找到同一类失败”的方向一致。

### 3.3 统计比较（每 seed 失败数，n=10）

| 对比 | 均值差 | Mann–Whitney U | p 值 | Vargha–Delaney A12 |
|---|---:|---:|---:|---:|
| random vs sampling | −1.40 | 77.0 | 0.034 | 0.77（sampling 优） |
| hc_saliency_rnd vs sampling | −1.70 | 83.0 | 0.005 | 0.83（sampling 优） |
| hc_saliency_failure vs sampling | +0.20 | 47.5 | 0.875 | 0.475（无差异） |
| ga_saliency_rnd vs sampling | −1.30 | 75.0 | 0.052 | 0.75（sampling 优，边缘） |
| ga_saliency_failure vs sampling | −0.20 | 55.0 | 0.726 | 0.55（无差异） |

**结论**：

1. **sampling 是强基线**：18/100，显著优于 random（p=0.034）与 `*_rnd` 设置。
2. **failure seeds 是关键**：HC 从 1（rnd）→ 20（fail），GA 从 5（rnd）→ 16（fail）；没有失败种子，Indago 反而不如 sampling。
3. **HC+failure 只比 sampling 多 11%，不是 50%**，且差异不显著（p=0.875）。
4. **HC+failure 的失败更多样**：固定 k=5 时输入 coverage/entropy 1.00/0.89，sampling 0.20/0.00；输出 0.60/0.67 vs 0.40/0.22。
5. **GA+failure 在 Parking 上不如 sampling**（16 vs 18），与论文 Parking 的 27 vs 13 方向相反；可能与失败种子筛选由30%改为50%、GA种群修复、预算及版本/种子有关，需在报告中列为差异。

### 3.4 与论文 Parking 数值对照

| 方法 | 论文每次100配置的均值（10次） | 本复现总100配置 | 说明 |
|---|---:|---:|---|
| random | 1 | 4 | 同一量级 |
| sampling | 13 | 18 | 本复现略高 |
| hcsal+fail | 13 | 20 | 本复现 1.11× sampling；论文为 1.00× |
| gasal+fail | 27 | 16 | 本复现 0.89× sampling；论文为 2.08× |

- 论文的“50% more”是**跨三个案例**的总体结论（RQ2），不是 Parking 单案例的硬指标。论文自己的 Parking 表里，`hcsal+fail` 与 sampling 同为 13（1.00×）；我们的 1.11× 与该 Parking 结论方向一致。
- 我们的 GA 结果与论文 Parking 的 27 差距较大，是本次复现最明显的偏差，需在论文中讨论（失败种子筛选、GA种群修复、种子数、预算、代码版本）。
- 因此，正确的结论是：**Parking 单案例不支持“Indago 比 sampling 多 50%”；观察到“failure seeds 改善本次HC/GA结果、HC失败更多样”；GA 的失败数优势未复现。**

---

## 4. 复现步骤（可重跑）

### 4.1 环境

```bash
# 官方代码
git clone https://github.com/matteobiagiola/drl-testing-experiments.git
cd drl-testing-experiments
git checkout ts

# Python 3.8（官方依赖是 Python 3.6 + gym 0.21 + SB3 1.0）
uv venv --python 3.8 /tmp/opencode/indago-official
/tmp/opencode/indago-official/bin/python -m pip install "pip==23.3.2" "setuptools==58.0.4" "wheel==0.37.1"
/tmp/opencode/indago-official/bin/python -m pip install --no-build-isolation "gym==0.21.0"
/tmp/opencode/indago-official/bin/python -m pip install "numpy==1.21.6" "torch==1.8.1+cpu" \
  --index-url https://download.pytorch.org/whl/cpu
/tmp/opencode/indago-official/bin/python -m pip install \
  "stable-baselines3==1.0" "highway-env==1.4" "pygame==2.1.0" "pyglet==1.5.27" \
  "scikit-learn==1.0.2" "imbalanced-learn==0.8.1" "captum==0.4.0" \
  "torchvision==0.9.1+cpu" --index-url https://download.pytorch.org/whl/cpu
```

> 注意：`pip install captum` 可能会把 torch 升级到 2.x；安装后务必确认 `torch.__version__ == 1.8.1+cpu`，必要时 `pip install --force-reinstall --no-deps torch==1.8.1+cpu`。

### 4.2 工件

```bash
# 下载 Switch Drive 的 drl-agents-surrogate.tar.gz，解压出 agents_rq1_rq3.tar.gz
tar -xzf agents_rq1_rq3.tar.gz her/parking-v0_0
cp -a her/parking-v0_0 logs/her/
```

### 4.3 兼容性补丁

官方 `ts` 分支与 2024 工件不完全一致，需要：

1. `ParkingDataset`：恢复 24 维编码（`git show 42c477c:indago/envs/park/parking_dataset.py`）。
2. `ParkingEnvConfiguration` / `ParkingEnvWrapper`：恢复 `42c477c` 版本（包含 `parked_vehicles_lane_indices` 与 `num_lanes`）。
3. `mutate_hot`：旧版签名缺少 `minimize`，加 `minimize: bool = False` 参数。
4. `ParkingTrainingLogs`：`fitness_values` 默认 `None`（旧日志没有该字段）。
5. MuJoCo 缺失：在官方 venv 的 `site-packages` 放一个 `mujoco_py.py` stub，仅用于让 Humanoid 模块可导入；Parking 不会实例化它。

### 4.4 运行

```bash
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
for s in 0 1 2 3 4 5 6 7 8 9; do
  python -m indago.experiments --algo her --exp-id 0 --env-name park --env-id parking-v0 \
    --avf-test-policy nn --failure-prob-dist \
    --num-episodes 10 --num-runs-each-env-config 1 --num-runs-experiments 1 \
    --training-progress-filter 50 --layers 4 --budget 3 --sampling-size 1000 \
    --seed $s --exp-name seed-s$s
done
# hc_saliency_rnd / ga_saliency_rnd 同理；random 不需要 surrogate 参数
```

### 4.5 分析

```bash
uv run python scripts/analyze_official_parking.py \
  --logs-dir /home/cgzzzz/workplace/drl-testing-experiments/logs/her/parking-v0_0 \
  --out results/official_parking
```

---

## 5. 跑不通的地方 / 工程坑（必须写进报告）

| # | 问题 | 现象 | 处理 |
|---|---|---|---|
| 1 | Docker 不可用 | `permission denied /var/run/docker.sock`；磁盘仅 ~3.8 GB | 放弃官方 5GB Docker 镜像，改用本地 Python 3.8 环境 |
| 2 | 官方依赖过旧 | Python 3.6、gym 0.21、SB3 1.0、torch 1.8 | 建 Python 3.8 venv；gym 0.21 的 `opencv-python>=3.` 非法元数据导致 pip 25 拒装 |
| 3 | gym 0.21 安装失败 | `extras_require` invalid | 用 `pip==23.3.2` + `setuptools==58.0.4` + `--no-build-isolation` |
| 4 | MuJoCo 缺失 | 导入 `indago.avf.preprocessor` 时 Humanoid 触发 `mujoco_py` 错误 | 放 `mujoco_py` stub；Parking 不实例化 Humanoid |
| 5 | 预训练 surrogate 维度不匹配 | checkpoint 期望 24 维，`ts` 分支 `ParkingDataset` 只给 4 维 | 恢复 `42c477c` 的 24 维 `ParkingDataset`/`ParkingEnvConfiguration`/wrapper |
| 6 | `mutate_hot` 签名不匹配 | `TypeError: unexpected keyword argument 'minimize'` | 旧版方法加 `minimize=False` 参数 |
| 7 | 训练日志缺字段 | `ParkingTrainingLogs` 缺 `fitness_values` | 默认 `None`；分类器只用 `is_success` |
| 8 | 100 episodes 单进程卡住 | 56 次搜索后无 episode 日志/JSON，疑似某个配置导致 episode 不终止 | 拆成 10 seeds × 10 episodes；每个进程 `timeout 300`；记录为已知问题 |
| 9 | 预训练权重链接 | README 的 Dropbox 链接显示 “File Deleted” | 用 README 的 Switch Drive 链接（780 MB） |
| 10 | failure seeds 的过滤设置调整 | 历史记录报告加载工件时遇到过滤设置不匹配 | 当时将 `FILTER_FAILURE_BASED_APPROACHES` 改为50；其含义是失败种子筛选偏离论文的30%，不能等同于Parking代理模型应为filter-30，详见2.3节 |
| 11 | GA failure 初始种群断言 | `Initial population must be of size 50. Found: 132` | 把 `while len(ga.population) < len(self.failed_data_items)` 改为 `< min(population_size, len(...))` |
| 12 | 磁盘紧张 | 下载/解压/旧环境占满 | 清理 uv/pip cache 与无关 tarball；只保留 Parking |

---

## 6. 结论与下一步

- 官方 Indago 的 Parking 链路已经跑通：预训练 HER agent + 24 维 AVF surrogate + sampling/HC/GA 搜索（rnd 与 failure 种子）。
- **核心结果**：
  - random 4、sampling 18、HC+failure 20、GA+failure 16、HC+rnd 1、GA+rnd 5（每 100 个配置）。
  - failure seeds 是决定性的：HC 1→20，GA 5→16。
  - HC+failure 只比 sampling 多 **11%**（p=0.875），不是论文的 50%；Parking 单案例与论文 Table 2 的 13 vs 13 持平方向一致。
  - GA+failure 16 < sampling 18，未复现论文 Parking 的 27；这是最明显的偏差。
  - HC+failure 的失败更多样（固定 k=5：输入 coverage/entropy 1.00/0.89，sampling 0.20/0.00；输出 0.60/0.67 vs 0.40/0.22）。
- 报告里应把“工程坑”单独列一节：这本身就是复现研究的重要产出。
- 下一步：
  1. 保持论文对应的filter-50代理，分离代理加载与失败种子筛选，比较失败种子30%和50%两组；
  2. 增加 seeds/trials（如 20 seeds × 10），复核 GA 的 27 是否只是方差；
  3. 对失败配置做定性分析（哪些参数导致失败）；
  4. 把 CartPole 早期探索移到 `archive/`，避免混淆；
  5. 如时间允许，再考虑 Humanoid（MuJoCo）或 Driving（Unity）——但课程截止前不现实。
