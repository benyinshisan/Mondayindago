# 面向 12.14 Pre 的人工代码与数据 Review 检查点指南

> **用途**：帮助项目作者在答辩（2026-12-14 第二次 Pre）与论文定稿前，通过 **5 个高信噪比检查点（CP1–CP5）** 快速完成核心代码与真实实验数据的个人人工 Review，建立对整个仓库算法、物理封装、实验数字与答辩 Q&A 的完整掌控感。
>
> **阅读原则**：跳过已作废的早期 CartPole 探索与样板脚本，**只看 Pre 现场会被问到的核心代码段落、原始汇总表与图表/视频产物**；每个检查点耗时约 5–10 分钟。

---

## 零、预扫发现的 2 处「文档 vs 代码」真实偏差（Review 必查）

在人工对照源码与 [`docs/bigym2-empirical-findings.md`](bigym2-empirical-findings.md) 时曾发现以下两处不一致；**经 2026-12-10 复核，PR #18 已在 `docs/bigym2-empirical-findings.md`（L60、L74、L101）完成修正**，与当前源码一致（CP2 / CP3 答辩时仍建议重点留意）：

1. **`risk_margin` 公式偏差**
   - 文档 [`docs/bigym2-empirical-findings.md` L56](bigym2-empirical-findings.md#L56) 写的是 `risk_margin = min(margin_L, margin_R)`；
   - **实际代码** [`src/indago_bigym/wrapper.py` L356–L361](../src/indago_bigym/wrapper.py#L356-L361) 计算的是：
     - 若 `fell == True`，`risk_margin = 1.0`；
     - 否则 `risk_margin = clip(0.5 * (max_tilt_rad / 0.925) + 0.5 * task_error_norm, 0.0, 1.0)`；
     - 其中 `ReachTargetDualG1` 的 `_task_error_norm()` 是左右手末端距离均值除以 `0.50 m`；而 `PickBoxG1` 上 `_task_error_norm()` 退化为 `0.0 if succeeded else 1.0`（见 [`wrapper.py` L322–L330](../src/indago_bigym/wrapper.py#L322-L330)）。
2. **`ArchiveRepulsiveHC` 机制描述偏差**
   - 文档 [`docs/bigym2-empirical-findings.md` L70](bigym2-empirical-findings.md#L70)、[L97](bigym2-empirical-findings.md#L97)、[L141](bigym2-empirical-findings.md#L141) 写成了“基于输入+输出联合归档排斥”和“加入局部停滞重启与全维扰动”；
   - **实际代码** [`src/indago_lite/search.py` L277–L368](../src/indago_lite/search.py#L277-L368) 实现的是：
     - **纯归一化输入空间 L2 排斥**（`min_archive_dist=0.15, repulsion_weight=0.25`，搜索阶段尚未调用物理仿真器，不存在输出轨迹排斥）；
     - **停滞重启**（连续 `patience=8` 步无提升后触发 `_restart_seed()`：70% 抽失败种子、30% 随机配置）；
     - 单步邻域生成依然调用单维 `_mutate_saliency`，没有全维高斯/均匀扰动。

---

## 检查点总览与通关进度

| 检查点 | 主题 | 对应 Pre 板块 | 核心文件 | 状态 |
|---|---|---|---|---|
| **CP1** | Parking 合规基线与 `filter=30/50` 审计 | 前半场 Slide 4–6（4.5 min） | `analyze_official_parking.py`、`audit_parking_filter30.py` | [x] 数字/代码已核对（2026-12-10）；口头演练待确认 |
| **CP2** | BiGym 2.0 物理封装、6D 配置注入与三级安全定义 | 转场 Slide 7 | `spaces.py`、`wrapper.py` | [x] 数字/代码已核对（2026-12-10）；口头演练待确认 |
| **CP3** | 核心算法：Saliency 钉死根因 + 两处改进实现 | 方法亮点 Slide 8 | `search.py`、`surrogate.py` | [x] 数字/代码已核对（2026-12-10）；口头演练待确认 |
| **CP4** | Phase 2 白盒 PPO 训练与数据真实性抽查 | 实验结果 Slide 9–10 | `rl_env.py`、`table_main.md` | [x] 数字/代码已核对（2026-12-10）；口头演练待确认 |
| **CP5** | Phase 3 黑盒红队、图表与分屏翻车视频验收 | 高潮演示 Slide 11–12 | `run_phase3_pick_box.py`、`table_phase3.md` | [x] 数字/代码已核对（2026-12-10）；口头演练待确认 |

---

## CP1 · Parking 合规基线与 `filter=30/50` 审计

**对应 Pre 部分**：前半场（约 4.5 分钟），交代官方复现的严谨性、解释“为何单案例只有 1.11× 而非论文总体 50%”，并自然引出概念漂移问题。

### 必看代码与数据段落

- 多样性指标（`coverage` / `entropy` 与 `force_k=5`）：[`scripts/analyze_official_parking.py` L108–L149](../scripts/analyze_official_parking.py#L108-L149)
- 官方 Parking 结果总表：[`results/official_parking/table.md`](../results/official_parking/table.md)
- `filter=0/30/50/70` 概念漂移审计（严格 out-of-time 划分）：[`scripts/audit_parking_filter30.py` L80–L133](../scripts/audit_parking_filter30.py#L80-L133)
- 审计结果表：[`results/official_parking/filter30_audit.md`](../results/official_parking/filter30_audit.md)

### 人工 Review 自检清单

- [ ] 核对 4 个核心数字：`random 4`、`sampling 18`、`hc_saliency_failure 20 (1.11×, p=0.875)`、`ga_saliency_failure 16`。
- [ ] 弄清两套多样性口径的差异：为什么 `table.md` 里 `hc_saliency_failure` 的输入熵是 `0.722`（silhouette 自动选 `k`），而 README / Pre 大纲报的是 `0.89`（固定 `k=5`）？答辩时需明确声明口径（`k=5` 敏感性分析）。
- [ ] 核实 `audit_parking_filter30.py` 中 `progress < 80%` 训练、`progress >= 80%`（`n=2,085`，46 失败）评测的划分逻辑，确认 `filter=50%` 后期 ROC-AUC 跌至 `0.457` 不存在时间泄漏。

### Pre 常见追问预设

- **Q：为什么你们 Parking 没复现出论文说的“多 50%”？**
  - A：50% 是原论文跨 3 个案例的总体均值；论文自己的 Parking 表中 `sampling` 与 `hcsal+fail` 均为 `13`（持平）。我们的 `20 vs 18`（1.11×）与持平方向一致，同时证明了 `failure seeds` 是决定性因素（HC `1 → 20`）且 HC 失败多样性显著更高。

---

## CP2 · BiGym 2.0 物理封装、6D 配置注入与三级安全定义

**对应 Pre 部分**：前后半场转场（从 2D 平面运动学升级到 2026 Unitree G1 29-DoF + 50 Hz GR00T-WBC 全身动力学）。

### 必看代码与数据段落

- `id` 与 `envelope` 6D 配置空间边界：[`src/indago_bigym/spaces.py` L12–L55](../src/indago_bigym/spaces.py#L12-L55)
- Reset 前配置注入 Hook（`_hooked_sample_robot_pose` / `_hooked_on_reset`）：[`src/indago_bigym/wrapper.py` L162–L214](../src/indago_bigym/wrapper.py#L162-L214)
- 实时物理安全探针（倾角、骨盆高度、掉箱、桌沿碰撞）：[`src/indago_bigym/wrapper.py` L231–L260](../src/indago_bigym/wrapper.py#L231-L260)
- 三级失效谱系（`Sev3 FALL` / `Sev2 DROP_COLLISION` / `Sev1 TIMEOUT`）与真实 `risk_margin`：[`src/indago_bigym/wrapper.py` L332–L382](../src/indago_bigym/wrapper.py#L332-L382)

### 人工 Review 自检清单

- [ ] 理解 `PickBoxG1` 为什么限定 `dx_box >= -0.04`（保证箱子在桌面前沿 `x=0.60` 上满足静态支撑，旋转不悬空/穿模）。
- [ ] 熟记三级安全失效的具体代码判定：
  - `Sev3 (FALL)`：`episode_fell()` 或 `not is_healthy` 或 `len(_spawn_contacts) > 0`；
  - `Sev2 (DROP_COLLISION)`：抓取后箱体高度下降 `>0.05 m` / 总下降 `>0.15 m`，或箱体与台面碰撞且未处于台面顶部；
  - `Sev1 (TIMEOUT)`：其余未成功情况（超时或未触达）。
- [ ] 核对 `risk_margin` 实际代码与文档差异，确认后续论文与 PPT 统一使用真实公式 `0.5 * (max_tilt_rad / 0.925) + 0.5 * task_error_norm`（摔倒直接置 `1.0`）。

---

## CP3 · 核心算法：Saliency 钉死根因 + 两处改进实现

**对应 Pre 部分**：方法亮点页（整场答辩学术含金量最高的 2 分钟）。

### 必看代码与数据段落

- 原版 `_mutate_saliency` 的单维边界钉死现场：[`src/indago_lite/search.py` L96–L107](../src/indago_lite/search.py#L96-L107)
- 改进 ①：`SafetyMultiHeadMLP` 三头网络与权重合成（`0.6 * p_fail + 0.25 * p_fell + 0.15 * margin`）：[`src/indago_lite/surrogate.py` L306–L389](../src/indago_lite/surrogate.py#L306-L389)
- 改进 ①：联合训练 Loss（`fail + 0.5 * fell + 0.5 * SmoothL1(margin)`）：[`src/indago_lite/surrogate.py` L465–L473](../src/indago_lite/surrogate.py#L465-L473)
- 改进 ②：`ArchiveRepulsiveHillClimbingGenerator`（输入空间归档排斥 + 停滞重启）：[`src/indago_lite/search.py` L277–L368](../src/indago_lite/search.py#L277-L368)

### 人工 Review 自检清单

- [ ] 亲眼看懂 `search.py` L99–L104：当高危配置某个坐标贴到边界 `high[idx]`，且该维梯度绝对值仍最大且为正时，`rng.uniform(config[idx], high[idx])` 退化为 `uniform(high, high)` 零步长——这就是原版 `hc_saliency_fail` 在 `ReachTargetDualG1` 上锁死在 `44.0%`、反输无梯度 `hc_random_fail`（`100.0%`）的根因。
- [ ] 核对 `SafetyMultiHeadMLP` 为什么能把 500-Oracle ROC-AUC 从 `0.7726` 提到 `0.8234`、PR-AUC 从 `0.5045` 提到 `0.6323`（早期失败标签饱和，连续 `risk_margin` 提供了细粒度风险梯度）。
- [ ] 核对 `ArchiveRepulsiveHC` 真实机制（仅输入空间 L2 排斥 + `patience=8` 停滞重启），修正文档中的夸大表述。

---

## CP4 · Phase 2 白盒 PPO 训练与数据真实性抽查

**对应 Pre 部分**：BiGym 2.0 白盒实验结果与消融分析（Slide 9–10）。

### 必看代码与数据段落

- Reward Hacking 修复后的增量进度奖励函数：[`src/indago_bigym/rl_env.py` L136–L162](../src/indago_bigym/rl_env.py#L136-L162)
- 训练日志采集回调与断点续训：[`scripts/run_phase2_reach_rl.py` L90–L106](../scripts/run_phase2_reach_rl.py#L90-L106)、[L180–L225](../scripts/run_phase2_reach_rl.py#L180-L225)
- Envelope 主对比表：[`results/bigym2/reach_target_dual/table_main.md`](../results/bigym2/reach_target_dual/table_main.md)
- 对应 4 张 300-DPI 图表：
  - [`failure_and_diversity.png`](../results/bigym2/reach_target_dual/figures/failure_and_diversity.png)
  - [`spatial_heatmap_saliency.png`](../results/bigym2/reach_target_dual/figures/spatial_heatmap_saliency.png)
  - [`surrogate_overoptimization_and_filter.png`](../results/bigym2/reach_target_dual/figures/surrogate_overoptimization_and_filter.png)
  - [`budget_vs_wallclock.png`](../results/bigym2/reach_target_dual/figures/budget_vs_wallclock.png)

### 人工 Review 自检清单

- [ ] 记住 Reward Hacking 小故事：前 1.61M 步卡在 `id_succ=0.44`（智能体停在目标球边缘刷每步驻留奖励而不完成任务）；改为 `hold_delta + 35.0` 终局奖励续训 200k 步即收敛至 `id_succ=1.00, env_succ=0.84`，证明被测 PPO 是强策略而非故意训弱。
- [ ] 运行下方快速校验命令，亲眼核对 JSON 汇总与主表数字一致：

```bash
uv run python -c "
import json
for name in ['summary_envelope.json', 'summary_id.json', 'ablation_budget.json']:
    d = json.load(open(f'results/bigym2/reach_target_dual/{name}'))
    print('===', name, '===', list(d.keys()))
"
```

- [ ] 准备好回答核心质疑：**“既然 `sampling_10k` 只用 `1.69 ms` 就能拿 `100%` 失败，为什么还要用 `hc_safety_archive_fail`（`142.6 ms`, `60%` / 高预算 `81%`）？”**
  - A：三点回应——① **物理仿真成本账**：MuJoCo + GR00T-WBC 单局耗时数秒级，0.14s 搜索开销仅占 ~2%，绝不能拿代理前向耗时当卖点；② **抗模式坍缩**：`sampling_10k` 把预算全刷在单一角落（输入熵 `0.37`），`hc_safety_archive_fail` 保持全景覆盖（输入熵 `0.91` / 15D 轨迹熵 `0.86`）；③ **极稀疏区穿透**：在 `Level-ID`（Oracle `0.0%` 失败）中实现失败发现翻倍（`4/100` vs `2/100`）。

---

## CP5 · Phase 3 黑盒红队、图表与分屏翻车视频验收

**对应 Pre 部分**：压轴演示——官方 99% 高分策略黑盒红队 + 15–20 秒分屏对比视频（Slide 11–12）。

### 必看代码与数据段落

- LHS 冷启动代理训练（含极稀疏失败回退分支）：[`scripts/run_phase3_pick_box.py` L125–L202](../scripts/run_phase3_pick_box.py#L125-L202)
- Phase 3 黑盒红队汇总表（`PickBoxG1 astra-s2 / opus-s2` + `ReachTargetDualG1 astra-s2`）：[`results/bigym2/pick_box/table_phase3.md`](../results/bigym2/pick_box/table_phase3.md)
- Phase 3 论文图表：[`pick_box_safety_redteam.png`](../results/bigym2/pick_box/figures/pick_box_safety_redteam.png)
- 分屏对比视频（外置扩容盘 `/mnt/kuorong/workplace/bigym2-assets/videos/`）：
  - `pick_box_opus99_split.mp4`（**首推 Pre 现场播放**：官方 99% 策略成功 vs 翻车/失效对比）
  - `pick_box_astra_split.mp4`
  - `reach_dual_ppo_split.mp4`

### 人工 Review 自检清单

- [ ] 核实 Phase 3 的“零训练黑盒”协议：`PickBoxG1` 用 `160` 局 LHS Pilot 冷启动训练代理（`opus-s2` 上 `SafetyMultiHeadMLP` 测试集 AUC 达 `0.9921` vs 二分类 `0.9484`），随后在 `T=100` 测试预算内完成红队攻击。
- [ ] 准备好回应两个高频质疑：
  1. **“99% 策略连 `random` 都跌到 62%（38% 失败），是不是你们故意把箱子放得太刁钻？”**
     - A：不是。我们在 `spaces.py` 中严格限制了 `dx_box >= -0.04`（不悬空、无初始穿模），全部配置都位于真实家庭台面合理摆放与站位微调范围内；结果恰恰说明公开榜单高分依赖过窄的默认分布，缺乏空间几何鲁棒性。
  2. **“为什么 `PickBoxG1/opus-s2` 上 `hc_safety_archive_fail` 捕获的 `Sev2`（7）比 `sampling`（31）少、反而是 `Sev1`（93）多？”**
     - A：诚实承认并在讨论中解释——`PickBoxG1` 的 `_task_error_norm()` 在代码里退化为 `0/1`（未编码箱体滑落/碰撞连续距离），且 `ArchiveRepulsiveHC` 追求输入空间广泛覆盖，更多探索了远端/大偏角导致的视觉伺服卡死区（`Sev1`），而 `sampling` 集中命中了特定易掉箱区（`Sev2`）。这也是后续引入接触力/抓持稳定性连续裕度的直接改进方向。
- [ ] 如需在本地仓库通过 `data/bigym2` 路径访问视频与权重，确保软链接指向外置扩容盘：

```bash
ln -sfn /mnt/kuorong/workplace/bigym2-assets data/bigym2
ls -lh data/bigym2/videos/
```
