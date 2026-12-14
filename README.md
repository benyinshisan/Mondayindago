# Indago：官方 Parking 复现（课程第二次 pre + 论文）

## 课程论文 · 从辅助学习到安全风险探测

**沈坤龙 2260031685　陈博文 2260031814**

[中文论文](docs/deliverables/indago-final/indago-reproduction-paper.pdf) · [English paper](docs/deliverables/indago-final/indago-reproduction-paper-en.pdf) · [LaTeX 源包](docs/deliverables/indago-final/indago-reproduction-source.zip) · [报告与证据索引](docs/final-report.md) · [31 页演示](slides/Monday-Indago-english-academic.pptx)

历史失败帮助泊车搜索覆盖更多区域。Pong 的反馈实验检验探索广度能否转化为整局胜率。BiGym 2.0 的双臂触达、搬箱和控制程序测试进一步考察失效后果与反例的可完成性。


> **2026-11-17 换题后**：正式复现改为官方 Indago 的 **Parking** 案例——预训练 HER agent + 已训 24 维 AVF surrogate，比较 sampling 与 Indago 搜索；并已拓展至 **BiGym 2.0（Unitree G1）人形具身安全红队**（详见 [docs/bigym2-empirical-findings.md](docs/bigym2-empirical-findings.md)）。
> **面向 12.14 Pre 的人工代码与数据 Review 检查点指南（CP1–CP5）**：请直接查看 **[docs/review-guide.md](docs/review-guide.md)**。
> 详细设置、结果、工程坑见 **[docs/official-repro.md](docs/official-repro.md)**。
> 此前的 CartPole `indago_lite` 流水线**已作废**，只保留为早期探索，不作为报告/答辩的复现结果。
>
> 目标论文：**Testing of Deep Reinforcement Learning Agents with Surrogate Models**（Biagiola & Tonella, TOSEM 2024）

## 2026-12-13　用 Indago 测试 DeepSeek 编写的 G1 双臂程序

新增[多模型实测和反例迁移](experiments/g1_program/comparison.md)，在相同的 24 个随机目标配置上对照程序表现，并按程序单独统计 Indago 检出增量。

在 BiGym 2.0 中，DeepSeek V4.1 Flash（max）生成一次策略代码，随后冻结程序。给定双手目标坐标，Indago Sampling 在 24 局中检出 24 次超时，随机组检出 17 次。其中 12 个 Indago 反例能由另一份 PPO 策略完成。详见[生成、配对测试与反例回放](experiments/g1_program/README.md)。

## 2026-12-10：反馈方法实验与课程交付

署名：**陈博文 2260031814**。本机 RTX 3080 完成三个冻结目标、三个方法种子、五组对照：45次方法训练，4,050局学习策略评测及150局零适应参考。每臂最终400k实际模拟器帧，搜索与学习共同计入预算。

| 方法 | 目标 1 | 目标 2 | 目标 3 |
|---|---:|---:|---:|
| 普通学习 | 80.0% | 84.0% | 96.0% |
| 随机辅助 | 79.3% | 85.3% | 96.7% |
| 现有 Indago | 84.0% | 74.0% | 96.7% |
| 静态净收益 | 86.0% | 77.3% | 96.7% |
| 反馈净收益 | 83.3% | 82.7% | 93.3% |

每格合计三个方法种子、150局。反馈方法减少了候选集中；相对现有Indago的胜率差依次为−0.7、+8.7、−3.3个百分点，三个配对区间均覆盖零。当前实验未确立额外学习效率优势，完整区间、负向结果与下一步设计见报告。

- [11页反馈实验阶段报告 PDF](docs/deliverables/indago-reproduction-paper.pdf)、[可编辑源](docs/course-report.md)、[参考文献](docs/references.bib)、[一页提交检查表](docs/deliverables/indago-reproduction-checklist.pdf)。
- [17页可编辑 PPTX](slides/Monday-Indago-feedback-presentation.pptx)、[展示 PDF](slides/Monday-Indago-feedback-presentation.pdf)、[11分钟讲解安排与六项问答](slides/feedback-speaker-notes.md)。
- [逐次数据、训练样本、模型与图表](results/pong_feedback/README.md)、[冻结协议](docs/pong-feedback-protocol.md)、[复跑说明](docs/pong-feedback-reproduction.md)。
- [有益干预回放](results/pong_feedback/demonstrations/beneficial.gif)、[有害干预回放](results/pong_feedback/demonstrations/harmful.gif)：同状态双分支逐项匹配原记录。
- [课程十项任务对应](docs/course-delivery-map.md)。团队尚需完成实际彩排、分工、课堂设备检查与课程平台提交。

本轮核验团队既有Parking逐种子摘要，新增本机实验为Pong。此交付替代此前“Monday报告暂缓”的状态；下文保留原复现与历史项目记录。

---

## 1. 正式复现结果（Parking）

**设置**：官方 `best_model.zip` + `best-avf-mlp-50-0.0-4.pkl`；每个方法 100 个配置（10 seeds × 10 episodes）；搜索预算 3s/配置；失败 = 未成功停入车位。

| 方法 | 失败数 / 100 | 每 10 seeds 均值 ± s.d. | 输入 coverage / entropy（k=5） | 输出 coverage / entropy（k=5） |
|---|---:|---:|---:|---:|
| random | 4 | 0.40 ± 0.52 | 0.60 / 0.65 | 0.60 / 0.65 |
| sampling（1000 候选） | **18** | 1.80 ± 1.48 | 0.20 / 0.00 | 0.40 / 0.22 |
| hc_saliency_rnd | 1 | 0.10 ± 0.32 | 0.20 / 0.00 | 0.20 / 0.00 |
| **hc_saliency_failure** | **20** | **2.00 ± 0.94** | **1.00 / 0.89** | **0.60 / 0.67** |
| ga_saliency_rnd | 5 | 0.50 ± 0.53 | 0.20 / 0.00 | 0.40 / 0.31 |
| ga_saliency_failure | 16 | 1.60 ± 1.07 | 0.20 / 0.00 | 0.20 / 0.00 |

**四个结论**：

1. **failure seeds 是 Indago 有效的关键**：HC 从 1（rnd）→ 20（fail），GA 从 5（rnd）→ 16（fail）。
2. **Parking 单案例没有“多 50%”**：HC+failure 20 vs sampling 18，仅 **1.11×**，Mann–Whitney p=0.875；论文自己的 Parking 表也是 sampling 13 vs hcsal+fail 13（持平）。50% 是跨三案例的总体结论。
3. **HC+failure 的失败更多样**：固定 k=5 时输入 coverage/entropy 1.00/0.89，sampling 只有 0.20/0.00；输出 0.60/0.67 vs 0.40/0.22。
4. **GA+failure 未复现论文的 27**：本复现 16（0.89× sampling），是最明显的偏差；可能与失败种子筛选由30%改为50%、GA种群修复、预算及版本/种子有关，需在论文中讨论。

图：

- [failures.png](results/official_parking/figures/failures.png)
- [diversity_k5.png](results/official_parking/figures/diversity_k5.png)

数据：`results/official_parking/summary.json`、`summary.csv`、`table.md`。

---

## 2. 复现方法（简版）

1. **工件**：官方 Switch Drive 包（README 的 Dropbox 链接已失效）→ `best_model.zip` + `best-avf-mlp-50-0.0-4.pkl`。
2. **代码**：官方 `drl-testing-experiments`（branch `ts`），Python 3.8 + gym 0.21 + SB3 1.0 + torch 1.8.1 CPU。
3. **方法**：`random` / `nn`（sampling，1000 候选）/ `hc_saliency_{rnd,fail}` / `ga_saliency_{rnd,fail}`，budget 3s。
4. **分析**：`scripts/analyze_official_parking.py` 从官方 JSON 日志统计失败数、24 维配置的 k-means coverage/entropy、车辆轨迹的 coverage/entropy；并做 Mann–Whitney U + Vargha–Delaney A12。

完整的命令、补丁与 blocker 列表见 [official-repro.md](docs/official-repro.md)。核心工程坑：

- Docker 不可用（权限/磁盘）→ 本地 Python 3.8 环境；
- gym 0.21 非法元数据 → pip<24.1 + setuptools 58；
- MuJoCo 缺失 → 只跑 Parking，Humanoid 导入用 stub；
- 官方 `ts` 分支 4 维 Parking 编码 ≠ 24 维预训练 surrogate → 恢复 `42c477c` 的 Parking 文件；
- 旧日志缺 `fitness_values`、`mutate_hot` 签名不匹配、GA failure 种群断言 → 3 个小补丁；
- 单进程 100 episodes 卡住 → 拆成 10 seeds × 10 episodes。

---

## 3. 早期探索（已作废）

CartPole `indago_lite` 是换题前的 μPRL 风格流水线：自建可配置 CartPole、PPO、代理模型、HC/GA、预算扫描。代码与结果仍在：

- 代码：`src/indago_lite/`；结果：`results/cartpole/`；文档：`docs/reproduction-plan.md`、`docs/reproducibility.md`。
- **不要**把这些数字写进换题后的报告/答辩；它们不是官方 Indago 的复现结果。
- 保留原因：15 个单元测试、可配置环境、预算扫描等对理解方法有帮助；后续可移到 `archive/`。

---

## 4. 仓库地图

| 路径 | 说明 |
|---|---|
| `docs/review-guide.md` | **面向 12.14 Pre 的人工代码与数据 Review 检查点指南（CP1–CP5）** |
| `docs/bigym2-empirical-findings.md` | **BiGym 2.0 + Indago 实证研究与反例分析报告（Phase 1–3）** |
| `docs/miae01-pong-handoff.md` | **MIAE01 Pong 跨仓库交接**：冻结目标、双人协议、失败搜索证据、三臂混训待办与接口 |
| `docs/official-repro.md` | **正式复现**：要求、工件、命令、结果表、11 条 blocker |
| `docs/second-pre-topic.md` | 换题后的第二次 pre 主题与 Q&A |
| `docs/second-pre-outline.md` | 12 页逐页大纲与讲稿 |
| `docs/paper-outline.md` | 课程论文结构（需按 Parking 结果更新） |
| `docs/paper-notes.md` | 论文精读（方法、RQ1–RQ4） |
| `scripts/analyze_official_parking.py` | 官方日志 → 失败数/多样性/统计检验 |
| `scripts/plot_official_parking.py` | 失败数/多样性图 |
| `results/official_parking/` | 正式复现的 summary/table/figures |
| `src/indago_lite/` | 早期 CartPole 探索（已作废，保留） |
| `results/cartpole/` | 早期 CartPole 结果（已作废，保留） |
| `papers/2305.12751.pdf` | 目标论文 PDF |

---

## 5. 快速命令（正式复现）

官方代码与 Python 3.8 环境在仓库外（`/home/cgzzzz/workplace/drl-testing-experiments` 与 `/tmp/opencode/indago-official`）。完整步骤见 [official-repro.md](docs/official-repro.md) 第 4 节。分析：

```bash
uv run python scripts/analyze_official_parking.py \
  --logs-dir /home/cgzzzz/workplace/drl-testing-experiments/logs/her/parking-v0_0 \
  --out results/official_parking

uv run python scripts/plot_official_parking.py --dir results/official_parking
```

本地单元测试（不含需 `--extra bigym` 的 `tests/test_bigym_wrapper.py`）：

```bash
uv sync --extra dev
uv run pytest -q --ignore=tests/test_bigym_wrapper.py      # 23 passed
```

---

## 6. 下一步

1. 保留论文对应的 **filter-50代理**，分离代理加载与失败种子筛选，比较失败种子30%和50%的影响；详见 [过滤设置勘正](docs/official-repro.md#23-过滤设置勘正2026-12-10)。
2. 增加 seeds/trials（20×10）与统计检验，确认 HC 的 1.11× 是否稳定。
3. 失败配置定性分析：哪些参数（goal_lane、heading、parked vehicles）导致失败。
4. 把 CartPole 早期探索移到 `archive/`，让仓库主线干净。
5. 更新论文大纲与第二次 pre 的数字，确保与 `results/official_parking/summary.json` 一致。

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
预训练工件：<https://drive.switch.ch/index.php/s/pWku5M8uTCKwaZi>


## 2026-12-06：Pong 方法與跨目標驗證

署名：**陈博文 2260031814**。新增 [方法規格](docs/pong-behaviour-study.md)、
[完整結果](docs/pong-behaviour-results.md)及[研究責任](docs/study-responsibilities.md)。
三個凍結 DQN、三個方法種子，完成 4500 局學習策略評測和 600 局固定對照。
Indago 輔助勝率為 90.7%、88.7%、97.7%；等成本對照未確立其整體效率優勢。
Sampling 與 HC 在 574/576 次選擇中相同，指出小動作空間和搜索集中度的限制。
原始資料由 MIAE01E1-1 保存，本倉庫同步摘要和逐文件哈希，兩門課引用同一實驗。

`src/indago_lite/pong_behaviour.py` 是新的 Pong 方法模組；其餘早期 CartPole
結果仍按上文標為歷史探索。Parking 原有六方法統計已完成算術核驗。


展示材料：[14 頁主展示＋3 頁備用](slides/Monday-Indago-presentation.pptx)，
[12 分鐘中文講稿與問答](slides/speaker-notes.md)。實際彩排在 #3 記錄。
