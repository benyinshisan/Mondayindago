# 项目统筹计划（换题后）

> 目标：周一第二次 pre + 课程论文。
> 主线：**官方 Indago Parking 复现**（预训练 agent + 已训 surrogate，sampling vs HC/GA）。
> CartPole/STS2 旧方案已作废，只保留为早期探索。

---

## 1. 关键路径

```
官方 Parking 工件/环境 ── 6 种方法 × 10 seeds × 10 episodes ── 失败数/多样性/统计
        │                                                       │
        ├── 工程 blocker 清单 ──────────────────────────────────┤
        │                                                       │
        └── 第二次 pre（12 页） ────────────────────────────────┴── 论文
```

---

## 2. 已完成

- [x] 官方代码 + 预训练 agent + 已训 24 维 surrogate 跑通（Parking）。
- [x] 6 种方法 × 100 配置：random / sampling / HC(rnd,fail) / GA(rnd,fail)。
- [x] 失败数、输入/输出多样性（silhouette + 固定 k=5）、Mann–Whitney U + A12。
- [x] 11 条工程 blocker 记录。
- [x] 结果文档：`docs/official-repro.md`；图：`results/official_parking/figures/`。
- [x] 第二次 pre 主题与 12 页大纲重写：`docs/second-pre-topic.md`、`docs/second-pre-outline.md`。
- [x] 论文大纲重写：`docs/paper-outline.md`。

---

## 3. 核心结果（写进 deck/论文）

| 方法 | 失败 / 100 | 相对 sampling |
|---|---:|---:|
| random | 4 | 0.22x |
| sampling | 18 | 1.00x |
| hc_saliency_rnd | 1 | 0.06x |
| hc_saliency_failure | 20 | 1.11x（p=0.875） |
| ga_saliency_rnd | 5 | 0.28x |
| ga_saliency_failure | 16 | 0.89x |

**一句话**：failure seeds 是关键；HC+failure 只多 11%，不是 50%；HC 失败更多样；GA 的 27 未复现。

---

## 4. 剩余任务（按优先级）

| 优先级 | 任务 | 产出 | 截止 |
|---|---|---|---|
| P0 | 第二次 pre deck（12 页） | `slides/` + 讲稿 + 排练 | 周五 |
| P0 | 论文方法/实验章节 | 第 3–5 章 | 周五 |
| P1 | 论文结果/讨论/威胁 | 第 6–8 章 | 周六 |
| P1 | 补 filter-30 surrogate / 更多 seeds（可选） | 复核 GA 27 | 周六 |
| P2 | 提交打包（PDF/DOCX/LaTeX） | 最终论文 | 周日 |
| P2 | 把 CartPole 移到 `archive/` | 仓库整洁 | 周日 |

---

## 5. 日程

### 周四 11/26（今天）

- [x] 官方 Parking 复现跑通。
- [x] 结果、统计、图、blocker 文档。
- [x] 主题/大纲重写。
- [ ] 做 deck 初稿（用现有图）。

### 周五 11/27

- [ ] deck 12 页 + 讲稿；第一次试讲。
- [ ] 论文第 3–5 章。

### 周六 11/28

- [ ] 论文第 6–8 章。
- [ ] 可选：filter-30 / 更多 seeds。
- [ ] 第二次试讲。

### 周日 11/29

- [ ] 统一数字/图表/参考文献。
- [ ] 编译 PDF，检查 >5 页。
- [ ] 冻结版本。

### 周一 11/30

- [ ] 答辩；根据反馈微调论文。

---

## 6. 风险

| 风险 | 应对 |
|---|---|
| 老师追问“为什么没多 50%” | 50% 是跨三案例总体；论文 Parking 表是 13 vs 13；本复现 1.11× 与停车持平方向一致；GA 的 27 未复现，分析 filter/GA 修复 |
| 老师追问“为什么只跑 Parking” | MuJoCo 2.0/Unity 在课程机器不可行；Parking 是唯一能完整跑通官方工件的案例 |
| 失败样本少、多样性不稳 | 报告 silhouette k 和固定 k=5 两套；承认样本量限制 |
| 时间不够 | 优先 deck + 论文方法/结果；filter-30 可选 |
| CartPole 旧结果混淆 | README/论文/ deck 明确标注“早期探索，不作数” |

---

## 7. 答辩前检查

- [ ] 12 页 deck 10–11 分钟讲完。
- [ ] 背下 4 个数字：random 4、sampling 18、HC+failure 20、GA+failure 16。
- [ ] 准备好 3 个回答：50%、为什么只 Parking、failure seeds 为什么关键。
- [ ] PDF 备份；图不糊；论文与 deck 数字一致。
- [ ] 不在 deck/论文中出现 CartPole 结果。
