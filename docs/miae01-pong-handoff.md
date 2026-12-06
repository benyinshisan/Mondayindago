# December 6 update

署名：陈博文 2260031814。三個 5M 目標及學生 29102 已核驗。
新的合法行為搜索／option selector 三臂研究已完成，結果與範圍見
[方法](pong-behaviour-study.md)和[結果](pong-behaviour-results.md)。
下文保留 December 3 的歷史交接；其「未開始」描述指當時的 BC failure-pool
混訓方案。該舊方案未被執行；本輪採用明確記錄的 action-option 學習方案，
兩者配置、假設及結果不可互換。

---

# MIAE01 Pong 实验交接

更新日期：2026-12-03。来源：MIAE01E1-1 `main` 的
`74efb54dea13c31db12267b2567a835da4585ed1`，对应 PR #50、#52、#53。
上游追踪 Issue：[Mondayindago #14](https://github.com/benyinshisan/Mondayindago/issues/14)。
MIAE01 侧未完成清单：
[`docs/training-open-issues.md`](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/training-open-issues.md)。

本文只交接可复用的协议、数据、证据和剩余工作，不重复论文写作。
权重、完整 checkpoint、ROM 和逐帧 NPZ 仍在 Git 外。

## 1. 当前状态

| 部分 | 状态 | 说明 |
| --- | --- | --- |
| 500 万步冻结目标 | 完成 | seed 1，单局评测均值 +17.933；双人胜率另行计算 |
| PettingZoo 双人 Pong 场地 | 完成 | 左 `second_0` 挑战者、右 `first_0` 目标；动作映射和 ROM 哈希已验证 |
| 双人评测协议 | 冻结 | ε=0.05，最多 18,000 帧，自然完赛，平局/超时不算胜 |
| 像素行为克隆挑战者 | 完成 | 三个训练种子合计 258/300，86.0%，交叉 bootstrap 95% [77.7%, 93.0%] |
| 学生条件化失败搜索 | 完成 | 均匀 25 个独特失效 / 19,792 帧；代理排序 37 / 19,172 帧 |
| 等预算对照 | 完成 | 共同 19,172 帧窗口：均匀 24、代理排序 37 |
| 三臂混训 | **未开始** | 本交接的主要待办；数据准备接口还有一个前缀检查需要修 |
| 官方 Indago `ts` 的 Pong 适配 | **不存在** | 当前搜索是本地 Indago 启发实现，不是上游代码的直接移植 |

## 2. 冻结契约

| 字段 | 固定值 |
| --- | --- |
| 目标 checkpoint | seed 1，200k 回放，5,000,000 决策步 |
| 目标 SHA-256 | `924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2` |
| 单人评测均值 | +17.933（只用于标识模型来源） |
| Pong ROM SHA-256 | `41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3` |
| 环境 | PettingZoo 1.28.0 `pong_v3`，`multi-agent-ale-py` 0.1.12，`pygame-ce` 2.5.7，ALE 0.10.1 |
| 观测 | 原始 RGB `(210,160,3)`；最多重复 4 个模拟器帧，取最后两帧逐像素最大，缩放到 84×84 后转灰度，叠 4 帧 |
| 动作 | ALE 动作码 `[0,1,3,4,11,12]`；索引 2/3 分别上下 |
| 目标侧 | `first_0`，右拍，ε=0.05 |
| 挑战者侧 | `second_0`，左拍；正式结果只固定这一侧 |
| 单局上限 | 18,000 帧 |
| 失败定义 | 目标丢掉下一个普通分（不是整局输赢） |
| 去重 | 按分叉起始四帧栈的完整 SHA-256；已用历史开局排除 |

固定协议和证据：

- [双人协议](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/pong-challenger-protocol.md)
- [正式协议 JSON](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/formal/formal-protocol.json)
- [目标权重验证](https://github.com/benyinshisan/MIAE01E1-1/blob/main/runs/pong-budget-5m-seed1/verification.json)

## 3. 已完成、可直接复用的证据

### 3.1 行为克隆挑战者

三个种子 `29102`、`29103`、`29104` 在 100 个未见的正常开局上分别赢
90、89、79 局，合计 258/300。300 局自然完赛，左侧发球罚分为零。
每份权重在正式开局前冻结哈希，九局独立重放比分、帧数、结束状态、普通得分
和发球罚分一致，并有 21:2 的完整视频。

- [实验说明与逐种子表](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/README.md)
- [正式验收](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/formal/formal-gate.json)
- [权重索引](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/formal/formal-freeze.json)
- [视频](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/demo/pong-challenger-win-21-2.mp4)

### 3.2 失败搜索与等预算结果

固定通过验收的 `29102` 学生作左方续局对手，搜索目标在右方。
64 个开发家族产生 64 条有效首分标签，其中 35 次目标丢掉首个普通分；
另有 64 个家族提供 256 个合法、独特的未标注候选。两臂各确认 64 次：

| 预算口径 | 均匀 | 代理排序 |
| --- | ---: | ---: |
| 各确认 64 次 | 25 个独特失效 / 19,792 帧 | 37 个独特失效 / 19,172 帧 |
| 共同 19,172 帧 | 24 个独特失效 / 61 次确认 | 37 个独特失效 / 64 次确认 |
| 固定 4,096 帧 | 5 个独特失效 / 13 次确认 | 10 个独特失效 / 14 次确认 |

两个全量池共享 9 个起始栈，等量池各保留 25 个。代理的独立校准只有 16 条，
阈值 0.5 的准确率为 50%，Brier 0.406；因此不能把它写成强分类器，
只能按“发现数 + 单批成本”报告。

- [搜索记录](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/search/search.json)
- [失败池](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/pong-imitation/search/failure-pools.json)
- [搜索程序](https://github.com/benyinshisan/MIAE01E1-1/blob/main/tools/run_pong_policy_conditioned_search.py)
- [等预算图](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/evidence/issue-28/pong-search-matched-budget.png)

### 3.3 一键核验

```bash
git clone https://github.com/benyinshisan/MIAE01E1-1.git
cd MIAE01E1-1
python -m pip install -r requirements-pong-challenger.txt
python -m pip install -e .
python tools/verify_pong_imitation_evidence.py \
  --root docs/evidence/pong-imitation
```

成功会输出 `formal_win_rate: 0.86`、`formal_gate: true`、
`uniform.unique_failures: 25`、`top_k.unique_failures: 37`。
该命令只复算归档，不需要权重。

## 4. 需要 Indago 接手的训练工作

### 4.1 三臂混训（主任务）

设计已冻结在
[`configs/pong-imitation-pool-study.json`](https://github.com/benyinshisan/MIAE01E1-1/blob/main/configs/pong-imitation-pool-study.json)：

| 字段 | 值 |
| --- | --- |
| 训练种子 | 29201、29202、29203 |
| 三臂 | `uniform`（中性开局）、`random-failure`（均匀搜索确认失败）、`ranked-failure`（代理排序确认失败） |
| 每臂开局 | 10–20 个，推荐 20 |
| 每开局决策上限 | 400 |
| 训练 | 12 轮，batch 128，与正式学生同架构 `pixel-geometry` |
| 留出 | `71400–71499`，共 100 个未见正常开局 |
| 主比较 | `ranked-failure - random-failure` 的整局胜率差 |
| 判定 | 交叉 bootstrap（种子 × 开局家族，30,000 次，seed 29204）95% 下界 > 0 |
| 次比较 | 两个失败臂分别对 `uniform` |

三臂数据准备流程：

1. `tools/prepare_pong_pool_openings.py` 冻结三臂开局清单和 100 个留出开局；
2. `tools/pong_imitation_data.py` 采集每臂 NPZ；
3. `tools/prepare_pong_pool_training.py` 合并基座、三臂补量和验证集；
4. `tools/pong_imitation_train.py` 训练 3 臂 × 3 种子；
5. `tools/pong_imitation_eval.py evaluate` 在 100 个留出开局上逐臂评测；
6. `tools/review_pong_pool_study.py` 生成配对差和交叉 bootstrap。

**当前阻塞（必须先修）**：第 3 步的工具在第 2 步之后会拒绝均匀臂。
`tools/prepare_pong_pool_training.py` 在
[`1199694`](https://github.com/benyinshisan/MIAE01E1-1/tree/1199694) 的
`prepare_pong_pool_training.py:439-443` 要求 `uniform` 同时满足
`failure=False` 和 `prefix_steps == 0`。但
`generate_normal_holdout` 生成的中性开局带有合法的
`NEUTRAL_PREFIX_LENGTH` 步动作前缀（归档示例为 12–13 步），
用于在 0:0 下把球送入正常回合。两者不兼容。

建议二选一，并在小样本上冒烟后再开正式训练：

- 放宽均匀臂检查：允许 `failure=False` 且合法中性前缀，仍要求起始比分 0:0、
  不与失败臂共享家族；
- 或让开局生成器为均匀臂输出真正空前缀的 0:0 状态，但这会改变“均匀正常开局”
  的语义，需在协议里明确。

修完后至少验证：三臂 NPZ 行数一致、家族不重叠、两个失败臂共享栈的
`family/seed/prefix_steps` 一致、验证集按观察哈希过滤。

### 4.2 跨种子失败标签

#25/#26 目前只在一个 5M 目标和通过验收的 `29102` 学生上完成。
seed 2、3 的原 2.5M 权重还没有可访问副本，无法复测“同一开局在不同训练种子上是否失败”。
这项依赖 MIAE01 #24 的权重交接。

### 4.3 官方 Indago 适配

官方 `drl-testing-experiments` 的 `ts` 分支没有 Pong 注册或环境适配。
当前归档里的搜索是本地 Indago 启发实现：特征来自分叉时可观测的球/球拍/运动方向，
用已确认失败初始化，再做变异、代理排序和真实模拟确认。它**不是**上游代码的
Pong 移植。若论文要写“Indago 在 Pong 上”的结论，需要明确这是本地适配，
或另做上游适配并重新验证。

### 4.4 其他训练缺口

- 容量消融（MIAE01 #27）：50k/100k/200k × 3 种子尚未运行。
- 托管 Colab（#40/#42）：只有 T4 单会话 250 万步产物；跨会话 Drive 恢复、
  500 万步长跑、CCU 和 seed 2/3 排期未验证。
- Q 值排序（#44）：在 4070 seed 1、250 万步重训 checkpoint 上 30 个有效配对中
  只有 9 个胜分动作 Q 更高，判定 `contradicted`；不能外推到 5M 目标或其他种子。

## 5. 场景与数据接口

`scenarios.json` 的每个 case：

```json
{
  "id": "development-71000-2:0",
  "seed": 671895357,
  "split": "development",
  "prefix": [[1, 1], [1, 3], [2, 0]],
  "failure": false,
  "obs_sha256": "ef6fc6d5..."
}
```

- `seed`：环境种子；
- `prefix`：双方联合动作前缀，执行后比分仍为 0:0；
- `failure`：目标是否丢掉下一个普通分；
- `obs_sha256`：分叉起始四帧栈哈希，用作去重和历史排除。

失败池记录额外包含 `case_id`、`continuation_seed`、`frames`、`score`、
`start_sha256`、`steps`。训练归档只使用
`observations`、`actions`、`phases`、`opening_seeds` 四个数组；
`prepare_pong_pool_training.py` 会复制同一基座行到三臂，保证只改变补量。

评测矩阵的每局至少保留：`case_id`、`seed`、`prefix`、`start_obs_sha256`、
`challenger_score`、`target_score`、`terminated`、`timeout`。
`review_pong_pool_study.py` 会用这些字段重算胜率和配对差。

## 6. 边界与不要混淆

- **单人 +17.933 与双人 86.0% 是不同指标**。前者是目标模型的单局评测均值，
  后者是行为克隆挑战者在双人留出开局上的胜率。
- **行为克隆不是 RL 挑战者**。当前 258/300 来自监督学习；三臂混训才是
  比较失败引导是否改善训练的实验。
- **搜索的 25 vs 37 是发现数，不是胜率**。等预算窗口要单独列出，
  不能把 64 次确认的总数和共同 19,172 帧窗口混写。
- **Q 值结论只覆盖一个 checkpoint**。不要把 `contradicted` 写成对所有
  DQN 或论文结论的否定。
- **没有托管 Colab 结论**。T4 单会话产物是本地保存的副本，不是独立云端认证；
  跨会话、CCU、500 万步都还没有。
- **权重不进 Git**。用 SHA-256 和 Git 外路径交接；不要提交 `agent.pt`、
  `checkpoint.pt`、ROM 或逐帧 NPZ。

## 7. 交接清单

- [ ] 在 Indago 侧确认三臂实验是否进入本轮报告；若进入，先修 `1199694`
      的均匀臂前缀检查并跑小样本冒烟。
- [ ] 决定三臂的训练算力来源和排期；每臂 3 个种子、12 轮。
- [ ] 确认是否只复用本地 Indago 启发搜索，还是另做官方 `ts` 的 Pong 适配。
- [ ] 从 MIAE01 #24 取得 seed 2/3 权重后，补跨种子失败标签和 Q 值复测。
- [ ] 在 Indago 文档中引用同一版本的 MIAE01 证据提交
      `74efb54dea13c31db12267b2567a835da4585ed1`，避免两边数字漂移。
- [ ] 三臂结果出来后，把 `result.json`、逐局矩阵和权重哈希回填到两个仓库。

## 8. 联系与证据位置

- MIAE01 侧维护：沈坤龙（2260031685）。
- MIAE01 训练未完成清单：
  [`docs/training-open-issues.md`](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/training-open-issues.md)
- 跨仓库追踪：[Mondayindago #14](https://github.com/benyinshisan/Mondayindago/issues/14)
- 证据根目录：
  [`docs/evidence/pong-imitation/`](https://github.com/benyinshisan/MIAE01E1-1/tree/main/docs/evidence/pong-imitation)
- 训练预算与续跑：
  [`docs/training-budget-comparison.md`](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/training-budget-comparison.md)、
  [`docs/checkpoint-resume.md`](https://github.com/benyinshisan/MIAE01E1-1/blob/main/docs/checkpoint-resume.md)
