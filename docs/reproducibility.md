# 可复现性记录（Issue #1）

> **已作废（2026-11-17 换题）**：本文档记录的是早期 CartPole 探索的可复现性，**不是**官方 Indago 的复现记录。正式复现见 [official-repro.md](/home/cgzzzz/.t3/projects/indago/docs/official-repro.md)。
>
> 目的：证明“别人拿到这个仓库，能按 README 跑起来”，并记录一次干净运行的硬件、命令、耗时与产物。
>
> 验证日期：2026-11-26；机器：Linux，16 vCPU，29 GiB RAM，NVIDIA GeForce RTX 4070 Ti SUPER（16 GB；实验实际使用 CPU）。

---

## 1. 环境

| 项 | 值 |
|---|---|
| Python | 3.12.16（`uv venv --python 3.12`） |
| 包管理 | `uv`（`uv.lock` 已锁定） |
| 主要依赖 | `stable-baselines3 2.9.2`、`torch 2.15.0`、`gymnasium`、`scikit-learn 1.9.1` |
| 设备 | CPU（PPO 小模型，CPU 足够；GPU 不是必需） |

安装：

```bash
uv sync --extra dev
```

结果：成功创建 `.venv`，安装全部依赖（含 dev 的 pytest/ruff）。

---

## 2. 单元测试

```bash
uv run pytest -q
```

结果：

```
15 passed in 1.99s
```

覆盖：

- `tests/test_env.py`：配置空间、显式 reset、失败判定、批量执行；
- `tests/test_surrogate.py`：进度过滤、分类器学习、概率输出、saliency；
- `tests/test_search.py`：random/sampling/HC/GA 的边界与预算；
- `tests/test_diversity.py`：轨迹填充、表示、coverage/entropy 范围。

---

## 3. 冒烟测试（从零）

```bash
rm -rf /tmp/indago_smoke
uv run python -m indago_lite.cli run \
  --config experiments/configs/cartpole_smoke.yaml \
  --out /tmp/indago_smoke --force
```

结果：约 **10.5 秒**完成 12k 步 PPO、4 个 checkpoint、160 条训练进度样本、200 条最终测试、代理模型、10 种方法 × 2 trials × 8 配置。

> 冒烟配置故意使用弱智能体（12k 步），失败率很高，所有方法都会饱和；它只验证流水线，不用于结论。

---

## 4. 主实验

```bash
uv run python -m indago_lite.cli run \
  --config experiments/configs/cartpole.yaml \
  --out results/cartpole --force
```

结果：约 **2 分钟**（16 vCPU）完成：

- PPO 50,000 步，20 个 checkpoint；
- 20 × 120 = 2,400 条训练进度样本；
- 600 条最终测试样本；
- 代理模型网格（3 种层数 × 5 个种子 = 15 次训练）；
- 10 种方法 × 5 trials × 30 配置 = 1,500 次真实 episode；
- 聚合与图（图需单独 `plot`，约数秒）。

关键产物：

```
results/cartpole/
  cache/agent/final_model.zip
  cache/agent/checkpoints/ckpt_*_steps.zip
  cache/datasets.npz
  cache/surrogate.pt / .json
  raw/trials.json
  summary.json / summary.csv
  figures/*.png
```

---

## 5. 关键数字核对

| 指标 | 值 | 来源 |
|---|---|---|
| 最终智能体失败率 | 11.3%（68/600） | `cache/final_summary.json` |
| 训练进度数据失败率 | 53.7%（1288/2400） | `cache/progress_summary.json` |
| 代理模型 precision | 82.0% | `cache/surrogate.json` → `test.precision` |
| 代理模型 recall | 44.0% | 同上 |
| 代理模型 AUC | 0.791 | 同上 |
| random 失败数 | 2.4 ± 1.1 | `summary.json` |
| sampling 失败数 | 30.0 ± 0.0 | 同上 |
| hc_saliency_fail | 18.4 ± 2.4 | 同上 |

---

## 6. 已知差异 / 非确定性

- **训练数据**：用 checkpoint 在测试分布上的评估近似训练日志，不是真实训练 episode；这会影响代理模型的失败标签分布。
- **分布偏移**：测试域比训练域宽；这是有意为之，用于制造非平凡失败。
- **随机性**：PPO 训练、checkpoint 采样、搜索、聚类都有随机种子；固定种子可复现，但不同 BLAS/硬件可能有细微数值差异。
- **聚类**：k-means 的 `n_init=10`、silhouette 的 20% 规则、10 次聚类平均；不同 sklearn 版本可能给出略有差异的 $k$。
- **图**：`plot` 依赖 `raw/trials.json`；如果删除 raw，需要重跑搜索。

---

## 7. 结论

- 干净环境可安装、可测试、可冒烟、可复现主实验。
- 主实验在单机 CPU 上约 2 分钟，适合课程迭代。
- 建议在提交前用 `uv sync --extra dev` + `pytest` + smoke 做一次最终门禁。
