# 反馈净收益挑战者实验归档

署名：陈博文 2260031814。关联 [Issue #24](https://github.com/benyinshisan/Mondayindago/issues/24)。

本目录对应本机 RTX 3080 的新增实验，与 `results/pong_behaviour` 中此前共享的实验分开。训练实现固定为 `ca88186`，双人适配器固定为 `ab0e2259fab8fcbbcbf13a950d186ac43cf461a3`。参数见 [冻结协议](../../docs/pong-feedback-protocol.md)，环境见 `environment-validation.json` 与 `records/environment.json`。

## 数据入口

| 入口 | 内容 |
|---|---|
| `records/` | 正式矩阵的逐次配对、训练样本、模型、逐局评测和完成标志 |
| `analysis.json` | 各目标、方法、预算的统计汇总和配对比较 |
| `games.csv` | 每个检查点的每局胜负、分差、超时及帧数 |
| `search.csv` | 有益、有害、无变化、截断、动作集中度及搜索成本 |
| `results.csv` / `contrasts.csv` | 胜率、区间、成本和反馈相对各对照的配对差 |
| `audit.json` | 预算、哈希、开局隔离和计分契约检查 |
| `source-verification.json` | 实际源码与冻结 Git 版本的哈希对应，区分源码换行与原始记录字节 |
| `manifest.json` | 正式原始文件的字节数与 SHA-256 |
| `gpu-monitor.jsonl` | 每30秒的GPU采样；字段顺序为使用率%、显存MiB、功耗W、温度℃ |
| `engineering/` | 工程试验、首次中断尝试及其独立说明 |

## 记录层次

每个 `target-N/seed-S/` 对应一个固定目标和一个方法种子。`cold.json` 是该运行共用的冷启动配对，四个搜索辅助臂在独立运行成本中各承担完整冷启动成本。`ordinary`、`random`、`indago`、`net`、`feedback` 五个子目录使用相同的选项学习器和累计预算。

`training-B.json` 给出训练帧、搜索帧、实际累计帧、更新次数、阶段耗时和模型哈希。`evaluation-B.json` 保存固定检查点的共同封存对局。`online-options.jsonl` 逐行保存在线学习的上下文、所选选项和下一普通分奖励；搜索辅助样本由 `cold.json`、`search.json` 的可判定配对转换。

每条配对包含完整状态指纹、基础分支、干预分支、普通分结果、是否可判定及真实执行成本。候选预测值来自搜索时的代理，并非真实失效标签。`search.csv` 的 `queries` 是候选前向评分次数，集成按成员计数；`gradient_queries` 是另行记录的梯度调用。动作多样性对实际有界序列去重，不干预次数单列。

## 重新核算

在仓库根目录运行审计脚本，输入为 `results/pong_feedback/records`；再调用 `scripts/analyze_pong_feedback.py`，将输出写入新的临时目录，即可重算摘要、CSV、置信区间与两张图。统计过程不需要模拟器或 GPU。

最终胜率使用每模型50个共同家族，学习曲线使用每个预算点共同的前20个家族。置信区间交叉重采样三个方法种子与共同家族，重复5,000次，属于未作多重比较校正的探索性区间。普通学习、随机搜索及原学生参考均保留。

四份输入模型可从 [GitHub 实验附件](https://github.com/can-can-need-json/Mondayindago/releases/tag/pong-feedback-inputs-20261210) 下载，逐文件与压缩包校验见 [input-manifest.json](input-manifest.json)。GitHub 附件 SHA-256 已与本地压缩包核对。本目录版本化保存新产生的小模型。ROM、编译工具和字体源文件不进入 Git。正式矩阵成本与工程开销分开记录。
