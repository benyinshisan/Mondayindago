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

`selector-B.pt` 保存网络参数、选项定义与决策步数，`surrogate-B.pt` 保存三个代理成员的参数。它们用于加载评测；优化器、回放队列和模拟器中间状态未作为续训快照保存。完整训练复跑从冻结配置和输入模型重新开始。反馈代理在第二、第三轮搜索前重拟合，最后一份代理对应冷启动及前两轮确认数据，第三轮确认仍进入选项学习。

每条配对包含完整状态指纹、基础分支、干预分支、普通分结果、是否可判定及真实执行成本。候选预测值来自搜索时的代理，并非真实失效标签。`search.csv` 的 `queries` 是候选前向评分次数，集成按成员计数；`gradient_queries` 是另行记录的梯度调用。动作多样性对实际有界序列去重，不干预次数单列。

## 特征与动作含义

`context`依次为球x、球y、左球拍y、右球拍y、球是否可见、球x变化、球y变化。坐标来自84×84灰度观测的第14至76行裁剪区域；横坐标除以84，纵坐标除以63。速度项是最后两幅观测间的坐标差，两幅均检测到球时才计算。它们不是模拟器RAM或真实物理速度。

在线样本的`action`是32个选项的索引，0对应基础学生，1至31对应模型文件`options`中的短动作定义。它与模拟器动作编号不同。实际环境动作0至5依次表示NOOP、FIRE、UP、DOWN、UPFIRE、DOWNFIRE；宏中的`direction`只取2或3。

| 宏类型 | 实际序列 |
|---|---|
| `hold` | 在规定长度内执行NOOP |
| `constant` | 始终执行初始方向 |
| `alternating` | 每`period`个决策切换上下方向 |
| `blocked` | 前半段执行初始方向，后半段执行反向 |
| `base` | 继续基础学生策略 |

`duration`和`period`的单位均为决策步，每次决策最多推进4个模拟器帧。宏结束后回到基础学生，下一普通分产生+1或−1的选项学习奖励。三分类代理标签依次为0有害、1无变化、2有益；截断配对不进入分类拟合。选项奖励、有益标签与完整对局胜负是三个不同字段。

## 重新核算

在仓库根目录运行审计脚本，输入为 `results/pong_feedback/records`；再调用 `scripts/analyze_pong_feedback.py`，将输出写入新的临时目录，即可重算摘要、CSV、置信区间与两张图。统计过程不需要模拟器或 GPU。

最终胜率使用每模型50个共同家族，学习曲线使用每个预算点共同的前20个家族。置信区间交叉重采样三个方法种子与共同家族，重复5,000次，属于未作多重比较校正的探索性区间。普通学习、随机搜索及原学生参考均保留。

四份输入模型可从 [GitHub 实验附件](https://github.com/can-can-need-json/Mondayindago/releases/tag/pong-feedback-inputs-20261210) 下载，逐文件与压缩包校验见 [input-manifest.json](input-manifest.json)。GitHub 附件 SHA-256 已与本地压缩包核对。本目录版本化保存新产生的小模型。ROM、编译工具和字体源文件不进入 Git。正式矩阵成本与工程开销分开记录。

## 完成规模与验收

正式矩阵包含45次方法训练、135份选项模型检查点、54份集成代理检查点、1,512条配对及28,666条在线选项样本。4,050局学习策略评测和150局零适应参考通过普通分、奖励、处罚与共同家族顺序检查；最终预算评测2,250局，无超时及歧义计分。

各方法独立运行口径的训练与搜索总和17,999,938帧；共享冷启动后的实际训练与搜索16,815,982帧。学习策略评测43,724,891帧，参考评测1,630,473帧，封存准备2,400帧。工程验证与中断／重复尝试另列。

`execution-timeline.json`保留九个任务的原始写入时间与GPU采样范围。`engineering/queue/`保存主队列及辅助任务日志；`engineering/duplicate-queue/`保存一次被停止的重复排程、恢复说明及重复性核验。其150k、275k模型文件哈希、20局评测及490条在线样本与正式对应记录一致。

`demonstrations/`保存按固定排序选出的首条有益与首条有害反馈配对，含GIF、PNG和逐步动作／目标Q值。回放恢复原始分叉并逐项匹配记录，额外1,544帧仅作说明，不加入训练或封存评测。两类示例分别见[有益回放](demonstrations/beneficial.gif)和[有害回放](demonstrations/harmful.gif)。

课程文件与校验结果见`delivery-validation.json`。正式PPTX通过17页、10张原生表、2张带嵌入数据的原生图表检查，并逐页检查渲染；课堂PowerPoint与投影实测由团队执行。
