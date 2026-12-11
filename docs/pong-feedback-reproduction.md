# 反馈实验复跑与归档约定

署名：陈博文 2260031814。关联 #24。

## 输入和运行环境

本次验证平台为 Windows 与 RTX 3080 Laptop GPU，Python 3.12.16、PyTorch 2.4.1+cu121。核心依赖沿用 MIAE01 的已验证环境；双人环境为 PettingZoo 1.28.0、Multi-Agent ALE 0.1.12、pygame-ce 2.5.7。Atari ROM 来自 ale-py 0.10.1，运行时检查 ROM SHA-256。

适配器依赖 MIAE01E1-1 提交 `ab0e2259fab8fcbbcbf13a950d186ac43cf461a3`。将该仓库的固定版本置于独立目录，由 `--upstream` 和 PYTHONPATH 指向。不会修改其文件。权重目录应包含：

- `agent-pong-5m-seed1.pt`
- `agent-pong-5m-seed2.pt`
- `agent-pong-5m-seed3.pt`
- `agent-29102.pt`

加载器从上游验证清单读取预期哈希，再核验输入。ROM 不进入本仓库。

四份输入模型已保存在 [关联 GitHub 附件](https://github.com/can-can-need-json/Mondayindago/releases/tag/pong-feedback-inputs-20261210)。下载后先按 [输入清单](../results/pong_feedback/input-manifest.json) 核对压缩包及逐文件哈希，再解压到独立权重目录。附件位于本次开发 fork，研究 PR 与本仓库文档使用同一固定链接。

## Windows 双人后端

`scripts/build_pong_windows.ps1` 在指定临时目录下载并校验便携 GCC、zlib 与 Multi-Agent ALE 原源码，生成本地 DLL。构建过程中不安装系统服务、不启用 WSL、不修改全局 PATH。实际构建信息见 `docs/windows-pong-build.json`。编译工具和第三方依赖仍遵循各自许可证，构建脚本不改变模拟器游戏逻辑。

将构建目录的 deps、核心依赖目录、上游仓库根目录及本仓库 src 加入 PYTHONPATH。真实后端检查覆盖普通分、发球处罚、动作映射、记分牌与完整状态恢复。

## 训练与分析

使用 `scripts/run_feedback_windows.ps1` 传入 Python、上游、权重、依赖和输出目录。脚本默认两个工作进程，并调用 `experiments/configs/pong_feedback_reproduction.json`。该配置保留冻结协议的全部实验参数，将工程试验排除来源指向仓库中的归档副本；原始参数文件 `pong_feedback.json` 保持冻结版本。输出目录必须独立；未完成运行保留 started.json，脚本拒绝覆盖，需先检查原因。完成的独立目标/种子运行可识别 complete.json，避免重复执行。

`run_pong_feedback.py` 负责准备开局、零适应参考、配对搜索、在线学习与固定检查点评测。`analyze_pong_feedback.py --raw <输出目录> --out <分析目录>` 从逐次记录重新计算胜率、配对差、区间、搜索统计及图表。报告和展示读取同一 analysis.json。

若只核验保存的策略，使用同一环境与PYTHONPATH调用 `scripts/evaluate_feedback_checkpoint.py`，指定原始记录目录、目标、方法种子、方法名、预算、输入权重和新的输出文件。默认重放该检查点全部封存对局，`--limit` 可限定为前几局检查；程序核验模型哈希、加载参数并逐项比较归档对局。本机已对目标1、方法种子2411、反馈臂400k模型重放前三局，所有记录字段一致，额外29,459帧作为工程验证归档，不增加正式评测样本数。

## 输出说明

| 文件 | 含义 |
|---|---|
| environment.json | 设备、软件、输入模型哈希和完整运行配置 |
| sealed.json | 封存开局及观测哈希 |
| reference-target-N.json | 原学生零适应完整对局 |
| cold.json | 冷启动配对、指纹、结果和实际帧数 |
| search.json | 各轮候选、预测、配对结果与累计成本 |
| online-options.jsonl | 在线训练的上下文、选项、奖励、决策及帧计数 |
| training-B.json | 固定预算的训练历史、成本与模型哈希 |
| evaluation-B.json | 固定检查点的逐局原始结果 |
| selector-B.pt / surrogate-B.pt | 本轮生成的模型参数 |
| complete.json / completed.json | 独立运行及完整矩阵完成标志 |

搜索标签仍基于固定学生续局；最终比赛由学习后的选择器执行。评测时不使用状态回滚、未来观测或封存结果反馈。原始预测不能替代真实配对标签，局部发现不能替代完整比赛结果。

`results/pong_feedback/` 禁用 Git 换行转换，保留实际归档字节。`manifest.json` 的 SHA-256 用于检查下载文件与原始归档是否一致，避免 Windows 和 Linux 换行差异改变原始文件校验值。

下载后可运行 `scripts/verify_feedback_manifest.py --results results/pong_feedback` 核对全部正式原始文件。添加 `--git-ref HEAD` 会同时检查 Git 提交中保存的字节，适用于交付前核验。

## 预算与统计

正式学习预算每臂每种子400k实际帧，包含搜索成本；评测帧及零适应参考另列。代理与模型运算消耗用耗时和设备记录描述。统计在共同开局上作配对差，再交叉重采样训练种子与开局家族；方法种子数为3，区间按探索性结果解释。

## 报告和展示生成

`assemble_feedback_report.py` 从正式摘要和审计结果填充报告源文件，再由 `build_feedback_report.py` 生成 PDF。`docs/references.bib` 对应正文参考文献。报告导出使用本机字体目录和 ReportLab，未包含字体源文件。

课程提交文件名为 `docs/deliverables/indago-reproduction-paper.pdf`，对应可编辑源 `docs/course-report.md`。

`build_feedback_slides.mjs` 读取同一摘要与叙述生成可编辑 PPTX 和逐页讲稿，运行环境需提供 `ARTIFACT_TOOL_ENTRY`。正式 PPTX 还需核对17页、10张原生表、2张图表及嵌入数据。`export_feedback_slides.mjs` 从验证后的 PPTX 导出展示 PDF 与逐页预览，字体准备工具为 `prepare_feedback_fonts.py`，通过 `PDF_FONT_DIR` 指定本地字体副本。图表只在显示层保留六位小数，原始摘要保持完整数值。

首次运行的 seed-1 工程试验与正式数据分开保存。复跑者可更换输出目录重新执行，但应保留固定参数和模型来源；更改超参数或训练预算时使用新的实验标识。

## 执行后核对

冻结实现中的静态净收益在最大预测净收益非正时不干预；反馈臂加入探索评分并始终选择候选。因此静态与反馈的比较同时覆盖反馈更新、探索评分和拒绝干预规则。训练实现与配置保持ca88186原样，报告按实际执行说明这些差异。

正式矩阵审计通过4,050局学习策略评测、150局参考、1,512条配对、28,666条在线样本及135份选择器哈希。目标2/2413的非计划重复段在150k与275k模型检查点得到相同文件哈希，其已保存20局评测及490条在线样本也完全相同；该检查描述本机固定环境的重复性。跨硬件复跑应保留环境清单并分别检查轨迹与统计结果。
