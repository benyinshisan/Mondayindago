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

## Windows 双人后端

`scripts/build_pong_windows.ps1` 在指定临时目录下载并校验便携 GCC、zlib 与 Multi-Agent ALE 原源码，生成本地 DLL。构建过程中不安装系统服务、不启用 WSL、不修改全局 PATH。实际构建信息见 `docs/windows-pong-build.json`。编译工具和第三方依赖仍遵循各自许可证，构建脚本不改变模拟器游戏逻辑。

将构建目录的 deps、核心依赖目录、上游仓库根目录及本仓库 src 加入 PYTHONPATH。真实后端检查覆盖普通分、发球处罚、动作映射、记分牌与完整状态恢复。

## 训练与分析

使用 `scripts/run_feedback_windows.ps1` 传入 Python、上游、权重、依赖和输出目录。脚本调用冻结的 `experiments/configs/pong_feedback.json`。输出目录必须独立；未完成运行保留 started.json，脚本拒绝覆盖，需先检查原因。完成的独立目标/种子运行可识别 complete.json，避免重复执行。

`run_pong_feedback.py` 负责准备开局、零适应参考、配对搜索、在线学习与固定检查点评测。`analyze_pong_feedback.py --raw <输出目录> --out <分析目录>` 从逐次记录重新计算胜率、配对差、区间、搜索统计及图表。报告和展示读取同一 analysis.json。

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

## 预算与统计

正式学习预算每臂每种子400k实际帧，包含搜索成本；评测帧及零适应参考另列。代理与模型运算消耗用耗时和设备记录描述。统计在共同开局上作配对差，再交叉重采样训练种子与开局家族；方法种子数为3，区间按探索性结果解释。

首次运行的 seed-1 工程试验与正式数据分开保存。复跑者可更换输出目录重新执行，但应保留固定参数和模型来源；更改超参数或训练预算时使用新的实验标识。
