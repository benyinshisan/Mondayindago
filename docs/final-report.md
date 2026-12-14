# 从辅助学习到安全风险探测

**From Learning Aid to Safety Probe**  
沈坤龙 2260031685　陈博文 2260031814

[中文报告](deliverables/indago-final/indago-reproduction-paper.pdf) · [English report](deliverables/indago-final/indago-reproduction-paper-en.pdf) · [LaTeX 源码](report-latex/) · [源文件压缩包](deliverables/indago-final/indago-reproduction-source.zip) · [提交核对表](deliverables/indago-final/indago-reproduction-checklist.pdf) · [课堂演示](../slides/Monday-Indago-english-academic.pptx)

## 从研究问题查阅实验材料

| 报告页 | 问题 | 主要材料 |
| --- | --- | --- |
| 1–2 | 历史失败如何影响搜索结果？ | [原论文精读](paper-notes.md)、[官方工件与设置](official-repro.md)、[六种方法的逐种子统计](../results/official_parking/summary.json) |
| 3–4 | 怎样判断一次动作是否帮助了挑战者？ | [首轮跨目标对照](pong-behaviour-results.md)、[反馈协议](pong-feedback-protocol.md)、[净收益实现](../src/indago_lite/pong_feedback.py)、[训练与回放](pong-feedback-reproduction.md) |
| 4 | 同样帧预算下能否赢得更多比赛？ | [候选选择](../results/pong_feedback/search.csv)、[逐局结果](../results/pong_feedback/games.csv)、[配对区间](../results/pong_feedback/contrasts.csv) |
| 5 | 首选方向受阻时换轴有什么代价？ | [初始试验](bigym2-empirical-findings.md)、[冻结 PPO 的配对验证](../results/bigym2/reach_target_dual/issue29_ppo/README.md) |
| 6 | 如何在失败率饱和时区分后果？ | [搬箱分级](../results/bigym2/pick_box/table_phase3.md)、[排序协议](indago-priority-protocol.md)、[重排与新样本](../results/bigym2/pick_box/priority/README.md)、[过程监测先导汇总](../slides/Monday-Indago-english-academic.pdf)第 22、31 页 |
| 7 | 哪些失败可以交给程序开发者复查？ | [四份冻结程序](../experiments/g1_program/comparison.md)、[配对统计](../results/bigym2/g1_program/comparison.json)、[PPO 复核](../results/bigym2/g1_program/comparison_ppo.json) |
| 8 | 如何解释选择偏差及仿真风险？ | [研究责任](study-responsibilities.md)、[训练记录筛选分析](../slides/Monday-Indago-english-academic.pdf)第 27 页 |

## 统计口径

- 泊车按每种方法十批合计 100 个配置比较。固定五簇的补充分析用于比较输入和轨迹分布。
- Pong 首轮使用本组 DQN 复现项目的共享对局。第二轮独立封存开局，4,050 局包含最终预算下的 2,250 局。
- 触达初始对照每种方法 200 次，冻结策略换轴验证每种主要方法 100 次，两批分别报告。
- 搬箱新样本共执行 100 次，各规则按其中 60 个名额计分。50 对接触监测使用单独的场景及种子。
- 控制程序之间共用随机测试输入。定向测试按程序独立选样，参考策略复用入选的目标和种子。

## 版本

本版整合 31 页演示和三类任务。12 月 10 日的[反馈实验阶段报告](deliverables/indago-reproduction-paper.pdf)及其[生成稿](course-report.md)保留原有路径。两版报告的编译入口互相独立。
