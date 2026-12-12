# Indago 课程十项要求审查

审查日期为 2026 年 12 月 12 日。下表按仓库中可检查的成果判断。阅读理解的个人掌握程度、实际课堂展示和教师评分不能从文件推定。

现有正式交付采用 Parking 单案例复现和 Pong 反馈净收益扩展。新做的 PickBox 严重故障重排是另一项实验。若将其作为本次主要改进，需要让讲稿、幻灯片和报告回答同一个研究问题。

| 任务 | 现有正式交付 | 若改用 PickBox 重排作为主要改进 |
|---|---|---|
| 1 阅读理解 | [精读笔记](paper-notes.md)与[报告](course-report.md)第 2 节覆盖代理训练、失败初始化、搜索、真实执行及局限。 | 共用。需说清上游候选生成与下游执行排序的区别。 |
| 2 准备展示 | [17 页幻灯片](../slides/Monday-Indago-feedback-presentation.pptx)和[讲稿](../slides/feedback-speaker-notes.md)已备。 | 未覆盖新实验。第 4–14 页讲 Pong 或其结论，不能直接作为新方法的展示。 |
| 3 复现 | [官方 Parking](official-repro.md)完成六种方法，每种 10×10 个配置。原论文为 10×100，搜索预算由每配置 5 秒缩至 3 秒，失败初始化筛选比例有变化。 | 共用单案例复现。明确原始轨迹未随库归档及与论文的设置差异。 |
| 4 发现问题 | 报告第 3 节提出候选集中、有害干预和训练成本问题。 | [PickBox 原始汇总](../results/bigym2/pick_box/table_phase3.md)表明 Astra 的 sampling 与 GA 均为 100 次失败，但掉箱或边缘碰撞分别为 85、17 次。 |
| 5 设计方法 | [Pong 协议](pong-feedback-protocol.md)与报告第 4 节给出标签、打分和反馈。 | [重排协议](indago-priority-protocol.md)给出 5 近邻、相关性加权、同票多样性与反馈开关。 |
| 6 实现方法 | [Pong 代理](../src/indago_lite/pong_feedback.py)和[运行脚本](../scripts/run_pong_feedback.py)已提供。 | [重排算法](../src/indago_lite/pickbox_priority.py)、[离线评估](../scripts/evaluate_pickbox_priority.py)和[分批仿真执行](../scripts/run_priority_fresh.py)均已实现。 |
| 7 实验验证 | [Pong 审计](../results/pong_feedback/audit.json)记录 4,050 局学习策略评测与 150 局参考。最终相对现有 Indago 的[三组区间](../results/pong_feedback/contrasts.csv)均覆盖零。 | 已完成[等预算回放和消融](../results/bigym2/pick_box/priority/summary.csv)及 [100 个新配置的仿真验证](../results/bigym2/pick_box/priority/fresh_summary.csv)。支持评价候选优先级，不能推断端到端耗时或跨任务收益。 |
| 8 研究责任 | [责任说明](study-responsibilities.md)及报告第 9 节覆盖伦理、社会、法律与安全。 | [实验报告](../results/bigym2/pick_box/priority/README.md)已补充分级偏好、误用风险、资源来源与实体部署边界。正式课程报告仍需整合。 |
| 9 实际展示 | 仓库未见实际展示记录。准备材料、试讲和课堂展示应分开判断。 | 同左。 |
| 10 总结报告 | [11 页报告](deliverables/indago-reproduction-paper.pdf)与[源稿](course-report.md)已提供。 | 尚未纳入。源稿第 8 节仅将 BiGym 列为项目背景。 |

## 第 7 项的证据边界

核对了 6 个输入文件的 SHA-256，并用[每批选中的下标](../results/bigym2/pick_box/priority/trials.csv)回查两份原始记录的故障标签。主分析排除无分数的 random 候选组，共九组，每组 60 次，包括前 20 次共同冷启动。共计 540 个回放名额，九组候选中没有摔倒样本。下表按每组 10 个输入区域统计至少出现一次严重故障的区域数，总计 90 个组内区域。区域数不能解释为不同缺陷的数量。

| 方法 | 掉箱或边缘碰撞 | 命中率 | 命中区域 |
|---|---:|---:|---:|
| 按归档代理分数排序 | 274 | 50.7% | 59 |
| 仅选离已测点最远的配置 | 276 | 51.1% | 72 |
| 已有等权反馈近邻 | 301 | 55.7% | 63 |
| 预先指定的完整方法 | 302 | 55.9% | 67 |
| 去掉相关性加权的消融版本 | 304 | 56.3% | 69 |

完整方法比已有反馈近邻只多命中 1 次。改为每组 76 次时，二者分别命中 365、367 次。按[同一数据的 200 种批次顺序](../results/bigym2/pick_box/priority/orders.csv)比较，完整方法相对已有反馈近邻赢 142 次、平 10 次、输 48 次。这些排列共享数据。现有证据支持在失败率饱和的候选池内研究严重度重排，尚不能确认特征加权具有稳定增益。简化版是看过消融结果后的选择。

新增的 Opus sampling 仿真将每批选择提前锁定，按方法分别计入 60 次测试。原分数、反馈近邻、完整版、简化版各命中 16、19、19、20 次。新配置与旧 Opus 配置无精确重复，但重新拟合了共同上游代理。新旧实验分开报告。[对照表](../results/bigym2/pick_box/priority/comparison.html)可切换数据范围。

## 交付建议

若沿用目前的正式报告与演示稿，可将 PickBox 作为补充实验，单独标注数据来源、预算和边界。若选择它为主要改进，优先改写研究问题、方法、对照和结论，同步更新第 2、8、10 项。第 9 项按现场实际情况记录。
