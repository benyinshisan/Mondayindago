# 课程展示材料

署名：沈坤龙 2260031685、陈博文 2260031814。更新：2026-12-13。

## 2026-12-13 英文学术视觉版 · 去 AI 味与最新实验同步（31 页第二次 Pre）

本版为最新交付入口，包含 [可编辑英文学术演示稿](Monday-Indago-english-academic.pptx)、[31 页 PDF 预览](Monday-Indago-english-academic.pdf)、[30 分钟中文排练提示与 10 题预期问答](Monday-Indago-english-academic-speaker-notes.md) 与 [Manim CE Pong 动画源码](manim_pong_scenes.py)。

- **小组分工（首页已列明，依据 GitHub 贡献记录）**：
  - **沈坤龙（Kunlong Shen · 2260031685，`@benyinshisan`）**：官方 Parking 复现、BiGym 2.0 具身安全 / 严重度排序 / 边界修复 / LLM 代码测试、PPT 整理制作（主讲与对应 QA：第 1–7 页、第 15–26 页）
  - **陈博文（Bowen Chen · 2260031814，`@can-can-need-json`）**：Pong 配对行为搜索与 40 万帧等预算反馈实验、Parking 摘要核验与课程报告（主讲与对应 QA：第 8–14 页）
- **结构规格**：31 页 16:9（26 页主线 + 5 页数据备份 B1–B5），全稿 31 页中英文文案均经去 AI 味润色（改用直接陈述，去除戏剧化口号与多余破折号），并补全易混淆缩写（`HER`、`DQN`、`Latin hypercube`、`in-dist.`、`Hypothesis 3` 等）。
- **四段内嵌翻页自动播放 MP4 视频**：
  - **第 9 页**：Manim CE 重绘 Living Pong 同状态双分支分叉机理动画（`pong_paired_fork_manim.mp4`，MUST 浅色学术配色，改编自 `MIAE01E1-1` `s18` 场景；翻页自动播放、结束后停留在总结末帧）
  - **第 12 页**：Manim CE 重绘 31 宏动作搜索演化动画（`pong_macro_search_manim.mp4`，从随机探索 `15.9` → 原版 Indago 坍缩 `1.4` → 反馈闭环拓宽 7× 至 `9.9`，改编并拓展自 `MIAE01E1-1` `s20` 场景；翻页自动播放、结束后停留在总结末帧）
  - **第 14 页**：真实 Atari Pong 双分支对比录像（`pong_real_replays.mp4`，由 `results/pong_feedback/demonstrations/beneficial.gif` 与 `harmful.gif` 裁剪拼接转码，去除中文覆层；翻页自动循环播放）
  - **第 21 页**：BiGym 2.0 `PickBoxG1` 官方策略 `astra-s2` 实拍分屏对比视频（`pick_box_astra_compare.mp4`，种子 620000；翻页自动播放、结束后停留在终态对比帧）
- **内容覆盖**：开篇复现 Pre 1 官方流程图与三案例背景、介绍 Parking / Pong / BiGym 2.0 三个测试环境；完整串联官方 Parking 复现（含 `0.457` 过滤漂移审计）、Pong 40 万帧等预算反馈实验（`1.4 → 9.9` 与 `574/576` 小空间诊断）、BiGym 2.0 PPO 悬停修复与 6D 脆性、Issue #29 边界卡死诊断与轴回退修复（`54 → 100`、`5/5 → 3/5`）、**第 19 页新版预算扩展 + 多样性权衡矢量双图**（`47% → 81%`、`0.91` 熵，替代易误导的热力图）、PickBox 严重度排序（`85 vs 17`、`16 → 20` 及事后 `22` 边界）、50 组同场景双策略先导发现（`2/30` 双成功隐性撞柜），以及 **第 23 页新增 `experiments/g1_program/` 四模型 LLM 生成 G1 控制代码红队测试与 PPO 可达性复核**。
- **视觉与兼容性**：复用第一次 Pre 的官方 TOSEM 论文流程图（第 2 页）、Parking 论文原图 Fig. 1A（第 5 页）与第 8 页引导路径机理图视觉呼应（第 18 页边界卡死与轴回退修复），并搭配 5 张统一风格定制等距科研插画（AI 辅助生成已于第 24 页披露）、2 段 Manim CE 重绘动画、2 段实拍对比视频与原创矢量 SVG 图表；全稿 899 处主题色引用已固化为显式 RGB（`schemeClr = 0`），避免在 PowerPoint / WPS / 深色模式下出现文字与色块融合；PDF 由 Microsoft PowerPoint 直接导出并逐页目视核验。

## 2026-12-10 反馈改进版

本轮交付以 [反馈改进演示稿](Monday-Indago-feedback-presentation.pptx)、
[PDF 预览](Monday-Indago-feedback-presentation.pdf)和
[中文讲稿、时间安排及问答](feedback-speaker-notes.md)为入口。
主线为官方 Parking 复现、Pong 配对净收益搜索及挑战者学习的等成本验证。
14 页主展示计划 11 分钟，另附 3 页备用。曲线与表格使用
`results/pong_feedback/analysis.json`，数据口径与课程报告一致。

构建入口为 `scripts/build_feedback_slides.mjs`。该版含原生可编辑表格与图表，
最终交付检查涵盖 PPTX 结构、图表内嵌数据、字体、逐页图像及 PDF。
两次实际彩排、三人讲解分工、课堂设备测试继续在 #3、#19 记录；
计划时长不充当实际试讲记录。下面保留前一版材料及其当时的审核记录。

- [可编辑演示稿](Monday-Indago-presentation.pptx)：14 页主展示，3 页备用，16:9。
- [中文讲稿与时间安排](speaker-notes.md)：主讲计划 12 分钟，六项问答及彩排记录。

内容依次涵盖原论文、Parking 官方基线、失效多样性、Pong 配对行为搜索、
三目标学习、等总成本控制和研究责任。BiGym 作为已有迁移场景，单列证据范围。
本轮不恢复此前作废的 STS2 路线，也不生成尚待要求确认的最终 report。

数值来自仓库已有 Parking/BiGym 归档及本轮 Pong 原始记录，来源逐页列出。
演示图表与表格可直接编辑。实际试讲时长、三人分工和课堂设备检查在 #3 记录。

构建说明：`Monday-Indago-presentation.pptx` 由 [scripts/build_course_slides.mjs](../scripts/build_course_slides.mjs)
生成，运行需安装 Node.js 并将环境变量 `ARTIFACT_TOOL_ENTRY` 指向本地已安装的 `@oai/artifact-tool` 入口文件。

## 12.14 Pre 口径统一与导出检查（2026-12-10）

- **主线口径**：以 `Monday-Indago-presentation.pptx`（14 页主展示 + 3 页备用）为准，主线为 **Parking 官方复现 + Pong 跨目标行为搜索**；BiGym 2.0 作为已归档迁移场景置于 Slide 13 与 Slide 15（备用 A）。
- **可选视频**：若答辩现场演示机已挂载 `/mnt/kuorong/workplace/bigym2-assets/videos/`，可在 Q&A 或备用 A 环节外链播放 `pick_box_opus99_split.mp4`；主讲流程不强依赖外置视频。
- **渲染核验**：已通过 `libreoffice --headless --convert-to pdf` 导出 17 页 PDF（231 KB）确认版面可正常渲染；课堂投影字体与现场试讲仍在 #19 / #3 跟踪。
