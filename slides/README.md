# 课程展示材料

署名：陈博文 2260031814。更新：2026-12-06。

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
