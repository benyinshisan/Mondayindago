# From Learning Aid to Safety Probe

**从辅助学习到安全风险探测**  
沈坤龙 Kunlong Shen 2260031685　陈博文 Bowen Chen 2260031814  
Macau University of Science and Technology · AI Applications · December 2026

## 选用与编译

| 文件 | 用途 |
| --- | --- |
| `main-zh.tex` | 简体中文课程论文 |
| `main.tex` | 英文课程论文 |
| `checklist.tex` | 一页提交核对表，按报告页码与 31 页课堂演示对应 |
| `layout.tex` | 公用版式、页眉与作者栏 |
| `references.bib` | 两版共用的 BibTeX 文献库 |

在 Overleaf 中选择相应主文件，编译器选 XeLaTeX。也可在本目录使用以下任一方式编译中文稿。英文稿与核对表只需替换文件名。

```sh
latexmk -xelatex main-zh.tex
```

```sh
tectonic -X compile main-zh.tex
```

表格、公式和三幅矢量图均在主文件内。排版沿用 kourgeorge/arxiv-style 的 arxiv.sty，随附 MIT 许可证 License.txt。西文字体使用 TeX Gyre Termes 和 Heros。中文使用 Noto Serif SC 的两份字形子集，许可见 fonts/OFL.txt。加入新汉字时，可在 layout.tex 中将子集改为完整的 Noto Serif SC 字体。

## 阅读顺序

1. 第 1 至 2 页说明测试目标，对照原论文的泊车实验，比较六种搜索设置。
2. 第 3 至 4 页从同一状态下的动作干预推导反馈规则，再用两轮完整对局检验学习收益。
3. 第 5 至 6 页分析双臂触达的边界停滞、搬箱事件严重度和操作过程中的碰撞。
4. 第 7 至 8 页用参考策略复核程序反例，讨论适用范围、研究责任与结论。
