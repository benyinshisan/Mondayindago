"""Build a self-contained, printable comparison from the audited CSV tables."""

import argparse
import csv
from html import escape
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "results/bigym2/pick_box/priority"
NAMES = {
    "score": "原分数排序", "feedback": "已有反馈近邻",
    "weighted_diverse_feedback": "完整方法", "diverse_feedback": "简化方法",
    "uniform": "均匀随机期望", "first": "按原顺序", "reverse": "原分数逆序",
    "farthest": "纯最远点", "centroid": "两类质心", "static": "静态近邻",
    "diverse_static": "静态近邻 + 多样性", "weighted_static": "加权静态近邻",
    "weighted_feedback": "加权反馈近邻", "weighted_diverse_static": "加权静态近邻 + 多样性",
}
COLORS = ("#63758c", "#185ac2", "#ad5507", "#007666")


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fmt(value):
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def panel(index, title, records, regions, note):
    data = {r["rule"]: r for r in records}
    if set(data) != set(NAMES) or len(records) != len(data):
        raise ValueError(f"Rule mismatch in {title}")
    paid = int(data["score"].get("total_paid") or data["score"]["paid"])
    reference = float(data["feedback"]["hits"])
    html = [f'<section class="panel p{index}"><h2>{escape(title)}</h2>',
            f'<p>{escape(note)}</p><div class="stats">']
    for name, color in zip(NAMES, COLORS):
        n = int(float(data[name]["hits"]))
        html.append(f'<div style="--c:{color}"><b>{NAMES[name]}</b><strong>{n}'
                    f'<small> / {paid}</small></strong><span>{n/paid:.1%} 命中率</span></div>')
    html.append('</div><div class="wide"><table><thead><tr><th>排序规则</th><th>严重故障次数</th>'
                '<th>比已有反馈近邻</th><th>严重故障覆盖区域</th></tr></thead><tbody>')
    for i, (name, label) in enumerate(NAMES.items()):
        n = float(data[name]["hits"])
        coverage = float(data[name]["regions_10"])
        color = COLORS[i] if i < 4 else "#91a6b4"
        delta = n - reference
        diff = ("+" if delta > 0 else "") + fmt(delta)
        html.append(f'<tr style="--c:{color}"><th scope="row">{label}</th>'
                    f'<td><div class="bar"><i style="width:{100*n/paid:.3f}%"></i></div>{fmt(n)}</td>'
                    f'<td>{"基准" if name == "feedback" else diff}</td>'
                    f'<td><div class="bar"><i style="width:{100*coverage/regions:.3f}%"></i></div>'
                    f'{fmt(coverage)} / {regions}</td></tr>')
    html.append('</tbody></table></div></section>')
    return "".join(html)


def main(folder):
    rows = read(folder / "aggregate.csv")
    views = [
        ("新仿真", "Opus · 新配置验证", read(folder / "fresh_summary.csv"), 10,
         "100 个新配置各运行一次。每批先锁定各规则的选择，再仿真。各规则只能读取自己所选的历史标签。"),
        ("原九组", "开发回放 · 九个候选组", [r for r in rows if r["scope"] == "all"
         and r["per_group"] == "60"], 90, "Astra 六组、Opus 三组。各组均有 100 个已知失败案例。"),
        ("相同生成器", "开发回放 · 两种策略共有的六组", [r for r in rows
         if r["scope"] == "common" and r["per_group"] == "60"], 60,
         "两种策略均保留 sampling、hc_saliency_fail 和 hc_safety_archive_fail。"),
    ]
    for n, count in ((44, 3), (76, 7)):
        views.append((f"每组 {n} 次", f"预算敏感性 · 每组 {n} 次",
                      [r for r in rows if r["scope"] == "all" and int(r["per_group"]) == n],
                      90, f"同一批开发记录。各组先执行 20 次，此后每批从 10 个候选中选择 {count} 个。"))
    buttons, panels, styles = [], [], []
    for i, (short, title, records, regions, note) in enumerate(views):
        buttons.append(f'<input type="radio" name="view" id="v{i}" {"checked" if not i else ""}>'
                       f'<label for="v{i}">{short}</label>')
        panels.append(panel(i, title, records, regions, note))
        styles.append(f"#v{i}:checked ~ .p{i}{{display:block}}")
    doc = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Indago · 严重故障优先测试</title><style>
*{box-sizing:border-box}body{color:#172e44;background:#f1f5f8;font:15px/1.55
system-ui,"Microsoft YaHei",sans-serif;margin:0}main{max-width:1040px;margin:auto;padding:28px 22px}
header{font-size:12px;letter-spacing:.15em;color:#146c63;font-weight:750}
h1{font-size:clamp(25px,4vw,37px);line-height:1.3;margin:9px 0}h2{font-size:21px;margin:0}
p,footer{color:#41586c;margin:6px 0 16px}input{position:absolute;opacity:0}
label{display:inline-block;cursor:pointer;padding:7px 14px;border-radius:6px;margin:2px;
background:white;font-weight:600}input:checked+label{background:#163854;color:white}
input:focus-visible+label{outline:3px solid #149f91}.panel{display:none;background:white;
padding:23px;border-radius:12px;margin:14px 0}.stats{display:grid;gap:10px;
grid-template-columns:repeat(4,1fr)}.stats div{border-top:3px solid var(--c);
padding:12px;background:#f6f9fb;color:var(--c)}strong{display:block;font-size:29px}
small,span{color:#41586c;font-size:13px;font-weight:500}.wide{overflow-x:auto}
table{margin-top:16px;width:100%;min-width:670px;border-collapse:collapse;
font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:7px;text-align:right;
border-bottom:1px solid #e7edf1}th:first-child{text-align:left}thead{color:#41586c}
tbody th{font-weight:500}tbody tr:nth-child(4) td{border-bottom:2px solid #b6c4d0}
.bar{display:inline-block;vertical-align:middle;width:48%;float:left;margin-top:7px;
background:#e7edf1}.bar i{display:block;height:7px;background:var(--c)}footer{font-size:13px}
@media(max-width:680px){.stats{grid-template-columns:1fr 1fr}.panel{padding:14px}main{padding:14px}}
@media print{body{background:white}input,label{display:none}main{padding:0}.panel{padding:0}
td,th{padding:4px}.bar i{print-color-adjust:exact}}
""" + "".join(styles) + """</style><body><main>
<header>INDAGO &nbsp; / &nbsp; BIGYM 2.0 &nbsp; / &nbsp; PICKBOX</header>
<h1>同样的测试名额，能发现多少次严重故障？</h1>
<p>选择数据范围，比较检出次数和输入区域覆盖。两者越高越好。计数包含每组前 20 次共同测试。</p>
""" + "".join(buttons + panels) + """
<footer>已有反馈近邻按严重故障票数排序。简化方法在平票时优先选较远的输入，完整方法另加特征权重。
简化方法根据开发消融选出。严重故障按环境标签 ≥ 2 计。每组独立划分 10 个输入区域，区域数不能代表缺陷根因数。
均匀随机行显示数学期望。新仿真重训了上游代理，结果与开发回放分开计算。</footer>
</main></body></html>"""
    (folder / "comparison.html").write_bytes(doc.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    main(parser.parse_args().folder)
