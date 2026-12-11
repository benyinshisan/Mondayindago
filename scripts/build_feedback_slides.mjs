// Course presentation from archived evidence. 陈博文 2260031814.
// ARTIFACT_TOOL_ENTRY points to the installed @oai/artifact-tool module.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const {Presentation,PresentationFile}=await import(pathToFileURL(process.env.ARTIFACT_TOOL_ENTRY).href);
const root=path.resolve(process.argv[2]||'.');
const out=path.resolve(process.argv[3]||'../local-validation/monday-slides');
await fs.mkdir(out,{recursive:true});
const parking=JSON.parse(await fs.readFile(root+'/results/official_parking/summary.json','utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
p.theme.defaultFont='Microsoft YaHei';
const notes=[],tables=[],charts=[];
const ink='#142c3d',blue='#176d9b',muted='#536674';
function txt(s,t,x,y,w,h,size=23,bold=false,color=ink){
 const z=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 z.text=t;z.text.insets=0;z.text.style={typeface:'Microsoft YaHei',fontSize:`${size}pt`,bold,color};return z;
}
function slide(title,seconds,narration,source){
 const s=p.slides.add();s.background.fill='#fbfcfd';txt(s,title,64,42,1150,100,31,true);
 txt(s,String(p.slides.items.length).padStart(2,'0'),1180,670,50,24,12,false,muted);
 txt(s,source,72,643,1080,30,10,false,muted);
 s.speakerNotes.text=`建议时长 ${seconds} 秒。\n${narration}\n来源：${source}`;
 notes.push({slide:p.slides.items.length,title,seconds,narration,source});return s;
}
function table(s,values,y=180,h=330,size=22,widths){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:72,top:y,width:1136,height:h,values,...(widths?{columnWidths:widths}:{})});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[r].length;c++){const cell=t.getCell(r,c);cell.text.style={typeface:'Microsoft YaHei',fontSize:`${size}pt`,bold:r===0,color:ink};cell.fill=r===0?'#e1ebf1':r%2?'#f5f8fa':'#fff';}
 tables.push(p.slides.items.length);
}
function box(s,t,x,y,w=260){s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:108},fill:'#e5eff5',line:{fill:blue,width:1}});txt(s,t,x+16,y+18,w-32,80,22,true);}
function arrow(s,x,y){s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:46,height:25},fill:blue,line:{fill:'none',width:0}});}

const a=JSON.parse(await fs.readFile(root+'/results/pong_feedback/analysis.json','utf8'));
const finalBudget=a.protocol.budgets.at(-1),arms=['ordinary','random','indago','net','feedback'];
const names={ordinary:'普通学习',random:'随机辅助',indago:'现有 Indago',net:'静态净收益',feedback:'反馈净收益'};
const fmt=x=>(100*x).toFixed(1)+'%';
const row=(t,m)=>a.results.find(r=>r.target===t&&r.arm===m&&r.budget===finalBudget);
const source='results/pong_feedback/analysis.json; docs/pong-feedback-protocol.md';
const narrative=JSON.parse(await fs.readFile(root+'/results/pong_feedback/narrative.json','utf8'));
let s=slide('从 Indago 复现到反馈驱动挑战者',25,'本项目先复现官方 Parking，再研究合法对手动作能否帮助挑战者更高效地学习。新增研究在本机3080上完成，比较原方法与显式考虑有害干预的反馈方法。','Biagiola & Tonella, TOSEM 2024; Mondayindago #24');
txt(s,'官方 Parking 复现\n与 Pong 净收益搜索改进',72,205,1120,180,39,true);
txt(s,'方法实现与实验整合：陈博文 2260031814',72,465,1120,65,24);
txt(s,'14 页主展示 · 11 分钟 · 3 页备用',72,565,1120,50,22,false,muted);
s=slide('研究问题：测试能否帮助学会获胜',40,'失效预测、真实失效和完整比赛获胜是三个层次。我们希望搜索的额外成本能换来更好的学习效果，因此使用等总模拟器帧预算，把普通学习作为重要对照。',source);
txt(s,'同样的交互预算，能否更快找到有效打法？',72,195,1120,100,32,true,blue);
table(s,[['层次','要验证的证据'],['测试','候选是否真实改变下一普通分'],['改进','减少有害动作与重复搜索'],['学习','完整比赛是否优于等成本对照']],330,260,24,[230,906]);
s=slide('官方 Parking 复现提供方法基线',45,'团队既有Parking实验每方法十个种子各十配置、三秒预算，原论文为十次各一百配置、五秒预算。HC失败初始化找到二十次失败，Sampling为十八次。本轮核验既有逐种子摘要，新增3080实验为Pong。数量差异未形成明确优势，失败初始化和多样性分别解释。原论文跨案例的百分之五十不能直接套到单个Parking案例。','results/official_parking/summary.json; docs/official-repro.md; 原论文 §5.2');
txt(s,'团队复现：10×10、3秒/配置；原文：10×100、5秒/配置。纵轴：失败数/100。',80,140,1100,30,16,false,muted);
s.charts.add('bar',{position:{left:80,top:175,width:1110,height:360},categories:['Random','Sampling','HC-rnd','HC-fail','GA-rnd','GA-fail'],series:[{name:'Failures / 100',values:parking.methods.map(m=>m.failures)}],hasLegend:false,barOptions:{direction:'column',grouping:'clustered'},xAxis:{textStyle:{typeface:'Arial',fontSize:19}},yAxis:{min:0,max:25,majorUnit:5,textStyle:{typeface:'Arial',fontSize:19}},chartFill:'#fbfcfd',plotAreaFill:'#fbfcfd'});charts.push(p.slides.items.length);
txt(s,'HC-fail / Sampling = 1.11；p = 0.875。输入多样性另作分析。',72,565,1120,65,24,true,blue);
s=slide('已有 Pong 结果暴露三个改进点',50,'原学生已经能在三个目标上获得高胜率。现有Indago辅助的最终表现不能全部归功于搜索。局部搜索在目标二有二十七次有益和四十三次有害改变，说明只预测改善事件不足以控制风险。','docs/pong-behaviour-results.md');
table(s,[['观测','改进动机'],['574/576 次 HC 与 Sampling 同选','避免候选集中'],['目标 2：27 次有益，43 次有害','显式建模伤害'],['等成本差值区间均包含零','以学习效率检验搜索价值']],190,330,25,[590,546]);
txt(s,'旧实验是改进依据；新实验使用独立封存开局。',72,565,1120,60,24,true,blue);
s=slide('同状态配对定义动作的净效果',45,'从完全相同的模拟器和随机状态执行基础与干预两条分支。把输变赢记为有益，把赢变输记为有害。未出现普通分的分支单列，不当作负例。完整比赛不使用这种状态回滚。',source);
table(s,[['基础学生','加入动作后','标签'],['失分','得分','有益 +1'],['得分','失分','有害 −1'],['结果相同','结果相同','无变化 0'],['任一分支未决','保留记录','截断']],175,360,24,[340,390,406]);
txt(s,'保持完整状态、观测栈和双方随机流；普通分与发球处罚分开。',72,570,1120,60,22,true,blue);
s=slide('改进一：同时预测改善与伤害',50,'新代理为有害、无变化、有益三分类。三个家族bootstrap成员估计概率与分歧。静态版本按有益概率减有害概率排序，全部预测非正时选择不干预。','src/indago_lite/pong_feedback.py');
txt(s,'净收益 = P(有益) − P(有害)',72,190,1120,110,38,true,blue);
table(s,[['输入','当前像素几何 + 合法动作编码'],['模型','3 个家族 bootstrap 成员，14→32→32→3'],['静态选择','最大净收益非正时保留基础学生'],['解释','目标、集成、数据使用与去重的组合']],340,240,23,[250,886]);
s=slide('改进二：用真实反馈更新搜索',50,'分三轮确认候选，采用预测净收益加不确定性和新颖性评分。反馈臂始终确认候选，静态臂保留非正净收益时不干预的规则。新的配对结果用于重拟合代理，并加入选项学习器。标签的续局策略仍然固定为原学生，保证历轮标签含义一致。',source);
box(s,'代理选择\n收益 + 分歧 + 新颖性',72,180,330);arrow(s,425,225);box(s,'真实配对\n确认有益与有害',500,180,300);arrow(s,825,225);box(s,'更新代理\n与选项学习',900,180,290);
txt(s,'每轮 8 个新确认家族，共 3 轮。\n最终比赛只依赖实时观测和学习后的选项网络。',72,390,1120,150,29,true,blue);
txt(s,'反馈、探索及拒绝干预规则为组合消融，组件贡献需单独检验。',72,570,1120,55,21,false,muted);
s=slide('冻结协议与五组等预算对照',55,'三个目标各三个方法种子，五组对照。预算包括冷启动、前缀、找分叉、两条续局和在线训练。前两个检查点评估二十个共同开局，最终五十个；另有原学生零适应参考。',source);
table(s,[['目标与重复','3 份 5M DQN × 3 方法种子'],['五组','普通 / 随机 / 现有 Indago / 净收益 / 反馈'],['累计预算','150k / 275k / 400k 实际模拟器帧'],['学习策略评测','4050 局；最终每模型 50 个新家族'],['零适应参考','三个目标各 50 局原学生']],180,365,23,[300,836]);
txt(s,'本机 RTX 3080；模型与测试开局冻结；中间结果不用于调参。',72,575,1120,55,22,true,blue);
s=slide('搜索结果：同时核算有益与有害',50,narrative.search,source);
const sr=[['目标','现有 Indago 有益/有害','净收益 有益/有害','反馈 有益/有害']];
for(const t of [1,2,3])sr.push([String(t),...['indago','net','feedback'].map(m=>{const z=a.search.filter(r=>r.target===t&&r.arm===m);return z.reduce((n,r)=>n+r.beneficial,0)+' / '+z.reduce((n,r)=>n+r.harmful,0);})]);
table(s,sr,175,280,23,[150,330,330,326]);
const diversity=[1,2,3].map(t=>{const mean=m=>{const z=a.search.filter(r=>r.target===t&&r.arm===m);return (z.reduce((v,r)=>v+r.distinct_sequences,0)/z.length).toFixed(1);};return `目标 ${t}：${mean('indago')} → ${mean('feedback')}`;}).join('；');
txt(s,'独特动作序列均值（现有 Indago → 反馈）\n'+diversity,72,480,1120,85,22,true,blue);
txt(s,'每个目标合并 3 个方法种子；截断与实际成本保留在逐次记录。',72,580,1120,45,21,false,muted);
s=slide('完整对局：固定总预算后的胜率',55,narrative.final,source);
const wr=[['方法','目标 1','目标 2','目标 3']];
wr.push(['原学生，零适应',...[1,2,3].map(t=>{const g=a.references.find(r=>r.target===t).games;return fmt(g.filter(x=>x.won).length/g.length);})]);
for(const m of arms)wr.push([names[m],...[1,2,3].map(t=>fmt(row(t,m).win_rate))]);
table(s,wr,175,385,23,[350,262,262,262]);txt(s,'学习臂每目标 150 局；零适应参考每目标 50 局。区间见报告。',72,580,1120,50,21,false,muted);
s=slide('配对比较检验反馈的额外价值',55,narrative.contrasts,source);
const cr=[['反馈减去对照','目标 1','目标 2','目标 3']];
for(const m of ['ordinary','random','indago','net'])cr.push([names[m],...[1,2,3].map(t=>{const r=a.contrasts.find(x=>x.target===t&&x.budget===finalBudget&&x.comparison==='feedback-'+m);return (100*r.difference).toFixed(1)+' ['+(100*r.ci95[0]).toFixed(1)+', '+(100*r.ci95[1]).toFixed(1)+']';})]);
table(s,cr,180,340,20,[300,278,278,280]);txt(s,'单位：百分点。方法种子与共同家族交叉 bootstrap，95% 区间。',72,565,1120,65,22,false,muted);
s=slide('学习曲线以共同开局和实际成本比较',50,narrative.curves,source);
txt(s,'纵轴：胜率（%）',80,145,1100,26,16,false,muted);
const budgets=[0,...a.protocol.budgets];
const curveRate=(m,b)=>Number((b===0?100*a.references.reduce((v,r)=>v+r.games.slice(0,20).filter(g=>g.won).length/20,0)/3:100*a.results.filter(r=>r.arm===m&&r.budget===b).reduce((v,r)=>v+r.curve_win_rate,0)/3).toFixed(6));
s.charts.add('scatter',{position:{left:80,top:180,width:1110,height:365},series:arms.map(m=>({name:names[m],xValues:budgets.map(b=>b/1000),values:budgets.map(b=>curveRate(m,b)),marker:{symbol:'circle',size:7}})),scatterOptions:{style:'lineWithMarkers'},hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Microsoft YaHei',fontSize:21}},xAxis:{min:0,max:400,majorUnit:100,textStyle:{typeface:'Microsoft YaHei',fontSize:19}},yAxis:{min:0,max:100,majorUnit:20,textStyle:{typeface:'Arial',fontSize:19}},chartFill:'#fbfcfd',plotAreaFill:'#fbfcfd'});charts.push(p.slides.items.length);
txt(s,'三目标平均，共同20家族；横轴为千帧。逐目标曲线见报告。',72,570,1120,65,21,false,muted);
s=slide('证据范围与研究责任',45,'局部一分改善和完整比赛胜率分别解释。我们公开模拟测试数据和方法，不部署到实体机器人。原论文、工件、许可证、模型哈希、共享数据和AI协助均说明来源。三个目标与三个方法种子的结果不作为任意模型保证。','docs/study-responsibilities.md; docs/course-report.md');
table(s,[['研究诚信','保留正向、负向、截断及未达标结果'],['来源与法律','引用论文和代码；ROM 不随仓库分发'],['社会与安全','仅模拟器测试，失效结果不等于现实伤害'],['复现与贡献','原始记录、源码、环境、模型哈希与署名']],180,340,24,[300,836]);
txt(s,'旧共享实验与本轮本机实验分别归档，使用同一统计脚本生成报告和展示。',72,565,1120,65,22,true,blue);
s=slide('结论：从失效预测到可验证的策略价值',45,narrative.conclusion,source);
txt(s,narrative.conclusion_points.join('\n\n'),72,180,1120,345,27,true,blue);
txt(s,'陈博文 2260031814\n代码、逐次数据、模型、报告与展示见 Mondayindago #24。',72,550,1120,80,22);
s=slide('备用 A 关键参数与复跑入口',0,'固定版本与输入哈希是复跑前提。Windows使用原源码编译的双人后端，训练和统计脚本分别执行。完整环境信息和实际成本在原始记录中。',source);
table(s,[['基础学生 / 目标','29102 / 三份 5M DQN'],['新代理','3×MLP，Adam 0.001，200 epochs'],['选项网络','7→64→64→32，batch64，20k replay'],['预算边界','最多不足48帧余额，实际值逐运行记录'],['脚本','run_pong_feedback.py / analyze_pong_feedback.py']],180,365,22,[320,816]);
s=slide('备用 B 统计与归因',0,'最终区间同时重抽训练种子和共同开局。三个方法种子使区间仍有较大不确定性。静态净收益与反馈对照改变反馈、探索及拒绝干预规则，不能分离各自作用。现有Indago与新代理比较同时改变目标、集成、数据使用、去重及枚举评分。',source);
txt(s,'1. 三个方法种子与开局家族交叉重采样\n2. 配对差直接由同开局结果相减\n3. 区间未作多重比较校正\n4. 新方法相对原方法为组合比较\n5. 中间检查点不用于选模型或追加预算',72,185,1120,365,28);
s=slide('备用 C 讨论问题',0,'围绕五个问题组织答辩。第一是原论文复现与方法扩展的分工。第二是为何引入有害标签。第三是如何保持标签的续局策略一致。第四是如何核算搜索成本。第五是新方法是否在真实封存比赛中优于强基线。',source);
txt(s,'为什么 Parking 没有直接出现论文总体的50%？\n为什么只预测有益概率可能选到有害动作？\n如何恢复相同状态与双方随机流？\n为什么使用固定基础学生定义配对标签？\n如何区分获胜能力与新增搜索效率？\n哪些组件仍需要更细的单因素消融？',72,180,1120,400,27);
for(const sl of p.slides.items)for(const c of sl.charts.items){for(const style of [c.legend?.textStyle,c.dataLabels?.textStyle,c.xAxis?.textStyle,c.yAxis?.textStyle])if(style)style.typeface='Microsoft YaHei';}
await (await PresentationFile.exportPptx(p)).save(out+'/candidate.pptx');
for(const [i,sl] of p.slides.items.entries()){const b=await p.export({slide:sl,format:'png',scale:1});await fs.writeFile(out+`/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await b.arrayBuffer()));}
await fs.writeFile(out+'/native-requirements.json',JSON.stringify({explicitTotalSlideCount:17,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:true},null,2));
let md='# 反馈驱动挑战者展示讲稿\n\n署名：陈博文 2260031814。主展示14页，建议11分钟，另有3页备用。时间分配包含指图、表格解释与过渡；团队据两次实际彩排调整语速与详略。\n';let elapsed=0;
for(const n of notes){md+=`\n## ${n.slide} ${n.title}\n\n建议 ${n.seconds} 秒。\n\n${n.narration}\n\n来源：${n.source}\n`;elapsed+=n.seconds;}
md+=`\n## 六项答辩问答\n
**1 为什么 Parking 没有直接复现论文跨案例约50%的提升？**\n
原论文的总体提升跨多个案例和指标汇总。本项目是Parking单案例，filter-50代理对应论文最佳Parking分类器；失败种子筛选则从论文的30%改为50%。每方法十个种子各十配置、每配置三秒；原文为十次各一百配置、五秒预算。HC-fail相对Sampling为1.11倍，p=0.875。本文报告数量及多样性趋势，不将不同范围的统计量视为同一个目标。\n
**2 哪些属于官方复现，哪些属于本组改进？**\n
Parking采用官方HER策略、AVF与六种搜索配置，并保留兼容调整。Pong将输入改为合法短动作，使用已有行为Indago作为对照。本轮加入三分类净收益、家族集成、动作去重、真实反馈和探索评分，并评估其对选项学习的作用。\n
**3 同状态配对能否证明冻结对手降智？**\n
它能测量在给定分叉状态和固定续局策略下，插入合法动作是否改变下一普通分。完整状态和双方随机流在两分支中恢复。该证据不直接揭示DQN内部表征或意图；因此本文用有益、有害及完整对局胜率描述可观察效果。\n
**4 为什么找到更多有益动作仍不保证胜率更高？**\n
局部配对标签只描述下一分，搜索还会消耗原本可用于在线学习的帧数。代理误差、训练回放分布和基础学生的高胜率都会影响下游表现。第10页给出固定预算的胜率，第11页以共同开局的配对差检验额外价值，第12页仅描述预先固定检查点。\n
**5 等预算如何保证，新增模型是否消耗额外算力？**\n
各臂最终获得400k实际模拟器帧，搜索臂承担开局准备、找分叉、双分支与在线学习全部交互成本。共享冷启动按每臂独立运行应承担的完整成本计入，物理总执行成本另列。代理拟合和查询仍产生额外计算，分别记录耗时与调用次数，不把相同帧预算解释为相同墙钟时间。\n
**6 方法通用是否意味着同一个挑战者直接击败所有seed？**\n
本研究在三个固定目标上重复同一搜索与学习程序，每个目标重新收集训练反馈。它检验程序能否跨目标应用，不是一个策略零适应迁移到所有目标。原方法与新方法的比较是组合改进；静态净收益和反馈的比较覆盖反馈、探索及拒绝干预规则的组合，细分组件仍需独立消融。\n`;
md+='\n## 团队现场验收\n\n- [ ] 两次计时彩排并记录时长。\n- [ ] 确认三人分工与问答负责人。\n- [ ] 课堂电脑字体、图表及投影检查。\n';
await fs.writeFile(root+'/slides/feedback-speaker-notes.md',md);
console.log(JSON.stringify({slides:17,seconds:elapsed,out}));
