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
const notes=[],tables=[],charts=[];
const ink='#142c3d',blue='#176d9b',muted='#536674';
function txt(s,t,x,y,w,h,size=23,bold=false,color=ink){
 const z=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 z.text=t;z.text.insets=0;z.text.style={fontFamily:'Microsoft YaHei',fontSize:`${size}pt`,bold,color};return z;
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
 for(let r=0;r<values.length;r++)for(let c=0;c<values[r].length;c++){const cell=t.getCell(r,c);cell.text.style={fontFamily:'Microsoft YaHei',fontSize:`${size}pt`,bold:r===0,color:ink};cell.fill=r===0?'#e1ebf1':r%2?'#f5f8fa':'#fff';}
 tables.push(p.slides.items.length);
}
function box(s,t,x,y,w=260){s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:108},fill:'#e5eff5',line:{fill:blue,width:1}});txt(s,t,x+16,y+18,w-32,80,22,true);}
function arrow(s,x,y){s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:46,height:25},fill:blue,line:{fill:'none',width:0}});}
let s=slide('Indago：从失效发现到获胜策略',25,'本次展示包含两个层次：先以官方 Parking 工件复现代理引导测试，再把同一思想用于 Pong 的合法对手行为搜索。重点是搜索是否找到真实有效的弱点，以及这些发现能否帮助学习策略。BiGym 作为团队已经完成的另一迁移场景，在后文和备用页交代。','Biagiola & Tonella, TOSEM 2024; Mondayindago #17');
txt(s,'官方 Parking 复现\n与跨目标 Pong 行为学习',72,210,1120,170,39,true);
txt(s,'周一课程项目 · 14 页主展示 + 3 页备用',72,430,1120,48,24,false,muted);
txt(s,'材料整合与 Pong 实验：陈博文 2260031814',72,535,1120,58,23);

s=slide('Indago 如何减少昂贵的真实测试',45,'强化学习策略在平均测试上得分较高，并不意味着所有初始配置都可靠。Indago 利用训练时积累的环境配置和成败标签训练代理模型，随后通过代理预测引导搜索。最终候选仍要交给真实仿真确认。随机采样、代理排序和局部搜索的差别，在于如何产生值得付出模拟成本的候选。','docs/paper-notes.md; docs/official-repro.md');
box(s,'配置与真实成败\n形成训练记录',72,190);arrow(s,345,230);box(s,'代理预测\n配置失效风险',407,190);arrow(s,680,230);box(s,'搜索候选\n再做真实确认',742,190,450);
txt(s,'比较对象：随机采样 · 代理 Sampling · 显著性引导 HC / GA',72,380,1120,100,26,true,blue);
txt(s,'评价真实失败数、多样性和总成本；代理高分本身不是失败证据。',72,525,1120,85,24);

s=slide('Parking：使用官方预训练工件',45,'团队已有基线使用官方 HER 策略和已训练的 24 维代理，每种方法测试一百个配置，由十个方法种子各运行十局。搜索预算按仓库方案固定。失败定义是未成功停车。原工件与现行分支的输入编码不匹配，需要固定对应版本和兼容补丁。本轮重新核算每种方法的逐种子汇总，没有把摘要核对称为重新运行原环境。','docs/official-repro.md; results/pong_behaviour/parking-summary-audit.json');
table(s,[['项目','归档设置'],['模型','HER 200k + 24 维 AVF 分类器'],['样本','6 方法 × 100 配置；10 seeds × 10 局'],['搜索','每配置 3 秒；Sampling 1000 候选'],['失败定义','未成功停车；真实仿真结果'],['依赖对齐','官方源 b1afed8 + 24 维工件兼容补丁']],170,370,22,[300,836]);
txt(s,'官方复现与新增 Pong 方法分别保留协议和来源。',72,575,1120,50,23,false,blue);

s=slide('Parking 失败数：初始化影响明显',55,'六种方法分别找到四、十八、一、二十、五、十六个失败。HC 使用失败配置初始化时从一提高到二十，但与 Sampling 的十八相比只高约百分之十一。这个单案例结果不支持把论文的跨案例百分之五十提升直接搬到 Parking。图里的失败数对应一百个实际测试配置，原始逐种子汇总和差异保留在仓库。','results/official_parking/summary.json; docs/official-repro.md');
s.charts.add('bar',{position:{left:80,top:175,width:1110,height:375},categories:['Random','Sampling','HC-rnd','HC-fail','GA-rnd','GA-fail'],series:[{name:'Failures / 100',values:parking.methods.map(m=>m.failures)}],hasLegend:false,barOptions:{direction:'column',grouping:'clustered'},xAxis:{textStyle:{typeface:'Arial',fontSize:19}},yAxis:{minimumScale:0,maximumScale:25,majorUnit:5,textStyle:{typeface:'Arial',fontSize:19}},chartFill:'#fbfcfd',plotAreaFill:'#fbfcfd'});charts.push(4);
txt(s,'HC-fail / Sampling = 20 / 18 = 1.11；不等同跨案例的 1.50。',72,570,1120,60,25,true,blue);

s=slide('失败数量之外，还要检查多样性',55,'这是既有 Parking 归档中的固定五簇敏感性结果。HC 的输入覆盖率为一、输出覆盖率为零点六；Sampling 输入只覆盖一个簇。覆盖率和熵描述的是所选聚类下的分布，簇数与特征都会影响结论，不能直接等同失败根因数量。本轮没有重新取得原始聚类轨迹，图表作为团队已有结果引用。','docs/official-repro.md, fixed k=5 archive');
table(s,[['方法','输入覆盖 / 熵','输出覆盖 / 熵'],['Random','0.60 / 0.65','0.60 / 0.65'],['Sampling','0.20 / 0.00','0.40 / 0.22'],['HC-fail','1.00 / 0.89','0.60 / 0.67'],['GA-fail','0.20 / 0.00','0.20 / 0.00']],175,330,23,[330,403,403]);
txt(s,'固定 k=5 的归档敏感性分析；聚类多样性与失效机制分开解释。',72,550,1120,75,24,true,blue);

s=slide('研究问题：搜索到弱点之后如何利用',50,'本轮的问题是如何发现能够改变对手结果的行为，而不是仅仅挑出本来就很难的场景。冻结 DQN 控制右拍，我们只能控制左拍的合法动作。对同一状态分别运行基础行为和候选行为，如果基础行为输下一分、候选赢下一分，才计作正向发现。随后让一个选择器学习何时使用这些行为，并在正常完整对局中检验。','docs/pong-behaviour-study.md; MIAE01E1-1 #56/#57');
txt(s,'同一方法，针对不同冻结 DQN 自动寻找行为弱点。',72,175,1120,95,31,true,blue);
table(s,[['层次','要回答的问题'],['发现','改变合法动作是否使下一分由输变赢？'],['学习','从实时观测判断何时采用这种动作？'],['验证','完整比赛能否获胜，并优于等成本普通训练？']],300,260,24,[240,896]);

s=slide('Pong 方法：同状态配对与行为选择器',45,'候选空间只有三十一种合法宏，包括停止、固定方向、连续换向和分段换向。代理输入是当前像素几何加动作参数，不含种子、目标 Q 值或未来结果。三种搜索在同一动作空间比较。真实配对结果用于预填选择器，再在线学习。最终比赛只看实时观测，不回滚状态。这是一轮搜索预填加在线更新，不是已经验证的多轮闭环。','src/indago_lite/pong_behaviour.py; docs/pong-behaviour-study.md');
box(s,'像素上下文\n+ 31 种合法宏',72,180);arrow(s,345,220);box(s,'代理打分\n随机 / Sampling / HC',407,180,330);arrow(s,750,220);box(s,'同状态配对\n真实确认改善',812,180,380);
box(s,'配对结果 + 在线经验',72,400,490);arrow(s,590,440);box(s,'学习何时行动\n完整比赛不回滚',665,400,527);

s=slide('因果验证：合法动作能够改变下一分',55,'独立于原视频，我们比较六十四个家族的相同状态。常向上动作把十四个原本输的下一分变成赢，同时也把五个原本赢的变成输。连续换向与同次数分段换向的对照区间均含零。因此存在具体的动作因果效果，但还不能归因于晃动本身的平均优势。原二十一比二视频的首分分叉中，八种动作都赢下一分。','MIAE01E1-1/docs/evidence/issue-56/');
table(s,[['干预相对基础行为','输 → 赢','赢 → 输'],['固定 UP','14','5'],['连续换向，UP 先','3','8'],['连续换向，DOWN 先','8','5']],175,285,24,[660,238,238]);
txt(s,'64 个独立家族；动作效果有正有负。\n连续换向相对分段换向的平均优势尚未确立。',72,510,1120,110,27,true,blue);

s=slide('跨目标实验：先固定方法，再看封存结果',55,'三个冻结五百万步模型各用三个独立方法种子，比较普通学习、随机搜索辅助和 Indago 辅助。每组主预算二十五万决策。普通组继续训练到两种辅助方法各自的训练加搜索成本，提供两个额外检查点。全部四十五个模型在结果产生前封存哈希，再在同一百个未见开局上测试，共四千五百局。额外六百局测试原学生与规则教师。','results/pong_behaviour/upstream-manifest.json; docs/pong-behaviour-study.md');
table(s,[['维度','固定设计'],['目标 × 方法种子','3 个冻结 DQN × 3 seeds'],['主学习臂','普通 / Random 辅助 / Indago 辅助'],['主预算','每臂 250k 决策；普通组再做等成本延长'],['最终评测','45 checkpoints × 100 共同开局 = 4500 局'],['独立参考','原学生 + 规则教师：600 局']],165,385,22,[300,836]);
txt(s,'开局按家族隔离；测试集不选模型、不改参数。',72,580,1120,45,24,true,blue);

s=slide('同训练预算与同总成本分别比较',60,'公平比较不能只给所有学习器相同训练步数，却把辅助方法的搜索成本藏起来。这里记录准备、前缀、分叉和两侧续局的真实模拟帧；对照普通学习获得相同额外交互机会。总正式成本约八千五百一十三万帧，包含搜索、训练、最终测试和参考策略。共同采集的物理成本与每种方法独立运行应负担的成本分开列。','results/pong_behaviour/costs.csv; docs/pong-behaviour-results.md');
table(s,[['成本项','实际模拟帧'],['搜索（物理执行）','2,319,652'],['学习与等成本延长','29,013,570'],['学习策略测试','47,390,644'],['参考策略 + 封存准备','6,402,033'],['合计','85,125,899']],170,380,23,[790,346]);
txt(s,'普通对照获得搜索消耗的额外交互预算。',72,580,1120,45,25,true,blue);

s=slide('三目标完整比赛：均能稳定获胜',70,'表格先看同主训练预算。Indago 辅助三个目标的平均胜率分别为九十点七、八十八点七、九十七点七。每格来自三个方法种子，每个种子一百个共同开局。九个主臂的百分之九十五区间下界都超过百分之五十。但原学生尚未适应时已经在每个目标赢八十八局，因此不能把所有胜率归功于搜索。下一页用等总成本比较更强的效率主张。','results/pong_behaviour/analysis.json; outcomes.csv');
table(s,[['250k 决策主预算','目标 1','目标 2','目标 3'],['普通学习','87.3%','88.0%','96.7%'],['Random 辅助','87.7%','96.0%','97.0%'],['Indago 辅助','90.7%','88.7%','97.7%'],['未适应学生','88/100','88/100','88/100']],175,340,24,[430,235,235,236]);
txt(s,'4500 局全部自然完成；原学生已经具有跨目标获胜能力。',72,560,1120,65,24,true,blue);

s=slide('效率结论：高胜率不等于搜索更优',60,'Indago 相对等成本普通学习的三个差值区间都跨零。Random 在目标二的差值约九点七个百分点，其区间为三到十六点七，但这是未校正多重比较的探索性结果。另一个重要发现是 Sampling 和 HC 在五百七十六次候选选择中有五百七十四次完全相同：空间只有三十一种动作，Sampling 已经穷举，局部搜索几乎没有额外机会。','results/pong_behaviour/contrasts.csv; search.csv');
table(s,[['Indago − 等成本普通','胜率差（百分点）','95% 区间'],['目标 1','+1.3','[−6.7, 9.3]'],['目标 2','+1.0','[−7.7, 9.7]'],['目标 3','+1.7','[−3.0, 7.7]']],175,285,23,[490,320,326]);
txt(s,'Sampling 与 HC：574/576 次选择同一动作。\n后续问题：更大空间中，多样性或不确定性是否有用？',72,510,1120,115,26,true,blue);

s=slide('三个场景共享方法，保留不同失效定义',60,'Parking 复现原方法，失败是没有停车成功。BiGym 扩展到接触仿真与安全裕度，已有逐次 Envelope 数据支持失败计数；部分训练与轨迹工件仍由原运行者保管。Pong 这一轮有完整的动作干预和学习后对局，失败标签是基础行为与候选之间的配对改善。两门课引用相同数据标识，不把一次实验当两次独立复现。','docs/study-responsibilities.md; docs/bigym2-phase2-evidence.md');
table(s,[['场景','测试对象','主要证据'],['Parking','初始停车配置','失败数与聚类多样性'],['BiGym','6 维物理配置','普通失败、安全裕度与分布变化'],['Pong','合法对手动作','配对因果效果、成本与完整对战']],180,285,24,[235,365,536]);
txt(s,'共享来源与贡献明示；伦理、社会、法律、安全分别记录。',72,525,1120,80,26,true,blue);

s=slide('结论与研究价值',40,'我们完成了官方 Parking 的可追溯复现，并实现了跨目标的行为发现与策略学习流程。核心认识是代理高分、局部失效和最终获胜是三种不同证据。当前方法能够培养击败三个冻结目标的策略，但等成本优势尚未确立。更有价值的下一步是扩大合法行为空间，检验多样性与不确定性是否缓解搜索集中。最终报告的格式待确认，本次先交付代码、证据和展示材料。','Biagiola & Tonella, Testing DRL Agents with Surrogate Models; repositories #17/#57');
txt(s,'真实确认 → 同状态解释 → 完整对战 → 等成本比较',72,190,1120,140,34,true,blue);
txt(s,'已完成：官方基线核算、行为搜索、三目标学习与实验归档。\n主要发现：成功击败目标；搜索效率增益仍需更强证据。',72,370,1120,155,26);
txt(s,'陈博文 2260031814 · AI 协助代码、分析与材料整理；成员审阅结论与贡献。',72,570,1120,60,19,false,muted);

s=slide('备用 A｜BiGym 已有证据与适用范围',0,'BiGym 的 Envelope 主对照可从九方法各二百次的逐次记录核算。这里列出三项主要对照：HC 显著性八十八次、组合改进一百二十次、Sampling 一百九十二次。组合方法同时改变风险模型和归档搜索，不能单凭这一行把提升归于某一个组件。训练权重与完整轨迹的交接问题另有记录。','docs/bigym2-phase2-evidence.md; raw_envelope_trials.json');
table(s,[['Envelope 方法','失败 / 200'],['hc_saliency_fail','88'],['hc_safety_archive_fail','120'],['sampling','192']],180,290,24,[830,306]);
txt(s,'失败捕获率、风险排序与轨迹覆盖是不同指标。\n组合改进的组件归因需要对应消融。',72,520,1120,105,26,true,blue);

s=slide('备用 B｜Pong 模型、标签与统计',0,'代理为十四到三十二到三十二到一，输入包括七维当前上下文和七维动作参数。选择器为七到六十四到六十四到三十二，输出基础行为加三十一种动作宏。真实下一普通分是标签。最终区间交叉重抽方法种子与共同开局家族，搜索因种子间家族不同而用层级抽样。全部比较为固定三目标上的探索性结果。','docs/pong-behaviour-study.md; src/indago_lite/pong_behaviour.py');
table(s,[['项目','固定值'],['代理','14 → 32 → 32 → 1；Adam 0.001；200 epochs'],['选择器','7 → 64 → 64 → 32；batch 64；buffer 20k'],['数据','每目标种子：64 冷启动家族 × 4 + 64 确认家族'],['动作','31 种；4 / 8 / 16 决策；每回合至多一次'],['区间','20,000 次 bootstrap；种子与开局家族重抽']],175,380,21,[235,901]);

s=slide('备用 C｜讨论问题',0,'回答一：Parking 不是跨三场景总体结论的重复验证。回答二：小动作空间使 Sampling 几乎穷举全部候选。回答三：同状态、同随机流的分支配对控制了基础局面难度。回答四：完整胜率必须再与等成本普通训练比较。回答五：现有学生本来就能跨目标获胜，不能把全部收益算给新方法。回答六：所有实验只在模拟器内，模型和大型数据留在 Git 外，共享证据和 AI 使用明确披露。','docs/study-responsibilities.md; docs/pong-behaviour-results.md');
txt(s,'1. 为什么 Parking 没有重现“多 50%”？\n2. 为什么 HC 与 Sampling 几乎一样？\n3. 如何区分动作效果和原本困难的局面？\n4. 为什么获胜不能直接证明效率提升？\n5. 原学生的跨目标能力会怎样影响归因？\n6. 如何记录共享证据、责任与 AI 使用？',72,175,1120,420,27);

if(notes.slice(0,14).reduce((n,x)=>n+x.seconds,0)!==720)throw Error('Timing mismatch');
await (await PresentationFile.exportPptx(p)).save(out+'/candidate.pptx');
for(const [i,sl] of p.slides.items.entries()){const b=await p.export({slide:sl,format:'png',scale:1});await fs.writeFile(out+`/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await b.arrayBuffer()));}
await fs.writeFile(out+'/native-requirements.json',JSON.stringify({explicitTotalSlideCount:17,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:true},null,2));
let elapsed=0;let md='# 周一项目展示讲稿\n\n署名：陈博文 2260031814。2026-12-06。\n\n14 页主展示按 12 分钟分配，另有 3 页备用；实际彩排另在 #3 记录。根据最新跨项目范围，用 Pong 的五步流程替代已作废 STS2 方案。图表来自已有 Parking/BiGym 归档与本轮 Pong 实测，来源逐页标注。最终 report 暂缓。\n\n[PPTX](Monday-Indago-presentation.pptx)\n';
for(const n of notes){const end=elapsed+n.seconds;md+=`\n## ${n.slide}. ${n.title}\n\n${n.seconds?`${Math.floor(elapsed/60)}:${String(elapsed%60).padStart(2,'0')}–${Math.floor(end/60)}:${String(end%60).padStart(2,'0')}`:'备用，不计入主讲时间'}\n\n${n.narration}\n\n来源：${n.source}\n`;elapsed=end;}
md+='\n## 彩排记录\n\n- [ ] 至少两次试讲，记录实际时长与修改。\n- [ ] 10–11 分钟版本压缩主表解释，保留最后一分钟过渡。\n- [ ] 在课堂电脑确认中文字体、原生图表和投影可读性。\n- [ ] 分工与六项问答由组员确认。\n';
await fs.mkdir(root+'/slides',{recursive:true});await fs.writeFile(root+'/slides/speaker-notes.md',md);
console.log(JSON.stringify({mainSlides:14,backupSlides:3,seconds:720,out}));
