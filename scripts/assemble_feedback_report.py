"""Assemble the report from frozen raw-result summaries. 陈博文 2260031814."""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--template',type=Path,required=True);a=p.parse_args()
 result=a.root/'results/pong_feedback';d=json.loads((result/'analysis.json').read_text(encoding='utf-8'));b=d['protocol']['budgets'][-1]
 names={'ordinary':'普通学习','random':'随机辅助','indago':'现有 Indago','net':'静态净收益','feedback':'反馈净收益'}
 final=[r for r in d['results'] if r['budget']==b];contrasts=[r for r in d['contrasts'] if r['budget']==b]
 def cell(t,m):return next(r for r in final if r['target']==t and r['arm']==m)
 def pct(x):return f'{100*x:.1f}%'
 def ci(r):return f"{100*r['difference']:+.1f} [{100*r['ci95'][0]:+.1f}, {100*r['ci95'][1]:+.1f}]"
 wins=[pct(cell(t,'feedback')['win_rate']) for t in (1,2,3)]
 positive=[r for r in contrasts if r['comparison']=='feedback-indago' and r['ci95'][0]>0]
 negative=[r for r in contrasts if r['comparison']=='feedback-indago' and r['ci95'][1]<0]
 assessment=f'反馈方法对三个目标的最终胜率分别为{wins[0]}、{wins[1]}和{wins[2]}。'
 assessment+=('三个目标相对现有Indago的配对区间均覆盖零。' if not positive and not negative else f'相对现有Indago的配对区间在{len(positive)}个目标上完全高于零，在{len(negative)}个目标上完全低于零，其余覆盖零。')
 lines=['### 6.1 完整对局与零适应参考','', '表 3 最终预算胜率与95%区间','', '| 方法 | 目标 1 | 目标 2 | 目标 3 |','|---|---:|---:|---:|']
 refs={r['target']:r['games'] for r in d['references']}
 lines.append('| 原学生 零适应 | '+' | '.join(pct(sum(g['won'] for g in refs[t])/len(refs[t])) for t in (1,2,3))+' |')
 for m in names:
  lines.append('| '+names[m]+' | '+' | '.join(f"{pct(cell(t,m)['win_rate'])} [{pct(cell(t,m)['ci95'][0])}, {pct(cell(t,m)['ci95'][1])}]" for t in (1,2,3))+' |')
 lines+=['','表 3 和图 1 中，学习臂每个目标合计三个方法种子、150 局。原学生每目标50局。括号为交叉 bootstrap 95% 区间。', '', '![图 1 固定总模拟器预算下的最终胜率与不确定性](../results/pong_feedback/final-win-rates.png)', '', '### 6.2 等成本配对差', '', '表 4 反馈方法相对各对照的配对胜率差','', '| 反馈减去对照 单位百分点 | 目标 1 | 目标 2 | 目标 3 |','|---|---:|---:|---:|']
 for m in ('ordinary','random','indago','net'):
  lines.append('| '+names[m]+' | '+' | '.join(ci(next(r for r in contrasts if r['target']==t and r['comparison']=='feedback-'+m)) for t in (1,2,3))+' |')
 lines+=['','表 4 直接计算相同开局上的方法差。'+assessment,'','### 6.3 局部搜索的正向与负向结果','','表 5 后续真实确认的配对结果','','| 目标 | 方法 | 有益 | 有害 | 净有益 | 截断 |','|---|---|---:|---:|---:|---:|']
 for t in (1,2,3):
  for m in ('random','indago','net','feedback'):
   rs=[r for r in d['search'] if r['target']==t and r['arm']==m]
   good=sum(r['beneficial'] for r in rs);bad=sum(r['harmful'] for r in rs);censored=sum(r['censored'] for r in rs)
   lines.append(f'| {t} | {names[m]} | {good} | {bad} | {good-bad:+d} | {censored} |')
 lines+=['','表 5 仅计后续真实确认，不将冷启动发现重复作为新增收益。净有益数是有益减有害；截断单列。各方法独立运行成本和代理查询见 search.csv。']
 replay_path=result/'demonstrations/replay-summary.json'
 if replay_path.exists():
  replay=json.loads(replay_path.read_text(encoding='utf-8'))
  lines+=['','为解释局部效果，按目标、方法种子和家族编号排序，分别重放反馈臂首条有益及首条有害确认。示例选择用于展示两类结果，不用于估计发生比例。']
  for example in replay['cases']:
   macro=example['macro'];label='有益' if example['outcome']=='beneficial' else '有害';change='基础分支由右侧得分，干预分支由左侧得分' if example['outcome']=='beneficial' else '基础分支由左侧得分，干预分支由右侧得分'
   lines+=['',f"{label}示例为目标{example['target']}、方法种子{example['method_seed']}的家族{example['family']}。短动作为{macro['kind']}，长度{macro['duration']}、周期{macro['period']}、初始动作{macro['direction']}；{change}。"]
  lines+=['',f"说明性回放额外执行{replay['extra_simulator_frames']:,}个模拟器帧，逐项匹配原记录的分叉指纹、下一普通分、记分、处罚、帧数与末观测哈希。逐步动作、目标Q值与双分支动画保存在results/pong_feedback/demonstrations。新增跟踪不进入训练、模型选择或封存比赛统计。"]
 lines+=['','表 6 后续确认阶段的实际动作多样性','','| 目标 | 方法 | 独特动作序列均值 | 最大序列占比均值 | 不干预次数 |','|---|---|---:|---:|---:|']
 for t in (1,2,3):
  for m in ('random','indago','net','feedback'):
   rs=[r for r in d['search'] if r['target']==t and r['arm']==m]
   lines.append(f'| {t} | {names[m]} | {sum(r["distinct_sequences"] for r in rs)/len(rs):.1f} | {100*sum(r["largest_sequence_fraction"] for r in rs)/len(rs):.1f}% | {sum(r["abstentions"] for r in rs)} |')
 lines+=['','表 6 按实际执行的有界动作序列去重，均值以三个方法种子为单位。最大序列占比的分母仅包括干预选择，不干预单列；多样性增加本身不代表获胜能力提高。','','### 6.4 学习过程与计算成本','','![图 2 在共同20个封存家族上的固定检查点学习曲线](../results/pong_feedback/learning-curves.png)','','图 2 中的零点为原学生。三个非零点对应预先规定的预算，不用于挑选检查点。该曲线按实际已测检查点描述学习过程，不把点间插值当作首次达到某胜率的实测成本。']
 timeouts=sum(r['timeouts'] for r in final)
 lines+=['',f'最终学习策略评测共{sum(r["games"] for r in final)}局，记录{timeouts}局超时。普通分、发球处罚和歧义事件均保存在逐局记录。预算检查采用每次运行的实际累计帧数，未使用额度与额外评测成本另列。']
 audit=json.loads((result/'audit.json').read_text(encoding='utf-8'))
 lines+=['','表 7 完成的正式矩阵成本','','| 成本项目 | 实际模拟器帧 |','|---|---:|',
  f"| 各方法独立运行口径的训练与搜索总和 | {audit['sum_standalone_training_search_frames']:,} |",
  f"| 共享冷启动后实际执行的训练与搜索 | {audit['physical_training_search_frames']:,} |",
  f"| 学习策略评测 | {audit['learned_evaluation_frames']:,} |",
  f"| 原学生参考评测 | {audit['reference_frames']:,} |",
  f"| 封存开局准备 | {audit['sealed_preparation_frames']:,} |"]
 lines+=['','该成本表覆盖完成的正式矩阵。工程试验和首次四进程中断尝试另行保留日志；中断尝试未产生完整逐次成本，未并入此表。恢复后的主队列采用两个工作进程，矩阵末尾的任务另以独立进程并行执行，完成后由主队列识别并跳过。实验参数、输入模型和封存开局保持不变。']
 fit_seconds=sum(r['fitting_seconds'] for r in d['search']);query_seconds=sum(r['query_seconds'] for r in d['search'])
 lines+=['',f'全部正式任务的代理拟合函数累计计时{fit_seconds:.1f}秒，候选选择函数累计计时{query_seconds:.1f}秒。它们是各进程记录的函数调用耗时，包含运行时调度影响；并行调用的累加值不作为总墙钟时间。逐方法调用次数和耗时见search.csv。']
 repetition_path=result/'engineering/duplicate-queue/repetition-check.json'
 if repetition_path.exists():
  repetition=json.loads(repetition_path.read_text(encoding='utf-8'))
  lines+=['',f"队列末尾出现一次重复启动。在九个独立组合均完成后终止重复尝试，保存已有记录并接入先完成的独立目录。重复段的两个模型检查点、20局完整评测和{repetition['online_rows']}条在线样本与正式对应记录一致；模型文件SHA-256亦相同。该段已记录成本下界为{repetition['known_minimum_simulator_frames']:,}帧，停止时尚未完成的评测成本不全，不并入表7。此核验检验本机固定实现的重复性，不增加正式样本数。"]
 timeline_path=result/'execution-timeline.json'
 if timeline_path.exists():
  timeline=json.loads(timeline_path.read_text(encoding='utf-8'))
  lines+=['',f"九个目标/方法种子任务从首个started.json到最后complete.json的实际窗口为{timeline['job_window_seconds']/3600:.2f}小时。时间取自原始文件归档前的本机写入时间；该窗口不含先行的封存准备、原学生参考及之后的交付检查。进程排程与GPU采样保存在execution-timeline.json和工程日志。"]
 target_findings=[]
 for t in (1,2,3):
  compared=next(r for r in contrasts if r['target']==t and r['comparison']=='feedback-indago')
  baseline=sum(g['won'] for g in refs[t])/len(refs[t])
  delta=100*(cell(t,'feedback')['win_rate']-baseline)
  target_findings.append(f"目标{t}上，反馈相对现有Indago为{ci(compared)}个百分点；相对零适应学生的胜率点估计差为{delta:+.1f}个百分点。")
 local_findings=[]
 for t in (1,2,3):
  totals={m:sum(r['beneficial']-r['harmful'] for r in d['search'] if r['target']==t and r['arm']==m) for m in ('indago','net','feedback')}
  local_findings.append(f"目标{t}的后续确认净有益数，现有Indago、静态净收益和反馈依次为{totals['indago']:+d}、{totals['net']:+d}、{totals['feedback']:+d}。")
 discussion='净收益目标将有害变化显式纳入代理训练，使候选选择能够直接对应配对得分差。反馈方法在此基础上增加新候选的真实标签，测试代理更新与探索的组合效果。'+assessment+'\n\n'+''.join(target_findings)+'零适应参考在每目标只运行一次共同50家族，以上参考差值为描述性点估计；方法间不确定性采用表4的配对区间。基础学生已具有较高胜率，新增搜索需要同时承担机会成本。\n\n'+''.join(local_findings)+'完整胜率与局部净发现分别观察：一个动作在下一分上有益，不保证其训练样本能在全部开局中产生同等提升。采集确认所消耗的帧会减少同预算下的在线学习时间，标签分布与代理误差也影响下游训练。\n\n新方法与原方法之间同时改变代理目标、集成、数据使用方式、候选去重及枚举评分，本文将其作为方法扩展的整体结果。静态净收益与反馈的差异收敛到反馈及探索组合。后续若要分离不确定性和新颖性的独立作用，应增加预先冻结的单组件消融，而不是从当前组合结果逆推各组件贡献。'
 concentration=[]
 for t in (1,2,3):
  stats={m:[r for r in d['search'] if r['target']==t and r['arm']==m] for m in ('indago','feedback')}
  mean=lambda m:sum(r['largest_sequence_fraction'] for r in stats[m])/len(stats[m])
  harms=lambda m:sum(r['harmful'] for r in stats[m])
  concentration.append(f"目标{t}的最大序列占比均值从{pct(mean('indago'))}降至{pct(mean('feedback'))}，有害确认则从{harms('indago')}次变为{harms('feedback')}次。")
 abstentions=sum(r['abstentions'] for r in d['search'] if r['target']==3 and r['arm']=='net')
 discussion+='\n\n'+''.join(concentration)+f'这些记录显示，降低动作集中度没有同步降低有害干预。反馈臂始终确认候选，静态臂则在预测净收益非正时保留基础学生；后者在目标3共不干预{abstentions}次。反馈更新、探索评分及拒绝干预规则同时变化，当前对照不能确定各自贡献。下一步可预先冻结保留拒绝门槛的反馈版本，并在新开发家族中校准收益与风险，再用新封存开局验证；该方案尚未作为已完成实验计入。'
 if all(r['ci95'][0]<=0<=r['ci95'][1] for r in contrasts):
  discussion+='\n\n所有最终配对比较的区间均覆盖零。本实验完成了从搜索到学习的验证链条，并观察到更分散的候选选择，但未确立反馈方法相对强基线的额外学习效率优势。方法在三个目标上使用同一程序分别适应，支持程序的跨目标可执行性；胜率优势的跨目标稳定性仍需进一步验证。'
 conclusion='本研究完成官方 Parking 的限定范围复现，并实现了针对 Pong 合法对手动作的配对净收益与反馈搜索。'+assessment+'实验将候选预测、真实配对、在线学习和完整对局放在统一成本记录下，使方法价值能够由可重算数据检验。后续研究可围绕更丰富的合法行为、不同冻结目标以及反馈组件的独立贡献展开。'
 takeaway='反馈搜索降低了候选集中度，但本实验未确立额外学习效率优势。' if all(r['ci95'][0]<=0<=r['ci95'][1] for r in contrasts) else '搜索分布和完整比赛的收益应结合配对区间分别解释。'
 conclusion+=takeaway
 text=a.template.read_text(encoding='utf-8-sig')
 for key,value in {'ABSTRACT_RESULTS':assessment,'NEW_RESULTS':'\n'.join(lines),'DISCUSSION':discussion,'CONCLUSION':conclusion}.items():text=text.replace('{{'+key+'}}',value)
 if '{{' in text:raise RuntimeError('Unfilled report section')
 (a.root/'docs/course-report.md').write_text(text,encoding='utf-8')
 narrative={'search':'分别观察有益与有害变化，并计算净有益。此处合并三个方法种子的真实确认记录，不把预测高分计作失效。完整成本见逐次文件。','final':assessment,'contrasts':assessment+'这里的区间直接重采样配对差，不用两组独立区间是否重叠替代比较。','curves':'曲线使用共同二十个封存家族，并以原学生作为零预算参考。三个预算点在实验之前固定，中间结果未参与参数调整。','conclusion':assessment+'完成原方法复现、净收益改进及等成本验证；局部发现和获胜能力分别解释。'}
 narrative['conclusion']=assessment+takeaway+'已交付原始配对、训练样本、模型及等成本验证。'
 narrative['conclusion_points']=['反馈最终胜率：'+' / '.join(wins), '候选选择更分散，有害干预未同步减少。', '三个目标相对现有Indago的差值区间均覆盖零。' if not positive and not negative else assessment, takeaway]
 (result/'narrative.json').write_text(json.dumps(narrative,ensure_ascii=False,indent=2),encoding='utf-8')
 print(assessment)
if __name__=='__main__':main()
