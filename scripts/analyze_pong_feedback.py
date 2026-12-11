"""Recompute paired feedback-study summaries from raw games; 陈博文 2260031814."""
import argparse,json,csv
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ARMS=('ordinary','random','indago','net','feedback')
plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.labelsize':12,'xtick.labelsize':10.5,'ytick.labelsize':11})

def selection_diversity(rows):
    """Count distinct executed sequences; abstention is reported separately."""
    counts=Counter();abstentions=0
    for row in rows:
        macro=row['macro'];kind=macro['kind'];n=macro['duration'];direction=macro['direction']
        if kind=='base':
            abstentions+=1;continue
        if kind=='hold':sequence=(0,)*n
        elif kind=='constant':sequence=(direction,)*n
        else:
            if kind not in ('alternating','blocked'):raise ValueError(kind)
            period=macro['period'] if kind=='alternating' else n//2
            sequence=tuple(direction if (i//period)%2==0 else 5-direction for i in range(n))
        counts[sequence]+=1
    total=sum(counts.values())
    probs=np.asarray(list(counts.values()),float)/total if total else np.asarray([])
    return {'distinct_sequences':len(counts),'interventions':total,'abstentions':abstentions,
            'largest_sequence_fraction':float(probs.max()) if total else 0.,
            'sequence_entropy_bits':float(-(probs*np.log2(probs)).sum()) if total else 0.}
def interval(matrix,seed=20261210):
    rng=np.random.default_rng(seed);n,m=matrix.shape
    values=np.array([matrix[np.ix_(rng.integers(n,size=n),rng.integers(m,size=m))].mean() for _ in range(5000)])
    return [float(x) for x in np.quantile(values,[.025,.975])]
def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    env=json.loads((a.raw/'environment.json').read_text(encoding='utf-8'));cfg=env['config']
    a.out.mkdir(parents=True,exist_ok=True)
    results=[];contrasts=[];search=[];raw_rows=[]
    references=[json.loads((a.raw/f'reference-target-{t}.json').read_text(encoding='utf-8')) for t in cfg['targets']]
    matrices={}
    for target in cfg['targets']:
        for arm in ARMS:
            for budget in cfg['budgets']:
                rows=[];costs=[];differences=[];timeouts=penalties=0
                for seed in cfg['seeds']:
                    root=a.raw/f'target-{target}'/f'seed-{seed}'/arm
                    data=json.loads((root/f'evaluation-{budget}.json').read_text(encoding='utf-8'))
                    training=json.loads((root/f'training-{budget}.json').read_text(encoding='utf-8'))
                    games=sorted(data['games'],key=lambda g:g['seed'])
                    rows.append([int(g['won']) for g in games]);costs.append(training['total_frames'])
                    differences.extend(g['challenger_score']-g['target_score'] for g in games)
                    timeouts+=sum(g['timeout'] for g in games);penalties+=sum(g['serve_penalties_right'] for g in games)
                    for g in games:raw_rows.append({'target':target,'method_seed':seed,'arm':arm,'budget':budget,'opening_seed':g['seed'],'won':g['won'],'difference':g['challenger_score']-g['target_score'],'timeout':g['timeout'],'frames':g['frames']})
                    if budget==cfg['budgets'][-1]:
                        d=json.loads((root/'search.json').read_text(encoding='utf-8'))
                        good=sum(r['improved'] for r in d['rows']);bad=sum(r['degraded'] for r in d['rows'])
                        search.append({'target':target,'method_seed':seed,'arm':arm,'beneficial':good,'harmful':bad,
                            'unchanged':sum(r['eligible'] and not r['improved'] and not r['degraded'] for r in d['rows']),
                            'censored':sum(not r['eligible'] for r in d['rows']),'confirmations':len(d['rows']),
                            'fork_attempts':cfg['confirmations'] if arm!='ordinary' else 0,
                            'unreached_forks':cfg['confirmations']-len(d['rows']) if arm!='ordinary' else 0,
                            'frames':d['search_frames'],'net_per_100k_search_frames':100000*(good-bad)/d['search_frames'] if d['search_frames'] else 0.,
                            'queries':sum(r['selection'].get('surrogate_queries',r['selection'].get('queries',0)) for r in d['rows']),
                            'gradient_queries':sum(r['selection'].get('gradient_queries',0) for r in d['rows']),
                            'fitting_seconds':training['fitting_seconds'],'query_seconds':training['query_seconds'],
                            **selection_diversity(d['rows'])})
                matrix=np.asarray(rows,float);matrices[target,arm,budget]=matrix
                results.append({'target':target,'arm':arm,'budget':budget,'wins':int(matrix.sum()),'games':int(matrix.size),'win_rate':float(matrix.mean()),'curve_win_rate':float(matrix[:,:cfg['intermediate_games']].mean()),'ci95':interval(matrix),'per_seed':matrix.mean(1).tolist(),'mean_score_difference':float(np.mean(differences)),'timeouts':timeouts,'right_serve_penalties':penalties,'actual_costs':costs})
        for budget in cfg['budgets']:
            for control in ARMS[:-1]:
                delta=matrices[target,'feedback',budget]-matrices[target,control,budget]
                contrasts.append({'target':target,'budget':budget,'comparison':'feedback-'+control,'difference':float(delta.mean()),'ci95':interval(delta)})
    payload={'references':references,'results':results,'contrasts':contrasts,'search':search,'protocol':cfg,'bootstrap':'crossed resampling of method seeds and common opening families; 5000 draws; unadjusted exploratory intervals'}
    (a.out/'analysis.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    for name,rows in [('games',raw_rows),('search',search),('results',results),('contrasts',contrasts)]:
        with (a.out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,len(cfg['targets']),figsize=(9.4,3.9),sharey=True,squeeze=False)
    for ax,target in zip(axes[0],cfg['targets']):
        for arm,marker in zip(ARMS,('o','s','^','D','v')):
            points=[r for r in results if r['target']==target and r['arm']==arm]
            zero=np.mean([g['won'] for r in references if r['target']==target for g in sorted(r['games'],key=lambda g:g['seed'])[:cfg['intermediate_games']]])*100
            ax.plot([0]+[r['budget']/1000 for r in points],[zero]+[100*matrices[target,arm,r['budget']][:,:cfg['intermediate_games']].mean() for r in points],marker=marker,markersize=5,linewidth=1.7,label=arm)
        ax.set_title(f'Frozen target {target}');ax.set_xlabel('Total frames (thousands)');ax.set_ylim(0,105);ax.set_xticks([0]+[b/1000 for b in cfg['budgets']]);ax.grid(alpha=.2)
    axes[0,0].set_ylabel('Common-family win rate (%)');fig.legend(*axes[0,-1].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,fontsize=11)
    fig.tight_layout(rect=(0,.12,1,1));fig.savefig(a.out/'learning-curves.png',dpi=220);fig.savefig(a.out/'learning-curves.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,len(cfg['targets']),figsize=(9.4,3.8),sharey=True,squeeze=False)
    for ax,target in zip(axes[0],cfg['targets']):
        rs=[next(r for r in results if r['target']==target and r['arm']==arm and r['budget']==cfg['budgets'][-1]) for arm in ARMS]
        means=np.array([r['win_rate'] for r in rs])*100
        errors=np.array([[r['win_rate']-r['ci95'][0] for r in rs],[r['ci95'][1]-r['win_rate'] for r in rs]])*100
        ax.bar(ARMS,means,yerr=errors,capsize=3);ax.set_title(f'Frozen target {target}');ax.tick_params(axis='x',rotation=35);ax.set_ylim(0,105)
    axes[0,0].set_ylabel('Final held-out match wins (%)');fig.tight_layout();fig.savefig(a.out/'final-win-rates.png',dpi=220);fig.savefig(a.out/'final-win-rates.pdf')
    print(json.dumps({'cells':len(results),'games':len(raw_rows),'final_contrasts':[r for r in contrasts if r['budget']==cfg['budgets'][-1]]}))
if __name__=='__main__':main()
