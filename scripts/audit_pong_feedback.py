"""Validate raw experiment contracts before reporting or publication."""
import argparse,json,hashlib,math
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def check_games(games):
 assert all(g['frames']<=18000 and g['ambiguous']==0 for g in games)
 for g in games:
  assert g['challenger_score']==g['ordinary_points_left'] and g['target_score']==g['ordinary_points_right']
  delta=g['challenger_score']-g['target_score']
  assert g['raw_rewards']['left']==delta-g['serve_penalties_left']
  assert g['raw_rewards']['right']==-delta-g['serve_penalties_right']
  assert g['won']==(g['status']=='win')

def check_pair(row):
 a=row['base']['next_point'];b=row['intervention']['next_point']
 assert a in (None,'left','right') and b in (None,'left','right')
 eligible=a is not None and b is not None
 assert row['eligible']==eligible
 assert row['improved']==(eligible and a=='right' and b=='left')
 assert row['degraded']==(eligible and a=='left' and b=='right')
 assert len(row['context'])==7 and all(math.isfinite(v) for v in row['context'])
 assert all(0<row[name]['frames']<=2400 for name in ('base','intervention'))
 for value in row.get('selection',{}).values():
  if isinstance(value,(int,float)):assert math.isfinite(value)
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);a=p.parse_args();root=a.raw
 cfg=read(root/'environment.json')['config'];sealed=read(root/'sealed.json')['cases'];ids=[r['id'] for r in sealed]
 assert len(ids)==cfg['test_games'] and len(set(ids))==len(ids)
 seal_hashes={r['obs_sha256'] for r in sealed}
 count=0;actual_total=0;shared=0;eval_frames=0;pair_count=0;online_count=0;model_count=0
 for target in cfg['targets']:
  for seed in cfg['seeds']:
   run=root/f'target-{target}'/f'seed-{seed}';assert (run/'complete.json').is_file()
   opens=read(run/'search-openings.json')['cases'];assert not seal_hashes & {c['obs_sha256'] for c in opens}
   cold=read(run/'cold.json');shared+=3*cold['frames']
   for row in cold['rows']:check_pair(row);pair_count+=1
   baselines={}
   for arm in ('ordinary','random','indago','net','feedback'):
    d=run/arm
    for budget in cfg['budgets']:
     training=read(d/f'training-{budget}.json')
     assert 0<=budget-training['total_frames']<=47,(target,seed,arm,budget,training['total_frames'])
     assert training['search_frames']+training['training_frames']==training['total_frames']
     model=d/f'selector-{budget}.pt';assert hashlib.sha256(model.read_bytes()).hexdigest()==training['sha256']
     model_count+=1
     evaluation=read(d/f'evaluation-{budget}.json');assert evaluation['sha256']==training['sha256']
     games=evaluation['games'];n=cfg['test_games'] if budget==cfg['budgets'][-1] else cfg['intermediate_games']
     assert [g['case_id'] for g in games]==ids[:n]
     check_games(games)
     count+=len(games);eval_frames+=sum(g['frames'] for g in games)
     if budget==cfg['budgets'][-1]:actual_total+=training['total_frames']
    for row in read(d/'search.json')['rows']:
     check_pair(row)
     pair_count+=1
     key=row['family'];v=(row['fork_fingerprint'],row['base']['next_point'],row['base']['end_obs_sha256'])
     if key in baselines:assert baselines[key]==v,(target,seed,arm,key,'Unmatched base branch')
     baselines[key]=v
     assert not (row['improved'] and row['degraded'])
     if row['improved'] or row['degraded']:assert row['eligible']
    assert (d/'online-options.jsonl').is_file()
    previous_steps=previous_frames=0
    for line in (d/'online-options.jsonl').read_text(encoding='utf-8').splitlines():
     row=json.loads(line)
     assert len(row['context'])==7 and all(math.isfinite(v) for v in row['context'])
     assert isinstance(row['action'],int) and 0<=row['action']<32 and row['reward'] in (-1.,1.)
     assert previous_steps<row['steps']<=training['steps']
     assert previous_frames<row['frames']<=training['training_frames']
     previous_steps=row['steps'];previous_frames=row['frames'];online_count+=1
 for target in cfg['targets']:
  ref=read(root/f'reference-target-{target}.json');assert [g['case_id'] for g in ref['games']]==ids;check_games(ref['games'])
 ref_frames=sum(g['frames'] for t in cfg['targets'] for g in read(root/f'reference-target-{t}.json')['games'])
 expected=len(cfg['targets'])*len(cfg['seeds'])*5*(cfg['intermediate_games']*(len(cfg['budgets'])-1)+cfg['test_games'])
 assert count==expected
 result={'status':'passed','learned_policy_games':count,'reference_games':len(cfg['targets'])*cfg['test_games'],'paired_records':pair_count,'online_training_examples':online_count,'selector_checkpoints':model_count,'sum_standalone_training_search_frames':actual_total,'physical_training_search_frames':actual_total-shared,'shared_cold_frame_deduction':shared,'learned_evaluation_frames':eval_frames,'reference_frames':ref_frames,'sealed_preparation_frames':read(root/'sealed.json')['preparation_frames'],'checks':['budget remainder <=47 frames','model hashes','sealed family order','no seal/search observation overlap','normal scores equal scoreboard','no ambiguous events','matched base branches across search arms','paired outcome label semantics and finite features','online option action/reward bounds and monotonic counters']}
 (root/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
