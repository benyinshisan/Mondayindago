"""Local RTX 3080 feedback experiment. Author: 陈博文 2260031814.
Requires the pinned MIAE01 adapter on PYTHONPATH; no upstream files are edited.
"""
from __future__ import annotations
import argparse, json, time, hashlib, platform, os
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from indago_lite.pong_behaviour import candidates, fit, select
from indago_lite.pong_feedback import fit_outcomes, choose, sequence, BASE
from miae01_dqn.pong_arena import PongArena, load_pong_policy, ball_tracker
from miae01_dqn.pong_challenger import generate_normal_holdout, load_holdout_cases, neutral_prefix, _derive_seed
from miae01_dqn.pong_intervention import Macro, branch_rollout, visible_geometry
from miae01_dqn.pong_option_learning import OptionPolicy, OptionValues, option_space, replay_samples
from miae01_dqn.pong_failure_search import atomic_write_json as write, sha256_file
from tools.import_challenger_weights import expected_weights
from tools.pong_imitation_native import load_imitation_policy
from tools.pong_imitation_eval import _rollout_case, collect_excluded_observations
from tools.run_pong_behaviour_pilot import fork

ARMS = ('ordinary', 'random', 'indago', 'net', 'feedback')

class CudaOptionPolicy(OptionPolicy):
    def __call__(self, obs):
        # Upstream behavior, moving only the small selector input to its device.
        from miae01_dqn.pong_intervention import outgoing_trigger
        base_action = self.base(obs)
        if self.seen_point and self.pending is None and outgoing_trigger(obs):
            context = visible_geometry(obs)
            if self.rng.random() < self.epsilon:
                choice = int(self.rng.integers(len(self.options)))
            else:
                with torch.no_grad():
                    choice = int(self.network(torch.tensor(context, device=next(self.network.parameters()).device)).argmax())
            self.pending = (context, choice)
            self.index = 0
        if self.pending is None:
            return base_action
        action = Macro(**self.options[self.pending[1]]).action(self.index, base_action)
        self.index += 1
        return action

class Learner:
    def __init__(self, target, base, seed, start, out, excluded=()):
        torch.manual_seed(seed)
        self.net = OptionValues(len(option_space())).cuda()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=.001)
        self.actor = CudaOptionPolicy(base, self.net, seed=_derive_seed(seed,'option-actor'), epsilon=.3)
        self.rng = np.random.default_rng(_derive_seed(seed,'option-replay'))
        self.target, self.base, self.start, self.out = target, base, start, out
        self.memory, self.history = [], []
        self.frames = self.steps = self.updates = self.episode = 0
        self.arena = PongArena()
        self.obs = None
        self.excluded = set(excluded)
        self.sample_log = (out/'online-options.jsonl').open('w',encoding='utf-8')
    def add(self, rows):
        # A no-intervention search choice is the base option, not an extra macro.
        normal = [r for r in rows if r['macro']['kind'] != 'base']
        self.memory.extend((np.asarray(x,np.float32),a,y) for x,a,y in replay_samples(normal))
        self.memory.extend((np.asarray(r['context'],np.float32),0,1. if r['base']['next_point']=='left' else -1.) for r in rows if r['eligible'] and r['macro']['kind']=='base')
        self.memory = self.memory[-20000:]
    def train_to(self, frame_limit):
        begin = time.perf_counter()
        while self.frames < frame_limit:
            if self.obs is None:
                if self.frames + 48 > frame_limit: break
                game_seed = self.start+self.episode
                self.target.rng = np.random.default_rng(_derive_seed(game_seed,'target'))
                self.base.rng = np.random.default_rng(_derive_seed(game_seed,'challenger'))
                self.obs = self.arena.reset(game_seed, neutral_prefix(game_seed))
                self.frames += self.arena.frames
                self.actor.reset()
                self.episode += 1
                if hashlib.sha256(self.obs.tobytes()).hexdigest() in self.excluded:
                    self.obs = None
                    continue
                if self.frames >= frame_limit: break
            if self.frames + 4 > frame_limit: break
            self.actor.epsilon = .3-.25*min(self.steps/100000,1.)
            before = self.arena.frames
            left = self.actor(self.obs)
            self.obs,rr,lr,term,trunc,info = self.arena.step(self.target(self.obs),left)
            self.frames += self.arena.frames-before
            self.steps += 1
            if self.steps % 10000 == 0:
                write(self.out/'progress.json',{'steps':self.steps,'frames':self.frames,'frame_limit':frame_limit})
            sample = self.actor.observe(rr,lr)
            if sample is not None:
                self.sample_log.write(json.dumps({'steps':self.steps,'frames':self.frames,'episode':self.episode,'context':sample[0].tolist(),'action':sample[1],'reward':sample[2]})+'\n')
                self.memory.append(sample)
                self.memory = self.memory[-20000:]
            if self.steps >= 1024 and self.steps % 64 == 0 and self.memory:
                batch = [self.memory[i] for i in self.rng.integers(len(self.memory),size=64)]
                x = torch.tensor(np.stack([b[0] for b in batch]),device='cuda')
                a = torch.tensor([b[1] for b in batch],device='cuda')
                y = torch.tensor([b[2] for b in batch],device='cuda')
                loss = torch.nn.functional.smooth_l1_loss(self.net(x).gather(1,a[:,None]).squeeze(1),y)
                self.optimizer.zero_grad(); loss.backward(); self.optimizer.step(); self.updates += 1
            if term or trunc:
                self.history.append({'steps':self.steps,'frames':self.frames,'score':list(self.arena.score),'updates':self.updates})
                self.obs = None
        return time.perf_counter()-begin
    def save(self, label):
        if not all(torch.isfinite(p).all() for p in self.net.parameters()):
            raise RuntimeError('Non-finite learned weights')
        self.sample_log.flush()
        path=self.out/f'selector-{label}.pt'
        torch.save({'network':self.net.state_dict(),'options':option_space(),'steps':self.steps},path)
        return sha256_file(path)
    def close(self):
        self.sample_log.close()
        self.arena.close()

def models(weights, upstream, target):
    hashes=expected_weights(Path(upstream))
    name=f'agent-pong-5m-seed{target}.pt'
    return load_pong_policy(Path(weights)/name,hashes[name],epsilon=.05,device='cuda'), load_imitation_policy(Path(weights)/'agent-29102.pt',hashes['agent-29102.pt'],architecture='pixel-geometry',device='cpu')

def paired(arena,snapshot,target,base,macro,family):
    a=branch_rollout(arena,snapshot,target,base,Macro('base'))
    b=branch_rollout(arena,snapshot,target,base,Macro(**macro))
    eligible=a['next_point'] is not None and b['next_point'] is not None
    return {'family':family,'context':visible_geometry(np.stack(snapshot.stack)).tolist(),'macro':macro,
      'eligible':eligible,'base':a,'intervention':b,
      'improved':eligible and a['next_point']=='right' and b['next_point']=='left',
      'degraded':eligible and a['next_point']=='left' and b['next_point']=='right',
      'fork_fingerprint':snapshot.fingerprint()}

def evaluate(net, target, base, cases, seed):
    actor=CudaOptionPolicy(base,net,seed=seed)
    class Observed(PongArena):
        def step(self,right,left):
            r=super().step(right,left);actor.observe(r[1],r[2]);return r
    games=[]
    for case in cases:
        actor.reset()
        games.append(_rollout_case(case,target_policy=target,challenger_policy=actor,teacher=False,
                                  ball_tracker=ball_tracker,arena_factory=Observed,max_frames=18000))
    return games

def run_job(task):
    cfg,target_id,run_seed=task
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    out=Path(cfg['out'])/f'target-{target_id}'/f'seed-{run_seed}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists(): return json.loads((out/'complete.json').read_text())
    if (out/'started.json').exists(): raise RuntimeError(f'Partial run must be inspected before restart: {out}')
    write(out/'started.json',{'target':target_id,'seed':run_seed,'config':cfg})
    target,base=models(cfg['weights'],cfg['upstream'],target_id)
    rng=np.random.default_rng(run_seed)
    roots={'old':Path(cfg['upstream'])/'docs/evidence/pong-imitation','previous':Path(cfg['upstream'])/'docs/evidence/issue-57/formal'}
    if cfg.get('pilot_evidence'): roots['pilot']=Path(cfg['pilot_evidence'])
    excluded,_=collect_excluded_observations(roots)
    sealed=load_holdout_cases(Path(cfg['out'])/'sealed.json')
    excluded.update(c.obs_sha256 for c in sealed)
    start=cfg['opening_start']+target_id*100000+(run_seed-cfg['seeds'][0])*1000
    n=cfg['cold_families']+cfg['confirmations']
    opened=generate_normal_holdout(range(start,start+n),id_prefix=f'fb-{target_id}-{run_seed}',excluded_observations=excluded)
    cases=list(opened.cases)
    write(out/'search-openings.json',{'cases':[c.as_dict() for c in cases]})
    cold=[];cold_cost=opened.candidates_tried*48
    begin=time.perf_counter()
    with PongArena() as arena:
        for case in cases[:cfg['cold_families']]:
            snap,_=fork(arena,case,target,base);cold_cost+=arena.frames
            if snap is None: continue
            for idx in rng.choice(len(candidates()),cfg['cold_per_family'],replace=False):
                row=paired(arena,snap,target,base,candidates()[idx],case.id)
                cold_cost+=row['base']['frames']+row['intervention']['frames'];cold.append(row)
    write(out/'cold.json',{'rows':cold,'frames':cold_cost,'seconds':time.perf_counter()-begin})
    if cold_cost >= cfg['budgets'][0]//2: raise RuntimeError('Cold cost leaves insufficient common learning budget')
    for arm in ARMS:
        arm_out=out/arm;arm_out.mkdir(exist_ok=True)
        target,base=models(cfg['weights'],cfg['upstream'],target_id)
        # Separate target instance for search/evaluation avoids changing training RNG state.
        search_target,search_base=models(cfg['weights'],cfg['upstream'],target_id)
        learner=Learner(target,base,run_seed,start+5000000,arm_out,excluded)
        rows=[];search_frames=0 if arm=='ordinary' else cold_cost
        fitting_seconds=query_seconds=0.;counts=Counter();model=None
        if arm!='ordinary': learner.add(cold)
        if arm=='indago':
            t=time.perf_counter();model,diag=fit([r for r in cold if r['eligible']],seed=run_seed);fitting_seconds+=time.perf_counter()-t
            write(arm_out/'surrogate-validation.json',diag)
        if arm in ('net','feedback'):
            t=time.perf_counter();model=fit_outcomes(cold,seed=run_seed);fitting_seconds+=time.perf_counter()-t
        confirmed_cases=cases[cfg['cold_families']:]
        for phase,budget in enumerate(cfg['budgets']):
            phase_rows=[]
            batch=confirmed_cases[phase*cfg['per_round']:(phase+1)*cfg['per_round']]
            if arm!='ordinary':
                if arm=='feedback' and phase:
                    t=time.perf_counter();model=fit_outcomes(cold+rows,seed=run_seed);fitting_seconds+=time.perf_counter()-t
                with PongArena() as arena:
                    for case in batch:
                        snap,_=fork(arena,case,search_target,search_base);search_frames+=arena.frames
                        if snap is None: continue
                        context=visible_geometry(np.stack(snap.stack))
                        crng=np.random.default_rng(_derive_seed(case.seed,f'{run_seed}-{arm}'))
                        t=time.perf_counter()
                        if arm in ('random','indago'):
                            choice=select('random' if arm=='random' else 'hc',context,model,crng,seeds=[r['macro'] for r in cold if r['improved']])
                            macro=choice.macro;diag=vars(choice)
                        else: macro,diag=choose(model,context,counts=counts,explore=arm=='feedback')
                        query_seconds+=time.perf_counter()-t
                        row=paired(arena,snap,search_target,search_base,macro,case.id)
                        row.update(phase=phase,selection=diag)
                        search_frames+=row['base']['frames']+row['intervention']['frames']
                        if macro['kind']!='base':counts[sequence(macro)]+=1
                        phase_rows.append(row)
                rows.extend(phase_rows);learner.add(phase_rows)
            if search_frames+learner.frames > budget: raise RuntimeError('Search exceeds phase budget')
            seconds=learner.train_to(budget-search_frames)
            sha=learner.save(budget)
            write(arm_out/f'training-{budget}.json',{'target':target_id,'seed':run_seed,'arm':arm,'budget':budget,
                'training_frames':learner.frames,'search_frames':search_frames,'total_frames':learner.frames+search_frames,
                'steps':learner.steps,'updates':learner.updates,'episodes':learner.episode,'history':learner.history,
                'fitting_seconds':fitting_seconds,'query_seconds':query_seconds,'phase_training_seconds':seconds,'sha256':sha})
            write(arm_out/'search.json',{'rows':rows,'cold_frames':cold_cost,'search_frames':search_frames})
            if arm in ('net','feedback'):
                torch.save([m.state_dict() for m in model.models],arm_out/f'surrogate-{budget}.pt')
            test_cases=sealed if phase==len(cfg['budgets'])-1 else sealed[:cfg['intermediate_games']]
            games=evaluate(learner.net,search_target,search_base,test_cases,run_seed)
            write(arm_out/f'evaluation-{budget}.json',{'target':target_id,'seed':run_seed,'arm':arm,'budget':budget,'games':games,'sha256':sha})
            print(f'target={target_id} seed={run_seed} arm={arm} budget={budget} wins={sum(g["won"] for g in games)}/{len(games)}',flush=True)
        learner.close()
    result={'target':target_id,'seed':run_seed,'seconds':time.perf_counter()-begin}
    write(out/'complete.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--upstream');p.add_argument('--weights');p.add_argument('--out')
    args=p.parse_args();cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    for key in ('upstream','weights','out'):
        if getattr(args,key): cfg[key]=str(Path(getattr(args,key)).resolve())
    root=Path(cfg['out']);root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('This experiment requires the requested local CUDA GPU')
    if not (root/'sealed.json').exists():
        exclusions={'old':Path(cfg['upstream'])/'docs/evidence/pong-imitation','prior':Path(cfg['upstream'])/'docs/evidence/issue-57/formal'}
        if cfg.get('pilot_evidence'): exclusions['pilot']=Path(cfg['pilot_evidence'])
        excluded,_=collect_excluded_observations(exclusions)
        holdout=generate_normal_holdout(range(cfg['test_start'],cfg['test_start']+cfg['test_games']),id_prefix='feedback-sealed',excluded_observations=excluded)
        write(root/'sealed.json',{'cases':[c.as_dict() for c in holdout.cases],'preparation_frames':holdout.candidates_tried*48})
    write(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,
      'gpu':torch.cuda.get_device_name(),'platform':platform.platform(),'config':cfg,'weights':expected_weights(Path(cfg['upstream']))})
    cases=load_holdout_cases(root/'sealed.json')
    for target_id in cfg['targets']:
        path=root/f'reference-target-{target_id}.json'
        if not path.exists():
            target,base=models(cfg['weights'],cfg['upstream'],target_id)
            games=[_rollout_case(c,target_policy=target,challenger_policy=base,teacher=False,
                   ball_tracker=ball_tracker,arena_factory=PongArena,max_frames=18000) for c in cases]
            write(path,{'target':target_id,'adaptation_frames':0,'games':games})
            print(f'reference target={target_id} wins={sum(g["won"] for g in games)}/{len(games)}',flush=True)
    tasks=[(cfg,t,s) for t in cfg['targets'] for s in cfg['seeds']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run_job,tasks))
    write(root/'completed.json',results)

if __name__=='__main__':main()
