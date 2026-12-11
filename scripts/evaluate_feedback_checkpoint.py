"""Load a saved selector and replay its archived holdout evaluation on CUDA.

Author: 陈博文 2260031814. Does not train or overwrite the original records.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from run_pong_feedback import evaluate, models
from miae01_dqn.pong_challenger import load_holdout_cases
from miae01_dqn.pong_option_learning import OptionValues, option_space


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--target', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', choices=['ordinary','random','indago','net','feedback'], required=True)
    p.add_argument('--budget', type=int, default=400000)
    p.add_argument('--limit', type=int, help='Replay only this prefix of the archived games for a smoke check')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise RuntimeError('Output already exists; choose a new file')
    folder = a.raw/f'target-{a.target}'/f'seed-{a.seed}'/a.arm
    expected = json.loads((folder/f'evaluation-{a.budget}.json').read_text(encoding='utf-8'))
    count = len(expected['games']) if a.limit is None else a.limit
    if not 1 <= count <= len(expected['games']):
        raise ValueError('Replay limit must fit the archived checkpoint evaluation')
    checkpoint = folder/f'selector-{a.budget}.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == expected['sha256']
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['options'] == option_space()
    network = OptionValues(len(saved['options']))
    network.load_state_dict(saved['network'])
    network = network.cuda().eval()
    target, student = models(a.weights, a.upstream, a.target)
    cases = load_holdout_cases(a.raw/'sealed.json')[:count]
    games = evaluate(network, target, student, cases, a.seed)
    matched = games == expected['games'][:count]
    payload = {'author':'陈博文 2260031814','purpose':'Checkpoint reload verification; repeated games are not new independent evaluation samples',
               'target':a.target,'seed':a.seed,'arm':a.arm,'budget':a.budget,'checkpoint_sha256':digest,
               'archived_evaluation_sha256':hashlib.sha256((folder/f'evaluation-{a.budget}.json').read_bytes()).hexdigest(),
               'games':games,'matches_archived_games':matched,'extra_evaluation_frames':sum(g['frames'] for g in games)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'games':len(games),'matches_archived_games':matched,'extra_frames':payload['extra_evaluation_frames']}))
    if not matched:
        raise RuntimeError('Replay differs from the archived result; inspect the saved comparison before drawing conclusions')


if __name__=='__main__':
    main()
