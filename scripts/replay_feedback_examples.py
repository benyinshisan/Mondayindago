"""Replay the first beneficial and harmful feedback confirmations for explanation.

Selection is lexicographic by target, method seed, and family, separately for
each outcome. These are post-study illustrations, not additional training or
held-out evaluation samples. Author: 陈博文 2260031814.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from run_pong_feedback import models
from miae01_dqn.pong_arena import PongArena
from miae01_dqn.pong_challenger import load_holdout_cases
from miae01_dqn.pong_intervention import Macro, branch_rollout
from tools.run_pong_behaviour_pilot import fork


class RecordingArena(PongArena):
    recording = False

    def step(self, right, left):
        result = super().step(right, left)
        if self.recording:
            self.pictures.append(self.rgb.copy())
        return result


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def make_gif(path, left, right, caption, font_path, result):
    font = ImageFont.truetype(str(font_path), 19)
    small = ImageFont.truetype(str(font_path), 16)
    frames = []
    for i in range(max(len(left), len(right))):
        canvas = Image.new('RGB', (680, 520), '#f7fafc')
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 8), caption, fill='#142c3d', font=font)
        draw.text((16, 37), '基础学生续局', fill='#142c3d', font=font)
        draw.text((352, 37), '插入短动作后续局', fill='#142c3d', font=font)
        for x, pictures, name in [(16, left, 'base'), (352, right, 'intervention')]:
            frame = Image.fromarray(pictures[min(i, len(pictures)-1)])
            frame = frame.resize((312, 410), Image.Resampling.NEAREST)
            canvas.paste(frame, (x, 70))
            ended = i >= len(pictures)-1
            label = ('下一普通分：' + ('挑战者' if result[name]['next_point']=='left' else '冻结对手')) if ended else f'分叉后决策 {i}'
            draw.text((x, 486), label, fill='#142c3d', font=small)
        frames.append(canvas)
    durations = [67] * len(frames)
    durations[-1] = 1600
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    frames[min(8, len(frames)-1)].save(path.with_suffix('.png'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--font', type=Path, required=True)
    a = p.parse_args()
    if not (a.raw/'completed.json').is_file():
        raise RuntimeError('Illustrations require the complete frozen matrix')
    if a.out.exists() and any(a.out.iterdir()):
        raise RuntimeError('Use a new output directory')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    a.out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for source in sorted(a.raw.glob('target-*/seed-*/feedback/search.json')):
        for row in sorted(json.loads(source.read_text(encoding='utf-8'))['rows'], key=lambda r:r['family']):
            for name, key in [('beneficial','improved'),('harmful','degraded')]:
                if name not in chosen and row[key]:
                    chosen[name] = (source, row)
    entries = []
    for name, (source, expected) in chosen.items():
        run = source.parent.parent
        target_id = int(run.parent.name.split('-')[1])
        method_seed = int(run.name.split('-')[1])
        target, student = models(a.weights, a.upstream, target_id)
        case = next(c for c in load_holdout_cases(run/'search-openings.json') if c.id==expected['family'])
        pictures = {}
        with RecordingArena() as arena:
            snapshot, seek = fork(arena, case, target, student)
            assert snapshot is not None
            assert snapshot.fingerprint() == expected['fork_fingerprint']
            result = {}
            preparation_frames = arena.frames
            for branch, macro in [('base',Macro('base')),('intervention',Macro(**expected['macro']))]:
                arena.pictures = [snapshot.rgb.copy()]
                arena.recording = True
                result[branch] = branch_rollout(arena, snapshot, target, student, macro, trace=True)
                arena.recording = False
                pictures[branch] = arena.pictures
                for field, value in expected[branch].items():
                    if field != 'trace':
                        assert result[branch][field] == value, (name, branch, field)
        record = {'outcome':name,'target':target_id,'method_seed':method_seed,
                  'family':case.id,'source_record':source.relative_to(a.raw).as_posix(),
                  'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                  'macro':expected['macro'],'fork_fingerprint':snapshot.fingerprint(),
                  'seek_decisions':seek,'replay_preparation_frames':preparation_frames,
                  'extra_illustration_frames':preparation_frames+sum(r['frames'] for r in result.values()),
                  'matched_original_fields':True, **result}
        write_json(a.out/(name+'.json'), record)
        title = f'同状态回放  目标{target_id}  方法种子{method_seed}  '+('有益示例' if name=='beneficial' else '有害示例')
        make_gif(a.out/(name+'.gif'),pictures['base'],pictures['intervention'],title,a.font,result)
        entries.append({k:record[k] for k in ('outcome','target','method_seed','family','macro','source_record','source_sha256','extra_illustration_frames','matched_original_fields')})
    write_json(a.out/'replay-summary.json', {'author':'陈博文 2260031814',
        'selection':'First feedback confirmation for each observed outcome, lexicographic target / method seed / family order',
        'scope':'Post-study illustrations only; no training, model selection, or new held-out games',
        'cases':entries,'missing_outcomes':[n for n in ('beneficial','harmful') if n not in chosen],
        'extra_simulator_frames':sum(r['extra_illustration_frames'] for r in entries)})
    print(json.dumps({'examples':len(entries),'extra_frames':sum(r['extra_illustration_frames'] for r in entries)}))


if __name__=='__main__':
    main()
