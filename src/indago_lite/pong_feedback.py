"""Feedback-guided paired-outcome search. Author: 陈博文 2260031814.

Classes are harm, unchanged and benefit. Only eligible, completed paired
rollouts are fitted. This module never queries an environment or test labels.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .pong_behaviour import candidates, encode

BASE = {'kind': 'base', 'duration': 8, 'period': 1, 'direction': 2}


def outcome(row):
    if not row['eligible']:
        raise ValueError('Censored pairs have no observed outcome label')
    if row['improved'] and row['degraded']:
        raise ValueError('A pair cannot both improve and degrade')
    return 2 if row['improved'] else 0 if row['degraded'] else 1


def sequence(macro):
    """Canonical bounded action sequence, excluding the unchanged continuation."""
    n = macro['duration']
    d = macro['direction']
    if macro['kind'] == 'hold':
        return (0,) * n
    if macro['kind'] == 'constant':
        return (d,) * n
    period = macro['period'] if macro['kind'] == 'alternating' else n // 2
    return tuple(d if (i // period) % 2 == 0 else 5-d for i in range(n))


def unique_candidates():
    seen, result = set(), []
    for macro in candidates():
        key = sequence(macro)
        if key not in seen:
            seen.add(key)
            result.append(macro)
    return result


class OutcomeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, 32), nn.ReLU(), nn.Linear(32, 32),
                                 nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x):
        return self.net(x)


class Ensemble:
    def __init__(self, models, device):
        self.models = models
        self.device = device

    def predict(self, context, macros):
        x = torch.tensor(np.stack([np.r_[context, encode(m)] for m in macros]),
                         dtype=torch.float32, device=self.device)
        with torch.no_grad():
            p = torch.stack([m(x).softmax(-1) for m in self.models]).cpu().numpy()
        gains = p[:, :, 2] - p[:, :, 0]
        return p.mean(0), gains.mean(0), gains.std(0)


def fit_outcomes(rows, *, seed, device='cuda', members=3, epochs=200):
    rows = [r for r in rows if r['eligible']]
    families = sorted({r['family'] for r in rows})
    if len(families) < 4:
        raise ValueError('At least four independent fitting families required')
    x = np.stack([np.r_[r['context'], encode(r['macro'])] for r in rows])
    y = np.array([outcome(r) for r in rows])
    models = []
    for member in range(members):
        torch.manual_seed(seed + member)
        rng = np.random.default_rng(seed + member)
        sampled = rng.choice(families, len(families), replace=True)
        indices = [i for family in sampled for i, r in enumerate(rows) if r['family'] == family]
        tx = torch.tensor(x[indices], dtype=torch.float32, device=device)
        ty = torch.tensor(y[indices], dtype=torch.long, device=device)
        model = OutcomeModel().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        for _ in range(epochs):
            loss = nn.functional.cross_entropy(model(tx), ty)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        models.append(model.eval())
    return Ensemble(models, device)


def choose(ensemble, context, *, counts=None, explore=False):
    """Exploration is allowed only during training-time real confirmations.

    Static selection uses expected net gain with abstention at zero. Active search uses a
    fixed uncertainty/novelty bonus; all outcomes still require real execution.
    """
    macros = unique_candidates()
    p, gains, uncertainty = ensemble.predict(context, macros)
    score = gains.copy()
    if explore:
        visits = np.asarray([(counts or {}).get(sequence(m), 0) for m in macros])
        score += .25 * uncertainty + .10 / np.sqrt(1 + visits)
    index = int(np.argmax(score))
    abstain = not explore and gains[index] <= 0
    return (dict(BASE) if abstain else macros[index]), {
        'predicted_benefit': float(p[index, 2]), 'predicted_harm': float(p[index, 0]),
        'net_gain': float(gains[index]), 'uncertainty': float(uncertainty[index]),
        'acquisition': float(score[index]), 'abstained': bool(abstain),
        'surrogate_queries': len(macros) * len(ensemble.models),
    }
