"""Indago-style search over legal Pong action sequences, conditional on a fork.

The extension predicts *paired improvement* over a fixed challenger, rather
than failure of a training-time environment configuration. No future labels,
environment seed, RAM, target Q-values or test families enter its features.
Author: 陈博文 2260031814.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools

import numpy as np
import torch
from torch import nn

KINDS = ('hold', 'constant', 'alternating', 'blocked')
DURATIONS = (4, 8, 16)
PERIODS = (1, 2, 4)


def candidates():
    result = []
    for kind, duration, period, direction in itertools.product(KINDS, DURATIONS, PERIODS, (2, 3)):
        if kind != 'alternating' and period != 1:
            continue
        if kind == 'hold' and direction != 2:
            continue
        # Equal UP/DOWN counts make an alternating/blocked comparison possible.
        if kind == 'alternating' and duration % (2*period):
            continue
        result.append({'kind': kind, 'duration': duration, 'period': period, 'direction': direction})
    return result


def encode(macro):
    kind = [float(macro['kind'] == value) for value in KINDS]
    return np.asarray(kind + [macro['duration']/16, macro['period']/4, float(macro['direction']==3)], np.float32)


def family_split(rows, validation_fraction=0.25, seed=0):
    families = sorted({row['family'] for row in rows})
    if len(families) < 4:
        raise ValueError('At least four independent families are required')
    rng = np.random.default_rng(seed)
    rng.shuffle(families)
    count = min(len(families)-2, max(1, round(len(families)*validation_fraction)))
    validation = set(families[:count])
    train = [row for row in rows if row['family'] not in validation]
    val = [row for row in rows if row['family'] in validation]
    return train, val


class PairedSurrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(14, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)

    def predict(self, context, macros):
        x = np.stack([np.concatenate([context, encode(macro)]) for macro in macros])
        with torch.no_grad():
            return self(torch.as_tensor(x, dtype=torch.float32)).sigmoid().numpy()

    def gradient(self, context, macro):
        x = torch.tensor(np.concatenate([context, encode(macro)]), dtype=torch.float32, requires_grad=True)
        self(x).backward()
        return x.grad.detach().numpy()[7:]


def fit(rows, seed=0, epochs=200):
    # Constant-budget fitting; validation is diagnostic and never used to tune
    # the number of epochs or select a lucky checkpoint.
    train, validation = family_split(rows, seed=seed)
    torch.manual_seed(seed)
    model = PairedSurrogate()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.tensor(np.stack([np.concatenate([r['context'], encode(r['macro'])]) for r in train]), dtype=torch.float32)
    y = torch.tensor([r['improved'] for r in train], dtype=torch.float32)
    for _ in range(epochs):
        optimizer.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
        optimizer.step()
    model.eval()
    prediction = np.asarray([model.predict(r['context'], [r['macro']])[0] for r in validation])
    truth = np.asarray([r['improved'] for r in validation], dtype=float)
    return model, {'train_families': sorted({r['family'] for r in train}),
                   'validation_families': sorted({r['family'] for r in validation}),
                   'train_rows': len(train), 'validation_rows': len(validation),
                   'train_positives': int(y.sum()), 'validation_positives': int(truth.sum()),
                   'brier': float(np.mean((prediction-truth)**2)), 'epochs': epochs,
                   'constant_prior_brier': float(np.mean((float(y.mean())-truth)**2))}


@dataclass
class Selection:
    macro: dict
    queries: int
    gradient_queries: int
    predicted_improvement: float | None


def select(method, context, model, rng, *, budget=64, seeds=()):
    space = candidates()
    if method == 'random':
        return Selection(space[int(rng.integers(len(space)))], 0, 0, None)
    if budget < 1:
        raise ValueError('Positive surrogate query budget required')
    if method == 'sampling':
        indices = rng.choice(len(space), min(budget, len(space)), replace=False)
        pool = [space[i] for i in indices]
        prediction = model.predict(context, pool)
        index = int(np.argmax(prediction))
        return Selection(pool[index], len(pool), 0, float(prediction[index]))
    if method != 'hc':
        raise ValueError(method)
    current = dict(seeds[int(rng.integers(len(seeds)))]) if len(seeds) else space[int(rng.integers(len(space)))]
    best = current
    score = float(model.predict(context, [current])[0])
    queries, gradients = 1, 0
    visited = {tuple(current.values())}
    while queries < budget:
        gradient = model.gradient(context, current)
        gradients += 1
        # Legal one-coordinate mutations; rank by first-order saliency, then
        # confirm with the surrogate. This is a discrete adaptation of Indago.
        neighbors = [x for x in space if sum(x[k] != current[k] for k in current) == 1
                     and tuple(x.values()) not in visited]
        if not neighbors:
            break
        neighbors.sort(key=lambda x: float(np.dot(gradient, encode(x)-encode(current))), reverse=True)
        pool = neighbors[:min(8, budget-queries)]
        predictions = model.predict(context, pool)
        queries += len(pool)
        visited.update(tuple(x.values()) for x in pool)
        index = int(np.argmax(predictions))
        current = pool[index]
        if float(predictions[index]) > score:
            best, score = current, float(predictions[index])
    return Selection(best, queries, gradients, score)
