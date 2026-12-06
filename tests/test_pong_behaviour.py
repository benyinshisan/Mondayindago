import numpy as np
import torch
from indago_lite.pong_behaviour import PairedSurrogate, candidates, family_split, select


def test_no_family_leaks_into_validation():
    rows = [{'family': f'f{i}', 'variant': j} for i in range(12) for j in range(4)]
    train, val = family_split(rows, seed=23)
    assert {r['family'] for r in train}.isdisjoint({r['family'] for r in val})
    assert len(train)+len(val) == len(rows)


def test_saliency_search_never_exceeds_budget_or_emits_illegal_actions():
    torch.manual_seed(12)
    model = PairedSurrogate().eval()
    for method in ('random', 'sampling', 'hc'):
        for budget in (1, 7, 64):
            result = select(method, np.zeros(7), model, np.random.default_rng(8), budget=budget)
            assert result.queries <= budget
            assert result.macro in candidates()
