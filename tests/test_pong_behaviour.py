import numpy as np
import torch

from indago_lite.pong_behaviour import PairedSurrogate, candidates, family_split, select


def _expand_macro(macro):
    """Mirror upstream MIAE01E1-1 miae01_dqn/pong_intervention.py Macro.action
    at commit ab0e2259fab8fcbbcbf13a950d186ac43cf461a3.
    """
    kind = macro['kind']
    duration = macro['duration']
    period = macro['period']
    direction = macro['direction']
    opposite = 3 if direction == 2 else 2
    if kind == 'hold':
        return (0,) * duration
    if kind == 'constant':
        return (direction,) * duration
    if kind == 'blocked':
        return (direction,) * (duration // 2) + (opposite,) * (duration - duration // 2)
    if kind == 'alternating':
        return tuple(direction if (i // period) % 2 == 0 else opposite for i in range(duration))
    raise ValueError(kind)


def test_candidate_space_pins_31_parameterized_and_27_distinct_sequences():
    space = candidates()
    assert len(space) == 31
    by_sequence = {}
    for macro in space:
        by_sequence.setdefault(_expand_macro(macro), []).append(macro)
    assert len(by_sequence) == 27
    duplicates = [group for group in by_sequence.values() if len(group) > 1]
    assert len(duplicates) == 4
    for group in duplicates:
        kinds = {m['kind'] for m in group}
        assert kinds == {'alternating', 'blocked'}
        assert len({(m['duration'], m['direction']) for m in group}) == 1


def test_no_family_leaks_into_validation():
    rows = [{'family': f'f{i}', 'variant': j} for i in range(12) for j in range(4)]
    train, val = family_split(rows, seed=23)
    assert {r['family'] for r in train}.isdisjoint({r['family'] for r in val})
    assert len(train) + len(val) == len(rows)


def test_saliency_search_never_exceeds_budget_or_emits_illegal_actions():
    torch.manual_seed(12)
    model = PairedSurrogate().eval()
    for method in ('random', 'sampling', 'hc'):
        for budget in (1, 7, 64):
            result = select(method, np.zeros(7), model, np.random.default_rng(8), budget=budget)
            assert result.queries <= budget
            assert result.macro in candidates()
