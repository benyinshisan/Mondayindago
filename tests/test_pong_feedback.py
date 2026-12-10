import numpy as np
import pytest
from indago_lite.pong_feedback import outcome, unique_candidates, sequence, choose


def test_pair_labels_distinguish_harm_from_no_change():
    assert outcome(dict(eligible=True, improved=False, degraded=True)) == 0
    assert outcome(dict(eligible=True, improved=False, degraded=False)) == 1
    assert outcome(dict(eligible=True, improved=True, degraded=False)) == 2
    with pytest.raises(ValueError):
        outcome(dict(eligible=False, improved=False, degraded=False))


def test_legal_sequences_are_unique():
    space = unique_candidates()
    assert len(space) == 27
    assert len({sequence(m) for m in space}) == len(space)
    assert all(set(sequence(m)) <= {0, 2, 3} for m in space)


def test_negative_gain_abstains_but_exploration_can_collect_evidence():
    class Model:
        models = [None] * 3
        def predict(self, context, macros):
            n = len(macros)
            return np.tile([.6, .2, .2], (n, 1)), np.full(n, -.4), np.zeros(n)
    macro, info = choose(Model(), np.zeros(7))
    assert macro['kind'] == 'base' and info['abstained']
    macro, info = choose(Model(), np.zeros(7), explore=True)
    assert macro['kind'] != 'base' and not info['abstained']


def test_outcome_ensemble_fits_completed_pairs_and_returns_probabilities():
    from indago_lite.pong_feedback import fit_outcomes
    macro = unique_candidates()[0]
    rows = [dict(family=f'f{i}', context=[i/10]*7, macro=macro,
                 eligible=True, improved=i % 3 == 2, degraded=i % 3 == 0)
            for i in range(9)]
    model = fit_outcomes(rows, seed=91, device='cpu', members=2, epochs=3)
    p, gain, uncertainty = model.predict(np.zeros(7), [macro])
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(gain, p[:, 2]-p[:, 0], atol=1e-6)
    assert np.isfinite(p).all() and (uncertainty >= 0).all()
