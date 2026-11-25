import numpy as np
import torch

from indago_lite.env import ConfigSpace
from indago_lite.search import (
    GeneticGenerator,
    HillClimbingGenerator,
    RandomGenerator,
    SamplingGenerator,
    TorchSurrogate,
)


class QuadraticSurrogate:
    """Fitness is high near the upper corner of the box."""

    def predict_proba(self, X):
        X = np.atleast_2d(X)
        return np.clip((X.sum(axis=1) + 4) / 8, 0, 1)

    def saliency(self, x):
        return np.ones(4)


def _space():
    return ConfigSpace(low=[-1, -1, -1, -1], high=[1, 1, 1, 1])


def test_random_generator_bounds():
    gen = RandomGenerator(_space(), None, rng=np.random.default_rng(0))
    results = gen.generate(10)
    assert len(results) == 10
    for result in results:
        assert _space().contains(result.config)


def test_sampling_picks_best_candidate():
    gen = SamplingGenerator(
        _space(), QuadraticSurrogate(), sample_size=50, rng=np.random.default_rng(0)
    )
    results = gen.generate(3)
    assert len(results) == 3
    assert all(result.predicted_failure > 0.5 for result in results)


def test_hill_climbing_respects_budget():
    gen = HillClimbingGenerator(
        _space(),
        QuadraticSurrogate(),
        max_evals=100,
        neighborhood_size=10,
        mutation="random",
        rng=np.random.default_rng(0),
    )
    results = gen.generate(2)
    assert len(results) == 2
    assert all(result.evaluations <= 110 for result in results)
    assert all(result.predicted_failure >= 0.5 for result in results)


def test_genetic_algorithm_respects_budget():
    gen = GeneticGenerator(
        _space(),
        QuadraticSurrogate(),
        max_evals=100,
        population_size=20,
        mutation="saliency",
        rng=np.random.default_rng(0),
    )
    results = gen.generate(2)
    assert len(results) == 2
    assert all(result.evaluations <= 120 for result in results)


def test_torch_surrogate_adapts_model():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.stack([torch.zeros(len(x)), x.sum(dim=1)], dim=1)

    surrogate = TorchSurrogate(Model())
    probs = surrogate.predict_proba(np.zeros((3, 4)))
    assert probs.shape == (3,)
