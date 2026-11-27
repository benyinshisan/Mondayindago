"""Unit tests for N-dimensional Indago search, safety surrogates, and humanoid diversity."""

from __future__ import annotations

import numpy as np

from indago_lite.diversity import (
    diversity_for_groups,
    humanoid_trajectory_representation,
    resample_multivariate_trajectory,
)
from indago_lite.env import ConfigSpace
from indago_lite.search import (
    ArchiveRepulsiveHillClimbingGenerator,
    GeneticGenerator,
    HillClimbingGenerator,
    RandomGenerator,
    SamplingGenerator,
    TorchSurrogate,
    make_generator,
)
from indago_lite.surrogate import (
    FailureMLP,
    SafetyMultiHeadMLP,
    SafetySurrogateAdapter,
    saliency,
    train_and_select,
    train_safety_surrogate,
)


class _NDQuadraticSurrogate:
    def __init__(self, dim: int):
        self.dim = dim

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.clip((X.sum(axis=1) + self.dim) / (2.0 * self.dim), 0.0, 1.0)

    def saliency(self, x: np.ndarray) -> np.ndarray:
        return np.ones(self.dim, dtype=np.float64)


class _MultiModalSurrogate:
    """Two symmetric failure peaks at (+0.8, ...) and (-0.8, ...)."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        p1 = np.exp(-2.0 * np.sum((X - 0.8) ** 2, axis=1))
        p2 = np.exp(-2.0 * np.sum((X + 0.8) ** 2, axis=1))
        return np.clip(np.maximum(p1, p2), 0.0, 1.0)

    def saliency(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        d1 = np.sum((x - 0.8) ** 2)
        d2 = np.sum((x + 0.8) ** 2)
        if d1 <= d2:
            return -4.0 * (x - 0.8) * np.exp(-2.0 * d1)
        return -4.0 * (x + 0.8) * np.exp(-2.0 * d2)


def test_config_space_nd_roundtrip():
    for dim in (1, 6, 9):
        low = -np.arange(1, dim + 1, dtype=float)
        high = np.arange(1, dim + 1, dtype=float)
        names = tuple(f"p{i}" for i in range(dim))
        space = ConfigSpace(low=low, high=high, names=names)
        assert space.dim == dim
        samples = space.sample(5, rng=np.random.default_rng(0))
        assert samples.shape == (5, dim)
        normed = space.normalize(samples)
        assert np.all(np.abs(normed) <= 1.0 + 1e-9)
        reloaded = ConfigSpace.from_dict(space.to_dict())
        assert reloaded.dim == dim
        assert reloaded.names == names


def test_generators_work_on_1d_and_6d():
    for dim in (1, 6):
        space = ConfigSpace(low=-np.ones(dim), high=np.ones(dim))
        surr = _NDQuadraticSurrogate(dim)
        rng = np.random.default_rng(dim)
        for tech in ("random", "sampling", "hc_saliency", "ga_saliency", "hc_safety_archive"):
            gen = make_generator(
                tech,
                config_space=space,
                surrogate=None if tech == "random" else surr,
                seed_configs=[np.zeros(dim)],
                rng=rng,
                max_evals=80,
                sample_size=30,
            )
            res = gen.generate(3)
            assert len(res) == 3
            for item in res:
                assert item.config.shape == (dim,)
                assert space.contains(item.config)

    assert isinstance(
        make_generator("hc_archive_saliency", ConfigSpace(low=[-1], high=[1]), _NDQuadraticSurrogate(1), None, np.random.default_rng(0)),
        ArchiveRepulsiveHillClimbingGenerator,
    )
    assert isinstance(
        GeneticGenerator(ConfigSpace(low=[-1], high=[1]), _NDQuadraticSurrogate(1)),
        GeneticGenerator,
    )
    assert isinstance(
        RandomGenerator(ConfigSpace(low=[-1], high=[1]), None),
        RandomGenerator,
    )
    assert isinstance(
        SamplingGenerator(ConfigSpace(low=[-1], high=[1]), _NDQuadraticSurrogate(1)),
        SamplingGenerator,
    )


def test_archive_repulsive_hc_spreads_beyond_single_basin():
    space = ConfigSpace(low=-np.ones(6), high=np.ones(6))
    surr = _MultiModalSurrogate()
    seed = [np.full(6, 0.78)]

    hc = HillClimbingGenerator(
        space, surr, max_evals=200, neighborhood_size=25, mutation="saliency", seed_configs=seed, rng=np.random.default_rng(1)
    )
    repulsive = ArchiveRepulsiveHillClimbingGenerator(
        space,
        surr,
        max_evals=200,
        neighborhood_size=25,
        mutation="saliency",
        patience=3,
        min_archive_dist=0.5,
        repulsion_weight=0.6,
        seed_configs=seed,
        rng=np.random.default_rng(1),
    )

    hc_cfgs = np.asarray([r.config for r in hc.generate(6)])
    rep_cfgs = np.asarray([r.config for r in repulsive.generate(6)])

    def mean_pairwise_dist(pts: np.ndarray) -> float:
        diffs = pts[:, None, :] - pts[None, :, :]
        return float(np.linalg.norm(diffs, axis=-1).mean())

    assert mean_pairwise_dist(rep_cfgs) > mean_pairwise_dist(hc_cfgs)


def test_nd_failure_mlp_and_safety_multihead_surrogate():
    rng = np.random.default_rng(42)
    space = ConfigSpace(low=-np.ones(6), high=np.ones(6))
    X = space.sample(240, rng=rng)
    fail = ((X[:, 0] > 0.2) | (X[:, 5] < -0.3)).astype(int)
    fell = ((X[:, 0] > 0.55) & (X[:, 2] < -0.2)).astype(int)
    margin = np.clip(0.5 * np.maximum(X[:, 0], -X[:, 5]) + 0.5 * fell, 0.0, 1.0)
    records = [
        {
            "config": x,
            "failure": int(f),
            "fell": int(w),
            "risk_margin": float(m),
            "training_progress": i,
        }
        for i, (x, f, w, m) in enumerate(zip(X, fail, fell, margin))
    ]

    model, info = train_and_select(records, space, filter_percent=20.0, layer_options=(2,), seeds=(0,))
    assert info["input_size"] == 6
    grad = saliency(model, np.zeros(6, dtype=np.float32))
    assert grad.shape == (6,)
    assert np.all(np.isfinite(grad))
    assert TorchSurrogate(model).predict_proba(np.zeros((2, 6))).shape == (2,)

    safety_model, safety_info = train_safety_surrogate(records, space, filter_percent=20.0, epochs=40, seed=0)
    assert isinstance(safety_model, SafetyMultiHeadMLP)
    assert safety_info["input_size"] == 6
    adapter = SafetySurrogateAdapter(safety_model)
    comps = adapter.predict_components(np.zeros((4, 6)))
    assert comps["composite"].shape == (4,)
    assert np.all((comps["composite"] >= 0.0) & (comps["composite"] <= 1.0))
    assert adapter.saliency(np.zeros(6)).shape == (6,)
    assert isinstance(FailureMLP(input_size=6), FailureMLP)


def test_humanoid_trajectory_resampling_and_diversity():
    rng = np.random.default_rng(0)
    short = rng.normal(loc=0.0, scale=0.1, size=(12, 15))
    long_traj = rng.normal(loc=1.0, scale=0.1, size=(83, 15))
    single = np.ones((1, 15))

    assert resample_multivariate_trajectory(short, target_len=50).shape == (50 * 15,)
    assert resample_multivariate_trajectory(single, target_len=50).shape == (50 * 15,)

    records_a = [{"whole_body_trajectory": short + 0.05 * i} for i in range(6)]
    records_b = [{"whole_body_trajectory": long_traj + 0.05 * i} for i in range(6)]
    all_emb = humanoid_trajectory_representation(records_a + records_b, target_len=50, standardize=True)
    assert all_emb.shape == (12, 50 * 15)

    groups = {
        "a": all_emb[:6],
        "b": all_emb[6:],
    }
    div = diversity_for_groups(groups, rng=rng, n_cluster_runs=3)
    for m in div.values():
        assert 0.0 <= m.coverage <= 1.0
        assert 0.0 <= m.entropy <= 1.0 + 1e-9
