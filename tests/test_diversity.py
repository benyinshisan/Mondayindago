import numpy as np

from indago_lite.diversity import diversity_for_groups, pad_trajectories, trajectory_representation


def test_pad_trajectories():
    out = pad_trajectories([np.array([1, 2, 3]), np.array([1])], width=4)
    assert out.shape == (2, 4)
    assert out[1, 1] == 0


def test_trajectory_representation_uses_position_and_angle():
    records = [
        {
            "trajectory": np.array([[0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.2, 0.0]]),
        }
    ]
    rep = trajectory_representation(records, use_angle=True, width=2)
    assert rep.shape == (1, 4)
    assert np.allclose(rep[0], [0.0, 0.0, 0.1, 0.2])


def test_diversity_metrics_in_range():
    rng = np.random.default_rng(0)
    groups = {
        "a": rng.normal(size=(20, 4)),
        "b": rng.normal(loc=2.0, size=(20, 4)),
    }
    result = diversity_for_groups(groups, rng=rng, n_cluster_runs=3)
    for metric in result.values():
        assert 0.0 <= metric.coverage <= 1.0
        assert 0.0 <= metric.entropy <= 1.0 + 1e-9
        assert metric.n_failures == 20
