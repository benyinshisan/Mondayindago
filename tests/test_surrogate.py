import numpy as np

from indago_lite.env import ConfigSpace
from indago_lite.surrogate import (
    FailureMLP,
    evaluate_classifier,
    predict_proba,
    records_to_arrays,
    saliency,
    train_classifier,
)


def _synthetic_records(n=400, seed=0):
    rng = np.random.default_rng(seed)
    # Configurations live inside the [-3, 3] box used by the test ConfigSpace.
    X = rng.uniform(-3.0, 3.0, size=(n, 4))
    # Separable but noisy label: large |x_dot| and |theta_dot| are failures.
    logits = 3.0 * np.abs(X[:, 1]) + 2.0 * np.abs(X[:, 3]) - 2.0
    y = (logits + rng.normal(scale=0.5, size=n) > 0).astype(int)
    records = [
        {
            "config": x,
            "failure": int(label),
            "training_progress": int(1000 + i),
        }
        for i, (x, label) in enumerate(zip(X, y))
    ]
    return records, X, y


def test_records_to_arrays_filters_early_progress():
    records, _, _ = _synthetic_records()
    space = ConfigSpace(low=[-3, -3, -3, -3], high=[3, 3, 3, 3])
    X, y = records_to_arrays(records, space, filter_percent=50)
    assert len(X) < len(records)
    assert set(np.unique(y)).issubset({0, 1})
    assert np.all(np.abs(X) <= 1.0 + 1e-6)


def test_classifier_learns_signal():
    records, _, _ = _synthetic_records(n=800, seed=1)
    space = ConfigSpace(low=[-3, -3, -3, -3], high=[3, 3, 3, 3])
    X, y = records_to_arrays(records, space, filter_percent=0)
    idx = np.arange(len(X))
    rng = np.random.default_rng(0)
    rng.shuffle(idx)
    train, val = idx[:600], idx[600:]
    model, _ = train_classifier(X[train], y[train], X[val], y[val], layers=2, seed=0, epochs=80)
    metrics = evaluate_classifier(model, X[val], y[val])
    assert metrics.auc > 0.8
    probs = predict_proba(model, X[val])
    assert probs.shape == (len(val),)
    assert np.all((probs >= 0) & (probs <= 1))


def test_saliency_shape_and_finite():
    model = FailureMLP(layers=2)
    x = np.zeros(4, dtype=np.float32)
    grad = saliency(model, x)
    assert grad.shape == (4,)
    assert np.all(np.isfinite(grad))
