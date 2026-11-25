"""Surrogate failure classifier and saliency-based input attribution."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from torch import nn

from .env import ConfigSpace


@dataclass
class ClassifierMetrics:
    precision: float
    recall: float
    f1: float
    accuracy: float
    auc: float
    n: int
    positives: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "auc": self.auc,
            "n": self.n,
            "positives": self.positives,
        }


class FailureMLP(nn.Module):
    def __init__(self, input_size: int = 4, layers: int = 2, hidden: int = 32, dropout: float = 0.5):
        super().__init__()
        modules: list[nn.Module] = []
        in_features = input_size
        for _ in range(layers):
            modules.append(nn.Linear(in_features, hidden))
            modules.append(nn.BatchNorm1d(hidden))
            modules.append(nn.ReLU())
            modules.append(nn.Dropout(dropout))
            in_features = hidden
        modules.append(nn.Linear(in_features, 2))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _balanced_class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y.astype(int), minlength=2).astype(float)
    counts = np.maximum(counts, 1.0)
    weights = len(y) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _stratified_split(
    y: np.ndarray, fractions: Sequence[float], seed: int
) -> list[np.ndarray]:
    """Split indices into stratified parts. Fractions must sum to <= 1."""
    rng = np.random.default_rng(seed)
    idx_by_class = [np.flatnonzero(y == c) for c in (0, 1)]
    parts: list[list[int]] = [[] for _ in fractions]
    for idx in idx_by_class:
        idx = idx.copy()
        rng.shuffle(idx)
        n = len(idx)
        # Allocate proportionally, at least one sample per part when possible.
        sizes = [round(n * f) for f in fractions]
        while sum(sizes) > n:
            sizes[int(np.argmax(sizes))] -= 1
        while sum(sizes) < n:
            sizes[int(np.argmin(sizes))] += 1
        start = 0
        for part, size in zip(parts, sizes):
            part.extend(idx[start : start + size].tolist())
            start += size
    return [np.asarray(sorted(p), dtype=int) for p in parts]


def records_to_arrays(
    records: list[dict[str, Any]],
    config_space: ConfigSpace,
    filter_percent: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert episode records to normalised configurations and failure labels.

    The first ``filter_percent`` percent of training progress is discarded, as in
    the paper: early failures happen while the policy is still mostly random and
    are not informative about the final agent.
    """
    if not records:
        return np.empty((0, 4)), np.empty((0,), dtype=int)
    progresses = np.asarray([r["training_progress"] for r in records], dtype=float)
    threshold = np.quantile(progresses, filter_percent / 100.0)
    kept = [r for r in records if r["training_progress"] > threshold]
    if not kept:  # filter is too aggressive for a tiny dataset
        kept = records
    X = np.asarray([r["config"] for r in kept], dtype=np.float64)
    y = np.asarray([r["failure"] for r in kept], dtype=int)
    return config_space.normalize(X), y


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    layers: int = 2,
    seed: int = 0,
    epochs: int = 400,
    learning_rate: float = 3e-4,
    batch_size: int = 64,
    patience: int = 30,
    device: str = "cpu",
) -> tuple[FailureMLP, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FailureMLP(layers=layers).to(device)
    weights = _balanced_class_weights(y_train).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    Xt = torch.tensor(X_train, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.long, device=device)
    Xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    yv = torch.tensor(y_val, dtype=torch.long, device=device)

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(Xt), device=device)
        epoch_loss = 0.0
        for start in range(0, len(Xt), batch_size):
            idx = permutation[start : start + batch_size]
            if len(idx) < 2 and len(Xt) > 2:
                continue
            optimizer.zero_grad()
            logits = model(Xt[idx])
            loss = criterion(logits, yt[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(idx)

        model.eval()
        with torch.no_grad():
            val_logits = model(Xv)
            val_loss = float(criterion(val_logits, yv).item())
        history.append({"epoch": epoch, "train_loss": epoch_loss / max(len(Xt), 1), "val_loss": val_loss})
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    metadata = {"best_epoch": best_epoch, "best_val_loss": best_val, "epochs_run": len(history)}
    return model, metadata


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    logits = model(torch.tensor(X, dtype=torch.float32, device=device))
    return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()


def evaluate_classifier(
    model: nn.Module, X: np.ndarray, y: np.ndarray, threshold: float = 0.5
) -> ClassifierMetrics:
    if len(X) == 0:
        return ClassifierMetrics(0, 0, 0, 0, 0, 0, 0)
    proba = predict_proba(model, X)
    pred = (proba >= threshold).astype(int)
    positives = int(y.sum())
    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    auc = float(roc_auc_score(y, proba)) if 0 < positives < len(y) else float("nan")
    return ClassifierMetrics(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        accuracy=float(accuracy_score(y, pred)),
        auc=auc,
        n=len(y),
        positives=positives,
    )


def saliency(model: nn.Module, x: np.ndarray) -> np.ndarray:
    """Gradient of the failure probability w.r.t. one normalised configuration."""
    model.eval()
    xt = torch.tensor(np.asarray(x, dtype=np.float32).reshape(1, -1), requires_grad=True)
    prob = torch.softmax(model(xt), dim=1)[0, 1]
    (grad,) = torch.autograd.grad(prob, xt)
    return grad.detach().cpu().numpy()[0]


def save_classifier(model: FailureMLP, path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_classifier(path: Path, layers: int) -> FailureMLP:
    model = FailureMLP(layers=layers)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def train_and_select(
    records: list[dict[str, Any]],
    config_space: ConfigSpace,
    filter_percent: float = 30.0,
    layer_options: Sequence[int] = (1, 2, 3),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> tuple[FailureMLP, dict[str, Any]]:
    """Small grid search mirroring the paper's precision-first selection rule."""
    X, y = records_to_arrays(records, config_space, filter_percent=filter_percent)
    if len(X) < 20 or y.sum() == 0:
        raise ValueError(f"Not enough data to train a surrogate: n={len(X)}, failures={int(y.sum())}")

    # 60% train, 20% validation, 20% held-out test.
    train_idx, val_idx, test_idx = _stratified_split(y, (0.6, 0.2, 0.2), seed=42)
    best: tuple[float, float, int, int, FailureMLP, dict[str, Any]] | None = None

    for layers in layer_options:
        for seed in seeds:
            model, meta = train_classifier(
                X[train_idx], y[train_idx], X[val_idx], y[val_idx], layers=layers, seed=seed
            )
            val_metrics = evaluate_classifier(model, X[val_idx], y[val_idx])
            # Precision first; require at least 10% recall as in the paper.
            score = val_metrics.precision if val_metrics.recall >= 0.1 else val_metrics.precision * 0.5
            candidate = (score, val_metrics.precision, layers, seed, model, meta | val_metrics.to_dict())
            if best is None or candidate[0] > best[0]:
                best = candidate

    assert best is not None
    _, _, best_layers, best_seed, _, best_meta = best
    # Refit the selected architecture on train+val, keeping the held-out test set
    # untouched.  A small inner validation split drives early stopping.
    fit_idx = np.concatenate([train_idx, val_idx])
    inner_train, inner_val = _stratified_split(
        y[fit_idx], (0.8, 0.2), seed=best_seed
    )
    model, meta = train_classifier(
        X[fit_idx][inner_train],
        y[fit_idx][inner_train],
        X[fit_idx][inner_val],
        y[fit_idx][inner_val],
        layers=best_layers,
        seed=best_seed,
    )
    test_metrics = evaluate_classifier(model, X[test_idx], y[test_idx])
    info = {
        "layers": best_layers,
        "seed": best_seed,
        "filter_percent": filter_percent,
        "n_total": len(X),
        "n_train_val": len(fit_idx),
        "n_test": len(test_idx),
        "failures_total": int(y.sum()),
        "validation": best_meta,
        "test": test_metrics.to_dict(),
        "training": meta,
    }
    return model, info
