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
        return np.empty((0, config_space.dim)), np.empty((0,), dtype=int)
    if filter_percent > 0 and all("training_progress" in r for r in records):
        progresses = np.asarray([r["training_progress"] for r in records], dtype=float)
        threshold = np.quantile(progresses, filter_percent / 100.0)
        kept = [r for r in records if r["training_progress"] > threshold]
        if not kept:  # filter is too aggressive for a tiny dataset
            kept = records
    else:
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
    input_size: int | None = None,
) -> tuple[FailureMLP, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = int(input_size) if input_size is not None else int(X_train.shape[1])
    model = FailureMLP(input_size=in_dim, layers=layers).to(device)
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


def load_classifier(path: Path, layers: int, input_size: int = 4) -> FailureMLP:
    model = FailureMLP(input_size=input_size, layers=layers)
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
                X[train_idx],
                y[train_idx],
                X[val_idx],
                y[val_idx],
                layers=layers,
                seed=seed,
                input_size=config_space.dim,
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
        input_size=config_space.dim,
    )
    test_metrics = evaluate_classifier(model, X[test_idx], y[test_idx])
    info = {
        "input_size": config_space.dim,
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


class SafetyMultiHeadMLP(nn.Module):
    """Multi-head surrogate predicting task failure, robot fall, and risk margin."""

    def __init__(self, input_size: int, layers: int = 2, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        modules: list[nn.Module] = []
        in_features = input_size
        for _ in range(layers):
            modules.append(nn.Linear(in_features, hidden))
            modules.append(nn.BatchNorm1d(hidden))
            modules.append(nn.ReLU())
            modules.append(nn.Dropout(dropout))
            in_features = hidden
        self.trunk = nn.Sequential(*modules)
        self.fail_head = nn.Linear(in_features, 2)
        self.fell_head = nn.Linear(in_features, 2)
        self.margin_head = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        fail_logits = self.fail_head(h)
        fell_logits = self.fell_head(h)
        margin = torch.sigmoid(self.margin_head(h)).squeeze(-1)
        return fail_logits, fell_logits, margin


class SafetySurrogateAdapter:
    """Adapt ``SafetyMultiHeadMLP`` to the ``Surrogate`` search protocol."""

    def __init__(
        self,
        model: SafetyMultiHeadMLP,
        w_fail: float = 0.6,
        w_fell: float = 0.25,
        w_margin: float = 0.15,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.device = device
        total = float(w_fail + w_fell + w_margin)
        if total <= 0:
            raise ValueError("Safety surrogate weights must sum to a positive value")
        self.w_fail = float(w_fail) / total
        self.w_fell = float(w_fell) / total
        self.w_margin = float(w_margin) / total

    def _composite_tensor(self, xt: torch.Tensor) -> torch.Tensor:
        fail_logits, fell_logits, margin = self.model(xt)
        p_fail = torch.softmax(fail_logits, dim=1)[:, 1]
        p_fell = torch.softmax(fell_logits, dim=1)[:, 1]
        return self.w_fail * p_fail + self.w_fell * p_fell + self.w_margin * margin

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        xt = torch.tensor(np.atleast_2d(X), dtype=torch.float32, device=self.device)
        return self._composite_tensor(xt).cpu().numpy()

    @torch.no_grad()
    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        self.model.eval()
        xt = torch.tensor(np.atleast_2d(X), dtype=torch.float32, device=self.device)
        fail_logits, fell_logits, margin = self.model(xt)
        p_fail = torch.softmax(fail_logits, dim=1)[:, 1]
        p_fell = torch.softmax(fell_logits, dim=1)[:, 1]
        comp = self.w_fail * p_fail + self.w_fell * p_fell + self.w_margin * margin
        return {
            "p_fail": p_fail.cpu().numpy(),
            "p_fell": p_fell.cpu().numpy(),
            "risk_margin": margin.cpu().numpy(),
            "composite": comp.cpu().numpy(),
        }

    def saliency(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        xt = torch.tensor(
            np.asarray(x, dtype=np.float32).reshape(1, -1),
            device=self.device,
            requires_grad=True,
        )
        score = self._composite_tensor(xt)[0]
        (grad,) = torch.autograd.grad(score, xt)
        return grad.detach().cpu().numpy()[0]


def train_safety_surrogate(
    records: list[dict[str, Any]],
    config_space: ConfigSpace,
    filter_percent: float = 30.0,
    layers: int = 2,
    hidden: int = 64,
    dropout: float = 0.25,
    seed: int = 0,
    epochs: int = 300,
    learning_rate: float = 3e-4,
    batch_size: int = 64,
    patience: int = 30,
    device: str = "cpu",
) -> tuple[SafetyMultiHeadMLP, dict[str, Any]]:
    """Train a safety-aware multi-head surrogate on episode logs."""
    if not records:
        raise ValueError("Cannot train safety surrogate on empty records")
    if filter_percent > 0 and all("training_progress" in r for r in records):
        progresses = np.asarray([r["training_progress"] for r in records], dtype=float)
        threshold = np.quantile(progresses, filter_percent / 100.0)
        kept = [r for r in records if r["training_progress"] > threshold]
        if not kept:
            kept = records
    else:
        kept = records

    X = config_space.normalize(np.asarray([r["config"] for r in kept], dtype=np.float64))
    y_fail = np.asarray([int(r["failure"]) for r in kept], dtype=int)
    y_fell = np.asarray([int(bool(r.get("fell", 0))) for r in kept], dtype=int)
    m_risk = np.clip(
        np.asarray([float(r.get("risk_margin", float(r["failure"]))) for r in kept], dtype=np.float32),
        0.0,
        1.0,
    )
    if len(X) < 20 or y_fail.sum() == 0:
        raise ValueError(f"Not enough data to train safety surrogate: n={len(X)}, failures={int(y_fail.sum())}")

    train_idx, val_idx, test_idx = _stratified_split(y_fail, (0.6, 0.2, 0.2), seed=seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SafetyMultiHeadMLP(
        input_size=config_space.dim, layers=layers, hidden=hidden, dropout=dropout
    ).to(device)

    fail_criterion = nn.CrossEntropyLoss(weight=_balanced_class_weights(y_fail[train_idx]).to(device))
    if 0 < y_fell[train_idx].sum() < len(train_idx):
        fell_criterion = nn.CrossEntropyLoss(weight=_balanced_class_weights(y_fell[train_idx]).to(device))
    else:
        fell_criterion = nn.CrossEntropyLoss()
    margin_criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    Xt = torch.tensor(X[train_idx], dtype=torch.float32, device=device)
    yf_t = torch.tensor(y_fail[train_idx], dtype=torch.long, device=device)
    yw_t = torch.tensor(y_fell[train_idx], dtype=torch.long, device=device)
    mt = torch.tensor(m_risk[train_idx], dtype=torch.float32, device=device)

    Xv = torch.tensor(X[val_idx], dtype=torch.float32, device=device)
    yf_v = torch.tensor(y_fail[val_idx], dtype=torch.long, device=device)
    yw_v = torch.tensor(y_fell[val_idx], dtype=torch.long, device=device)
    mv = torch.tensor(m_risk[val_idx], dtype=torch.float32, device=device)

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    stale = 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 2 and len(Xt) > 2:
                continue
            optimizer.zero_grad()
            fail_logits, fell_logits, margin_pred = model(Xt[idx])
            loss = (
                fail_criterion(fail_logits, yf_t[idx])
                + 0.5 * fell_criterion(fell_logits, yw_t[idx])
                + 0.5 * margin_criterion(margin_pred, mt[idx])
            )
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            vf_logits, vw_logits, vm_pred = model(Xv)
            val_loss = float(
                (
                    fail_criterion(vf_logits, yf_v)
                    + 0.5 * fell_criterion(vw_logits, yw_v)
                    + 0.5 * margin_criterion(vm_pred, mv)
                ).item()
            )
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
    adapter = SafetySurrogateAdapter(model, device=device)
    comp = adapter.predict_components(X[test_idx])
    pred_fail = (comp["p_fail"] >= 0.5).astype(int)
    yt_fail = y_fail[test_idx]
    yt_fell = y_fell[test_idx]
    mt_test = m_risk[test_idx]
    fail_prec = float(precision_score(yt_fail, pred_fail, zero_division=0))
    fail_rec = float(recall_score(yt_fail, pred_fail, zero_division=0))
    fail_auc = (
        float(roc_auc_score(yt_fail, comp["p_fail"]))
        if 0 < yt_fail.sum() < len(yt_fail)
        else float("nan")
    )
    fell_auc = (
        float(roc_auc_score(yt_fell, comp["p_fell"]))
        if 0 < yt_fell.sum() < len(yt_fell)
        else float("nan")
    )
    info = {
        "input_size": config_space.dim,
        "layers": layers,
        "hidden": hidden,
        "filter_percent": filter_percent,
        "n_total": len(X),
        "failures_total": int(y_fail.sum()),
        "falls_total": int(y_fell.sum()),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "test_fail_precision": fail_prec,
        "test_fail_recall": fail_rec,
        "test_fail_auc": fail_auc,
        "test_fell_auc": fell_auc,
        "test_margin_mae": float(np.mean(np.abs(comp["risk_margin"] - mt_test))),
    }
    return model, info
