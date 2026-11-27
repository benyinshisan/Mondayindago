"""Clustering-based input/output diversity metrics (coverage and entropy)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


@dataclass
class DiversityResult:
    coverage: float
    entropy: float
    k: int
    n_failures: int


def _choose_k(X: np.ndarray, rng: np.random.Generator, max_k: int = 10) -> tuple[int, np.ndarray]:
    n = len(X)
    if n < 3:
        return 1, np.zeros(n, dtype=int)
    best_k, best_labels, best_score = 2, None, -1.0
    upper = min(max_k, n - 1)
    for k in range(2, upper + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1_000_000))).fit_predict(X)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(X, labels))
        # Accept a larger k only when the silhouette improves by at least 20%.
        if score > best_score * 1.2:
            best_k, best_labels, best_score = k, labels, score
    if best_labels is None:
        best_labels = np.zeros(n, dtype=int)
        best_k = 1
    return best_k, best_labels


def diversity_for_groups(
    groups: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_cluster_runs: int = 10,
) -> dict[str, DiversityResult]:
    """Compute coverage/entropy of each group w.r.t. a shared clustering.

    ``groups`` maps a technique name to a matrix of failure representations
    (environment configurations or flattened trajectories).
    """
    all_points = np.concatenate([v for v in groups.values() if len(v) > 0], axis=0)
    if len(all_points) < 3:
        return {name: DiversityResult(0.0, 0.0, 0, len(v)) for name, v in groups.items()}

    results: dict[str, list[DiversityResult]] = {name: [] for name in groups}
    for run in range(n_cluster_runs):
        run_rng = np.random.default_rng(int(rng.integers(1_000_000)))
        k, _ = _choose_k(all_points, run_rng)
        labels = KMeans(n_clusters=k, n_init=10, random_state=int(run_rng.integers(1_000_000))).fit_predict(
            all_points
        )
        # Recover the slice of labels belonging to each group.
        offset = 0
        run_labels: dict[str, np.ndarray] = {}
        for name, points in groups.items():
            run_labels[name] = labels[offset : offset + len(points)]
            offset += len(points)

        for name, group_labels in run_labels.items():
            if len(group_labels) == 0:
                results[name].append(DiversityResult(0.0, 0.0, k, 0))
                continue
            counts = np.bincount(group_labels, minlength=k).astype(float)
            coverage = float(np.count_nonzero(counts) / k)
            p = counts / counts.sum()
            p = p[p > 0]
            entropy = float(-(p * np.log2(p)).sum() / np.log2(k)) if k > 1 else 0.0
            results[name].append(DiversityResult(coverage, entropy, k, len(group_labels)))

    averaged: dict[str, DiversityResult] = {}
    for name, runs in results.items():
        averaged[name] = DiversityResult(
            coverage=float(np.mean([r.coverage for r in runs])),
            entropy=float(np.mean([r.entropy for r in runs])),
            k=round(np.mean([r.k for r in runs])),
            n_failures=max(r.n_failures for r in runs),
        )
    return averaged


def pad_trajectories(trajectories: Sequence[np.ndarray], width: int | None = None) -> np.ndarray:
    """Zero-pad 1-D trajectories to a common length."""
    if len(trajectories) == 0:
        return np.empty((0, 0))
    max_len = width or max(len(t) for t in trajectories)
    out = np.zeros((len(trajectories), max_len), dtype=np.float64)
    for i, traj in enumerate(trajectories):
        n = min(len(traj), max_len)
        out[i, :n] = np.asarray(traj[:n])
    return out


def trajectory_representation(
    records: Sequence[dict[str, Any]], use_angle: bool = True, width: int | None = None
) -> np.ndarray:
    """Flatten the cart-position (and optionally pole-angle) trajectory."""
    series = []
    for rec in records:
        traj = np.asarray(rec["trajectory"], dtype=np.float64)
        columns = [0, 2] if use_angle else [0]
        series.append(traj[:, columns].reshape(-1))
    return pad_trajectories(series, width=(width * 2 if width is not None and use_angle else width))


def resample_multivariate_trajectory(traj: np.ndarray, target_len: int = 50) -> np.ndarray:
    """Resample a (T, F) trajectory uniformly to ``target_len`` frames and flatten."""
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] == 0:
        return np.zeros(target_len * arr.shape[1], dtype=np.float64)
    if arr.shape[0] == 1:
        return np.tile(arr[0], (target_len, 1)).reshape(-1)
    src_t = np.linspace(0.0, 1.0, arr.shape[0])
    dst_t = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, arr.shape[1]), dtype=np.float64)
    for col in range(arr.shape[1]):
        out[:, col] = np.interp(dst_t, src_t, arr[:, col])
    return out.reshape(-1)


def humanoid_trajectory_representation(
    records: Sequence[dict[str, Any]],
    key: str = "whole_body_trajectory",
    target_len: int = 50,
    standardize: bool = True,
) -> np.ndarray:
    """Embed variable-length humanoid trajectories into fixed-width feature vectors."""
    if not records:
        return np.empty((0, 0), dtype=np.float64)
    rows = []
    for rec in records:
        raw = rec.get(key)
        if raw is None:
            raw = rec["trajectory"]
        rows.append(resample_multivariate_trajectory(np.asarray(raw, dtype=np.float64), target_len=target_len))
    mat = np.asarray(rows, dtype=np.float64)
    if standardize and len(mat) >= 2:
        mean = mat.mean(axis=0, keepdims=True)
        std = mat.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        mat = (mat - mean) / std
    return mat
