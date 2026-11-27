"""Shared search-execution, calibration, diversity, and statistical helpers for BiGym 2.0."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)

from indago_lite.diversity import humanoid_trajectory_representation
from indago_lite.env import ConfigSpace
from indago_lite.search import (
    ArchiveRepulsiveHillClimbingGenerator,
    SamplingGenerator,
    SearchResult,
    Surrogate,
    make_generator,
)


def vargha_delaney_a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Vargha-Delaney A12 effect size P(X > Y) + 0.5 * P(X == Y)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n1, n2 = len(xa), len(ya)
    if n1 == 0 or n2 == 0:
        return 0.5
    ranks = rankdata(np.concatenate([xa, ya]))
    r1 = float(np.sum(ranks[:n1]))
    return float((r1 / n1 - (n1 + 1.0) / 2.0) / n2)


def compare_seed_counts(
    scores_a: Sequence[float], scores_b: Sequence[float]
) -> dict[str, float]:
    """Run Mann-Whitney U, Wilcoxon signed-rank, and Vargha-Delaney A12."""
    xa = np.asarray(scores_a, dtype=np.float64)
    ya = np.asarray(scores_b, dtype=np.float64)
    u_stat, mw_p = mannwhitneyu(xa, ya, alternative="two-sided")
    diffs = xa - ya
    if np.allclose(diffs, 0.0):
        w_p = 1.0
    else:
        try:
            _, w_p = wilcoxon(xa, ya, zero_method="wilcox")
        except ValueError:
            w_p = 1.0
    return {
        "mean_diff": float(np.mean(xa) - np.mean(ya)),
        "mann_whitney_u": float(u_stat),
        "mann_whitney_p": float(mw_p),
        "wilcoxon_p": float(w_p),
        "a12": vargha_delaney_a12(xa, ya),
    }


def compute_surrogate_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    """Compute binary discrimination, calibration, and top-decile precision."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(p_pred, dtype=np.float64).reshape(-1)
    n = len(y)
    pos = int(y.sum())
    pred_bin = (p >= 0.5).astype(int)
    top_n = max(1, int(np.ceil(0.10 * n)))
    top_idx = np.argsort(p)[::-1][:top_n]
    return {
        "n": int(n),
        "positives": pos,
        "base_rate": float(pos / max(1, n)),
        "roc_auc": float(roc_auc_score(y, p)) if 0 < pos < n else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if 0 < pos < n else float("nan"),
        "precision_05": float(precision_score(y, pred_bin, zero_division=0)),
        "recall_05": float(recall_score(y, pred_bin, zero_division=0)),
        "precision_top10pct": float(y[top_idx].mean()) if n > 0 else float("nan"),
        "brier": float(np.mean((p - y) ** 2)) if n > 0 else float("nan"),
        "mean_pred": float(np.mean(p)) if n > 0 else float("nan"),
    }


def extract_failure_seeds(
    records: Sequence[dict[str, Any]],
    filter_percent: float = 30.0,
    include_fell_only: bool = False,
) -> list[np.ndarray]:
    """Extract failure seed configs after discarding early training progress."""
    if not records:
        return []
    if filter_percent > 0 and all("training_progress" in r for r in records):
        progresses = np.asarray([r["training_progress"] for r in records], dtype=float)
        threshold = np.quantile(progresses, filter_percent / 100.0)
        kept = [r for r in records if r["training_progress"] > threshold]
        if not kept:
            kept = list(records)
    else:
        kept = list(records)
    if include_fell_only:
        seeds = [np.asarray(r["config"], dtype=np.float64) for r in kept if int(r.get("fell", 0)) == 1]
        if seeds:
            return seeds
    return [np.asarray(r["config"], dtype=np.float64) for r in kept if int(r["failure"]) == 1]


def generate_for_technique(
    technique: str,
    config_space: ConfigSpace,
    binary_surrogate: Surrogate | None,
    safety_surrogate: Surrogate | None,
    failure_seeds: Sequence[np.ndarray] | None,
    rng: np.random.Generator,
    n_configs: int,
    max_evals: int = 1000,
    sample_size: int = 1000,
) -> tuple[list[SearchResult], float, int]:
    """Run one search technique and return ``(results, ms_per_config, total_evals)``."""
    t0 = time.perf_counter()
    seeds = list(failure_seeds or [])
    if technique == "random":
        gen = make_generator("random", config_space, None, None, rng, max_evals=max_evals)
    elif technique == "sampling":
        gen = SamplingGenerator(
            config_space=config_space,
            surrogate=binary_surrogate,
            sample_size=sample_size,
            max_evals=max_evals,
            rng=rng,
        )
    elif technique == "sampling_10k":
        gen = SamplingGenerator(
            config_space=config_space,
            surrogate=binary_surrogate,
            sample_size=10_000,
            max_evals=10_000,
            rng=rng,
        )
    elif technique == "hc_random_fail":
        gen = make_generator(
            "hc_random", config_space, binary_surrogate, seeds, rng, max_evals=max_evals
        )
    elif technique == "hc_saliency_rnd":
        gen = make_generator(
            "hc_saliency", config_space, binary_surrogate, None, rng, max_evals=max_evals
        )
    elif technique == "hc_saliency_fail":
        gen = make_generator(
            "hc_saliency", config_space, binary_surrogate, seeds, rng, max_evals=max_evals
        )
    elif technique == "ga_saliency_rnd":
        gen = make_generator(
            "ga_saliency", config_space, binary_surrogate, None, rng, max_evals=max_evals
        )
    elif technique == "ga_saliency_fail":
        gen = make_generator(
            "ga_saliency", config_space, binary_surrogate, seeds, rng, max_evals=max_evals
        )
    elif technique == "hc_binary_archive_fail":
        gen = ArchiveRepulsiveHillClimbingGenerator(
            config_space=config_space,
            surrogate=binary_surrogate,
            seed_configs=seeds,
            max_evals=max_evals,
            mutation="saliency",
            patience=6,
            min_archive_dist=0.20,
            repulsion_weight=0.30,
            rng=rng,
        )
    elif technique == "hc_safety_archive_fail":
        surr = safety_surrogate if safety_surrogate is not None else binary_surrogate
        gen = ArchiveRepulsiveHillClimbingGenerator(
            config_space=config_space,
            surrogate=surr,
            seed_configs=seeds,
            max_evals=max_evals,
            mutation="saliency",
            patience=6,
            min_archive_dist=0.20,
            repulsion_weight=0.30,
            rng=rng,
        )
    else:
        raise ValueError(f"Unknown technique: {technique!r}")

    results = gen.generate(n_configs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, float(elapsed_ms / max(1, n_configs)), int(gen.stats.evaluations)


def _choose_k(X: np.ndarray, rng: np.random.Generator, max_k: int = 10) -> int:
    n = len(X)
    if n < 3:
        return 1
    best_k, best_score = 2, -1.0
    upper = min(max_k, n - 1)
    for k in range(2, upper + 1):
        labels = KMeans(
            n_clusters=k, n_init=10, random_state=int(rng.integers(1_000_000))
        ).fit_predict(X)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(X, labels))
        if score > best_score * 1.2:
            best_k, best_score = k, score
    return best_k


def diversity_with_optional_k(
    groups: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_runs: int = 10,
    force_k: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute k-means coverage and normalized entropy across groups."""
    non_empty = [v for v in groups.values() if len(v) > 0]
    if not non_empty:
        return {name: {"coverage": 0.0, "entropy": 0.0, "k": 0, "n": 0} for name in groups}
    all_points = np.concatenate(non_empty, axis=0)
    if len(all_points) < 3:
        return {
            name: {
                "coverage": 1.0 if len(v) > 0 else 0.0,
                "entropy": 0.0,
                "k": 1,
                "n": len(v),
            }
            for name, v in groups.items()
        }

    runs: dict[str, list[tuple[float, float, int]]] = {name: [] for name in groups}
    for _ in range(n_runs):
        run_rng = np.random.default_rng(int(rng.integers(1_000_000)))
        if force_k is not None and 2 <= force_k < len(all_points):
            k = int(force_k)
        else:
            k = _choose_k(all_points, run_rng)
        if k < 2:
            labels = np.zeros(len(all_points), dtype=int)
            k = 1
        else:
            labels = KMeans(
                n_clusters=k, n_init=10, random_state=int(run_rng.integers(1_000_000))
            ).fit_predict(all_points)
        offset = 0
        for name, pts in groups.items():
            gl = labels[offset : offset + len(pts)]
            offset += len(pts)
            if len(pts) == 0:
                runs[name].append((0.0, 0.0, k))
                continue
            counts = np.bincount(gl, minlength=k).astype(float)
            cov = float(np.count_nonzero(counts) / k)
            p = counts / counts.sum()
            p = p[p > 0]
            ent = float(-(p * np.log2(p)).sum() / np.log2(k)) if k > 1 else 0.0
            runs[name].append((cov, ent, k))

    return {
        name: {
            "coverage": float(np.mean([r[0] for r in vals])),
            "entropy": float(np.mean([r[1] for r in vals])),
            "k": round(float(np.mean([r[2] for r in vals]))),
            "n": len(groups[name]),
        }
        for name, vals in runs.items()
    }


def summarize_search_trials(
    trials_by_tech: dict[str, list[dict[str, Any]]],
    eval_space: ConfigSpace,
    baseline: str = "sampling",
    seed: int = 7,
) -> dict[str, Any]:
    """Aggregate multi-seed search trials, diversity, calibration, and stats."""
    techniques = list(trials_by_tech.keys())
    rng = np.random.default_rng(seed)

    pooled_input: dict[str, np.ndarray] = {}
    pooled_fail_recs: dict[str, list[dict[str, Any]]] = {}
    all_fail_recs: list[dict[str, Any]] = []

    for tech in techniques:
        recs = [r for t in trials_by_tech[tech] for r in t["records"]]
        fails = [r for r in recs if int(r["failure"]) == 1]
        pooled_fail_recs[tech] = fails
        all_fail_recs.extend(fails)
        if fails:
            pooled_input[tech] = eval_space.normalize(
                np.asarray([r["config"] for r in fails], dtype=np.float64)
            )
        else:
            pooled_input[tech] = np.empty((0, eval_space.dim), dtype=np.float64)

    pooled_output: dict[str, np.ndarray] = {}
    if all_fail_recs:
        all_emb = humanoid_trajectory_representation(
            all_fail_recs, key="whole_body_trajectory", target_len=50, standardize=True
        )
        offset = 0
        for tech in techniques:
            n_f = len(pooled_fail_recs[tech])
            pooled_output[tech] = all_emb[offset : offset + n_f]
            offset += n_f
    else:
        for tech in techniques:
            pooled_output[tech] = np.empty((0, 0), dtype=np.float64)

    in_auto = diversity_with_optional_k(pooled_input, rng=rng, n_runs=10, force_k=None)
    in_k5 = diversity_with_optional_k(pooled_input, rng=rng, n_runs=10, force_k=5)
    out_auto = diversity_with_optional_k(pooled_output, rng=rng, n_runs=10, force_k=None)
    out_k5 = diversity_with_optional_k(pooled_output, rng=rng, n_runs=10, force_k=5)

    summary: dict[str, Any] = {}
    seed_failure_lists: dict[str, list[int]] = {}
    for tech in techniques:
        tlist = trials_by_tech[tech]
        recs = [r for t in tlist for r in t["records"]]
        n_total = len(recs)
        seed_fails = [sum(int(r["failure"]) for r in t["records"]) for t in tlist]
        seed_failure_lists[tech] = seed_fails
        total_failures = int(sum(seed_fails))
        total_falls = int(sum(int(bool(r.get("fell", False))) for r in recs))
        sev_counts = {
            str(s): int(sum(1 for r in recs if int(r.get("severity", 0)) == s))
            for s in (0, 1, 2, 3)
        }
        preds = [
            float(r["predicted_failure"])
            for r in recs
            if r.get("predicted_failure") is not None and np.isfinite(r["predicted_failure"])
        ]
        mean_pred = float(np.mean(preds)) if preds else float("nan")
        failure_rate = total_failures / max(1, n_total)
        summary[tech] = {
            "n_seeds": len(tlist),
            "n_total": n_total,
            "total_failures": total_failures,
            "failures_per_100": round(100.0 * failure_rate, 2),
            "failure_rate": round(failure_rate, 4),
            "per_seed_mean": round(float(np.mean(seed_fails)), 3),
            "per_seed_std": round(
                float(np.std(seed_fails, ddof=1)) if len(seed_fails) > 1 else 0.0, 3
            ),
            "total_falls": total_falls,
            "fall_rate": round(total_falls / max(1, n_total), 4),
            "severity_counts": sev_counts,
            "mean_predicted_failure": round(mean_pred, 4) if np.isfinite(mean_pred) else None,
            "overopt_gap": round(mean_pred - failure_rate, 4)
            if np.isfinite(mean_pred)
            else None,
            "search_ms_per_config": round(
                float(np.mean([t["search_ms_per_config"] for t in tlist])), 2
            ),
            "search_evaluations_mean": round(
                float(np.mean([t["search_evaluations"] for t in tlist])), 1
            ),
            "input_div_auto": in_auto[tech],
            "input_div_k5": in_k5[tech],
            "output_div_auto": out_auto[tech],
            "output_div_k5": out_k5[tech],
        }

    stats_vs_baseline: dict[str, Any] = {}
    if baseline in seed_failure_lists:
        base_vec = seed_failure_lists[baseline]
        for tech in techniques:
            if tech == baseline:
                continue
            stats_vs_baseline[tech] = compare_seed_counts(seed_failure_lists[tech], base_vec)

    stats_vs_random: dict[str, Any] = {}
    if "random" in seed_failure_lists:
        rnd_vec = seed_failure_lists["random"]
        for tech in techniques:
            if tech == "random":
                continue
            stats_vs_random[tech] = compare_seed_counts(seed_failure_lists[tech], rnd_vec)

    return {
        "summary": summary,
        "stats_vs_sampling": stats_vs_baseline,
        "stats_vs_random": stats_vs_random,
    }
