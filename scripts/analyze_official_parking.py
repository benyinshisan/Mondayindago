"""Analyse the official Indago Parking logs (pretrained agent + surrogate).

The script reads the per-episode JSON logs written by ``indago.experiments`` under
``logs/her/parking-v0_0/<strategy>/trial-*/<n>-log-<label>.json`` and computes:

* number of failure-inducing environment configurations
* input diversity (k-means coverage / entropy on the 24-d configuration encoding)
* output diversity (k-means coverage / entropy on zero-padded vehicle trajectories)

It is intentionally independent of the official (Python 3.6) environment and can
run in the course repository's modern Python environment.

The batch runner uses ``--num-episodes 10 --exp-name seed-sX`` for seeds 0..9, so
each method contributes 100 configurations across ten seed-specific directories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

METHOD_GLOBS = {
    "random": "random-failure-prob-dist-10-1-budget-3-seed-s*",
    "sampling": "mlp-nn-original-50-0.0-4-1000-failure-prob-dist-10-1-budget-3-seed-s*",
    "hc_saliency_rnd": "mlp-hc_saliency_rnd-50-0.0-4-50-100-0.005-failure-prob-dist-10-1-budget-3-seed-s*",
    "hc_saliency_failure": "mlp-hc_saliency_failure-50-0.0-4-50-100-0.005-failure-prob-dist-10-1-budget-3-seed-s*",
    "ga_saliency_rnd": "mlp-ga_saliency_rnd-50-0.0-4-50-0.75-failure-prob-dist-10-1-budget-3-seed-s*",
    "ga_saliency_failure": "mlp-ga_saliency_failure-50-0.0-4-50-0.75-failure-prob-dist-10-1-budget-3-seed-s*",
}


def encode_config(config: dict[str, Any]) -> np.ndarray:
    """Reproduce ParkingDataset.transform_mlp (24 features)."""
    num_lanes = int(config["num_lanes"])
    one_hot = np.zeros(2 * num_lanes, dtype=np.float64)
    for idx in config.get("parked_vehicles_lane_indices", []):
        one_hot[int(idx)] = 1.0
    return np.concatenate(
        [
            one_hot,
            [
                float(config["goal_lane_idx"]),
                float(config["heading_ego"]),
                float(config["position_ego"][0]),
                float(config["position_ego"][1]),
            ],
        ]
    )


def find_strategy_dirs(logs_dir: Path, pattern: str) -> list[Path]:
    dirs = sorted(p for p in logs_dir.glob(pattern) if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No strategy directories matching {pattern} under {logs_dir}")
    return dirs


def read_failures(strategy_dir: Path) -> list[dict[str, Any]]:
    failures = []
    for path in sorted(strategy_dir.glob("**/*-log-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data.get("is_success", 1)) == 0:
            failures.append(data)
    return failures


def count_failures_by_dir(strategy_dirs: list[Path]) -> list[int]:
    return [len(read_failures(d)) for d in strategy_dirs]


def pad_trajectories(trajectories: list[list[list[float]]], width: int | None = None) -> np.ndarray:
    if not trajectories:
        return np.empty((0, (width or 0) * 2))
    width = width or max(len(t) for t in trajectories)
    out = np.zeros((len(trajectories), width * 2), dtype=np.float64)
    for i, traj in enumerate(trajectories):
        arr = np.asarray(traj, dtype=np.float64).reshape(-1, 2)
        n = min(len(arr), width)
        out[i, : 2 * n] = arr[:n].reshape(-1)
    return out


def choose_k(X: np.ndarray, rng: np.random.Generator, max_k: int = 10) -> tuple[int, np.ndarray]:
    n = len(X)
    if n < 3:
        return 1, np.zeros(n, dtype=int)
    best_k, best_labels, best_score = 2, None, -1.0
    for k in range(2, min(max_k, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1_000_000))).fit_predict(X)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(X, labels))
        if score > best_score * 1.2:
            best_k, best_labels, best_score = k, labels, score
    if best_labels is None:
        return 1, np.zeros(n, dtype=int)
    return best_k, best_labels


def diversity(
    groups: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_runs: int = 10,
    force_k: int | None = None,
) -> dict[str, dict[str, float]]:
    non_empty = [v for v in groups.values() if len(v) > 0]
    if not non_empty:
        return {name: {"coverage": 0.0, "entropy": 0.0, "k": 0, "n": 0} for name in groups}
    all_points = np.concatenate(non_empty, axis=0)
    results: dict[str, list[tuple[float, float, int]]] = {name: [] for name in groups}
    for _ in range(n_runs):
        run_rng = np.random.default_rng(int(rng.integers(1_000_000)))
        if force_k is not None and force_k < len(all_points):
            k = force_k
        else:
            k, _ = choose_k(all_points, run_rng)
        labels = KMeans(n_clusters=k, n_init=10, random_state=int(run_rng.integers(1_000_000))).fit_predict(
            all_points
        )
        offset = 0
        for name, points in groups.items():
            group_labels = labels[offset : offset + len(points)]
            offset += len(points)
            if len(points) == 0:
                results[name].append((0.0, 0.0, k))
                continue
            counts = np.bincount(group_labels, minlength=k).astype(float)
            coverage = float(np.count_nonzero(counts) / k)
            p = counts / counts.sum()
            p = p[p > 0]
            entropy = float(-(p * np.log2(p)).sum() / np.log2(k)) if k > 1 else 0.0
            results[name].append((coverage, entropy, k))
    return {
        name: {
            "coverage": float(np.mean([r[0] for r in runs])),
            "entropy": float(np.mean([r[1] for r in runs])),
            "k": round(np.mean([r[2] for r in runs])),
            "n": len(groups[name]),
        }
        for name, runs in results.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/official_parking"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    logs_dir: Path = args.logs_dir
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    method_dirs: dict[str, list[Path]] = {}
    for name, pattern in METHOD_GLOBS.items():
        method_dirs[name] = find_strategy_dirs(logs_dir, pattern)

    failures: dict[str, list[dict[str, Any]]] = {}
    per_seed: dict[str, list[int]] = {}
    input_groups: dict[str, np.ndarray] = {}
    trajectories_by_method: dict[str, list[list[list[float]]]] = {}
    for name, dirs in method_dirs.items():
        per_seed[name] = count_failures_by_dir(dirs)
        records = [r for d in dirs for r in read_failures(d)]
        failures[name] = records
        input_groups[name] = (
            np.asarray([encode_config(r["env_config"]) for r in records]) if records else np.empty((0, 24))
        )
        trajectories_by_method[name] = [r.get("car_trajectory", []) for r in records]

    global_width = max(
        (len(t) for trajectories in trajectories_by_method.values() for t in trajectories),
        default=0,
    )
    output_groups = {
        name: pad_trajectories(trajectories, width=global_width)
        for name, trajectories in trajectories_by_method.items()
    }

    input_div = diversity(input_groups, rng)
    output_div = diversity(output_groups, rng)
    input_div_k5 = diversity(input_groups, np.random.default_rng(args.seed + 1), force_k=5)
    output_div_k5 = diversity(output_groups, np.random.default_rng(args.seed + 2), force_k=5)

    rows = []
    for name, dirs in method_dirs.items():
        counts = np.asarray(per_seed[name], dtype=float)
        rows.append(
            {
                "method": name,
                "failures": len(failures[name]),
                "failure_mean": float(counts.mean()),
                "failure_std": float(counts.std(ddof=1)) if len(counts) > 1 else 0.0,
                "per_seed_failures": per_seed[name],
                "failure_rate": len(failures[name]) / 100.0,
                "input_coverage": input_div[name]["coverage"],
                "input_entropy": input_div[name]["entropy"],
                "input_k": input_div[name]["k"],
                "output_coverage": output_div[name]["coverage"],
                "output_entropy": output_div[name]["entropy"],
                "output_k": output_div[name]["k"],
                "input_coverage_k5": input_div_k5[name]["coverage"],
                "input_entropy_k5": input_div_k5[name]["entropy"],
                "output_coverage_k5": output_div_k5[name]["coverage"],
                "output_entropy_k5": output_div_k5[name]["entropy"],
                "strategy_dirs": ", ".join(str(d.relative_to(logs_dir)) for d in dirs),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "summary.csv", index=False)

    sampling = len(failures["sampling"])
    for row in rows:
        row["ratio_vs_sampling"] = (
            float(row["failures"]) / sampling if sampling > 0 else float("nan")
        )

    comparisons = {}
    sampling_counts = np.asarray(per_seed["sampling"], dtype=float)
    for name in method_dirs:
        if name == "sampling":
            continue
        counts = np.asarray(per_seed[name], dtype=float)
        u, p = mannwhitneyu(sampling_counts, counts, alternative="two-sided")
        comparisons[f"{name}_vs_sampling"] = {
            "mean_sampling": float(sampling_counts.mean()),
            "mean_method": float(counts.mean()),
            "mean_diff": float(counts.mean() - sampling_counts.mean()),
            "U": float(u),
            "p_value": float(p),
            "A12": float(u / (len(sampling_counts) * len(counts))),
        }
    payload = {
        "logs_dir": str(logs_dir),
        "n_episodes_per_method": 100,
        "methods": rows,
        "sampling_failures": sampling,
        "comparisons": comparisons,
        "notes": [
            "Pretrained Parking HER agent + pretrained AVF MLP (filter=50, layers=4).",
            "Each method: 10 seeds x 10 episodes = 100 configurations.",
            "sampling = nn with 1000 candidates, budget 3s; Indago = hc/ga saliency (rnd and failure seeds).",
            "Diversity = k-means coverage/entropy over all failures, 10 clustering runs.",
            "Mann-Whitney U and Vargha-Delaney A12 compare per-seed failure counts (n=10 seeds).",
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Official Parking reproduction (pretrained agent + surrogate)",
        "",
        "| Method | Failures / 100 | Mean ± s.d. per 10 seeds | Input coverage | Input entropy | Output coverage | Output entropy | Ratio vs sampling |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ratio = row["ratio_vs_sampling"]
        ratio_text = "n/a" if not np.isfinite(ratio) else f"{ratio:.2f}x"
        lines.append(
            f"| {row['method']} | {row['failures']} | {row['failure_mean']:.2f} ± {row['failure_std']:.2f} | "
            f"{row['input_coverage']:.3f} | {row['input_entropy']:.3f} | "
            f"{row['output_coverage']:.3f} | {row['output_entropy']:.3f} | {ratio_text} |"
        )
    (args.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
