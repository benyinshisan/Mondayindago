"""Budget sweep: how quickly does each strategy saturate failure discovery?"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agent import load_model
from .env import ConfigurableCartPole, evaluate_configs
from .experiment import (
    _config_space,
    _failure_seeds,
    _generator_technique,
    _seed_mode,
    aggregate_results,
    load_config,
    prepare_agent_and_surrogate,
)
from .search import TorchSurrogate, make_generator

TECHNIQUES = [
    "random",
    "sampling",
    "hc_random_fail",
    "hc_saliency_fail",
    "ga_random_fail",
    "ga_saliency_fail",
]

BUDGETS = [50, 100, 200, 400, 800]


def run_budget_sweep(
    cfg_path: Path,
    out_dir: Path,
    budgets: list[int] | None = None,
    n_trials: int | None = None,
    n_configs: int | None = None,
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    budgets = budgets or BUDGETS
    n_trials = n_trials or int(cfg["search"]["n_trials"])
    n_configs = n_configs or int(cfg["search"]["n_configs"])
    max_steps = int(cfg["env"]["max_steps"])
    filter_percent = float(cfg["surrogate"]["filter_percent"])
    eval_space = _config_space(cfg["spaces"]["eval"])

    artifacts, surrogate_model, surrogate_info, progress, _final = prepare_agent_and_surrogate(
        cfg, out_dir, force=False
    )
    seed_configs = _failure_seeds(progress, filter_percent)
    surrogate = TorchSurrogate(surrogate_model)
    final_model = load_model(artifacts.model_path)
    env = ConfigurableCartPole(config_space=eval_space, max_steps=max_steps)

    rows: list[dict[str, Any]] = []
    for budget in budgets:
        trials: list[dict[str, Any]] = []
        for trial in range(n_trials):
            for technique in TECHNIQUES:
                import zlib

                rng = np.random.default_rng(
                    20_000 * trial + budget + zlib.crc32(technique.encode()) % 10_000
                )
                base = _generator_technique(technique)
                mode = _seed_mode(technique)
                generator = make_generator(
                    technique=base,
                    config_space=eval_space,
                    surrogate=surrogate if base != "random" else None,
                    seed_configs=seed_configs if mode == "fail" else None,
                    rng=rng,
                    max_evals=budget,
                    sample_size=budget,
                )
                results = generator.generate(n_configs)
                configs = np.asarray([r.config for r in results])
                records = evaluate_configs(final_model, configs, env)
                for rec, search_result in zip(records, results):
                    rec["predicted_failure"] = float(search_result.predicted_failure)
                    rec["search_evaluations"] = int(search_result.evaluations)
                failures = int(sum(r["failure"] for r in records))
                trials.append(
                    {
                        "trial": trial,
                        "technique": technique,
                        "n": len(records),
                        "failures": failures,
                        "failure_rate": failures / len(records),
                        "mean_episode_length": float(
                            np.mean([r["episode_length"] for r in records])
                        ),
                        "mean_predicted_failure": float(
                            np.nanmean([r["predicted_failure"] for r in records])
                        )
                        if any(not np.isnan(r["predicted_failure"]) for r in records)
                        else None,
                        "search_evaluations": int(generator.stats.evaluations),
                        "records": [
                            {
                                "config": r["config"].tolist(),
                                "failure": int(r["failure"]),
                                "episode_length": int(r["episode_length"]),
                                "trajectory": np.asarray(r["trajectory"]).tolist(),
                                "predicted_failure": float(r["predicted_failure"])
                                if not np.isnan(r["predicted_failure"])
                                else None,
                            }
                            for r in records
                        ],
                    }
                )
        raw = {
            "config": cfg,
            "agent_metadata": artifacts.metadata,
            "seed_configs": len(seed_configs),
            "trials": trials,
        }
        budget_dir = out_dir / "budget" / f"b{budget}"
        budget_dir.mkdir(parents=True, exist_ok=True)
        result = aggregate_results(raw, budget_dir)
        for technique, summary in result["summary"].items():
            rows.append(
                {
                    "budget": budget,
                    "technique": technique,
                    "failure_mean": summary["failure_mean"],
                    "failure_std": summary["failure_std"],
                    "failure_rate_mean": summary["failure_rate_mean"],
                    "search_evaluations_mean": summary["search_evaluations_mean"],
                    "input_coverage": summary["input_coverage"],
                    "input_entropy": summary["input_entropy"],
                    "output_coverage": summary["output_coverage"],
                    "output_entropy": summary["output_entropy"],
                    "mean_episode_length": summary["mean_episode_length"],
                }
            )
        print(f"[budget {budget}] done", flush=True)

    env.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "budget_sweep.csv", index=False)
    payload = {
        "surrogate": surrogate_info,
        "budgets": budgets,
        "n_trials": n_trials,
        "n_configs": n_configs,
        "rows": rows,
    }
    (out_dir / "budget_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def plot_budget_sweep(out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(out_dir / "budget_sweep.csv")
    techniques = list(dict.fromkeys(df["technique"]))
    colors = {
        "random": "#9ca3af",
        "sampling": "#2563eb",
        "hc_random_fail": "#3b82f6",
        "hc_saliency_fail": "#d97706",
        "ga_random_fail": "#10b981",
        "ga_saliency_fail": "#7c3aed",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for technique in techniques:
        sub = df[df["technique"] == technique].sort_values("budget")
        axes[0].errorbar(
            sub["budget"],
            sub["failure_mean"],
            yerr=sub["failure_std"],
            marker="o",
            capsize=3,
            label=technique.replace("_", " "),
            color=colors.get(technique),
        )
        axes[1].plot(
            sub["budget"],
            sub["output_entropy"],
            marker="o",
            label=technique.replace("_", " "),
            color=colors.get(technique),
        )
    axes[0].set_xticks(df["budget"].unique(), [str(x) for x in df["budget"].unique()])
    axes[0].set_xlabel("Surrogate-evaluation budget per configuration")
    axes[0].set_ylabel("Failures found (out of 30)")
    axes[0].set_title("Failure discovery vs. search budget")
    axes[1].set_xticks(df["budget"].unique(), [str(x) for x in df["budget"].unique()])
    axes[1].set_xlabel("Surrogate-evaluation budget per configuration")
    axes[1].set_ylabel("Output entropy")
    axes[1].set_title("Behavioural diversity vs. search budget")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)
    fig.tight_layout()
    path = out_dir / "figures" / "budget_sweep.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
