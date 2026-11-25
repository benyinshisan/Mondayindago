"""Figures for the paper and the second presentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TECHNIQUE_ORDER = [
    "random",
    "sampling",
    "hc_random_rnd",
    "hc_random_fail",
    "hc_saliency_rnd",
    "hc_saliency_fail",
    "ga_random_rnd",
    "ga_random_fail",
    "ga_saliency_rnd",
    "ga_saliency_fail",
]

COLORS = {
    "random": "#9ca3af",
    "sampling": "#2563eb",
    "hc_random_rnd": "#60a5fa",
    "hc_random_fail": "#3b82f6",
    "hc_saliency_rnd": "#f59e0b",
    "hc_saliency_fail": "#d97706",
    "ga_random_rnd": "#34d399",
    "ga_random_fail": "#10b981",
    "ga_saliency_rnd": "#a78bfa",
    "ga_saliency_fail": "#7c3aed",
}


def _load(out_dir: Path) -> tuple[dict, dict]:
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    raw = json.loads((out_dir / "raw" / "trials.json").read_text(encoding="utf-8"))
    return summary, raw


def plot_failures(out_dir: Path) -> Path:
    summary, _ = _load(out_dir)
    data = summary["summary"]
    techniques = [t for t in TECHNIQUE_ORDER if t in data]
    means = [data[t]["failure_mean"] for t in techniques]
    stds = [data[t]["failure_std"] for t in techniques]
    n_configs = data[techniques[0]]["n_configs"]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(techniques))
    ax.barh(y, means, xerr=stds, color=[COLORS.get(t, "#64748b") for t in techniques], capsize=3)
    ax.set_yticks(y, [t.replace("_", " ") for t in techniques])
    ax.invert_yaxis()
    ax.set_xlim(0, n_configs + 1)
    ax.set_xlabel(f"Failures found (out of {n_configs})")
    ax.set_title("Failure discovery by search strategy (mean ± s.d., 5 trials)")
    ax.grid(axis="x", alpha=0.25)
    for yi, mean in zip(y, means):
        ax.text(mean + 0.4, yi, f"{mean:.1f}", va="center", fontsize=8)
    fig.tight_layout()
    path = out_dir / "figures" / "failures.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_diversity(out_dir: Path) -> Path:
    summary, _ = _load(out_dir)
    data = summary["summary"]
    techniques = [t for t in TECHNIQUE_ORDER if t in data]
    metrics = [
        ("input_coverage", "Input coverage"),
        ("input_entropy", "Input entropy"),
        ("output_coverage", "Output coverage"),
        ("output_entropy", "Output entropy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    x = np.arange(len(techniques))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        values = [data[t][key] for t in techniques]
        ax.bar(x, values, color=[COLORS.get(t, "#64748b") for t in techniques])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xticks(x, [t.replace("_", "\n") for t in techniques], rotation=0, fontsize=7)
    fig.suptitle("Diversity of failure-inducing configurations and behaviours", y=1.02)
    fig.tight_layout()
    path = out_dir / "figures" / "diversity.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_predicted_vs_actual(out_dir: Path) -> Path:
    _summary, raw = _load(out_dir)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for technique in TECHNIQUE_ORDER:
        rows = [t for t in raw["trials"] if t["technique"] == technique]
        xs = [t["mean_predicted_failure"] for t in rows if t.get("mean_predicted_failure") is not None]
        ys = [t["failure_rate"] for t in rows if t.get("mean_predicted_failure") is not None]
        if not xs:
            continue
        ax.scatter(xs, ys, s=36, alpha=0.8, label=technique.replace("_", " "), color=COLORS.get(technique))
    ax.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1, label="perfect calibration")
    ax.set_xlabel("Mean predicted failure probability")
    ax.set_ylabel("Observed failure rate")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Surrogate confidence vs. observed failures (one point per trial)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    path = out_dir / "figures" / "predicted_vs_actual.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_failure_map(out_dir: Path) -> Path:
    _, raw = _load(out_dir)
    selected = ["random", "sampling", "hc_random_rnd", "hc_saliency_fail", "ga_random_rnd", "ga_saliency_fail"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, technique in zip(axes.ravel(), selected):
        configs = [
            r["config"]
            for t in raw["trials"]
            if t["technique"] == technique
            for r in t["records"]
            if r["failure"] == 1
        ]
        configs = np.asarray(configs)
        if len(configs):
            ax.scatter(configs[:, 1], configs[:, 3], s=14, alpha=0.65, color=COLORS.get(technique))
        ax.set_title(technique.replace("_", " "), fontsize=9)
        ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel(r"initial $\dot x$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"initial $\dot\theta$")
    fig.suptitle("Failure configurations in the velocity plane", y=1.01)
    fig.tight_layout()
    path = out_dir / "figures" / "failure_map.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectories(out_dir: Path) -> Path:
    _, raw = _load(out_dir)
    candidates = []
    for t in raw["trials"]:
        if t["technique"] not in {"hc_saliency_fail", "ga_saliency_fail", "sampling", "random"}:
            continue
        for r in t["records"]:
            if r["failure"] == 1:
                candidates.append((t["technique"], r))
    # Pick a short, a medium and a long failure for qualitative illustration.
    candidates.sort(key=lambda x: len(x[1]["trajectory"]))
    picks = [candidates[0], candidates[len(candidates) // 2], candidates[-1]] if candidates else []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for technique, rec in picks:
        traj = np.asarray(rec["trajectory"])
        label = f"{technique.replace('_', ' ')} ({len(traj) - 1} steps)"
        axes[0].plot(traj[:, 0], label=label)
        axes[1].plot(np.degrees(traj[:, 2]), label=label)
    axes[0].set_title("Cart position")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("x")
    axes[1].set_title("Pole angle")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("degrees")
    axes[1].axhline(12, ls="--", color="red", lw=1)
    axes[1].axhline(-12, ls="--", color="red", lw=1)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Representative failure trajectories")
    fig.tight_layout()
    path = out_dir / "figures" / "trajectories.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_all_figures(out_dir: Path) -> list[Path]:
    return [
        plot_failures(out_dir),
        plot_diversity(out_dir),
        plot_predicted_vs_actual(out_dir),
        plot_failure_map(out_dir),
        plot_trajectories(out_dir),
    ]
