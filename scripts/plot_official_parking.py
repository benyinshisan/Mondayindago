"""Figures for the official Parking reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "random": "#9ca3af",
    "sampling": "#2563eb",
    "hc_saliency_rnd": "#f59e0b",
    "hc_saliency_failure": "#d97706",
    "ga_saliency_rnd": "#a78bfa",
    "ga_saliency_failure": "#7c3aed",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("results/official_parking"))
    args = parser.parse_args()
    data = json.loads((args.dir / "summary.json").read_text(encoding="utf-8"))
    rows = data["methods"]
    methods = [r["method"] for r in rows]
    failures = [r["failures"] for r in rows]
    fig_dir = args.dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(methods))
    ax.bar(x, failures, color=[COLORS.get(m, "#64748b") for m in methods])
    ax.axhline(
        next((r["failures"] for r in rows if r["method"] == "sampling"), 0),
        ls="--",
        color="#2563eb",
        lw=1,
        label="sampling baseline",
    )
    ax.set_xticks(x, [m.replace("_", "\n") for m in methods], fontsize=8)
    ax.set_ylabel("Failure-inducing configurations (out of 100)")
    ax.set_title("Official Indago Parking reproduction: failure discovery")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    for xi, value in zip(x, failures):
        ax.text(xi, value + 0.3, str(value), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "failures.png", dpi=200)
    plt.close(fig)

    metrics = [
        ("input_coverage", "Input coverage"),
        ("input_entropy", "Input entropy"),
        ("output_coverage", "Output coverage"),
        ("output_entropy", "Output entropy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), metrics):
        values = [r[key] for r in rows]
        ax.bar(x, values, color=[COLORS.get(m, "#64748b") for m in methods])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xticks(x, [m.replace("_", "\n") for m in methods], fontsize=7)
    fig.suptitle("Diversity of failures (k-means coverage / entropy)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "diversity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fixed-k sensitivity: with only a handful of failures, silhouette often
    # selects k=2; k=5 exposes how concentrated the failures are.
    k5_metrics = [
        ("input_coverage_k5", "Input coverage (k=5)"),
        ("input_entropy_k5", "Input entropy (k=5)"),
        ("output_coverage_k5", "Output coverage (k=5)"),
        ("output_entropy_k5", "Output entropy (k=5)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), k5_metrics):
        values = [r[key] for r in rows]
        ax.bar(x, values, color=[COLORS.get(m, "#64748b") for m in methods])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xticks(x, [m.replace("_", "\n") for m in methods], fontsize=7)
    fig.suptitle("Diversity of failures (fixed k=5 sensitivity)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "diversity_k5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()
