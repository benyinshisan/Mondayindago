"""Generate 300-DPI publication figures for BiGym 2.0 Phase 2 and Phase 3 results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _plot_phase2(root: Path) -> None:
    d = root / "results" / "bigym2" / "reach_target_dual"
    fig_dir = d / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    env_sum = json.loads((d / "summary_envelope.json").read_text(encoding="utf-8"))
    id_sum = json.loads((d / "summary_id.json").read_text(encoding="utf-8"))
    raw_env = json.loads((d / "raw_envelope_trials.json").read_text(encoding="utf-8"))
    drift = json.loads((d / "surrogate_drift_audit.json").read_text(encoding="utf-8"))
    filt = json.loads((d / "ablation_filter.json").read_text(encoding="utf-8"))
    budg = json.loads((d / "ablation_budget.json").read_text(encoding="utf-8"))
    hm = np.load(d / "spatial_heatmap_data.npz")

    # 1. Failure & Diversity comparison
    techs = list(env_sum["summary"].keys())
    labels = [t.replace("_", "\n") for t in techs]
    fail_rates = [env_sum["summary"][t]["failures_per_100"] for t in techs]
    fall_rates = [100.0 * env_sum["summary"][t]["fall_rate"] for t in techs]
    in_cov = [env_sum["summary"][t]["input_div_k5"]["coverage"] for t in techs]
    in_ent = [env_sum["summary"][t]["input_div_k5"]["entropy"] for t in techs]
    out_cov = [env_sum["summary"][t]["output_div_k5"]["coverage"] for t in techs]
    out_ent = [env_sum["summary"][t]["output_div_k5"]["entropy"] for t in techs]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    x = np.arange(len(techs))
    w = 0.36
    axes[0, 0].bar(x - w / 2, fail_rates, width=w, label="Total Failure %", color="#2563eb")
    axes[0, 0].bar(x + w / 2, fall_rates, width=w, label="WBC Fall (Sev 3) %", color="#dc2626")
    axes[0, 0].set_xticks(x, labels, fontsize=8)
    axes[0, 0].set_ylabel("Rate (%)")
    axes[0, 0].set_title("A. ReachTargetDualG1 Envelope Failure & Fall Rate (200 configs)")
    axes[0, 0].legend()

    id_techs = list(id_sum["summary"].keys())
    xi = np.arange(len(id_techs))
    axes[0, 1].bar(
        xi - w / 2,
        [id_sum["summary"][t]["failures_per_100"] for t in id_techs],
        width=w,
        label="Level-ID (Narrow)",
        color="#64748b",
    )
    axes[0, 1].bar(
        xi + w / 2,
        [env_sum["summary"][t]["failures_per_100"] for t in id_techs],
        width=w,
        label="Level-Envelope (Expanded)",
        color="#d97706",
    )
    axes[0, 1].set_xticks(xi, [t.replace("_", "\n") for t in id_techs], fontsize=8)
    axes[0, 1].set_ylabel("Failure Rate (%)")
    axes[0, 1].set_title("B. Narrow Level-ID vs. Expanded Level-Envelope")
    axes[0, 1].legend()

    axes[1, 0].bar(x - w / 2, in_cov, width=w, label="Coverage (k=5)", color="#059669")
    axes[1, 0].bar(x + w / 2, in_ent, width=w, label="Entropy (k=5)", color="#10b981")
    axes[1, 0].set_xticks(x, labels, fontsize=8)
    axes[1, 0].set_ylim(0, 1.08)
    axes[1, 0].set_title("C. Input Configuration Diversity (6D, k=5)")
    axes[1, 0].legend()

    axes[1, 1].bar(x - w / 2, out_cov, width=w, label="Coverage (k=5)", color="#7c3aed")
    axes[1, 1].bar(x + w / 2, out_ent, width=w, label="Entropy (k=5)", color="#a78bfa")
    axes[1, 1].set_xticks(x, labels, fontsize=8)
    axes[1, 1].set_ylim(0, 1.08)
    axes[1, 1].set_title("D. 15D Whole-Body Humanoid Trajectory Diversity (k=5)")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "failure_and_diversity.png", dpi=300)
    plt.close(fig)

    # 2. Spatial (dx, dz) heatmap + saliency vector field
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    xs = 0.45 + hm["xs"]
    zs = 0.80 + hm["zs"]
    q = hm["quiver"]
    for ax, grid, tech_name, title in (
        (axes[0], hm["grid_p_fail"], "hc_saliency_fail", "Binary MLP Surrogate + HC Saliency Fails"),
        (axes[1], hm["grid_p_safe"], "hc_safety_archive_fail", "Safety Multi-Head + Archive HC Fails"),
    ):
        im = ax.contourf(xs, zs, grid, levels=20, cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax.quiver(0.45 + q[:, 0], 0.80 + q[:, 1], q[:, 2], q[:, 3], color="#1e293b", alpha=0.75)
        ax.axvline(0.55, color="#0f172a", linestyle="--", linewidth=1.1, label="BiGym2 comment x=0.55")
        ax.axhline(0.95, color="#334155", linestyle=":", linewidth=1.1, label="BiGym2 comment z=0.95")
        pts = [
            r["config"]
            for t in raw_env[tech_name]
            for r in t["records"]
            if int(r["failure"]) == 1
        ]
        if pts:
            arr = np.asarray(pts)
            mx = 0.45 + 0.5 * (arr[:, 0] + arr[:, 3])
            mz = 0.80 + 0.5 * (arr[:, 2] + arr[:, 5])
            ax.scatter(mx, mz, c="#1d4ed8", edgecolors="white", s=34, label="Actual Failures", zorder=5)
        ax.set_xlabel("Target X (m)")
        ax.set_ylabel("Target Z (m)")
        ax.set_ylim(0.615, 0.968)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.88, label="Predicted Risk")
    fig.tight_layout()
    fig.savefig(fig_dir / "spatial_heatmap_saliency.png", dpi=300)
    plt.close(fig)

    # 3. Surrogate Over-Optimization Gap & Filter-Percent Drift
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pred_techs = [t for t in techs if env_sum["summary"][t]["mean_predicted_failure"] is not None]
    xp = np.arange(len(pred_techs))
    preds = [100.0 * env_sum["summary"][t]["mean_predicted_failure"] for t in pred_techs]
    acts = [env_sum["summary"][t]["failures_per_100"] for t in pred_techs]
    axes[0].bar(xp - w / 2, preds, width=w, label="Predicted Risk (%)", color="#94a3b8")
    axes[0].bar(xp + w / 2, acts, width=w, label="Actual Failure Rate (%)", color="#ef4444")
    axes[0].set_xticks(xp, [t.replace("_", "\n") for t in pred_techs], fontsize=8)
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_title("A. Surrogate Over-Optimization Gap (Predicted vs. Actual)")
    axes[0].legend()

    fps = [0, 30, 50, 70]
    int_auc = [drift[f"binary_f{f}"]["internal_test"]["auc"] for f in fps]
    ora_auc = [drift[f"binary_f{f}"]["oracle_500"]["roc_auc"] for f in fps]
    hc_yield = [filt[str(f)]["hc_saliency_fail"]["failures_per_100"] for f in fps]
    ax2 = axes[1].twinx()
    l1 = axes[1].plot(fps, int_auc, marker="o", label="Internal Train-Log AUC", color="#2563eb")
    l2 = axes[1].plot(fps, ora_auc, marker="s", label="500-Oracle Final-Policy AUC", color="#059669")
    l3 = ax2.plot(fps, hc_yield, marker="^", linestyle="--", label="HC+Fail Yield (%)", color="#d97706")
    axes[1].set_xlabel("Training Progress Filter (%)")
    axes[1].set_ylabel("ROC-AUC")
    ax2.set_ylabel("HC+Fail Failure Rate (%)")
    axes[1].set_xticks(fps, [f"{f}%" for f in fps])
    axes[1].set_title("B. Concept Drift & Filter-Percent Ablation")
    lines = l1 + l2 + l3
    axes[1].legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "surrogate_overoptimization_and_filter.png", dpi=300)
    plt.close(fig)

    # 4. Budget sweep vs Wall-clock comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    budgets = sorted(int(b) for b in budg)
    for tech, color in (
        ("sampling", "#2563eb"),
        ("hc_saliency_fail", "#d97706"),
        ("ga_saliency_fail", "#7c3aed"),
        ("hc_safety_archive_fail", "#059669"),
    ):
        ys = [budg[str(b)][tech]["failures_per_100"] for b in budgets]
        axes[0].plot(budgets, ys, marker="o", label=tech, color=color)
    axes[0].set_xscale("log")
    axes[0].set_xticks(budgets, [str(b) for b in budgets])
    axes[0].set_xlabel("Surrogate Evaluation Budget per Config")
    axes[0].set_ylabel("Failure Rate (%)")
    axes[0].set_title("A. Failure Rate vs. Surrogate Budget")
    axes[0].legend(fontsize=8)

    wc_techs = [t for t in techs if t != "random"]
    ms_vals = [env_sum["summary"][t]["search_ms_per_config"] for t in wc_techs]
    ent_vals = [env_sum["summary"][t]["input_div_k5"]["entropy"] for t in wc_techs]
    offsets = {
        "sampling": (5, 4),
        "sampling_10k": (5, -8),
        "hc_random_fail": (5, 4),
        "hc_saliency_rnd": (-55, 7),
        "hc_saliency_fail": (-52, -12),
        "ga_saliency_rnd": (5, 4),
        "ga_saliency_fail": (5, 4),
        "hc_safety_archive_fail": (-62, -13),
    }
    axes[1].scatter(ms_vals, ent_vals, s=90, color="#0f766e")
    for t, mx, ey in zip(wc_techs, ms_vals, ent_vals):
        axes[1].annotate(
            t,
            (mx, ey),
            fontsize=7.5,
            xytext=offsets.get(t, (4, 4)),
            textcoords="offset points",
        )
    axes[1].set_xlim(-10, 175)
    axes[1].set_ylim(-0.06, 1.04)
    axes[1].set_xlabel("Search Wall-Clock Time (ms / config)")
    axes[1].set_ylabel("Input Diversity Entropy (k=5)")
    axes[1].set_title("B. Wall-Clock Cost vs. Failure Diversity (incl. Sampling-10k)")
    fig.tight_layout()
    fig.savefig(fig_dir / "budget_vs_wallclock.png", dpi=300)
    plt.close(fig)


def _plot_phase3(root: Path) -> None:
    d = root / "results" / "bigym2" / "pick_box"
    fig_dir = d / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    astra = json.loads((d / "pick_box_astra_s2_summary.json").read_text(encoding="utf-8"))
    opus = json.loads((d / "pick_box_opus_s2_summary.json").read_text(encoding="utf-8"))
    raw_astra = json.loads((d / "pick_box_astra_s2_raw_trials.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, agg, title in (
        (axes[0], astra, "A. PickBoxG1 astra-s2 (85% official)"),
        (axes[1], opus, "B. PickBoxG1 opus-s2 (99% official)"),
    ):
        techs = list(agg["summary"].keys())
        x = np.arange(len(techs))
        s1 = np.array([agg["summary"][t]["severity_counts"]["1"] for t in techs])
        s2 = np.array([agg["summary"][t]["severity_counts"]["2"] for t in techs])
        s3 = np.array([agg["summary"][t]["severity_counts"]["3"] for t in techs])
        ax.bar(x, s3, label="Sev 3: Fall", color="#dc2626")
        ax.bar(x, s2, bottom=s3, label="Sev 2: Drop / Edge Col", color="#f59e0b")
        ax.bar(x, s1, bottom=s3 + s2, label="Sev 1: Timeout", color="#64748b")
        ax.set_xticks(x, [t.replace("_", "\n") for t in techs], fontsize=7.5)
        ax.set_ylabel("Failures / 100")
        ax.set_title(title)
        ax.legend(fontsize=8)

    pts = [
        r
        for t in raw_astra["hc_safety_archive_fail"]
        for r in t["records"]
    ]
    cfgs = np.asarray([r["config"] for r in pts])
    sevs = np.asarray([int(r["severity"]) for r in pts])
    colors = {0: "#cbd5e1", 1: "#475569", 2: "#f59e0b", 3: "#dc2626"}
    for sev, label in ((0, "Success"), (1, "Sev 1 Timeout"), (2, "Sev 2 Drop/Col"), (3, "Sev 3 Fall")):
        mask = sevs == sev
        if np.any(mask):
            axes[2].scatter(cfgs[mask, 0], cfgs[mask, 1], c=colors[sev], label=label, s=36, alpha=0.85)
    axes[2].set_xlabel("Box dx (m)")
    axes[2].set_ylabel("Box dy (m)")
    axes[2].set_title("C. PickBox Spatial Failure Map (Safety Archive HC)")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "pick_box_safety_redteam.png", dpi=300)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    _plot_phase2(repo_root)
    _plot_phase3(repo_root)
    print("All BiGym2 figures generated successfully.")


if __name__ == "__main__":
    main()
