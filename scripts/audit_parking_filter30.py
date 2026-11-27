"""Audit official Parking training_logs.zip under filter=0/30/50/70."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from indago_bigym.eval_metrics import compute_surrogate_metrics
from indago_lite.env import ConfigSpace
from indago_lite.surrogate import FailureMLP, predict_proba, train_classifier

PARKING_LOGS_ZIP = Path(
    "/home/cgzzzz/workplace/drl-testing-experiments/logs/her/parking-v0_0/training_logs.zip"
)


def encode_parking_24d(config: dict[str, Any]) -> np.ndarray:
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


def load_parking_training_logs(zip_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        entries = [n for n in zf.namelist() if n.endswith(".json")]

        def _sort_key(name: str) -> tuple[int, int]:
            m = re.search(r"(\d+)_(\d+)\.json$", name)
            return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

        for name in sorted(entries, key=_sort_key):
            data = json.loads(zf.read(name))
            cfg_vec = encode_parking_24d(data["env_config"])
            state = data.get("agent_state") or {}
            prog = state.get("training_progress")
            records.append(
                {
                    "name": name,
                    "config": cfg_vec,
                    "failure": int(int(data.get("is_success", 1)) == 0),
                    "training_progress": float(prog) if prog is not None else None,
                }
            )
    return records


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results" / "official_parking"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_parking_training_logs(PARKING_LOGS_ZIP)
    with_prog = [r for r in raw if r["training_progress"] is not None]
    # Official Parking dataset discards entries with missing training_progress (early pre-train),
    # or equivalently keeps entries with training_progress > filter_percent.
    X_raw_all = np.asarray([r["config"] for r in with_prog], dtype=np.float64)
    lo = X_raw_all.min(axis=0) - 1e-6
    hi = X_raw_all.max(axis=0) + 1e-6
    space = ConfigSpace(low=lo, high=hi)

    # Late-stage evaluation set: top 20% training_progress (>= 80)
    progs = np.asarray([float(r["training_progress"]) for r in with_prog], dtype=float)
    late_mask = progs >= 80.0
    X_late = space.normalize(np.asarray([r["config"] for r, m in zip(with_prog, late_mask) if m]))
    y_late = np.asarray([r["failure"] for r, m in zip(with_prog, late_mask) if m], dtype=int)

    rng = np.random.default_rng(7)
    audit: dict[str, Any] = {
        "zip_total_entries": len(raw),
        "entries_with_progress": len(with_prog),
        "late_eval_n": int(late_mask.sum()),
        "late_eval_failures": int(y_late.sum()),
        "filters": {},
    }

    for fp in (0, 30, 50, 70):
        # Train strictly on pre-80% progress matching filter >= fp so late_eval is out-of-time
        train_pool = [
            r for r in with_prog if float(r["training_progress"]) >= float(fp) and float(r["training_progress"]) < 80.0
        ]
        all_kept = [r for r in with_prog if float(r["training_progress"]) >= float(fp)]
        fail_seeds = np.asarray(
            [r["config"] for r in all_kept if r["failure"] == 1], dtype=np.float64
        )
        if len(fail_seeds) >= 5:
            labels = KMeans(n_clusters=5, n_init=10, random_state=0).fit_predict(
                space.normalize(fail_seeds)
            )
            counts = np.bincount(labels, minlength=5).astype(float)
            p = counts[counts > 0] / counts.sum()
            seed_entropy = float(-(p * np.log2(p)).sum() / np.log2(5))
            seed_cov = float(np.count_nonzero(counts) / 5.0)
        else:
            seed_entropy, seed_cov = 0.0, 0.0

        X_tr_all = space.normalize(np.asarray([r["config"] for r in train_pool], dtype=np.float64))
        y_tr_all = np.asarray([r["failure"] for r in train_pool], dtype=int)
        idx = np.arange(len(X_tr_all))
        rng.shuffle(idx)
        n_val = max(20, len(idx) // 5)
        va_idx, tr_idx = idx[:n_val], idx[n_val:]

        model: FailureMLP
        model, _ = train_classifier(
            X_tr_all[tr_idx],
            y_tr_all[tr_idx],
            X_tr_all[va_idx],
            y_tr_all[va_idx],
            layers=4,
            seed=0,
            epochs=250,
            input_size=24,
        )
        late_preds = predict_proba(model, X_late)
        audit["filters"][str(fp)] = {
            "total_kept_all": len(all_kept),
            "failure_seeds_count": len(fail_seeds),
            "failure_seeds_k5_coverage": round(seed_cov, 3),
            "failure_seeds_k5_entropy": round(seed_entropy, 3),
            "train_pool_n": len(train_pool),
            "train_pool_failures": int(y_tr_all.sum()),
            "late_stage_eval": compute_surrogate_metrics(y_late, late_preds),
        }

    (out_dir / "filter30_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    lines = [
        "# Parking 训练日志 Filter-30 vs Filter-50 审计",
        "",
        f"- `training_logs.zip` 总记录数：{len(raw)}（含 `training_progress` 记录数：{len(with_prog)}）",
        f"- 后期基准集（`progress >= 80%`）：`n={int(late_mask.sum())}`，失败数 `{int(y_late.sum())}`（失败率 `{y_late.mean():.2%}`）",
        "",
        "| Filter % | 保留样本数 (全量) | 失败种子数 | 失败种子 k=5 熵 | 后期集 ROC-AUC | 后期集 PR-AUC | Top-10% 精确率 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fp in ("0", "30", "50", "70"):
        row = audit["filters"][fp]
        ev = row["late_stage_eval"]
        lines.append(
            f"| {fp}% | {row['total_kept_all']} | {row['failure_seeds_count']} | "
            f"{row['failure_seeds_k5_entropy']:.3f} | {ev['roc_auc']:.3f} | "
            f"{ev['pr_auc']:.3f} | {ev['precision_top10pct']:.3f} |"
        )
    (out_dir / "filter30_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
