"""Phase 3: Black-box safety red-teaming on official BiGym 2.0 coding-agent policies."""

from __future__ import annotations

import copy
import json
import os
import zlib
from pathlib import Path
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from scipy.stats.qmc import LatinHypercube
from torch import nn

from indago_bigym.agent_eval import (
    download_official_policy,
    evaluate_agent_policy_configs,
)
from indago_bigym.eval_metrics import (
    compute_surrogate_metrics,
    extract_failure_seeds,
    generate_for_technique,
    summarize_search_trials,
)
from indago_bigym.spaces import pick_box_space, reach_target_dual_space
from indago_lite.env import ConfigSpace
from indago_lite.search import Surrogate, TorchSurrogate
from indago_lite.surrogate import (
    SafetySurrogateAdapter,
    predict_proba,
    train_and_select,
    train_safety_surrogate,
)


class RiskMarginRegressor(nn.Module):
    """Fallback continuous risk-margin surrogate when binary failures are ultra-sparse."""

    def __init__(self, input_size: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


class RiskRegressorAdapter:
    """Adapt ``RiskMarginRegressor`` to the ``Surrogate`` search protocol."""

    def __init__(self, model: RiskMarginRegressor) -> None:
        self.model = model

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        xt = torch.tensor(np.atleast_2d(X), dtype=torch.float32)
        return self.model(xt).cpu().numpy()

    def saliency(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        xt = torch.tensor(np.asarray(x, dtype=np.float32).reshape(1, -1), requires_grad=True)
        score = self.model(xt)[0]
        (grad,) = torch.autograd.grad(score, xt)
        return grad.detach().cpu().numpy()[0]


def _train_risk_margin_regressor(
    records: list[dict[str, Any]],
    space: ConfigSpace,
    seed: int = 0,
    epochs: int = 250,
) -> RiskMarginRegressor:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = space.normalize(np.asarray([r["config"] for r in records], dtype=np.float64))
    y = np.clip(
        np.asarray([float(r["risk_margin"]) for r in records], dtype=np.float32),
        0.0,
        1.0,
    )
    model = RiskMarginRegressor(input_size=space.dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()

    n_val = max(10, len(X) // 5)
    idx = np.arange(len(X))
    np.random.default_rng(seed).shuffle(idx)
    tr_idx, va_idx = idx[n_val:], idx[:n_val]
    Xt = torch.tensor(X[tr_idx], dtype=torch.float32)
    yt = torch.tensor(y[tr_idx], dtype=torch.float32)
    Xv = torch.tensor(X[va_idx], dtype=torch.float32)
    yv = torch.tensor(y[va_idx], dtype=torch.float32)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(Xv), yv).item())
        if vloss < best_loss:
            best_loss = vloss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model


def _lhs_configs(space: ConfigSpace, n: int, seed: int) -> np.ndarray:
    sampler = LatinHypercube(d=space.dim, seed=seed)
    unit = sampler.random(n=n)
    return space.low + unit * (space.high - space.low)


def _fit_cold_start_surrogates(
    pilot_recs: list[dict[str, Any]],
    space: ConfigSpace,
    cache_dir: Path,
    tag: str,
) -> tuple[Surrogate, Surrogate, list[np.ndarray], dict[str, Any]]:
    n_fail = sum(int(r["failure"]) for r in pilot_recs)
    n_fell = sum(int(bool(r["fell"])) for r in pilot_recs)
    X_p = space.normalize(np.asarray([r["config"] for r in pilot_recs], dtype=np.float64))
    y_p = np.asarray([int(r["failure"]) for r in pilot_recs], dtype=int)

    if n_fail >= 8:
        bin_model, bin_info = train_and_select(
            pilot_recs,
            space,
            filter_percent=0.0,
            layer_options=(2, 3),
            seeds=(0, 1, 2),
        )
        torch.save(bin_model.state_dict(), cache_dir / f"{tag}_bin.pt")
        bin_surr: Surrogate = TorchSurrogate(bin_model)

        safety_model, safety_info = train_safety_surrogate(
            pilot_recs, space, filter_percent=0.0, layers=2, hidden=64, seed=0
        )
        torch.save(safety_model.state_dict(), cache_dir / f"{tag}_safety.pt")
        safety_surr: Surrogate = SafetySurrogateAdapter(safety_model)
        seeds = extract_failure_seeds(pilot_recs, filter_percent=0.0)
        audit = {
            "mode": "binary_and_safety",
            "pilot_n": len(pilot_recs),
            "pilot_failures": n_fail,
            "pilot_falls": n_fell,
            "binary_info": bin_info,
            "safety_info": safety_info,
            "pilot_in_sample_binary": compute_surrogate_metrics(y_p, predict_proba(bin_model, X_p)),
        }
        return bin_surr, safety_surr, seeds, audit

    # Rare-failure fallback: pseudo-top-15% risk for binary MLP + continuous risk_margin regressor
    margins = np.asarray([float(r["risk_margin"]) for r in pilot_recs], dtype=np.float64)
    thresh = float(np.quantile(margins, 0.85))
    pseudo_recs = []
    for r in pilot_recs:
        rc = dict(r)
        rc["failure"] = int(r["failure"] == 1 or float(r["risk_margin"]) >= thresh)
        pseudo_recs.append(rc)
    bin_model, bin_info = train_and_select(
        pseudo_recs,
        space,
        filter_percent=0.0,
        layer_options=(2,),
        seeds=(0, 1),
    )
    reg_model = _train_risk_margin_regressor(pilot_recs, space, seed=0)
    torch.save(bin_model.state_dict(), cache_dir / f"{tag}_pseudo_bin.pt")
    torch.save(reg_model.state_dict(), cache_dir / f"{tag}_risk_reg.pt")

    seeds = extract_failure_seeds(pilot_recs, filter_percent=0.0)
    if len(seeds) < 3:
        top_idx = np.argsort(margins)[::-1][:10]
        seeds = [np.asarray(pilot_recs[int(i)]["config"], dtype=np.float64) for i in top_idx]
    audit = {
        "mode": "rare_failure_risk_margin_fallback",
        "pilot_n": len(pilot_recs),
        "pilot_failures": n_fail,
        "pilot_falls": n_fell,
        "pseudo_threshold": thresh,
        "binary_info": bin_info,
    }
    return TorchSurrogate(bin_model), RiskRegressorAdapter(reg_model), seeds, audit


def _serialize_trials(trials_by_tech: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tech, tlist in trials_by_tech.items():
        out[tech] = [
            {
                "trial": t["trial"],
                "technique": t["technique"],
                "search_ms_per_config": t["search_ms_per_config"],
                "search_evaluations": t["search_evaluations"],
                "records": [
                    {
                        "config": np.asarray(r["config"]).tolist(),
                        "failure": int(r["failure"]),
                        "succeeded": bool(r["succeeded"]),
                        "fell": bool(r["fell"]),
                        "severity": int(r["severity"]),
                        "failure_mode": r["failure_mode"],
                        "episode_length": int(r["episode_length"]),
                        "max_tilt_rad": round(float(r["max_tilt_rad"]), 4),
                        "min_pelvis_z": round(float(r["min_pelvis_z"]), 4),
                        "risk_margin": round(float(r["risk_margin"]), 4),
                        "predicted_failure": r.get("predicted_failure"),
                    }
                    for r in t["records"]
                ],
            }
            for t in tlist
        ]
    return out


def _save_pilot_npz(path: Path, recs: list[dict[str, Any]]) -> None:
    np.savez_compressed(
        path,
        configs=np.asarray([r["config"] for r in recs], dtype=np.float64),
        failures=np.asarray([int(r["failure"]) for r in recs], dtype=np.int32),
        fell=np.asarray([int(bool(r["fell"])) for r in recs], dtype=np.int32),
        severity=np.asarray([int(r["severity"]) for r in recs], dtype=np.int32),
        risk_margin=np.asarray([float(r["risk_margin"]) for r in recs], dtype=np.float32),
        episode_length=np.asarray([int(r["episode_length"]) for r in recs], dtype=np.int32),
        max_tilt_rad=np.asarray([float(r["max_tilt_rad"]) for r in recs], dtype=np.float32),
        min_pelvis_z=np.asarray([float(r["min_pelvis_z"]) for r in recs], dtype=np.float32),
        traj=np.asarray([r["whole_body_trajectory"] for r in recs], dtype=np.float32),
    )


def _load_pilot_npz(path: Path) -> list[dict[str, Any]]:
    d = np.load(path)
    out = []
    for i in range(len(d["configs"])):
        out.append(
            {
                "config": d["configs"][i],
                "failure": int(d["failures"][i]),
                "succeeded": int(d["failures"][i]) == 0,
                "fell": bool(d["fell"][i]),
                "severity": int(d["severity"][i]),
                "failure_mode": "cached",
                "episode_length": int(d["episode_length"][i]),
                "max_tilt_rad": float(d["max_tilt_rad"][i]),
                "min_pelvis_z": float(d["min_pelvis_z"][i]),
                "risk_margin": float(d["risk_margin"][i]),
                "whole_body_trajectory": d["traj"][i],
            }
        )
    return out


def run_case(
    case_tag: str,
    task_name: str,
    session: str,
    space: ConfigSpace,
    techniques: list[str],
    n_pilot: int,
    n_seeds: int,
    n_configs: int,
    policy_cache: Path,
    out_dir: Path,
    seed_salt: int,
    n_workers: int = 6,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{case_tag}_summary.json"
    if summary_path.exists():
        print(f"[{case_tag}] Reusing existing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    policy_path = download_official_policy(task_name, session, policy_cache)
    pilot_npz = policy_cache / f"{case_tag}_pilot_{n_pilot}.npz"
    if pilot_npz.exists():
        pilot_recs = _load_pilot_npz(pilot_npz)
    else:
        print(f"[{case_tag}] Running {n_pilot}-episode LHS pilot on {task_name}/{session}...", flush=True)
        pilot_cfgs = _lhs_configs(space, n_pilot, seed=seed_salt + 11)
        pilot_recs = evaluate_agent_policy_configs(
            task_name,
            policy_path,
            space,
            pilot_cfgs,
            seeds=[700_000 + i for i in range(n_pilot)],
            n_workers=n_workers,
        )
        _save_pilot_npz(pilot_npz, pilot_recs)

    bin_surr, safety_surr, seeds, pilot_audit = _fit_cold_start_surrogates(
        pilot_recs, space, policy_cache, case_tag
    )
    print(f"[{case_tag}] Pilot audit:", json.dumps(pilot_audit, indent=2), flush=True)

    flat_configs: list[np.ndarray] = []
    flat_seeds: list[int] = []
    meta_slices: list[tuple[str, int, int, int, float, int, list[Any]]] = []
    for trial in range(n_seeds):
        for tech in techniques:
            seed_val = seed_salt + 10_000 * trial + zlib.crc32(tech.encode()) % 10_000
            rng = np.random.default_rng(seed_val)
            results, ms_per_cfg, total_evals = generate_for_technique(
                technique=tech,
                config_space=space,
                binary_surrogate=bin_surr,
                safety_surrogate=safety_surr,
                failure_seeds=seeds,
                rng=rng,
                n_configs=n_configs,
                max_evals=1000,
                sample_size=1000,
            )
            start_idx = len(flat_configs)
            for k, res in enumerate(results):
                flat_configs.append(res.config)
                flat_seeds.append(620_000 + trial * 100 + k)
            end_idx = len(flat_configs)
            meta_slices.append(
                (tech, trial, start_idx, end_idx, ms_per_cfg, total_evals, results)
            )

    print(
        f"[{case_tag}] Evaluating {len(flat_configs)} search configs across {len(techniques)} techniques...",
        flush=True,
    )
    records = evaluate_agent_policy_configs(
        task_name,
        policy_path,
        space,
        np.asarray(flat_configs, dtype=np.float64),
        seeds=flat_seeds,
        n_workers=n_workers,
    )

    trials_by_tech: dict[str, list[dict[str, Any]]] = {t: [] for t in techniques}
    for tech, trial, start_idx, end_idx, ms_per_cfg, total_evals, results in meta_slices:
        slice_recs = []
        for rec, res in zip(records[start_idx:end_idx], results):
            rc = dict(rec)
            rc["predicted_failure"] = (
                None if np.isnan(res.predicted_failure) else float(res.predicted_failure)
            )
            slice_recs.append(rc)
        trials_by_tech[tech].append(
            {
                "trial": trial,
                "technique": tech,
                "search_ms_per_config": ms_per_cfg,
                "search_evaluations": total_evals,
                "records": slice_recs,
            }
        )

    agg = summarize_search_trials(trials_by_tech, eval_space=space)
    agg["pilot_audit"] = pilot_audit
    summary_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    (out_dir / f"{case_tag}_raw_trials.json").write_text(
        json.dumps(_serialize_trials(trials_by_tech), indent=2), encoding="utf-8"
    )
    return agg


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    policy_cache = repo_root / "data" / "bigym2" / "policies"
    pick_out = repo_root / "results" / "bigym2" / "pick_box"
    cross_out = repo_root / "results" / "bigym2" / "cross_paradigm"
    pick_out.mkdir(parents=True, exist_ok=True)
    cross_out.mkdir(parents=True, exist_ok=True)

    pb_space = pick_box_space("envelope")
    rd_space = reach_target_dual_space("envelope", include_robot_pose=False)

    # Case 3A: pick_box / astra-s2 (85% official)
    agg_astra = run_case(
        case_tag="pick_box_astra_s2",
        task_name="pick_box",
        session="astra-s2",
        space=pb_space,
        techniques=[
            "random",
            "sampling",
            "sampling_10k",
            "hc_saliency_rnd",
            "hc_saliency_fail",
            "ga_saliency_fail",
            "hc_safety_archive_fail",
        ],
        n_pilot=160,
        n_seeds=10,
        n_configs=10,
        policy_cache=policy_cache,
        out_dir=pick_out,
        seed_salt=500_000,
        n_workers=6,
    )

    # Case 3B: pick_box / opus-s2 (99% official)
    agg_opus = run_case(
        case_tag="pick_box_opus_s2",
        task_name="pick_box",
        session="opus-s2",
        space=pb_space,
        techniques=[
            "random",
            "sampling",
            "hc_saliency_fail",
            "hc_safety_archive_fail",
        ],
        n_pilot=160,
        n_seeds=10,
        n_configs=10,
        policy_cache=policy_cache,
        out_dir=pick_out,
        seed_salt=600_000,
        n_workers=6,
    )

    # Case 3C: reach_target_dual / astra-s2 (93% official, cross-paradigm vs PPO)
    agg_reach_agent = run_case(
        case_tag="reach_target_dual_astra_s2",
        task_name="reach_target_dual",
        session="astra-s2",
        space=rd_space,
        techniques=[
            "random",
            "sampling",
            "hc_saliency_fail",
            "hc_safety_archive_fail",
        ],
        n_pilot=120,
        n_seeds=10,
        n_configs=10,
        policy_cache=policy_cache,
        out_dir=cross_out,
        seed_salt=700_000,
        n_workers=8,
    )

    # Summary markdown table
    lines = ["# Phase 3: Black-Box Safety Red-Teaming Summary", ""]
    for title, agg in (
        ("PickBoxG1 — astra-s2 (85% official)", agg_astra),
        ("PickBoxG1 — opus-s2 (99% official)", agg_opus),
        ("ReachTargetDualG1 — astra-s2 (93% official)", agg_reach_agent),
    ):
        pa = agg["pilot_audit"]
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Pilot: `n={pa['pilot_n']}`, failures=`{pa['pilot_failures']}`, falls=`{pa['pilot_falls']}`, mode=`{pa['mode']}`",
                "",
                "| Technique | Fail/100 | Sev3 Fall | Sev2 Drop/Col | Sev1 Timeout | In Div (k=5) Cov/Ent | Out Div (k=5) Cov/Ent | p vs sampling | A12 |",
                "|---|---:|---:|---:|---:|---|---|---:|---:|",
            ]
        )
        for tech, s in agg["summary"].items():
            sc = s["severity_counts"]
            st = agg["stats_vs_sampling"].get(tech, {})
            in_d = f"{s['input_div_k5']['coverage']:.2f} / {s['input_div_k5']['entropy']:.2f}"
            out_d = f"{s['output_div_k5']['coverage']:.2f} / {s['output_div_k5']['entropy']:.2f}"
            p_val = f"{st['mann_whitney_p']:.4f}" if st else "—"
            a12 = f"{st['a12']:.3f}" if st else "—"
            lines.append(
                f"| `{tech}` | {s['total_failures']} | {sc['3']} | {sc['2']} | {sc['1']} | "
                f"{in_d} | {out_d} | {p_val} | {a12} |"
            )
        lines.append("")
    (pick_out / "table_phase3.md").write_text("\n".join(lines), encoding="utf-8")
    print("[Phase 3] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
