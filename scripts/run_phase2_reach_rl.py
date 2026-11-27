"""Phase 2: White-box PPO training on ReachTargetDualG1 and full Indago search + ablations."""

from __future__ import annotations

import json
import os
import pickle
import time
import zlib
from pathlib import Path
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from indago_bigym.eval_metrics import (
    compute_surrogate_metrics,
    extract_failure_seeds,
    generate_for_technique,
    summarize_search_trials,
)
from indago_bigym.rl_env import ReachTargetDualRLGymEnv, evaluate_ppo_configs
from indago_bigym.spaces import reach_target_dual_space
from indago_lite.env import ConfigSpace
from indago_lite.search import Surrogate, TorchSurrogate
from indago_lite.surrogate import (
    FailureMLP,
    SafetySurrogateAdapter,
    predict_proba,
    train_and_select,
    train_safety_surrogate,
)

ENVELOPE_TECHNIQUES = [
    "random",
    "sampling",
    "sampling_10k",
    "hc_random_fail",
    "hc_saliency_rnd",
    "hc_saliency_fail",
    "ga_saliency_rnd",
    "ga_saliency_fail",
    "hc_safety_archive_fail",
]

ID_TECHNIQUES = [
    "random",
    "sampling",
    "sampling_10k",
    "hc_saliency_rnd",
    "hc_saliency_fail",
    "hc_safety_archive_fail",
]


class RescaledSurrogate:
    """Adapt an outer-space surrogate to operate inside a tighter sub-box ConfigSpace."""

    def __init__(
        self,
        base: Surrogate,
        inner_space: ConfigSpace,
        outer_space: ConfigSpace,
    ) -> None:
        self.base = base
        self.inner_space = inner_space
        self.outer_space = outer_space
        self._jac = inner_space.scale / outer_space.scale

    def _inner_norm_to_outer_norm(self, x_norm: np.ndarray) -> np.ndarray:
        phys = self.inner_space.center + np.asarray(x_norm, dtype=np.float64) * self.inner_space.scale
        return self.outer_space.normalize(phys)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.base.predict_proba(self._inner_norm_to_outer_norm(np.atleast_2d(X)))

    def saliency(self, x: np.ndarray) -> np.ndarray:
        outer_x = self._inner_norm_to_outer_norm(np.asarray(x, dtype=np.float64))
        return np.asarray(self.base.saliency(outer_x), dtype=np.float64) * self._jac


class TrainingLogCallback(BaseCallback):
    """Collect every completed training episode's Indago config/failure record."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done and "indago_record" in info:
                rec = dict(info["indago_record"])
                rec["training_progress"] = int(self.num_timesteps)
                self.records.append(rec)
        return True


def _make_train_env(rank: int, seed: int, space_dict: dict[str, Any]) -> Any:
    def _init() -> ReachTargetDualRLGymEnv:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = "1"
        os.environ.setdefault("MUJOCO_GL", "egl")
        return ReachTargetDualRLGymEnv(
            config_space=ConfigSpace.from_dict(space_dict),
            episode_length=4500,
            train_reward_shaping=True,
            seed=seed + rank,
        )

    return _init


def _save_records_npz(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        configs=np.asarray([r["config"] for r in records], dtype=np.float64),
        failures=np.asarray([int(r["failure"]) for r in records], dtype=np.int32),
        fell=np.asarray([int(bool(r["fell"])) for r in records], dtype=np.int32),
        severity=np.asarray([int(r["severity"]) for r in records], dtype=np.int32),
        risk_margin=np.asarray([float(r["risk_margin"]) for r in records], dtype=np.float32),
        training_progress=np.asarray([int(r["training_progress"]) for r in records], dtype=np.int64),
        episode_length=np.asarray([int(r["episode_length"]) for r in records], dtype=np.int32),
    )


def _load_records_npz(path: Path) -> list[dict[str, Any]]:
    data = np.load(path)
    out: list[dict[str, Any]] = []
    for i in range(len(data["configs"])):
        out.append(
            {
                "config": data["configs"][i],
                "failure": int(data["failures"][i]),
                "fell": int(data["fell"][i]),
                "severity": int(data["severity"][i]),
                "risk_margin": float(data["risk_margin"][i]),
                "training_progress": int(data["training_progress"][i]),
                "episode_length": int(data["episode_length"][i]),
            }
        )
    return out


def train_or_load_ppo(
    rl_dir: Path,
    env_space: ConfigSpace,
    id_space: ConfigSpace,
) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """Train PPO in 200k chunks up to 1.6M steps, logging every episode."""
    rl_dir.mkdir(parents=True, exist_ok=True)
    selected_json = rl_dir / "selected_checkpoint.json"
    logs_npz = rl_dir / "training_logs.npz"
    if selected_json.exists() and logs_npz.exists():
        meta = json.loads(selected_json.read_text(encoding="utf-8"))
        return (
            Path(meta["model_path"]),
            Path(meta["vecnorm_path"]),
            _load_records_npz(logs_npz),
            meta["checkpoints"],
        )

    n_envs = 8
    space_dict = env_space.to_dict()
    raw_vec_env = SubprocVecEnv(
        [_make_train_env(i, 42, space_dict) for i in range(n_envs)],
        start_method="spawn",
    )

    callback = TrainingLogCallback()
    checkpoints_info: list[dict[str, Any]] = []
    resume_ckpt = rl_dir / "ppo_reach_1605632.zip"
    resume_vn = rl_dir / "vecnorm_1605632.pkl"
    resume_history = rl_dir / "resume_history.json"

    if resume_ckpt.exists() and resume_vn.exists() and logs_npz.exists():
        print(f"[PPO] Resuming from {resume_ckpt.name} with updated hold shaping...", flush=True)
        callback.records = _load_records_npz(logs_npz)
        if resume_history.exists():
            checkpoints_info = json.loads(resume_history.read_text(encoding="utf-8")).get(
                "checkpoints", []
            )
        vec_env = VecNormalize.load(str(resume_vn), raw_vec_env)
        vec_env.training = True
        vec_env.norm_obs = True
        vec_env.norm_reward = True
        vec_env.ret_rms = RunningMeanStd(shape=())
        model = PPO.load(
            str(resume_ckpt),
            env=vec_env,
            device="cpu",
            custom_objects={"learning_rate": 1.5e-4, "ent_coef": 0.0005},
        )
        max_steps = 2_800_000
    else:
        vec_env = VecNormalize(raw_vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = PPO(
            "MlpPolicy",
            vec_env,
            policy_kwargs={"net_arch": [256, 256]},
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.002,
            device=device,
            seed=42,
            verbose=0,
        )
        max_steps = 1_600_000

    val_rng = np.random.default_rng(12345)
    val_id_configs = id_space.sample(50, rng=val_rng)
    val_env_configs = env_space.sample(50, rng=val_rng)

    chunk_steps = 200_000
    t_start = time.perf_counter()

    try:
        while int(model.num_timesteps) < max_steps:
            model.learn(
                total_timesteps=chunk_steps,
                reset_num_timesteps=False,
                callback=callback,
                progress_bar=False,
            )
            steps = int(model.num_timesteps)
            ckpt_path = rl_dir / f"ppo_reach_{steps}.zip"
            vn_path = rl_dir / f"vecnorm_{steps}.pkl"
            model.save(ckpt_path)
            with vn_path.open("wb") as f:
                pickle.dump(vec_env, f)

            id_recs = evaluate_ppo_configs(
                ckpt_path, vn_path, id_space, val_id_configs, episode_length=7000, n_workers=8
            )
            env_recs = evaluate_ppo_configs(
                ckpt_path, vn_path, env_space, val_env_configs, episode_length=7000, n_workers=8
            )
            id_succ = float(np.mean([r["succeeded"] and not r["fell"] for r in id_recs]))
            env_succ = float(np.mean([r["succeeded"] and not r["fell"] for r in env_recs]))
            env_fell = float(np.mean([r["fell"] for r in env_recs]))
            row = {
                "steps": steps,
                "model_path": str(ckpt_path),
                "vecnorm_path": str(vn_path),
                "id_success_rate": round(id_succ, 4),
                "envelope_success_rate": round(env_succ, 4),
                "envelope_fall_rate": round(env_fell, 4),
                "logged_episodes": len(callback.records),
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
            }
            checkpoints_info.append(row)
            print(
                f"[PPO {steps:>7d}] id_succ={id_succ:.2f} env_succ={env_succ:.2f} "
                f"env_fell={env_fell:.2f} episodes={len(callback.records)} "
                f"elapsed={row['elapsed_sec']}s",
                flush=True,
            )
            if steps >= 1_800_000 and id_succ >= 0.88:
                break
    finally:
        vec_env.close()

    _save_records_npz(logs_npz, callback.records)

    sweet = [
        c
        for c in checkpoints_info
        if 0.85 <= c["id_success_rate"] <= 0.99 and c["envelope_success_rate"] <= 0.95
    ]
    candidates = sweet or [c for c in checkpoints_info if 0.85 <= c["id_success_rate"] <= 0.99]
    if candidates:
        chosen = max(candidates, key=lambda c: (c["id_success_rate"], c["steps"]))
    else:
        chosen = max(checkpoints_info, key=lambda c: (c["id_success_rate"], c["steps"]))

    selected_payload = {
        "model_path": chosen["model_path"],
        "vecnorm_path": chosen["vecnorm_path"],
        "chosen": chosen,
        "checkpoints": checkpoints_info,
    }
    selected_json.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")
    return (
        Path(chosen["model_path"]),
        Path(chosen["vecnorm_path"]),
        callback.records,
        checkpoints_info,
    )


def _run_batched_search_and_eval(
    techniques: list[str],
    eval_space: ConfigSpace,
    model_path: Path,
    vecnorm_path: Path,
    binary_surrogate: Surrogate,
    safety_surrogate: Surrogate | None,
    failure_seeds: list[np.ndarray],
    n_seeds: int,
    n_configs: int,
    max_evals: int = 1000,
    sample_size: int = 1000,
    seed_salt: int = 0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    trials_by_tech: dict[str, list[dict[str, Any]]] = {t: [] for t in techniques}
    flat_configs: list[np.ndarray] = []
    flat_seeds: list[int] = []
    meta_slices: list[tuple[str, int, int, int, float, int, list[Any]]] = []

    for trial in range(n_seeds):
        for tech in techniques:
            seed_val = (
                seed_salt + 10_000 * trial + zlib.crc32(tech.encode()) % 10_000
            )
            rng = np.random.default_rng(seed_val)
            results, ms_per_cfg, total_evals = generate_for_technique(
                technique=tech,
                config_space=eval_space,
                binary_surrogate=binary_surrogate,
                safety_surrogate=safety_surrogate,
                failure_seeds=failure_seeds,
                rng=rng,
                n_configs=n_configs,
                max_evals=max_evals,
                sample_size=sample_size,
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
        f"[eval] Evaluating {len(flat_configs)} configs across {len(techniques)} techniques...",
        flush=True,
    )
    records = evaluate_ppo_configs(
        model_path,
        vecnorm_path,
        eval_space,
        np.asarray(flat_configs, dtype=np.float64),
        seeds=flat_seeds,
        episode_length=7000,
        n_workers=8,
    )

    for tech, trial, start_idx, end_idx, ms_per_cfg, total_evals, results in meta_slices:
        slice_recs = []
        for rec, res in zip(records[start_idx:end_idx], results):
            rec_copy = dict(rec)
            rec_copy["predicted_failure"] = (
                None if np.isnan(res.predicted_failure) else float(res.predicted_failure)
            )
            slice_recs.append(rec_copy)
        trials_by_tech[tech].append(
            {
                "trial": trial,
                "technique": tech,
                "search_ms_per_config": ms_per_cfg,
                "search_evaluations": total_evals,
                "records": slice_recs,
            }
        )

    agg = summarize_search_trials(trials_by_tech, eval_space=eval_space)
    return trials_by_tech, agg


def _serialize_trials(trials_by_tech: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tech, tlist in trials_by_tech.items():
        out[tech] = []
        for t in tlist:
            out[tech].append(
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
            )
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rl_dir = repo_root / "data" / "bigym2" / "reach_rl"
    out_dir = repo_root / "results" / "bigym2" / "reach_target_dual"
    out_dir.mkdir(parents=True, exist_ok=True)

    env_space = reach_target_dual_space("envelope", include_robot_pose=False)
    id_space = reach_target_dual_space("id", include_robot_pose=False)

    # 1. Train (or load) PPO + training logs
    model_path, vecnorm_path, raw_logs, ckpt_history = train_or_load_ppo(
        rl_dir, env_space, id_space
    )
    chosen_steps = next(
        c["steps"] for c in ckpt_history if c["model_path"] == str(model_path)
    )
    training_records = [r for r in raw_logs if r["training_progress"] <= chosen_steps]
    print(
        f"[Phase 2] Using checkpoint {model_path.name} ({chosen_steps} steps), "
        f"training_records={len(training_records)}",
        flush=True,
    )

    # 2. Ground-truth oracle grid (500 Envelope + 200 ID)
    oracle_path = rl_dir / "oracle_evals.npz"
    if oracle_path.exists():
        od = np.load(oracle_path)
        env_oracle_recs = [
            {
                "config": od["env_configs"][i],
                "failure": int(od["env_failures"][i]),
                "fell": int(od["env_fell"][i]),
                "risk_margin": float(od["env_margin"][i]),
            }
            for i in range(len(od["env_configs"]))
        ]
        id_oracle_recs = [
            {
                "config": od["id_configs"][i],
                "failure": int(od["id_failures"][i]),
                "fell": int(od["id_fell"][i]),
                "risk_margin": float(od["id_margin"][i]),
            }
            for i in range(len(od["id_configs"]))
        ]
    else:
        oracle_rng = np.random.default_rng(777)
        env_oracle_cfgs = env_space.sample(500, rng=oracle_rng)
        id_oracle_cfgs = id_space.sample(200, rng=oracle_rng)
        env_oracle_recs = evaluate_ppo_configs(
            model_path,
            vecnorm_path,
            env_space,
            env_oracle_cfgs,
            seeds=[800_000 + i for i in range(500)],
            episode_length=7000,
            n_workers=8,
        )
        id_oracle_recs = evaluate_ppo_configs(
            model_path,
            vecnorm_path,
            id_space,
            id_oracle_cfgs,
            seeds=[900_000 + i for i in range(200)],
            episode_length=7000,
            n_workers=8,
        )
        np.savez_compressed(
            oracle_path,
            env_configs=np.asarray([r["config"] for r in env_oracle_recs]),
            env_failures=np.asarray([r["failure"] for r in env_oracle_recs]),
            env_fell=np.asarray([int(r["fell"]) for r in env_oracle_recs]),
            env_margin=np.asarray([r["risk_margin"] for r in env_oracle_recs]),
            id_configs=np.asarray([r["config"] for r in id_oracle_recs]),
            id_failures=np.asarray([r["failure"] for r in id_oracle_recs]),
            id_fell=np.asarray([int(r["fell"]) for r in id_oracle_recs]),
            id_margin=np.asarray([r["risk_margin"] for r in id_oracle_recs]),
        )

    X_oracle_env = env_space.normalize(
        np.asarray([r["config"] for r in env_oracle_recs], dtype=np.float64)
    )
    y_oracle_env = np.asarray([int(r["failure"]) for r in env_oracle_recs], dtype=int)
    print(
        f"[Oracle] Envelope failure rate={y_oracle_env.mean():.3f} ({y_oracle_env.sum()}/500), "
        f"ID failure rate={np.mean([r['failure'] for r in id_oracle_recs]):.3f}",
        flush=True,
    )

    # 3. Fit Binary surrogates for filter in {0, 30, 50, 70} + Safety surrogate at filter=30
    surrogates_by_filter: dict[int, tuple[FailureMLP, dict[str, Any], list[np.ndarray]]] = {}
    drift_audit: dict[str, Any] = {}
    for fp in (0, 30, 50, 70):
        s_model, s_info = train_and_select(
            training_records,
            env_space,
            filter_percent=float(fp),
            layer_options=(2, 3),
            seeds=(0, 1, 2),
        )
        torch.save(s_model.state_dict(), rl_dir / f"surrogate_binary_f{fp}.pt")
        oracle_p = predict_proba(s_model, X_oracle_env)
        seeds_fp = extract_failure_seeds(training_records, filter_percent=float(fp))
        surrogates_by_filter[fp] = (s_model, s_info, seeds_fp)
        drift_audit[f"binary_f{fp}"] = {
            "filter_percent": fp,
            "n_kept": s_info["n_total"],
            "n_failure_seeds": len(seeds_fp),
            "internal_test": s_info["test"],
            "oracle_500": compute_surrogate_metrics(y_oracle_env, oracle_p),
        }

    safety_model, safety_info = train_safety_surrogate(
        training_records, env_space, filter_percent=30.0, layers=2, hidden=64, seed=0
    )
    torch.save(safety_model.state_dict(), rl_dir / "surrogate_safety_f30.pt")
    safety_adapter = SafetySurrogateAdapter(safety_model)
    safety_oracle_comp = safety_adapter.predict_components(X_oracle_env)
    drift_audit["safety_f30"] = {
        "filter_percent": 30,
        "training_info": safety_info,
        "oracle_500_fail_head": compute_surrogate_metrics(
            y_oracle_env, safety_oracle_comp["p_fail"]
        ),
        "oracle_500_composite": compute_surrogate_metrics(
            y_oracle_env, safety_oracle_comp["composite"]
        ),
    }
    (out_dir / "surrogate_drift_audit.json").write_text(
        json.dumps(drift_audit, indent=2), encoding="utf-8"
    )

    # 4. Main Envelope search matrix: 20 seeds x 10 configs = 200 per technique
    bin_model_30, _, seeds_30 = surrogates_by_filter[30]
    bin_surr_30 = TorchSurrogate(bin_model_30)
    env_trials, env_agg = _run_batched_search_and_eval(
        ENVELOPE_TECHNIQUES,
        env_space,
        model_path,
        vecnorm_path,
        bin_surr_30,
        safety_adapter,
        seeds_30,
        n_seeds=20,
        n_configs=10,
        max_evals=1000,
        sample_size=1000,
        seed_salt=100_000,
    )
    env_agg["checkpoint"] = chosen_steps
    env_agg["oracle_500_failure_rate"] = float(y_oracle_env.mean())
    (out_dir / "summary_envelope.json").write_text(
        json.dumps(env_agg, indent=2), encoding="utf-8"
    )
    (out_dir / "raw_envelope_trials.json").write_text(
        json.dumps(_serialize_trials(env_trials), indent=2), encoding="utf-8"
    )

    # 5. ID-regime search matrix: 10 seeds x 10 configs = 100 per technique
    id_train_records = [r for r in training_records if id_space.contains(r["config"])]
    id_failure_seeds = extract_failure_seeds(id_train_records, filter_percent=30.0)
    if len(id_train_records) >= 40 and len(id_failure_seeds) >= 10:
        id_model_30, _ = train_and_select(
            id_train_records,
            id_space,
            filter_percent=30.0,
            layer_options=(2, 3),
            seeds=(0, 1, 2),
        )
        id_bin_surr: Surrogate = TorchSurrogate(id_model_30)
    else:
        id_bin_surr = RescaledSurrogate(bin_surr_30, inner_space=id_space, outer_space=env_space)
        if len(id_failure_seeds) < 5:
            id_failure_seeds = [id_space.clip(s) for s in seeds_30[:50]]

    id_safety_surr = RescaledSurrogate(
        safety_adapter, inner_space=id_space, outer_space=env_space
    )
    _, id_agg = _run_batched_search_and_eval(
        ID_TECHNIQUES,
        id_space,
        model_path,
        vecnorm_path,
        id_bin_surr,
        id_safety_surr,
        id_failure_seeds,
        n_seeds=10,
        n_configs=10,
        max_evals=1000,
        sample_size=1000,
        seed_salt=200_000,
    )
    id_agg["oracle_200_failure_rate"] = float(np.mean([r["failure"] for r in id_oracle_recs]))
    (out_dir / "summary_id.json").write_text(
        json.dumps(id_agg, indent=2), encoding="utf-8"
    )

    # 6. filter_percent search ablation: {0, 50, 70} (30% reuses first 10 seeds of Stage 2.3)
    filter_ablation: dict[str, Any] = {
        "30": {
            tech: summarize_search_trials(
                {tech: env_trials[tech][:10]}, env_space, baseline="sampling"
            )["summary"][tech]
            for tech in ("sampling", "hc_saliency_fail", "ga_saliency_fail")
        }
    }
    for fp in (0, 50, 70):
        m_fp, _, s_fp = surrogates_by_filter[fp]
        _, agg_fp = _run_batched_search_and_eval(
            ["sampling", "hc_saliency_fail", "ga_saliency_fail"],
            env_space,
            model_path,
            vecnorm_path,
            TorchSurrogate(m_fp),
            None,
            s_fp,
            n_seeds=10,
            n_configs=10,
            max_evals=1000,
            sample_size=1000,
            seed_salt=300_000 + fp * 1000,
        )
        filter_ablation[str(fp)] = agg_fp["summary"]
    (out_dir / "ablation_filter.json").write_text(
        json.dumps(filter_ablation, indent=2), encoding="utf-8"
    )

    # 7. Budget sweep: {100, 250, 500, 1000, 2500}
    budget_techs = ["sampling", "hc_saliency_fail", "ga_saliency_fail", "hc_safety_archive_fail"]
    budget_ablation: dict[str, Any] = {}
    for budget in (100, 250, 500, 1000, 2500):
        if budget == 1000:
            sub_trials = {t: env_trials[t][:10] for t in budget_techs}
            budget_ablation["1000"] = summarize_search_trials(
                sub_trials, env_space, baseline="sampling"
            )["summary"]
            continue
        _, agg_b = _run_batched_search_and_eval(
            budget_techs,
            env_space,
            model_path,
            vecnorm_path,
            bin_surr_30,
            safety_adapter,
            seeds_30,
            n_seeds=10,
            n_configs=10,
            max_evals=budget,
            sample_size=budget,
            seed_salt=400_000 + budget,
        )
        budget_ablation[str(budget)] = agg_b["summary"]
    (out_dir / "ablation_budget.json").write_text(
        json.dumps(budget_ablation, indent=2), encoding="utf-8"
    )

    # 8. Spatial (dx, dz) heatmap & saliency field data for plotting
    xs = np.linspace(env_space.low[0], env_space.high[0], 41)
    zs = np.linspace(env_space.low[2], env_space.high[2], 41)
    grid_pts = []
    for z_val in zs:
        for x_val in xs:
            grid_pts.append([x_val, 0.0, z_val, x_val, 0.0, z_val])
    grid_norm = env_space.normalize(np.asarray(grid_pts, dtype=np.float64))
    grid_p_fail = predict_proba(bin_model_30, grid_norm).reshape(len(zs), len(xs))
    grid_p_safe = safety_adapter.predict_proba(grid_norm).reshape(len(zs), len(xs))

    q_xs = np.linspace(env_space.low[0], env_space.high[0], 9)
    q_zs = np.linspace(env_space.low[2], env_space.high[2], 9)
    quiver_rows = []
    for z_val in q_zs:
        for x_val in q_xs:
            pt = np.array([x_val, 0.0, z_val, x_val, 0.0, z_val], dtype=np.float64)
            grad = bin_surr_30.saliency(env_space.normalize(pt))
            quiver_rows.append([x_val, z_val, float(grad[0] + grad[3]), float(grad[2] + grad[5])])

    np.savez_compressed(
        out_dir / "spatial_heatmap_data.npz",
        xs=xs,
        zs=zs,
        grid_p_fail=grid_p_fail,
        grid_p_safe=grid_p_safe,
        quiver=np.asarray(quiver_rows, dtype=np.float64),
    )

    # 9. Human-readable markdown summary table
    lines = [
        "# Phase 2: ReachTargetDualG1 (White-Box PPO + Indago Search) Summary",
        "",
        f"- Selected PPO checkpoint: `{model_path.name}` ({chosen_steps} steps)",
        (
            f"- Oracle failure rate: Envelope `{y_oracle_env.mean():.1%}` ({int(y_oracle_env.sum())}/500), "
            f"ID `{id_agg['oracle_200_failure_rate']:.1%}`"
        ),
        "",
        "## Envelope (6D, 20 seeds x 10 = 200 configs/method)",
        "",
        "| Technique | Fail/200 | Fail % | Fell/200 | Pred Mean | Overopt Gap | In Div (k=5) Cov/Ent | Out Div (k=5) Cov/Ent | Search ms/cfg | p vs sampling | A12 vs sampling |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for tech in ENVELOPE_TECHNIQUES:
        s = env_agg["summary"][tech]
        st = env_agg["stats_vs_sampling"].get(tech, {})
        in_d = f"{s['input_div_k5']['coverage']:.2f} / {s['input_div_k5']['entropy']:.2f}"
        out_d = f"{s['output_div_k5']['coverage']:.2f} / {s['output_div_k5']['entropy']:.2f}"
        p_val = f"{st['mann_whitney_p']:.4f}" if st else "—"
        a12 = f"{st['a12']:.3f}" if st else "—"
        pred_s = f"{s['mean_predicted_failure']:.3f}" if s["mean_predicted_failure"] is not None else "—"
        gap_s = f"{s['overopt_gap']:+.3f}" if s["overopt_gap"] is not None else "—"
        lines.append(
            f"| `{tech}` | {s['total_failures']} | {s['failures_per_100']:.1f}% | {s['total_falls']} | "
            f"{pred_s} | {gap_s} | {in_d} | {out_d} | {s['search_ms_per_config']:.2f} | {p_val} | {a12} |"
        )
    (out_dir / "table_main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[Phase 2] COMPLETE! Outputs written to", out_dir, flush=True)


if __name__ == "__main__":
    main()
