"""End-to-end experiment orchestration for the CartPole Indago-lite study."""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agent import (
    AgentArtifacts,
    collect_progress_dataset,
    load_model,
    summarize_records,
    train_agent,
)
from .diversity import diversity_for_groups, trajectory_representation
from .env import ConfigSpace, ConfigurableCartPole, evaluate_configs
from .search import TorchSurrogate, make_generator
from .surrogate import train_and_select

TECHNIQUES = [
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


def _technique_parts(technique: str) -> tuple[str, str]:
    """Return (base technique, seed mode) from a matrix label."""
    if technique == "random":
        return "random", "none"
    if technique == "sampling":
        return "sampling", "none"
    base, seed_mode = technique.rsplit("_", 1)
    return base, seed_mode


def _generator_technique(technique: str) -> str:
    base, _ = _technique_parts(technique)
    return base


def _seed_mode(technique: str) -> str:
    return _technique_parts(technique)[1]


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _config_space(data: dict[str, Any]) -> ConfigSpace:
    return ConfigSpace(low=np.asarray(data["low"], dtype=float), high=np.asarray(data["high"], dtype=float))


def prepare_agent_and_surrogate(
    cfg: dict[str, Any], out_dir: Path, force: bool = False
) -> tuple[AgentArtifacts, Any, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train (or reuse) the agent, progress dataset and surrogate classifier."""
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    agent_dir = cache / "agent"
    artifacts_path = agent_dir / "artifacts.json"
    dataset_path = cache / "datasets.npz"
    surrogate_path = cache / "surrogate.pt"
    surrogate_meta_path = cache / "surrogate.json"

    train_space = _config_space(cfg["spaces"]["train"])
    eval_space = _config_space(cfg["spaces"]["eval"])
    max_steps = int(cfg["env"]["max_steps"])

    if force or not (agent_dir / "final_model.zip").exists():
        artifacts = train_agent(
            train_space=train_space,
            out_dir=agent_dir,
            total_timesteps=int(cfg["agent"]["total_timesteps"]),
            checkpoint_freq=int(cfg["agent"]["checkpoint_freq"]),
            seed=int(cfg["agent"]["seed"]),
            max_steps=max_steps,
            device=cfg["agent"].get("device", "cpu"),
        )
        artifacts_path.write_text(json.dumps(artifacts.to_dict(), indent=2), encoding="utf-8")
    else:
        data = json.loads(artifacts_path.read_text(encoding="utf-8"))
        artifacts = AgentArtifacts(
            model_path=Path(data["model_path"]),
            checkpoint_paths=[Path(p) for p in data["checkpoint_paths"]],
            metadata=data["metadata"],
        )

    if force or not dataset_path.exists():
        progress, final = collect_progress_dataset(
            checkpoints=artifacts.checkpoint_paths,
            final_model_path=artifacts.model_path,
            eval_space=eval_space,
            n_configs_per_checkpoint=int(cfg["dataset"]["n_configs_per_checkpoint"]),
            n_final_configs=int(cfg["dataset"]["n_final_configs"]),
            seed=int(cfg["dataset"]["seed"]),
            max_steps=max_steps,
        )
        np.savez_compressed(
            dataset_path,
            progress_configs=np.asarray([r["config"] for r in progress]),
            progress_failures=np.asarray([r["failure"] for r in progress]),
            progress_steps=np.asarray([r["training_progress"] for r in progress]),
            final_configs=np.asarray([r["config"] for r in final]),
            final_failures=np.asarray([r["failure"] for r in final]),
            final_lengths=np.asarray([r["episode_length"] for r in final]),
        )
        (cache / "progress_summary.json").write_text(json.dumps(summarize_records(progress), indent=2))
        (cache / "final_summary.json").write_text(json.dumps(summarize_records(final), indent=2))
    else:
        data = np.load(dataset_path)
        progress = [
            {"config": c, "failure": int(f), "training_progress": int(s)}
            for c, f, s in zip(data["progress_configs"], data["progress_failures"], data["progress_steps"])
        ]
        final = [
            {"config": c, "failure": int(f), "episode_length": int(length)}
            for c, f, length in zip(data["final_configs"], data["final_failures"], data["final_lengths"])
        ]

    if force or not (surrogate_path.exists() and surrogate_meta_path.exists()):
        model, info = train_and_select(
            records=progress,
            config_space=eval_space,
            filter_percent=float(cfg["surrogate"]["filter_percent"]),
            layer_options=cfg["surrogate"]["layers"],
            seeds=cfg["surrogate"]["seeds"],
        )
        import torch

        torch.save(model.state_dict(), surrogate_path)
        # Store architecture so the model can be reconstructed on load.
        info["layers"] = int(info["layers"])
        surrogate_meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    else:
        from .surrogate import FailureMLP

        info = json.loads(surrogate_meta_path.read_text(encoding="utf-8"))
        model = FailureMLP(
            input_size=int(info.get("input_size", eval_space.dim)),
            layers=int(info["layers"]),
        )
        import torch

        model.load_state_dict(torch.load(surrogate_path, map_location="cpu"))
        model.eval()

    return artifacts, model, info, progress, final


def _failure_seeds(records: list[dict[str, Any]], filter_percent: float) -> list[np.ndarray]:
    progresses = np.asarray([r["training_progress"] for r in records], dtype=float)
    threshold = np.quantile(progresses, filter_percent / 100.0)
    seeds = [np.asarray(r["config"], dtype=float) for r in records if r["failure"] == 1 and r["training_progress"] > threshold]
    return seeds


def run_search_matrix(
    cfg: dict[str, Any],
    out_dir: Path,
    artifacts: AgentArtifacts,
    surrogate_model: Any,
    progress_records: list[dict[str, Any]],
    force: bool = False,
) -> dict[str, Any]:
    raw_path = out_dir / "raw" / "trials.json"
    if raw_path.exists() and not force:
        return json.loads(raw_path.read_text(encoding="utf-8"))

    eval_space = _config_space(cfg["spaces"]["eval"])
    max_steps = int(cfg["env"]["max_steps"])
    n_configs = int(cfg["search"]["n_configs"])
    n_trials = int(cfg["search"]["n_trials"])
    max_evals = int(cfg["search"]["max_evals"])
    sample_size = int(cfg["search"]["sample_size"])
    filter_percent = float(cfg["surrogate"]["filter_percent"])
    seed_configs = _failure_seeds(progress_records, filter_percent)

    surrogate = TorchSurrogate(surrogate_model)
    final_model = load_model(artifacts.model_path)
    env = ConfigurableCartPole(config_space=eval_space, max_steps=max_steps)

    trials: list[dict[str, Any]] = []
    started = time.time()
    for trial in range(n_trials):
        for technique in TECHNIQUES:
            rng = np.random.default_rng(10_000 * trial + zlib.crc32(technique.encode()) % 10_000)
            base = _generator_technique(technique)
            mode = _seed_mode(technique)
            generator = make_generator(
                technique=base,
                config_space=eval_space,
                surrogate=surrogate if base != "random" else None,
                seed_configs=seed_configs if mode == "fail" else None,
                rng=rng,
                max_evals=max_evals,
                sample_size=sample_size,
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
                    "mean_episode_length": float(np.mean([r["episode_length"] for r in records])),
                    "mean_predicted_failure": float(
                        np.nanmean([r["predicted_failure"] for r in records])
                    ),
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
            print(
                f"[trial {trial + 1}/{n_trials}] {technique:20s} "
                f"failures={failures:3d}/{len(records)} "
                f"elapsed={time.time() - started:6.1f}s",
                flush=True,
            )
    env.close()

    raw = {
        "config": cfg,
        "agent_metadata": artifacts.metadata,
        "seed_configs": len(seed_configs),
        "trials": trials,
    }
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return raw


def aggregate_results(raw: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    trials = raw["trials"]
    eval_space = _config_space(raw["config"]["spaces"]["eval"])
    n_trials = len({t["trial"] for t in trials})
    techniques = sorted({t["technique"] for t in trials}, key=TECHNIQUES.index)
    summary: dict[str, Any] = {}

    for technique in techniques:
        rows = [t for t in trials if t["technique"] == technique]
        failures = np.asarray([r["failures"] for r in rows], dtype=float)
        rates = np.asarray([r["failure_rate"] for r in rows], dtype=float)
        lengths = np.asarray([r["mean_episode_length"] for r in rows], dtype=float)
        evals = np.asarray([r["search_evaluations"] for r in rows], dtype=float)
        summary[technique] = {
            "failure_mean": float(failures.mean()),
            "failure_std": float(failures.std(ddof=1)) if len(failures) > 1 else 0.0,
            "failure_rate_mean": float(rates.mean()),
            "failure_rate_std": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0,
            "mean_episode_length": float(lengths.mean()),
            "search_evaluations_mean": float(evals.mean()),
            "n_trials": n_trials,
            "n_configs": int(rows[0]["n"]),
        }

    # Diversity is computed per trial over all techniques, then averaged.
    input_metrics: dict[str, list[dict[str, float]]] = {t: [] for t in techniques}
    output_metrics: dict[str, list[dict[str, float]]] = {t: [] for t in techniques}
    rng = np.random.default_rng(7)

    # Use one common trajectory width so that all techniques are embedded in the
    # same vector space before clustering.
    global_width = max(
        (
            len(r["trajectory"])
            for t in trials
            for r in t["records"]
            if r["failure"] == 1
        ),
        default=0,
    )

    for trial in range(n_trials):
        rows = [t for t in trials if t["trial"] == trial]
        input_groups: dict[str, np.ndarray] = {}
        output_groups: dict[str, np.ndarray] = {}
        for row in rows:
            failures = [r for r in row["records"] if r["failure"] == 1]
            if not failures:
                input_groups[row["technique"]] = np.empty((0, eval_space.dim))
                output_groups[row["technique"]] = np.empty((0, global_width * 2))
                continue
            configs = np.asarray([r["config"] for r in failures], dtype=float)
            input_groups[row["technique"]] = eval_space.normalize(configs)
            output_groups[row["technique"]] = trajectory_representation(
                failures, use_angle=True, width=global_width
            )

        input_div = diversity_for_groups(input_groups, rng=rng)
        output_div = diversity_for_groups(output_groups, rng=rng)
        for technique in techniques:
            input_metrics[technique].append(asdict(input_div[technique]))
            output_metrics[technique].append(asdict(output_div[technique]))

    for technique in techniques:
        for key, metrics in (("input", input_metrics), ("output", output_metrics)):
            summary[technique][f"{key}_coverage"] = float(np.mean([m["coverage"] for m in metrics[technique]]))
            summary[technique][f"{key}_entropy"] = float(np.mean([m["entropy"] for m in metrics[technique]]))
            summary[technique][f"{key}_k"] = float(np.mean([m["k"] for m in metrics[technique]]))

    # Paired comparison against the sampling baseline (descriptive for the course).
    for technique in techniques:
        rows = [t for t in trials if t["technique"] == technique]
        for baseline in ("random", "sampling"):
            base_rows = [t for t in trials if t["technique"] == baseline]
            diffs = [r["failures"] - b["failures"] for r, b in zip(rows, base_rows)]
            summary[technique][f"vs_{baseline}_mean_diff"] = float(np.mean(diffs))

    result = {"summary": summary, "n_trials": n_trials, "n_configs": int(trials[0]["n"])}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    table = pd.DataFrame(summary).T
    table.index.name = "technique"
    table.to_csv(out_dir / "summary.csv")
    return result


def run_all(cfg_path: Path, out_dir: Path, force: bool = False) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts, surrogate_model, surrogate_info, progress, final = prepare_agent_and_surrogate(
        cfg, out_dir, force=force
    )
    raw = run_search_matrix(cfg, out_dir, artifacts, surrogate_model, progress, force=force)
    result = aggregate_results(raw, out_dir)
    result["surrogate"] = surrogate_info
    result["agent"] = summarize_records(final)
    result["progress"] = summarize_records(progress)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
