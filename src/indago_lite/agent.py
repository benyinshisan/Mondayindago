"""Training and checkpoint-evaluation utilities for the CartPole agent."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from .env import ConfigSpace, ConfigurableCartPole, evaluate_configs


@dataclass
class AgentArtifacts:
    model_path: Path
    checkpoint_paths: list[Path] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "checkpoint_paths": [str(p) for p in self.checkpoint_paths],
            "metadata": self.metadata,
        }


def train_agent(
    train_space: ConfigSpace,
    out_dir: Path,
    total_timesteps: int = 50_000,
    checkpoint_freq: int = 2_500,
    seed: int = 0,
    max_steps: int = 200,
    device: str = "cpu",
) -> AgentArtifacts:
    """Train a PPO agent and save periodic checkpoints.

    The checkpoints are used to reconstruct the *training progress* signal: weak
    intermediate policies fail on configurations that the final policy may handle,
    which is precisely the supervision Indago exploits.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    env = ConfigurableCartPole(config_space=train_space, max_steps=max_steps)
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        n_epochs=10,
        verbose=0,
        device=device,
    )
    callback = CheckpointCallback(
        save_freq=max(checkpoint_freq, 1),
        save_path=str(checkpoint_dir),
        name_prefix="ckpt",
        save_replay_buffer=False,
        save_vecnormalize=False,
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    model_path = out_dir / "final_model"
    model.save(model_path)
    env.close()

    checkpoints = sorted(
        checkpoint_dir.glob("ckpt_*_steps.zip"),
        key=lambda p: int(re.search(r"ckpt_(\d+)_steps", p.stem).group(1)),  # type: ignore[union-attr]
    )
    metadata = {
        "algo": "PPO",
        "total_timesteps": total_timesteps,
        "checkpoint_freq": checkpoint_freq,
        "seed": seed,
        "max_steps": max_steps,
        "train_space": train_space.to_dict(),
    }
    (out_dir / "agent_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return AgentArtifacts(model_path=model_path, checkpoint_paths=checkpoints, metadata=metadata)


def load_model(path: Path) -> PPO:
    return PPO.load(str(path), device="cpu")


def collect_progress_dataset(
    checkpoints: list[Path],
    final_model_path: Path,
    eval_space: ConfigSpace,
    n_configs_per_checkpoint: int = 120,
    n_final_configs: int = 600,
    seed: int = 1,
    max_steps: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate intermediate and final policies on configurations from ``eval_space``.

    Returns
    -------
    progress_records:
        One record per (checkpoint, configuration), with ``training_progress`` in [0, 1].
    final_records:
        One record per configuration for the final policy (the agent under test).
    """
    rng = np.random.default_rng(seed)
    env = ConfigurableCartPole(config_space=eval_space, max_steps=max_steps)
    progress: list[dict[str, Any]] = []

    # Checkpoints are named ckpt_<steps>.zip; the step count gives training progress.
    for path in checkpoints:
        steps = int(re.search(r"ckpt_(\d+)_steps", path.stem).group(1))  # type: ignore[union-attr]
        model = load_model(path)
        configs = eval_space.sample(n_configs_per_checkpoint, rng=rng)
        for rec in evaluate_configs(model, configs, env):
            rec.update({"training_progress": steps, "checkpoint": path.name})
            progress.append(rec)

    final_model = load_model(final_model_path)
    final_configs = eval_space.sample(n_final_configs, rng=rng)
    final_records = evaluate_configs(final_model, final_configs, env)
    env.close()
    return progress, final_records


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float]:
    failures = np.asarray([r["failure"] for r in records], dtype=float)
    lengths = np.asarray([r["episode_length"] for r in records], dtype=float)
    return {
        "n": len(records),
        "failures": int(failures.sum()),
        "failure_rate": float(failures.mean()) if len(failures) else 0.0,
        "mean_length": float(lengths.mean()) if len(lengths) else 0.0,
    }
