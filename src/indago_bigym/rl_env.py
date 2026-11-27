"""Gymnasium RL wrapper and parallel evaluator for ReachTargetDualG1."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from bigym.const import HandSide
from gymnasium import spaces

from indago_lite.env import ConfigSpace

from .wrapper import ConfigurableBiGymWrapper, tilt_angle_from_quat


class ReachTargetDualRLGymEnv(gym.Env):
    """State-based privileged RL environment for ReachTargetDualG1 on GR00T-WBC."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        mode: str = "envelope",
        config_space: ConfigSpace | None = None,
        episode_length: int = 3000,
        train_reward_shaping: bool = True,
        upper_delta_scale_rad: float = 0.10,
        seed: int = 0,
    ) -> None:
        super().__init__()
        from .spaces import reach_target_dual_space

        self.config_space = config_space or reach_target_dual_space(
            mode=mode, include_robot_pose=False  # type: ignore[arg-type]
        )
        self.train_reward_shaping = bool(train_reward_shaping)
        self.wrapper = ConfigurableBiGymWrapper(
            "reach_target_dual",
            config_space=self.config_space,
            camera_keys=(),
            episode_length=episode_length,
            env_overrides={
                "action_representation": "upper_delta",
                "upper_delta_scale_rad": float(upper_delta_scale_rad),
            },
            seed=seed,
        )
        self._neutral_action = self.wrapper.neutral_action()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(18,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(68,), dtype=np.float32
        )
        self._last_low_dim: np.ndarray | None = None
        self._prev_d_l: float = 0.0
        self._prev_d_r: float = 0.0
        self._prev_hold_frac: float = 0.0

    def _compute_obs_and_dists(self, ts: Any) -> tuple[np.ndarray, float, float]:
        inner = self.wrapper.inner_env
        low_dim = np.asarray(ts.low_dim_obs, dtype=np.float32).reshape(-1)
        self._last_low_dim = low_dim
        t_left = np.asarray(inner.targets[0].get_position(), dtype=np.float32).reshape(3)
        t_right = np.asarray(inner.targets[1].get_position(), dtype=np.float32).reshape(3)
        h_left = np.asarray(
            inner.robot.get_hand_pos(HandSide.LEFT), dtype=np.float32
        ).reshape(3)
        h_right = np.asarray(
            inner.robot.get_hand_pos(HandSide.RIGHT), dtype=np.float32
        ).reshape(3)
        diff_l = t_left - h_left
        diff_r = t_right - h_right
        d_l = float(np.linalg.norm(diff_l))
        d_r = float(np.linalg.norm(diff_r))
        tol = float(inner.reach_tolerance)
        hold_steps = max(1.0, float(getattr(inner, "_success_hold_steps", 50)))
        hold_frac = float(getattr(inner, "_success_hold_counter", 0)) / hold_steps
        pelvis_quat = np.asarray(
            inner.data.bind(inner.robot.pelvis).xquat, dtype=np.float64
        )
        tilt = float(tilt_angle_from_quat(pelvis_quat))
        extra = np.array(
            [
                d_l,
                d_r,
                float(d_l <= tol),
                float(d_r <= tol),
                hold_frac,
                tilt,
            ],
            dtype=np.float32,
        )
        obs = np.concatenate([low_dim, t_left, t_right, diff_l, diff_r, extra]).astype(
            np.float32
        )
        return obs, d_l, d_r

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        config = None if options is None else options.get("config")
        ts, info = self.wrapper.reset(seed=seed, config=config)
        obs, d_l, d_r = self._compute_obs_and_dists(ts)
        self._prev_d_l = d_l
        self._prev_d_r = d_r
        self._prev_hold_frac = 0.0
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(18), -1.0, 1.0)
        full_action = self._neutral_action.copy()
        full_action[0] = float(np.clip(0.30 * act[0], -1.0, 1.0))
        full_action[1] = float(np.clip(0.30 * act[1], -1.0, 1.0))
        full_action[2] = float(np.clip(act[2], -1.0, 1.0))
        full_action[3] = float(np.clip(0.30 * act[3], -1.0, 1.0))
        full_action[4:18] = act[4:18]

        ts = self.wrapper.step(full_action)
        obs, d_l, d_r = self._compute_obs_and_dists(ts)
        loco = self.wrapper.loco_env
        succeeded = bool(loco.episode_succeeded())
        fell = bool(loco.episode_fell() or not self.wrapper.inner_env.is_healthy)
        terminated = bool(succeeded or fell)
        truncated = bool(ts.last() and not terminated)

        if self.train_reward_shaping:
            pot_l = self._prev_d_l - d_l
            pot_r = self._prev_d_r - d_r
            tol = float(self.wrapper.inner_env.reach_tolerance)
            hold_frac = float(obs[66])
            hold_delta = hold_frac - self._prev_hold_frac
            center_bonus = 0.03 * (
                max(0.0, 1.0 - d_l / tol) + max(0.0, 1.0 - d_r / tol)
            )
            near_both = float(d_l <= 0.06 and d_r <= 0.06)
            still_pen = 0.02 * near_both * float(np.sum(np.square(act[:4])))
            reward = (
                -0.02
                + 3.0 * (pot_l + pot_r)
                + 2.5 * hold_delta
                + center_bonus
                - still_pen
                - 0.002 * float(np.sum(np.square(act[4:])))
            )
            if succeeded:
                reward += 35.0
            if fell:
                reward -= 5.0
            self._prev_hold_frac = hold_frac
        else:
            reward = float(ts.reward or 0.0)

        self._prev_d_l = d_l
        self._prev_d_r = d_r

        info: dict[str, Any] = {}
        if terminated or truncated:
            rec = self.wrapper.episode_summary(downsample_trajectory_len=50)
            info["indago_record"] = rec
            info["is_success"] = bool(rec["succeeded"] and not rec["fell"])
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        self.wrapper.close()


_WORKER_STATE: dict[str, Any] = {}


def _init_ppo_eval_worker(
    model_path: str,
    obs_mean: np.ndarray | None,
    obs_var: np.ndarray | None,
    clip_obs: float,
    epsilon: float,
    space_dict: dict[str, Any],
    episode_length: int,
) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")

    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    space = ConfigSpace.from_dict(space_dict)
    env = ReachTargetDualRLGymEnv(
        config_space=space,
        episode_length=episode_length,
        train_reward_shaping=False,
        seed=0,
    )
    model = PPO.load(model_path, device="cpu")
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "env": env,
            "model": model,
            "obs_mean": obs_mean,
            "obs_var": obs_var,
            "clip_obs": float(clip_obs),
            "epsilon": float(epsilon),
        }
    )


def _run_ppo_eval_chunk(
    items: list[tuple[int, np.ndarray, int]],
) -> list[tuple[int, dict[str, Any]]]:
    env: ReachTargetDualRLGymEnv = _WORKER_STATE["env"]
    model = _WORKER_STATE["model"]
    obs_mean = _WORKER_STATE["obs_mean"]
    obs_var = _WORKER_STATE["obs_var"]
    clip_obs = _WORKER_STATE["clip_obs"]
    epsilon = _WORKER_STATE["epsilon"]

    out: list[tuple[int, dict[str, Any]]] = []
    for idx, cfg, seed in items:
        obs, _ = env.reset(seed=int(seed), options={"config": cfg})
        done = False
        info: dict[str, Any] = {}
        while not done:
            if obs_mean is not None and obs_var is not None:
                norm_obs = np.clip(
                    (obs - obs_mean) / np.sqrt(obs_var + epsilon),
                    -clip_obs,
                    clip_obs,
                ).astype(np.float32)
            else:
                norm_obs = obs
            action, _ = model.predict(norm_obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
        rec = info.get("indago_record")
        if rec is None:
            rec = env.wrapper.episode_summary(downsample_trajectory_len=50)
        out.append((idx, rec))
    return out


def extract_vecnorm_stats(
    vecnorm_path: Path | None,
) -> tuple[np.ndarray | None, np.ndarray | None, float, float]:
    """Load observation normalization statistics from a saved ``VecNormalize`` pickle."""
    if vecnorm_path is None or not Path(vecnorm_path).exists():
        return None, None, 10.0, 1e-8
    import pickle

    with Path(vecnorm_path).open("rb") as f:
        vn = pickle.load(f)
    return (
        np.asarray(vn.obs_rms.mean, dtype=np.float32),
        np.asarray(vn.obs_rms.var, dtype=np.float32),
        float(vn.clip_obs),
        float(vn.epsilon),
    )


def evaluate_ppo_configs(
    model_path: Path,
    vecnorm_path: Path | None,
    config_space: ConfigSpace,
    configs: np.ndarray,
    seeds: Sequence[int] | None = None,
    episode_length: int = 7000,
    n_workers: int = 8,
) -> list[dict[str, Any]]:
    """Evaluate a frozen PPO policy on ``configs`` using spawned MuJoCo workers."""
    configs = np.atleast_2d(np.asarray(configs, dtype=np.float64))
    if seeds is None:
        seeds = [620000 + i for i in range(len(configs))]
    obs_mean, obs_var, clip_obs, epsilon = extract_vecnorm_stats(vecnorm_path)

    tasks = [(i, configs[i], int(seeds[i])) for i in range(len(configs))]
    if n_workers <= 1 or len(tasks) <= 2:
        _init_ppo_eval_worker(
            str(model_path),
            obs_mean,
            obs_var,
            clip_obs,
            epsilon,
            config_space.to_dict(),
            episode_length,
        )
        try:
            pairs = _run_ppo_eval_chunk(tasks)
        finally:
            _WORKER_STATE["env"].close()
            _WORKER_STATE.clear()
    else:
        n_proc = min(int(n_workers), len(tasks))
        chunks: list[list[tuple[int, np.ndarray, int]]] = [[] for _ in range(n_proc)]
        for k, task in enumerate(tasks):
            chunks[k % n_proc].append(task)
        ctx = mp.get_context("spawn")
        pairs = []
        with ctx.Pool(
            processes=n_proc,
            initializer=_init_ppo_eval_worker,
            initargs=(
                str(model_path),
                obs_mean,
                obs_var,
                clip_obs,
                epsilon,
                config_space.to_dict(),
                episode_length,
            ),
        ) as pool:
            for chunk_out in pool.map(_run_ppo_eval_chunk, chunks):
                pairs.extend(chunk_out)

    pairs.sort(key=lambda item: item[0])
    return [rec for _, rec in pairs]
