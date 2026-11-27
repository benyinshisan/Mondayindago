"""Download and run official BiGym 2.0 coding-agent policies under config injection."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from indago_lite.env import ConfigSpace

from .wrapper import ConfigurableBiGymWrapper, FailureSeverity

HF_RAW_BASE = (
    "https://huggingface.co/datasets/SWIRL-Lab/bigym2-agent-rollouts/resolve/main/policies"
)


def download_official_policy(task: str, session: str, cache_dir: Path) -> Path:
    """Fetch ``policy.py`` and ``episodes.csv`` for ``task/session`` if not cached."""
    target_dir = Path(cache_dir) / task / session
    target_dir.mkdir(parents=True, exist_ok=True)
    policy_path = target_dir / "policy.py"
    csv_path = target_dir / "episodes.csv"
    for filename, dst in (("policy.py", policy_path), ("episodes.csv", csv_path)):
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"{HF_RAW_BASE}/{task}/{session}/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())
    return policy_path


def _close_envtools(et: Any) -> None:
    for renderer in getattr(et, "_img_renderers", {}).values():
        with contextlib.suppress(Exception):
            renderer.close()
    if hasattr(et, "_img_renderers"):
        et._img_renderers.clear()
    with contextlib.suppress(Exception):
        et.close()


def _run_agent_episode(
    et: Any,
    local_env: Any,
    wrapper: ConfigurableBiGymWrapper,
    policy: Any,
    cfg: np.ndarray,
    seed: int,
    max_steps: int | None = None,
    downsample_len: int | None = 50,
    record_frames: bool = False,
    frame_stride: int = 2,
    frame_size: tuple[int, int] = (640, 480),
) -> tuple[dict[str, Any], list[np.ndarray]]:
    from bigym.loco.agent.episode import Tools

    tools = Tools(local_env)
    wrapper.prepare_external_reset(cfg)
    try:
        obs = local_env.reset(int(seed))
    finally:
        wrapper.finalize_external_reset()

    policy.reset(obs, tools)
    total, length, done = 0.0, 0, False
    t0 = time.perf_counter()
    limit = max_steps or int(obs.get("time_limit") or 10**9)
    frames: list[np.ndarray] = []
    if record_frames:
        frames.append(
            wrapper.render_frame(width=frame_size[0], height=frame_size[1], camera="external")
        )

    while not done and length < limit:
        raw = np.asarray(policy.act(obs, tools), dtype=np.float32).reshape(-1)
        obs, reward, done, _info = local_env.step(raw)
        wrapper.record_external_step()
        total += float(reward)
        length += 1
        if record_frames and length % frame_stride == 0:
            frames.append(
                wrapper.render_frame(
                    width=frame_size[0], height=frame_size[1], camera="external"
                )
            )

    rec = wrapper.episode_summary(downsample_trajectory_len=downsample_len)
    fell = bool(obs.get("fell", False) or rec["fell"])
    protocol_success = bool(total >= 0.25 and not fell)
    rec["protocol_success"] = protocol_success
    rec["succeeded"] = protocol_success
    rec["fell"] = fell
    rec["failure"] = int(not protocol_success)
    rec["reward"] = float(total)
    rec["episode_length"] = int(length)
    rec["wall_s"] = round(time.perf_counter() - t0, 3)
    if protocol_success:
        rec["severity"] = int(FailureSeverity.NONE)
        rec["failure_mode"] = "success"
    elif fell:
        rec["severity"] = int(FailureSeverity.FALL)
        rec["failure_mode"] = "fall"
    elif rec["severity"] == int(FailureSeverity.NONE):
        rec["severity"] = int(FailureSeverity.TIMEOUT)
        rec["failure_mode"] = "timeout_or_miss"
    return rec, frames


_AGENT_WORKER: dict[str, Any] = {}


def _init_agent_worker(
    task_name: str,
    policy_path: str,
    space_dict: dict[str, Any],
    max_steps: int | None,
) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")

    from bigym.loco.agent.cli import EnvToolsConfig
    from bigym.loco.agent.envtools import EnvTools, LocalEnv
    from bigym.loco.agent.episode import load_policy

    space = ConfigSpace.from_dict(space_dict)
    et = EnvTools(task_name, EnvToolsConfig())
    local_env = LocalEnv(et)
    wrapper = ConfigurableBiGymWrapper(task_name, space, loco_env=et.outer)
    policy = load_policy(Path(policy_path))
    _AGENT_WORKER.clear()
    _AGENT_WORKER.update(
        {
            "et": et,
            "local_env": local_env,
            "wrapper": wrapper,
            "policy": policy,
            "max_steps": max_steps,
        }
    )


def _run_agent_chunk(
    items: list[tuple[int, np.ndarray, int]],
) -> list[tuple[int, dict[str, Any]]]:
    et = _AGENT_WORKER["et"]
    local_env = _AGENT_WORKER["local_env"]
    wrapper: ConfigurableBiGymWrapper = _AGENT_WORKER["wrapper"]
    policy = _AGENT_WORKER["policy"]
    max_steps = _AGENT_WORKER["max_steps"]

    out: list[tuple[int, dict[str, Any]]] = []
    for idx, cfg, seed in items:
        rec, _ = _run_agent_episode(
            et, local_env, wrapper, policy, cfg, seed, max_steps=max_steps
        )
        out.append((idx, rec))
    return out


def evaluate_agent_policy_configs(
    task_name: str,
    policy_path: Path,
    config_space: ConfigSpace,
    configs: np.ndarray,
    seeds: Sequence[int] | None = None,
    n_workers: int = 6,
    max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a coding-agent ``policy.py`` on ``configs`` using spawned workers."""
    configs = np.atleast_2d(np.asarray(configs, dtype=np.float64))
    if seeds is None:
        seeds = [620000 + i for i in range(len(configs))]
    tasks = [(i, configs[i], int(seeds[i])) for i in range(len(configs))]

    if n_workers <= 1 or len(tasks) <= 2:
        _init_agent_worker(task_name, str(policy_path), config_space.to_dict(), max_steps)
        try:
            pairs = _run_agent_chunk(tasks)
        finally:
            _AGENT_WORKER["wrapper"].close()
            _close_envtools(_AGENT_WORKER["et"])
            _AGENT_WORKER.clear()
    else:
        n_proc = min(int(n_workers), len(tasks))
        chunks: list[list[tuple[int, np.ndarray, int]]] = [[] for _ in range(n_proc)]
        for k, task in enumerate(tasks):
            chunks[k % n_proc].append(task)
        ctx = mp.get_context("spawn")
        pairs = []
        with ctx.Pool(
            processes=n_proc,
            initializer=_init_agent_worker,
            initargs=(task_name, str(policy_path), config_space.to_dict(), max_steps),
        ) as pool:
            for chunk_out in pool.map(_run_agent_chunk, chunks):
                pairs.extend(chunk_out)

    pairs.sort(key=lambda item: item[0])
    return [rec for _, rec in pairs]


def rollout_agent_for_frames(
    task_name: str,
    policy_path: Path,
    config_space: ConfigSpace,
    config: np.ndarray,
    seed: int = 620000,
    frame_stride: int = 2,
    frame_size: tuple[int, int] = (640, 480),
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run one episode with external camera frame recording for side-by-side MP4s."""
    from bigym.loco.agent.cli import EnvToolsConfig
    from bigym.loco.agent.envtools import EnvTools, LocalEnv
    from bigym.loco.agent.episode import load_policy

    et = EnvTools(task_name, EnvToolsConfig())
    local_env = LocalEnv(et)
    wrapper = ConfigurableBiGymWrapper(task_name, config_space, loco_env=et.outer)
    policy = load_policy(Path(policy_path))
    try:
        return _run_agent_episode(
            et,
            local_env,
            wrapper,
            policy,
            np.asarray(config, dtype=np.float64),
            seed=seed,
            downsample_len=50,
            record_frames=True,
            frame_stride=frame_stride,
            frame_size=frame_size,
        )
    finally:
        wrapper.close()
        _close_envtools(et)
