"""BiGym 2.0 adaptation layer for Indago surrogate-guided safety testing."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


def _ensure_bigym_on_path() -> None:
    if importlib.util.find_spec("bigym") is not None:
        return
    env_path = os.environ.get("BIGYM2_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "external" / "BiGym2")
    for cand in candidates:
        if (cand / "bigym").is_dir():
            resolved = str(cand.resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            return


_ensure_bigym_on_path()

from .agent_eval import (
    download_official_policy,
    evaluate_agent_policy_configs,
    rollout_agent_for_frames,
)
from .rl_env import ReachTargetDualRLGymEnv, evaluate_ppo_configs
from .spaces import pick_box_space, reach_target_dual_space
from .wrapper import (
    ConfigurableBiGymWrapper,
    FailureSeverity,
    check_non_foot_contacts,
)

__all__ = [
    "ConfigurableBiGymWrapper",
    "FailureSeverity",
    "ReachTargetDualRLGymEnv",
    "check_non_foot_contacts",
    "download_official_policy",
    "evaluate_agent_policy_configs",
    "evaluate_ppo_configs",
    "pick_box_space",
    "reach_target_dual_space",
    "rollout_agent_for_frames",
]
