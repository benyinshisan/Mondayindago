"""Parametric environment configuration spaces for BiGym 2.0 Unitree G1 tasks."""

from __future__ import annotations

from typing import Literal

import numpy as np

from indago_lite.env import ConfigSpace


def reach_target_dual_space(
    mode: Literal["id", "envelope"] = "envelope",
    include_robot_pose: bool = False,
) -> ConfigSpace:
    """Build the 6D (or 9D with robot base pose) configuration space for ReachTargetDualG1."""
    if mode == "id":
        low = [-0.05, -0.10, -0.10, -0.05, -0.10, -0.10]
        high = [0.05, 0.10, 0.10, 0.05, 0.10, 0.10]
    elif mode == "envelope":
        # Covers the far-low corner (x > 0.55, z < 0.95) and cross-body inner offsets.
        low = [-0.08, -0.18, -0.18, -0.08, -0.18, -0.18]
        high = [0.18, 0.18, 0.15, 0.18, 0.18, 0.15]
    else:
        raise ValueError(f"Unknown space mode: {mode!r}")

    names = ["dx_l", "dy_l", "dz_l", "dx_r", "dy_r", "dz_r"]
    if include_robot_pose:
        low.extend([-0.06, -0.08, -0.20])
        high.extend([0.06, 0.08, 0.20])
        names.extend(["dx_robot", "dy_robot", "yaw_robot"])

    return ConfigSpace(
        low=np.asarray(low, dtype=np.float64),
        high=np.asarray(high, dtype=np.float64),
        names=tuple(names),
    )


def pick_box_space(mode: Literal["id", "envelope"] = "envelope") -> ConfigSpace:
    """Build the 3D (id) or 6D (envelope) configuration space for PickBoxG1."""
    if mode == "id":
        return ConfigSpace(
            low=np.asarray([-0.03, -0.03, -np.pi], dtype=np.float64),
            high=np.asarray([0.03, 0.03, np.pi], dtype=np.float64),
            names=("dx_box", "dy_box", "rot_box"),
        )
    if mode == "envelope":
        # dx_box >= -0.04 preserves static table-top support (front edge at x=0.60) across all rotations.
        return ConfigSpace(
            low=np.asarray([-0.04, -0.14, -np.pi, -0.06, -0.08, -0.20], dtype=np.float64),
            high=np.asarray([0.14, 0.14, np.pi, 0.06, 0.08, 0.20], dtype=np.float64),
            names=("dx_box", "dy_box", "rot_box", "dx_robot", "dy_robot", "yaw_robot"),
        )
    raise ValueError(f"Unknown space mode: {mode!r}")
