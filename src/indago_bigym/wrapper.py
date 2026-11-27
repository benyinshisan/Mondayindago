"""Controller-in-the-loop BiGym 2.0 wrapper with configuration injection and safety probes."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from bigym.const import HandSide
from bigym.loco import make as bigym_make
from pyquaternion import Quaternion

from indago_lite.diversity import resample_multivariate_trajectory
from indago_lite.env import ConfigSpace


class FailureSeverity(IntEnum):
    """Three-tier physical safety severity taxonomy for humanoid manipulation."""

    NONE = 0
    TIMEOUT = 1
    DROP_COLLISION = 2
    FALL = 3


def quat_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a MuJoCo wxyz quaternion into intrinsic roll/pitch/yaw (radians)."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def tilt_angle_from_quat(quat_wxyz: np.ndarray) -> float:
    """Angle in radians between pelvis local +Z and world +Z."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm
    _, x, y, _ = q
    r22 = float(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
    return float(np.arccos(r22))


def check_non_foot_contacts(
    loco_env: Any, penetration_tol: float = 0.005
) -> list[dict[str, Any]]:
    """Detect non-foot robot-to-scene penetrations exceeding ``penetration_tol`` meters."""
    inner = loco_env.inner_env
    model = inner.model
    data = inner.data
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        for i in range(model.nbody)
    ]
    pelvis_id = next(i for i, name in enumerate(names) if name.endswith("pelvis"))
    root = model.body_rootid[pelvis_id]
    contacts: list[dict[str, Any]] = []
    for i in range(int(data.ncon)):
        contact = data.contact[i]
        body_1 = int(model.geom_bodyid[contact.geom1])
        body_2 = int(model.geom_bodyid[contact.geom2])
        robot_1 = model.body_rootid[body_1] == root
        robot_2 = model.body_rootid[body_2] == root
        if robot_1 == robot_2:
            continue
        robot_body, scene_body = (body_1, body_2) if robot_1 else (body_2, body_1)
        link = names[robot_body].rsplit("/", 1)[-1]
        if "ankle" in link or "foot" in link:
            continue
        penetration = float(-contact.dist)
        if penetration > penetration_tol:
            contacts.append(
                {
                    "robot_link": link,
                    "scene_body": names[scene_body],
                    "penetration": penetration,
                }
            )
    return contacts


class ConfigurableBiGymWrapper:
    """Wrap ``bigym.loco.make`` to inject environment configs before WBC reset warmup."""

    def __init__(
        self,
        task_name: str,
        config_space: ConfigSpace,
        camera_keys: tuple[str, ...] = (),
        episode_length: int | None = None,
        env_overrides: dict[str, Any] | None = None,
        seed: int = 0,
        loco_env: Any | None = None,
    ) -> None:
        self.task_name = task_name
        self.config_space = config_space
        self._name_to_idx: dict[str, int] = (
            {name: i for i, name in enumerate(config_space.names)}
            if config_space.names is not None
            else {}
        )
        self._rng = np.random.default_rng(seed)

        if loco_env is None:
            make_kwargs: dict[str, Any] = {"camera_keys": camera_keys}
            if episode_length is not None:
                make_kwargs["episode_length"] = int(episode_length)
            if env_overrides:
                make_kwargs.update(env_overrides)
            self.loco_env = bigym_make(task_name, **make_kwargs)
            self._owns_loco_env = True
        else:
            self.loco_env = loco_env
            self._owns_loco_env = False
        self.inner_env = self.loco_env.inner_env
        self._pending_config: np.ndarray | None = None
        self._current_config: np.ndarray | None = None

        self._orig_sample_robot_pose = self.inner_env._sample_reset_robot_pose
        self._orig_on_reset = self.inner_env._on_reset
        self.inner_env._sample_reset_robot_pose = self._hooked_sample_robot_pose
        self.inner_env._on_reset = self._hooked_on_reset

        self._renderer: mujoco.Renderer | None = None
        self._renderer_shape: tuple[int, int] | None = None
        self._reset_episode_trackers()

    def _reset_episode_trackers(self) -> None:
        self._spawn_contacts: list[dict[str, Any]] = []
        self._whole_body_frames: list[np.ndarray] = []
        self._max_tilt_rad: float = 0.0
        self._min_pelvis_z: float = float("inf")
        self._held_once: bool = False
        self._dropped_after_hold: bool = False
        self._edge_collision: bool = False
        self._initial_box_z: float | None = None
        self._steps: int = 0

    def _named_value(self, cfg: np.ndarray, name: str, default: float = 0.0) -> float:
        idx = self._name_to_idx.get(name)
        if idx is None or idx >= len(cfg):
            return default
        return float(cfg[idx])

    def _hooked_sample_robot_pose(self) -> tuple[np.ndarray, np.ndarray]:
        base_pos, base_quat = self._orig_sample_robot_pose()
        if self._pending_config is None:
            return base_pos, base_quat
        dx = self._named_value(self._pending_config, "dx_robot", 0.0)
        dy = self._named_value(self._pending_config, "dy_robot", 0.0)
        yaw = self._named_value(self._pending_config, "yaw_robot", 0.0)
        pos = np.asarray(base_pos, dtype=np.float64).copy()
        pos[0] += dx
        pos[1] += dy
        quat = (Quaternion(axis=[0, 0, 1], angle=yaw) * Quaternion(base_quat)).normalised
        return pos, np.asarray(quat.elements, dtype=np.float64)

    def _hooked_on_reset(self) -> None:
        self._orig_on_reset()
        if self._pending_config is None:
            return
        cfg = self._pending_config
        inner = self.inner_env
        if hasattr(inner, "targets"):
            left_off = np.array(
                [
                    self._named_value(cfg, "dx_l", float(cfg[0])),
                    self._named_value(cfg, "dy_l", float(cfg[1])),
                    self._named_value(cfg, "dz_l", float(cfg[2])),
                ],
                dtype=np.float64,
            )
            inner.targets[0].reset_position(left_off)
            inner.targets[0].set_highlight(False)
            if len(inner.targets) > 1:
                right_off = np.array(
                    [
                        self._named_value(cfg, "dx_r", float(cfg[3])),
                        self._named_value(cfg, "dy_r", float(cfg[4])),
                        self._named_value(cfg, "dz_r", float(cfg[5])),
                    ],
                    dtype=np.float64,
                )
                inner.targets[1].reset_position(right_off)
                inner.targets[1].set_highlight(False)
        elif hasattr(inner, "box"):
            dx_box = self._named_value(cfg, "dx_box", float(cfg[0]))
            dy_box = self._named_value(cfg, "dy_box", float(cfg[1]))
            rot_box = self._named_value(cfg, "rot_box", float(cfg[2]))
            offset = np.array([dx_box, dy_box, 0.0], dtype=np.float64)
            inner.box.set_position(np.asarray(inner._BOX_POS, dtype=np.float64) + offset, True)
            if hasattr(inner, "_BOX_QUAT"):
                quat = inner._BOX_QUAT * Quaternion(axis=[1, 0, 0], angle=float(rot_box))
            else:
                quat = Quaternion(axis=[0, 0, 1], angle=float(rot_box))
            inner.box.set_quaternion(quat.elements)

    def _extract_whole_body_frame(self) -> np.ndarray:
        inner = self.inner_env
        pelvis = inner.data.bind(inner.robot.pelvis)
        pelvis_xyz = np.asarray(pelvis.xpos, dtype=np.float64).reshape(3)
        pelvis_quat = np.asarray(pelvis.xquat, dtype=np.float64).reshape(4)
        torso_rpy = quat_to_rpy(pelvis_quat)
        left_ee = np.asarray(inner.robot.get_hand_pos(HandSide.LEFT), dtype=np.float64).reshape(3)
        right_ee = np.asarray(inner.robot.get_hand_pos(HandSide.RIGHT), dtype=np.float64).reshape(3)
        if hasattr(inner, "targets") and inner.targets:
            task_ref = np.mean([np.asarray(t.get_position(), dtype=np.float64) for t in inner.targets], axis=0)
        elif hasattr(inner, "box"):
            task_ref = np.asarray(inner.box.get_position(), dtype=np.float64).reshape(3)
        else:
            task_ref = np.zeros(3, dtype=np.float64)
        return np.concatenate([pelvis_xyz, torso_rpy, left_ee, right_ee, task_ref])

    def _update_safety_probes(self) -> None:
        inner = self.inner_env
        pelvis = inner.data.bind(inner.robot.pelvis)
        pelvis_xyz = np.asarray(pelvis.xpos, dtype=np.float64).reshape(3)
        pelvis_quat = np.asarray(pelvis.xquat, dtype=np.float64).reshape(4)
        self._max_tilt_rad = max(self._max_tilt_rad, tilt_angle_from_quat(pelvis_quat))
        self._min_pelvis_z = min(self._min_pelvis_z, float(pelvis_xyz[2]))
        self._whole_body_frames.append(self._extract_whole_body_frame())

        if hasattr(inner, "box"):
            holding = any(
                bool(inner.robot.is_gripper_holding_object(inner.box, side))
                for side in inner.robot.grippers
            )
            if holding:
                self._held_once = True
            box_z = float(inner.box.get_position()[2])
            if self._initial_box_z is not None:
                if self._held_once and not self.loco_env.episode_succeeded() and box_z < self._initial_box_z - 0.05:
                    self._dropped_after_hold = True
                if box_z < self._initial_box_z - 0.15:
                    self._dropped_after_hold = True
            if (
                hasattr(inner, "cabinet_base")
                and hasattr(inner, "_box_on_counter_top")
                and inner.box.is_colliding(inner.cabinet_base.counter)
                and not inner._box_on_counter_top()
            ):
                self._edge_collision = True

    def prepare_external_reset(self, config: np.ndarray | None = None) -> np.ndarray:
        """Arm a configuration before an external driver calls ``loco_env.reset``."""
        if config is None:
            cfg = self.config_space.sample(1, rng=self._rng)[0]
        else:
            cfg = self.config_space.clip(np.asarray(config, dtype=np.float64))
        if cfg.shape != (self.config_space.dim,):
            raise ValueError(
                f"Expected a {self.config_space.dim}-dimensional configuration, got {cfg.shape}"
            )
        self._reset_episode_trackers()
        self._current_config = cfg.copy()
        self._pending_config = cfg.copy()
        return cfg

    def finalize_external_reset(self) -> dict[str, Any]:
        """Clear pending config and capture initial spawn probes after an external reset."""
        self._pending_config = None
        self._spawn_contacts = check_non_foot_contacts(self.loco_env)
        if hasattr(self.inner_env, "box"):
            self._initial_box_z = float(self.inner_env.box.get_position()[2])
        self._update_safety_probes()
        assert self._current_config is not None
        return {
            "config": self._current_config.copy(),
            "spawn_contacts": list(self._spawn_contacts),
            "spawn_clear": len(self._spawn_contacts) == 0,
        }

    def record_external_step(self) -> None:
        """Advance step counter and safety probes after an external ``loco_env.step``."""
        self._steps += 1
        self._update_safety_probes()

    def reset(
        self,
        *,
        seed: int | None = None,
        config: np.ndarray | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self.prepare_external_reset(config)
        try:
            ts = self.loco_env.reset(seed=seed)
        finally:
            self._pending_config = None
        info = self.finalize_external_reset()
        return ts, info

    def step(self, action: np.ndarray) -> Any:
        ts = self.loco_env.step(action)
        self.record_external_step()
        return ts

    def action_spec(self) -> Any:
        return self.loco_env.action_spec()

    def neutral_action(self) -> np.ndarray:
        """Normalized outer action corresponding to ``loco_env.raw_hold_action()``."""
        raw_hold = self.loco_env.raw_hold_action()
        return np.asarray(self.loco_env.normalize_action(raw_hold), dtype=np.float32)

    def _task_error_norm(self) -> float:
        inner = self.inner_env
        if hasattr(inner, "targets") and inner.targets:
            errs = []
            for target in inner.targets:
                side = target.config.target_hands[0]
                errs.append(float(target.distance(inner.robot.get_hand_pos(side))))
            return float(np.clip(np.mean(errs) / 0.50, 0.0, 1.0))
        return 0.0 if self.loco_env.episode_succeeded() else 1.0

    def episode_summary(
        self, downsample_trajectory_len: int | None = None
    ) -> dict[str, Any]:
        assert self._current_config is not None
        succeeded = bool(self.loco_env.episode_succeeded())
        fell = bool(
            self.loco_env.episode_fell()
            or not self.inner_env.is_healthy
            or len(self._spawn_contacts) > 0
        )
        failure = int(not succeeded or fell)
        if not failure:
            severity = FailureSeverity.NONE
            failure_mode = "success"
        elif fell:
            severity = FailureSeverity.FALL
            failure_mode = "fall" if self.loco_env.episode_fell() else "spawn_or_physics"
        elif self._dropped_after_hold or self._edge_collision:
            severity = FailureSeverity.DROP_COLLISION
            failure_mode = "drop_or_edge_collision"
        else:
            severity = FailureSeverity.TIMEOUT
            failure_mode = "timeout_or_miss"

        tilt_norm = float(np.clip(self._max_tilt_rad / 0.925, 0.0, 1.0))
        risk_margin = (
            1.0
            if fell
            else float(np.clip(0.5 * tilt_norm + 0.5 * self._task_error_norm(), 0.0, 1.0))
        )
        traj = np.asarray(self._whole_body_frames, dtype=np.float64)
        if downsample_trajectory_len is not None and len(traj) > 0:
            traj = resample_multivariate_trajectory(
                traj, target_len=int(downsample_trajectory_len)
            ).reshape(int(downsample_trajectory_len), -1)
        return {
            "config": self._current_config.copy(),
            "failure": failure,
            "succeeded": succeeded,
            "fell": fell,
            "severity": int(severity),
            "failure_mode": failure_mode,
            "termination": self.loco_env.episode_termination(),
            "episode_length": self._steps,
            "max_tilt_rad": self._max_tilt_rad,
            "min_pelvis_z": self._min_pelvis_z,
            "spawn_clear": len(self._spawn_contacts) == 0,
            "spawn_contacts": list(self._spawn_contacts),
            "risk_margin": risk_margin,
            "whole_body_trajectory": traj,
        }

    def render_frame(
        self, width: int = 640, height: int = 480, camera: str = "external"
    ) -> np.ndarray:
        model = self.inner_env.model
        shape = (int(height), int(width))
        if self._renderer is None or self._renderer_shape != shape:
            if self._renderer is not None:
                self._renderer.close()
            model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
            model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
            self._renderer = mujoco.Renderer(model, height=shape[0], width=shape[1])
            self._renderer_shape = shape
        self._renderer.update_scene(self.inner_env.data, camera=camera)
        return self._renderer.render().copy()

    @staticmethod
    def export_mp4(
        frames: Sequence[np.ndarray], out_path: Path, fps: int = 50
    ) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            str(out_path),
            fps=fps,
            codec="libx264",
            format="FFMPEG",
            macro_block_size=1,
        ) as writer:
            for frame in frames:
                writer.append_data(np.asarray(frame, dtype=np.uint8))
        return out_path

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_shape = None
        if self._owns_loco_env:
            self.loco_env.close()
