"""Integration tests for ConfigurableBiGymWrapper on BiGym 2.0 Unitree G1."""

from __future__ import annotations

import numpy as np

from indago_bigym import (
    ConfigurableBiGymWrapper,
    FailureSeverity,
    ReachTargetDualRLGymEnv,
    pick_box_space,
    reach_target_dual_space,
)


def test_reach_target_dual_wrapper_injects_config_before_warmup():
    space = reach_target_dual_space("envelope", include_robot_pose=False)
    assert space.dim == 6
    wrapper = ConfigurableBiGymWrapper(
        "reach_target_dual",
        config_space=space,
        camera_keys=(),
        episode_length=100,
    )
    try:
        cfg = np.array([0.14, -0.10, -0.14, 0.12, 0.08, 0.10], dtype=np.float64)
        ts, info = wrapper.reset(seed=0, config=cfg)
        assert info["spawn_clear"] is True
        assert np.all(np.isfinite(ts.low_dim_obs))

        left_target = wrapper.inner_env.targets[0]
        right_target = wrapper.inner_env.targets[1]
        expected_left = left_target.config.reset_position + cfg[0:3]
        expected_right = right_target.config.reset_position + cfg[3:6]
        assert np.linalg.norm(left_target.get_position() - expected_left) < 1e-5
        assert np.linalg.norm(right_target.get_position() - expected_right) < 1e-5

        neutral = wrapper.neutral_action()
        for _ in range(5):
            ts = wrapper.step(neutral)
            assert np.all(np.isfinite(ts.low_dim_obs))

        summary = wrapper.episode_summary()
        assert summary["whole_body_trajectory"].shape == (6, 15)
        assert summary["severity"] in {int(FailureSeverity.NONE), int(FailureSeverity.TIMEOUT), int(FailureSeverity.FALL)}
    finally:
        wrapper.close()


def test_pick_box_space_dimensions():
    id_space = pick_box_space("id")
    env_space = pick_box_space("envelope")
    assert id_space.dim == 3
    assert env_space.dim == 6
    assert env_space.low[0] >= -0.05


def test_reach_target_dual_rl_gym_env_shapes():
    env = ReachTargetDualRLGymEnv(mode="envelope", episode_length=100, seed=0)
    try:
        assert env.action_space.shape == (18,)
        assert env.observation_space.shape == (68,)
        obs, info = env.reset(seed=0)
        assert obs.shape == (68,)
        assert np.all(np.isfinite(obs))
        assert info["spawn_clear"] is True
        for _ in range(3):
            obs, reward, terminated, truncated, _ = env.step(np.zeros(18, dtype=np.float32))
            assert obs.shape == (68,)
            assert np.isfinite(reward)
            assert not terminated and not truncated
    finally:
        env.close()
