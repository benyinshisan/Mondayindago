import numpy as np

from indago_lite.env import ConfigSpace, ConfigurableCartPole, evaluate_configs


class DummyModel:
    def predict(self, obs, deterministic=True):
        return np.array(1 if obs[2] > 0 else 0), None


def test_config_space_roundtrip():
    space = ConfigSpace(low=[-1, -1, -0.1, -1], high=[1, 1, 0.1, 1])
    x = np.array([0.5, -0.5, 0.05, 0.2])
    normalized = space.normalize(x)
    assert normalized.shape == (4,)
    assert np.allclose(space.clip(x), x)
    assert space.contains(x)
    assert space.to_dict()["low"] == [-1.0, -1.0, -0.1, -1.0]


def test_env_reset_with_explicit_config():
    space = ConfigSpace(low=[-0.5, -0.5, -0.1, -0.5], high=[0.5, 0.5, 0.1, 0.5])
    env = ConfigurableCartPole(space, max_steps=20)
    config = np.array([0.1, 0.0, 0.05, 0.0])
    obs, info = env.reset(options={"config": config})
    assert np.allclose(obs, config.astype(np.float32))
    assert np.allclose(info["config"], config)
    for _ in range(20):
        obs, _reward, terminated, truncated, info = env.step(1)
        if terminated or truncated:
            break
    assert truncated or terminated
    assert "is_success" in info


def test_env_failure_when_pole_falls():
    space = ConfigSpace(low=[-0.5, -0.5, -0.1, -0.5], high=[0.5, 0.5, 0.1, 0.5])
    env = ConfigurableCartPole(space, max_steps=200)
    # Start close to the 12-degree limit and push further out.
    env.reset(options={"config": np.array([0.0, 0.0, 0.2, 0.5])})
    terminated = False
    info = {}
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(1)
        if terminated or truncated:
            break
    assert terminated
    assert info["is_success"] is False


def test_evaluate_configs_shapes():
    space = ConfigSpace(low=[-0.2, -0.2, -0.05, -0.2], high=[0.2, 0.2, 0.05, 0.2])
    env = ConfigurableCartPole(space, max_steps=20)
    configs = space.sample(5, rng=np.random.default_rng(0))
    records = evaluate_configs(DummyModel(), configs, env)
    assert len(records) == 5
    assert all(r["trajectory"].shape[1] == 4 for r in records)
    assert all("failure" in r for r in records)
