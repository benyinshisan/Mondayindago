"""A small, configurable CartPole environment.

The environment follows the standard CartPole dynamics (Gymnasium, MIT licence) but
exposes the initial state as an explicit *environment configuration*.  This is the
object the surrogate model learns to map to failure / non-failure, exactly as in
Indago (Biagiola & Tonella, TOSEM 2024).

The failure criterion is deliberately strict: an episode is successful only if it
survives ``max_steps`` steps.  A pole angle beyond 12 degrees or a cart position
beyond +/-2.4 terminates the episode with a failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CONFIG_NAMES = ("x", "x_dot", "theta", "theta_dot")


@dataclass(frozen=True)
class ConfigSpace:
    """Axis-aligned box of valid environment configurations."""

    low: np.ndarray
    high: np.ndarray
    names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        low = np.asarray(self.low, dtype=np.float64)
        high = np.asarray(self.high, dtype=np.float64)
        if low.ndim != 1 or low.shape != high.shape or len(low) < 1:
            raise ValueError(
                f"ConfigSpace bounds must be non-empty 1D arrays of matching shape, "
                f"got {low.shape} and {high.shape}"
            )
        if np.any(low >= high):
            raise ValueError(f"Invalid bounds: low={low}, high={high}")
        if self.names is not None:
            names = tuple(str(name) for name in self.names)
            if len(names) != len(low):
                raise ValueError(f"Expected {len(low)} config names, got {len(names)}")
            object.__setattr__(self, "names", names)
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    @property
    def dim(self) -> int:
        return int(self.low.shape[0])

    def sample(self, n: int = 1, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return rng.uniform(self.low, self.high, size=(n, self.dim))

    def clip(self, config: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(config, dtype=np.float64), self.low, self.high)

    def contains(self, config: np.ndarray) -> bool:
        config = np.asarray(config)
        return bool(np.all(config >= self.low) and np.all(config <= self.high))

    @property
    def center(self) -> np.ndarray:
        return (self.low + self.high) / 2.0

    @property
    def scale(self) -> np.ndarray:
        return (self.high - self.low) / 2.0

    def normalize(self, config: np.ndarray) -> np.ndarray:
        return (np.asarray(config) - self.center) / self.scale

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"low": self.low.tolist(), "high": self.high.tolist()}
        if self.names is not None:
            payload["names"] = list(self.names)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfigSpace:
        names = tuple(data["names"]) if "names" in data and data["names"] is not None else None
        return cls(
            low=np.asarray(data["low"], dtype=np.float64),
            high=np.asarray(data["high"], dtype=np.float64),
            names=names,
        )


class ConfigurableCartPole(gym.Env):
    """CartPole whose initial state is supplied by the caller.

    Parameters
    ----------
    config_space:
        Distribution used when no explicit configuration is passed to ``reset``.
    max_steps:
        Episode horizon. Reaching it is a success; terminating earlier is a failure.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        config_space: ConfigSpace,
        max_steps: int = 200,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if config_space.dim != 4:
            raise ValueError("CartPole configurations must have four components")
        self.config_space = config_space
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5  # half the pole length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold_radians = 12 * 2 * np.pi / 360
        self.x_threshold = 2.4

        high = np.array(
            [self.x_threshold * 2, np.finfo(np.float32).max, self.theta_threshold_radians * 2, np.finfo(np.float32).max],
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.state: np.ndarray | None = None
        self.steps = 0
        self.trajectory: list[np.ndarray] = []
        self.current_config: np.ndarray | None = None
        self._viewer = None

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        config = None if options is None else options.get("config")
        if config is None:
            config = self.config_space.sample(1, rng=self.np_random)[0]
        config = np.asarray(config, dtype=np.float64)
        if config.shape != (4,):
            raise ValueError(f"Expected a 4-dimensional configuration, got {config.shape}")

        self.current_config = config.copy()
        self.state = config.copy()
        self.steps = 0
        self.trajectory = [self.state.copy()]
        return self._observation(), {"config": self.current_config.copy()}

    # ------------------------------------------------------------------- step
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("Call reset() before step()")

        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        costheta = float(np.cos(theta))
        sintheta = float(np.sin(theta))

        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float64)
        self.steps += 1
        self.trajectory.append(self.state.copy())

        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        truncated = self.steps >= self.max_steps
        success = truncated and not terminated
        reward = 1.0 if not terminated else 0.0

        info = {
            "config": self.current_config.copy() if self.current_config is not None else None,
            "is_success": success,
            "episode_length": self.steps,
            "trajectory": np.asarray(self.trajectory),
        }
        return self._observation(), reward, terminated, truncated, info

    # --------------------------------------------------------------- helpers
    def _observation(self) -> np.ndarray:
        assert self.state is not None
        return self.state.astype(np.float32)

    def render(self) -> np.ndarray | None:  # pragma: no cover - optional visualisation
        return None

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def evaluate_configs(
    model: Any,
    configs: np.ndarray,
    env: ConfigurableCartPole,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Execute a policy on every configuration and return episode records."""
    records: list[dict[str, Any]] = []
    for config in configs:
        obs, info = env.reset(options={"config": config})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        records.append(
            {
                "config": np.asarray(config, dtype=np.float64),
                "failure": int(not info["is_success"]),
                "episode_length": int(info["episode_length"]),
                "trajectory": np.asarray(info["trajectory"], dtype=np.float64),
            }
        )
    return records
