"""``ruxla.VecEnv`` as a Gymnasium vector environment (Gymnasium 1.x).

Example::

    from ruxla.gymnasium import VectorEnv

    envs = VectorEnv("CartPole-v1", num_envs=256)
    obs, info = envs.reset(seed=0)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())

The environments reset automatically in the same step (Gymnasium's
``AutoresetMode.SAME_STEP``): where an episode ends, ``obs`` is the first
observation of the next episode, ``info["final_obs"]`` (an object array) holds
the last observation of the episode that ended, and ``info["_final_obs"]``
marks the environments that ended. Seeds follow ruxla (environment ``i``
starts from ``fold_in(key(seed), i)``), not Gymnasium's ``seed + i``.
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode
from numpy.typing import ArrayLike, NDArray

from ._vec_env import VecEnv as _VecEnv


def _single_observation_space(name: str, shape: tuple[int, ...]) -> spaces.Box:
    """The observation space of one environment, as the original defines it
    (unbounded for the environments imported from JAX)."""
    f32 = np.float32
    if name == "CartPole-v1":
        theta = 12 * 2 * np.pi / 360
        high = np.array([2.4 * 2, np.finfo(f32).max, theta * 2, np.finfo(f32).max], f32)
        return spaces.Box(-high, high, shape, f32)
    if name == "Acrobot-v1":
        high = np.array([1.0, 1.0, 1.0, 1.0, 4 * np.pi, 9 * np.pi], f32)
        return spaces.Box(-high, high, shape, f32)
    if name == "Pendulum-v1":
        high = np.array([1.0, 1.0, 8.0], f32)
        return spaces.Box(-high, high, shape, f32)
    if name in ("Breakout-MinAtar", "tic_tac_toe"):
        return spaces.Box(0.0, 1.0, shape, f32)
    return spaces.Box(-np.inf, np.inf, shape, f32)


class VectorEnv(gymnasium.vector.VectorEnv):
    """``num_envs`` native environments stepped in parallel (see
    ``ruxla.VecEnv``), with Gymnasium's vector API.

    Args:
        name: one of ``ruxla.VecEnv``'s environments, such as ``"CartPole-v1"``.
        num_envs: the number of environments.
        seed: the seed used until ``reset`` gets one.
        num_threads: the number of threads that step the environments;
            defaults to the number of available cores.
    """

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, name: str, num_envs: int, seed: int = 0, num_threads: int | None = None) -> None:
        self.envs = _VecEnv(name, num_envs, seed, num_threads)
        self.num_envs = num_envs
        self.single_observation_space = _single_observation_space(self.envs.name, self.envs.obs_shape)
        kind = self.envs.action_space
        if kind[0] == "box":
            _, low, high, shape = kind
            self.single_action_space = spaces.Box(
                np.asarray(low, np.float32).reshape(shape),
                np.asarray(high, np.float32).reshape(shape),
                dtype=np.float32,
            )
        elif kind[0] == "multi_discrete":
            self.single_action_space = spaces.MultiDiscrete(np.asarray(kind[1]))
        else:
            self.single_action_space = spaces.Discrete(self.envs.num_actions)
        self.observation_space = gymnasium.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gymnasium.vector.utils.batch_space(self.single_action_space, num_envs)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Starts new episodes in every environment (see ``ruxla.VecEnv.reset``).

        ``seed`` must be an integer or ``None``; ``options`` is ignored.
        """
        if seed is not None and not isinstance(seed, (int, np.integer)):
            raise TypeError("ruxla's VectorEnv takes one integer seed for all environments")
        return self.envs.reset(None if seed is None else int(seed)), {}

    def step(
        self, actions: ArrayLike
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.envs.step(actions)
        infos: dict[str, Any] = {}
        done = terminated | truncated
        if done.any():
            final = np.full(self.num_envs, None, dtype=object)
            final_obs = info["final_observation"]
            for i in np.flatnonzero(done):
                final[i] = final_obs[i]
            infos["final_obs"] = final
            infos["_final_obs"] = done
        return obs, reward, terminated, truncated, infos

    def __repr__(self) -> str:
        return f"ruxla.gymnasium.VectorEnv({self.envs.name!r}, num_envs={self.num_envs})"
