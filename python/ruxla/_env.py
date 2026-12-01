"""Environments written with ruxla, with gymnax's API.

``load_env`` returns an object with gymnax 1.0's interface, so code written
for gymnax environments (such as PureJaxRL) can use it unchanged:

- ``reset(key, params) -> (obs, state)``
- ``step(key, state, action, params) -> (obs, state, reward, terminated,
  truncated, info)``, with automatic reset when an episode ends

Keys may be typed (``jax.random.key``) or raw ``uint32[2]`` key data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from ._package import Package


def _key_data(key: jax.Array) -> jax.Array:
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(key)
    return key


class Environment:
    """An environment loaded from a package of kind ``env``."""

    def __init__(self, package: Package) -> None:
        if package.manifest.get("kind") != "env":
            raise ValueError(f"{package.path} is not an environment package")
        self.package = package
        info = package.manifest["env"]
        self.name: str = info["name"]
        self.num_actions: int = info["num_actions"]
        #: ``{"type": "discrete", "n": n}`` or ``{"type": "box", "low": ...,
        #: "high": ..., "shape": ...}``.
        self.action_space: dict[str, Any] = info.get("action_space", {"type": "discrete", "n": self.num_actions})
        self.obs_shape: tuple[int, ...] = tuple(info["obs_shape"])
        self._reset = package["reset"]
        self._step = package["step"]
        self._params = package["default_params"]
        self._legal = package.functions.get("legal_action_mask")

    @property
    def default_params(self) -> Any:
        return self._params()

    def reset(self, key: jax.Array, params: Any = None) -> tuple[Any, Any]:
        params = self.default_params if params is None else params
        return self._reset(_key_data(key), params)

    def step(
        self, key: jax.Array, state: Any, action: Any, params: Any = None
    ) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        params = self.default_params if params is None else params
        obs, state, reward, terminated, truncated, final_obs, discount = self._step(
            _key_data(key), state, self._action(action), params
        )
        info = {
            "discount": discount,
            "terminated": terminated,
            "truncated": truncated,
            "final_observation": final_obs,
        }
        return obs, state, reward, terminated, truncated, info

    def legal_action_mask(self, state: Any) -> jax.Array | None:
        """The legal action mask of ``state`` (``bool[num_actions]``), or ``None``
        if the environment has none (Pgx's environments have one)."""
        return None if self._legal is None else self._legal(state)

    def _action(self, action: Any) -> jax.Array:
        if self.action_space["type"] == "box":
            return jnp.asarray(action, jnp.float32).reshape(tuple(self.action_space["shape"]))
        if self.action_space["type"] == "multi_discrete":
            return jnp.asarray(action, jnp.int32).reshape((len(self.action_space["nvec"]),))
        return jnp.asarray(action, jnp.int32)

    def __repr__(self) -> str:
        return f"<ruxla environment {self.name}>"


def load_env(path: str | Path) -> Environment:
    """Loads an environment package written by ``ruxla_env::export``."""
    return Environment(Package(path))
