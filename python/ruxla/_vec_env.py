"""Native environments stepped in parallel on CPU threads, with NumPy arrays.

``VecEnv`` runs the environments written in Rust as native code (the
``VecEnv`` of ``ruxla-env``), without JAX or XLA. It is meant for training
loops that keep the environments on the CPU, like envpool or Gymnasium's
vector environments.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._ruxla import VecEnv as _NativeVecEnv

if TYPE_CHECKING:
    from ._compile import CompiledEnvs
    from ._ruxla import ActionSpace

#: The reference environments (the lowercase aliases ``cartpole``,
#: ``acrobot``, ``pendulum``, ``breakout``, and ``tic_tac_toe`` work too).
#: ``tic_tac_toe`` (Pgx's) has legal action masks
#: (``VecEnv.legal_action_mask``). An extension built with the feature
#: ``jax-envs`` also runs the environments imported from JAX by their module
#: names, such as ``gymnax_cartpole_v1``.
ENV_NAMES = (
    "CartPole-v1",
    "Acrobot-v1",
    "Pendulum-v1",
    "Breakout-MinAtar",
    "tic_tac_toe",
)


class VecEnv:
    """``num_envs`` copies of an environment, stepped in parallel.

    Example::

        import numpy as np, ruxla

        envs = ruxla.VecEnv("CartPole-v1", num_envs=256, seed=0)
        obs = envs.reset()
        actions = np.random.randint(0, envs.num_actions, envs.num_envs)
        obs, reward, terminated, truncated, info = envs.step(actions)

    Semantics follow gymnax and the Rust ``VecEnv``:

    - Environment ``i`` starts from the key ``fold_in(key(seed), i)``
      (``jax.random`` with the default threefry implementation), splits it
      into its own key and the key of its first reset, and splits its key at
      every step (``key, step_key = split(key)``) to call gymnax's ``step``
      with ``step_key``. The same seed and actions therefore give the same
      trajectories as the Rust ``VecEnv`` and as gymnax.
    - Episodes that end are reset automatically in the same step: ``obs`` is
      the first observation of the next episode there, and
      ``info["final_observation"]`` holds the observations the step reached,
      before any reset (equal to ``obs`` where the episode goes on), as
      gymnax's ``info["final_observation"]``.
    - Every call of ``step`` returns new arrays; the environments write the
      results straight into them from the worker threads, with the GIL
      released. ``step_into`` writes into arrays the caller allocated once
      instead (no allocation per step), such as the NumPy views of pinned
      PyTorch tensors.

    Args:
        name: one of ``ENV_NAMES``, such as ``"CartPole-v1"``, or the module
            name of an environment imported from JAX.
        num_envs: the number of environments.
        seed: the seed of the keys.
        num_threads: the number of threads that step the environments (the
            calling thread included); defaults to the number of available
            cores.
        compiled: run the environments compiled ahead of time to Rust
            (``ruxla-env-aot``, the default and much faster), or with the
            native backend that runs the generic code directly. Both give the
            same results.
        library: a shared library of compiled environments
            (``ruxla.compile_env``, or its path): ``name`` is then one of its
            modules, such as ``"gymnax_cartpole_v1"``.
    """

    def __init__(
        self,
        name: str,
        num_envs: int,
        seed: int = 0,
        num_threads: int | None = None,
        compiled: bool = True,
        library: CompiledEnvs | str | os.PathLike[str] | None = None,
    ) -> None:
        path = None if library is None else str(getattr(library, "path", library))
        self._env = _NativeVecEnv(name, num_envs, seed, num_threads, compiled, path)
        self._fresh = True

    @property
    def name(self) -> str:
        """The name of the environment, such as ``"CartPole-v1"``."""
        return self._env.name

    @property
    def num_envs(self) -> int:
        """The number of environments."""
        return self._env.num_envs

    @property
    def num_actions(self) -> int:
        """The number of discrete actions; actions are ``0..num_actions``
        (0 for continuous actions)."""
        return self._env.num_actions

    @property
    def action_space(self) -> ActionSpace:
        """The actions: ``("discrete", n)``, ``("multi_discrete", nvec)``, or
        ``("box", low, high, shape)``
        (continuous actions: ``float32`` arrays of ``shape`` between ``low``
        and ``high``, element by element)."""
        return self._env.action_space

    @property
    def continuous(self) -> bool:
        """Whether the actions are continuous."""
        return self._env.action_space[0] == "box"

    @property
    def obs_shape(self) -> tuple[int, ...]:
        """The shape of the observation of one environment."""
        return tuple(self._env.obs_shape)

    #: The dtype of the observations.
    obs_dtype: np.dtype[np.float32] = np.dtype(np.float32)
    @property
    def action_dtype(self) -> np.dtype[Any]:
        """The dtype of the actions: ``int32``, or ``float32`` for continuous
        actions."""
        return np.dtype(np.float32 if self.continuous else np.int32)

    @property
    def num_threads(self) -> int:
        """The number of threads that step the environments."""
        return self._env.num_threads

    @num_threads.setter
    def num_threads(self, value: int) -> None:
        self._env.num_threads = value

    def legal_action_mask(self) -> NDArray[np.bool_] | None:
        """The legal actions of every environment, ``bool[num_envs,
        num_joint_actions]`` (row-major over the components for
        multi-discrete actions), or ``None`` if the environment has none."""
        return self._env.legal_action_mask()

    def reset(self, seed: int | None = None) -> NDArray[np.float32]:
        """Starts new episodes and returns the observations,
        ``float32[num_envs, *obs_shape]``.

        With a seed, the environments start over as if created with that
        seed. Without one, the first call after creation returns the initial
        observations (the environments are reset when created), and later
        calls start new episodes from each environment's key.
        """
        if seed is None and self._fresh:
            obs = self._env.observations()
        else:
            obs = self._env.reset(seed)
        self._fresh = False
        return obs

    def step(
        self, actions: ArrayLike
    ) -> tuple[
        NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], dict[str, NDArray[np.float32]]
    ]:
        """Steps every environment with its action and resets the episodes
        that end.

        Args:
            actions: integers in ``0..num_actions``, one per environment,
                ``int32[num_envs, len(nvec)]`` for multi-discrete actions, or
                for continuous actions ``float32[num_envs, *shape]``.

        Returns:
            ``(obs, reward, terminated, truncated, info)``: ``obs`` is
            ``float32[num_envs, *obs_shape]``, ``reward`` ``float32[num_envs]``,
            ``terminated`` and ``truncated`` ``bool[num_envs]``, and ``info``
            a dict with ``"final_observation"`` (see the class).
        """
        self._fresh = False
        if self.continuous:
            actions = np.ascontiguousarray(actions, dtype=np.float32).reshape(-1)
            obs, reward, terminated, truncated, final_obs = self._env.step_continuous(actions)
        else:
            actions = np.ascontiguousarray(actions, dtype=np.int32).reshape(-1)
            obs, reward, terminated, truncated, final_obs = self._env.step(actions)
        return obs, reward, terminated, truncated, {"final_observation": final_obs}

    def step_into(
        self,
        actions: ArrayLike,
        obs: NDArray[np.float32],
        reward: NDArray[np.float32],
        terminated: NDArray[np.bool_],
        truncated: NDArray[np.bool_],
    ) -> None:
        """Steps every environment as ``step`` does, writing the results into
        the caller's arrays instead of returning new ones.

        The arrays are allocated once and reused at every step: ``obs`` is a
        C-contiguous ``float32`` array of ``num_envs * prod(obs_shape)``
        elements (such as ``float32[num_envs, *obs_shape]``), and ``reward``
        (``float32``), ``terminated``, and ``truncated`` (``bool``) are
        C-contiguous arrays of ``num_envs`` elements. Nothing is allocated per
        step, and the environments write into the arrays from the worker
        threads with the GIL released.

        Unlike ``step``, ``step_into`` does not return or compute the final
        observations (those reached before an automatic reset): where an
        episode ends, ``obs`` holds the first observation of the next
        episode, and the observation that ended the episode is not available.
        Environments compiled ahead of time then skip computing it. Use
        ``step`` when the final observations are needed (for example, to
        bootstrap the value of truncated episodes).

        Args:
            actions: as for ``step``.
            obs: the next observations (written).
            reward: the rewards (written).
            terminated: whether each episode terminated (written).
            truncated: whether each episode was truncated (written).

        Raises:
            TypeError: if an array has another dtype or is not writable.
            ValueError: if an array is not contiguous or has the wrong
                number of elements, or the actions are invalid.
        """
        self._fresh = False
        if self.continuous:
            actions = np.ascontiguousarray(actions, dtype=np.float32).reshape(-1)
            self._env.step_into_continuous(actions, obs, reward, terminated, truncated)
        else:
            actions = np.ascontiguousarray(actions, dtype=np.int32).reshape(-1)
            self._env.step_into(actions, obs, reward, terminated, truncated)

    def __repr__(self) -> str:
        return f"<ruxla VecEnv {self.name} x {self.num_envs} on {self.num_threads} threads>"
