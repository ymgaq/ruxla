"""NAVIX, XLand-MiniGrid, and JaxMARL environments wrapped for
``ruxla.export`` (ruxla's ``Environment``: gymnax's form of the automatic
reset, the reward as one ``f32``). They are exported only when named; the name
of a suite alone selects all of its registered environments:

    JAX_PLATFORMS=cpu python -m ruxla.export navix xminigrid jaxmarl

These suites pin other versions of JAX's libraries than ruxla's environment,
so they go in a Python environment of their own, with the same JAX:

    uv venv .venv-suites --python 3.13
    uv pip install --python .venv-suites "jax==0.12.*" flax chex jaxtyping pillow tqdm matplotlib wandb dm-env six absl-py
    uv pip install --python .venv-suites --no-deps navix xminigrid jaxmarl rlax distrax tfp-nightly ruxla

- NAVIX: the environment with its automatic reset disabled (NAVIX defers it
  by one step); terminated and truncated from the step type.
- XLand-MiniGrid: the environment with its default parameters.
- JaxMARL: the actions of all agents as one multi-discrete action (or one
  box, the agents' boxes concatenated), the reward as the sum over agents,
  terminated when every agent is done (JaxMARL does not tell truncation
  apart).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from .extra import _spec, autoreset

if TYPE_CHECKING:
    from ._core import Spec


def navix_names() -> list[str]:
    import navix

    return sorted(navix.registry())


def navix_spec(name: str) -> Spec:
    import navix

    env = navix.make(name)
    env = env.replace(disable_autoreset=True)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        ts = env.reset(key)
        return ts.observation, ts

    def raw(key: jax.Array, ts: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        nxt = env.step(ts, action)
        terminated = nxt.step_type == 2
        truncated = nxt.step_type == 1
        discount = jnp.where(terminated, jnp.float32(0), jnp.float32(1))
        return nxt.observation, nxt, nxt.reward, terminated, truncated, discount

    space = env.action_space
    n = int(space.n) if hasattr(space, "n") else int(np.asarray(space.maximum)) + 1
    return _spec("navix", name, reset, autoreset(raw, reset), {"kind": "discrete", "n": n})


def xminigrid_names() -> list[str]:
    import xminigrid

    return list(xminigrid.registered_environments())


def xminigrid_spec(name: str) -> Spec:
    import xminigrid

    env, params = xminigrid.make(name)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        ts = env.reset(params, key)
        return ts.observation, ts

    def raw(key: jax.Array, ts: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        nxt = env.step(params, ts, action)
        last = nxt.step_type == 2
        terminated = last & (nxt.discount == 0)
        truncated = last & ~terminated
        return nxt.observation, nxt, nxt.reward, terminated, truncated, jnp.asarray(nxt.discount, jnp.float32)

    n = int(env.num_actions(params))
    return _spec("xminigrid", name, reset, autoreset(raw, reset), {"kind": "discrete", "n": n})


def jaxmarl_names() -> list[str]:
    from jaxmarl.registration import registered_envs

    return list(registered_envs)


def jaxmarl_spec(name: str) -> Spec:
    import jaxmarl

    env = jaxmarl.make(name)
    agents = list(env.agents)
    spaces = [env.action_space(a) for a in agents]
    kinds = {type(s).__name__ for s in spaces}
    action_space: dict[str, Any]
    if kinds == {"Discrete"}:
        nvec = [int(s.n) for s in spaces]
        if len(nvec) == 1:
            action_space = {"kind": "discrete", "n": nvec[0]}
        else:
            action_space = {"kind": "multi_discrete", "nvec": nvec}

        def actions_of(action: Any) -> dict[str, jax.Array]:
            a = jnp.reshape(action, (-1,))
            return {ag: a[i] for i, ag in enumerate(agents)}

    elif kinds == {"Box"}:
        sizes = [int(np.prod(s.shape)) for s in spaces]
        low = np.concatenate([np.broadcast_to(np.asarray(s.low, np.float32), s.shape).reshape(-1) for s in spaces])
        high = np.concatenate([np.broadcast_to(np.asarray(s.high, np.float32), s.shape).reshape(-1) for s in spaces])
        action_space = {"kind": "box", "low": low.tolist(), "high": high.tolist(), "shape": [int(sum(sizes))]}
        offsets = np.cumsum([0, *sizes])

        def actions_of(action: Any) -> dict[str, jax.Array]:
            return {ag: jnp.reshape(action[offsets[i] : offsets[i + 1]], spaces[i].shape) for i, ag in enumerate(agents)}

    else:
        raise ValueError(f"mixed action spaces: {kinds}")

    def reset(key: jax.Array) -> tuple[Any, Any]:
        return env.reset(key)

    def raw(key: jax.Array, state: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        obs, nxt, rewards, dones, _ = env.step_env(key, state, actions_of(action))
        reward = sum(jnp.asarray(rewards[a], jnp.float32) for a in agents)
        terminated = jnp.asarray(dones["__all__"], jnp.bool_)
        truncated = jnp.zeros((), jnp.bool_)
        discount = jnp.where(terminated, jnp.float32(0), jnp.float32(1))
        return obs, nxt, reward, terminated, truncated, discount

    return _spec("jaxmarl", name, reset, autoreset(raw, reset), action_space)


LIBRARIES: dict[str, tuple[Callable[[], list[str]], Callable[[str], Spec]]] = {
    "navix": (navix_names, navix_spec),
    "xminigrid": (xminigrid_names, xminigrid_spec),
    "jaxmarl": (jaxmarl_names, jaxmarl_spec),
}
