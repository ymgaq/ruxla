"""Craftax, Brax, and MuJoCo Playground environments wrapped for
``ruxla.export`` (ruxla's ``Environment``: gymnax's form of the automatic
reset, the reward as one ``f32``). They are exported only when named:

    JAX_PLATFORMS=cpu python -m ruxla.export craftax brax playground

and need their packages in the same Python environment as ruxla's (JAX 0.12):

    uv pip install craftax brax playground

- Craftax: the environment without its own reset (``auto_reset=False``),
  reset in gymnax's form; the end at ``max_timesteps`` is a truncation.
- Brax: the environments with the MJX backend (MuJoCo XLA) and Brax's time
  limit of 1000 steps (``EpisodeWrapper``).
- MuJoCo Playground: the environments with MJX's JAX implementation
  (``impl: jax``) and Playground's time limit (``episode_length``).

The physics environments (Brax, Playground) compile to large Rust crates
(minutes and several GB of memory with ``rustc``); select them with
``RUXLA_JAX_ENVS_ONLY`` when building ``ruxla-env-jax``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from ._core import Reset, Spec, Step

# `raw(key, state, action) -> (obs, state, reward, terminated, truncated,
# discount)`: a step without the automatic reset.
RawStep = Callable[[jax.Array, Any, Any], tuple[Any, Any, Any, Any, Any, Any]]


def _spec(*args: Any, **kwargs: Any) -> Spec:
    from ._core import Spec

    return Spec(*args, **kwargs)


def autoreset(raw: RawStep, reset: Reset) -> Step:
    """The step of ``Environment`` from a step without the automatic reset
    (``raw(key, state, action) -> (obs, state, reward, terminated, truncated,
    discount)``) and the reset (``reset(key) -> (obs, state)``), with the keys
    split as ``key_step, key_reset = split(key)``. The final observation is
    the observation before the reset."""

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        key_step, key_reset = jax.random.split(key)
        obs, s, reward, terminated, truncated, discount = raw(key_step, state, action)
        done = terminated | truncated
        r_obs, r = reset(key_reset)
        new = jax.tree.map(lambda a, b: jnp.where(done, a, b), r, s)
        new_obs = jax.tree.map(lambda a, b: jnp.where(done, a, b), r_obs, obs)
        return new_obs, new, jnp.asarray(reward, jnp.float32), terminated, truncated, obs, discount

    return step


def box(n: int) -> dict[str, Any]:
    return {"kind": "box", "low": [-1.0] * n, "high": [1.0] * n, "shape": [n]}


CRAFTAX = ["Craftax-Classic-Symbolic-v1", "Craftax-Symbolic-v1"]


def craftax_spec(name: str) -> Spec:
    from craftax.craftax_env import make_craftax_env_from_name

    env = make_craftax_env_from_name(name, auto_reset=False)
    params = env.default_params

    def reset(key: jax.Array) -> tuple[Any, Any]:
        return env.reset_env(key, params)

    def raw(key: jax.Array, state: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        obs, s, reward, done, info = env.step_env(key, state, action, params)
        truncated = done & (s.timestep >= params.max_timesteps)
        return obs, s, reward, done & ~truncated, truncated, info["discount"]

    return _spec("craftax", name, reset, autoreset(raw, reset), {"kind": "discrete", "n": int(env.num_actions)})


BRAX = ["ant", "humanoid"]


def brax_spec(name: str) -> Spec:
    from brax import envs
    from brax.envs.wrappers import training

    env = training.EpisodeWrapper(envs.get_environment(name, backend="mjx"), episode_length=1000, action_repeat=1)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        s = env.reset(key)
        return s.obs, s

    def raw(key: jax.Array, state: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        s = env.step(state, action)
        done = s.done > 0
        truncated = done & (s.info["truncation"] > 0)
        terminated = done & ~truncated
        return s.obs, s, s.reward, terminated, truncated, jnp.where(terminated, jnp.float32(0), jnp.float32(1))

    # MJX's constraint solver (Newton's method with a line search, stopped by
    # a tolerance) amplifies differences of rounding where contacts are
    # ill-conditioned: JAX itself (jit against op by op on the CPU) differs by
    # 2.4e-4 (Ant) and 4.4e-3 (Humanoid). The differences grow along a long
    # trajectory, so there is no `rollout.json`.
    tolerance = {"ant": 1e-3, "humanoid": 5e-2}.get(name, 1e-3)
    return _spec(
        "brax",
        name,
        reset,
        autoreset(raw, reset),
        box(env.action_size),
        tolerance=tolerance,
        steps=100,
        rollout=False,
    )


def _clip_compatible() -> None:
    """MuJoCo Playground 0.2 calls ``jnp.clip(x, a_min=..., a_max=...)``, which
    JAX 0.12 no longer accepts: the keywords passed as ``min`` and ``max``."""
    if getattr(jnp.clip, "_ruxla_clip", False):
        return
    clip = jnp.clip

    def clip_compatible(x: Any, *args: Any, a_min: Any = None, a_max: Any = None, **kwargs: Any) -> jax.Array:
        if a_min is not None:
            kwargs["min"] = a_min
        if a_max is not None:
            kwargs["max"] = a_max
        return clip(x, *args, **kwargs)

    clip_compatible._ruxla_clip = True  # type: ignore[attr-defined]
    jnp.clip = clip_compatible  # type: ignore[assignment]


# Quadrupeds, a humanoid and a hand: the joysticks of Go1 and G1, the Leap
# hand's cube reorientation, and the acrobatic tasks of Go1 and Spot. Any
# other registered environment can be named (`playground:<name>`).
PLAYGROUND = [
    "Go1JoystickFlatTerrain",
    "G1JoystickFlatTerrain",
    "LeapCubeReorient",
    "Go1Handstand",
    "Go1Getup",
    "SpotGetup",
]


def playground_spec(name: str) -> Spec:
    _clip_compatible()
    from mujoco_playground import registry

    env = registry.load(name, config_overrides={"impl": "jax"})
    limit = int(env._config.episode_length)

    def with_steps(s: Any, steps: jax.Array) -> Any:
        return s.replace(info={**s.info, "ruxla_steps": steps})

    def reset(key: jax.Array) -> tuple[Any, Any]:
        s = with_steps(env.reset(key), jnp.int32(0))
        return s.obs, s

    def raw(key: jax.Array, state: Any, action: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        steps = state.info["ruxla_steps"] + 1
        s = with_steps(env.step(state, action), steps)
        terminated = s.done > 0
        truncated = ~terminated & (steps >= limit)
        return s.obs, s, s.reward, terminated, truncated, jnp.where(terminated, jnp.float32(0), jnp.float32(1))

    # Only the integrated state (positions, velocities), the observation, and
    # the rewards are compared, not the intermediate quantities of MJX's
    # contacts and constraint solver: where flat surfaces touch (a foot on the
    # floor), the contact points are not unique, and another of the equivalent
    # points gives the same motion; where contacts are ill-conditioned, the
    # accelerations and constraint forces vary with the rounding.
    ignore = (
        "._impl.contact.",
        "._impl.efc_",
        "._impl.cacc",
        "._impl.cfrc_",
        ".data.qacc",
        ".data.qfrc_constraint",
    )
    unverifiable: str | None = None
    if name == "LeapCubeReorient":
        # MJX's convex collision (the cube on the fingertips) chooses a vertex
        # with `argmax` among values equal but for rounding, and JAX's own
        # choice depends on how XLA fuses the computation.
        unverifiable = "MJX's convex collision chooses among ties broken by rounding"
    return _spec(
        "playground",
        name,
        reset,
        autoreset(raw, reset),
        box(env.action_size),
        tolerance=5e-2,
        steps=100,
        rollout=False,
        ignore=ignore,
        unverifiable=unverifiable,
    )


LIBRARIES: dict[str, tuple[Callable[[], list[str]], Callable[[str], Spec]]] = {
    "craftax": ((lambda: CRAFTAX), craftax_spec),
    "brax": ((lambda: BRAX), brax_spec),
    "playground": ((lambda: PLAYGROUND), playground_spec),
}
