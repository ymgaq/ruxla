"""Writes the reference data that checks the reference environments of
``ruxla-env`` against gymnax: ``crates/ruxla-env/tests/data/gymnax.json``
(small, committed).

For each step, the inputs (key, state, action) and the outputs of gymnax's
``step`` are recorded. The Rust tests compute each step from the recorded
state, so differences in the last bit of a float do not accumulate across
steps. Floats are stored as their bits.

The actions follow the same formula as ``ruxla_env::testing::check_backends``.
To keep the file small, environments with long episodes are recorded every
``every`` steps, always including the steps that end an episode, the steps
after them, and the steps whose reward differs from ``usual_reward``. States
that random actions rarely reach (angles that wrap around, the bounds of the
velocities) are recorded with ``extra``: a reset state with some fields
replaced, stepped once.

MinAtar's Breakout is recorded ``compact``: arrays of more than 64 elements
(the grids) keep only the positions of the elements whose bits are 1.0
(``ones``) and the positions and bits of the elements that are neither 0 nor
1.0 (``other``); the state is recorded at the first step only, since each
state is the ``next_state`` of the step before. Rare situations are reached by
``edit``ing the reset state and taking the actions of ``action_of``.

Continuous actions are drawn uniformly with NumPy from the action box widened
by a quarter on each side (the environment clips the actions outside it) and
recorded as ``float32`` arrays (the Rust tests read a number as a discrete
action and an array as a continuous one).

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_gymnax_testvectors.py
"""

from __future__ import annotations

import importlib.metadata
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ONE_BITS = int(np.float32(1.0).view(np.uint32))


def raw(x: Any, sparse: bool = False) -> dict[str, Any]:
    """An array as its dtype, shape, and the integers of its bits (sparse for
    large arrays if ``sparse``)."""
    x = np.asarray(x)
    if x.dtype == np.float32:
        bits = x.view(np.uint32)
    elif x.dtype == np.bool_:
        bits = x.astype(np.uint8)
    else:
        bits = x.astype(np.int64)
    out: dict[str, Any] = {"dtype": str(x.dtype), "shape": list(x.shape)}
    bits = [int(b) for b in bits.ravel()]
    if not sparse or len(bits) <= 64:
        out["bits"] = bits
        return out
    one = ONE_BITS if x.dtype == np.float32 else 1
    out["ones"] = [i for i, b in enumerate(bits) if b == one]
    out["other"] = [[i, b] for i, b in enumerate(bits) if b not in (0, one)]
    return out


def leaves(tree: Any, sparse: bool = False) -> list[dict[str, Any]]:
    return [raw(x, sparse) for x in jax.tree.leaves(tree)]


def record(
    name: str,
    steps: int,
    seed: int,
    every: int = 1,
    usual_reward: float | None = None,
    extra: Sequence[tuple[dict[str, Any], Any]] = (),
    compact: bool = False,
    edit: Callable[[Any], Any] | None = None,
    action_of: Callable[[int, int], int] | None = None,
) -> list[dict[str, Any]]:
    """Records ``steps`` steps of the gymnax environment ``name`` (thinned out
    by ``every``; see the module's description).

    ``extra`` is a sequence of ``(fields of the state to replace, action)``:
    each replaces fields of a reset state and adds one step from it.
    ``compact``, ``edit``, and ``action_of`` are for MinAtar (see the module's
    description).
    """
    assert not compact or (every == 1 and not extra)
    env, params = gymnax.make(name)
    step = jax.jit(env.step)
    reset = jax.jit(env.reset)
    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    _, state = reset(reset_key, params)
    if edit is not None:
        state = edit(state)
    n = env.num_actions
    space = env.action_space(params)
    continuous = isinstance(space, gymnax.environments.spaces.Box)
    if continuous:
        # Uniform in the box widened by a quarter on each side, so that some
        # actions are clipped.
        low = np.broadcast_to(np.asarray(space.low, np.float32), space.shape)
        high = np.broadcast_to(np.asarray(space.high, np.float32), space.shape)
        width = high - low
        actions = (
            np.random.default_rng(seed)
            .uniform(low - width / 4, high + width / 4, (steps, *space.shape))
            .astype(np.float32)
        )

    def entry(
        step_key: jax.Array, state: Any, action: Any, with_state: bool = True
    ) -> tuple[dict[str, Any], Any, bool, float]:
        obs, next_state, reward, terminated, truncated, info = step(step_key, state, action, params)
        e: dict[str, Any] = {"key": raw(step_key)}
        if with_state:
            e["state"] = leaves(state, compact)
        e |= {
            "action": raw(action) if continuous else int(action),
            "obs": raw(obs, compact),
            "next_state": leaves(next_state, compact),
            "reward": raw(np.asarray(reward).astype(np.float32)),
            "terminated": raw(terminated),
            "truncated": raw(truncated),
            "final_observation": raw(info["final_observation"], compact),
            "discount": raw(np.asarray(info["discount"]).astype(np.float32)) if "discount" in info else None,
        }
        return e, next_state, bool(terminated | truncated), float(reward)

    out: list[dict[str, Any]] = []
    prev_done = False
    for i in range(steps):
        key, step_key = jax.random.split(key)
        if action_of is not None:
            action = np.int32(action_of(i, n))
        elif continuous:
            action = actions[i]
        else:
            action = np.int32((i * 2654435761) % n)
        e, state, done, reward = entry(step_key, state, action, with_state=not compact or i == 0)
        if i % every == 0 or done or prev_done or (usual_reward is not None and reward != usual_reward):
            out.append(e)
        prev_done = done
    for j, (fields, action) in enumerate(extra):
        _, state = reset(jax.random.fold_in(key, 2 * j), params)
        state = state.replace(**{k: jnp.asarray(v, jnp.asarray(getattr(state, k)).dtype) for k, v in fields.items()})
        action = np.asarray(action, np.float32) if continuous else np.int32(action)
        e, _, _, _ = entry(jax.random.fold_in(key, 2 * j + 1), state, action)
        out.append(e)
    return out


def main() -> None:
    data = {
        "jax_version": jax.__version__,
        "gymnax_version": importlib.metadata.version("gymnax"),
        "CartPole-v1": record("CartPole-v1", 300, 0),
        "Acrobot-v1": record(
            "Acrobot-v1",
            520,
            2,
            every=16,
            usual_reward=-1.0,
            extra=[
                # Termination.
                ({"joint_angle1": 3.0, "joint_angle2": 0.1}, 1),
                # Angles that wrap around, and velocities at the bounds.
                ({"joint_angle1": 3.1, "velocity_1": 6.0}, 2),
                ({"joint_angle1": -3.1, "velocity_1": -6.0}, 0),
                ({"joint_angle2": 3.0, "velocity_2": 12.0}, 2),
                ({"joint_angle2": -3.0, "velocity_2": -12.0}, 0),
                ({"velocity_1": 12.5, "velocity_2": 28.2}, 2),
                ({"velocity_1": -12.5, "velocity_2": -28.2}, 0),
            ],
        ),
        # The time limit at steps 199 and 399.
        "Pendulum-v1": record(
            "Pendulum-v1",
            405,
            30,
            every=16,
            extra=[
                # Angles around pi, where `angle_normalize` wraps, and
                # velocities at the bounds.
                ({"theta": 3.14, "theta_dot": 0.5}, [2.0]),
                ({"theta": -3.14, "theta_dot": -0.5}, [-2.0]),
                ({"theta": 9.5, "theta_dot": 7.95}, [3.0]),
                ({"theta": -9.5, "theta_dot": -7.95}, [-3.0]),
            ],
        ),
        "Breakout-MinAtar": record("Breakout-MinAtar", 150, 2, compact=True),
        # Every brick gone: new bricks appear when the ball reaches the bottom.
        "Breakout-MinAtar/spawn": record(
            "Breakout-MinAtar",
            8,
            3,
            compact=True,
            action_of=lambda i, n: 0,
            edit=lambda s: s.replace(
                brick_map=jnp.zeros((10, 10)),
                ball_y=jnp.array(7),
                ball_x=jnp.array(3),
                ball_dir=jnp.array(2),
                last_y=jnp.array(6),
                last_x=jnp.array(2),
            ),
        ),
    }
    path = ROOT / "crates/ruxla-env/tests/data/gymnax.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
