"""The ruxla environments with continuous actions inside JAX agree with
gymnax.

The exported environments run in ``jit(scan(vmap(step)))`` with the same keys
and actions as gymnax's. XLA compiles both programs separately and may fuse
their floating-point operations differently, so floats agree within a
tolerance; the ends of the episodes agree exactly.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import export

gymnax = pytest.importorskip("gymnax")

ENVS = [("Pendulum-v1", "pendulum", 205)]


def rollout(env: Any, params: Any, low: jax.Array, high: jax.Array, steps: int, n: int = 8) -> tuple[Any, Any, Any]:
    keys = jax.random.split(jax.random.key(5), n)
    obs0, states = jax.vmap(env.reset, in_axes=(0, None))(keys, params)
    width = high - low

    def body(states: Any, key: jax.Array) -> tuple[Any, tuple[Any, ...]]:
        ks = jax.random.split(key, n)
        # Some actions are outside the box, where the environments clip them.
        actions = jax.random.uniform(key, (n, *low.shape), jnp.float32, low - width / 4, high + width / 4)
        obs, states, reward, terminated, truncated, info = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            ks, states, actions, params
        )
        return states, (obs, reward, terminated, truncated, info["final_observation"])

    states, out = jax.lax.scan(body, states, jax.random.split(jax.random.key(6), steps))
    return obs0, states, out


@pytest.mark.parametrize("name, alias, steps", ENVS)
def test_jit_scan_vmap_matches_gymnax(
    tmp_path_factory: pytest.TempPathFactory, name: str, alias: str, steps: int
) -> None:
    import ruxla

    env = ruxla.load_env(export(tmp_path_factory, alias))
    genv, gparams = gymnax.make(name)
    space = genv.action_space(gparams)
    shape = space.shape
    low = jnp.broadcast_to(jnp.asarray(space.low, jnp.float32), shape)
    high = jnp.broadcast_to(jnp.asarray(space.high, jnp.float32), shape)
    ours = jax.jit(lambda: rollout(env, env.default_params, low, high, steps))()
    theirs = jax.jit(lambda: rollout(genv, gparams, low, high, steps))()
    leaves_a, leaves_b = jax.tree.leaves(ours), jax.tree.leaves(theirs)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        assert x.dtype == y.dtype and x.shape == y.shape
        if jnp.issubdtype(x.dtype, jnp.floating):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-4, atol=1e-4)
        else:
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    truncated = ours[2][3]
    assert int(truncated.sum()) > 0
