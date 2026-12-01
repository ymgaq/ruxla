"""The ruxla MinAtar Breakout inside JAX agrees with gymnax.

The exported environments run in ``jit(scan(vmap(step)))`` with the same keys
and actions as gymnax's, and must agree bit for bit (integers and booleans
only).
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from conftest import export

gymnax = pytest.importorskip("gymnax")

ENVS = [("Breakout-MinAtar", "breakout", True)]


def rollout(env: Any, params: Any, num_actions: int, steps: int = 200, n: int = 8) -> tuple[Any, Any, Any]:
    keys = jax.random.split(jax.random.key(5), n)
    obs0, states = jax.vmap(env.reset, in_axes=(0, None))(keys, params)

    def body(states: Any, key: jax.Array) -> tuple[Any, tuple[Any, ...]]:
        ks = jax.random.split(key, n)
        actions = jax.random.randint(key, (n,), 0, num_actions)
        obs, states, reward, terminated, truncated, info = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            ks, states, actions, params
        )
        return states, (obs, reward, terminated, truncated, info["final_observation"])

    states, out = jax.lax.scan(body, states, jax.random.split(jax.random.key(6), steps))
    return obs0, states, out


@pytest.mark.parametrize("name, alias, ends", ENVS)
def test_jit_scan_vmap_matches_gymnax(
    tmp_path_factory: pytest.TempPathFactory, name: str, alias: str, ends: bool
) -> None:
    import ruxla

    env = ruxla.load_env(export(tmp_path_factory, alias))
    genv, gparams = gymnax.make(name)
    assert env.num_actions == genv.num_actions
    ours = jax.jit(lambda: rollout(env, env.default_params, env.num_actions))()
    theirs = jax.jit(lambda: rollout(genv, gparams, genv.num_actions))()
    leaves_a, leaves_b = jax.tree.leaves(ours), jax.tree.leaves(theirs)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        assert x.dtype == y.dtype and x.shape == y.shape
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    terminated = ours[2][2]
    assert (int(terminated.sum()) > 0) == ends
