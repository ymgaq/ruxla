"""The ruxla CartPole inside JAX: transformations and agreement with gymnax.

The ruxla environment must behave like a JAX environment under ``jit``,
``vmap`` (any batch size, nested, with batched or shared parameters),
``scan``, ``pmap``, and ``shard_map``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

if TYPE_CHECKING:
    from ruxla import Environment

gymnax = pytest.importorskip("gymnax")


@pytest.fixture(scope="module")
def reference() -> tuple[Any, Any]:
    env, params = gymnax.make("CartPole-v1")
    return env, params


def assert_trees_equal(a: Any, b: Any) -> None:
    leaves_a, leaves_b = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def assert_trees_close(a: Any, b: Any) -> None:
    """For results of different compilations: XLA may fuse arithmetic
    differently (for example into FMAs, or around constants it folds), which
    changes the last bits of floats."""
    leaves_a, leaves_b = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-6, atol=1e-7)


def state_leaves(state: Any) -> list[jax.Array]:
    """The fields of a CartPole state, in gymnax's order."""
    return [state.x, state.x_dot, state.theta, state.theta_dot, state.time]


def test_reset_and_step_match_gymnax(cartpole: Environment, reference: tuple[Any, Any]) -> None:
    genv, gparams = reference
    key = jax.random.key(3)
    obs, state = cartpole.reset(key)
    gobs, gstate = genv.reset(key, gparams)
    np.testing.assert_array_equal(obs, gobs)
    for action in [0, 1, 1, 0]:
        key, k = jax.random.split(key)
        out = cartpole.step(k, state, action)
        gout = genv.step(k, gstate, action, gparams)
        np.testing.assert_array_equal(out[0], gout[0])
        np.testing.assert_array_equal(out[2], gout[2])
        assert bool(out[3]) == bool(gout[3])
        state, gstate = out[1], gout[1]
        assert_trees_equal(state_leaves(state), state_leaves(gstate))


def test_jit_matches_eager(cartpole: Environment) -> None:
    key = jax.random.key(0)
    obs, state = cartpole.reset(key)
    eager = cartpole.step(key, state, 1)
    jitted = jax.jit(cartpole.step)(key, state, 1)
    assert_trees_close(eager, jitted)


@pytest.mark.parametrize("n", [1, 7, 64])
def test_vmap_matches_a_loop(cartpole: Environment, n: int) -> None:
    keys = jax.random.split(jax.random.key(1), n)
    obs, states = jax.vmap(cartpole.reset)(keys)
    assert obs.shape == (n, 4)
    actions = jnp.arange(n) % 2
    batched = jax.vmap(cartpole.step)(keys, states, actions)
    for i in range(n):
        state_i = jax.tree.map(lambda x: x[i], states)
        single = cartpole.step(keys[i], state_i, actions[i])
        assert_trees_equal(single, jax.tree.map(lambda x: x[i], batched))


def test_vmap_with_batched_parameters(cartpole: Environment) -> None:
    params = cartpole.default_params
    n = 3
    # Different pole lengths per environment.
    lengths = jnp.array([0.25, 0.5, 1.0], jnp.float32)
    batched_params = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), params)
    batched_params = type(params)(**{**vars(batched_params), "length": lengths})
    keys = jax.random.split(jax.random.key(2), n)
    _, states = jax.vmap(cartpole.reset, in_axes=(0, None))(keys, params)
    out = jax.vmap(cartpole.step, in_axes=(0, 0, None, 0))(keys, states, 1, batched_params)
    for i in range(n):
        p_i = jax.tree.map(lambda x: x[i], batched_params)
        s_i = jax.tree.map(lambda x: x[i], states)
        single = cartpole.step(keys[i], s_i, 1, p_i)
        assert_trees_equal(single, jax.tree.map(lambda x: x[i], out))
    # The pole length changes the dynamics.
    assert len(set(np.asarray(out[0][:, 3]).tolist())) == n


def test_nested_vmap(cartpole: Environment) -> None:
    keys = jax.random.split(jax.random.key(4), 6).reshape(2, 3)
    obs, states = jax.vmap(jax.vmap(cartpole.reset))(keys)
    assert obs.shape == (2, 3, 4)
    out = jax.vmap(jax.vmap(cartpole.step))(keys, states, jnp.ones((2, 3), jnp.int32))
    flat = jax.vmap(cartpole.step)(
        keys.reshape(6), jax.tree.map(lambda x: x.reshape(6), states), jnp.ones(6, jnp.int32)
    )
    assert_trees_equal(jax.tree.map(lambda x: x.reshape((6,) + x.shape[2:]), out), flat)


def rollout(env: Any, params: Any, steps: int = 300, n: int = 32) -> Any:
    keys = jax.random.split(jax.random.key(5), n)
    _, states = jax.vmap(env.reset, in_axes=(0, None))(keys, params)

    def body(states: Any, key: jax.Array) -> tuple[Any, tuple[Any, Any, Any, Any]]:
        ks = jax.random.split(key, n)
        actions = jax.random.randint(key, (n,), 0, 2)
        obs, states, reward, terminated, truncated, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            ks, states, actions, params
        )
        return states, (obs, reward, terminated, truncated)

    return jax.lax.scan(body, states, jax.random.split(jax.random.key(6), steps))[1]


def test_jit_scan_vmap_matches_gymnax(cartpole: Environment, reference: tuple[Any, Any]) -> None:
    genv, gparams = reference
    ours = jax.jit(lambda: rollout(cartpole, cartpole.default_params))()
    theirs = jax.jit(lambda: rollout(genv, gparams))()
    assert_trees_equal(ours, theirs)
    # Episodes end during the rollout, so resets are exercised.
    assert int(ours[2].sum()) > 0


def test_pmap(cartpole: Environment) -> None:
    devices = jax.local_devices()
    assert len(devices) == 4
    keys = jax.random.split(jax.random.key(7), 8).reshape(4, 2)
    obs, states = jax.pmap(jax.vmap(cartpole.reset))(keys)
    out = jax.pmap(jax.vmap(cartpole.step))(keys, states, jnp.zeros((4, 2), jnp.int32))
    expected = jax.vmap(jax.vmap(cartpole.step))(keys, states, jnp.zeros((4, 2), jnp.int32))
    assert_trees_close(out, expected)


def test_shard_map(cartpole: Environment) -> None:
    mesh = Mesh(np.array(jax.local_devices()), ("envs",))
    n = 8
    keys = jax.random.split(jax.random.key(8), n)
    _, states = jax.vmap(cartpole.reset)(keys)
    actions = jnp.arange(n, dtype=jnp.int32) % 2

    def local_step(keys: jax.Array, states: Any, actions: jax.Array) -> Any:
        return jax.vmap(cartpole.step)(keys, states, actions)

    sharded = jax.jit(
        jax.shard_map(local_step, mesh=mesh, in_specs=P("envs"), out_specs=P("envs"))
    )(keys, states, actions)
    assert_trees_close(sharded, jax.vmap(cartpole.step)(keys, states, actions))
