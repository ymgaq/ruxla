"""``ruxla.VecEnv`` gives Pgx's trajectories for tic-tac-toe.

Pgx's environment is wrapped as ruxla wraps it (``ruxla_env::TicTacToe``):
``pgx.experimental.auto_reset`` with the reward of the player who acted.
Each environment takes the keys of ``ruxla.VecEnv`` and the legal actions
that ``VecEnv.legal_action_mask`` gives, chosen with the rule of the Rust
tests (``choose_legal``).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pgx = pytest.importorskip("pgx")

ENVS = [("tic_tac_toe", 300)]


def mixed(i: int, t: int) -> int:
    """A pseudo-random index of environment ``i`` at step ``t`` (the plain
    step alternates between two actions, which always folds in Kuhn poker)."""
    return (((i * 7 + t) * 0x9E3779B1) >> 7) & 0xFFFFFF


def choose_legal(mask: np.ndarray, i: int) -> int:
    legal = np.flatnonzero(mask)
    return int(legal[(i * 2654435761) % len(legal)]) if len(legal) else 0


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("name, steps", ENVS)
def test_vec_env_matches_pgx(name: str, steps: int, compiled: bool) -> None:
    import ruxla

    n, seed = 6, 3
    envs = ruxla.VecEnv(name, n, seed=seed, num_threads=2, compiled=compiled)
    env = pgx.make(name)

    def start(i: jax.Array) -> tuple[jax.Array, Any]:
        own, reset = jax.random.split(jax.random.fold_in(jax.random.key(seed), i))
        return own, env.init(reset)

    def step(key: jax.Array, state: Any, action: jax.Array) -> tuple[jax.Array, Any, Any, Any, Any]:
        key, step_key = jax.random.split(key)
        key_step, key_reset = jax.random.split(step_key)
        s = env.step(state, action, key_step)
        done = s.terminated | s.truncated
        reward = s.rewards[state.current_player]
        new = jax.tree.map(lambda a, b: jnp.where(done, a, b), env.init(key_reset), s)
        return key, new, reward, s.terminated, s.observation

    keys, states = jax.jit(jax.vmap(start))(jnp.arange(n))
    vstep = jax.jit(jax.vmap(step))
    obs = envs.reset()
    np.testing.assert_array_equal(obs, np.asarray(states.observation, np.float32))
    ended = 0
    for t in range(steps):
        mask = envs.legal_action_mask()
        np.testing.assert_array_equal(mask, np.asarray(states.legal_action_mask))
        assert mask is not None
        actions = np.array([choose_legal(mask[i], mixed(i, t)) for i in range(n)], np.int32)
        keys, states, reward, terminated, final_obs = vstep(keys, states, jnp.asarray(actions))
        obs, r, term, trunc, info = envs.step(actions)
        np.testing.assert_array_equal(obs, np.asarray(states.observation, np.float32))
        np.testing.assert_array_equal(r, np.asarray(reward))
        np.testing.assert_array_equal(term, np.asarray(terminated))
        np.testing.assert_array_equal(info["final_observation"], np.asarray(final_obs, np.float32))
        assert not trunc.any()
        ended += int(term.sum())
    assert ended > 0
