"""Writes the reference data that checks ``ruxla_env::TicTacToe`` against Pgx:
``crates/ruxla-env/tests/data/pgx_tic_tac_toe.json`` (small, committed).

The format is that of the gymnax data (``gen_gymnax_testvectors.py``), and
the Rust test (``crates/ruxla-env/tests/pgx.rs``) compares it with the same
functions.

ruxla wraps Pgx's environments as ``pgx.experimental.auto_reset`` does: the
key is split into ``(key_step, key_reset)``, Pgx's ``step(state, action,
key_step)`` is computed, and an episode that ended starts again with
``init(key_reset)``. The observation is Pgx's ``observation`` and the reward
the reward of the player who acted (``rewards[state.current_player]``).
``STATE`` takes the leaves of ruxla's state from Pgx's state (the observation
and the rewards are not part of it).

The actions follow ``ruxla_env::choose_legal``: at step ``i``, the legal action
``(i * 2654435761) % count``.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_pgx_testvectors.py
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pgx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen_gymnax_testvectors import ROOT, raw  # noqa: E402

NAME = "tic_tac_toe"


def state_leaves(s: Any) -> list[Any]:
    """The leaves of ruxla's `TicTacToeState`, from Pgx's state."""
    return [s.current_player, s.legal_action_mask, s._step_count, s._x.color, s._x.board, s._x.winner]


def choose_legal(mask: Any, i: int) -> int:
    legal = np.flatnonzero(np.asarray(mask))
    if len(legal) == 0:
        return 0
    return int(legal[(i * 2654435761) % len(legal)])


def make_step(env: Any) -> Callable[[jax.Array, Any, Any], tuple[Any, Any, Any, Any, Any]]:
    """`pgx.experimental.auto_reset` of `env.step`, with ruxla's outputs."""

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        key_step, key_reset = jax.random.split(key)
        s = env.step(state, action, key_step)
        done = s.terminated | s.truncated
        reward = s.rewards[state.current_player]
        r = env.init(key_reset)
        new = jax.tree.map(lambda a, b: jnp.where(done, a, b), r, s)
        return new, reward, s.terminated, s.truncated, s.observation

    return jax.jit(step)


def record(steps: int, seed: int) -> list[dict[str, Any]]:
    env = pgx.make(NAME)
    step = make_step(env)
    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    state = jax.jit(env.init)(reset_key)
    out: list[dict[str, Any]] = []
    for i in range(steps):
        key, step_key = jax.random.split(key)
        action = choose_legal(state.legal_action_mask, i + 1000 * seed)
        new, reward, terminated, truncated, final_obs = step(step_key, state, jnp.int32(action))
        out.append(
            {
                "key": raw(step_key),
                "state": [raw(x) for x in state_leaves(state)],
                "action": action,
                "obs": raw(new.observation),
                "next_state": [raw(x) for x in state_leaves(new)],
                "reward": raw(np.float32(reward)),
                "terminated": raw(terminated),
                "truncated": raw(truncated),
                "final_observation": raw(final_obs),
                "discount": None,
            }
        )
        state = new
    return out


def main() -> None:
    data = {
        "jax_version": jax.__version__,
        "pgx_version": importlib.metadata.version("pgx"),
        NAME: record(100, 0),
    }
    path = ROOT / f"crates/ruxla-env/tests/data/pgx_{NAME}.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
