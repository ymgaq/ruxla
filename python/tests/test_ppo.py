"""PureJaxRL's PPO learns the same with the ruxla CartPole as with gymnax's:
the returns of every update agree bit for bit.

A short run (a few updates) of the training of python/examples/ppo_cartpole.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
import pytest

if TYPE_CHECKING:
    from ruxla import Environment

pytest.importorskip("gymnax")
pytest.importorskip("optax")
pytest.importorskip("distrax")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from ppo_cartpole import CONFIG, make_train  # noqa: E402

SHORT = dict(CONFIG, NUM_ENVS=4, NUM_STEPS=64, TOTAL_TIMESTEPS=4 * 64 * 12)


def returns(env: Any, params: Any) -> np.ndarray:
    out = jax.jit(make_train(SHORT, env, params))(jax.random.key(30))
    return np.asarray(out["returns"])


def test_learning_curves_match_gymnax(cartpole: Environment) -> None:
    import gymnax

    genv, gparams = gymnax.make("CartPole-v1")
    theirs = returns(genv, gparams)
    ours = returns(cartpole, cartpole.default_params)
    assert ours.shape == (12,)
    np.testing.assert_array_equal(ours, theirs)
