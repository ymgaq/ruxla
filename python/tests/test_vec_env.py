"""``ruxla.VecEnv``: the native environments with NumPy arrays.

The trajectories must be those of gymnax with the keys of the Rust
``VecEnv`` (environment ``i`` starts from ``fold_in(key(seed), i)``, splits
it for its first reset, and splits its key at every step). Breakout only
has integers and booleans, so it must agree exactly; CartPole agrees within
the last bits of floats (libm's and XLA's ``sin`` and ``cos`` differ, and XLA
fuses multiplications and additions).
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import ruxla


def gymnax_rollout(name: str, seed: int, actions: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Runs gymnax with the keys of ``VecEnv``: returns the initial
    observations and, for every step, ``(obs, reward, terminated, truncated,
    final_observation)``."""
    import jax
    import jax.numpy as jnp

    gymnax = pytest.importorskip("gymnax")
    genv, params = gymnax.make(name)
    n = actions.shape[1]
    root = jax.random.key(seed)
    keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(jnp.arange(n, dtype=jnp.uint32))

    def split(keys: jax.Array) -> tuple[jax.Array, jax.Array]:
        both = jax.vmap(jax.random.split)(keys)
        return both[:, 0], both[:, 1]

    @jax.jit
    def run(keys: jax.Array, actions: jax.Array) -> tuple[jax.Array, Any]:
        keys, reset_keys = split(keys)
        obs0, states = jax.vmap(genv.reset, in_axes=(0, None))(reset_keys, params)

        def body(carry: tuple[jax.Array, Any], a: jax.Array) -> tuple[tuple[jax.Array, Any], tuple[Any, ...]]:
            keys, states = carry
            keys, step_keys = split(keys)
            obs, states, reward, terminated, truncated, info = jax.vmap(genv.step, in_axes=(0, 0, 0, None))(
                step_keys, states, a, params
            )
            return (keys, states), (obs, reward, terminated, truncated, info["final_observation"])

        return obs0, jax.lax.scan(body, (keys, states), actions)[1]

    obs0, steps = run(keys, jnp.asarray(actions))
    return np.asarray(obs0), [np.asarray(x) for x in steps]


def ruxla_rollout(
    name: str, seed: int, actions: np.ndarray, num_threads: int | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    envs = ruxla.VecEnv(name, actions.shape[1], seed, num_threads)
    obs0 = envs.reset()
    steps = [envs.step(a) for a in actions]
    stacked = [np.stack([s[k] for s in steps]) for k in range(4)]
    stacked.append(np.stack([s[4]["final_observation"] for s in steps]))
    return obs0, stacked


def random_actions(num_actions: int, steps: int, n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, num_actions, (steps, n), dtype=np.int32)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_cartpole_matches_gymnax(num_threads: int) -> None:
    actions = random_actions(2, 400, 32)
    obs0, ours = ruxla_rollout("CartPole-v1", 5, actions, num_threads)
    gobs0, theirs = gymnax_rollout("CartPole-v1", 5, actions)
    # XLA fuses the scaling of `uniform` in the reset, too.
    np.testing.assert_allclose(obs0, gobs0, rtol=1e-5, atol=1e-8)
    obs, reward, terminated, truncated, final_obs = ours
    gobs, greward, gterminated, gtruncated, gfinal_obs = theirs
    np.testing.assert_array_equal(reward, greward)
    np.testing.assert_array_equal(terminated, gterminated)
    np.testing.assert_array_equal(truncated, gtruncated)
    np.testing.assert_allclose(obs, gobs, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(final_obs, gfinal_obs, rtol=1e-4, atol=1e-5)
    assert terminated.sum() > 100


@pytest.mark.parametrize("num_threads", [1, 4])
def test_breakout_matches_gymnax(num_threads: int) -> None:
    # MinAtar has only integers and booleans: the trajectories agree exactly.
    actions = random_actions(3, 300, 16)
    obs0, ours = ruxla_rollout("Breakout-MinAtar", 6, actions, num_threads)
    gobs0, theirs = gymnax_rollout("Breakout-MinAtar", 6, actions)
    np.testing.assert_array_equal(obs0, gobs0)
    for x, y in zip(ours, theirs):
        np.testing.assert_array_equal(x, y.astype(x.dtype))
    # Episodes end and reset.
    assert ours[2].sum() > 0


def test_acrobot_matches_gymnax() -> None:
    # Within the last bits of floats (libm's and XLA's `cos` differ). Acrobot
    # is chaotic, so the differences grow; a few steps are compared.
    actions = random_actions(3, 40, 16)
    obs0, ours = ruxla_rollout("Acrobot-v1", 4, actions, 4)
    gobs0, theirs = gymnax_rollout("Acrobot-v1", 4, actions)
    np.testing.assert_allclose(obs0, gobs0, rtol=1e-5, atol=1e-7)
    obs, reward, terminated, truncated, final_obs = ours
    gobs, greward, gterminated, gtruncated, gfinal_obs = theirs
    np.testing.assert_array_equal(reward, greward)
    np.testing.assert_array_equal(terminated, gterminated)
    np.testing.assert_array_equal(truncated, gtruncated)
    np.testing.assert_allclose(obs, gobs, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(final_obs, gfinal_obs, rtol=1e-4, atol=1e-5)


def continuous_actions(envs: ruxla.VecEnv, steps: int, seed: int = 0) -> np.ndarray:
    """Uniform actions in the action space widened by a quarter on each side
    (the environments clip them as gymnax does)."""
    space: tuple[Any, ...] = envs.action_space
    kind, low, high, shape = space
    assert kind == "box"
    low = np.asarray(low, np.float32).reshape(shape)
    high = np.asarray(high, np.float32).reshape(shape)
    width = high - low
    rng = np.random.default_rng(seed)
    return rng.uniform(low - width / 4, high + width / 4, (steps, envs.num_envs, *shape)).astype(np.float32)


# The environments with continuous actions and the number of steps compared:
# past a time limit, but not so long that the differences in the last bits
# grow too much (the pendulum amplifies them).
CONTINUOUS = [("Pendulum-v1", 205)]


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("name, steps", CONTINUOUS)
def test_continuous_matches_gymnax(name: str, steps: int, compiled: bool) -> None:
    # Within the last bits of floats (libm's and XLA's `sin`, `cos`, and
    # `exp` differ, and XLA fuses multiplications and additions), over enough
    # steps for a time limit.
    envs = ruxla.VecEnv(name, 8, 7, 2, compiled=compiled)
    assert envs.continuous and envs.action_dtype == np.float32
    actions = continuous_actions(envs, steps)
    obs0 = envs.reset()
    results = [envs.step(a) for a in actions]
    ours = [np.stack([s[k] for s in results]) for k in range(4)]
    ours.append(np.stack([s[4]["final_observation"] for s in results]))
    gobs0, theirs = gymnax_rollout(name, 7, actions)
    np.testing.assert_allclose(obs0, gobs0, rtol=1e-5, atol=1e-6)
    obs, reward, terminated, truncated, final_obs = ours
    gobs, greward, gterminated, gtruncated, gfinal_obs = theirs
    np.testing.assert_array_equal(terminated, gterminated)
    np.testing.assert_array_equal(truncated, gtruncated)
    np.testing.assert_allclose(reward, greward, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(obs, gobs, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(final_obs, gfinal_obs, rtol=1e-4, atol=1e-4)


def test_final_observation() -> None:
    envs = ruxla.VecEnv("CartPole-v1", 64, 0)
    envs.reset()
    ended = 0
    for _ in range(100):
        obs, _, terminated, truncated, info = envs.step(np.ones(64, np.int32))
        final = info["final_observation"]
        done = terminated | truncated
        # Where the episode goes on, the final observation is the next one;
        # where it ended, it is outside the bounds and `obs` is a fresh start.
        np.testing.assert_array_equal(final[~done], obs[~done])
        assert np.all(np.abs(obs[done]) <= 0.05)
        assert np.all((np.abs(final[done][:, 0]) > 2.4) | (np.abs(final[done][:, 2]) > 0.2094))
        ended += int(done.sum())
    assert ended > 0


@pytest.mark.parametrize(
    ("name", "compiled"),
    [("CartPole-v1", True), ("CartPole-v1", False), ("Breakout-MinAtar", True), ("Pendulum-v1", True)],
)
def test_step_into_matches_step(name: str, compiled: bool) -> None:
    n, steps = 16, 300
    a = ruxla.VecEnv(name, n, 7, num_threads=3, compiled=compiled)
    b = ruxla.VecEnv(name, n, 7, num_threads=2, compiled=compiled)
    np.testing.assert_array_equal(a.reset(), b.reset())
    obs = np.zeros((n, *b.obs_shape), np.float32)
    reward = np.zeros(n, np.float32)
    terminated = np.zeros(n, np.bool_)
    truncated = np.zeros(n, np.bool_)
    actions = (
        continuous_actions(a, steps)
        if a.continuous
        else random_actions(a.num_actions, steps, n, seed=2)
    )
    ended = 0
    for t in range(steps):
        x = a.step(actions[t])
        b.step_into(actions[t], obs, reward, terminated, truncated)
        np.testing.assert_array_equal(x[0], obs)
        np.testing.assert_array_equal(x[1], reward)
        np.testing.assert_array_equal(x[2], terminated)
        np.testing.assert_array_equal(x[3], truncated)
        ended += int((terminated | truncated).sum())
    assert ended > 0


def test_step_into_writes_in_place_and_checks_its_arrays() -> None:
    n = 4
    envs = ruxla.VecEnv("CartPole-v1", n)
    envs.reset()
    obs = np.zeros((n, 4), np.float32)
    reward = np.zeros(n, np.float32)
    terminated = np.zeros(n, np.bool_)
    truncated = np.zeros(n, np.bool_)
    ptr = obs.ctypes.data
    envs.step_into(np.ones(n, np.int32), obs, reward, terminated, truncated)
    assert obs.ctypes.data == ptr and np.all(reward == 1) and np.any(obs != 0)
    # A flat observation buffer of the right size works too.
    flat = np.zeros(n * 4, np.float32)
    envs.step_into([0, 1, 0, 1], flat, reward, terminated, truncated)
    with pytest.raises(TypeError):
        envs.step_into([0] * n, obs.astype(np.float64), reward, terminated, truncated)
    with pytest.raises(TypeError):
        envs.step_into([0] * n, obs, reward, terminated.astype(np.int8), truncated)
    with pytest.raises(ValueError, match="elements"):
        envs.step_into([0] * n, np.zeros((n, 5), np.float32), reward, terminated, truncated)
    with pytest.raises(ValueError, match="elements"):
        envs.step_into([0] * n, obs, np.zeros(n + 1, np.float32), terminated, truncated)
    with pytest.raises((TypeError, ValueError)):
        envs.step_into([0] * n, np.zeros((n, 8), np.float32)[:, ::2], reward, terminated, truncated)
    with pytest.raises(ValueError, match="out of range"):
        envs.step_into([0, 1, 2, 0], obs, reward, terminated, truncated)


def test_results_do_not_depend_on_threads() -> None:
    actions = random_actions(3, 50, 100, seed=1)
    _, a = ruxla_rollout("Breakout-MinAtar", 0, actions, num_threads=1)
    _, b = ruxla_rollout("Breakout-MinAtar", 0, actions, num_threads=7)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_reset() -> None:
    envs = ruxla.VecEnv("CartPole-v1", 8, 4)
    first = envs.reset()
    assert first.shape == (8, 4) and first.dtype == np.float32
    envs.step(np.zeros(8, np.int32))
    np.testing.assert_array_equal(envs.reset(seed=4), first)
    other = envs.reset()
    assert not np.array_equal(other, first)
    np.testing.assert_array_equal(ruxla.VecEnv("CartPole-v1", 8, 9).reset(), envs.reset(seed=9))


def test_attributes_and_arrays() -> None:
    envs = ruxla.VecEnv("breakout", 3, 0, num_threads=2)
    assert envs.name == "Breakout-MinAtar"
    assert (envs.num_envs, envs.num_actions, envs.obs_shape, envs.num_threads) == (3, 3, (10, 10, 4), 2)
    assert envs.obs_dtype == np.float32 and envs.action_dtype == np.int32
    envs.num_threads = 1
    assert envs.num_threads == 1
    envs.reset()
    obs, reward, terminated, truncated, info = envs.step([0, 1, 2])
    assert obs.shape == (3, 10, 10, 4) and obs.dtype == np.float32
    assert reward.shape == (3,) and reward.dtype == np.float32
    assert terminated.dtype == np.bool_ and truncated.dtype == np.bool_
    # Each observation has one paddle (channel 0) and one ball (channel 1).
    assert np.all(obs[..., 0].sum(axis=(1, 2)) == 1)
    assert np.all(obs[..., 1].sum(axis=(1, 2)) == 1)
    # Every step returns new arrays.
    obs2 = envs.step(np.array([1, 1, 1], np.int64))[0]
    assert not np.shares_memory(obs, obs2)


def test_errors() -> None:
    with pytest.raises(ValueError, match="unknown environment"):
        ruxla.VecEnv("NoSuchEnv-v0", 2)
    with pytest.raises(ValueError, match="positive"):
        ruxla.VecEnv("CartPole-v1", 0)
    envs = ruxla.VecEnv("CartPole-v1", 2)
    with pytest.raises(ValueError, match="expected 2 actions"):
        envs.step([0, 1, 0])
    with pytest.raises(ValueError, match="out of range"):
        envs.step([0, 2])
    with pytest.raises(ValueError, match="out of range"):
        envs.step([-1, 0])


def test_does_not_import_jax() -> None:
    code = (
        "import sys, ruxla\n"
        "envs = ruxla.VecEnv('CartPole-v1', 4)\n"
        "envs.reset(); envs.step([0, 1, 0, 1])\n"
        "assert 'jax' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_gymnasium_vector_env() -> None:
    gymnasium = pytest.importorskip("gymnasium")
    from ruxla.gymnasium import VectorEnv

    envs = VectorEnv("CartPole-v1", num_envs=16, seed=0)
    assert isinstance(envs, gymnasium.vector.VectorEnv)
    assert envs.metadata["autoreset_mode"] == gymnasium.vector.AutoresetMode.SAME_STEP
    assert envs.single_action_space == gymnasium.spaces.Discrete(2)
    assert envs.observation_space.shape == (16, 4)
    obs, info = envs.reset(seed=3)
    assert info == {}
    assert obs in envs.observation_space
    np.testing.assert_array_equal(obs, ruxla.VecEnv("CartPole-v1", 16, 3).reset())
    envs.action_space.seed(0)
    ended = 0
    for _ in range(200):
        obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
        assert obs in envs.observation_space
        done = terminated | truncated
        if done.any():
            np.testing.assert_array_equal(info["_final_obs"], done)
            for i in range(16):
                assert (info["final_obs"][i] is not None) == done[i]
                if done[i]:
                    assert info["final_obs"][i] in envs.single_observation_space
            ended += done.sum()
        else:
            assert "final_obs" not in info
    assert ended > 0
    envs.close()

    breakout = VectorEnv("Breakout-MinAtar", num_envs=2)
    assert breakout.single_observation_space.shape == (10, 10, 4)
    assert breakout.reset()[0] in breakout.observation_space


def test_imported_jax_environment_if_built() -> None:
    """With the extension built with the feature ``jax-envs`` (and gymnax's
    CartPole exported at build time), ``VecEnv`` runs the environment imported
    from JAX by its module name, with the same trajectories as the CartPole
    written in Rust."""
    try:
        envs = ruxla.VecEnv("gymnax_cartpole_v1", 8, seed=0)
    except ValueError:
        pytest.skip("the extension was built without the imported environment")
    ours = ruxla.VecEnv("CartPole-v1", 8, seed=0)
    np.testing.assert_allclose(envs.reset(), ours.reset(), rtol=1e-5, atol=1e-7)
    actions = random_actions(2, 100, 8)
    for a in actions:
        obs, reward, terminated, truncated, info = envs.step(a)
        obs2, reward2, terminated2, truncated2, _ = ours.step(a)
        assert obs.shape == (8, 4) and info["final_observation"].shape == (8, 4)
        np.testing.assert_array_equal(terminated, terminated2)
        np.testing.assert_allclose(obs, obs2, rtol=1e-4, atol=1e-5)
