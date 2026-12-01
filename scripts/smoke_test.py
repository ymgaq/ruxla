"""Checks an installed ruxla wheel: steps a VecEnv with step and step_into,
without importing JAX (used by CI and the release workflow on every
platform).

    python scripts/smoke_test.py
"""

import sys

import numpy as np

import ruxla


def main() -> None:
    n = 16
    envs = ruxla.VecEnv("Breakout-MinAtar", num_envs=n, seed=0)
    other = ruxla.VecEnv("Breakout-MinAtar", num_envs=n, seed=0, num_threads=1)
    np.testing.assert_array_equal(envs.reset(), other.reset())
    obs = np.zeros((n, *envs.obs_shape), np.float32)
    reward = np.zeros(n, np.float32)
    terminated = np.zeros(n, np.bool_)
    truncated = np.zeros(n, np.bool_)
    rng = np.random.default_rng(0)
    ended = 0
    for _ in range(500):
        actions = rng.integers(0, envs.num_actions, n, dtype=np.int32)
        expected = envs.step(actions)
        other.step_into(actions, obs, reward, terminated, truncated)
        np.testing.assert_array_equal(expected[0], obs)
        np.testing.assert_array_equal(expected[1], reward)
        np.testing.assert_array_equal(expected[2], terminated)
        ended += int(terminated.sum())
    assert ended > 0, "no episode ended"
    assert "jax" not in sys.modules, "ruxla.VecEnv imported JAX"
    print(f"{envs!r}: {ended} episodes, {ruxla.__file__}")


if __name__ == "__main__":
    main()
