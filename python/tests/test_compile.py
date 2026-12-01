"""``ruxla.compile_env`` builds exported environments into a shared library
with cargo and ``ruxla.VecEnv`` steps them. It compiles Rust (minutes the
first time), so it runs only with ``RUXLA_TEST_COMPILE=1`` and ``cargo``."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUXLA_TEST_COMPILE") != "1" or shutil.which("cargo") is None,
    reason="set RUXLA_TEST_COMPILE=1 (needs cargo) to compile environments",
)

pytest.importorskip("gymnax")

import ruxla  # noqa: E402


@pytest.fixture(scope="module")
def exports(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("exports")
    ruxla.export.export_envs(["gymnax:CartPole-v1", "pgx:tic_tac_toe"], out=out, steps=3, rollout_steps=0, verbose=False)
    return out


@pytest.fixture(scope="module")
def compiled(exports: Path) -> ruxla.CompiledEnvs:
    return ruxla.compile_env(exports)


def test_modules(compiled: ruxla.CompiledEnvs) -> None:
    assert compiled.modules == ["gymnax_cartpole_v1", "pgx_tic_tac_toe"]
    with pytest.raises(ValueError, match="name one of"):
        compiled.vec_env()


def test_matches_the_reference_cartpole(compiled: ruxla.CompiledEnvs) -> None:
    n = 16
    imported = compiled.vec_env("gymnax_cartpole_v1", num_envs=n, seed=3)
    reference = ruxla.VecEnv("CartPole-v1", num_envs=n, seed=3)
    assert imported.obs_shape == reference.obs_shape == (4,)
    assert imported.action_space == ("discrete", 2)
    np.testing.assert_allclose(imported.reset(), reference.reset(), rtol=1e-5, atol=1e-6)
    rng = np.random.default_rng(0)
    for _ in range(100):
        actions = rng.integers(0, 2, n).astype(np.int32)
        a = imported.step(actions)
        b = reference.step(actions)
        np.testing.assert_allclose(a[0], b[0], rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2] | a[3], b[2] | b[3])


def test_legal_action_masks(compiled: ruxla.CompiledEnvs) -> None:
    env = ruxla.VecEnv("pgx_tic_tac_toe", num_envs=4, library=compiled.path)
    mask = env.legal_action_mask()
    assert mask is not None and mask.shape == (4, 9) and mask.all()
    with pytest.raises(ValueError):
        ruxla.VecEnv("nope", num_envs=1, library=compiled)


def test_second_call_loads_without_building(compiled: ruxla.CompiledEnvs, exports: Path) -> None:
    t0 = time.time()
    again = ruxla.compile_env(exports)
    assert time.time() - t0 < 5
    assert again.path == compiled.path
