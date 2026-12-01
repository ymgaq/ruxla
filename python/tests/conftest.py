"""Shared fixtures of the tests of the Python package.

The tests need the extension module (``maturin develop``) and cargo, which
writes the environment packages they load. JAX gets four CPU devices so that
``pmap`` and ``shard_map`` can be tested on any machine.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

# Must be set before JAX is imported.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest  # noqa: E402

if TYPE_CHECKING:
    from ruxla import Environment

ROOT = Path(__file__).resolve().parents[2]


def export(tmp_path_factory: pytest.TempPathFactory, name: str) -> Path:
    """Writes an environment package with the Rust example ``export_env``."""
    path = tmp_path_factory.mktemp("packages") / f"{name}.ruxlapkg"
    subprocess.run(
        ["cargo", "run", "-q", "-p", "ruxla-env", "--example", "export_env", "--", name, str(path)],
        cwd=ROOT,
        check=True,
    )
    return path


@pytest.fixture(scope="session")
def cartpole(tmp_path_factory: pytest.TempPathFactory) -> Environment:
    import ruxla

    return ruxla.load_env(export(tmp_path_factory, "cartpole"))

