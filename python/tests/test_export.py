"""``ruxla.export`` (``python -m ruxla.export``) writes environments that
``ruxla-build`` and ``ruxla.compile_env`` read."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("gymnax")

from ruxla import export  # noqa: E402


def test_export_envs_writes_the_files(tmp_path: Path) -> None:
    (d,) = export.export_envs(["gymnax:CartPole-v1"], out=tmp_path, steps=3, rollout_steps=5, verbose=False)
    assert d == tmp_path / "gymnax_cartpole_v1"
    for f in ["manifest.json", "reset.json", "step.json", "trajectory.json", "rollout.json"]:
        assert (d / f).is_file(), f
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["action_space"] == {"kind": "discrete", "n": 2}
    assert len(json.loads((d / "trajectory.json").read_text())["steps"]) == 3


def test_module_names() -> None:
    assert export.module_name("gymnax", "CartPole-v1") == "gymnax_cartpole_v1"
    assert export.module_name("pgx", "go_9x9") == "pgx_go_9x9"


def test_command_line_rejects_unknown_libraries(tmp_path: Path) -> None:
    r = subprocess.run(
        [sys.executable, "-m", "ruxla.export", "--out", str(tmp_path), "nope:x"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(Path(export.__file__).parents[2]), "JAX_PLATFORMS": "cpu", "PATH": ""},
    )
    assert r.returncode == 1
    assert "unknown library 'nope'" in r.stderr
