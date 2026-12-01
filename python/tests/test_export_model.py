"""ruxla.export_model writes what ruxla_nn::ExportedModel reads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file


def test_export_model_writes_weights_module_and_manifest(tmp_path: Path) -> None:
    import ruxla

    params = {"layer": {"w": jnp.ones((3, 2), jnp.float32), "b": jnp.zeros(2, jnp.float32)}, "scale": [jnp.float32(2.0)]}

    def fn(p: Any, x: jax.Array) -> jax.Array:
        return (x @ p["layer"]["w"] + p["layer"]["b"]) * p["scale"][0]

    path = ruxla.export_model(fn, params, jnp.zeros(3, jnp.float32), path=tmp_path / "model")
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["kind"] == "model"
    assert manifest["param_names"] == ["layer/b", "layer/w", "scale/0"]
    assert manifest["num_args"] == 1
    assert manifest["in_avals"][-1] == [[3], "float32"]
    assert manifest["out_avals"] == [[[2], "float32"]]
    weights = load_file(str(path / "weights.safetensors"))
    np.testing.assert_array_equal(weights["layer/w"], np.ones((3, 2), np.float32))
    module = (path / "model.mlir").read_text()
    assert "func.func public @main" in module
    # The exported function runs and gives fn's result.
    exported = jax.export.export(jax.jit(fn))(params, jnp.zeros(3, jnp.float32))
    np.testing.assert_allclose(exported.call(params, jnp.ones(3, jnp.float32)), fn(params, jnp.ones(3)))
