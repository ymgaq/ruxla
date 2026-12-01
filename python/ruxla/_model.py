"""Writing JAX models for Rust.

``export_model`` writes a directory that ``ruxla_nn::ExportedModel`` reads:

- ``weights.safetensors``: the parameters, named by their path in the tree
  (``params/Dense_0/kernel``), which Rust layers written like the Flax model
  load;
- ``model.mlir``: the function exported with ``jax.export``, taking the
  parameters (in the order of the tree's leaves) and then the other
  arguments, which Rust calls through ``extern_call`` (method 2);
- ``manifest.json``: the order of the parameters and the types of the
  function.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np

SCHEMA_VERSION = 1


def _path_name(path: Sequence[Any]) -> str:
    parts = []
    for k in path:
        if isinstance(k, jax.tree_util.DictKey):
            parts.append(str(k.key))
        elif isinstance(k, jax.tree_util.SequenceKey):
            parts.append(str(k.idx))
        elif isinstance(k, jax.tree_util.GetAttrKey):
            parts.append(k.name)
        else:
            parts.append(str(k))
    return "/".join(parts)


def export_model(fn: Callable[..., Any], params: Any, *example_args: Any, path: str | Path) -> Path:
    """Writes ``fn(params, *args)`` and its parameters for Rust.

    ``example_args`` give the shapes and types of the other arguments (arrays
    or ``jax.ShapeDtypeStruct``). Returns the directory.
    """
    from safetensors.numpy import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    names = [_path_name(p) for p, _ in leaves]
    if len(set(names)) != len(names):
        raise ValueError("the parameter tree has repeated paths")
    save_file({n: np.asarray(x) for n, (_, x) in zip(names, leaves)}, str(path / "weights.safetensors"))

    spec = lambda x: jax.ShapeDtypeStruct(np.shape(x), x.dtype)  # noqa: E731
    exported = jax.export.export(jax.jit(fn))(
        jax.tree.map(spec, params), *[spec(a) for a in example_args]
    )
    (path / "model.mlir").write_text(exported.mlir_module())
    # The VJP, with which Rust differentiates the model (`ExternFn::with_vjp`);
    # functions that JAX cannot differentiate are written without it.
    try:
        (path / "model_vjp.mlir").write_text(exported.vjp().mlir_module())
    except Exception:  # noqa: BLE001
        (path / "model_vjp.mlir").unlink(missing_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "model",
        "param_names": names,
        "num_args": len(example_args),
        "in_avals": [[list(a.shape), str(a.dtype)] for a in exported.in_avals],
        "out_avals": [[list(a.shape), str(a.dtype)] for a in exported.out_avals],
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return path
