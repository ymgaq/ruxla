"""Writes the reference data of the test that differentiates a function
exported with ``jax.export`` and its VJP (``Exported.vjp()``) through Rust's
``ExternFn``: ``crates/ruxla-core/tests/data/jax_extern.json`` (small,
committed). It records the modules of ``f(w, x) = tanh(x @ w)`` and of its VJP,
the inputs, and the value and gradient of ``sum(f)``. Floats are stored as
their bits.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_extern_testvectors.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def raw(x: Any) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    return {"shape": list(x.shape), "bits": [int(b) for b in x.view(np.uint32).ravel()]}


def main() -> None:
    f = lambda w, x: jnp.tanh(x @ w)  # noqa: E731
    rng = np.random.default_rng(0)
    w = jnp.asarray(rng.normal(size=(3, 2)), jnp.float32)
    x = jnp.asarray(rng.normal(size=(4, 3)), jnp.float32)
    exported = jax.export.export(jax.jit(f))(w, x)
    loss = lambda w, x: jnp.sum(f(w, x))  # noqa: E731
    value, (gw, gx) = jax.value_and_grad(loss, argnums=(0, 1))(w, x)
    data = {
        "jax": jax.__version__,
        "module": exported.mlir_module(),
        "vjp_module": exported.vjp().mlir_module(),
        "w": raw(w),
        "x": raw(x),
        "value": raw(value),
        "grad_w": raw(gw),
        "grad_x": raw(gx),
    }
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_extern.json"
    path.write_text(json.dumps(data) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
