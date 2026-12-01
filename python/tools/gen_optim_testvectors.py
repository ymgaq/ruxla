"""Writes the reference data that checks ruxla's optimizers
(``ruxla_nn::optim``) against Optax: ``crates/ruxla-nn/tests/data/optax.json``
(small, committed). For each optimizer, it records the initial parameters and,
at each step, the gradients and the updated parameters. As in training, the
updates are jitted and run by XLA (eagerly, ``decay ** count`` with a concrete
``count`` becomes repeated multiplication and changes the values). Floats are
stored as their bits.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_optim_testvectors.py
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax


def raw(x: Any) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    return {"shape": list(x.shape), "bits": [int(b) for b in x.view(np.uint32).ravel()]}


def record(name: str, tx: Any, steps: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    params = (
        jnp.asarray(rng.normal(size=(3, 4)), jnp.float32),
        jnp.asarray(rng.normal(size=(4,)), jnp.float32),
        jnp.asarray(rng.normal(), jnp.float32),
    )
    state = tx.init(params)
    update = jax.jit(tx.update)
    apply = jax.jit(optax.apply_updates)
    out: dict[str, Any] = {"name": name, "params": [raw(p) for p in params], "steps": []}
    for i in range(steps):
        # Large gradients on some steps, so that clipping applies.
        scale = 3.0 if i % 2 else 0.05
        grads = tuple(jnp.asarray(rng.normal(size=p.shape) * scale, jnp.float32) for p in params)
        updates, state = update(grads, state, params)
        params = apply(params, updates)
        out["steps"].append({"grads": [raw(g) for g in grads], "params": [raw(p) for p in params]})
    return out


def main() -> None:
    cases = [
        record("sgd", optax.sgd(0.1), 4, 0),
        record("adam", optax.adam(1e-3), 6, 1),
        record(
            "clip_adam_schedule",
            optax.chain(
                optax.clip_by_global_norm(0.5),
                optax.adam(optax.linear_schedule(2.5e-4, 0.0, 4), eps=1e-5),
            ),
            6,
            2,
        ),
    ]
    data = {"optax": importlib.metadata.version("optax"), "jax": jax.__version__, "cases": cases}
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-nn/tests/data/optax.json"
    path.write_text(json.dumps(data) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
