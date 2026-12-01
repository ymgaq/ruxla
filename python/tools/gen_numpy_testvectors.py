"""Writes the reference data that checks ruxla's ``jnp`` functions against
JAX: ``crates/ruxla-core/tests/data/jax_numpy.json`` (small, committed). Floats
are stored as their bits, not their values, so that NaN and -0 are compared
too.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_numpy_testvectors.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def raw(x: Any) -> dict[str, Any]:
    x = np.asarray(x)
    if x.dtype == np.float32:
        bits = x.view(np.uint32)
    elif x.dtype == np.float16:
        bits = x.view(np.uint16)
    elif x.dtype == np.bool_:
        bits = x.astype(np.uint8)
    else:
        bits = x
    return {"dtype": str(x.dtype), "shape": list(x.shape), "bits": [int(b) for b in bits.ravel()]}


def main() -> None:
    nan, inf = float("nan"), float("inf")
    x = jnp.array([[1.5, -2.5, nan], [0.5, inf, -0.0]], jnp.float32)
    y = jnp.array([[1.5, -2.5, 4.0], [0.5, -1.0, 3.0]], jnp.float32)
    halves = jnp.array([-2.5, -0.5, 0.5, 1.5, 2.5, -0.0], jnp.float32)
    a = jnp.array([-7, 7, -7, 7, 0, 5], jnp.int32)
    b = jnp.array([2, 2, -2, -2, 3, -5], jnp.int32)
    m = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], jnp.float32)
    # Longer than the blocks (16) into which XLA rewrites long scans on CPU.
    # Divided on the host: XLA would multiply by the reciprocal instead.
    c = jnp.asarray((np.arange(40) * 7 % 11 - 5).astype(np.float32) / np.float32(3.0))
    ties = jnp.array([1, 3, 3, 1, 2], jnp.int32)
    out: dict[str, Any] = {
        "x": raw(x),
        "y": raw(y),
        "sum_y_0": raw(jnp.sum(y, 0)),
        "sum_y_1": raw(jnp.sum(y, 1)),
        "sum_y_all": raw(jnp.sum(y)),
        "mean_y_all": raw(jnp.mean(y)),
        "mean_y_neg1": raw(jnp.mean(y, -1)),
        "mean_f16_ones": raw(jnp.mean(jnp.ones(70000, jnp.float16))),
        "max_x_1": raw(jnp.max(x, 1)),
        "min_x_0": raw(jnp.min(x, 0)),
        "argmax_x_neg1": raw(jnp.argmax(x, -1)),
        "argmin_y_0": raw(jnp.argmin(y, 0)),
        "clip_x": raw(jnp.clip(x, -1.0, 1.0)),
        "where_x": raw(jnp.where(x > 0, x, 0.0)),
        "round_halves": raw(jnp.round(halves)),
        "floor_halves": raw(jnp.floor(halves)),
        "ceil_halves": raw(jnp.ceil(halves)),
        "sign_x": raw(jnp.sign(x)),
        "abs_x": raw(jnp.abs(x)),
        "isfinite_x": raw(jnp.isfinite(x)),
        "floor_divide_ab": raw(jnp.floor_divide(a, b)),
        "fmod_ab": raw(jnp.fmod(a, b)),
        "maximum_bcast": raw(jnp.maximum(jnp.array([1.0, 5.0, nan], jnp.float32), jnp.array([[2.0], [4.0]], jnp.float32))),
        "stack_scalars": raw(jnp.stack([jnp.float32(1.0), jnp.float32(2.0), jnp.float32(3.0)])),
        "stack_axis1": raw(jnp.stack([m, m * 2], 1)),
        "matmul_m_mT": raw(m @ m.T),
        "matmul_v_m": raw(jnp.array([1.0, -1.0], jnp.float32) @ m),
        "exp_y": raw(jnp.exp(y)),
        "tanh_y": raw(jnp.tanh(y)),
        "log_abs_y": raw(jnp.log(jnp.abs(y))),
        "expand_dims_m_1": raw(jnp.expand_dims(m, 1)),
        "concatenate_m_0": raw(jnp.concatenate([m, m], 0)),
        "cumsum_y_0": raw(jnp.cumsum(y, 0)),
        "cumsum_y_none": raw(jnp.cumsum(y)),
        "cumsum_x_neg1": raw(jnp.cumsum(x, -1)),
        "cumprod_y_1": raw(jnp.cumprod(y, 1)),
        "cumsum_c": raw(lax.cumsum(c)),
        "cumsum_c_reverse": raw(lax.cumsum(c, reverse=True)),
        "cumprod_c_reverse": raw(lax.cumprod(c, reverse=True)),
        "cummax_x_1": raw(lax.cummax(x, 1)),
        "cummin_x_0_reverse": raw(lax.cummin(x, 0, reverse=True)),
        "cumlogsumexp_c": raw(lax.cumlogsumexp(c)),
        "top_k_x_values": raw(lax.top_k(x, 2)[0]),
        "top_k_x_indices": raw(lax.top_k(x, 2)[1]),
        "top_k_ties_indices": raw(lax.top_k(ties, 3)[1]),
    }
    out["jax_version"] = jax.__version__
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_numpy.json"
    path.write_text(json.dumps(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
