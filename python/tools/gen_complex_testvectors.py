"""Writes the reference data that checks ruxla's complex operations and
their derivatives against JAX: ``crates/ruxla-core/tests/data/jax_complex.json``
(small, committed). Complex numbers are stored as lists of real and imaginary
parts (compared with a tolerance).

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_complex_testvectors.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update("jax_enable_x64", True)


def raw(x: Any) -> dict[str, Any]:
    x = np.asarray(x)
    c = x.astype(np.complex128)
    return {
        "dtype": str(x.dtype),
        "shape": list(x.shape),
        "re": [float(v) for v in c.real.ravel()],
        "im": [float(v) for v in c.imag.ravel()],
    }


def main() -> None:
    z = jnp.array([1 + 2j, -0.5 + 0.25j, 3 - 4j, -2 - 1j, 0.1 + 0j, -1.5 + 2.5j], jnp.complex64)
    w = jnp.array([0.5 - 1j, 2 + 0.5j, -1 + 1j, 0.25 + 0.75j, 1.5 - 0.5j, -0.75 - 1.25j], jnp.complex64)
    x = jnp.array([1.5, -2.0, 0.25, 3.0, -0.5, 0.0], jnp.float32)
    y = jnp.array([-1.0, 0.5, 2.0, -0.25, 1.0, 4.0], jnp.float32)
    z128 = z.astype(jnp.complex128)
    a = z.reshape(2, 3)
    b = w.reshape(3, 2)

    def loss_abs(z: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(z * z + 1))

    def loss_exp(z: jax.Array) -> jax.Array:
        return jnp.sum(jnp.real(jnp.exp(z) * w))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        to_real = z.astype(jnp.float32)
    out: dict[str, Any] = {
        "z": raw(z),
        "w": raw(w),
        "x": raw(x),
        "y": raw(y),
        "abs": raw(jnp.abs(z)),
        "angle": raw(jnp.angle(z)),
        "real": raw(jnp.real(z)),
        "imag": raw(jnp.imag(z)),
        "conj": raw(jnp.conj(z)),
        "exp": raw(jnp.exp(z)),
        "expm1": raw(jnp.expm1(z)),
        "log": raw(jnp.log(z)),
        "log1p": raw(jnp.log1p(z)),
        "sqrt": raw(jnp.sqrt(z)),
        "rsqrt": raw(lax.rsqrt(z)),
        "sin": raw(jnp.sin(z)),
        "cos": raw(jnp.cos(z)),
        "tan": raw(jnp.tan(z)),
        "tanh": raw(jnp.tanh(z)),
        "logistic": raw(lax.logistic(z)),
        "sign": raw(jnp.sign(z)),
        "square": raw(jnp.square(z)),
        "mul": raw(z * w),
        "div": raw(z / w),
        "pow": raw(jnp.power(z, w)),
        "complex": raw(lax.complex(x, y)),
        "sum": raw(jnp.sum(z)),
        "matmul": raw(jnp.matmul(a, b)),
        "to_real": raw(to_real),
        "to_complex": raw(x.astype(jnp.complex64)),
        "exp128": raw(jnp.exp(z128)),
        "abs128": raw(jnp.abs(z128)),
        "grad_abs": raw(jax.grad(loss_abs)(z)),
        "grad_exp": raw(jax.grad(loss_exp)(z)),
        "jvp_sin": raw(jax.jvp(lambda z: jnp.sin(z) * z, (z,), (w,))[1]),
    }
    out["jax_version"] = jax.__version__
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_complex.json"
    path.write_text(json.dumps(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
