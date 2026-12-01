"""Writes the reference data that checks ruxla's ``jnp::fft`` against JAX:
``crates/ruxla-core/tests/data/jax_fft.json`` (small, committed). Complex
numbers are stored as lists of real and imaginary parts (the FFT does not
compute in XLA's order, so the values are compared with a tolerance).

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_fft_testvectors.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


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
    rng = np.random.default_rng(0)

    def cplx(*shape: int) -> jax.Array:
        return jnp.asarray(rng.uniform(-2, 2, shape) + 1j * rng.uniform(-2, 2, shape), jnp.complex64)

    def real(*shape: int) -> jax.Array:
        return jnp.asarray(rng.uniform(-2, 2, shape), jnp.float32)

    inputs = {
        "z8": cplx(8),
        "r8": real(8),
        "z5": cplx(5),
        "z34": cplx(3, 4),
        "r34": real(3, 4),
        "z234": cplx(2, 3, 4),
        "r234": real(2, 3, 4),
        "z5d": cplx(2, 2, 2, 2, 3),
        "r5d": real(2, 2, 2, 2, 3),
        "h5d": cplx(2, 2, 2, 2, 2),
        "w8": cplx(8),
    }
    i = inputs
    fft = jnp.fft
    out: dict[str, Any] = {k: raw(v) for k, v in inputs.items()}
    cases = {
        "fft": fft.fft(i["z8"]),
        "fft_n6": fft.fft(i["z8"], n=6),
        "fft_n10": fft.fft(i["z8"], n=10),
        "fft_forward": fft.fft(i["z8"], norm="forward"),
        "ifft": fft.ifft(i["z8"]),
        "ifft_ortho": fft.ifft(i["z8"], norm="ortho"),
        "fft_axis0": fft.fft(i["z34"], axis=0),
        "rfft": fft.rfft(i["r8"]),
        "rfft_n5": fft.rfft(i["r8"], n=5),
        "irfft": fft.irfft(i["z5"]),
        "irfft_n7": fft.irfft(i["z5"], n=7),
        "irfft_ortho": fft.irfft(i["z5"], norm="ortho"),
        "fft2": fft.fft2(i["z34"]),
        "ifft2_s": fft.ifft2(i["z34"], s=[2, 5]),
        "rfft2": fft.rfft2(i["r34"]),
        "irfft2": fft.irfft2(i["z34"], s=[3, 4]),
        "fftn": fft.fftn(i["z234"]),
        "fftn_axes": fft.fftn(i["z234"], axes=[0, 2]),
        "ifftn_s_axes": fft.ifftn(i["z234"], s=[3, 2], axes=[1, 0]),
        "rfftn": fft.rfftn(i["r234"]),
        "irfftn": fft.irfftn(i["z234"]),
        "irfftn_s": fft.irfftn(i["z234"], s=[2, 3, 5]),
        "fftn_5d": fft.fftn(i["z5d"]),
        "ifftn_5d": fft.ifftn(i["z5d"]),
        "rfftn_5d": fft.rfftn(i["r5d"]),
        "irfftn_5d": fft.irfftn(i["h5d"], s=[2, 2, 2, 2, 3]),
        "fftfreq_8": fft.fftfreq(8),
        "fftfreq_7": fft.fftfreq(7, 0.5),
        "rfftfreq_8": fft.rfftfreq(8),
        "rfftfreq_7": fft.rfftfreq(7, 0.1),
        "fftshift": fft.fftshift(i["r34"]),
        "ifftshift": fft.ifftshift(i["r34"]),
        "fftshift_axis1": fft.fftshift(i["r234"], axes=[1]),
        "grad_rfft": jax.grad(lambda x: jnp.sum(jnp.abs(fft.rfft(x)) ** 2))(i["r8"]),
        "grad_fft": jax.grad(lambda z: jnp.sum(jnp.real(fft.fft(z) * i["w8"])))(i["z8"]),
        "grad_irfft": jax.grad(lambda z: jnp.sum(fft.irfft(z) * i["r8"]))(i["z5"]),
        "grad_rfft2": jax.grad(lambda x: jnp.sum(jnp.real(fft.rfft2(x)) * jnp.imag(fft.rfft2(x))))(i["r34"]),
    }
    out.update({k: raw(v) for k, v in cases.items()})
    out["jax_version"] = jax.__version__
    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_fft.json"
    path.write_text(json.dumps(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
