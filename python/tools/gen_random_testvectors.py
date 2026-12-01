"""Writes the reference data that checks that ruxla's random numbers match
JAX's bit for bit: ``crates/ruxla-core/tests/data/jax_random.json`` (small,
committed). Floats are stored as their bits (``uint32`` / ``uint64``), not
their values, so that they compare exactly.

Usage::

    JAX_PLATFORMS=cpu python python/tools/gen_random_testvectors.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def raw(x: Any) -> dict[str, Any]:
    """An array as its dtype, shape, and the integers of its bits."""
    x = np.asarray(x)
    if x.dtype == np.float64:
        bits = x.view(np.uint64)
    elif x.dtype == np.float32:
        bits = x.view(np.uint32)
    elif x.dtype == np.float16 or x.dtype == jnp.bfloat16:
        bits = x.view(np.uint16)
    elif x.dtype == np.bool_:
        bits = x.astype(np.uint8)
    else:
        bits = x
    return {"dtype": str(x.dtype), "shape": list(x.shape), "bits": [int(b) for b in bits.ravel()]}


def key_data(k: jax.Array) -> dict[str, Any]:
    return raw(jax.random.key_data(k))


def main() -> None:
    out: dict[str, Any] = {"jax_version": jax.__version__}
    k42 = jax.random.key(42)
    out["key_0"] = key_data(jax.random.key(0))
    out["key_42"] = key_data(k42)
    out["key_neg7"] = key_data(jax.random.key(-7))
    out["split_42_3"] = key_data(jax.random.split(k42, 3))
    out["fold_in_42_7"] = key_data(jax.random.fold_in(k42, 7))
    out["bits_1_5"] = raw(jax.random.bits(jax.random.key(1), (5,)))
    out["bits_1_2x3"] = raw(jax.random.bits(jax.random.key(1), (2, 3)))
    out["bits_1_scalar"] = raw(jax.random.bits(jax.random.key(1), ()))
    out["uniform_1_5_f32"] = raw(jax.random.uniform(jax.random.key(1), (5,), jnp.float32))
    out["uniform_1_4_range"] = raw(
        jax.random.uniform(jax.random.key(1), (4,), jnp.float32, minval=-2.0, maxval=3.0)
    )
    out["uniform_1_6_bf16"] = raw(jax.random.uniform(jax.random.key(1), (6,), jnp.bfloat16))
    out["normal_2_6_f32"] = raw(jax.random.normal(jax.random.key(2), (6,), jnp.float32))
    out["randint_3_6"] = raw(jax.random.randint(jax.random.key(3), (6,), 0, 10, jnp.int32))
    out["randint_3_6_neg"] = raw(jax.random.randint(jax.random.key(3), (6,), -5, 5, jnp.int32))
    out["randint_3_4_u8"] = raw(jax.random.randint(jax.random.key(3), (4,), 0, 256, jnp.uint8))
    out["bernoulli_4_8"] = raw(jax.random.bernoulli(jax.random.key(4), 0.3, (8,)))
    logits = jnp.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]], jnp.float32)
    out["categorical_logits"] = raw(logits)
    out["categorical_5"] = raw(jax.random.categorical(jax.random.key(5), logits, axis=-1))
    out["gumbel_6_3"] = raw(jax.random.gumbel(jax.random.key(6), (3,), jnp.float32))
    out["uniform_1_6_f16"] = raw(jax.random.uniform(jax.random.key(1), (6,), jnp.float16))
    out["randint_3_8_u32_big"] = raw(
        jax.random.randint(jax.random.key(3), (8,), 0, np.uint32(3_000_000_000), jnp.uint32)
    )
    out["randint_3_3_arrays"] = raw(
        jax.random.randint(
            jax.random.key(3), (3,), jnp.array([0, 10, -100]), jnp.array([5, 20, 1000]), jnp.int32
        )
    )
    out["randint_3_4_u8_from_i32"] = raw(
        jax.random.randint(jax.random.key(3), (4,), jnp.int32(-10), jnp.int32(1000), jnp.uint8)
    )
    out["key_2pow31_plus_5"] = key_data(jax.random.key(2**31 + 5))
    for n in [1, 2, 5, 512]:
        out[f"permutation_7_{n}"] = raw(jax.random.permutation(jax.random.key(7), n))
    # 2000 elements need two rounds of sorting.
    out["permutation_7_2000"] = raw(jax.random.permutation(jax.random.key(7), 2000))
    rows = jnp.arange(18, dtype=jnp.float32).reshape(6, 3)
    out["permutation_8_rows"] = raw(jax.random.permutation(jax.random.key(8), rows))
    out["permutation_8_vector"] = raw(
        jax.random.permutation(jax.random.key(8), jnp.arange(10, 20, dtype=jnp.int32))
    )
    # The other distributions.
    f32 = jnp.float32
    out["exponential_10_5"] = raw(jax.random.exponential(jax.random.key(10), (5,), f32))
    out["laplace_11_5"] = raw(jax.random.laplace(jax.random.key(11), (5,), f32))
    out["logistic_12_5"] = raw(jax.random.logistic(jax.random.key(12), (5,), f32))
    out["cauchy_13_5"] = raw(jax.random.cauchy(jax.random.key(13), (5,), f32))
    out["truncated_normal_14_5"] = raw(
        jax.random.truncated_normal(jax.random.key(14), -1.5, 2.0, (5,), f32)
    )
    alphas = jnp.array([0.3, 0.7, 1.0, 2.5, 5.0, 10.0], f32)
    out["gamma_15_6"] = raw(jax.random.gamma(jax.random.key(15), alphas))
    out["loggamma_16_6"] = raw(jax.random.loggamma(jax.random.key(16), alphas))
    out["gamma_grad_15_6"] = raw(
        jax.grad(lambda a: jax.random.gamma(jax.random.key(15), a).sum())(alphas)
    )
    out["beta_17_4"] = raw(
        jax.random.beta(
            jax.random.key(17), jnp.array([0.5, 1.0, 2.0, 3.0], f32), jnp.array([2.0, 0.5, 1.0, 3.0], f32)
        )
    )
    out["dirichlet_18"] = raw(
        jax.random.dirichlet(jax.random.key(18), jnp.array([[0.5, 1.0, 2.0], [3.0, 1.0, 0.2]], f32))
    )
    lam = jnp.array([0.0, 0.5, 3.0, 9.9, 10.0, 25.0, 100.0, 1.0], f32)
    out["poisson_19_8"] = raw(jax.random.poisson(jax.random.key(19), lam))
    out["choice_20_replace"] = raw(jax.random.choice(jax.random.key(20), 10, (6,)))
    out["choice_20_no_replace"] = raw(jax.random.choice(jax.random.key(20), 10, (6,), replace=False))
    p = jnp.array([0.1, 0.0, 0.3, 0.2, 0.15, 0.25], f32)
    out["choice_20_p"] = raw(jax.random.choice(jax.random.key(20), 6, (2, 4), p=p))
    out["choice_20_p_no_replace"] = raw(jax.random.choice(jax.random.key(20), 6, (4,), replace=False, p=p))
    rows = jnp.arange(15, dtype=f32).reshape(5, 3)
    out["choice_20_rows"] = raw(jax.random.choice(jax.random.key(20), rows, (2,)))
    out["rademacher_21_8"] = raw(jax.random.rademacher(jax.random.key(21), (8,), jnp.int32))
    out["maxwell_22_4"] = raw(jax.random.maxwell(jax.random.key(22), (4,), f32))
    out["double_sided_maxwell_23_4"] = raw(
        jax.random.double_sided_maxwell(jax.random.key(23), 1.0, 2.0, (4,), f32)
    )
    out["weibull_min_24_5"] = raw(
        jax.random.weibull_min(jax.random.key(24), f32(2.0), f32(1.5), (5,), f32)
    )
    out["pareto_25_5"] = raw(jax.random.pareto(jax.random.key(25), f32(3.0), (5,), f32))
    out["t_26_5"] = raw(jax.random.t(jax.random.key(26), f32(4.0), (5,), f32))
    out["chisquare_27_5"] = raw(jax.random.chisquare(jax.random.key(27), f32(3.0), (5,), f32))
    out["f_28_5"] = raw(jax.random.f(jax.random.key(28), f32(3.0), f32(5.0), (5,), f32))
    out["binomial_29_8"] = raw(
        jax.random.binomial(
            jax.random.key(29),
            jnp.array([5.0, 20.0, 100.0, 1000.0, 3.0, 50.0, 0.0, 10.0], f32),
            jnp.array([0.3, 0.6, 0.1, 0.5, 0.9, 0.02, 0.5, 0.99], f32),
        )
    )
    # 64-bit types need x64 mode, which also changes how seeds are read, so
    # only these entries use it.
    with jax.enable_x64(True):
        out["key_2pow40_plus_3"] = key_data(jax.random.key(2**40 + 3))
        out["randint_3_4_i64_big"] = raw(
            jax.random.randint(
                jax.random.key(3), (4,), np.int64(5_000_000_000), np.int64(5_000_000_010), jnp.int64
            )
        )
        out["randint_3_4_u64"] = raw(
            jax.random.randint(jax.random.key(3), (4,), np.uint64(0), np.uint64(10**19), jnp.uint64)
        )
        out["uniform_1_5_f64"] = raw(jax.random.uniform(jax.random.key(1), (5,), jnp.float64))
        out["gamma_15_4_f64"] = raw(
            jax.random.gamma(jax.random.key(15), jnp.array([0.3, 1.0, 2.5, 10.0], jnp.float64))
        )
        out["exponential_10_5_f64"] = raw(jax.random.exponential(jax.random.key(10), (5,), jnp.float64))

    path = Path(__file__).resolve().parents[2] / "crates/ruxla-core/tests/data/jax_random.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
