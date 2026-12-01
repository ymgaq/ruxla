"""`ruxla.export_jaxpr`: jaxprs rewritten into the primitives of ruxla's IR.

The Rust side (`ruxla-import`, `ruxla-env-jax`) reads the documents and
checks the results against JAX; these tests check that the rewriting leaves
no primitive that ruxla lacks, and that the rewritten jaxpr computes what the
original does.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ruxla import _jaxpr

# The primitives that the rewriting must remove.
REMOVED = {
    "jit",
    "pjit",
    "closed_call",
    "custom_jvp_call",
    "custom_vjp_call",
    "random_wrap",
    "random_unwrap",
    "random_bits",
    "random_split",
    "random_fold_in",
    "random_seed",
    "iota_2x32_shape",
    "squeeze",
    "stack",
    "unstack",
    "tile",
    "split",
    "copy",
    "stop_gradient",
    "reduce_and",
    "reduce_or",
    "reduce_xor",
    "reduce_prod",
    "call_hi_primitive",
    "le_to",
    "lt_to",
}


def prims(doc: dict[str, Any]) -> set[str]:
    out: set[str] = set()

    def walk(f: dict[str, Any]) -> None:
        for e in f["eqns"]:
            out.add(e["prim"])
            for v in e["params"].values():
                for sub in v if isinstance(v, list) else [v]:
                    if isinstance(sub, dict) and "function" in sub:
                        walk(sub["function"])

    walk(doc["function"])
    return out


def check(fn: Callable[..., Any], *args: Any) -> dict[str, Any]:
    """Exports `fn`, checks the primitives, and compares the rewritten jaxpr
    with `fn`."""
    doc = json.loads(_jaxpr.export_jaxpr(fn, *args))
    assert doc["format_version"] == _jaxpr.FORMAT_VERSION
    left = prims(doc) & REMOVED
    assert not left, left
    closed = _jaxpr.rewrite(jax.make_jaxpr(fn)(*args))
    flat = jax.tree.leaves(args)
    got = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *flat)
    want = jax.tree.leaves(fn(*args))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))
    return doc


def test_random() -> None:
    def f(key: jax.Array) -> tuple[jax.Array, ...]:
        k1, k2 = jax.random.split(key)
        return (
            jax.random.uniform(k1, (3,)),
            jax.random.randint(k2, (2, 2), 0, 10),
            jax.random.fold_in(key, 7),
            jax.random.permutation(k2, 5),
        )

    check(f, jax.random.PRNGKey(3))


def test_typed_keys() -> None:
    def f(seed: jax.Array) -> jax.Array:
        keys = jax.random.split(jax.random.key(seed), 4)
        keys = jnp.where(jnp.arange(4) < 2, keys, keys[::-1])
        return jax.vmap(lambda k: jax.random.normal(k, ()))(keys)

    check(f, jnp.int32(5))


def test_control_flow() -> None:
    def f(x: jax.Array, n: jax.Array) -> tuple[Any, Any]:
        y = jax.lax.cond(x.sum() > 0, lambda v: v * 2, lambda v: v - 1, x)
        z = jax.lax.while_loop(lambda c: c[0] < n, lambda c: (c[0] + 1, c[1] * 1.5), (0, y))[1]
        s, ys = jax.lax.scan(lambda c, v: (c + v, c * v), 0.0, z)
        return s, ys

    check(f, jnp.array([1.0, -2.0, 3.0]), jnp.int32(3))


def test_batched_while() -> None:
    def f(xs: jax.Array) -> jax.Array:
        return jax.vmap(lambda x: jax.lax.while_loop(lambda v: v < 10, lambda v: v * 2 + 1, x))(xs)

    check(f, jnp.array([0, 3, 20, 7], jnp.int32))


def test_gather_fill_and_shapes() -> None:
    def f(x: jax.Array, i: jax.Array) -> tuple[jax.Array, ...]:
        taken = jnp.take(x, i)  # FILL_OR_DROP: out of bounds gives NaN
        stacked = jnp.stack([x, x * 2])
        a, b = jnp.split(stacked, 2, axis=0)
        return taken, jnp.squeeze(a, 0) + b[0], jnp.tile(x, 2), jnp.all(x > 0), jnp.any(x > 2)

    check(f, jnp.arange(4.0), jnp.array([1, 9, -1]))


def test_reductions_and_sort_order() -> None:
    def f(x: jax.Array, b: jax.Array, u: jax.Array) -> tuple[jax.Array, ...]:
        return (
            jnp.prod(x),
            jnp.argmax(b),
            jnp.bitwise_xor.reduce(u),
            jnp.sort(jnp.array([0.0, -0.0, jnp.nan, -1.0]) * x[0]),
            jnp.power(x, jnp.array([2, 3, 0, 1])),
        )

    check(f, jnp.array([1.0, 2.0, 3.0, 4.0]), jnp.array([False, True, True]), jnp.array([3, 5, 6], jnp.uint32))


def test_nonzero() -> None:
    check(lambda x: jnp.nonzero(x > 1, size=2)[0], jnp.array([0, 2, 3, 1]))


def test_unknown_primitive_is_kept() -> None:
    # Primitives that ruxla has are written as they are.
    doc = check(lambda x: jnp.sin(x) + 1, jnp.zeros(3))
    assert {"sin", "add"} <= prims(doc)


@pytest.mark.parametrize("name", ["CartPole-v1", "Breakout-MinAtar"])
def test_gymnax_env(name: str, tmp_path: Path) -> None:
    gymnax = pytest.importorskip("gymnax")
    env, params = gymnax.make(name)

    def reset(key: jax.Array) -> tuple[Any, Any]:
        return env.reset(key, params)

    def step(key: jax.Array, state: Any, action: Any) -> tuple[Any, ...]:
        obs, s, r, term, trunc, info = env.step(key, state, action, params)
        return obs, s, r, term, trunc, info["final_observation"], info["discount"]

    _jaxpr.export_env(
        tmp_path,
        name=name,
        reset=reset,
        step=step,
        key=jax.random.PRNGKey(0),
        action=np.int32(0),
        action_space={"kind": "discrete", "n": int(env.num_actions)},
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["name"] == name and manifest["num_obs"] == 1
    for f in ["reset.json", "step.json"]:
        assert not prims(json.loads((tmp_path / f).read_text())) & REMOVED
