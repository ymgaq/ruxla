"""Differentiating through ``ruxla_call`` with JAX.

The JVP and transpose rules delegate to ruxla's automatic differentiation;
the results must match JAX differentiating the same computation written in
``jax.numpy`` (or a Flax model), under ``jit``, ``vmap``, ``scan``, and
higher-order differentiation.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from conftest import ROOT

if TYPE_CHECKING:
    from ruxla import Package

flax_linen: Any = pytest.importorskip("flax.linen")


class MLP(flax_linen.Module):
    """A Flax MLP with the structure of the Rust ``Mlp`` of the example
    ``export_test_functions``."""

    @flax_linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = flax_linen.tanh(flax_linen.Dense(16)(x))
        x = flax_linen.tanh(flax_linen.Dense(16)(x))
        return flax_linen.Dense(2)(x)


@pytest.fixture(scope="module")
def flax_mlp() -> tuple[MLP, Any]:
    model = MLP()
    params = model.init(jax.random.key(0), jnp.zeros(4, jnp.float32))
    return model, params


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory, flax_mlp: tuple[MLP, Any]) -> Package:
    """The package of the example ``export_test_functions``, with the MLP's
    weights written by ``ruxla.export_model``."""
    import ruxla

    model, params = flax_mlp
    tmp = tmp_path_factory.mktemp("grad")
    model_dir = ruxla.export_model(model.apply, params, jnp.zeros(4, jnp.float32), path=tmp / "mlp")
    path = tmp / "functions.ruxlapkg"
    subprocess.run(
        [
            "cargo", "run", "-q", "-p", "ruxla-nn", "--example", "export_test_functions", "--",
            str(path), str(model_dir / "weights.safetensors"),
        ],
        cwd=ROOT,
        check=True,
    )  # fmt: skip
    return ruxla.load(path)


def mixed_ref(x: jax.Array, y: jax.Array, n: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``mixed`` of the example, in ``jax.numpy``."""
    a = jnp.sin(x) * y + n.astype(jnp.float32)
    b = jnp.sum(jnp.exp(x) * y)
    c = n * 2
    d = jnp.where(x > 0, x * y, jnp.exp(x))
    return a, b, c, d


X = jnp.array([0.3, -0.5, 1.2], jnp.float32)
Y = jnp.array([1.5, 2.0, -0.7], jnp.float32)
N = jnp.array([1, 2, 3], jnp.int32)


def loss_of(f: Callable[..., Any]) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """A scalar loss of the float outputs of ``mixed``, with JAX ops around
    the call."""

    def loss(x: jax.Array, y: jax.Array) -> jax.Array:
        a, b, _, d = f(jnp.tanh(x) * 2.0, y, N)
        return jnp.sum(a**2) + b * jnp.mean(d)

    return loss


def assert_trees_close(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-6) -> None:
    leaves_a, leaves_b = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        assert np.asarray(x).dtype == np.asarray(y).dtype
        if np.asarray(x).dtype != jax.dtypes.float0:
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol)


def test_jvp_matches_jax(package: Package) -> None:
    f = package["mixed"]
    tangents = (jnp.array([1.0, -2.0, 0.5], jnp.float32), jnp.array([0.1, 0.2, 0.3], jnp.float32))
    expected = jax.jvp(lambda x, y: mixed_ref(x, y, N), (X, Y), tangents)
    assert_trees_close(jax.jvp(lambda x, y: f(x, y, N), (X, Y), tangents), expected)
    assert_trees_close(jax.jit(lambda t: jax.jvp(lambda x, y: f(x, y, N), (X, Y), t))(tangents), expected)
    # The integer output has a float0 tangent.
    assert jax.jvp(lambda x: f(x, Y, N), (X,), (tangents[0],))[1][2].dtype == jax.dtypes.float0


def test_jvp_with_respect_to_some_inputs(package: Package) -> None:
    f = package["mixed"]
    t = jnp.array([1.0, -2.0, 0.5], jnp.float32)
    assert_trees_close(
        jax.jvp(lambda y: f(X, y, N), (Y,), (t,)),
        jax.jvp(lambda y: mixed_ref(X, y, N), (Y,), (t,)),
    )


def test_grad_matches_jax(package: Package) -> None:
    f = package["mixed"]
    expected = jax.grad(loss_of(mixed_ref), (0, 1))(X, Y)
    assert_trees_close(jax.grad(loss_of(f), (0, 1))(X, Y), expected)
    assert_trees_close(jax.jit(jax.grad(loss_of(f), (0, 1)))(X, Y), expected)
    assert_trees_close(jax.grad(jax.jit(loss_of(f)), (0, 1))(X, Y), expected)


def test_vjp_of_every_output(package: Package) -> None:
    f = package["mixed"]
    cts = (
        jnp.array([1.0, 2.0, 3.0], jnp.float32),
        jnp.float32(-1.5),
        np.zeros(3, jax.dtypes.float0),
        jnp.array([0.5, -0.5, 2.0], jnp.float32),
    )
    _, vjp = jax.vjp(lambda x, y: f(x, y, N), X, Y)
    _, vjp_ref = jax.vjp(lambda x, y: mixed_ref(x, y, N), X, Y)
    assert_trees_close(vjp(cts), vjp_ref(cts))


def test_vmap_of_grad(package: Package) -> None:
    f = package["mixed"]
    xs = jnp.stack([X, -X, X * 0.5, X + 1.0])
    expected = jax.vmap(jax.grad(loss_of(mixed_ref)), (0, None))(xs, Y)
    assert_trees_close(jax.vmap(jax.grad(loss_of(f)), (0, None))(xs, Y), expected)
    assert_trees_close(jax.jit(jax.vmap(jax.grad(loss_of(f)), (0, None)))(xs, Y), expected)
    # Gradients of a batched call, and per-example gradients of both inputs.
    assert_trees_close(
        jax.grad(lambda xs: jnp.sum(jax.vmap(loss_of(f), (0, None))(xs, Y)))(xs),
        jax.grad(lambda xs: jnp.sum(jax.vmap(loss_of(mixed_ref), (0, None))(xs, Y)))(xs),
    )
    ys = jnp.stack([Y, Y * 2.0, -Y, Y])
    assert_trees_close(
        jax.vmap(jax.grad(loss_of(f), (0, 1)))(xs, ys),
        jax.vmap(jax.grad(loss_of(mixed_ref), (0, 1)))(xs, ys),
    )


def test_grad_through_scan(package: Package) -> None:
    f = package["mixed"]

    def rollout(fn: Callable[..., Any]) -> Callable[[jax.Array], jax.Array]:
        def run(x: jax.Array) -> jax.Array:
            def body(carry: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
                a, b, _, _ = fn(carry, Y, N)
                return jnp.tanh(a) + 0.1 * b, b

            carry, bs = jax.lax.scan(body, x, None, length=5)
            return jnp.sum(carry) + jnp.sum(bs)

        return run

    assert_trees_close(jax.jit(jax.grad(rollout(f)))(X), jax.grad(rollout(mixed_ref))(X), rtol=1e-4, atol=1e-5)


def test_higher_order_derivatives(package: Package) -> None:
    f = package["mixed"]
    hessian = jax.jit(jax.hessian(loss_of(f)))(X, Y)
    assert_trees_close(hessian, jax.hessian(loss_of(mixed_ref))(X, Y), rtol=1e-4, atol=1e-5)
    # Finite differences, in forward and reverse mode up to second order.
    check_grads(lambda x, y: f(x, y, N)[1], (X, Y), order=2, modes=["fwd", "rev"], eps=1e-2, rtol=2e-2, atol=2e-2)


def test_linearize_and_linear_transpose(package: Package) -> None:
    f = package["mixed"]
    _, f_lin = jax.linearize(lambda x: f(x, Y, N)[0], X)
    _, ref_lin = jax.linearize(lambda x: mixed_ref(x, Y, N)[0], X)
    t = jnp.array([1.0, 2.0, -1.0], jnp.float32)
    assert_trees_close(f_lin(t), ref_lin(t))
    assert_trees_close(jax.linear_transpose(f_lin, X)(t), jax.linear_transpose(ref_lin, X)(t))


def test_grad_of_flax_model_through_ruxla_call(package: Package, flax_mlp: tuple[MLP, Any]) -> None:
    """``jax.grad`` through the Rust MLP (with the weights of a Flax model)
    matches ``jax.grad`` of the Flax model, for the parameters and the
    input."""
    model, params = flax_mlp
    mlp = package["mlp"]
    dense = params["params"]
    # The Rust struct's leaves: the kernel and bias of each layer.
    rust_params = [[dense[f"Dense_{i}"]["kernel"], dense[f"Dense_{i}"]["bias"]] for i in range(3)]
    x = jnp.array([0.1, -0.4, 0.8, 0.3], jnp.float32)
    target = jnp.array([0.5, -1.0], jnp.float32)

    def loss_flax(p: Any, x: jax.Array) -> jax.Array:
        return jnp.sum((model.apply(p, x) - target) ** 2)

    def loss_ruxla(p: Any, x: jax.Array) -> jax.Array:
        return jnp.sum((mlp(p, x) - target) ** 2)

    np.testing.assert_allclose(mlp(rust_params, x), model.apply(params, x), rtol=1e-5, atol=1e-6)
    gp, gx = jax.jit(jax.grad(loss_flax, (0, 1)))(params, x)
    rp, rx = jax.jit(jax.grad(loss_ruxla, (0, 1)))(rust_params, x)
    np.testing.assert_allclose(rx, gx, rtol=1e-5, atol=1e-6)
    for i in range(3):
        np.testing.assert_allclose(rp[i][0], gp["params"][f"Dense_{i}"]["kernel"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(rp[i][1], gp["params"][f"Dense_{i}"]["bias"], rtol=1e-5, atol=1e-6)
    # Per-example gradients of a batch.
    xs = jax.random.normal(jax.random.key(1), (8, 4), jnp.float32)
    assert_trees_close(
        jax.vmap(jax.grad(loss_ruxla), (None, 0))(rust_params, xs)[2][0],
        jax.vmap(jax.grad(loss_flax), (None, 0))(params, xs)["params"]["Dense_2"]["kernel"],
    )


def test_grad_inside_shard_map_and_pmap(package: Package) -> None:
    """Inputs that do not vary over the mesh get the sum of the cotangents
    of every device, as with JAX's own primitives."""
    from jax.sharding import Mesh, PartitionSpec as P

    f = package["mixed"]
    mesh = Mesh(jax.devices()[:4], ("d",))
    xs = jnp.stack([X, -X, X * 0.5, X + 1.0])

    def sharded(fn: Callable[..., Any]) -> Callable[..., Any]:
        per_example = jax.vmap(jax.grad(loss_of(fn), (0, 1)), (0, None))
        return jax.jit(jax.shard_map(per_example, mesh=mesh, in_specs=(P("d"), P()), out_specs=(P("d"), P("d"))))

    assert_trees_close(sharded(f)(xs, Y), sharded(mixed_ref)(xs, Y))

    def outer(fn: Callable[..., Any]) -> Callable[..., Any]:
        batched = jax.shard_map(jax.vmap(loss_of(fn), (0, None)), mesh=mesh, in_specs=(P("d"), P()), out_specs=P("d"))
        return jax.jit(jax.grad(lambda xs, y: jnp.sum(batched(xs, y)), (0, 1)))

    assert_trees_close(outer(f)(xs, Y), outer(mixed_ref)(xs, Y))
    assert_trees_close(
        jax.pmap(jax.grad(loss_of(f)), in_axes=(0, None), devices=jax.devices()[:4])(xs, Y),
        jax.vmap(jax.grad(loss_of(mixed_ref)), (0, None))(xs, Y),
    )


def complex_ref(z: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``complex`` of the example, in ``jax.numpy``."""
    a = jnp.abs(jnp.exp(z) * jnp.conj(z)) + x
    b = z * z + jax.lax.complex(x, x * 2.0)
    return a, b


Z = jnp.array([0.3 + 0.5j, -1.2 + 0.25j, 0.7 - 0.9j], jnp.complex64)


def test_complex_values_and_derivatives_match_jax(package: Package) -> None:
    f = package["complex"]
    assert_trees_close(f(Z, X), complex_ref(Z, X))
    tangents = (jnp.array([0.5 - 1.0j, 0.25j, -1.5 + 0.5j], jnp.complex64), Y)
    assert_trees_close(
        jax.jvp(f, (Z, X), tangents),
        jax.jvp(complex_ref, (Z, X), tangents),
    )

    def loss(f: Callable[..., Any]) -> Callable[[jax.Array, jax.Array], jax.Array]:
        def loss(z: jax.Array, x: jax.Array) -> jax.Array:
            a, b = f(z, x)
            return jnp.sum(a) + jnp.sum(jnp.real(b * jnp.conj(b)))

        return loss

    assert_trees_close(jax.grad(loss(f), (0, 1))(Z, X), jax.grad(loss(complex_ref), (0, 1))(Z, X))


def fft_ref(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``fft`` of the example, in ``jax.numpy``."""
    y = jnp.fft.rfft(x)
    z = jnp.fft.ifft(y * y)
    return y, jnp.fft.irfft(z, n=8)


R8 = jnp.array([0.3, -1.2, 0.5, 2.0, -0.7, 1.1, 0.0, -0.4], jnp.float32)


def test_fft_values_and_derivatives_match_jax(package: Package) -> None:
    f = package["fft"]
    assert_trees_close(f(R8), fft_ref(R8), rtol=1e-4, atol=1e-5)
    t = jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float32)
    assert_trees_close(jax.jvp(f, (R8,), (t,)), jax.jvp(fft_ref, (R8,), (t,)), rtol=1e-4, atol=1e-5)

    def loss(f: Callable[..., Any]) -> Callable[[jax.Array], jax.Array]:
        def loss(x: jax.Array) -> jax.Array:
            y, w = f(x)
            return jnp.sum(jnp.abs(y)) + jnp.sum(w**2)

        return loss

    assert_trees_close(jax.grad(loss(f))(R8), jax.grad(loss(fft_ref))(R8), rtol=1e-4, atol=1e-5)


@jax.custom_jvp
def _softplus_twice(x: jax.Array) -> jax.Array:
    return jnp.log1p(jnp.exp(x))


@_softplus_twice.defjvp
def _softplus_twice_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
    (x,), (t,) = primals, tangents
    return jnp.log1p(jnp.exp(x)), t * 2.0 / (jnp.exp(x * -1.0) + 1.0)


@jax.custom_vjp
def _clip_gradient(x: jax.Array) -> jax.Array:
    return x


_clip_gradient.defvjp(lambda x: (x, None), lambda _, g: (jnp.clip(g, -1.0, 1.0),))


def test_custom_rules_match_jax(package: Package) -> None:
    """Custom JVP and VJP rules written with ruxla survive the export: JAX's
    derivatives through ``ruxla_call`` follow the rules, as the same rules
    written with ``jax.custom_jvp`` and ``jax.custom_vjp`` do."""
    sp, clip = package["custom_jvp_softplus"], package["custom_vjp_clip"]
    x = jnp.array([-2.0, 0.1, 0.9], jnp.float32)
    w = jnp.array([1.0, -0.5, 0.25], jnp.float32)

    def loss(
        f: Callable[[jax.Array], jax.Array], g: Callable[[jax.Array], jax.Array]
    ) -> Callable[[jax.Array], jax.Array]:
        return lambda x: jnp.sum(f(x) * w) + jnp.sum(g(x) * w * 0.7)

    ref = loss(_softplus_twice, lambda x: _clip_gradient(x * 3.0))
    np.testing.assert_allclose(jax.grad(loss(sp, clip))(x), jax.grad(ref)(x), rtol=1e-6)
    t = jnp.ones(3, jnp.float32)
    _, jvp_r = jax.jvp(sp, (x,), (t,))
    _, jvp_j = jax.jvp(_softplus_twice, (x,), (t,))
    np.testing.assert_allclose(jvp_r, jvp_j, rtol=1e-6)
    # The rule, not the derivative of the primal (which is half of it).
    np.testing.assert_allclose(jvp_r, 2.0 * jax.nn.sigmoid(x), rtol=1e-6)
    # The clip of the custom VJP: the cotangent 2 is clipped to 1, then
    # multiplied by 3 (6 without the rule).
    np.testing.assert_allclose(jax.grad(lambda x: jnp.sum(2.0 * clip(x)))(x), jnp.full(3, 3.0), rtol=0)
