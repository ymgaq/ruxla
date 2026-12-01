"""The JAX primitive ``ruxla_call``, which calls a ruxla function.

Every rule of the primitive is delegated to ruxla:

- abstract evaluation: the output shapes and types come from the IR,
- batching: ruxla's own ``vmap`` builds a batched function for any batch size,
- differentiation: ruxla linearizes the function (its ``jvp`` and partial
  evaluation) into a primal and a linear function, and transposes the linear
  one; JAX calls them through ``ruxla_call`` again, so they get every rule
  too (as JAX's primitives whose JVP is written with other primitives),
- lowering: ruxla emits StableHLO, which is embedded in the module JAX
  compiles, so XLA optimizes the environment together with the model.

This module is the only place that uses JAX's extension APIs
(``jax.extend`` and ``jax.interpreters``), which are less stable than
``jax.numpy``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import core
from jax.extend.core import Primitive
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import func as func_dialect
from jax.interpreters import ad, batching, mlir
from jax.sharding import NamedSharding, PartitionSpec

from ._ruxla import RuxlaFunction

# The shape and dtype of an input or output.
_AVal = tuple[tuple[int, ...], np.dtype[Any]]

ruxla_call_p = Primitive("ruxla_call")
ruxla_call_p.multiple_results = True


class _Fn:
    """A hashable handle to a ruxla function, used as a primitive parameter.

    JAX compares parameters when it caches traces, so the handle compares by
    identity and caches what is derived from the function.
    """

    def __init__(self, function: RuxlaFunction, name: str) -> None:
        self.function = function
        self.name = name
        self._in_avals: list[_AVal] | None = None
        self._out_avals: list[_AVal] | None = None
        self._stablehlo: dict[str, str] = {}
        self._batched: dict[tuple[tuple[int | None, ...], int], tuple[_Fn, tuple[int | None, ...]]] = {}
        self._linearized: dict[tuple[bool, ...], tuple[_Fn, _Fn, tuple[bool, ...]]] = {}
        self._transposed: dict[tuple[bool, ...], _Fn] = {}

    def in_avals(self) -> list[_AVal]:
        if self._in_avals is None:
            self._in_avals = [(tuple(shape), jnp.dtype(dtype)) for shape, dtype in self.function.in_avals()]
        return self._in_avals

    def out_avals(self) -> list[_AVal]:
        if self._out_avals is None:
            self._out_avals = [(tuple(shape), jnp.dtype(dtype)) for shape, dtype in self.function.out_avals()]
        return self._out_avals

    def stablehlo(self, platform: str = "cpu") -> str:
        """The StableHLO for the JAX platform (some primitives, such as
        ``threefry2x32``, are lowered differently on CPU and GPU, as JAX
        lowers them)."""
        if platform not in self._stablehlo:
            self._stablehlo[platform] = self.function.stablehlo("jax", platform)
        return self._stablehlo[platform]

    def batched(self, in_axes: tuple[int | None, ...], axis_size: int) -> tuple[_Fn, tuple[int | None, ...]]:
        """Returns the batched function and the batch axes of its outputs."""
        key = (in_axes, axis_size)
        if key not in self._batched:
            function, out_axes = self.function.vmap(list(in_axes), axis_size)
            self._batched[key] = (_Fn(function, self.name), tuple(out_axes))
        return self._batched[key]

    def linearized(self, nonzero: tuple[bool, ...]) -> tuple[_Fn, _Fn, tuple[bool, ...]]:
        """Returns ``(forward, linear, out_nonzero)`` for the tangents marked
        ``nonzero``: ``forward`` returns the outputs and then the residuals,
        and ``linear`` maps the residuals and the nonzero tangents to the
        tangents of the outputs marked ``out_nonzero``."""
        if nonzero not in self._linearized:
            forward, linear, _, out_nonzero = self.function.linearize(list(nonzero))
            self._linearized[nonzero] = (
                _Fn(forward, f"{self.name}_fwd"),
                _Fn(linear, f"{self.name}_lin"),
                tuple(out_nonzero),
            )
        return self._linearized[nonzero]

    def transposed(self, linear: tuple[bool, ...]) -> _Fn:
        """Returns the transpose with respect to the inputs marked ``linear``,
        which takes the other inputs and then a cotangent for each output."""
        if linear not in self._transposed:
            self._transposed[linear] = _Fn(self.function.transpose(list(linear)), f"{self.name}_t")
        return self._transposed[linear]

    def __repr__(self) -> str:
        return f"ruxla:{self.name}"


def _varying(x: Any) -> frozenset[Any]:
    return jax.typeof(x).manual_axis_type.varying


def ruxla_call(fn: _Fn, *args: Any) -> list[Any]:
    """Calls a ruxla function on flat arrays.

    Inside ``shard_map``, the inputs are first cast to vary over the manual
    axes that any input varies over, as JAX does for its own primitives, so
    that the transpose of the cast (a ``psum``) gives the cotangents of the
    other inputs their types.
    """
    varying = frozenset().union(*(_varying(a) for a in args))
    if varying:
        args = tuple(
            jax.lax.pcast(a, tuple(sorted(missing)), to="varying") if (missing := varying - _varying(a)) else a
            for a in args
        )
    return ruxla_call_p.bind(*args, fn=fn)


# Eager calls compile the primitive alone with jit, which uses the lowering.
ruxla_call_p.def_impl(lambda *args, fn: jax.jit(functools.partial(ruxla_call, fn))(*args))


@ruxla_call_p.def_abstract_eval
def _abstract_eval(*avals: core.ShapedArray, fn: _Fn) -> list[core.ShapedArray]:
    # Inside shard_map, outputs vary over the manual axes that any input
    # varies over. This is the only use of JAX's internal notion of varying
    # manual axes (ShapedArray.manual_axis_type).
    varying = frozenset().union(*(a.manual_axis_type.varying for a in avals)) if avals else frozenset()
    outs = fn.out_avals()
    if not varying:
        return [core.ShapedArray(shape, dtype) for shape, dtype in outs]
    mesh = avals[0].sharding.mesh
    mat = avals[0].manual_axis_type.update(varying=varying)
    return [
        core.ShapedArray(shape, dtype, sharding=NamedSharding(mesh, PartitionSpec()), manual_axis_type=mat)
        for shape, dtype in outs
    ]


def _batching_rule(args: Sequence[Any], dims: Sequence[int | None], *, fn: _Fn) -> tuple[list[Any], list[int | None]]:
    # JAX marks unbatched operands with None.
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    in_axes = tuple(None if d is None else int(d) for d in dims)
    batched, out_axes = fn.batched(in_axes, size)
    outs = ruxla_call_p.bind(*args, fn=batched)
    return outs, list(out_axes)


batching.primitive_batchers[ruxla_call_p] = _batching_rule


def _zero_tangent(x: Any) -> ad.Zero:
    return ad.Zero(jax.typeof(x).to_tangent_aval())


def _jvp_rule(primals: Sequence[Any], tangents: Sequence[Any], *, fn: _Fn) -> tuple[list[Any], list[Any]]:
    # Only floats have tangents; integer inputs get float0 tangents in JAX.
    nonzero = tuple(
        type(t) is not ad.Zero and jnp.issubdtype(dtype, jnp.inexact)
        for t, (_, dtype) in zip(tangents, fn.in_avals())
    )
    if not any(nonzero):
        outs = ruxla_call(fn, *primals)
        return outs, [_zero_tangent(o) for o in outs]
    forward, linear, out_nonzero = fn.linearized(nonzero)
    outs_and_residuals = ruxla_call(forward, *primals)
    outs, residuals = outs_and_residuals[: len(out_nonzero)], outs_and_residuals[len(out_nonzero) :]
    tangents_in = [t for t, nz in zip(tangents, nonzero) if nz]
    tangents_out = iter(ruxla_call(linear, *residuals, *tangents_in))
    return outs, [next(tangents_out) if nz else _zero_tangent(o) for o, nz in zip(outs, out_nonzero)]


ad.primitive_jvps[ruxla_call_p] = _jvp_rule


def _transpose_rule(cts: Sequence[Any], *args: Any, fn: _Fn) -> list[Any]:
    linear = tuple(ad.is_undefined_primal(a) for a in args)
    if all(type(ct) is ad.Zero for ct in cts):
        return [None] * len(args)
    transposed = fn.transposed(linear)
    consts = [a for a in args if not ad.is_undefined_primal(a)]
    # Zero cotangents (float0 for integer outputs) become zeros of the
    # output's type.
    cts = [
        jnp.zeros(shape, dtype) if type(ct) is ad.Zero or ct.dtype == jax.dtypes.float0 else ct
        for ct, (shape, dtype) in zip(cts, fn.out_avals())
    ]
    cts_in = iter(ruxla_call(transposed, *consts, *cts))
    return [next(cts_in) if lin else None for lin in linear]


ad.primitive_transposes[ruxla_call_p] = _transpose_rule


@functools.cache
def _initialize_lapack() -> None:
    """Initializes jaxlib's LAPACK handlers, which ruxla's linear algebra
    calls on CPU as JAX does: JAX initializes them when it lowers one of its
    own linear algebra primitives, so lower one (without compiling it)."""
    x = np.eye(1, dtype=np.float32)
    jax.jit(jnp.linalg.cholesky).trace(x).lower(lowering_platforms=("cpu",))


@functools.cache
def _initialize_hybrid_kernels(platform: str) -> None:
    """Initializes jaxlib's hybrid (MAGMA or LAPACK on the host) GPU handlers,
    which ruxla's ``qr`` with pivoting and ``eig`` call on GPU as JAX does: JAX
    initializes them when it lowers one of those primitives (calling them
    uninitialized crashes), so lower one (without compiling it)."""
    x = np.eye(1, dtype=np.float32)
    f = functools.partial(jax.lax.linalg.qr, pivoting=True)
    jax.jit(f).trace(x).lower(lowering_platforms=(platform,))


def _lowering(ctx: mlir.LoweringRuleContext, *args: ir.Value, fn: _Fn) -> Sequence[ir.Value]:
    platforms = ctx.module_context.platforms
    platform = platforms[0] if platforms else "cpu"
    text = fn.stablehlo(platform)
    if "lapack_" in text:
        _initialize_lapack()
    if "hybrid_" in text:
        _initialize_hybrid_kernels(platform)
    submodule = ir.Module.parse(text)
    name = mlir.merge_mlir_modules(
        ctx.module_context.module,
        f"ruxla_{fn.name}",
        submodule,
        dst_symtab=ctx.module_context.symbol_table,
    )
    result_types = [mlir.aval_to_ir_type(ctx.module_context, a) for a in ctx.avals_out]
    call = func_dialect.CallOp(result_types, ir.FlatSymbolRefAttr.get(name), list(args))
    return call.results


mlir.register_lowering(ruxla_call_p, _lowering)
