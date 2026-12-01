"""Exporting JAX functions as jaxprs that ruxla imports.

``export_jaxpr(fn, *args)`` traces ``fn`` with ``jax.make_jaxpr``, rewrites
the jaxpr into the primitives that ruxla's IR has, and returns it as a JSON
document that the Rust crate ``ruxla-import`` reads into a
``ruxla_ir::Function``. ruxla can then run the function with its
interpreter, compile it to Rust ahead of time (``ruxla-codegen``), or lower
it to XLA, without rewriting it in Rust.

The rewriting re-traces the jaxpr with an interpreter:

- calls (``jit``, ``closed_call``, ``checkpoint``, ``custom_jvp_call``,
  ``custom_vjp_call``) are inlined; the functions are not differentiated
  after the import, so the custom rules are dropped
- typed keys become their raw ``uint32[..., 2]`` data, and the random
  primitives (``random_wrap``, ``random_unwrap``, ``random_seed``,
  ``random_split``, ``random_fold_in``, ``random_bits``) are replaced by
  JAX's own implementation of the key's PRNG (threefry), which is written
  with ``threefry2x32`` and ordinary primitives; ``iota_2x32_shape`` becomes
  an ``iota`` in ``uint32``
- the high-level primitives (``call_hi_primitive``, such as ``nonzero``)
  are expanded with their own lowering to ordinary primitives
- primitives that ruxla expresses with others (``squeeze``, ``stack``,
  ``unstack``, ``tile``, ``split``, ``copy``, ``stop_gradient``, a
  ``reshape`` with ``dimensions``, the boolean ``reduce_and``,
  ``reduce_or``, ``reduce_xor``, the integer ``reduce_xor``,
  ``reduce_prod``, and the total-order comparisons ``le_to`` and ``lt_to``)
  are rewritten with ``lax``; so are the forms of primitives that ruxla's
  do not take: a gather that fills out-of-bounds slices (as JAX lowers it),
  ``pow`` with an integer exponent, and ``argmax`` and ``argmin`` of
  booleans
- ``cond``, ``while``, and ``scan`` are re-traced with ``lax.switch``,
  ``lax.while_loop``, and ``lax.scan`` so that their bodies are rewritten
  too; a ``while`` with a batched predicate (from ``vmap``) becomes a loop
  on any of the predicate with a select, as JAX lowers it

The rewriting repeats until JAX's implementations that it uses (the PRNG)
leave nothing to rewrite.

The JSON document (``FORMAT_VERSION``) has a function at the top::

    function := {"invars": [var], "constvars": [const], "eqns": [eqn],
                 "outvars": [atom]}
    var      := {"id": int, "dtype": str, "shape": [int]}
    const    := var + {"data": base64 of the little-endian row-major bytes}
    atom     := {"var": int} | {"lit": base64, "dtype": str}
    eqn      := {"prim": str, "inputs": [atom], "outputs": [var],
                 "params": {name: param}}

Parameters are JSON values: integers, booleans, strings (element types use
ruxla's names, such as ``f32``; enumerations their names), lists, objects
for named tuples and data classes, ``null``, and ``{"function": function}``
for jaxprs. Parameters that ruxla does not use (shardings, layouts) are
written as ``{"opaque": str}``.
"""

from __future__ import annotations

import base64
import dataclasses
import enum
import inspect
import json
import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend import core as jcore
from numpy.typing import ArrayLike

FORMAT_VERSION = 1

# A rewriting rule: called with the equation and its input values, returns
# the output values.
_Rule = Callable[..., list[Any]]

# An equation of a jaxpr (`jcore.JaxprEqn`). JAX types the avals of its
# variables as `AbstractValue`, which has no shape or dtype, so the rules
# take it untyped.
_Eqn = Any

_DTYPES = {
    "bool": "bool",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "float64": "f64",
    "complex64": "c64",
    "complex128": "c128",
}

# Calls whose body is inlined.
_CALLS = {
    "jit",
    "pjit",
    "closed_call",
    "core_call",
    "checkpoint",
    "remat",
    "custom_jvp_call",
    "custom_vjp_call",
    "custom_vjp_call_jaxpr",
    "custom_lin",
}

# Primitives that are the identity after the import.
_IDENTITY = {"copy", "copy_p", "stop_gradient", "random_clone", "optimization_barrier", "device_put"}


def _dtype_name(dtype: Any) -> str:
    name = np.dtype(dtype).name
    if name not in _DTYPES:
        raise TypeError(f"ruxla has no element type for {name}")
    return _DTYPES[name]


def _is_key(aval: Any) -> bool:
    return jax.dtypes.issubdtype(getattr(aval, "dtype", None), jax.dtypes.prng_key)


def _key_impl(aval: Any) -> Any:
    return aval.dtype._impl


def _raw_aval(aval: Any) -> jax.ShapeDtypeStruct:
    """The aval of a value after the import: a key becomes its raw data."""
    if _is_key(aval):
        impl = _key_impl(aval)
        return jax.ShapeDtypeStruct((*aval.shape, *impl.key_shape), np.uint32)
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype)


# ---------------------------------------------------------------------------
# The rewriting interpreter.


def _read(env: dict[jcore.Var, Any], atom: Any) -> Any:
    if isinstance(atom, jcore.Literal):
        return atom.val
    return env[atom]


def _eval_closed(closed: jcore.ClosedJaxpr, *args: Any) -> list[Any]:
    return _eval(closed.jaxpr, closed.consts, *args)


def _eval(jaxpr: jcore.Jaxpr, consts: Sequence[Any], *args: Any) -> list[Any]:
    env: dict[jcore.Var, Any] = {}
    for v, c in zip(jaxpr.constvars, consts):
        env[v] = c
    for v, a in zip(jaxpr.invars, args, strict=True):
        env[v] = a
    for eqn in jaxpr.eqns:
        invals = [_read(env, a) for a in eqn.invars]
        outs = _rewrite(eqn, invals)
        for v, o in zip(eqn.outvars, outs, strict=True):
            env[v] = o
    return [_read(env, a) for a in jaxpr.outvars]


def _sub_jaxpr(params: dict[str, Any]) -> Any:
    for name in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if name in params:
            return params[name]
    raise NotImplementedError(f"no body among the parameters {sorted(params)}")


def _as_closed(j: jcore.ClosedJaxpr | jcore.Jaxpr) -> jcore.ClosedJaxpr:
    return j if isinstance(j, jcore.ClosedJaxpr) else jcore.ClosedJaxpr(j, ())


def _rewrite(eqn: _Eqn, invals: list[Any]) -> list[Any]:
    """Evaluates one equation with ruxla's primitives; returns the outputs."""
    name = eqn.primitive.name
    p = eqn.params
    if name in _CALLS:
        body = _as_closed(_sub_jaxpr(p))
        n = len(body.jaxpr.invars)
        # custom_vjp_call and others may pass extra leading operands.
        return _eval_closed(body, *invals[len(invals) - n :])
    if name in _IDENTITY:
        return list(invals)
    if name == "custom_linear_solve":
        # As JAX's implementation (`_custom_linear_solve_impl`): the solve
        # applied to the right-hand side (the imported functions are not
        # differentiated, so the matrix-vector products are not needed).
        lengths, jaxprs = p["const_lengths"], p["jaxprs"]
        offsets: dict[str, int] = {}
        start = 0
        for field in lengths._fields:
            offsets[field] = start
            start += getattr(lengths, field)
        consts = invals[offsets["solve"] : offsets["solve"] + lengths.solve]
        return _eval_closed(_as_closed(jaxprs.solve), *consts, *invals[start:])
    rule = _RULES.get(name)
    if rule is None:

        def rule(eqn: _Eqn, *xs: Any) -> list[Any]:
            outs = eqn.primitive.bind(*xs, **p)
            return list(outs) if eqn.primitive.multiple_results else [outs]

    if name not in _KEY_AWARE and any(_is_key(v.aval) for v in (*eqn.invars, *eqn.outvars)):
        # An operation on keys (select_n, slice, broadcast, ...) works on
        # the raw data: it is mapped over the trailing axes of the key data,
        # where each slice has the keys' shape.
        return _on_key_data(eqn, rule, invals)
    return rule(eqn, *invals)


def _on_key_data(eqn: _Eqn, rule: _Rule, invals: list[Any]) -> list[Any]:
    key_ndim: int | None = None
    in_axes: list[int | None] = []
    for v in eqn.invars:
        if _is_key(v.aval):
            key_ndim = len(_key_impl(v.aval).key_shape)
            in_axes.append(-1)
        else:
            in_axes.append(None)
    for v in eqn.outvars:
        if _is_key(v.aval):
            key_ndim = len(_key_impl(v.aval).key_shape)
    if key_ndim != 1 or all(a is None for a in in_axes):
        raise NotImplementedError(f"{eqn.primitive.name} on keys")
    f = lambda *xs: rule(eqn, *xs)  # noqa: E731
    return list(jax.vmap(f, in_axes=in_axes, out_axes=-1)(*invals))


def _random_rules() -> dict[str, _Rule]:
    from jax._src.random import prng

    def impl_of(aval: Any) -> Any:
        return _key_impl(aval)

    def wrap(eqn: _Eqn, x: Any) -> list[Any]:
        return [x]

    def unwrap(eqn: _Eqn, x: Any) -> list[Any]:
        return [x]

    def seed(eqn: _Eqn, s: Any) -> list[Any]:
        return [prng.random_seed_impl_base(s, impl=eqn.params["impl"])]

    def split(eqn: _Eqn, k: Any) -> list[Any]:
        aval = eqn.invars[0].aval
        return [prng.random_split_impl_base(impl_of(aval), k, aval.ndim, shape=eqn.params["shape"])]

    def fold_in(eqn: _Eqn, k: Any, m: Any) -> list[Any]:
        aval = eqn.invars[0].aval
        return [prng.random_fold_in_impl_base(impl_of(aval), k, m, aval.shape)]

    def bits(eqn: _Eqn, k: Any) -> list[Any]:
        aval = eqn.invars[0].aval
        streams = {"num_streams": eqn.params["num_streams"]} if "num_streams" in eqn.params else {}
        out = prng.random_bits_impl_base(
            impl_of(aval), k, aval.ndim, bit_width=eqn.params["bit_width"], shape=eqn.params["shape"], **streams
        )
        # JAX 0.12.1 returns one array per stream (`num_streams`), 0.12.0 one array.
        return list(out) if isinstance(out, (tuple, list)) else [out]

    return {
        "random_wrap": wrap,
        "random_unwrap": unwrap,
        "random_seed": seed,
        "random_split": split,
        "random_fold_in": fold_in,
        "random_bits": bits,
    }


def _iota_2x32_shape(eqn: _Eqn) -> list[Any]:
    shape = tuple(eqn.params["shape"])
    if math.prod(shape) >= 2**32:
        raise NotImplementedError("iota_2x32_shape of 2^32 or more elements")
    strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
    lo: Any = None
    for d, s in enumerate(strides):
        term = lax.iota(np.uint32, shape[d]) if len(shape) == 1 else lax.broadcasted_iota(np.uint32, shape, d)
        if s != 1:
            term = term * np.uint32(s)
        lo = term if lo is None else lo + term
    return [jnp.zeros(shape, np.uint32), lo]


def _reshape(eqn: _Eqn, x: Any) -> list[Any]:
    """A reshape that transposes first (``dimensions``) becomes a transpose
    and a reshape."""
    p = eqn.params
    if p.get("dimensions") is not None:
        x = lax.transpose(x, tuple(p["dimensions"]))
    return [lax.reshape(x, tuple(p["new_sizes"]))]


def _pow(eqn: _Eqn, x: Any, y: Any) -> list[Any]:
    """``pow`` with an integer exponent: the exponent is converted to the
    base's type, as JAX lowers it."""
    if np.dtype(y.dtype) != np.dtype(x.dtype):
        y = lax.convert_element_type(y, x.dtype)
    return [lax.pow_p.bind(x, y)]


def _argminmax(eqn: _Eqn, x: Any) -> list[Any]:
    """``argmax`` and ``argmin`` of booleans work on ``int8`` (the same
    order)."""
    if np.dtype(x.dtype) == np.bool_:
        x = lax.convert_element_type(x, np.int8)
    return [eqn.primitive.bind(x, **eqn.params)]


def _squeeze(eqn: _Eqn, x: Any) -> list[Any]:
    return [lax.reshape(x, eqn.outvars[0].aval.shape)]


def _dot_general(eqn: _Eqn, a: Any, b: Any) -> list[Any]:
    # JAX multiplies operands of different types (as MJX's f32 by i32); ruxla's
    # dot_general wants one type: both converted to the type of the result.
    dtype = eqn.outvars[0].aval.dtype
    a, b = (lax.convert_element_type(x, dtype) for x in (a, b))
    return [eqn.primitive.bind(a, b, **eqn.params)]


def _add_any(eqn: _Eqn, x: Any, y: Any) -> list[Any]:
    # JAX's sum of tangents (left by `custom_jvp` rules): an addition.
    return [lax.add(x, y)]


def _asin(eqn: _Eqn, x: Any) -> list[Any]:
    # As XLA's decomposition (CHLO): 2 atan2(x, 1 + sqrt(1 - x^2)).
    one = jnp.ones((), x.dtype)
    return [2 * lax.atan2(x, one + lax.sqrt(one - x * x))]


def _acos(eqn: _Eqn, x: Any) -> list[Any]:
    # As XLA's decomposition (CHLO): 2 atan2(sqrt(1 - x^2), 1 + x), and pi at -1.
    one = jnp.ones((), x.dtype)
    r = 2 * lax.atan2(lax.sqrt(one - x * x), one + x)
    return [lax.select(x != -one, r, jnp.full_like(x, np.pi))]


def _atan(eqn: _Eqn, x: Any) -> list[Any]:
    return [lax.atan2(x, jnp.ones_like(x))]


def _empty(eqn: _Eqn) -> list[Any]:
    # An uninitialized array: zeros (its contents are never read before written).
    aval = eqn.outvars[0].aval
    return [lax.full(aval.shape, 0, aval.dtype)]


def _stack(eqn: _Eqn, *xs: Any) -> list[Any]:
    axis = eqn.params["axis"]
    shape = eqn.outvars[0].aval.shape
    one = (*shape[:axis], 1, *shape[axis + 1 :])
    dims = tuple(d for d in range(len(shape)) if d != axis)
    parts = [lax.broadcast_in_dim(x, one, dims) for x in xs]
    return [lax.concatenate(parts, axis)]


def _unstack(eqn: _Eqn, x: Any) -> list[Any]:
    axis = eqn.params["axis"]
    outs = []
    for i, v in enumerate(eqn.outvars):
        s = lax.slice_in_dim(x, i, i + 1, axis=axis)
        outs.append(lax.reshape(s, v.aval.shape))
    return outs


def _tile(eqn: _Eqn, x: Any) -> list[Any]:
    reps = tuple(eqn.params["reps"])
    shape = x.shape
    # [r0, s0, r1, s1, ...] then merged.
    big: list[int] = []
    dims: list[int] = []
    for r, s in zip(reps, shape):
        big += [r, s]
        dims.append(len(big) - 1)
    y = lax.broadcast_in_dim(x, tuple(big), tuple(dims))
    return [lax.reshape(y, eqn.outvars[0].aval.shape)]


def _split(eqn: _Eqn, x: Any) -> list[Any]:
    axis = eqn.params["axis"]
    outs = []
    start = 0
    for size in eqn.params["sizes"]:
        outs.append(lax.slice_in_dim(x, start, start + size, axis=axis))
        start += size
    return outs


def _bool_reduce(kind: str) -> _Rule:
    def rule(eqn: _Eqn, x: Any) -> list[Any]:
        axes = tuple(eqn.params["axes"])
        if x.dtype != np.bool_:
            if kind == "prod":
                return [_fold(x, axes, lax.mul)]
            if kind == "xor" and jnp.issubdtype(x.dtype, jnp.integer):
                return [_fold(x, axes, lax.bitwise_xor)]
            raise NotImplementedError(f"reduce_{kind} of {x.dtype}")
        if kind in ("and", "prod"):
            return [lax.reduce_min_p.bind(x, axes=axes, out_sharding=None)]
        if kind == "or":
            return [lax.reduce_max_p.bind(x, axes=axes, out_sharding=None)]
        # xor: the parity of the number of true elements.
        n = lax.reduce_sum_p.bind(lax.convert_element_type(x, np.int32), axes=axes, out_sharding=None)
        return [lax.ne(lax.rem(n, np.int32(2)), np.int32(0))]

    return rule


def _fold(x: Any, axes: Sequence[int], op: Callable[[Any, Any], Any]) -> Any:
    """`op` folded along `axes`, in index order (the product, the xor)."""
    for ax in sorted(axes, reverse=True):
        acc = lax.index_in_dim(x, 0, ax, keepdims=False)
        for i in range(1, x.shape[ax]):
            acc = op(acc, lax.index_in_dim(x, i, ax, keepdims=False))
        x = acc
    return x


def _total_order(cmp: Callable[[Any, Any], Any]) -> _Rule:
    """`le_to` and `lt_to`: comparisons in the total order of `lax.sort`
    (-0.0 equals 0.0 and NaNs are equal and largest, as JAX canonicalizes
    floats for sorting)."""

    def rule(eqn: _Eqn, x: Any, y: Any) -> list[Any]:
        if not jnp.issubdtype(x.dtype, jnp.floating):
            return [cmp(x, y)]
        return [cmp(_sort_key(x), _sort_key(y))]

    return rule


def _sort_key(x: Any) -> Any:
    """A signed integer with the order of the canonicalized float `x`."""
    x = lax.select(lax.eq(x, lax.full_like(x, 0)), lax.full_like(x, 0), x)
    x = lax.select(lax.ne(x, x), lax.full_like(x, np.nan), x)
    ity = {2: np.int16, 4: np.int32, 8: np.int64}[x.dtype.itemsize]
    bits = lax.bitcast_convert_type(x, ity)
    mask = lax.shift_right_logical(lax.shift_right_arithmetic(bits, ity(8 * x.dtype.itemsize - 1)), ity(1))
    return lax.bitwise_xor(bits, mask)


def _gather(eqn: _Eqn, operand: Any, indices: Any) -> list[Any]:
    """A gather that fills out-of-bounds slices (``FILL_OR_DROP``, the
    default of ``jnp.take``) becomes a ``PROMISE_IN_BOUNDS`` gather and a
    mask, as JAX lowers it."""
    from jax._src.lax import slicing

    p = eqn.params
    if p["mode"] != slicing.GatherScatterMode.FILL_OR_DROP:
        return [eqn.primitive.bind(operand, indices, **p)]
    fill = p["fill_value"]
    if fill is None:
        dtype = np.dtype(operand.dtype)
        if jnp.issubdtype(dtype, jnp.inexact):
            fill = np.nan
        elif jnp.issubdtype(dtype, jnp.signedinteger):
            fill = jnp.iinfo(dtype).min
        elif jnp.issubdtype(dtype, jnp.unsignedinteger):
            fill = jnp.iinfo(dtype).max
        else:
            fill = True
    extra: dict[str, Any] = {}
    # JAX 0.12.1 added a required `out_sharding` (the gather's own parameter).
    if "out_sharding" in inspect.signature(slicing._gather_fill).parameters:
        extra["out_sharding"] = p.get("out_sharding")
    out = slicing._gather_fill(
        operand,
        indices,
        dimension_numbers=p["dimension_numbers"],
        slice_sizes=p["slice_sizes"],
        unique_indices=p["unique_indices"],
        indices_are_sorted=p["indices_are_sorted"],
        fill_value=fill,
        output_shape=eqn.outvars[0].aval.shape,
        **extra,
    )
    return [out]


def _hi(eqn: _Eqn, *args: Any) -> list[Any]:
    from jax._src import hijax

    return list(hijax._call_hi_primitive_to_lojax(*args, _prim=eqn.params["_prim"]))


def _raw_avals(vars_: Sequence[jcore.Var]) -> list[jax.ShapeDtypeStruct]:
    return [_raw_aval(v.aval) for v in vars_]


def _cond(eqn: _Eqn, index: Any, *ops: Any) -> list[Any]:
    branches = [partial(_eval_closed, b) for b in eqn.params["branches"]]
    if len(branches) == 1:
        return branches[0](*ops)

    def call(f: Callable[..., list[Any]]) -> Callable[..., tuple[Any, ...]]:
        return lambda *xs: tuple(f(*xs))

    return list(lax.switch(index, [call(f) for f in branches], *ops))


def _while(eqn: _Eqn, *args: Any) -> list[Any]:
    p = eqn.params
    cn, bn = p["cond_nconsts"], p["body_nconsts"]
    cconsts, bconsts, init = args[:cn], args[cn : cn + bn], args[cn + bn :]

    def pred(carry: tuple[Any, ...]) -> Any:
        (out,) = _eval_closed(p["cond_jaxpr"], *cconsts, *carry)
        return out

    def body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(_eval_closed(p["body_jaxpr"], *bconsts, *carry))

    if not p["cond_jaxpr"].out_avals[0].shape:
        carry: tuple[Any, ...] = lax.while_loop(pred, body, tuple(init))
        return list(carry)

    # A batched predicate (from `vmap`): the loop runs while any element is
    # true, and each step keeps the new carry only where the predicate (of
    # the carry before the step) is true, as JAX lowers it.
    def cond_fun(carry: tuple[Any, ...]) -> Any:
        b = pred(carry)
        return lax.reduce_max_p.bind(b, axes=tuple(range(b.ndim)), out_sharding=None)

    def body_fun(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        b = pred(carry)
        new = body(carry)
        return tuple(
            lax.select(lax.broadcast_in_dim(b, x.shape, tuple(range(b.ndim))), x, old)
            for x, old in zip(new, carry, strict=True)
        )

    carry = lax.while_loop(cond_fun, body_fun, tuple(init))
    return list(carry)


def _scan(eqn: _Eqn, *args: Any) -> list[Any]:
    p = eqn.params
    if "num_consts" in p:
        nc, nk = p["num_consts"], p["num_carry"]
    else:
        # JAX 0.12: the structure of the inputs is (consts, carry, xs).
        nc, nk, _ = (len(t) for t in p["ft_in"].unpack())
    consts, init, xs = args[:nc], args[nc : nc + nk], args[nc + nk :]

    def f(carry: tuple[Any, ...], x: tuple[Any, ...]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        outs = _eval_closed(p["jaxpr"], *consts, *carry, *x)
        return tuple(outs[:nk]), tuple(outs[nk:])

    carry, ys = lax.scan(f, tuple(init), tuple(xs), length=p["length"], reverse=p["reverse"])
    return [*carry, *ys]


_RULES: dict[str, _Rule] = {}

# Rules that keep their primitive in some cases (`_pending` checks the
# others).
_CONDITIONAL = {"cond", "while", "scan", "gather", "reshape", "pow", "argmax", "argmin", "dot_general"}

# Rules that handle keys themselves (the others work on the raw key data)
# and that keep their primitive.
_KEY_AWARE = {"random_wrap", "random_unwrap", "random_seed", "random_split", "random_fold_in", "random_bits", "cond", "while", "scan"}


def _init_rules() -> None:
    if _RULES:
        return
    _RULES.update(_random_rules())
    _RULES.update(
        {
            "iota_2x32_shape": lambda eqn: _iota_2x32_shape(eqn),
            "squeeze": _squeeze,
            "reshape": _reshape,
            "pow": _pow,
            "argmax": _argminmax,
            "argmin": _argminmax,
            "empty": _empty,
            "add_any": _add_any,
            "asin": _asin,
            "acos": _acos,
            "atan": _atan,
            "dot_general": _dot_general,
            "stack": _stack,
            "unstack": _unstack,
            "tile": _tile,
            "split": _split,
            "reduce_and": _bool_reduce("and"),
            "reduce_or": _bool_reduce("or"),
            "reduce_xor": _bool_reduce("xor"),
            "reduce_prod": _bool_reduce("prod"),
            "call_hi_primitive": _hi,
            "gather": _gather,
            "le_to": _total_order(lax.le),
            "lt_to": _total_order(lax.lt),
            "cond": _cond,
            "while": _while,
            "scan": _scan,
        }
    )


def rewrite(closed: jcore.ClosedJaxpr) -> jcore.ClosedJaxpr:
    """Rewrites a closed jaxpr into the primitives of ruxla's IR (see the
    module's description). Typed keys among the inputs and outputs become
    their raw ``uint32`` data."""
    _init_rules()
    # JAX's implementations used by the rules (the PRNG) bring calls and
    # primitives that are rewritten in turn.
    for _ in range(4):
        avals = _raw_avals(closed.jaxpr.invars)
        closed = jax.make_jaxpr(lambda *xs: _eval_closed(closed, *xs))(*avals)
        if not _pending(closed.jaxpr):
            return closed
    raise NotImplementedError(f"the rewriting does not converge: {sorted(_pending(closed.jaxpr))}")


def _pending(jaxpr: jcore.Jaxpr) -> set[str]:
    """The primitives of `jaxpr` (and its sub-jaxprs) that the rewriting
    removes."""
    out: set[str] = set()
    e: _Eqn
    for e in jaxpr.eqns:
        name = e.primitive.name
        if name in _CALLS or name in _IDENTITY or (name in _RULES and name not in _CONDITIONAL):
            out.add(name)
        elif name == "pow" and e.invars[0].aval.dtype != e.invars[1].aval.dtype:
            out.add("pow (integer exponent)")
        elif name in ("argmax", "argmin") and e.invars[0].aval.dtype == np.bool_:
            out.add(f"{name} (bool)")
        elif name == "dot_general" and len({v.aval.dtype for v in [*e.invars, *e.outvars]}) > 1:
            out.add("dot_general (mixed types)")
        elif name == "reshape" and e.params.get("dimensions") is not None:
            out.add("reshape (dimensions)")
        elif name == "gather" and e.params["mode"].name == "FILL_OR_DROP":
            out.add("gather (fill)")
        elif name == "while" and e.params["cond_jaxpr"].out_avals[0].shape:
            out.add("batched while")
        for v in e.params.values():
            for sub in v if isinstance(v, (tuple, list)) else [v]:
                if isinstance(sub, (jcore.ClosedJaxpr, jcore.Jaxpr)):
                    out |= _pending(_as_closed(sub).jaxpr)
    return out


# ---------------------------------------------------------------------------
# JSON.


def _b64(a: ArrayLike) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype.byteorder == ">":
        a = a.byteswap().view(a.dtype.newbyteorder("<"))
    return base64.b64encode(a.tobytes()).decode("ascii")


class _Writer:
    def __init__(self) -> None:
        self.ids: dict[Any, int] = {}

    def var(self, v: Any) -> dict[str, Any]:
        if v not in self.ids:
            self.ids[v] = len(self.ids)
        aval = v.aval
        return {"id": self.ids[v], "dtype": _dtype_name(aval.dtype), "shape": [int(d) for d in aval.shape]}

    def atom(self, a: Any) -> dict[str, Any]:
        if isinstance(a, jcore.Literal):
            val = np.asarray(a.val, dtype=a.aval.dtype)  # type: ignore[attr-defined]
            if val.shape != ():
                raise TypeError("non-scalar literal")
            return {"lit": _b64(val), "dtype": _dtype_name(val.dtype)}
        if a not in self.ids:
            raise KeyError(f"{a} is used before it is defined")
        return {"var": self.ids[a]}

    def function(self, closed: jcore.ClosedJaxpr | jcore.Jaxpr) -> dict[str, Any]:
        closed = _as_closed(closed)
        j = closed.jaxpr
        consts = []
        for v, c in zip(j.constvars, closed.consts, strict=True):
            d = self.var(v)
            d["data"] = _b64(np.asarray(c, dtype=v.aval.dtype))  # type: ignore[attr-defined]
            consts.append(d)
        invars = [self.var(v) for v in j.invars]
        eqns = []
        for e in j.eqns:
            inputs = [self.atom(a) for a in e.invars]
            params = {k: self.param(v) for k, v in e.params.items()}
            if e.primitive.name == "scan" and "num_consts" not in e.params:
                nc, nk, _ = (len(t) for t in e.params["ft_in"].unpack())
                params["num_consts"], params["num_carry"] = nc, nk
            outputs = [self.var(v) for v in e.outvars]
            eqns.append({"prim": e.primitive.name, "inputs": inputs, "outputs": outputs, "params": params})
        outvars = [self.atom(a) for a in j.outvars]
        return {"invars": invars, "constvars": consts, "eqns": eqns, "outvars": outvars}

    def param(self, v: Any) -> Any:
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v)
        if isinstance(v, (jcore.ClosedJaxpr, jcore.Jaxpr)):
            return {"function": self.function(v)}
        if isinstance(v, (np.dtype, type)) or hasattr(v, "dtype") and isinstance(v, np.generic):
            try:
                return _dtype_name(v)
            except TypeError:
                return {"opaque": repr(v)}
        if isinstance(v, enum.Enum):
            return v.name
        if isinstance(v, tuple) and hasattr(v, "_fields"):
            return {k: self.param(getattr(v, k)) for k in v._fields}
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return {f.name: self.param(getattr(v, f.name)) for f in dataclasses.fields(v)}
        if isinstance(v, (tuple, list)):
            return [self.param(x) for x in v]
        try:
            return _dtype_name(v)
        except TypeError:
            return {"opaque": repr(v)}


def to_json(closed: jcore.ClosedJaxpr) -> dict[str, Any]:
    """The JSON document of a closed jaxpr that has been rewritten
    (``rewrite``)."""
    return {"format_version": FORMAT_VERSION, "jax_version": jax.__version__, "function": _Writer().function(closed)}


def export_jaxpr(fn: Callable[..., Any], *args: Any) -> str:
    """Traces ``fn(*args)`` and returns the JSON document that ruxla imports
    (``ruxla_import::from_json``). The inputs and outputs are the leaves of
    the argument and result pytrees in order; typed keys are their raw data.

    Example::

        import jax, ruxla

        doc = ruxla.export_jaxpr(lambda x: jnp.sin(x) * 2, jnp.zeros(3))
    """
    closed = jax.make_jaxpr(fn)(*args)
    return json.dumps(to_json(rewrite(closed)), separators=(",", ":"))


# ---------------------------------------------------------------------------
# Environments.

MANIFEST_VERSION = 1


def export_env(
    path: str | Path,
    *,
    name: str,
    reset: Callable[[Any], tuple[Any, Any]],
    step: Callable[[Any, Any, Any], tuple[Any, ...]],
    key: Any,
    action: Any,
    action_space: dict[str, Any],
    legal_action_mask: Callable[[Any], Any] | None = None,
) -> tuple[jax.tree_util.PyTreeDef, jax.tree_util.PyTreeDef]:
    """Writes an environment written in JAX to the directory ``path`` for
    ruxla to import (``ruxla_env::jax_env::load_functions``) and compile ahead
    of time (``ruxla_env::compiled::generate_from_functions``).

    ``reset(key) -> (obs, state)`` and ``step(key, state, action) -> (obs,
    state, reward, terminated, truncated, final_obs, discount)`` (the step
    with the automatic reset, as ruxla's ``Environment::step``) work on
    pytrees; ``legal_action_mask(state)`` gives the legal joint actions, if
    any. The parameters must be constants of the functions. ``key`` (a raw
    ``uint32[2]`` key) and ``action`` are examples. ``action_space`` is
    ``{"kind": "discrete", "n": n}``, ``{"kind": "multi_discrete", "nvec":
    [...]}``, or ``{"kind": "box", "low": [...], "high": [...], "shape":
    [...]}``.

    Returns the tree structures of the observation and the state.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    obs, state = jax.eval_shape(reset, key)
    obs_tree = jax.tree.structure(obs)
    state_tree = jax.tree.structure(state)
    num_obs = obs_tree.num_leaves  # type: ignore[attr-defined]

    def reset_flat(k: Any) -> tuple[Any, ...]:
        o, s = reset(k)
        return (*jax.tree.leaves(o), *jax.tree.leaves(s))

    def step_flat(k: Any, *args: Any) -> tuple[Any, ...]:
        s = jax.tree.unflatten(state_tree, args[:-1])
        o, s, r, term, trunc, final, disc = step(k, s, args[-1])
        return (
            *jax.tree.leaves(o),
            *jax.tree.leaves(s),
            jnp.asarray(r, jnp.float32),
            jnp.asarray(term, jnp.bool_),
            jnp.asarray(trunc, jnp.bool_),
            *jax.tree.leaves(final),
            jnp.asarray(disc, jnp.float32),
        )

    state_leaves = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in jax.tree.leaves(state)]
    docs = {
        "reset": export_jaxpr(reset_flat, key),
        "step": export_jaxpr(step_flat, key, *state_leaves, action),
    }
    if legal_action_mask is not None:
        docs["legal_action_mask"] = export_jaxpr(
            lambda *xs: legal_action_mask(jax.tree.unflatten(state_tree, xs)), *state_leaves
        )
    for k, doc in docs.items():
        (path / f"{k}.json").write_text(doc)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "num_obs": num_obs,
        "action_space": action_space,
        "jax_version": jax.__version__,
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return obs_tree, state_tree
