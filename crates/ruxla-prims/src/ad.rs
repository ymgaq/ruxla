//! Helpers for differentiation rules, shared by the primitives and the
//! drivers in `ruxla-transforms`.
//!
//! The rules follow JAX's (`jax._src.lax`), so that ruxla's derivatives
//! compute the same as JAX's.

use ruxla_ir::ad::{AdCx, Tangent};
use ruxla_ir::{AVal, Atom, DType, Error, HostArray, Literal, Params, Prim, Result, Shape, Value};

use crate::elementwise::{ADD, CONVERT_ELEMENT_TYPE, MUL, NEG, SUB};
use crate::structural::BROADCAST_IN_DIM;

/// Applies a primitive with one output.
pub fn bind1(cx: &mut dyn AdCx, prim: Prim, inputs: &[Atom], params: Params) -> Result<Atom> {
    let mut outputs = cx.bind(prim, inputs, params)?;
    if outputs.len() != 1 {
        return Err(Error::Malformed(format!(
            "{} returned {} outputs, expected one",
            prim.name(),
            outputs.len()
        )));
    }
    Ok(outputs.remove(0))
}

/// A scalar literal of a type.
pub fn scalar(dtype: DType, value: Value) -> Atom {
    Atom::Lit(Literal::new(HostArray::full(Shape::scalar(), dtype, value)))
}

/// A scalar `value` broadcast to `aval`.
///
/// # Errors
///
/// Returns an error if the broadcast fails (it does not for valid avals).
pub fn full(cx: &mut dyn AdCx, aval: &AVal, value: Value) -> Result<Atom> {
    let s = scalar(aval.dtype, value);
    if aval.shape.rank() == 0 {
        return Ok(s);
    }
    bind1(
        cx,
        BROADCAST_IN_DIM,
        &[s],
        Params::BroadcastInDim {
            shape: aval.shape.clone(),
            broadcast_dimensions: Vec::new(),
        },
    )
}

/// Zeros of an abstract value.
///
/// # Errors
///
/// See [`full`].
pub fn zeros(cx: &mut dyn AdCx, aval: &AVal) -> Result<Atom> {
    full(cx, aval, Value::Int(0))
}

/// The tangent as an atom, with zeros of `aval` for a symbolic zero.
///
/// # Errors
///
/// See [`full`].
pub fn instantiate(cx: &mut dyn AdCx, t: &Tangent, aval: &AVal) -> Result<Atom> {
    match t {
        Some(a) => Ok(a.clone()),
        None => zeros(cx, aval),
    }
}

/// The sum of two tangents of the same type, skipping symbolic zeros.
///
/// # Errors
///
/// Returns an error if the types differ.
pub fn add_tangents(cx: &mut dyn AdCx, a: Tangent, b: Tangent) -> Result<Tangent> {
    Ok(match (a, b) {
        (None, t) | (t, None) => t,
        (Some(a), Some(b)) => Some(bind1(cx, ADD, &[a, b], Params::None)?),
    })
}

/// `a * b`, where `b` may be a symbolic zero.
///
/// # Errors
///
/// Returns an error if the types differ.
pub fn mul_tangent(cx: &mut dyn AdCx, t: &Tangent, by: &Atom) -> Result<Tangent> {
    t.as_ref()
        .map(|t| bind1(cx, MUL, &[t.clone(), by.clone()], Params::None))
        .transpose()
}

/// `-t`, skipping symbolic zeros.
///
/// # Errors
///
/// Returns an error if the primitive rejects the input.
pub fn neg_tangent(cx: &mut dyn AdCx, t: &Tangent) -> Result<Tangent> {
    t.as_ref()
        .map(|t| bind1(cx, NEG, std::slice::from_ref(t), Params::None))
        .transpose()
}

/// `a - b` for tangents, skipping symbolic zeros.
///
/// # Errors
///
/// Returns an error if the types differ.
pub fn sub_tangents(cx: &mut dyn AdCx, a: Tangent, b: Tangent) -> Result<Tangent> {
    Ok(match (a, b) {
        (t, None) => t,
        (None, Some(b)) => Some(bind1(cx, NEG, &[b], Params::None)?),
        (Some(a), Some(b)) => Some(bind1(cx, SUB, &[a, b], Params::None)?),
    })
}

/// Converts to another type (a no-op for the same type).
///
/// # Errors
///
/// Returns an error if the conversion is rejected.
pub fn convert(cx: &mut dyn AdCx, x: &Atom, dtype: DType) -> Result<Atom> {
    if x.aval().dtype == dtype {
        return Ok(x.clone());
    }
    bind1(
        cx,
        CONVERT_ELEMENT_TYPE,
        std::slice::from_ref(x),
        Params::Convert { new_dtype: dtype },
    )
}

/// Whether an abstract value has nonzero tangents (floats only).
pub fn differentiable(aval: &AVal) -> bool {
    ruxla_ir::ad::is_differentiable(aval)
}
