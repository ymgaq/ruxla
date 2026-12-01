//! Helpers for batching rules (`vmap`), shared by the primitives and the
//! `vmap` driver in `ruxla-transforms`.
//!
//! The rules follow JAX's batching rules, so that a function batched by
//! ruxla compiles to the same program as one batched by JAX.

use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::{Atom, DType, Error, HostArray, Literal, Params, Prim, Result, Shape, Value};

use crate::structural::{BROADCAST_IN_DIM, TRANSPOSE};

/// Applies a primitive with one output.
pub(crate) fn bind1(
    cx: &mut dyn BatchCx,
    prim: Prim,
    inputs: &[Atom],
    params: Params,
) -> Result<Atom> {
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

/// Returns `dims` with `size` inserted at position `at`.
pub fn insert_dim(dims: &[usize], at: usize, size: usize) -> Vec<usize> {
    let mut dims = dims.to_vec();
    dims.insert(at, size);
    dims
}

/// Maps a dimension of one example to the dimension of the batched value
/// whose batch dimension is `bdim`.
pub fn batched_dim(dim: usize, bdim: usize) -> usize {
    if dim < bdim { dim } else { dim + 1 }
}

/// Returns `x` with its batch dimension at `to`, broadcasting it if it is
/// unbatched.
///
/// # Errors
///
/// Returns an error if `to` is out of range.
pub fn move_bdim(cx: &mut dyn BatchCx, x: &Batched, to: usize) -> Result<Atom> {
    let aval = x.atom.aval();
    match x.bdim {
        Some(d) if d == to => Ok(x.atom.clone()),
        Some(d) => {
            // Result dimension `i` takes operand dimension `permutation[i]`.
            let mut permutation: Vec<usize> = (0..aval.shape.rank()).filter(|&i| i != d).collect();
            permutation.insert(to, d);
            bind1(
                cx,
                TRANSPOSE,
                std::slice::from_ref(&x.atom),
                Params::Transpose { permutation },
            )
        }
        None => {
            let shape = insert_dim(aval.shape.dims(), to, cx.axis_size());
            let broadcast_dimensions = (0..aval.shape.rank()).map(|i| batched_dim(i, to)).collect();
            bind1(
                cx,
                BROADCAST_IN_DIM,
                std::slice::from_ref(&x.atom),
                Params::BroadcastInDim {
                    shape: shape.into(),
                    broadcast_dimensions,
                },
            )
        }
    }
}

/// Returns `x` with its batch dimension first, broadcasting it if it is
/// unbatched.
///
/// # Errors
///
/// See [`move_bdim`].
pub fn bdim_at_front(cx: &mut dyn BatchCx, x: &Batched) -> Result<Atom> {
    move_bdim(cx, x, 0)
}

/// Broadcasts a batched value whose examples are scalars (shape `[n]`) to
/// the batched shape `[n, example_shape...]`.
pub(crate) fn broadcast_example_scalar(
    cx: &mut dyn BatchCx,
    x: &Atom,
    example_shape: &Shape,
) -> Result<Atom> {
    if example_shape.rank() == 0 {
        return Ok(x.clone());
    }
    let shape = insert_dim(example_shape.dims(), 0, cx.axis_size());
    bind1(
        cx,
        BROADCAST_IN_DIM,
        std::slice::from_ref(x),
        Params::BroadcastInDim {
            shape: shape.into(),
            broadcast_dimensions: vec![0],
        },
    )
}

/// A scalar literal.
pub(crate) fn literal(dtype: DType, value: Value) -> Atom {
    Atom::Lit(Literal::new(HostArray::full(Shape::scalar(), dtype, value)))
}

/// The batching rule of elementwise primitives, whose operands have the same
/// shape: operands batched at the same dimension are used as they are;
/// otherwise every operand is moved (or broadcast) to have its batch
/// dimension first.
///
/// # Errors
///
/// Returns an error from the primitive.
pub fn elementwise(
    cx: &mut dyn BatchCx,
    prim: Prim,
    inputs: &[Batched],
    params: &Params,
) -> Result<Vec<Batched>> {
    let first = inputs.iter().find_map(|x| x.bdim);
    let Some(first) = first else {
        let atoms: Vec<Atom> = inputs.iter().map(|x| x.atom.clone()).collect();
        let outs = cx.bind(prim, &atoms, params.clone())?;
        return Ok(outs.into_iter().map(Batched::unmapped).collect());
    };
    let bdim = if inputs.iter().all(|x| x.bdim == Some(first)) {
        first
    } else {
        0
    };
    let atoms = inputs
        .iter()
        .map(|x| move_bdim(cx, x, bdim))
        .collect::<Result<Vec<_>>>()?;
    let outs = cx.bind(prim, &atoms, params.clone())?;
    Ok(outs.into_iter().map(|a| Batched::mapped(a, bdim)).collect())
}

/// Returns the batch dimension of the operand of a primitive with one
/// operand, which is batched when its rule is called.
///
/// # Errors
///
/// Returns an error if the operand is not batched.
pub(crate) fn batched_operand(prim: &'static str, x: &Batched) -> Result<usize> {
    x.bdim.ok_or_else(|| {
        Error::Malformed(format!(
            "the batching rule of {prim} was called without batched operands"
        ))
    })
}
