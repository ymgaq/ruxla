//! Differentiation rules of the linear structural primitives,
//! `reduce_sum`, and `dot_general`, following JAX's.

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::{AVal, Atom, DotDims, Error, Params, Prim, Result, Value};
use ruxla_kernels::array::ReduceOp;

use crate::ad::{add_tangents, bind1, convert, instantiate, scalar, zeros};
use crate::elementwise::SUB;
use crate::indexing::{DOT_GENERAL, REDUCE_SUM};
use crate::structural::{
    BROADCAST_IN_DIM, DYNAMIC_SLICE, DYNAMIC_UPDATE_SLICE, PAD, RESHAPE, REV, SLICE, TRANSPOSE,
};

/// The JVP of a primitive that is linear in its only operand: the same
/// primitive applied to the tangent.
pub(crate) fn linear_jvp(
    cx: &mut dyn AdCx,
    prim: Prim,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let ans = cx.bind(prim, primals, params.clone())?;
    let t = match &tangents[0] {
        Some(t) => {
            let mut args = primals.to_vec();
            args[0] = t.clone();
            Some(bind1(cx, prim, &args, params.clone())?)
        }
        None => None,
    };
    Ok((ans, vec![t]))
}

/// The transpose of `broadcast_in_dim`: sums over the broadcast dimensions
/// and restores the operand's dimensions of size 1.
pub(crate) fn broadcast_in_dim_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    input: &TransposeInput,
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::BroadcastInDim {
        shape,
        broadcast_dimensions: dims,
    } = params
    else {
        return Err(Error::Malformed(String::from(
            "broadcast_in_dim parameters",
        )));
    };
    let Some(ct) = ct else {
        return Ok(vec![None]);
    };
    let operand = input.aval();
    // Operand dimensions of size 1 that were broadcast.
    let unit: Vec<usize> = (0..operand.shape.rank())
        .filter(|&i| operand.shape[i] == 1 && shape[dims[i]] != 1)
        .collect();
    let kept_dims: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter(|(i, _)| !unit.contains(i))
        .map(|(_, &d)| d)
        .collect();
    let axes: Vec<usize> = (0..shape.rank())
        .filter(|d| !kept_dims.contains(d))
        .collect();
    let summed = if axes.is_empty() {
        ct.clone()
    } else {
        bind1(
            cx,
            REDUCE_SUM,
            std::slice::from_ref(ct),
            Params::Reduce { axes },
        )?
    };
    if unit.is_empty() {
        return Ok(vec![Some(summed)]);
    }
    // `expand_dims(summed, unit)`, as `lax.expand_dims` writes it.
    let sdims = summed.aval().shape.rank();
    let bdims: Vec<usize> = (0..operand.shape.rank())
        .filter(|i| !unit.contains(i))
        .collect();
    debug_assert_eq!(bdims.len(), sdims);
    Ok(vec![Some(bind1(
        cx,
        BROADCAST_IN_DIM,
        &[summed],
        Params::BroadcastInDim {
            shape: operand.shape.clone(),
            broadcast_dimensions: bdims,
        },
    )?)])
}

/// The transpose of `reshape`.
pub(crate) fn reshape_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    input: &TransposeInput,
) -> Result<Vec<Tangent>> {
    let shape = input.aval().shape;
    Ok(vec![
        ct.as_ref()
            .map(|ct| {
                bind1(
                    cx,
                    RESHAPE,
                    std::slice::from_ref(ct),
                    Params::Reshape { new_sizes: shape },
                )
            })
            .transpose()?,
    ])
}

/// The transpose of `transpose`: the inverse permutation.
pub(crate) fn transpose_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Transpose { permutation } = params else {
        return Err(Error::Malformed(String::from("transpose parameters")));
    };
    let mut inverse = vec![0; permutation.len()];
    for (i, &p) in permutation.iter().enumerate() {
        inverse[p] = i;
    }
    Ok(vec![
        ct.as_ref()
            .map(|ct| {
                bind1(
                    cx,
                    TRANSPOSE,
                    std::slice::from_ref(ct),
                    Params::Transpose {
                        permutation: inverse,
                    },
                )
            })
            .transpose()?,
    ])
}

/// The transpose of `reduce_sum`: the cotangent broadcast back.
pub(crate) fn reduce_sum_transpose(
    cx: &mut dyn AdCx,
    op: ReduceOp,
    ct: &Tangent,
    input: &TransposeInput,
    params: &Params,
) -> Result<Vec<Tangent>> {
    if op != ReduceOp::Sum {
        return Err(Error::unsupported("reduce", "only reduce_sum is linear"));
    }
    let Params::Reduce { axes } = params else {
        return Err(Error::Malformed(String::from("reduce parameters")));
    };
    let operand = input.aval();
    let kept: Vec<usize> = (0..operand.shape.rank())
        .filter(|d| !axes.contains(d))
        .collect();
    Ok(vec![
        ct.as_ref()
            .map(|ct| {
                bind1(
                    cx,
                    BROADCAST_IN_DIM,
                    std::slice::from_ref(ct),
                    Params::BroadcastInDim {
                        shape: operand.shape.clone(),
                        broadcast_dimensions: kept,
                    },
                )
            })
            .transpose()?,
    ])
}

/// The JVP of `dot_general`: `dot(tx, y) + dot(x, ty)`.
pub(crate) fn dot_general_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let ans = bind1(cx, DOT_GENERAL, primals, params.clone())?;
    let a = tangents[0]
        .as_ref()
        .map(|t| {
            bind1(
                cx,
                DOT_GENERAL,
                &[t.clone(), primals[1].clone()],
                params.clone(),
            )
        })
        .transpose()?;
    let b = tangents[1]
        .as_ref()
        .map(|t| {
            bind1(
                cx,
                DOT_GENERAL,
                &[primals[0].clone(), t.clone()],
                params.clone(),
            )
        })
        .transpose()?;
    Ok((vec![ans], vec![add_tangents(cx, a, b)?]))
}

/// Consecutive ranges with the lengths of `lens`.
fn ranges_like(lens: &[usize]) -> Vec<Vec<usize>> {
    let mut start = 0;
    lens.iter()
        .map(|&n| {
            let r = (start..start + n).collect();
            start += n;
            r
        })
        .collect()
}

/// JAX's `_dot_general_transpose_lhs`: the cotangent of the left operand.
fn transpose_lhs(
    cx: &mut dyn AdCx,
    g: &Atom,
    x_aval: &ruxla_ir::AVal,
    y: &Atom,
    d: &DotDims,
    params: &Params,
    swap_ans: bool,
) -> Result<Atom> {
    let x_ndim = x_aval.shape.rank();
    let y_ndim = y.aval().shape.rank();
    let x_kept: Vec<usize> = (0..x_ndim)
        .filter(|i| !d.lhs_contracting.contains(i) && !d.lhs_batch.contains(i))
        .collect();
    let y_kept: Vec<usize> = (0..y_ndim)
        .filter(|i| !d.rhs_contracting.contains(i) && !d.rhs_batch.contains(i))
        .collect();
    let (ans_batch, ans_y) = if swap_ans {
        let r = ranges_like(&[d.lhs_batch.len(), y_kept.len(), x_kept.len()]);
        (r[0].clone(), r[1].clone())
    } else {
        let r = ranges_like(&[d.lhs_batch.len(), x_kept.len(), y_kept.len()]);
        (r[0].clone(), r[2].clone())
    };
    let dims = DotDims {
        lhs_contracting: ans_y,
        rhs_contracting: y_kept.clone(),
        lhs_batch: ans_batch,
        rhs_batch: d.rhs_batch.clone(),
    };
    // x_contract sorted by y_contract.
    let mut order: Vec<usize> = (0..d.rhs_contracting.len()).collect();
    order.sort_by_key(|&i| d.rhs_contracting[i]);
    let x_contract_sorted: Vec<usize> = order.iter().map(|&i| d.lhs_contracting[i]).collect();
    let mut seq: Vec<usize> = d.lhs_batch.clone();
    seq.extend(&x_kept);
    seq.extend(&x_contract_sorted);
    let mut out_axes: Vec<usize> = (0..seq.len()).collect();
    out_axes.sort_by_key(|&i| seq[i]);
    let Params::DotGeneral {
        precision,
        preferred_element_type,
        ..
    } = params
    else {
        return Err(Error::Malformed(String::from("dot_general parameters")));
    };
    let prod = bind1(
        cx,
        DOT_GENERAL,
        &[g.clone(), y.clone()],
        Params::DotGeneral {
            dimension_numbers: dims,
            precision: *precision,
            preferred_element_type: *preferred_element_type,
        },
    )?;
    let t = if out_axes.iter().enumerate().all(|(i, &a)| i == a) {
        prod
    } else {
        bind1(
            cx,
            TRANSPOSE,
            &[prod],
            Params::Transpose {
                permutation: out_axes,
            },
        )?
    };
    convert(cx, &t, x_aval.dtype)
}

/// The transpose of `dot_general` (linear in one operand).
pub(crate) fn dot_general_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::DotGeneral {
        dimension_numbers: d,
        ..
    } = params
    else {
        return Err(Error::Malformed(String::from("dot_general parameters")));
    };
    let Some(g) = ct else {
        return Ok(vec![None, None]);
    };
    match (inputs[0].is_linear(), inputs[1].is_linear()) {
        (true, false) => {
            let x = transpose_lhs(
                cx,
                g,
                &inputs[0].aval(),
                inputs[1].constant(),
                d,
                params,
                false,
            )?;
            Ok(vec![Some(x), None])
        }
        (false, true) => {
            let swapped = DotDims {
                lhs_contracting: d.rhs_contracting.clone(),
                rhs_contracting: d.lhs_contracting.clone(),
                lhs_batch: d.rhs_batch.clone(),
                rhs_batch: d.lhs_batch.clone(),
            };
            let y = transpose_lhs(
                cx,
                g,
                &inputs[1].aval(),
                inputs[0].constant(),
                &swapped,
                params,
                true,
            )?;
            Ok(vec![None, Some(y)])
        }
        _ => Err(Error::unsupported(
            "dot_general",
            "a product of two linear values is not linear",
        )),
    }
}

/// The JVP of a primitive that is linear in all its operands jointly, as
/// JAX's `ad.linear_jvp` (`deflinear2`): the same primitive applied to the
/// tangents, with symbolic zeros instantiated.
pub(crate) fn linear_jvp_all(
    cx: &mut dyn AdCx,
    prim: Prim,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let ans = bind1(cx, prim, primals, params.clone())?;
    if tangents.iter().all(Option::is_none) {
        return Ok((vec![ans], vec![None]));
    }
    let args = primals
        .iter()
        .zip(tangents)
        .map(|(p, t)| instantiate(cx, t, &p.aval()))
        .collect::<Result<Vec<_>>>()?;
    let t = bind1(cx, prim, &args, params.clone())?;
    Ok((vec![ans], vec![Some(t)]))
}

/// The transpose of `slice`: the cotangent padded with zeros back to the
/// operand's shape (interior padding for strides), as JAX's
/// `_slice_transpose_fancy`.
pub(crate) fn slice_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    input: &TransposeInput,
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Slice {
        start_indices,
        limit_indices,
        strides,
    } = params
    else {
        return Err(Error::Malformed(String::from("slice parameters")));
    };
    let Some(ct) = ct else {
        return Ok(vec![None]);
    };
    let operand = input.aval();
    let ct_shape = ct.aval().shape;
    let unit = strides.iter().all(|&s| s == 1);
    let padding_config = (0..operand.shape.rank())
        .map(|i| {
            let start = start_indices[i];
            if unit {
                (
                    start as i64,
                    (operand.shape[i] - limit_indices[i]) as i64,
                    0,
                )
            } else {
                let n = ct_shape[i];
                let real_limit = start + if n == 0 { 0 } else { 1 + (n - 1) * strides[i] };
                (
                    start as i64,
                    (operand.shape[i] - real_limit) as i64,
                    strides[i] - 1,
                )
            }
        })
        .collect();
    let zero = scalar(ct.aval().dtype, Value::Int(0));
    Ok(vec![Some(bind1(
        cx,
        PAD,
        &[ct.clone(), zero],
        Params::Pad { padding_config },
    )?)])
}

/// The transpose of `rev`: the cotangent reversed.
pub(crate) fn rev_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    params: &Params,
) -> Result<Vec<Tangent>> {
    Ok(vec![
        ct.as_ref()
            .map(|ct| bind1(cx, REV, std::slice::from_ref(ct), params.clone()))
            .transpose()?,
    ])
}

/// The transpose of `concatenate`: the pieces of the cotangent. JAX 0.12
/// emits one `split`, which ruxla does not have; slices along the dimension
/// compute the same (and are what JAX emitted before `split`).
pub(crate) fn concatenate_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Concatenate { dimension } = *params else {
        return Err(Error::Malformed(String::from("concatenate parameters")));
    };
    let Some(ct) = ct else {
        return Ok(vec![None; inputs.len()]);
    };
    let shape = ct.aval().shape;
    let mut start = 0;
    let mut out = Vec::with_capacity(inputs.len());
    for input in inputs {
        let n = input.aval().shape[dimension];
        if input.is_linear() {
            let mut start_indices = vec![0; shape.rank()];
            let mut limit_indices = shape.dims().to_vec();
            start_indices[dimension] = start;
            limit_indices[dimension] = start + n;
            out.push(Some(bind1(
                cx,
                SLICE,
                std::slice::from_ref(ct),
                Params::Slice {
                    start_indices,
                    limit_indices,
                    strides: vec![1; shape.rank()],
                },
            )?));
        } else {
            out.push(None);
        }
        start += n;
    }
    Ok(out)
}

/// The transpose of `pad`, as JAX's `_pad_transpose`: the operand's
/// cotangent is the cotangent with the edge padding removed and the
/// interior padding skipped; the padding value's is the sum of the rest.
pub(crate) fn pad_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Pad { padding_config } = params else {
        return Err(Error::Malformed(String::from("pad parameters")));
    };
    let Some(t) = ct else {
        return Ok(vec![None, None]);
    };
    let dtype = t.aval().dtype;
    let rank = padding_config.len();
    let unpad_config = padding_config
        .iter()
        .map(|&(lo, hi, _)| (-lo, -hi, 0))
        .collect();
    let zero = scalar(dtype, Value::Float(0.0));
    let unpadded = bind1(
        cx,
        PAD,
        &[t.clone(), zero],
        Params::Pad {
            padding_config: unpad_config,
        },
    )?;
    let t_operand = bind1(
        cx,
        SLICE,
        std::slice::from_ref(&unpadded),
        Params::Slice {
            start_indices: vec![0; rank],
            limit_indices: unpadded.aval().shape.dims().to_vec(),
            strides: padding_config.iter().map(|c| c.2 + 1).collect(),
        },
    )?;
    let t_padv = if inputs[1].is_linear() {
        let total = |cx: &mut dyn AdCx, x: &Atom| {
            bind1(
                cx,
                REDUCE_SUM,
                std::slice::from_ref(x),
                Params::Reduce {
                    axes: (0..rank).collect(),
                },
            )
        };
        let a = total(cx, t)?;
        let b = total(cx, &t_operand)?;
        Some(bind1(cx, SUB, &[a, b], Params::None)?)
    } else {
        None
    };
    let t_operand = inputs[0].is_linear().then_some(t_operand);
    Ok(vec![t_operand, t_padv])
}

/// The transpose of `dynamic_slice`, as JAX's
/// `_dynamic_slice_transpose_fancy`: the cotangent written into zeros.
pub(crate) fn dynamic_slice_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
) -> Result<Vec<Tangent>> {
    let mut out = vec![None; inputs.len()];
    let Some(ct) = ct else {
        return Ok(out);
    };
    let operand = inputs[0].aval();
    // Zeros of the cotangent's type, as JAX writes it.
    let zeros = zeros(cx, &AVal::new(operand.shape, ct.aval().dtype))?;
    let mut args = vec![zeros, ct.clone()];
    args.extend(inputs[1..].iter().map(|s| s.constant().clone()));
    out[0] = Some(bind1(cx, DYNAMIC_UPDATE_SLICE, &args, Params::None)?);
    Ok(out)
}

/// The JVP of `dynamic_update_slice`, as JAX's `_dynamic_update_slice_jvp`.
pub(crate) fn dynamic_update_slice_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let ans = bind1(cx, DYNAMIC_UPDATE_SLICE, primals, Params::None)?;
    if tangents[0].is_none() && tangents[1].is_none() {
        return Ok((vec![ans], vec![None]));
    }
    let g_operand = instantiate(cx, &tangents[0], &primals[0].aval())?;
    let g_update = instantiate(cx, &tangents[1], &primals[1].aval())?;
    let mut args = vec![g_operand, g_update];
    args.extend_from_slice(&primals[2..]);
    let t = bind1(cx, DYNAMIC_UPDATE_SLICE, &args, Params::None)?;
    Ok((vec![ans], vec![Some(t)]))
}

/// The transpose of `dynamic_update_slice`, as JAX's
/// `_dynamic_update_slice_transpose_rule`: the operand's cotangent is the
/// cotangent with zeros written over the update; the update's is the slice
/// of the cotangent.
pub(crate) fn dynamic_update_slice_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
) -> Result<Vec<Tangent>> {
    let mut out = vec![None; inputs.len()];
    let Some(t) = ct else {
        return Ok(out);
    };
    let update_shape = inputs[1].aval().shape;
    let starts: Vec<Atom> = inputs[2..].iter().map(|s| s.constant().clone()).collect();
    if inputs[0].is_linear() {
        let zeros = zeros(cx, &AVal::new(update_shape.clone(), t.aval().dtype))?;
        let mut args = vec![t.clone(), zeros];
        args.extend(starts.iter().cloned());
        out[0] = Some(bind1(cx, DYNAMIC_UPDATE_SLICE, &args, Params::None)?);
    }
    if inputs[1].is_linear() {
        let mut args = vec![t.clone()];
        args.extend(starts);
        out[1] = Some(bind1(
            cx,
            DYNAMIC_SLICE,
            &args,
            Params::DynamicSlice {
                slice_sizes: update_shape.dims().to_vec(),
            },
        )?);
    }
    Ok(out)
}
