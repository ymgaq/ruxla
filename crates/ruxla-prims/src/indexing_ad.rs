//! Differentiation rules of `reduce_max`, `reduce_min`, `gather`, and the
//! scatter family, following JAX's (`jax._src.lax.lax` and
//! `jax._src.lax.slicing`).

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::{
    AVal, Atom, DType, DTypeKind, Error, GatherDims, GatherScatterMode, HostArray, Params, Prim,
    Result, ScatterDims, Shape, Value,
};

use crate::ad::{add_tangents, bind1, convert, full, instantiate, zeros};
use crate::elementwise::{ADD, AND, DIV, EQ, GE, LE, MUL, SELECT_N};
use crate::indexing::{GATHER, REDUCE_MIN, REDUCE_SUM, SCATTER, SCATTER_ADD, SCATTER_MUL};
use crate::structural::{BROADCAST_IN_DIM, IOTA, RESHAPE};
use crate::util::wrong_params;

fn bin(cx: &mut dyn AdCx, prim: Prim, x: &Atom, y: &Atom) -> Result<Atom> {
    bind1(cx, prim, &[x.clone(), y.clone()], Params::None)
}

/// `lax.select(pred, on_true, on_false)`.
fn select(cx: &mut dyn AdCx, pred: &Atom, on_true: &Atom, on_false: &Atom) -> Result<Atom> {
    bind1(
        cx,
        SELECT_N,
        &[pred.clone(), on_false.clone(), on_true.clone()],
        Params::None,
    )
}

fn broadcast(cx: &mut dyn AdCx, x: &Atom, shape: &Shape, dims: Vec<usize>) -> Result<Atom> {
    bind1(
        cx,
        BROADCAST_IN_DIM,
        std::slice::from_ref(x),
        Params::BroadcastInDim {
            shape: shape.clone(),
            broadcast_dimensions: dims,
        },
    )
}

fn reduce_sum(cx: &mut dyn AdCx, x: &Atom, axes: &[usize]) -> Result<Atom> {
    bind1(
        cx,
        REDUCE_SUM,
        std::slice::from_ref(x),
        Params::Reduce {
            axes: axes.to_vec(),
        },
    )
}

/// The JVP of `reduce_max` and `reduce_min`, as JAX's
/// `_reduce_chooser_jvp_rule`: the mean of the tangents at the locations of
/// the result.
pub(crate) fn reduce_chooser_jvp(
    cx: &mut dyn AdCx,
    prim: Prim,
    operand: &Atom,
    t: &Tangent,
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let Params::Reduce { axes } = params else {
        return Err(wrong_params(prim.name()));
    };
    let ans = bind1(cx, prim, std::slice::from_ref(operand), params.clone())?;
    let Some(g) = t else {
        return Ok((vec![ans], vec![None]));
    };
    let shape = operand.aval().shape;
    // JAX reshapes `ans` with unit dimensions at `axes` and compares with
    // implicit broadcasting; ruxla's comparisons take equal shapes.
    let kept: Vec<usize> = (0..shape.rank()).filter(|d| !axes.contains(d)).collect();
    let b = broadcast(cx, &ans, &shape, kept)?;
    let eq = bin(cx, EQ, operand, &b)?;
    let location_indicators = convert(cx, &eq, g.aval().dtype)?;
    let counts = reduce_sum(cx, &location_indicators, axes)?;
    let m = bin(cx, MUL, g, &location_indicators)?;
    let s = reduce_sum(cx, &m, axes)?;
    let t = bin(cx, DIV, &s, &counts)?;
    Ok((vec![ans], vec![Some(t)]))
}

/// The dimension numbers of the gather that is the inverse of a scatter.
fn inverse_gather_dims(d: &ScatterDims) -> GatherDims {
    GatherDims {
        offset_dims: d.update_window_dims.clone(),
        collapsed_slice_dims: d.inserted_window_dims.clone(),
        start_index_map: d.scatter_dims_to_operand_dims.clone(),
        operand_batching_dims: d.operand_batching_dims.clone(),
        start_indices_batching_dims: d.scatter_indices_batching_dims.clone(),
    }
}

/// The slice sizes of the gather that is the inverse of a scatter.
fn inverse_slice_sizes(operand_rank: usize, d: &ScatterDims, updates: &Shape) -> Vec<usize> {
    let mut pos = 0;
    (0..operand_rank)
        .map(|i| {
            if d.inserted_window_dims.contains(&i) || d.operand_batching_dims.contains(&i) {
                1
            } else {
                pos += 1;
                updates[d.update_window_dims[pos - 1]]
            }
        })
        .collect()
}

/// The value that `lax.gather` fills out-of-bounds slices with when its
/// `fill_value` is `None`.
fn default_fill(dtype: DType) -> Value {
    let bits = 8 * dtype.size_in_bytes() as u32;
    match dtype.kind() {
        DTypeKind::Float => Value::Float(f64::NAN),
        // NumPy's `complex(nan)`.
        DTypeKind::Complex => Value::Complex(f64::NAN, 0.0),
        DTypeKind::SignedInt => Value::Int(i64::MIN >> (64 - bits)),
        DTypeKind::UnsignedInt => Value::UInt(u64::MAX >> (64 - bits)),
        DTypeKind::Bool => Value::Bool(true),
    }
}

/// The options of a gather emitted by a rule.
struct GatherOpts<'a> {
    dims: &'a GatherDims,
    slice_sizes: &'a [usize],
    mode: GatherScatterMode,
    /// The fill value of the `FillOrDrop` mode (`None` for JAX's default).
    fill_value: Option<Value>,
    indices_are_sorted: bool,
    unique_indices: bool,
}

/// `lax.gather`. The `FillOrDrop` mode, which ruxla's `gather` does not
/// have, is emitted as JAX lowers it (`_gather_fill`): a gather that
/// promises in-bounds indices, and a mask that selects the fill value for
/// out-of-bounds slices.
fn gather(cx: &mut dyn AdCx, operand: &Atom, indices: &Atom, o: &GatherOpts<'_>) -> Result<Atom> {
    let params = |mode| Params::Gather {
        dimension_numbers: o.dims.clone(),
        slice_sizes: o.slice_sizes.to_vec(),
        mode,
        indices_are_sorted: o.indices_are_sorted,
        unique_indices: o.unique_indices,
    };
    if o.mode != GatherScatterMode::FillOrDrop {
        return bind1(
            cx,
            GATHER,
            &[operand.clone(), indices.clone()],
            params(o.mode),
        );
    }
    let operand_shape = operand.aval().shape;
    let index_dtype = if operand_shape.iter().all(|&n| n <= i32::MAX as usize) {
        DType::I32
    } else {
        DType::I64
    };
    let indices = convert(cx, indices, index_dtype)?;
    let idx_aval = indices.aval();
    let num_batch_dims = idx_aval.shape.rank() - 1;
    let upper: Vec<i64> = o
        .dims
        .start_index_map
        .iter()
        .map(|&m| (operand_shape[m] - o.slice_sizes[m]) as i64)
        .collect();
    let n = upper.len();
    let upper = cx.constant(HostArray::from_vec(upper, [n]).convert(index_dtype));
    let upper = broadcast(cx, &upper, &idx_aval.shape, vec![num_batch_dims])?;
    let zero = zeros(cx, &idx_aval)?;
    let ge = bin(cx, GE, &indices, &zero)?;
    let le = bin(cx, LE, &indices, &upper)?;
    let mask = bin(cx, AND, &ge, &le)?;
    // `reduce_and`, which is `reduce_min` of booleans in ruxla.
    let mask = bind1(
        cx,
        REDUCE_MIN,
        &[mask],
        Params::Reduce {
            axes: vec![num_batch_dims],
        },
    )?;
    let out = bind1(
        cx,
        GATHER,
        &[operand.clone(), indices],
        // JAX passes the sorting hint but not the uniqueness hint here.
        Params::Gather {
            dimension_numbers: o.dims.clone(),
            slice_sizes: o.slice_sizes.to_vec(),
            mode: GatherScatterMode::PromiseInBounds,
            indices_are_sorted: o.indices_are_sorted,
            unique_indices: false,
        },
    )?;
    let out_aval = out.aval();
    let batch_dims_in_output: Vec<usize> = (0..out_aval.shape.rank())
        .filter(|d| !o.dims.offset_dims.contains(d))
        .collect();
    let mask = broadcast(cx, &mask, &out_aval.shape, batch_dims_in_output)?;
    let fill_value = o.fill_value.unwrap_or_else(|| default_fill(out_aval.dtype));
    let fill = full(cx, &out_aval, fill_value)?;
    select(cx, &mask, &out, &fill)
}

/// The JVP of `gather`, as JAX's `_gather_jvp_rule`: the tangent gathered at
/// the same indices.
pub(crate) fn gather_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    crate::structural_ad::linear_jvp(cx, GATHER, primals, tangents, params)
}

/// The transpose of `gather`, as JAX's `_gather_transpose_fancy`: the
/// cotangent added into zeros at the same indices.
pub(crate) fn gather_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let Params::Gather {
        dimension_numbers: d,
        mode,
        indices_are_sorted,
        unique_indices,
        ..
    } = params
    else {
        return Err(wrong_params("gather"));
    };
    let Some(ct) = ct else {
        return Ok(vec![None, None]);
    };
    let operand = inputs[0].aval();
    let zeros = zeros(cx, &AVal::new(operand.shape, ct.aval().dtype))?;
    let scatter_dnums = ScatterDims {
        update_window_dims: d.offset_dims.clone(),
        inserted_window_dims: d.collapsed_slice_dims.clone(),
        scatter_dims_to_operand_dims: d.start_index_map.clone(),
        operand_batching_dims: d.operand_batching_dims.clone(),
        scatter_indices_batching_dims: d.start_indices_batching_dims.clone(),
    };
    let out = bind1(
        cx,
        SCATTER_ADD,
        &[zeros, inputs[1].constant().clone(), ct.clone()],
        Params::Scatter {
            dimension_numbers: scatter_dnums,
            mode: *mode,
            indices_are_sorted: *indices_are_sorted,
            unique_indices: *unique_indices,
        },
    )?;
    Ok(vec![Some(out), None])
}

/// The parameters of a scatter.
struct ScatterParams<'a> {
    dims: &'a ScatterDims,
    mode: GatherScatterMode,
    indices_are_sorted: bool,
    unique_indices: bool,
}

impl<'a> ScatterParams<'a> {
    fn of(name: &'static str, params: &'a Params) -> Result<Self> {
        let Params::Scatter {
            dimension_numbers,
            mode,
            indices_are_sorted,
            unique_indices,
        } = params
        else {
            return Err(wrong_params(name));
        };
        Ok(Self {
            dims: dimension_numbers,
            mode: *mode,
            indices_are_sorted: *indices_are_sorted,
            unique_indices: *unique_indices,
        })
    }

    fn params(&self) -> Params {
        Params::Scatter {
            dimension_numbers: self.dims.clone(),
            mode: self.mode,
            indices_are_sorted: self.indices_are_sorted,
            unique_indices: self.unique_indices,
        }
    }

    fn scatter(
        &self,
        cx: &mut dyn AdCx,
        prim: Prim,
        operand: &Atom,
        indices: &Atom,
        updates: &Atom,
    ) -> Result<Atom> {
        bind1(
            cx,
            prim,
            &[operand.clone(), indices.clone(), updates.clone()],
            self.params(),
        )
    }

    /// The inverse gather (`fill_value` for the `FillOrDrop` mode), with
    /// the hints when `hints`.
    fn gather(
        &self,
        cx: &mut dyn AdCx,
        x: &Atom,
        indices: &Atom,
        updates: &Shape,
        fill_value: Option<Value>,
        hints: bool,
    ) -> Result<Atom> {
        let dims = inverse_gather_dims(self.dims);
        let slice_sizes = inverse_slice_sizes(x.aval().shape.rank(), self.dims, updates);
        gather(
            cx,
            x,
            indices,
            &GatherOpts {
                dims: &dims,
                slice_sizes: &slice_sizes,
                mode: self.mode,
                fill_value,
                indices_are_sorted: hints && self.indices_are_sorted,
                unique_indices: hints && self.unique_indices,
            },
        )
    }
}

/// The JVP of `scatter-add`, as JAX's `_scatter_addsub_jvp`.
pub(crate) fn scatter_add_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let p = ScatterParams::of("scatter-add", params)?;
    let (operand, indices, updates) = (&primals[0], &primals[1], &primals[2]);
    let val_out = p.scatter(cx, SCATTER_ADD, operand, indices, updates)?;
    if tangents[0].is_none() && tangents[2].is_none() {
        return Ok((vec![val_out], vec![None]));
    }
    let g_operand = instantiate(cx, &tangents[0], &operand.aval())?;
    let g_updates = instantiate(cx, &tangents[2], &updates.aval())?;
    let t = p.scatter(cx, SCATTER_ADD, &g_operand, indices, &g_updates)?;
    Ok((vec![val_out], vec![Some(t)]))
}

/// The transpose of `scatter-add`, as JAX's
/// `_scatter_addsub_transpose_rule`: the operand's cotangent is the
/// cotangent; the updates' is the cotangent gathered at the indices.
pub(crate) fn scatter_add_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let p = ScatterParams::of("scatter-add", params)?;
    let Some(t) = ct else {
        return Ok(vec![None; 3]);
    };
    let operand_t = inputs[0].is_linear().then(|| t.clone());
    let update_t = if inputs[2].is_linear() {
        let zero = zero_of(t.aval().dtype);
        Some(p.gather(
            cx,
            t,
            inputs[1].constant(),
            &inputs[2].aval().shape,
            Some(zero),
            false,
        )?)
    } else {
        None
    };
    Ok(vec![operand_t, None, update_t])
}

fn zero_of(dtype: DType) -> Value {
    if dtype.is_float() {
        Value::Float(0.0)
    } else {
        Value::Int(0)
    }
}

const SCATTER_MUL_NOT_UNIQUE: &str =
    "gradients with respect to the updates need unique_indices=True, as in JAX";

/// The JVP of `scatter-mul`, as JAX's (`scatter_mul_p.bind(g, i, y)` for
/// the operand and `_scatter_mul_jvp_rhs` for the updates, which JAX
/// implements only for unique indices).
pub(crate) fn scatter_mul_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let p = ScatterParams::of("scatter-mul", params)?;
    let (x, i, y) = (&primals[0], &primals[1], &primals[2]);
    if tangents[2].is_some() && !p.unique_indices {
        return Err(Error::unsupported("scatter-mul", SCATTER_MUL_NOT_UNIQUE));
    }
    let val_out = p.scatter(cx, SCATTER_MUL, x, i, y)?;
    let lhs = tangents[0]
        .as_ref()
        .map(|g| p.scatter(cx, SCATTER_MUL, g, i, y))
        .transpose()?;
    let rhs = match &tangents[2] {
        Some(g) => {
            let z = zeros(cx, &x.aval())?;
            let s = p.scatter(cx, SCATTER_ADD, &z, i, g)?;
            Some(bin(cx, MUL, x, &s)?)
        }
        None => None,
    };
    Ok((vec![val_out], vec![add_tangents(cx, lhs, rhs)?]))
}

/// The transpose of `scatter-mul`, as JAX's `_scatter_mul_transpose_rule`.
pub(crate) fn scatter_mul_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let p = ScatterParams::of("scatter-mul", params)?;
    if inputs[0].is_linear() && inputs[2].is_linear() {
        return Err(Error::unsupported(
            "scatter-mul",
            "a product of two linear values is not linear",
        ));
    }
    let Some(t) = ct else {
        return Ok(vec![None; 3]);
    };
    let indices = inputs[1].constant();
    let mut out = vec![None; 3];
    if inputs[0].is_linear() {
        out[0] = Some(p.scatter(cx, SCATTER_MUL, t, indices, inputs[2].constant())?);
    }
    if inputs[2].is_linear() {
        if !p.unique_indices {
            return Err(Error::unsupported("scatter-mul", SCATTER_MUL_NOT_UNIQUE));
        }
        let m = bin(cx, MUL, t, inputs[0].constant())?;
        let zero = zero_of(t.aval().dtype);
        out[2] = Some(p.gather(cx, &m, indices, &inputs[2].aval().shape, Some(zero), false)?);
    }
    Ok(out)
}

/// The JVP of `scatter-min` and `scatter-max`, as JAX's
/// `_scatter_extremal_jvp`: where several values compete for a location,
/// the tangent is the mean of their tangents.
pub(crate) fn scatter_extremal_jvp(
    cx: &mut dyn AdCx,
    prim: Prim,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let p = ScatterParams::of(prim.name(), params)?;
    let (operand, indices, updates) = (&primals[0], &primals[1], &primals[2]);
    let val_out = p.scatter(cx, prim, operand, indices, updates)?;
    if tangents[0].is_none() && tangents[2].is_none() {
        return Ok((vec![val_out], vec![None]));
    }
    let operand_aval = operand.aval();
    let updates_aval = updates.aval();
    let g_operand = instantiate(cx, &tangents[0], &operand_aval)?;
    let g_updates = instantiate(cx, &tangents[2], &updates_aval)?;
    let ushape = &updates_aval.shape;
    let gather = |cx: &mut dyn AdCx, x: &Atom| p.gather(cx, x, indices, ushape, None, true);

    let initial_vals = gather(cx, operand)?;
    let target_vals = gather(cx, &val_out)?;
    let successful_updates = bin(cx, EQ, updates, &target_vals)?;
    let retained_values = bin(cx, EQ, &initial_vals, &target_vals)?;

    let ones = full(cx, &updates_aval, Value::Float(1.0))?;
    let zeros_u = zeros(cx, &updates_aval)?;
    let zeros_o = zeros(cx, &operand_aval)?;
    let picked = select(cx, &successful_updates, &ones, &zeros_u)?;
    let s = p.scatter(cx, SCATTER_ADD, &zeros_o, indices, &picked)?;
    let num_updates = gather(cx, &s)?;
    let zeros_o = zeros(cx, &operand_aval)?;
    let ones = full(cx, &updates_aval, Value::Float(1.0))?;
    let s = p.scatter(cx, SCATTER_ADD, &zeros_o, indices, &ones)?;
    let num_refs = gather(cx, &s)?;

    let n_aval = num_updates.aval();
    let c = |cx: &mut dyn AdCx, v: f64| full(cx, &n_aval, Value::Float(v));
    // `1.0 / (num_updates + 1)`.
    let inv_plus_one = |cx: &mut dyn AdCx| -> Result<Atom> {
        let one = c(cx, 1.0)?;
        let n1 = bin(cx, ADD, &num_updates, &one)?;
        let one = c(cx, 1.0)?;
        bin(cx, DIV, &one, &n1)
    };
    let a = inv_plus_one(cx)?;
    let one = c(cx, 1.0)?;
    let b = bin(cx, DIV, &one, &num_updates)?;
    let updates_normalizer = select(cx, &retained_values, &a, &b)?;
    let zeros_u = zeros(cx, &updates_aval)?;
    let updates_coef = select(cx, &successful_updates, &updates_normalizer, &zeros_u)?;
    let a = inv_plus_one(cx)?;
    let zeros_n = zeros(cx, &n_aval)?;
    let operand_normalizer = select(cx, &retained_values, &a, &zeros_n)?;
    let minus_one = c(cx, -1.0)?;
    let s = bin(cx, ADD, &minus_one, &operand_normalizer)?;
    let operand_coef = bin(cx, DIV, &s, &num_refs)?;

    let target_tangents = gather(cx, &g_operand)?;
    let a = bin(cx, MUL, &target_tangents, &operand_coef)?;
    let b = bin(cx, MUL, &g_updates, &updates_coef)?;
    let tangent_updates = bin(cx, ADD, &a, &b)?;
    let tangent_out = p.scatter(cx, SCATTER_ADD, &g_operand, indices, &tangent_updates)?;
    Ok((vec![val_out], vec![Some(tangent_out)]))
}

/// The JVP of `scatter`, as JAX's `_scatter_jvp`. Without unique indices,
/// which update wins is unspecified, so the rule scatters an ID for each
/// update, gathers them back to find the updates that won, and computes
/// the result and its tangent with `scatter-add` of the masked values.
pub(crate) fn scatter_jvp(
    cx: &mut dyn AdCx,
    primals: &[Atom],
    tangents: &[Tangent],
    params: &Params,
) -> Result<(Vec<Atom>, Vec<Tangent>)> {
    let p = ScatterParams::of("scatter", params)?;
    let (operand, indices, updates) = (&primals[0], &primals[1], &primals[2]);
    if tangents[0].is_none() && tangents[2].is_none() {
        let val_out = p.scatter(cx, SCATTER, operand, indices, updates)?;
        return Ok((vec![val_out], vec![None]));
    }
    let operand_aval = operand.aval();
    let updates_aval = updates.aval();
    let g_operand = instantiate(cx, &tangents[0], &operand_aval)?;
    let g_updates = instantiate(cx, &tangents[2], &updates_aval)?;

    if p.unique_indices {
        let val_out = p.scatter(cx, SCATTER, operand, indices, updates)?;
        let t = p.scatter(cx, SCATTER, &g_operand, indices, &g_updates)?;
        return Ok((vec![val_out], vec![Some(t)]));
    }

    // a) Scatter a positive ID for each update.
    let ushape = updates_aval.shape.clone();
    let ids_shape: Vec<usize> = (0..ushape.rank())
        .map(|i| {
            if p.dims.update_window_dims.contains(&i) {
                1
            } else {
                ushape[i]
            }
        })
        .collect();
    let num_ids: usize = ids_shape.iter().product();
    let id_dtype = if num_ids > u32::MAX as usize {
        DType::U64
    } else {
        DType::U32
    };
    let iota = bind1(
        cx,
        IOTA,
        &[],
        Params::Iota {
            dtype: id_dtype,
            shape: Shape::from(vec![num_ids]),
            dimension: 0,
        },
    )?;
    let ids = bind1(
        cx,
        RESHAPE,
        &[iota],
        Params::Reshape {
            new_sizes: Shape::from(ids_shape),
        },
    )?;
    let ones = full(cx, &AVal::new(ushape.clone(), id_dtype), Value::Int(1))?;
    // JAX adds with implicit broadcasting of the unit dimensions.
    let ids = broadcast(cx, &ids, &ushape, (0..ushape.rank()).collect())?;
    let update_ids = bin(cx, ADD, &ids, &ones)?;
    let id_zeros = zeros(cx, &AVal::new(operand_aval.shape.clone(), id_dtype))?;
    let scattered_ids = p.scatter(cx, SCATTER, &id_zeros, indices, &update_ids)?;

    // b) The inverse gather (with `lax.gather`'s default mode).
    let dims = inverse_gather_dims(p.dims);
    let slice_sizes = inverse_slice_sizes(operand_aval.shape.rank(), p.dims, &ushape);
    let gathered_update_ids = gather(
        cx,
        &scattered_ids,
        indices,
        &GatherOpts {
            dims: &dims,
            slice_sizes: &slice_sizes,
            mode: GatherScatterMode::PromiseInBounds,
            fill_value: None,
            indices_are_sorted: false,
            unique_indices: false,
        },
    )?;

    // c) Mask off the values that do not reach the result.
    let ids_aval = scattered_ids.aval();
    let mask_operand = |cx: &mut dyn AdCx, x: &Atom| -> Result<Atom> {
        let z = zeros(cx, &ids_aval)?;
        let kept = bin(cx, EQ, &scattered_ids, &z)?;
        let zx = zeros(cx, &x.aval())?;
        select(cx, &kept, x, &zx)
    };
    let mask_updates = |cx: &mut dyn AdCx, x: &Atom| -> Result<Atom> {
        let won = bin(cx, EQ, &update_ids, &gathered_update_ids)?;
        let zx = zeros(cx, &x.aval())?;
        select(cx, &won, x, &zx)
    };
    let masked_operand = mask_operand(cx, operand)?;
    let masked_updates = mask_updates(cx, updates)?;
    let masked_g_operand = mask_operand(cx, &g_operand)?;
    let masked_g_updates = mask_updates(cx, &g_updates)?;

    // d) Scatter-add the masked values.
    let val_out = p.scatter(cx, SCATTER_ADD, &masked_operand, indices, &masked_updates)?;
    let t = p.scatter(
        cx,
        SCATTER_ADD,
        &masked_g_operand,
        indices,
        &masked_g_updates,
    )?;
    Ok((vec![val_out], vec![Some(t)]))
}

/// The transpose of `scatter`, as JAX's `_scatter_transpose_rule`, which
/// is implemented only for unique indices.
pub(crate) fn scatter_transpose(
    cx: &mut dyn AdCx,
    ct: &Tangent,
    inputs: &[TransposeInput],
    params: &Params,
) -> Result<Vec<Tangent>> {
    let p = ScatterParams::of("scatter", params)?;
    if !p.unique_indices {
        return Err(Error::unsupported(
            "scatter",
            "the transpose needs unique_indices=True, as in JAX",
        ));
    }
    let Some(ct) = ct else {
        return Ok(vec![None; 3]);
    };
    let indices = inputs[1].constant();
    let updates_shape = inputs[2].aval().shape;
    let dtype = ct.aval().dtype;
    let mut out = vec![None; 3];
    if inputs[0].is_linear() {
        // Zeros where the updates were written.
        let z = zeros(cx, &AVal::new(updates_shape.clone(), dtype))?;
        out[0] = Some(p.scatter(cx, SCATTER, ct, indices, &z)?);
    }
    if inputs[2].is_linear() {
        out[2] = Some(p.gather(cx, ct, indices, &updates_shape, Some(zero_of(dtype)), false)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruxla_kernels::array as k;

    #[test]
    fn inverse_slice_sizes_are_the_scatter_window() {
        let d = ScatterDims {
            update_window_dims: vec![1],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            ..ScatterDims::default()
        };
        let updates = Shape::from(vec![4, 3]);
        assert_eq!(
            inverse_slice_sizes(2, &d, &updates),
            k::scatter_window(2, &updates, &d)
        );
    }

    #[test]
    fn default_fill_values_are_jaxs() {
        assert_eq!(default_fill(DType::I8), Value::Int(-128));
        assert_eq!(default_fill(DType::I64), Value::Int(i64::MIN));
        assert_eq!(default_fill(DType::U16), Value::UInt(65535));
        assert_eq!(default_fill(DType::U64), Value::UInt(u64::MAX));
        assert_eq!(default_fill(DType::Bool), Value::Bool(true));
    }
}
