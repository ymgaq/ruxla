//! `sort`, following JAX's `lax.sort_p`.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Region};
use ruxla_ir::{
    AVal, DType, DTypeKind, Error, EvalCx, GatherDims, GatherScatterMode, HostArray, Params, Prim,
    Primitive, Result, Shape, Value,
};
use ruxla_kernels::array as k;

use crate::ad::bind1;
use crate::batching::move_bdim;
use crate::indexing::GATHER;
use crate::structural::{BROADCAST_IN_DIM, IOTA};
use crate::util::wrong_params;

/// `sort`.
#[derive(Debug)]
pub(crate) struct Sort;

/// Sorts operands of the same shape along a dimension, lexicographically by
/// the first `num_keys` of them ([`Params::Sort`]). Floats are ordered as
/// `-inf < ... < 0 < ... < inf < NaN`, with `-0.0` equal to `0.0` and all
/// NaNs equal, as in JAX.
pub static SORT: Prim = Prim::new(&Sort);

fn sort_params(params: &Params) -> Result<(usize, bool, usize)> {
    match *params {
        Params::Sort {
            dimension,
            is_stable,
            num_keys,
        } => Ok((dimension, is_stable, num_keys)),
        _ => Err(wrong_params("sort")),
    }
}

/// `stablehlo.compare` with an explicit comparison type.
fn compare(
    cx: &mut dyn LowerCx,
    direction: &str,
    compare_type: &str,
    a: &HloValue,
    b: &HloValue,
) -> HloValue {
    let attrs = format!(
        "comparison_direction = #stablehlo<comparison_direction {direction}>, \
         compare_type = #stablehlo<comparison_type {compare_type}>"
    );
    cx.op1(
        "stablehlo.compare",
        &[a.clone(), b.clone()],
        &attrs,
        &AVal::scalar(DType::Bool),
    )
}

/// JAX's `_canonicalize_float_for_sort`: `-0.0` becomes `0.0`, and every
/// NaN becomes the same NaN.
fn canonicalize_float(cx: &mut dyn LowerCx, x: &HloValue) -> HloValue {
    let aval = x.aval.clone();
    let zero = cx.constant(&HostArray::zeros(Shape::scalar(), aval.dtype));
    let is_zero = compare(cx, "EQ", "FLOAT", x, &zero);
    let zero = cx.constant(&HostArray::zeros(Shape::scalar(), aval.dtype));
    let result = cx.op1("stablehlo.select", &[is_zero, zero, x.clone()], "", &aval);
    let is_nan = compare(cx, "NE", "FLOAT", x, x);
    let nan = cx.constant(&HostArray::full(
        Shape::scalar(),
        aval.dtype,
        Value::Float(f64::NAN),
    ));
    cx.op1("stablehlo.select", &[is_nan, nan, result], "", &aval)
}

/// The comparison type of keys after canonicalization, as JAX's lowering of
/// `lt` and `eq` picks it.
fn key_compare_type(dtype: DType) -> &'static str {
    match dtype.kind() {
        DTypeKind::Float | DTypeKind::Complex => "TOTALORDER",
        DTypeKind::SignedInt => "SIGNED",
        DTypeKind::UnsignedInt | DTypeKind::Bool => "UNSIGNED",
    }
}

impl Primitive for Sort {
    fn name(&self) -> &'static str {
        "sort"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let (dimension, _, num_keys) = sort_params(params)?;
        let Some(first) = inputs.first() else {
            return Err(Error::type_error(
                self.name(),
                "expected at least one operand",
            ));
        };
        if let Some(x) = inputs.iter().find(|x| x.shape != first.shape) {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "operands must have equal shapes, got [{}] and [{}]",
                    first.shape, x.shape
                ),
            ));
        }
        if dimension >= first.shape.rank() {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "dimension {dimension} is out of bounds for rank {}",
                    first.shape.rank()
                ),
            ));
        }
        if num_keys == 0 || num_keys > inputs.len() {
            return Err(Error::type_error(
                self.name(),
                format!(
                    "num_keys must be between 1 and the number of operands ({}), got {num_keys}",
                    inputs.len()
                ),
            ));
        }
        Ok(inputs.to_vec())
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (dimension, _, num_keys) = sort_params(params)?;
        let shape = inputs[0].shape().clone();
        let buffers: Vec<_> = inputs.iter().map(HostArray::buffer).collect();
        Ok(k::sort(&buffers, &shape, dimension, num_keys)
            .into_iter()
            .map(|b| HostArray::from_buffer(b, shape.clone()))
            .collect())
    }

    /// JAX's `_sort_batch_rule`: every operand gets the batch dimension of
    /// the first batched operand.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (dimension, is_stable, num_keys) = sort_params(params)?;
        let bdim = inputs.iter().find_map(|x| x.bdim).ok_or_else(|| {
            Error::Malformed(String::from(
                "the batching rule of sort was called without batched operands",
            ))
        })?;
        let atoms = inputs
            .iter()
            .map(|x| move_bdim(cx, x, bdim))
            .collect::<Result<Vec<_>>>()?;
        let outs = cx.bind(
            SORT,
            &atoms,
            Params::Sort {
                dimension: dimension + usize::from(bdim <= dimension),
                is_stable,
                num_keys,
            },
        )?;
        Ok(outs.into_iter().map(|a| Batched::mapped(a, bdim)).collect())
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (dimension, is_stable, num_keys) = sort_params(params)?;
        let dtypes: Vec<DType> = inputs.iter().map(|x| x.aval.dtype).collect();
        // JAX's `_sort_lt_comparator`: keys are canonicalized, then compared
        // from the last key to the first.
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let mut keys = Vec::with_capacity(num_keys);
            for i in 0..num_keys {
                let (mut x, mut y) = (args[2 * i].clone(), args[2 * i + 1].clone());
                if dtypes[i].is_complex() {
                    // The real and imaginary parts are two float keys.
                    let part = AVal::scalar(dtypes[i].real_dtype());
                    for op in ["stablehlo.real", "stablehlo.imag"] {
                        let xp = cx.op1(op, std::slice::from_ref(&x), "", &part);
                        let yp = cx.op1(op, std::slice::from_ref(&y), "", &part);
                        let xp = canonicalize_float(cx, &xp);
                        let yp = canonicalize_float(cx, &yp);
                        keys.push((xp, yp, "TOTALORDER"));
                    }
                    continue;
                }
                if dtypes[i].is_float() {
                    x = canonicalize_float(cx, &x);
                    y = canonicalize_float(cx, &y);
                }
                keys.push((x, y, key_compare_type(dtypes[i])));
            }
            let mut p: Option<HloValue> = None;
            let bool_aval = AVal::scalar(DType::Bool);
            for (x, y, ty) in keys.iter().rev() {
                let lt = compare(cx, "LT", ty, x, y);
                p = Some(match p {
                    None => lt,
                    Some(p) => {
                        let eq = compare(cx, "EQ", ty, x, y);
                        let and = cx.op1("stablehlo.and", &[eq, p], "", &bool_aval);
                        cx.op1("stablehlo.or", &[lt, and], "", &bool_aval)
                    }
                });
            }
            Ok(vec![p.expect("at least one key")])
        };
        let mut regions = [Region {
            args: dtypes
                .iter()
                .flat_map(|&d| [AVal::scalar(d), AVal::scalar(d)])
                .collect(),
            body: &mut body,
        }];
        let attrs = format!("dimension = {dimension} : i64, is_stable = {is_stable}");
        cx.op_with_regions("stablehlo.sort", inputs, &attrs, &mut regions, outputs)
    }

    /// JAX's `_sort_jvp`: sorts an iota along with the operands to get the
    /// permutation, and gathers the tangents with it.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (dimension, is_stable, num_keys) = sort_params(params)?;
        let shape = primals[0].aval().shape;
        let rank = shape.rank();
        if shape.size() == 0 {
            // Nothing to permute (and the gather below would take slices
            // larger than the operand).
            let sorted = cx.bind(SORT, primals, params.clone())?;
            return Ok((sorted, tangents.to_vec()));
        }
        let index_dtype = if shape.iter().any(|&d| d as u64 > u64::from(u32::MAX)) {
            DType::U64
        } else {
            DType::U32
        };
        let iota = bind1(
            cx,
            IOTA,
            &[],
            Params::Iota {
                dtype: index_dtype,
                shape: shape.clone(),
                dimension,
            },
        )?;
        let mut operands = primals.to_vec();
        operands.push(iota);
        let mut sorted = cx.bind(
            SORT,
            &operands,
            Params::Sort {
                dimension,
                is_stable,
                num_keys,
            },
        )?;
        let perm = sorted.pop().expect("the permutation");
        let mut idx_shape = shape.dims().to_vec();
        idx_shape.push(1);
        let idx = bind1(
            cx,
            BROADCAST_IN_DIM,
            &[perm],
            Params::BroadcastInDim {
                shape: idx_shape.into(),
                broadcast_dimensions: (0..rank).collect(),
            },
        )?;
        let batch_dims: Vec<usize> = (0..rank).filter(|&d| d != dimension).collect();
        let gather = Params::Gather {
            dimension_numbers: GatherDims {
                offset_dims: Vec::new(),
                collapsed_slice_dims: vec![dimension],
                start_index_map: vec![dimension],
                operand_batching_dims: batch_dims.clone(),
                start_indices_batching_dims: batch_dims,
            },
            slice_sizes: vec![1; rank],
            mode: GatherScatterMode::PromiseInBounds,
            indices_are_sorted: false,
            unique_indices: false,
        };
        let tangents_out = tangents
            .iter()
            .map(|t| match t {
                None => Ok(None),
                Some(t) => bind1(cx, GATHER, &[t.clone(), idx.clone()], gather.clone()).map(Some),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((sorted, tangents_out))
    }
}
