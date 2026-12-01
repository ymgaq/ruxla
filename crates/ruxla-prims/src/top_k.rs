//! `top_k`, following JAX's `lax.top_k_p`.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, i64_array};
use ruxla_ir::{
    AVal, DType, Error, EvalCx, GatherDims, GatherScatterMode, HostArray, Params, Prim, Primitive,
    Result, Shape,
};
use ruxla_kernels::array as k;
use ruxla_kernels::{Buffer, with_buffer};

use crate::ad::bind1;
use crate::batching::{self, batched_operand};
use crate::indexing::GATHER;
use crate::structural::RESHAPE;
use crate::util::{arity, wrong_params};

/// `top_k`.
#[derive(Debug)]
pub(crate) struct TopK;

/// The `k` largest elements along an axis in descending order, and their
/// indices as `i32` ([`Params::TopK`]). Floats are ordered by XLA's total
/// order `-NaN < -inf < ... < -0.0 < 0.0 < ... < inf < NaN`; equal elements
/// keep their order.
pub static TOP_K: Prim = Prim::new(&TopK);

fn top_k_params(params: &Params) -> Result<(usize, usize, bool)> {
    match *params {
        Params::TopK { k, axis, is_stable } => Ok((k, axis, is_stable)),
        _ => Err(wrong_params("top_k")),
    }
}

/// The permutation that swaps `axis` with the last dimension.
fn swap_last(rank: usize, axis: usize) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(axis, rank - 1);
    perm
}

impl Primitive for TopK {
    fn name(&self) -> &'static str {
        "top_k"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let (k, axis, _) = top_k_params(params)?;
        let x = &inputs[0];
        if x.dtype.is_complex() {
            return Err(Error::type_error(
                self.name(),
                format!("does not accept {} operands", x.dtype),
            ));
        }
        if x.shape.rank() == 0 {
            return Err(Error::type_error(
                self.name(),
                "the operand must have at least one dimension",
            ));
        }
        if axis >= x.shape.rank() {
            return Err(Error::type_error(
                self.name(),
                format!("axis {axis} is out of bounds for {x}"),
            ));
        }
        let n = x.shape[axis];
        if k > n {
            return Err(Error::type_error(
                self.name(),
                format!("k ({k}) must be no larger than the size along the axis ({n})"),
            ));
        }
        if n as u64 > 1 << 31 {
            return Err(Error::type_error(
                self.name(),
                format!("the size along the axis ({n}) overflows i32 indices"),
            ));
        }
        let mut shape = x.shape.dims().to_vec();
        shape[axis] = k;
        let shape = Shape::from(shape);
        Ok(vec![
            AVal::new(shape.clone(), x.dtype),
            AVal::new(shape, DType::I32),
        ])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (k, axis, _) = top_k_params(params)?;
        let x = &inputs[0];
        let shape = x.shape().dims();
        let (values, indices) = with_buffer!(x.buffer(), |v| {
            let (values, indices) = k::top_k(v, shape, k, axis);
            (Buffer::from_vec(values), indices)
        });
        let mut out_shape = shape.to_vec();
        out_shape[axis] = k;
        Ok(vec![
            HostArray::from_buffer(values, out_shape.clone()),
            HostArray::from_vec(indices, out_shape),
        ])
    }

    /// JAX's `_top_k_batch_rule`.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (k, axis, is_stable) = top_k_params(params)?;
        let x = &inputs[0];
        let b = batched_operand(self.name(), x)?;
        let outs = cx.bind(
            TOP_K,
            std::slice::from_ref(&x.atom),
            Params::TopK {
                k,
                axis: batching::batched_dim(axis, b),
                is_stable,
            },
        )?;
        Ok(outs.into_iter().map(|a| Batched::mapped(a, b)).collect())
    }

    /// JAX's `_top_k_lower`: `chlo.top_k` along the last dimension, with
    /// transposes around it for other axes.
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (k, axis, is_stable) = top_k_params(params)?;
        let mut x = inputs[0].clone();
        let rank = x.aval.shape.rank();
        let perm = (axis + 1 != rank).then(|| swap_last(rank, axis));
        let permute = |aval: &AVal, perm: &[usize]| {
            let dims: Vec<usize> = perm.iter().map(|&d| aval.shape[d]).collect();
            AVal::new(dims, aval.dtype)
        };
        if let Some(perm) = &perm {
            let aval = permute(&x.aval, perm);
            x = cx.op1(
                "stablehlo.transpose",
                &[x],
                &format!("permutation = {}", i64_array(perm)),
                &aval,
            );
        }
        let results: Vec<AVal> = match &perm {
            Some(perm) => outputs.iter().map(|a| permute(a, perm)).collect(),
            None => outputs.to_vec(),
        };
        // `is_stable` defaults to true, which JAX's printed modules leave
        // out.
        let mut attrs = format!("k = {k} : i64");
        if !is_stable {
            attrs.push_str(", is_stable = false");
        }
        let outs = cx.op("chlo.top_k", &[x], &attrs, &results);
        Ok(match &perm {
            Some(perm) => outs
                .into_iter()
                .zip(outputs)
                .map(|(r, aval)| {
                    cx.op1(
                        "stablehlo.transpose",
                        &[r],
                        &format!("permutation = {}", i64_array(perm)),
                        aval,
                    )
                })
                .collect(),
            None => outs,
        })
    }

    /// JAX's `_top_k_jvp`: gathers the tangent at the indices. JAX's gather
    /// has the default mode (`FILL_OR_DROP`), which ruxla does not have; the
    /// indices are in bounds, so promising it computes the same.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (_, axis, _) = top_k_params(params)?;
        let outs = cx.bind(TOP_K, primals, params.clone())?;
        let Some(t) = &tangents[0] else {
            return Ok((outs, vec![None, None]));
        };
        if t.aval().shape.size() == 0 {
            // Nothing to gather (and the gather would take slices larger
            // than the operand).
            let zeros = crate::ad::zeros(cx, &outs[0].aval())?;
            return Ok((outs, vec![Some(zeros), None]));
        }
        let idx_shape = outs[1].aval().shape;
        let rank = idx_shape.rank();
        let mut gather_shape = idx_shape.dims().to_vec();
        gather_shape.push(1);
        let idx = bind1(
            cx,
            RESHAPE,
            std::slice::from_ref(&outs[1]),
            Params::Reshape {
                new_sizes: gather_shape.into(),
            },
        )?;
        let batch_dims: Vec<usize> = (0..rank).filter(|&d| d != axis).collect();
        let tangent = bind1(
            cx,
            GATHER,
            &[t.clone(), idx],
            Params::Gather {
                dimension_numbers: GatherDims {
                    offset_dims: Vec::new(),
                    collapsed_slice_dims: vec![axis],
                    start_index_map: vec![axis],
                    operand_batching_dims: batch_dims.clone(),
                    start_indices_batching_dims: batch_dims,
                },
                slice_sizes: vec![1; rank],
                mode: GatherScatterMode::PromiseInBounds,
                indices_are_sorted: false,
                unique_indices: false,
            },
        )?;
        Ok((outs, vec![Some(tangent), None]))
    }
}
