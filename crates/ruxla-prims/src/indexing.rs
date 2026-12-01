//! Reductions, `dot_general`, `gather`, and the scatter family.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Region, i64_array};
use ruxla_ir::{
    AVal, DType, DotDims, Error, EvalCx, GatherDims, GatherScatterMode, HostArray, Params,
    Precision, Prim, Primitive, Result, ScatterDims, Shape, Value,
};
use ruxla_kernels::array::{self as k, ReduceOp};
use ruxla_kernels::{BinaryOp, Buffer, Element, Ops, with_buffer, with_dtype};

use crate::batching::{self, batched_operand, bdim_at_front};
use crate::elementwise::compare;
use crate::indexing_ad as iad;
use crate::structural_ad as sad;
use crate::util::{arity, check_axes, indices, integer, wrong_params};

/// `reduce_sum`, `reduce_max`, `reduce_min`.
#[derive(Debug)]
pub(crate) struct Reduce {
    name: &'static str,
    op: ReduceOp,
}

/// Sums over axes ([`Params::Reduce`]).
pub static REDUCE_SUM: Prim = Prim::new(&Reduce {
    name: "reduce_sum",
    op: ReduceOp::Sum,
});
/// The maximum over axes, propagating NaN (logical or for booleans).
pub static REDUCE_MAX: Prim = Prim::new(&Reduce {
    name: "reduce_max",
    op: ReduceOp::Max,
});
/// The minimum over axes, propagating NaN (logical and for booleans).
pub static REDUCE_MIN: Prim = Prim::new(&Reduce {
    name: "reduce_min",
    op: ReduceOp::Min,
});

impl Primitive for Reduce {
    fn name(&self) -> &'static str {
        self.name
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name, inputs, 1)?;
        let Params::Reduce { axes } = params else {
            return Err(wrong_params(self.name));
        };
        let x = &inputs[0];
        if !self.op.binary().supports(x.dtype) {
            return Err(Error::type_error(
                self.name,
                format!("does not accept {} operands", x.dtype),
            ));
        }
        check_axes(self.name, axes, x.shape.rank())?;
        Ok(vec![AVal::new(k::reduced_shape(&x.shape, axes), x.dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Reduce { axes } = params else {
            return Err(wrong_params(self.name));
        };
        let x = &inputs[0];
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::reduce(
            v,
            x.shape(),
            axes,
            self.op
        )));
        Ok(vec![HostArray::from_buffer(
            b,
            k::reduced_shape(x.shape(), axes),
        )])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::Reduce { axes } = params else {
            return Err(wrong_params(self.name));
        };
        let x = &inputs[0];
        let b = batched_operand(self.name, x)?;
        let axes: Vec<usize> = axes.iter().map(|&a| batching::batched_dim(a, b)).collect();
        let before = axes.iter().filter(|&&a| a < b).count();
        let out = batching::bind1(
            cx,
            Prim::new(self),
            std::slice::from_ref(&x.atom),
            Params::Reduce { axes },
        )?;
        Ok(vec![Batched::mapped(out, b - before)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Reduce { axes } = params else {
            return Err(wrong_params(self.name));
        };
        let x = &inputs[0];
        let dtype = x.aval.dtype;
        let init = cx.constant(&identity(self.op, dtype));
        let scalar = AVal::scalar(dtype);
        let op = self.op;
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let (a, b) = (&args[0], &args[1]);
            // Booleans reduce with `or` and `and`, as JAX's `reduce_or` and
            // `reduce_and` do.
            Ok(vec![match (op, dtype) {
                (ReduceOp::Sum, _) => cx.op1("stablehlo.add", args, "", &scalar),
                (ReduceOp::Max, DType::Bool) => cx.op1("stablehlo.or", args, "", &scalar),
                (ReduceOp::Min, DType::Bool) => cx.op1("stablehlo.and", args, "", &scalar),
                (ReduceOp::Max, _) => cx.min_max("stablehlo.maximum", a, b, &scalar),
                (ReduceOp::Min, _) => cx.min_max("stablehlo.minimum", a, b, &scalar),
            }])
        };
        let mut regions = [Region {
            args: vec![AVal::scalar(dtype), AVal::scalar(dtype)],
            body: &mut body,
        }];
        let attrs = format!("dimensions = {}", i64_array(axes));
        cx.op_with_regions(
            "stablehlo.reduce",
            &[x.clone(), init],
            &attrs,
            &mut regions,
            outputs,
        )
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        if self.op != ReduceOp::Sum {
            return iad::reduce_chooser_jvp(cx, Prim::new(self), &primals[0], &tangents[0], params);
        }
        sad::linear_jvp(cx, Prim::new(self), primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::reduce_sum_transpose(cx, self.op, &cotangents[0], &inputs[0], params)
    }
}

/// `argmax`, `argmin`.
#[derive(Debug)]
pub(crate) struct ArgMinMax {
    max: bool,
}

/// The index of the largest element along an axis ([`Params::ArgMinMax`]).
pub static ARGMAX: Prim = Prim::new(&ArgMinMax { max: true });
/// The index of the smallest element along an axis.
pub static ARGMIN: Prim = Prim::new(&ArgMinMax { max: false });

impl Primitive for ArgMinMax {
    fn name(&self) -> &'static str {
        if self.max { "argmax" } else { "argmin" }
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::ArgMinMax { axis, index_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        check_axes(self.name(), &[*axis], x.shape.rank())?;
        if !index_dtype.is_int()
            || x.dtype == DType::Bool
            || x.dtype.is_complex()
            || x.shape[*axis] == 0
        {
            return Err(Error::type_error(
                self.name(),
                format!("cannot take the {} of {x} along {axis}", self.name()),
            ));
        }
        Ok(vec![AVal::new(
            k::reduced_shape(&x.shape, &[*axis]),
            *index_dtype,
        )])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::ArgMinMax { axis, index_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let idx = with_buffer!(x.buffer(), |v| k::arg_min_max(
            v,
            x.shape(),
            *axis,
            self.max
        ));
        let shape = k::reduced_shape(x.shape(), &[*axis]);
        Ok(vec![HostArray::from_vec(idx, shape).convert(*index_dtype)])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::ArgMinMax { axis, index_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = batched_operand(self.name(), x)?;
        let axis = batching::batched_dim(*axis, b);
        let out = batching::bind1(
            cx,
            Prim::new(self),
            std::slice::from_ref(&x.atom),
            Params::ArgMinMax {
                axis,
                index_dtype: *index_dtype,
            },
        )?;
        Ok(vec![Batched::mapped(out, if axis < b { b - 1 } else { b })])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::ArgMinMax { axis, index_dtype } = *params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let dtype = x.aval.dtype;
        // A variadic reduce over (value, index), as JAX lowers argmax.
        let iota_aval = AVal::new(x.aval.shape.clone(), index_dtype);
        let iota = cx.op1(
            "stablehlo.iota",
            &[],
            &format!("iota_dimension = {axis} : i64"),
            &iota_aval,
        );
        let op = if self.max {
            ReduceOp::Max
        } else {
            ReduceOp::Min
        };
        let init_value = cx.constant(&identity(op, dtype));
        let init_index = cx.constant(&HostArray::zeros(Shape::scalar(), index_dtype));
        let value_aval = AVal::scalar(dtype);
        let index_aval = AVal::scalar(index_dtype);
        let bool_aval = AVal::scalar(DType::Bool);
        let max = self.max;
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            // As in JAX's lowering, the first value and index are the operand
            // that may replace the accumulator, which comes second.
            let (op_v, op_i, acc_v, acc_i) = (&args[0], &args[1], &args[2], &args[3]);
            // Pick the operand if it is better, or if it is NaN.
            let better = compare(cx, if max { "GT" } else { "LT" }, op_v, acc_v, &bool_aval);
            let pick_value = if dtype.is_float() {
                let nan = compare(cx, "NE", op_v, op_v, &bool_aval);
                cx.op1("stablehlo.or", &[better, nan], "", &bool_aval)
            } else {
                better
            };
            // On ties, pick the first index.
            let equal = compare(cx, "EQ", op_v, acc_v, &bool_aval);
            let earlier = compare(cx, "LT", op_i, acc_i, &bool_aval);
            let tie = cx.op1("stablehlo.and", &[equal, earlier], "", &bool_aval);
            let pick_index = cx.op1("stablehlo.or", &[pick_value.clone(), tie], "", &bool_aval);
            let v = cx.op1(
                "stablehlo.select",
                &[pick_value, op_v.clone(), acc_v.clone()],
                "",
                &value_aval,
            );
            let i = cx.op1(
                "stablehlo.select",
                &[pick_index, op_i.clone(), acc_i.clone()],
                "",
                &index_aval,
            );
            Ok(vec![v, i])
        };
        let mut regions = [Region {
            args: vec![
                AVal::scalar(dtype),
                AVal::scalar(index_dtype),
                AVal::scalar(dtype),
                AVal::scalar(index_dtype),
            ],
            body: &mut body,
        }];
        let value_out = AVal::new(outputs[0].shape.clone(), dtype);
        let results = cx.op_with_regions(
            "stablehlo.reduce",
            &[x.clone(), iota, init_value, init_index],
            &format!("dimensions = array<i64: {axis}>"),
            &mut regions,
            &[value_out, outputs[0].clone()],
        )?;
        Ok(vec![results[1].clone()])
    }
}

/// `dot_general`.
#[derive(Debug)]
pub(crate) struct DotGeneral;

/// Sums of products over contracting dimensions ([`Params::DotGeneral`]).
pub static DOT_GENERAL: Prim = Prim::new(&DotGeneral);

impl Primitive for DotGeneral {
    fn name(&self) -> &'static str {
        "dot_general"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        arity(name, inputs, 2)?;
        let Params::DotGeneral {
            dimension_numbers: d,
            preferred_element_type,
            ..
        } = params
        else {
            return Err(wrong_params(name));
        };
        let (l, r) = (&inputs[0], &inputs[1]);
        if l.dtype != r.dtype || l.dtype == DType::Bool {
            return Err(Error::type_error(
                name,
                format!("cannot multiply {l} and {r}"),
            ));
        }
        if let Some(to) = preferred_element_type {
            let from = l.dtype;
            let compatible = if from.is_int() {
                to.is_int() || to.is_float()
            } else {
                to.is_float()
            };
            if !compatible || to.size_in_bytes() < from.size_in_bytes() {
                return Err(Error::type_error(
                    name,
                    format!("cannot compute a product of {from} as {to}"),
                ));
            }
        }
        if d.lhs_contracting.len() != d.rhs_contracting.len()
            || d.lhs_batch.len() != d.rhs_batch.len()
        {
            return Err(Error::type_error(
                name,
                format!("mismatched dimension numbers {d:?}"),
            ));
        }
        let ld: Vec<usize> = d
            .lhs_contracting
            .iter()
            .chain(&d.lhs_batch)
            .copied()
            .collect();
        let rd: Vec<usize> = d
            .rhs_contracting
            .iter()
            .chain(&d.rhs_batch)
            .copied()
            .collect();
        check_axes(name, &ld, l.shape.rank())?;
        check_axes(name, &rd, r.shape.rank())?;
        if ld.iter().zip(&rd).any(|(&a, &b)| l.shape[a] != r.shape[b]) {
            return Err(Error::type_error(
                name,
                format!("contracted and batch dimensions of {l} and {r} differ"),
            ));
        }
        Ok(vec![AVal::new(
            k::dot_shape(&l.shape, &r.shape, d),
            preferred_element_type.unwrap_or(l.dtype),
        )])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::DotGeneral {
            dimension_numbers: d,
            preferred_element_type,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let to = preferred_element_type.unwrap_or(inputs[0].dtype());
        // The operands are converted to the result type, then multiplied.
        let (l, r) = (inputs[0].convert(to), inputs[1].convert(to));
        let shape = k::dot_shape(l.shape(), r.shape(), d);
        let b = with_buffer!(l.buffer(), |a| Buffer::from_vec(k::dot_general(
            a,
            l.shape(),
            r.as_slice().expect("same types"),
            r.shape(),
            d
        )));
        Ok(vec![HostArray::from_buffer(b, shape)])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let Params::DotGeneral {
            dimension_numbers: d,
            precision,
            preferred_element_type,
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (lhs, rhs) = (&inputs[0], &inputs[1]);
        let shift = |dims: &[usize], b: usize| -> Vec<usize> {
            dims.iter().map(|&i| batching::batched_dim(i, b)).collect()
        };
        // The number of free dimensions of an example operand before `b`.
        let free_before = |rank: usize, contracting: &[usize], batch: &[usize], b: usize| {
            k::free_dims(rank, contracting, batch)
                .iter()
                .filter(|&&i| i < b)
                .count()
        };
        let nbatch = d.lhs_batch.len();
        // As in JAX's `_dot_general_batch_dim_nums`.
        let (dims, bdim) = match (lhs.bdim, rhs.bdim) {
            // Both batched: the batch becomes the first batch dimension.
            (Some(lb), Some(rb)) => (
                DotDims {
                    lhs_contracting: shift(&d.lhs_contracting, lb),
                    rhs_contracting: shift(&d.rhs_contracting, rb),
                    lhs_batch: [vec![lb], shift(&d.lhs_batch, lb)].concat(),
                    rhs_batch: [vec![rb], shift(&d.rhs_batch, rb)].concat(),
                },
                0,
            ),
            // One batched: the batch becomes a free dimension of that operand.
            (Some(b), None) => {
                let rank = lhs.example_aval().shape.rank();
                let bdim = nbatch + free_before(rank, &d.lhs_contracting, &d.lhs_batch, b);
                (
                    DotDims {
                        lhs_contracting: shift(&d.lhs_contracting, b),
                        lhs_batch: shift(&d.lhs_batch, b),
                        ..d.clone()
                    },
                    bdim,
                )
            }
            (None, Some(b)) => {
                let lhs_rank = lhs.atom.aval().shape.rank();
                let rank = rhs.example_aval().shape.rank();
                let bdim = lhs_rank - d.lhs_contracting.len()
                    + free_before(rank, &d.rhs_contracting, &d.rhs_batch, b);
                (
                    DotDims {
                        rhs_contracting: shift(&d.rhs_contracting, b),
                        rhs_batch: shift(&d.rhs_batch, b),
                        ..d.clone()
                    },
                    bdim,
                )
            }
            (None, None) => {
                return Err(Error::Malformed(String::from(
                    "the batching rule of dot_general was called without batched operands",
                )));
            }
        };
        let out = batching::bind1(
            cx,
            DOT_GENERAL,
            &[lhs.atom.clone(), rhs.atom.clone()],
            Params::DotGeneral {
                dimension_numbers: dims,
                precision: *precision,
                preferred_element_type: *preferred_element_type,
            },
        )?;
        Ok(vec![Batched::mapped(out, bdim)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::DotGeneral {
            dimension_numbers: d,
            precision,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let list = |v: &[usize]| {
            v.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut fields = Vec::new();
        for (name, dims) in [
            ("lhs_batching_dimensions", &d.lhs_batch),
            ("rhs_batching_dimensions", &d.rhs_batch),
            ("lhs_contracting_dimensions", &d.lhs_contracting),
            ("rhs_contracting_dimensions", &d.rhs_contracting),
        ] {
            if !dims.is_empty() {
                fields.push(format!("{name} = [{}]", list(dims)));
            }
        }
        let precision = match precision {
            Precision::Default => "DEFAULT",
            Precision::High => "HIGH",
            Precision::Highest => "HIGHEST",
        };
        let attrs = format!(
            "dot_dimension_numbers = #stablehlo.dot<{}>, precision_config = \
             [#stablehlo<precision {precision}>, #stablehlo<precision {precision}>]",
            fields.join(", ")
        );
        Ok(vec![cx.op1(
            "stablehlo.dot_general",
            inputs,
            &attrs,
            &outputs[0],
        )])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        sad::dot_general_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        sad::dot_general_transpose(cx, &cotangents[0], inputs, params)
    }
}

fn sorted_unique(name: &'static str, what: &str, dims: &[usize], rank: usize) -> Result<()> {
    if dims.windows(2).any(|w| w[0] >= w[1]) || dims.iter().any(|&d| d >= rank) {
        return Err(Error::type_error(
            name,
            format!("{what} {dims:?} must be sorted, distinct, and less than {rank}"),
        ));
    }
    Ok(())
}

fn check_indices(name: &'static str, idx: &AVal, n: usize) -> Result<usize> {
    integer(name, idx)?;
    let q = idx.shape.rank();
    if q == 0 || idx.shape[q - 1] != n {
        return Err(Error::type_error(
            name,
            format!("the last dimension of the indices {idx} must have size {n}"),
        ));
    }
    Ok(q)
}

/// `gather`.
#[derive(Debug)]
pub(crate) struct Gather;

/// Slices at run-time start indices ([`Params::Gather`]).
pub static GATHER: Prim = Prim::new(&Gather);

fn gather_check(x: &AVal, idx: &AVal, d: &GatherDims, sizes: &[usize]) -> Result<Vec<usize>> {
    let name = "gather";
    let r = x.shape.rank();
    let q = check_indices(name, idx, d.start_index_map.len())?;
    if sizes.len() != r || sizes.iter().zip(x.shape.dims()).any(|(s, n)| s > n) {
        return Err(Error::type_error(
            name,
            format!("invalid slice sizes {sizes:?} for {x}"),
        ));
    }
    sorted_unique(name, "collapsed_slice_dims", &d.collapsed_slice_dims, r)?;
    sorted_unique(name, "operand_batching_dims", &d.operand_batching_dims, r)?;
    sorted_unique(
        name,
        "offset_dims",
        &d.offset_dims,
        d.offset_dims.len() + q - 1,
    )?;
    let batching_ok = d.start_indices_batching_dims.len() == d.operand_batching_dims.len()
        && d.start_indices_batching_dims.iter().all(|&b| b < q - 1)
        && d.operand_batching_dims
            .iter()
            .zip(&d.start_indices_batching_dims)
            .all(|(&o, &i)| x.shape[o] == idx.shape[i] && sizes[o] == 1);
    let map_ok = d
        .start_index_map
        .iter()
        .all(|m| *m < r && !d.operand_batching_dims.contains(m));
    let collapsed_ok = d
        .collapsed_slice_dims
        .iter()
        .all(|c| sizes[*c] <= 1 && !d.operand_batching_dims.contains(c));
    let windowed = r - d.collapsed_slice_dims.len() - d.operand_batching_dims.len();
    if !batching_ok || !map_ok || !collapsed_ok || windowed != d.offset_dims.len() {
        return Err(Error::type_error(
            name,
            format!("invalid dimension numbers {d:?} for {x} and {idx}"),
        ));
    }
    Ok(k::gather_shape(&idx.shape, d, sizes))
}

impl Primitive for Gather {
    fn name(&self) -> &'static str {
        "gather"
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        let Params::Gather {
            dimension_numbers,
            slice_sizes,
            mode,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        if *mode == ruxla_ir::GatherScatterMode::FillOrDrop {
            return Err(Error::unsupported(
                self.name(),
                "the fill mode is not implemented yet",
            ));
        }
        let shape = gather_check(&inputs[0], &inputs[1], dimension_numbers, slice_sizes)?;
        Ok(vec![AVal::new(shape, inputs[0].dtype)])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Gather {
            dimension_numbers: d,
            slice_sizes,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let (x, idx) = (&inputs[0], &inputs[1]);
        let iv = indices(idx);
        let shape = k::gather_shape(idx.shape(), d, slice_sizes);
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::gather(
            v,
            x.shape(),
            &iv,
            idx.shape(),
            d,
            slice_sizes
        )));
        Ok(vec![HostArray::from_buffer(b, shape)])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_gather(cx, &inputs[0], &inputs[1], params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Gather {
            dimension_numbers: d,
            slice_sizes,
            indices_are_sorted,
            ..
        } = params
        else {
            return Err(wrong_params(self.name()));
        };
        let out = &outputs[0];
        // An empty result needs no indexing, as in JAX.
        if out.shape.size() == 0 {
            return Ok(vec![cx.splat(Value::Int(0), out)]);
        }
        // XLA clamps the start indices, which is the `Clip` mode.
        let q = inputs[1].aval.shape.rank();
        let attrs = format!(
            "dimension_numbers = #stablehlo.gather<{}>, indices_are_sorted = \
             {indices_are_sorted}, slice_sizes = {}",
            dims_attr(
                &[
                    ("offset_dims", &d.offset_dims),
                    ("collapsed_slice_dims", &d.collapsed_slice_dims),
                    ("operand_batching_dims", &d.operand_batching_dims),
                    (
                        "start_indices_batching_dims",
                        &d.start_indices_batching_dims
                    ),
                    ("start_index_map", &d.start_index_map),
                ],
                q - 1
            ),
            i64_array(slice_sizes)
        );
        Ok(vec![cx.op1("stablehlo.gather", inputs, &attrs, out)])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        iad::gather_jvp(cx, primals, tangents, params)
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        iad::gather_transpose(cx, &cotangents[0], inputs, params)
    }
}

/// A primitive of the scatter family.
#[derive(Debug)]
pub(crate) struct Scatter {
    name: &'static str,
    combine: Option<BinaryOp>,
}

/// Writes updates at run-time start indices ([`Params::Scatter`]). With
/// repeated indices, which update wins is unspecified.
pub static SCATTER: Prim = Prim::new(&Scatter {
    name: "scatter",
    combine: None,
});
/// Adds updates at run-time start indices.
pub static SCATTER_ADD: Prim = Prim::new(&Scatter {
    name: "scatter-add",
    combine: Some(BinaryOp::Add),
});
/// Multiplies by updates at run-time start indices.
pub static SCATTER_MUL: Prim = Prim::new(&Scatter {
    name: "scatter-mul",
    combine: Some(BinaryOp::Mul),
});
/// Takes the minimum with updates at run-time start indices.
pub static SCATTER_MIN: Prim = Prim::new(&Scatter {
    name: "scatter-min",
    combine: Some(BinaryOp::Min),
});
/// Takes the maximum with updates at run-time start indices.
pub static SCATTER_MAX: Prim = Prim::new(&Scatter {
    name: "scatter-max",
    combine: Some(BinaryOp::Max),
});

fn scatter_check(
    name: &'static str,
    x: &AVal,
    idx: &AVal,
    u: &AVal,
    d: &ScatterDims,
) -> Result<()> {
    let r = x.shape.rank();
    let q = check_indices(name, idx, d.scatter_dims_to_operand_dims.len())?;
    if u.dtype != x.dtype || u.shape.rank() != d.update_window_dims.len() + q - 1 {
        return Err(Error::type_error(
            name,
            format!("invalid updates {u} for {x} and {idx}"),
        ));
    }
    sorted_unique(
        name,
        "update_window_dims",
        &d.update_window_dims,
        u.shape.rank(),
    )?;
    sorted_unique(name, "inserted_window_dims", &d.inserted_window_dims, r)?;
    sorted_unique(name, "operand_batching_dims", &d.operand_batching_dims, r)?;
    let windowed = r - d.inserted_window_dims.len() - d.operand_batching_dims.len();
    let ok = windowed == d.update_window_dims.len()
        && d.scatter_dims_to_operand_dims
            .iter()
            .all(|m| *m < r && !d.operand_batching_dims.contains(m))
        && d.inserted_window_dims
            .iter()
            .all(|i| !d.operand_batching_dims.contains(i))
        && d.scatter_indices_batching_dims.len() == d.operand_batching_dims.len()
        && d.scatter_indices_batching_dims.iter().all(|&b| b < q - 1)
        && d.operand_batching_dims
            .iter()
            .zip(&d.scatter_indices_batching_dims)
            .all(|(&o, &i)| x.shape[o] == idx.shape[i]);
    if !ok {
        return Err(Error::type_error(
            name,
            format!("invalid dimension numbers {d:?}"),
        ));
    }
    let window = k::scatter_window(r, &u.shape, d);
    if window.iter().zip(x.shape.dims()).any(|(w, n)| w > n) {
        return Err(Error::type_error(
            name,
            format!("the update window of {u} does not fit {x}"),
        ));
    }
    let scatter_dims: Vec<usize> = (0..u.shape.rank())
        .filter(|i| !d.update_window_dims.contains(i))
        .collect();
    if scatter_dims
        .iter()
        .enumerate()
        .any(|(k, &sd)| u.shape[sd] != idx.shape[k])
    {
        return Err(Error::type_error(
            name,
            format!("the scatter dimensions of {u} must match {idx}"),
        ));
    }
    Ok(())
}

impl Primitive for Scatter {
    fn name(&self) -> &'static str {
        self.name
    }
    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name, inputs, 3)?;
        let Params::Scatter {
            dimension_numbers, ..
        } = params
        else {
            return Err(wrong_params(self.name));
        };
        let x = &inputs[0];
        if let Some(op) = self.combine
            && (!op.supports(x.dtype) || x.dtype == DType::Bool)
        {
            return Err(Error::type_error(
                self.name,
                format!("does not accept {} operands", x.dtype),
            ));
        }
        scatter_check(self.name, x, &inputs[1], &inputs[2], dimension_numbers)?;
        Ok(vec![x.clone()])
    }
    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Scatter {
            dimension_numbers: d,
            mode,
            ..
        } = params
        else {
            return Err(wrong_params(self.name));
        };
        let (x, idx, u) = (&inputs[0], &inputs[1], &inputs[2]);
        let iv = indices(idx);
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(scatter_typed(
            v,
            x,
            &iv,
            idx,
            u,
            d,
            *mode,
            self.combine
        )));
        Ok(vec![HostArray::from_buffer(b, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batch_scatter(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Scatter {
            dimension_numbers: d,
            mode,
            indices_are_sorted,
            unique_indices,
        } = params
        else {
            return Err(wrong_params(self.name));
        };
        let (operand, updates) = (&inputs[0], &inputs[2]);
        let mut indices = inputs[1].clone();
        let q = indices.aval.shape.rank();
        if *mode == GatherScatterMode::Clip {
            // XLA drops out-of-bounds windows, so clipping clamps the indices
            // first, as JAX does.
            let rank = operand.aval.shape.rank();
            let window = k::scatter_window(rank, &updates.aval.shape, d);
            let dtype = indices.aval.dtype;
            let bounds: Vec<i64> = d
                .scatter_dims_to_operand_dims
                .iter()
                .map(|&od| (operand.aval.shape[od] - window[od]) as i64)
                .collect();
            let n = bounds.len();
            let bounds = cx.constant(&HostArray::from_vec(bounds, [n]).convert(dtype));
            let bounds = cx.op1(
                "stablehlo.broadcast_in_dim",
                &[bounds],
                &format!("broadcast_dimensions = array<i64: {}>", q - 1),
                &indices.aval,
            );
            let zero = cx.splat(Value::Int(0), &AVal::scalar(dtype));
            let aval = indices.aval.clone();
            indices = cx.op1("stablehlo.clamp", &[zero, indices, bounds], "", &aval);
        }
        let scalar = AVal::scalar(operand.aval.dtype);
        let combine = self.combine;
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let (x, y) = (&args[0], &args[1]);
            Ok(vec![match combine {
                None => y.clone(),
                Some(BinaryOp::Max) => cx.min_max("stablehlo.maximum", x, y, &scalar),
                Some(BinaryOp::Min) => cx.min_max("stablehlo.minimum", x, y, &scalar),
                Some(BinaryOp::Mul) => cx.op1("stablehlo.multiply", args, "", &scalar),
                Some(_) => cx.op1("stablehlo.add", args, "", &scalar),
            }])
        };
        let mut regions = [Region {
            args: vec![
                AVal::scalar(operand.aval.dtype),
                AVal::scalar(operand.aval.dtype),
            ],
            body: &mut body,
        }];
        let attrs = format!(
            "indices_are_sorted = {indices_are_sorted}, scatter_dimension_numbers = \
             #stablehlo.scatter<{}>, unique_indices = {unique_indices}",
            dims_attr(
                &[
                    ("update_window_dims", &d.update_window_dims),
                    ("inserted_window_dims", &d.inserted_window_dims),
                    ("input_batching_dims", &d.operand_batching_dims),
                    (
                        "scatter_indices_batching_dims",
                        &d.scatter_indices_batching_dims
                    ),
                    (
                        "scatter_dims_to_operand_dims",
                        &d.scatter_dims_to_operand_dims
                    ),
                ],
                q - 1
            )
        );
        cx.op_with_regions(
            "stablehlo.scatter",
            &[operand.clone(), indices, updates.clone()],
            &attrs,
            &mut regions,
            outputs,
        )
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        match self.combine {
            None => iad::scatter_jvp(cx, primals, tangents, params),
            Some(BinaryOp::Add) => iad::scatter_add_jvp(cx, primals, tangents, params),
            Some(BinaryOp::Mul) => iad::scatter_mul_jvp(cx, primals, tangents, params),
            Some(_) => iad::scatter_extremal_jvp(cx, Prim::new(self), primals, tangents, params),
        }
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        match self.combine {
            None => iad::scatter_transpose(cx, &cotangents[0], inputs, params),
            Some(BinaryOp::Add) => iad::scatter_add_transpose(cx, &cotangents[0], inputs, params),
            Some(BinaryOp::Mul) => iad::scatter_mul_transpose(cx, &cotangents[0], inputs, params),
            Some(_) => Err(Error::unsupported(self.name, "not linear")),
        }
    }
}

// The operands and the dimension numbers of a scatter, unpacked.
#[allow(clippy::too_many_arguments)]
fn scatter_typed<T: Element>(
    v: &[T],
    x: &HostArray,
    iv: &[i64],
    idx: &HostArray,
    u: &HostArray,
    d: &ScatterDims,
    mode: ruxla_ir::GatherScatterMode,
    combine: Option<BinaryOp>,
) -> Vec<T> {
    let f = combine.map(|op| move |a: T, b: T| T::binary(op, a, b));
    let f_ref: Option<&dyn Fn(T, T) -> T> = f.as_ref().map(|f| f as &dyn Fn(T, T) -> T);
    k::scatter(
        v,
        x.shape(),
        iv,
        idx.shape(),
        u.as_slice().expect("same types"),
        u.shape(),
        d,
        mode,
        f_ref,
    )
}

/// The identity of a reduction as a scalar: zero, or the lowest or highest
/// value.
fn identity(op: ReduceOp, dtype: DType) -> HostArray {
    with_dtype!(dtype, |T| HostArray::from_vec(
        vec![match op {
            ReduceOp::Sum => T::from_value(Value::Int(0)),
            ReduceOp::Max => <T as Ops>::lowest(),
            ReduceOp::Min => <T as Ops>::highest(),
        }],
        Shape::scalar()
    ))
}

/// Formats gather or scatter dimension numbers, leaving out empty fields.
fn dims_attr(fields: &[(&str, &[usize])], index_vector_dim: usize) -> String {
    let mut parts: Vec<String> = fields
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| {
            let items: Vec<String> = v.iter().map(ToString::to_string).collect();
            format!("{k} = [{}]", items.join(", "))
        })
        .collect();
    parts.push(format!("index_vector_dim = {index_vector_dim}"));
    parts.join(", ")
}

fn shift(dims: &[usize]) -> Vec<usize> {
    dims.iter().map(|d| d + 1).collect()
}

/// The batching rule of `gather`, as JAX's `_gather_batching_rule`.
pub(crate) fn batch_gather(
    cx: &mut dyn BatchCx,
    operand: &Batched,
    indices: &Batched,
    params: &Params,
) -> Result<Vec<Batched>> {
    let Params::Gather {
        dimension_numbers: d,
        slice_sizes,
        mode,
        indices_are_sorted,
        unique_indices,
    } = params
    else {
        return Err(wrong_params("gather"));
    };
    let n = cx.axis_size();
    let (atoms, dims, sizes, sorted, unique) = match (operand.bdim, indices.bdim) {
        // The batch is one more sliced dimension of the operand.
        (Some(_), None) => {
            let dims = GatherDims {
                offset_dims: [vec![0], shift(&d.offset_dims)].concat(),
                collapsed_slice_dims: shift(&d.collapsed_slice_dims),
                start_index_map: shift(&d.start_index_map),
                operand_batching_dims: shift(&d.operand_batching_dims),
                start_indices_batching_dims: d.start_indices_batching_dims.clone(),
            };
            let atoms = [bdim_at_front(cx, operand)?, indices.atom.clone()];
            (
                atoms,
                dims,
                batching::insert_dim(slice_sizes, 0, n),
                *indices_are_sorted,
                *unique_indices,
            )
        }
        // The batch is one more batch dimension of the indices.
        (None, Some(_)) => {
            let dims = GatherDims {
                offset_dims: shift(&d.offset_dims),
                start_indices_batching_dims: shift(&d.start_indices_batching_dims),
                ..d.clone()
            };
            let atoms = [operand.atom.clone(), bdim_at_front(cx, indices)?];
            // Batching indexed accesses into the same array may break the
            // order and uniqueness of the indices.
            (atoms, dims, slice_sizes.clone(), false, false)
        }
        // Both batched: a batching dimension of both.
        (Some(_), Some(_)) => {
            let dims = GatherDims {
                offset_dims: shift(&d.offset_dims),
                collapsed_slice_dims: shift(&d.collapsed_slice_dims),
                start_index_map: shift(&d.start_index_map),
                operand_batching_dims: [vec![0], shift(&d.operand_batching_dims)].concat(),
                start_indices_batching_dims: [vec![0], shift(&d.start_indices_batching_dims)]
                    .concat(),
            };
            let atoms = [bdim_at_front(cx, operand)?, bdim_at_front(cx, indices)?];
            // A slice of size 1 cannot be taken from a dimension of size 0.
            let first = if n == 0 { 0 } else { 1 };
            (
                atoms,
                dims,
                batching::insert_dim(slice_sizes, 0, first),
                *indices_are_sorted,
                *unique_indices,
            )
        }
        (None, None) => {
            return Err(Error::Malformed(String::from(
                "the batching rule of gather was called without batched operands",
            )));
        }
    };
    let out = batching::bind1(
        cx,
        GATHER,
        &atoms,
        Params::Gather {
            dimension_numbers: dims,
            slice_sizes: sizes,
            mode: *mode,
            indices_are_sorted: sorted,
            unique_indices: unique,
        },
    )?;
    Ok(vec![Batched::mapped(out, 0)])
}

/// The batching rule of the scatter family, as JAX's
/// `_scatter_batching_rule`.
pub(crate) fn batch_scatter(
    cx: &mut dyn BatchCx,
    prim: Prim,
    inputs: &[Batched],
    params: &Params,
) -> Result<Vec<Batched>> {
    let Params::Scatter {
        dimension_numbers: d,
        mode,
        indices_are_sorted,
        unique_indices,
    } = params
    else {
        return Err(wrong_params(prim.name()));
    };
    let (operand, indices, updates) = (&inputs[0], &inputs[1], &inputs[2]);
    let operand_atom = bdim_at_front(cx, operand)?;
    let updates_atom = bdim_at_front(cx, updates)?;
    let (indices_atom, dims) = match indices.bdim {
        None => (
            indices.atom.clone(),
            ScatterDims {
                update_window_dims: [vec![0], shift(&d.update_window_dims)].concat(),
                inserted_window_dims: shift(&d.inserted_window_dims),
                scatter_dims_to_operand_dims: shift(&d.scatter_dims_to_operand_dims),
                operand_batching_dims: shift(&d.operand_batching_dims),
                scatter_indices_batching_dims: d.scatter_indices_batching_dims.clone(),
            },
        ),
        Some(_) => (
            bdim_at_front(cx, indices)?,
            ScatterDims {
                update_window_dims: shift(&d.update_window_dims),
                inserted_window_dims: shift(&d.inserted_window_dims),
                scatter_dims_to_operand_dims: shift(&d.scatter_dims_to_operand_dims),
                operand_batching_dims: [vec![0], shift(&d.operand_batching_dims)].concat(),
                scatter_indices_batching_dims: [vec![0], shift(&d.scatter_indices_batching_dims)]
                    .concat(),
            },
        ),
    };
    let out = batching::bind1(
        cx,
        prim,
        &[operand_atom, indices_atom, updates_atom],
        Params::Scatter {
            dimension_numbers: dims,
            mode: *mode,
            indices_are_sorted: *indices_are_sorted,
            unique_indices: *unique_indices,
        },
    )?;
    Ok(vec![Batched::mapped(out, 0)])
}

/// Stacks the start indices of `dynamic_slice` or `dynamic_update_slice`
/// into an index array of shape `[n, k]` (batched at 0) or `[k]`, as JAX's
/// `_batch_dynamic_slice_indices` does.
fn batch_dynamic_slice_indices(cx: &mut dyn BatchCx, starts: &[Batched]) -> Result<Batched> {
    if starts.is_empty() {
        let empty = cx.constant(HostArray::from_vec(Vec::<i32>::new(), [0]));
        return Ok(Batched::unmapped(empty));
    }
    let n = cx.axis_size();
    let batched = starts.iter().any(|i| i.bdim.is_some());
    let parts = starts
        .iter()
        .map(|i| {
            let (shape, dims) = match (batched, i.bdim) {
                (false, _) => (vec![1], vec![]),
                (true, None) => (vec![n, 1], vec![]),
                (true, Some(_)) => (vec![n, 1], vec![0]),
            };
            batching::bind1(
                cx,
                crate::structural::BROADCAST_IN_DIM,
                std::slice::from_ref(&i.atom),
                Params::BroadcastInDim {
                    shape: shape.into(),
                    broadcast_dimensions: dims,
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let index = batching::bind1(
        cx,
        crate::structural::CONCATENATE,
        &parts,
        Params::Concatenate {
            dimension: usize::from(batched),
        },
    )?;
    Ok(if batched {
        Batched::mapped(index, 0)
    } else {
        Batched::unmapped(index)
    })
}

/// The batching rule of `dynamic_slice`: a gather, as in JAX.
pub(crate) fn batch_dynamic_slice(
    cx: &mut dyn BatchCx,
    operand: &Batched,
    starts: &[Batched],
    slice_sizes: &[usize],
) -> Result<Vec<Batched>> {
    let dims: Vec<usize> = (0..starts.len()).collect();
    let d = GatherDims {
        offset_dims: dims.clone(),
        collapsed_slice_dims: vec![],
        start_index_map: dims,
        operand_batching_dims: vec![],
        start_indices_batching_dims: vec![],
    };
    let index = batch_dynamic_slice_indices(cx, starts)?;
    // XLA's gather clamps the start indices like `dynamic_slice`.
    let params = Params::Gather {
        dimension_numbers: d,
        slice_sizes: slice_sizes.to_vec(),
        mode: GatherScatterMode::PromiseInBounds,
        indices_are_sorted: true,
        unique_indices: true,
    };
    batch_gather(cx, operand, &index, &params)
}

/// The batching rule of `dynamic_update_slice`: a scatter, as in JAX.
pub(crate) fn batch_dynamic_update_slice(
    cx: &mut dyn BatchCx,
    operand: &Batched,
    update: &Batched,
    starts: &[Batched],
) -> Result<Vec<Batched>> {
    let dims: Vec<usize> = (0..starts.len()).collect();
    let d = ScatterDims {
        update_window_dims: dims.clone(),
        inserted_window_dims: vec![],
        scatter_dims_to_operand_dims: dims,
        operand_batching_dims: vec![],
        scatter_indices_batching_dims: vec![],
    };
    let index = batch_dynamic_slice_indices(cx, starts)?;
    let params = Params::Scatter {
        dimension_numbers: d,
        mode: GatherScatterMode::Clip,
        indices_are_sorted: true,
        unique_indices: true,
    };
    batch_scatter(
        cx,
        SCATTER,
        &[operand.clone(), index, update.clone()],
        &params,
    )
}
