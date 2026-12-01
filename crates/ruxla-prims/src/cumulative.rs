//! Cumulative reductions, following JAX's `lax.cumsum_p`, `cumprod_p`,
//! `cummax_p`, `cummin_p`, and `cumlogsumexp_p`.

use ruxla_ir::Atom;
use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Region, i64_array};
use ruxla_ir::{AVal, DType, Error, EvalCx, HostArray, Params, Prim, Primitive, Result, Value};
use ruxla_kernels::array::{self as k, CumulativeOp};
use ruxla_kernels::{Buffer, with_buffer, with_dtype};

use crate::ad::{add_tangents, bind1, full, mul_tangent};
use crate::batching::{self, batched_operand};
use crate::elementwise::{ABS, ADD, EQ, EXP, LOG1P, MAX, MIN, MUL, NE, NEG, OR, SELECT_N, SUB};
use crate::structural::{CONCATENATE, PAD, REV, SLICE};
use crate::structural_ad as sad;
use crate::util::{arity, wrong_params};

/// A cumulative reduction.
#[derive(Debug)]
pub(crate) struct Cumulative {
    name: &'static str,
    op: CumulativeOp,
}

/// The cumulative sum along an axis ([`Params::Cumulative`]).
pub static CUMSUM: Prim = Prim::new(&Cumulative {
    name: "cumsum",
    op: CumulativeOp::Sum,
});
/// The cumulative product along an axis.
pub static CUMPROD: Prim = Prim::new(&Cumulative {
    name: "cumprod",
    op: CumulativeOp::Prod,
});
/// The cumulative maximum along an axis, propagating NaN.
pub static CUMMAX: Prim = Prim::new(&Cumulative {
    name: "cummax",
    op: CumulativeOp::Max,
});
/// The cumulative minimum along an axis, propagating NaN.
pub static CUMMIN: Prim = Prim::new(&Cumulative {
    name: "cummin",
    op: CumulativeOp::Min,
});
/// The cumulative `logsumexp` along an axis (floats only).
pub static CUMLOGSUMEXP: Prim = Prim::new(&Cumulative {
    name: "cumlogsumexp",
    op: CumulativeOp::LogSumExp,
});

fn cumulative_params(name: &'static str, params: &Params) -> Result<(usize, bool)> {
    match *params {
        Params::Cumulative { axis, reverse } => Ok((axis, reverse)),
        _ => Err(wrong_params(name)),
    }
}

/// The identity of an operation as a scalar.
fn identity(op: CumulativeOp, dtype: DType) -> HostArray {
    with_dtype!(dtype, |T| HostArray::from_vec(
        vec![op.identity::<T>()],
        ruxla_ir::Shape::scalar()
    ))
}

/// `stablehlo.compare NE` of floats (NaN test of `x - y`).
fn is_nan(cx: &mut dyn LowerCx, x: &HloValue) -> HloValue {
    cx.op1(
        "stablehlo.compare",
        &[x.clone(), x.clone()],
        "comparison_direction = #stablehlo<comparison_direction NE>, \
         compare_type = #stablehlo<comparison_type FLOAT>",
        &AVal::new(x.aval.shape.clone(), DType::Bool),
    )
}

impl Primitive for Cumulative {
    fn name(&self) -> &'static str {
        self.name
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name, inputs, 1)?;
        let (axis, _) = cumulative_params(self.name, params)?;
        let x = &inputs[0];
        let accepted = match self.op {
            CumulativeOp::LogSumExp => x.dtype.is_float(),
            // Complex numbers are not ordered for XLA's reductions.
            CumulativeOp::Max | CumulativeOp::Min => {
                x.dtype != DType::Bool && !x.dtype.is_complex()
            }
            _ => x.dtype != DType::Bool,
        };
        if !accepted {
            return Err(Error::type_error(
                self.name,
                format!("does not accept {} operands", x.dtype),
            ));
        }
        if axis >= x.shape.rank() {
            return Err(Error::type_error(
                self.name,
                format!("axis {axis} is out of bounds for {x}"),
            ));
        }
        Ok(vec![x.clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (axis, reverse) = cumulative_params(self.name, params)?;
        let x = &inputs[0];
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(k::cumulative(
            v,
            x.shape(),
            axis,
            reverse,
            self.op
        )));
        Ok(vec![HostArray::from_buffer(b, x.shape().clone())])
    }

    /// JAX's `_cumred_batch_rule`.
    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (axis, reverse) = cumulative_params(self.name, params)?;
        let x = &inputs[0];
        let b = batched_operand(self.name, x)?;
        let out = batching::bind1(
            cx,
            Prim::new(self),
            std::slice::from_ref(&x.atom),
            Params::Cumulative {
                axis: batching::batched_dim(axis, b),
                reverse,
            },
        )?;
        Ok(vec![Batched::mapped(out, b)])
    }

    /// JAX's lowering on CPU (`cumred_reduce_window_impl`): a
    /// `reduce_window` whose window spans the axis, padded before it (or
    /// after it, in reverse).
    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (axis, reverse) = cumulative_params(self.name, params)?;
        let x = &inputs[0];
        let shape = x.aval.shape.clone();
        let n = shape[axis];
        if n == 0 {
            return Ok(vec![x.clone()]);
        }
        let dtype = x.aval.dtype;
        let scalar = AVal::scalar(dtype);
        let mut init = cx.constant(&identity(self.op, dtype));
        // `reduce_window_sum`, `_max`, and `_min` broadcast the initial value
        // to its own (scalar) shape in JAX's lowering.
        if matches!(
            self.op,
            CumulativeOp::Sum | CumulativeOp::Max | CumulativeOp::Min
        ) {
            init = cx.op1(
                "stablehlo.broadcast_in_dim",
                &[init],
                "broadcast_dimensions = array<i64>",
                &scalar,
            );
        }
        let op = self.op;
        let mut body = |cx: &mut dyn LowerCx, args: &[HloValue]| {
            let (a, b) = (&args[0], &args[1]);
            Ok(vec![match op {
                CumulativeOp::Sum => cx.op1("stablehlo.add", args, "", &scalar),
                CumulativeOp::Prod => cx.op1("stablehlo.multiply", args, "", &scalar),
                CumulativeOp::Max => cx.min_max("stablehlo.maximum", a, b, &scalar),
                CumulativeOp::Min => cx.min_max("stablehlo.minimum", a, b, &scalar),
                CumulativeOp::LogSumExp => {
                    // JAX's `logaddexp`. NaNs reach the result through the
                    // `select` whether or not `maximum` propagates them.
                    let amax = cx.op1("stablehlo.maximum", args, "", &scalar);
                    let delta = cx.op1("stablehlo.subtract", args, "", &scalar);
                    let nan = is_nan(cx, &delta);
                    let sum = cx.op1("stablehlo.add", args, "", &scalar);
                    let abs = cx.op1("stablehlo.abs", &[delta], "", &scalar);
                    let neg = cx.op1("stablehlo.negate", &[abs], "", &scalar);
                    let exp = cx.op1("stablehlo.exponential", &[neg], "", &scalar);
                    let log = cx.op1("stablehlo.log_plus_one", &[exp], "", &scalar);
                    let r = cx.op1("stablehlo.add", &[amax, log], "", &scalar);
                    cx.op1("stablehlo.select", &[nan, sum, r], "", &scalar)
                }
            }])
        };
        let mut regions = [Region {
            args: vec![scalar.clone(), scalar.clone()],
            body: &mut body,
        }];
        let rank = shape.rank();
        let mut window = vec![1; rank];
        window[axis] = n;
        let padding: Vec<String> = (0..rank)
            .map(|d| match d {
                d if d != axis => String::from("[0, 0]"),
                _ if reverse => format!("[0, {}]", n - 1),
                _ => format!("[{}, 0]", n - 1),
            })
            .collect();
        let ones = vec![1; rank];
        let attrs = format!(
            "base_dilations = {ones}, padding = dense<[{padding}]> : tensor<{rank}x2xi64>, \
             window_dilations = {ones}, window_dimensions = {window}, window_strides = {ones}",
            ones = i64_array(&ones),
            padding = padding.join(", "),
            window = i64_array(&window),
        );
        cx.op_with_regions(
            "stablehlo.reduce_window",
            &[x.clone(), init],
            &attrs,
            &mut regions,
            outputs,
        )
    }

    /// `cumsum` is linear (JAX's `deflinear2`). The others differentiate,
    /// as JAX's `_cumulative_jvp_rule` does, the parallel prefix scan
    /// (`associative_scan`) of their operation.
    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        if self.op == CumulativeOp::Sum {
            return sad::linear_jvp(cx, Prim::new(self), primals, tangents, params);
        }
        let (axis, reverse) = cumulative_params(self.name, params)?;
        let x = Dual {
            p: primals[0].clone(),
            t: tangents[0].clone(),
        };
        let out = associative_scan(cx, self.op, x, axis, reverse)?;
        Ok((vec![out.p], vec![out.t]))
    }

    /// JAX's `_cumsum_transpose_rule`: the cumulative sum in the other
    /// direction.
    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let _ = inputs;
        if self.op != CumulativeOp::Sum {
            return Err(Error::unsupported(self.name, "not linear"));
        }
        let (axis, reverse) = cumulative_params(self.name, params)?;
        let ct = cotangents[0]
            .as_ref()
            .map(|ct| {
                bind1(
                    cx,
                    CUMSUM,
                    std::slice::from_ref(ct),
                    Params::Cumulative {
                        axis,
                        reverse: !reverse,
                    },
                )
            })
            .transpose()?;
        Ok(vec![ct])
    }
}

/// A primal value with its tangent, for differentiating a composition of
/// primitives by applying their JVP rules (as `jax.jvp` traces a function).
#[derive(Clone)]
struct Dual {
    p: Atom,
    t: Tangent,
}

impl Dual {
    fn constant(p: Atom) -> Self {
        Self { p, t: None }
    }
}

/// Applies a primitive to duals with its JVP rule (or just binds it when
/// every tangent is zero).
fn apply(cx: &mut dyn AdCx, prim: Prim, inputs: &[Dual], params: Params) -> Result<Vec<Dual>> {
    let primals: Vec<Atom> = inputs.iter().map(|d| d.p.clone()).collect();
    let tangents: Vec<Tangent> = inputs.iter().map(|d| d.t.clone()).collect();
    if tangents.iter().all(Option::is_none) {
        let outs = cx.bind(prim, &primals, params)?;
        return Ok(outs.into_iter().map(Dual::constant).collect());
    }
    let (ps, ts) = prim.jvp(cx, &primals, &tangents, &params)?;
    Ok(ps.into_iter().zip(ts).map(|(p, t)| Dual { p, t }).collect())
}

fn apply1(cx: &mut dyn AdCx, prim: Prim, inputs: &[Dual], params: Params) -> Result<Dual> {
    let mut outs = apply(cx, prim, inputs, params)?;
    Ok(outs.remove(0))
}

/// JAX's `slicing.slice_in_dim`.
fn slice_in_dim(
    cx: &mut dyn AdCx,
    x: &Dual,
    start: usize,
    limit: usize,
    stride: usize,
    axis: usize,
) -> Result<Dual> {
    let shape = x.p.aval().shape;
    let rank = shape.rank();
    let mut start_indices = vec![0; rank];
    let mut limit_indices = shape.dims().to_vec();
    let mut strides = vec![1; rank];
    start_indices[axis] = start;
    limit_indices[axis] = limit;
    strides[axis] = stride;
    apply1(
        cx,
        SLICE,
        std::slice::from_ref(x),
        Params::Slice {
            start_indices,
            limit_indices,
            strides,
        },
    )
}

/// A scalar zero (or `false`) of a type, as JAX's `lax._const(x, 0)`.
fn zero_literal(dtype: DType) -> Dual {
    Dual::constant(crate::ad::scalar(dtype, Value::Int(0)))
}

/// JAX's `_interleave`: `a` at even positions and `b` at odd positions.
fn interleave(cx: &mut dyn AdCx, a: &Dual, b: &Dual, axis: usize) -> Result<Dual> {
    let (na, nb) = (a.p.aval().shape[axis], b.p.aval().shape[axis]);
    let rank = a.p.aval().shape.rank();
    let dtype = a.p.aval().dtype;
    let mut a_pad = vec![(0, 0, 0); rank];
    let mut b_pad = vec![(0, 0, 0); rank];
    a_pad[axis] = (0, i64::from(na == nb), 1);
    b_pad[axis] = (1, i64::from(na != nb), 1);
    let zero = zero_literal(dtype);
    let a = apply1(
        cx,
        PAD,
        &[a.clone(), zero.clone()],
        Params::Pad {
            padding_config: a_pad,
        },
    )?;
    let b = apply1(
        cx,
        PAD,
        &[b.clone(), zero],
        Params::Pad {
            padding_config: b_pad,
        },
    )?;
    let op = if dtype == DType::Bool { OR } else { ADD };
    apply1(cx, op, &[a, b], Params::None)
}

/// JAX's `_replace_inf`: `x` with `inf` replaced by zero.
fn replace_inf(cx: &mut dyn AdCx, x: &Atom) -> Result<Atom> {
    let aval = x.aval();
    let inf = full(cx, &aval, Value::Float(f64::INFINITY))?;
    let is_inf = bind1(cx, EQ, &[x.clone(), inf], Params::None)?;
    let zeros = full(cx, &aval, Value::Int(0))?;
    bind1(cx, SELECT_N, &[is_inf, x.clone(), zeros], Params::None)
}

/// JAX's `logaddexp` (in `jax._src.lax.other`) with its custom JVP rule.
fn logaddexp(cx: &mut dyn AdCx, a: &Dual, b: &Dual) -> Result<Dual> {
    let (x1, x2) = (&a.p, &b.p);
    let bin = |cx: &mut dyn AdCx, prim: Prim, x: &Atom, y: &Atom| {
        bind1(cx, prim, &[x.clone(), y.clone()], Params::None)
    };
    let un = |cx: &mut dyn AdCx, prim: Prim, x: &Atom| {
        bind1(cx, prim, std::slice::from_ref(x), Params::None)
    };
    let amax = bin(cx, MAX, x1, x2)?;
    let delta = bin(cx, SUB, x1, x2)?;
    let delta_nan = bin(cx, NE, &delta, &delta)?;
    let sum = bin(cx, ADD, x1, x2)?;
    let abs = un(cx, ABS, &delta)?;
    let neg = un(cx, NEG, &abs)?;
    let exp = un(cx, EXP, &neg)?;
    let log = un(cx, LOG1P, &exp)?;
    let r = bin(cx, ADD, &amax, &log)?;
    let out = bind1(cx, SELECT_N, &[delta_nan, r, sum], Params::None)?;
    if a.t.is_none() && b.t.is_none() {
        return Ok(Dual::constant(out));
    }
    let out_finite = replace_inf(cx, &out)?;
    let scale = |cx: &mut dyn AdCx, x: &Atom, t: &Tangent| -> Result<Tangent> {
        if t.is_none() {
            return Ok(None);
        }
        let x = replace_inf(cx, x)?;
        let d = bin(cx, SUB, &x, &out_finite)?;
        let e = un(cx, EXP, &d)?;
        mul_tangent(cx, t, &e)
    };
    let t1 = scale(cx, x1, &a.t)?;
    let t2 = scale(cx, x2, &b.t)?;
    Ok(Dual {
        p: out,
        t: add_tangents(cx, t1, t2)?,
    })
}

/// The combining function of a cumulative reduction, on duals.
fn combine(cx: &mut dyn AdCx, op: CumulativeOp, a: &Dual, b: &Dual) -> Result<Dual> {
    let prim = match op {
        CumulativeOp::Sum => ADD,
        CumulativeOp::Prod => MUL,
        CumulativeOp::Max => MAX,
        CumulativeOp::Min => MIN,
        CumulativeOp::LogSumExp => return logaddexp(cx, a, b),
    };
    apply1(cx, prim, &[a.clone(), b.clone()], Params::None)
}

/// JAX's `lax.associative_scan` of one array, on duals.
fn associative_scan(
    cx: &mut dyn AdCx,
    op: CumulativeOp,
    x: Dual,
    axis: usize,
    reverse: bool,
) -> Result<Dual> {
    let rev = |cx: &mut dyn AdCx, x: &Dual| {
        apply1(
            cx,
            REV,
            std::slice::from_ref(x),
            Params::Rev {
                dimensions: vec![axis],
            },
        )
    };
    let x = if reverse { rev(cx, &x)? } else { x };
    let scanned = scan(cx, op, &x, axis)?;
    if reverse {
        rev(cx, &scanned)
    } else {
        Ok(scanned)
    }
}

/// `_scan` in JAX's `associative_scan`: combines adjacent pairs, scans
/// them recursively (the elements at odd positions), and combines the
/// results with the elements at even positions.
fn scan(cx: &mut dyn AdCx, op: CumulativeOp, elems: &Dual, axis: usize) -> Result<Dual> {
    let n = elems.p.aval().shape[axis];
    if n < 2 {
        return Ok(elems.clone());
    }
    let left = slice_in_dim(cx, elems, 0, n - 1, 2, axis)?;
    let right = slice_in_dim(cx, elems, 1, n, 2, axis)?;
    let reduced = combine(cx, op, &left, &right)?;
    let odd = scan(cx, op, &reduced, axis)?;
    let rest = slice_in_dim(cx, elems, 2, n, 2, axis)?;
    let even = if n.is_multiple_of(2) {
        let m = odd.p.aval().shape[axis];
        let odd_init = slice_in_dim(cx, &odd, 0, m - 1, 1, axis)?;
        combine(cx, op, &odd_init, &rest)?
    } else {
        combine(cx, op, &odd, &rest)?
    };
    let first = slice_in_dim(cx, elems, 0, 1, 1, axis)?;
    let even = apply1(
        cx,
        CONCATENATE,
        &[first, even],
        Params::Concatenate { dimension: axis },
    )?;
    interleave(cx, &even, &odd, axis)
}
