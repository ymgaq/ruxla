//! Elementwise primitives.

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, Target};
use ruxla_ir::{
    AVal, Atom, DType, DTypeKind, Error, EvalCx, HostArray, Params, Prim, Primitive, Result,
    RoundingMethod, Shape, Value,
};
use ruxla_kernels::{BinaryOp, Buffer, CompareOp, Ops, TernaryOp, UnaryOp, with_buffer};

use crate::batching;
use crate::elementwise_ad as ad;
use crate::special;
use crate::structural::BROADCAST_IN_DIM;
use crate::util::{arity, no_params, same, wrong_params};

/// A unary primitive defined by a [`UnaryOp`].
#[derive(Debug)]
pub(crate) struct Unary(pub(crate) UnaryOp);

impl Primitive for Unary {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        if !self.0.supports(inputs[0].dtype) {
            return Err(Error::type_error(
                self.name(),
                format!("does not accept {} operands", inputs[0].dtype),
            ));
        }
        let mut out = inputs[0].clone();
        if self.0 == UnaryOp::Abs {
            // The magnitude of a complex number is real.
            out.dtype = out.dtype.real_dtype();
        }
        Ok(vec![out])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let op = self.0;
        let x = &inputs[0];
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(
            v.iter().map(|&a| Ops::unary(op, a)).collect()
        ));
        let out = HostArray::from_buffer(b, x.shape().clone());
        if op == UnaryOp::Abs && x.dtype().is_complex() {
            // The real part, which holds the magnitude.
            return Ok(vec![out.convert(x.dtype().real_dtype())]);
        }
        Ok(vec![out])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let out = &outputs[0];
        let x = inputs[0].clone();
        if self.0 == UnaryOp::BesselI0e {
            // JAX lowers bessel_i0e by tracing its implementation.
            return special::lower_traced(cx, self.name(), inputs, out, |b, a| {
                ruxla_kernels::special::bessel_i0e(b, &a[0])
            });
        }
        if inputs[0].aval.dtype.is_complex() {
            match self.0 {
                UnaryOp::Abs => return Ok(vec![lower_complex_abs(cx, &x, out)]),
                UnaryOp::Sin | UnaryOp::Cos => {
                    return Ok(vec![lower_complex_sin_cos(cx, &x, self.0 == UnaryOp::Cos)]);
                }
                _ => {}
            }
        }
        Ok(vec![match self.0 {
            // As JAX lowers `square`.
            UnaryOp::Square => cx.op1("stablehlo.multiply", &[x.clone(), x], "", out),
            // CHLO's erf_inv, which XLA expands, as in JAX.
            UnaryOp::ErfInv => cx.op1("chlo.erf_inv", &[x], "", out),
            // StableHLO's sign does not accept unsigned integers; JAX lowers
            // it as `x != 0`.
            UnaryOp::Sign if out.dtype.kind() == DTypeKind::UnsignedInt => {
                let zero = cx.splat(Value::Int(0), out);
                let one = cx.splat(Value::Int(1), out);
                let pred_aval = AVal::new(out.shape.clone(), DType::Bool);
                let nonzero = compare(cx, "NE", &x, &zero, &pred_aval);
                cx.op1("stablehlo.select", &[nonzero, one, zero], "", out)
            }
            op => cx.op1(unary_hlo(op), &[x], "", out),
        }])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (a, t) = ad::unary_jvp(cx, self.0, &primals[0], &tangents[0])?;
        Ok((vec![a], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        let _ = inputs;
        ad::unary_transpose(cx, self.0, &cotangents[0])
    }
}

/// A binary primitive defined by a [`BinaryOp`]. Operands have the same
/// shape and type.
#[derive(Debug)]
pub(crate) struct Binary(pub(crate) BinaryOp);

impl Primitive for Binary {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        no_params(self.name(), params)?;
        same(self.name(), &inputs[0], &inputs[1])?;
        if !self.0.supports(inputs[0].dtype) {
            return Err(Error::type_error(
                self.name(),
                format!("does not accept {} operands", inputs[0].dtype),
            ));
        }
        Ok(vec![inputs[0].clone()])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let op = self.0;
        let (x, y) = (&inputs[0], &inputs[1]);
        let b = with_buffer!(x.buffer(), |a| {
            let b = y.as_slice().expect("same types");
            Buffer::from_vec(
                a.iter()
                    .zip(b)
                    .map(|(&p, &q)| Ops::binary(op, p, q))
                    .collect(),
            )
        });
        Ok(vec![HostArray::from_buffer(b, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let out = &outputs[0];
        if matches!(
            self.0,
            BinaryOp::Igamma
                | BinaryOp::Igammac
                | BinaryOp::IgammaGradA
                | BinaryOp::RandomGammaGrad
        ) {
            // JAX lowers these by tracing their implementations.
            let op = self.0;
            return special::lower_traced(cx, self.name(), inputs, out, |b, a| {
                ruxla_kernels::special::eval_binary(b, op, &a[0], &a[1])
            });
        }
        Ok(vec![match self.0 {
            BinaryOp::Max | BinaryOp::Min if out.dtype.is_complex() => {
                lower_complex_min_max(cx, self.0 == BinaryOp::Max, &inputs[0], &inputs[1])
            }
            BinaryOp::Max => cx.min_max("stablehlo.maximum", &inputs[0], &inputs[1], out),
            BinaryOp::Min => cx.min_max("stablehlo.minimum", &inputs[0], &inputs[1], out),
            op => cx.op1(binary_hlo(op), inputs, "", out),
        }])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (a, t) = ad::binary_jvp(
            cx,
            self.0,
            &primals[0],
            &primals[1],
            &tangents[0],
            &tangents[1],
        )?;
        Ok((vec![a], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        ad::binary_transpose(cx, self.0, &cotangents[0], inputs)
    }
}

/// A comparison primitive.
#[derive(Debug)]
pub(crate) struct Compare(pub(crate) CompareOp);

impl Primitive for Compare {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        no_params(self.name(), params)?;
        same(self.name(), &inputs[0], &inputs[1])?;
        if !self.0.supports(inputs[0].dtype) {
            return Err(Error::type_error(
                self.name(),
                format!("does not accept {} operands", inputs[0].dtype),
            ));
        }
        Ok(vec![AVal::new(inputs[0].shape.clone(), DType::Bool)])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let op = self.0;
        let (x, y) = (&inputs[0], &inputs[1]);
        let out: Vec<bool> = with_buffer!(x.buffer(), |a| {
            let b = y.as_slice().expect("same types");
            a.iter()
                .zip(b)
                .map(|(&p, &q)| ruxla_kernels::compare(op, p, q))
                .collect()
        });
        Ok(vec![HostArray::from_vec(out, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let direction = match self.0 {
            CompareOp::Eq => "EQ",
            CompareOp::Ne => "NE",
            CompareOp::Lt => "LT",
            CompareOp::Le => "LE",
            CompareOp::Gt => "GT",
            CompareOp::Ge => "GE",
        };
        Ok(vec![compare(
            cx,
            direction,
            &inputs[0],
            &inputs[1],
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
        let _ = tangents;
        let outs = cx.bind(Prim::new(self), primals, params.clone())?;
        let n = outs.len();
        Ok((outs, vec![None; n]))
    }
}

/// A ternary primitive defined by a [`TernaryOp`]. Operands have the same
/// shape and type.
#[derive(Debug)]
pub(crate) struct Ternary(pub(crate) TernaryOp);

impl Primitive for Ternary {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 3)?;
        no_params(self.name(), params)?;
        same(self.name(), &inputs[0], &inputs[1])?;
        same(self.name(), &inputs[0], &inputs[2])?;
        if !self.0.supports(inputs[0].dtype) {
            return Err(Error::type_error(
                self.name(),
                format!("does not accept {} operands", inputs[0].dtype),
            ));
        }
        Ok(vec![inputs[0].clone()])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let op = self.0;
        let (x, y, z) = (&inputs[0], &inputs[1], &inputs[2]);
        let b = with_buffer!(x.buffer(), |a| {
            let b = y.as_slice().expect("same types");
            let c = z.as_slice().expect("same types");
            Buffer::from_vec(
                a.iter()
                    .zip(b)
                    .zip(c)
                    .map(|((&p, &q), &r)| Ops::ternary(op, p, q, r))
                    .collect(),
            )
        });
        Ok(vec![HostArray::from_buffer(b, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        // JAX lowers it by tracing its implementation.
        special::lower_traced(cx, self.name(), inputs, &outputs[0], |b, a| {
            ruxla_kernels::special::regularized_incomplete_beta(b, &a[0], &a[1], &a[2])
        })
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (a, t) = ad::ternary_jvp(cx, self.0, primals, tangents)?;
        Ok((vec![a], vec![t]))
    }
}

/// `is_finite`.
#[derive(Debug)]
pub(crate) struct IsFinite;

impl Primitive for IsFinite {
    fn name(&self) -> &'static str {
        "is_finite"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        if !inputs[0].dtype.is_float() {
            return Err(Error::type_error(
                self.name(),
                format!("expected floats, got {}", inputs[0]),
            ));
        }
        Ok(vec![AVal::new(inputs[0].shape.clone(), DType::Bool)])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let x = &inputs[0];
        let out: Vec<bool> = with_buffer!(x.buffer(), |v| v
            .iter()
            .map(|&a| Ops::is_finite(a))
            .collect());
        Ok(vec![HostArray::from_vec(out, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![cx.op1("stablehlo.is_finite", inputs, "", &outputs[0])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let _ = tangents;
        let outs = cx.bind(Prim::new(self), primals, params.clone())?;
        let n = outs.len();
        Ok((outs, vec![None; n]))
    }
}

/// `round`, with a rounding method.
#[derive(Debug)]
pub(crate) struct Round;

impl Primitive for Round {
    fn name(&self) -> &'static str {
        "round"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Round { .. } = params else {
            return Err(wrong_params(self.name()));
        };
        if !inputs[0].dtype.is_float() {
            return Err(Error::type_error(
                self.name(),
                format!("expected floats, got {}", inputs[0]),
            ));
        }
        Ok(vec![inputs[0].clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Round { method } = params else {
            return Err(wrong_params(self.name()));
        };
        let op = match method {
            RoundingMethod::AwayFromZero => UnaryOp::Round,
            RoundingMethod::ToNearestEven => UnaryOp::RoundEven,
        };
        Unary(op).eval(&NoCx, inputs, &Params::None)
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::Round { method } = params else {
            return Err(wrong_params(self.name()));
        };
        let op = match method {
            RoundingMethod::AwayFromZero => "stablehlo.round_nearest_afz",
            RoundingMethod::ToNearestEven => "stablehlo.round_nearest_even",
        };
        Ok(vec![cx.op1(op, inputs, "", &outputs[0])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let _ = tangents;
        let Params::Round { method } = *params else {
            return Err(wrong_params(self.name()));
        };
        let (a, t) = ad::round_jvp(cx, &primals[0], method)?;
        Ok((vec![a], vec![t]))
    }
}

/// `integer_pow`.
#[derive(Debug)]
pub(crate) struct IntegerPow;

impl Primitive for IntegerPow {
    fn name(&self) -> &'static str {
        "integer_pow"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::IntegerPow { y } = params else {
            return Err(wrong_params(self.name()));
        };
        let d = inputs[0].dtype;
        if d == DType::Bool || (*y < 0 && !d.is_inexact()) {
            return Err(Error::type_error(
                self.name(),
                format!("cannot raise {} to the power {y}", inputs[0]),
            ));
        }
        Ok(vec![inputs[0].clone()])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::IntegerPow { y } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(
            v.iter()
                .map(|&a| ruxla_kernels::integer_pow(a, *y))
                .collect()
        ));
        Ok(vec![HostArray::from_buffer(b, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let Params::IntegerPow { y } = *params else {
            return Err(wrong_params(self.name()));
        };
        let out = &outputs[0];
        // Exponentiation by squaring, as JAX lowers integer_pow.
        let mut acc: Option<HloValue> = None;
        let mut base = inputs[0].clone();
        let mut n = y.unsigned_abs();
        while n > 0 {
            if n & 1 == 1 {
                acc = Some(match acc {
                    None => base.clone(),
                    Some(a) => cx.op1("stablehlo.multiply", &[a, base.clone()], "", out),
                });
            }
            n >>= 1;
            if n > 0 {
                base = cx.op1("stablehlo.multiply", &[base.clone(), base], "", out);
            }
        }
        let positive = match acc {
            Some(a) => a,
            None => cx.splat(Value::Int(1), out),
        };
        if y >= 0 {
            return Ok(vec![positive]);
        }
        let one = cx.splat(Value::Int(1), out);
        Ok(vec![cx.op1("stablehlo.divide", &[one, positive], "", out)])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let Params::IntegerPow { y } = *params else {
            return Err(wrong_params(self.name()));
        };
        let (a, t) = ad::integer_pow_jvp(cx, &primals[0], &tangents[0], y)?;
        Ok((vec![a], vec![t]))
    }
}

/// `convert_element_type`.
#[derive(Debug)]
pub(crate) struct ConvertElementType;

impl Primitive for ConvertElementType {
    fn name(&self) -> &'static str {
        "convert_element_type"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Convert { new_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        Ok(vec![AVal::new(inputs[0].shape.clone(), *new_dtype)])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Convert { new_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        Ok(vec![inputs[0].convert(*new_dtype)])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let out = &outputs[0];
        let mut x = inputs[0].clone();
        if x.aval.dtype.is_complex() && !out.dtype.is_complex() {
            // As JAX lowers it: the real part is converted.
            x = complex_part(cx, &x, false);
            if out.dtype == DType::Bool {
                // As JAX's `convert_hlo`: `x != 0`.
                let zero = cx.splat(Value::Int(0), &x.aval);
                return Ok(vec![compare(cx, "NE", &x, &zero, out)]);
            }
        }
        Ok(vec![cx.op1("stablehlo.convert", &[x], "", out)])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let Params::Convert { new_dtype } = *params else {
            return Err(wrong_params(self.name()));
        };
        let (a, t) = ad::convert_jvp(cx, &primals[0], &tangents[0], new_dtype)?;
        Ok((vec![a], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        ad::convert_transpose(cx, &cotangents[0], &inputs[0])
    }
}

/// `bitcast_convert_type`: reinterprets the bits as a type of the same size.
#[derive(Debug)]
pub(crate) struct BitcastConvertType;

impl Primitive for BitcastConvertType {
    fn name(&self) -> &'static str {
        "bitcast_convert_type"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let Params::Convert { new_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        let d = inputs[0].dtype;
        if d.size_in_bytes() != new_dtype.size_in_bytes()
            || d == DType::Bool
            || *new_dtype == DType::Bool
            || d.is_complex()
            || new_dtype.is_complex()
        {
            return Err(Error::type_error(
                self.name(),
                format!("cannot reinterpret {d} as {new_dtype}"),
            ));
        }
        Ok(vec![AVal::new(inputs[0].shape.clone(), *new_dtype)])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let Params::Convert { new_dtype } = params else {
            return Err(wrong_params(self.name()));
        };
        let x = &inputs[0];
        Ok(vec![HostArray::from_bytes(
            &x.to_bytes(),
            x.shape().clone(),
            *new_dtype,
        )?])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        batching::elementwise(cx, Prim::new(self), inputs, params)
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![cx.op1(
            "stablehlo.bitcast_convert",
            inputs,
            "",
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
        let _ = tangents;
        let outs = cx.bind(Prim::new(self), primals, params.clone())?;
        let n = outs.len();
        Ok((outs, vec![None; n]))
    }
}

/// `select_n(which, *cases)`: element `i` comes from `cases[which[i]]`.
/// `which` is a bool (two cases at most) or `i32`, and is a scalar or has
/// the shape of the cases.
#[derive(Debug)]
pub(crate) struct SelectN;

impl Primitive for SelectN {
    fn name(&self) -> &'static str {
        "select_n"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        let name = self.name();
        no_params(name, params)?;
        let [which, cases @ ..] = inputs else {
            return Err(Error::type_error(name, "expected operands"));
        };
        let Some(first) = cases.first() else {
            return Err(Error::type_error(name, "expected a case"));
        };
        for c in cases {
            same(name, first, c)?;
        }
        match which.dtype {
            DType::Bool if cases.len() <= 2 => {}
            DType::I32 => {}
            _ => {
                return Err(Error::type_error(
                    name,
                    format!("invalid predicate {which} for {} cases", cases.len()),
                ));
            }
        }
        if which.shape.rank() != 0 && which.shape != first.shape {
            return Err(Error::type_error(
                name,
                format!("the predicate {which} must be a scalar or match {first}"),
            ));
        }
        Ok(vec![first.clone()])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let which: Vec<usize> = crate::util::indices(&inputs[0].convert(DType::I64))
            .into_iter()
            .map(|i| i.max(0) as usize)
            .collect();
        let cases = &inputs[1..];
        let b = with_buffer!(cases[0].buffer(), |first| {
            let slices: Vec<&[_]> = std::iter::once(first.as_slice())
                .chain(cases[1..].iter().map(|c| c.as_slice().expect("same types")))
                .collect();
            Buffer::from_vec(ruxla_kernels::array::select_n(&which, &slices))
        });
        Ok(vec![HostArray::from_buffer(b, cases[0].shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        let (which, cases) = (&inputs[0], &inputs[1..]);
        let example = cases[0].example_aval();
        if which.example_aval().shape.rank() == example.shape.rank() {
            return batching::elementwise(cx, SELECT_N, inputs, params);
        }
        // A scalar predicate per example selects whole cases.
        let (which, bdim) = match which.bdim {
            // The cases are elementwise among themselves.
            None => {
                let first = cases.iter().find_map(|c| c.bdim).unwrap_or(0);
                let bdim = if cases.iter().all(|c| c.bdim == Some(first)) {
                    first
                } else {
                    0
                };
                (which.atom.clone(), bdim)
            }
            // The predicate (shape `[n]`) is broadcast to the cases.
            Some(_) => (
                batching::broadcast_example_scalar(cx, &which.atom, &example.shape)?,
                0,
            ),
        };
        let mut atoms = vec![which];
        for c in cases {
            atoms.push(batching::move_bdim(cx, c, bdim)?);
        }
        let out = batching::bind1(cx, SELECT_N, &atoms, params.clone())?;
        Ok(vec![Batched::mapped(out, bdim)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (which, cases) = (&inputs[0], &inputs[1..]);
        let out = &outputs[0];
        if cases.len() == 1 {
            return Ok(vec![cases[0].clone()]);
        }
        if which.aval.dtype == DType::Bool {
            // select(pred, on_true, on_false): `true` picks the second case.
            let operands = [which.clone(), cases[1].clone(), cases[0].clone()];
            return Ok(vec![cx.op1("stablehlo.select", &operands, "", out)]);
        }
        // An i32 predicate picks case k where k is the largest index with
        // which >= k, which also clamps out-of-range indices.
        let pred_aval = AVal::new(which.aval.shape.clone(), DType::Bool);
        let mut result = cases[0].clone();
        for (k, case) in cases.iter().enumerate().skip(1) {
            let k = cx.splat(Value::Int(k as i64), &which.aval);
            let pred = compare(cx, "GE", which, &k, &pred_aval);
            result = cx.op1("stablehlo.select", &[pred, case.clone(), result], "", out);
        }
        Ok(vec![result])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (a, t) = ad::select_n_jvp(cx, primals, tangents)?;
        Ok((vec![a], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        ad::select_n_transpose(cx, &cotangents[0], inputs)
    }
}

/// `clamp(lo, x, hi)`; `lo` and `hi` are scalars or have the shape of `x`.
#[derive(Debug)]
pub(crate) struct Clamp;

impl Primitive for Clamp {
    fn name(&self) -> &'static str {
        "clamp"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 3)?;
        no_params(self.name(), params)?;
        let x = &inputs[1];
        if x.dtype == DType::Bool || x.dtype.is_complex() {
            return Err(Error::type_error(
                self.name(),
                format!("does not accept {} operands", x.dtype),
            ));
        }
        for b in [&inputs[0], &inputs[2]] {
            if b.dtype != x.dtype || (b.shape.rank() != 0 && b.shape != x.shape) {
                return Err(Error::type_error(
                    self.name(),
                    format!("bounds must be scalars or match {x}, got {b}"),
                ));
            }
        }
        Ok(vec![x.clone()])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let x = &inputs[1];
        let b = with_buffer!(x.buffer(), |v| {
            let lo = inputs[0].as_slice().expect("same types");
            let hi = inputs[2].as_slice().expect("same types");
            Buffer::from_vec(ruxla_kernels::array::clamp(lo, v, hi))
        });
        Ok(vec![HostArray::from_buffer(b, x.shape().clone())])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        // As JAX's `_clamp_batch_rule`.
        let (lo, x, hi) = (&inputs[0], &inputs[1], &inputs[2]);
        let (lo_aval, x_aval, hi_aval) = (lo.atom.aval(), x.atom.aval(), hi.atom.aval());
        let rank = |a: &Atom| a.aval().shape.rank();
        let broadcast = |cx: &mut dyn BatchCx, a: Atom, shape: &Shape, dims: Vec<usize>| {
            batching::bind1(
                cx,
                BROADCAST_IN_DIM,
                &[a],
                Params::BroadcastInDim {
                    shape: shape.clone(),
                    broadcast_dimensions: dims,
                },
            )
        };
        let clamp = |cx: &mut dyn BatchCx, lo: Atom, x: Atom, hi: Atom| {
            batching::bind1(cx, CLAMP, &[lo, x, hi], params.clone())
        };
        // Special cases without transposes.
        if let (Some(b), true) = (x.bdim, lo.bdim == x.bdim && hi.bdim == x.bdim) {
            if lo_aval.shape == x_aval.shape && hi_aval.shape == x_aval.shape {
                let out = clamp(cx, lo.atom.clone(), x.atom.clone(), hi.atom.clone())?;
                return Ok(vec![Batched::mapped(out, b)]);
            }
            if lo_aval.shape.rank() == 1 && hi_aval.shape.rank() == 1 {
                let lo = broadcast(cx, lo.atom.clone(), &x_aval.shape, vec![b])?;
                let hi = broadcast(cx, hi.atom.clone(), &x_aval.shape, vec![b])?;
                let out = clamp(cx, lo, x.atom.clone(), hi)?;
                return Ok(vec![Batched::mapped(out, b)]);
            }
        } else if let Some(b) = x.bdim
            && lo_aval.shape.rank() == 0
            && hi_aval.shape.rank() == 0
        {
            let out = clamp(cx, lo.atom.clone(), x.atom.clone(), hi.atom.clone())?;
            return Ok(vec![Batched::mapped(out, b)]);
        }
        // Otherwise the batch dimensions move to the front, and bounds are
        // broadcast to the operand.
        let front = |cx: &mut dyn BatchCx, v: &Batched| {
            if v.atom.aval().shape.rank() > 0 {
                batching::bdim_at_front(cx, v)
            } else {
                Ok(v.atom.clone())
            }
        };
        let mut lo = front(cx, lo)?;
        let mut hi = front(cx, hi)?;
        let mut x = front(cx, x)?;
        let shape = x.aval().shape;
        for bound in [&mut lo, &mut hi] {
            let r = rank(bound);
            if r == 0 && shape.rank() > 0 {
                *bound = broadcast(cx, bound.clone(), &shape, vec![])?;
            } else if 0 < r && r < shape.rank() {
                *bound = broadcast(cx, bound.clone(), &shape, vec![0])?;
            }
        }
        if shape.rank() == 0
            && let Some(b) = [&lo, &hi].into_iter().find(|b| rank(b) > 0)
        {
            let target = b.aval().shape;
            x = broadcast(cx, x, &target, vec![])?;
        }
        let out = clamp(cx, lo, x, hi)?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        _: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let aval = &outputs[0];
        if cx.target() == Target::Jax || !aval.dtype.is_float() {
            return Ok(vec![cx.op1("stablehlo.clamp", inputs, "", aval)]);
        }
        // Clamping with NaN propagation (see `Target::Pjrt`).
        let bound = |cx: &mut dyn LowerCx, b: &HloValue| {
            if b.aval.shape == aval.shape {
                b.clone()
            } else {
                cx.op1(
                    "stablehlo.broadcast_in_dim",
                    std::slice::from_ref(b),
                    "broadcast_dimensions = array<i64>",
                    aval,
                )
            }
        };
        let lo = bound(cx, &inputs[0]);
        let hi = bound(cx, &inputs[2]);
        let x = cx.min_max("stablehlo.maximum", &inputs[1], &lo, aval);
        Ok(vec![cx.min_max("stablehlo.minimum", &x, &hi, aval)])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let (a, t) = ad::clamp_jvp(cx, primals, tangents)?;
        Ok((vec![a], vec![t]))
    }
}

/// Returns the StableHLO operation of a unary operation lowered one to one.
fn unary_hlo(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg => "stablehlo.negate",
        UnaryOp::Abs => "stablehlo.abs",
        UnaryOp::Sign => "stablehlo.sign",
        UnaryOp::Not => "stablehlo.not",
        UnaryOp::Floor => "stablehlo.floor",
        UnaryOp::Ceil => "stablehlo.ceil",
        UnaryOp::Round => "stablehlo.round_nearest_afz",
        UnaryOp::RoundEven => "stablehlo.round_nearest_even",
        UnaryOp::Exp => "stablehlo.exponential",
        UnaryOp::Expm1 => "stablehlo.exponential_minus_one",
        UnaryOp::Log => "stablehlo.log",
        UnaryOp::Log1p => "stablehlo.log_plus_one",
        UnaryOp::Sqrt => "stablehlo.sqrt",
        UnaryOp::Rsqrt => "stablehlo.rsqrt",
        UnaryOp::Cbrt => "stablehlo.cbrt",
        UnaryOp::Sin => "stablehlo.sine",
        UnaryOp::Cos => "stablehlo.cosine",
        UnaryOp::Tan => "stablehlo.tan",
        UnaryOp::Tanh => "stablehlo.tanh",
        UnaryOp::Logistic => "stablehlo.logistic",
        UnaryOp::Square => "stablehlo.multiply",
        UnaryOp::ErfInv => "chlo.erf_inv",
        // CHLO's operations, which XLA expands, as in JAX (which lowers
        // `lgamma` of `f32` with its own implementation instead).
        UnaryOp::Lgamma => "chlo.lgamma",
        UnaryOp::Digamma => "chlo.digamma",
        UnaryOp::Erf => "chlo.erf",
        UnaryOp::Erfc => "chlo.erfc",
        UnaryOp::BesselI1e => "chlo.bessel_i1e",
        UnaryOp::BesselI0e => unreachable!("lowered by tracing"),
    }
}

/// Returns the StableHLO operation of a binary operation.
fn binary_hlo(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "stablehlo.add",
        BinaryOp::Sub => "stablehlo.subtract",
        BinaryOp::Mul => "stablehlo.multiply",
        BinaryOp::Div => "stablehlo.divide",
        BinaryOp::Rem => "stablehlo.remainder",
        BinaryOp::Pow => "stablehlo.power",
        BinaryOp::Max => "stablehlo.maximum",
        BinaryOp::Min => "stablehlo.minimum",
        BinaryOp::Atan2 => "stablehlo.atan2",
        BinaryOp::And => "stablehlo.and",
        BinaryOp::Or => "stablehlo.or",
        BinaryOp::Xor => "stablehlo.xor",
        BinaryOp::ShiftLeft => "stablehlo.shift_left",
        BinaryOp::ShiftRightLogical => "stablehlo.shift_right_logical",
        BinaryOp::ShiftRightArithmetic => "stablehlo.shift_right_arithmetic",
        BinaryOp::Polygamma => "chlo.polygamma",
        BinaryOp::Zeta => "chlo.zeta",
        BinaryOp::Igamma
        | BinaryOp::Igammac
        | BinaryOp::IgammaGradA
        | BinaryOp::RandomGammaGrad => {
            unreachable!("lowered by tracing")
        }
    }
}

/// Emits `stablehlo.real` or `stablehlo.imag` of a complex value.
pub(crate) fn complex_part(cx: &mut dyn LowerCx, x: &HloValue, imag: bool) -> HloValue {
    let part = AVal::new(x.aval.shape.clone(), x.aval.dtype.real_dtype());
    let op = if imag {
        "stablehlo.imag"
    } else {
        "stablehlo.real"
    };
    cx.op1(op, std::slice::from_ref(x), "", &part)
}

/// Emits `stablehlo.complex` of real and imaginary parts.
pub(crate) fn make_complex(cx: &mut dyn LowerCx, re: &HloValue, im: &HloValue) -> HloValue {
    let dtype = re.aval.dtype.complex_dtype().expect("f32 or f64 parts");
    let out = AVal::new(re.aval.shape.clone(), dtype);
    cx.op1("stablehlo.complex", &[re.clone(), im.clone()], "", &out)
}

/// The `abs` of complex numbers as JAX lowers it: `lax.hypot` of the real
/// and imaginary parts (see [`ruxla_kernels::Complex::abs`]).
fn lower_complex_abs(cx: &mut dyn LowerCx, x: &HloValue, out: &AVal) -> HloValue {
    let (k, e_hi) = if out.dtype == DType::F32 {
        (75, 63)
    } else {
        (537, 511)
    };
    let pred = AVal::new(out.shape.clone(), DType::Bool);
    let x1 = complex_part(cx, x, false);
    let x2 = complex_part(cx, x, true);
    let a1 = cx.op1("stablehlo.abs", std::slice::from_ref(&x1), "", out);
    let a2 = cx.op1("stablehlo.abs", std::slice::from_ref(&x2), "", out);
    let m = cx.min_max("stablehlo.maximum", &a1, &a2, out);
    let pow2 = |cx: &mut dyn LowerCx, e: i32| cx.splat(Value::Float(2f64.powi(e)), out);
    let big = pow2(cx, e_hi);
    let hi = compare(cx, "GE", &m, &big, &pred);
    let small = pow2(cx, e_hi - k);
    let lo = compare(cx, "LE", &m, &small, &pred);
    let s_down = pow2(cx, -k);
    let s_up = pow2(cx, k);
    let one = cx.splat(Value::Float(1.0), out);
    let select = |cx: &mut dyn LowerCx, p: &HloValue, a: &HloValue, b: &HloValue| {
        cx.op1(
            "stablehlo.select",
            &[p.clone(), a.clone(), b.clone()],
            "",
            out,
        )
    };
    let mul = |cx: &mut dyn LowerCx, a: &HloValue, b: &HloValue| {
        cx.op1("stablehlo.multiply", &[a.clone(), b.clone()], "", out)
    };
    let mut scaled = Vec::new();
    for xi in [&x1, &x2] {
        let down = mul(cx, xi, &s_down);
        let up = mul(cx, xi, &s_up);
        let inner = select(cx, &lo, &up, xi);
        scaled.push(select(cx, &hi, &down, &inner));
    }
    let inner = select(cx, &lo, &s_down, &one);
    let inv_scale = select(cx, &hi, &s_up, &inner);
    let sq1 = mul(cx, &scaled[0], &scaled[0]);
    let sq2 = mul(cx, &scaled[1], &scaled[1]);
    let sum = cx.op1("stablehlo.add", &[sq1, sq2], "", out);
    let r_scaled = cx.op1("stablehlo.sqrt", &[sum], "", out);
    let r = mul(cx, &r_scaled, &inv_scale);
    let inf = cx.splat(Value::Float(f64::INFINITY), out);
    let i1 = compare(cx, "EQ", &a1, &inf, &pred);
    let i2 = compare(cx, "EQ", &a2, &inf, &pred);
    let either = cx.op1("stablehlo.or", &[i1, i2], "", &pred);
    select(cx, &either, &inf, &r)
}

/// `sin` and `cos` of complex numbers as JAX lowers them (`_sin_complex`
/// and `_cos_complex`, with `expm1` against cancellation).
fn lower_complex_sin_cos(cx: &mut dyn LowerCx, x: &HloValue, cos: bool) -> HloValue {
    let a = complex_part(cx, x, false);
    let b = complex_part(cx, x, true);
    let part = a.aval.clone();
    let pred = AVal::new(part.shape.clone(), DType::Bool);
    let zero = cx.splat(Value::Float(0.0), &part);
    let two = cx.splat(Value::Float(2.0), &part);
    let a_is_zero = compare(cx, "EQ", &a, &zero, &pred);
    let sn = cx.op1("stablehlo.sine", std::slice::from_ref(&a), "", &part);
    let cs = cx.op1("stablehlo.cosine", std::slice::from_ref(&a), "", &part);
    let e1m = cx.op1(
        "stablehlo.exponential_minus_one",
        std::slice::from_ref(&b),
        "",
        &part,
    );
    let nb = cx.op1("stablehlo.negate", &[b], "", &part);
    let e2m = cx.op1("stablehlo.exponential_minus_one", &[nb], "", &part);
    let d = cx.op1("stablehlo.subtract", &[e1m.clone(), e2m.clone()], "", &part);
    let snh = cx.op1("stablehlo.divide", &[d, two.clone()], "", &part);
    let s = cx.op1("stablehlo.add", &[e1m, e2m], "", &part);
    let s = cx.op1("stablehlo.add", &[s, two.clone()], "", &part);
    let csh = cx.op1("stablehlo.divide", &[s, two], "", &part);
    let (re, im) = if cos {
        let re = cx.op1("stablehlo.multiply", &[cs, csh], "", &part);
        let nsn = cx.op1("stablehlo.negate", &[sn], "", &part);
        let im = cx.op1("stablehlo.multiply", &[nsn, snh], "", &part);
        (re, im)
    } else {
        let re = cx.op1("stablehlo.multiply", &[sn, csh], "", &part);
        let im = cx.op1("stablehlo.multiply", &[cs, snh], "", &part);
        (re, im)
    };
    let special = if cos {
        make_complex(cx, &re, &zero)
    } else {
        make_complex(cx, &zero, &im)
    };
    let general = make_complex(cx, &re, &im);
    cx.op1(
        "stablehlo.select",
        &[a_is_zero, special, general],
        "",
        &x.aval,
    )
}

/// `max` and `min` of complex numbers as JAX lowers them: lexicographic
/// comparisons of the parts select `x` or `y`.
fn lower_complex_min_max(cx: &mut dyn LowerCx, max: bool, x: &HloValue, y: &HloValue) -> HloValue {
    let direction = if max { "GT" } else { "LT" };
    let pred = AVal::new(x.aval.shape.clone(), DType::Bool);
    let (rx, ry) = (complex_part(cx, x, false), complex_part(cx, y, false));
    let real_eq = compare(cx, "EQ", &rx, &ry, &pred);
    let real_cmp = compare(cx, direction, &rx, &ry, &pred);
    let (ix, iy) = (complex_part(cx, x, true), complex_part(cx, y, true));
    let imag_cmp = compare(cx, direction, &ix, &iy, &pred);
    let which = cx.op1(
        "stablehlo.select",
        &[real_eq, imag_cmp, real_cmp],
        "",
        &pred,
    );
    cx.op1(
        "stablehlo.select",
        &[which, x.clone(), y.clone()],
        "",
        &x.aval,
    )
}

/// Emits `stablehlo.compare` with the comparison type of the operands.
pub(crate) fn compare(
    cx: &mut dyn LowerCx,
    direction: &str,
    a: &HloValue,
    b: &HloValue,
    out: &AVal,
) -> HloValue {
    let compare_type = match a.aval.dtype.kind() {
        DTypeKind::Float | DTypeKind::Complex => "FLOAT",
        DTypeKind::SignedInt => "SIGNED",
        DTypeKind::UnsignedInt | DTypeKind::Bool => "UNSIGNED",
    };
    let attrs = format!(
        "comparison_direction = #stablehlo<comparison_direction {direction}>, \
         compare_type = #stablehlo<comparison_type {compare_type}>"
    );
    cx.op1("stablehlo.compare", &[a.clone(), b.clone()], &attrs, out)
}

/// An evaluation context for primitives without nested functions.
struct NoCx;

impl EvalCx for NoCx {
    fn eval_function(&self, _: &ruxla_ir::Function, _: &[HostArray]) -> Result<Vec<HostArray>> {
        Err(Error::Malformed(String::from("no nested functions here")))
    }
}

macro_rules! unary {
    ($($(#[$m:meta])* $name:ident => $op:ident;)*) => {$(
        $(#[$m])*
        pub static $name: Prim = Prim::new(&Unary(UnaryOp::$op));
    )*};
}

macro_rules! binary {
    ($($(#[$m:meta])* $name:ident => $op:ident;)*) => {$(
        $(#[$m])*
        pub static $name: Prim = Prim::new(&Binary(BinaryOp::$op));
    )*};
}

macro_rules! compare {
    ($($(#[$m:meta])* $name:ident => $op:ident;)*) => {$(
        $(#[$m])*
        pub static $name: Prim = Prim::new(&Compare(CompareOp::$op));
    )*};
}

unary! {
    /// `-x`.
    NEG => Neg;
    /// `|x|`.
    ABS => Abs;
    /// The sign.
    SIGN => Sign;
    /// Logical or bitwise not.
    NOT => Not;
    /// Round down.
    FLOOR => Floor;
    /// Round up.
    CEIL => Ceil;
    /// `e^x`.
    EXP => Exp;
    /// `e^x - 1`.
    EXPM1 => Expm1;
    /// Natural logarithm.
    LOG => Log;
    /// `log(1 + x)`.
    LOG1P => Log1p;
    /// Square root.
    SQRT => Sqrt;
    /// `1 / sqrt(x)`.
    RSQRT => Rsqrt;
    /// Cube root.
    CBRT => Cbrt;
    /// Sine.
    SIN => Sin;
    /// Cosine.
    COS => Cos;
    /// Tangent.
    TAN => Tan;
    /// Hyperbolic tangent.
    TANH => Tanh;
    /// The logistic sigmoid.
    LOGISTIC => Logistic;
    /// `x * x`.
    SQUARE => Square;
    /// The inverse error function.
    ERF_INV => ErfInv;
    /// The logarithm of the absolute value of the gamma function.
    LGAMMA => Lgamma;
    /// The digamma function.
    DIGAMMA => Digamma;
    /// The error function.
    ERF => Erf;
    /// The complementary error function.
    ERFC => Erfc;
    /// `exp(-|x|) I0(x)`.
    BESSEL_I0E => BesselI0e;
    /// `exp(-|x|) I1(x)`.
    BESSEL_I1E => BesselI1e;
}

binary! {
    /// `x + y`.
    ADD => Add;
    /// `x - y`.
    SUB => Sub;
    /// `x * y`.
    MUL => Mul;
    /// `x / y`.
    DIV => Div;
    /// Remainder.
    REM => Rem;
    /// `x^y`.
    POW => Pow;
    /// Maximum.
    MAX => Max;
    /// Minimum.
    MIN => Min;
    /// `atan2(x, y)`.
    ATAN2 => Atan2;
    /// Logical or bitwise and.
    AND => And;
    /// Logical or bitwise or.
    OR => Or;
    /// Logical or bitwise exclusive or.
    XOR => Xor;
    /// `x << y`.
    SHIFT_LEFT => ShiftLeft;
    /// `x >> y`, filling with zeros.
    SHIFT_RIGHT_LOGICAL => ShiftRightLogical;
    /// `x >> y`, filling with the sign bit.
    SHIFT_RIGHT_ARITHMETIC => ShiftRightArithmetic;
    /// The regularized lower incomplete gamma function.
    IGAMMA => Igamma;
    /// The regularized upper incomplete gamma function.
    IGAMMAC => Igammac;
    /// The derivative of `igamma` with respect to its first operand.
    IGAMMA_GRAD_A => IgammaGradA;
    /// The derivative of a sample of `Gamma(a, 1)` with respect to `a`.
    RANDOM_GAMMA_GRAD => RandomGammaGrad;
    /// The polygamma function.
    POLYGAMMA => Polygamma;
    /// The Hurwitz zeta function.
    ZETA => Zeta;
}

compare! {
    /// `x == y`.
    EQ => Eq;
    /// `x != y`.
    NE => Ne;
    /// `x < y`.
    LT => Lt;
    /// `x <= y`.
    LE => Le;
    /// `x > y`.
    GT => Gt;
    /// `x >= y`.
    GE => Ge;
}

/// The regularized incomplete beta function `I_x(a, b)` of `(a, b, x)`.
pub static REGULARIZED_INCOMPLETE_BETA: Prim =
    Prim::new(&Ternary(TernaryOp::RegularizedIncompleteBeta));
/// Whether each element is finite.
pub static IS_FINITE: Prim = Prim::new(&IsFinite);
/// Round to an integer ([`Params::Round`]).
pub static ROUND: Prim = Prim::new(&Round);
/// `x^y` for a static integer `y` ([`Params::IntegerPow`]).
pub static INTEGER_POW: Prim = Prim::new(&IntegerPow);
/// Convert to another element type ([`Params::Convert`]).
pub static CONVERT_ELEMENT_TYPE: Prim = Prim::new(&ConvertElementType);
/// Reinterpret the bits as another type of the same size.
pub static BITCAST_CONVERT_TYPE: Prim = Prim::new(&BitcastConvertType);
/// Select elements from cases.
pub static SELECT_N: Prim = Prim::new(&SelectN);
/// Clamp to bounds.
pub static CLAMP: Prim = Prim::new(&Clamp);

/// Returns the primitive of a [`UnaryOp`] (`round` and `round_even` map to
/// the `round` primitive with a method).
pub fn unary_prim(op: UnaryOp) -> (Prim, Params) {
    let p = match op {
        UnaryOp::Round => {
            return (
                ROUND,
                Params::Round {
                    method: RoundingMethod::AwayFromZero,
                },
            );
        }
        UnaryOp::RoundEven => {
            return (
                ROUND,
                Params::Round {
                    method: RoundingMethod::ToNearestEven,
                },
            );
        }
        UnaryOp::Neg => NEG,
        UnaryOp::Abs => ABS,
        UnaryOp::Sign => SIGN,
        UnaryOp::Not => NOT,
        UnaryOp::Floor => FLOOR,
        UnaryOp::Ceil => CEIL,
        UnaryOp::Exp => EXP,
        UnaryOp::Expm1 => EXPM1,
        UnaryOp::Log => LOG,
        UnaryOp::Log1p => LOG1P,
        UnaryOp::Sqrt => SQRT,
        UnaryOp::Rsqrt => RSQRT,
        UnaryOp::Cbrt => CBRT,
        UnaryOp::Sin => SIN,
        UnaryOp::Cos => COS,
        UnaryOp::Tan => TAN,
        UnaryOp::Tanh => TANH,
        UnaryOp::Logistic => LOGISTIC,
        UnaryOp::Square => SQUARE,
        UnaryOp::ErfInv => ERF_INV,
        UnaryOp::Lgamma => LGAMMA,
        UnaryOp::Digamma => DIGAMMA,
        UnaryOp::Erf => ERF,
        UnaryOp::Erfc => ERFC,
        UnaryOp::BesselI0e => BESSEL_I0E,
        UnaryOp::BesselI1e => BESSEL_I1E,
    };
    (p, Params::None)
}

/// Returns the primitive of a [`BinaryOp`].
pub fn binary_prim(op: BinaryOp) -> Prim {
    match op {
        BinaryOp::Add => ADD,
        BinaryOp::Sub => SUB,
        BinaryOp::Mul => MUL,
        BinaryOp::Div => DIV,
        BinaryOp::Rem => REM,
        BinaryOp::Pow => POW,
        BinaryOp::Max => MAX,
        BinaryOp::Min => MIN,
        BinaryOp::Atan2 => ATAN2,
        BinaryOp::And => AND,
        BinaryOp::Or => OR,
        BinaryOp::Xor => XOR,
        BinaryOp::ShiftLeft => SHIFT_LEFT,
        BinaryOp::ShiftRightLogical => SHIFT_RIGHT_LOGICAL,
        BinaryOp::ShiftRightArithmetic => SHIFT_RIGHT_ARITHMETIC,
        BinaryOp::Igamma => IGAMMA,
        BinaryOp::Igammac => IGAMMAC,
        BinaryOp::IgammaGradA => IGAMMA_GRAD_A,
        BinaryOp::RandomGammaGrad => RANDOM_GAMMA_GRAD,
        BinaryOp::Polygamma => POLYGAMMA,
        BinaryOp::Zeta => ZETA,
    }
}

/// Returns the primitive of a [`TernaryOp`].
pub fn ternary_prim(op: TernaryOp) -> Prim {
    match op {
        TernaryOp::RegularizedIncompleteBeta => REGULARIZED_INCOMPLETE_BETA,
    }
}

/// Returns the primitive of a [`CompareOp`].
pub fn compare_prim(op: CompareOp) -> Prim {
    match op {
        CompareOp::Eq => EQ,
        CompareOp::Ne => NE,
        CompareOp::Lt => LT,
        CompareOp::Le => LE,
        CompareOp::Gt => GT,
        CompareOp::Ge => GE,
    }
}
