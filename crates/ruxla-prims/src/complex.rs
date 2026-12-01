//! Primitives of complex numbers: `real`, `imag`, `complex`, and `conj`
//! (`lax.real_p`, `lax.imag_p`, `lax.complex_p`, and `lax.conj_p`).

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx};
use ruxla_ir::{
    AVal, Atom, DType, Error, EvalCx, HostArray, Params, Prim, Primitive, Result, Value,
};
use ruxla_kernels::{Buffer, Element, c64, c128, with_buffer};

use crate::ad::{bind1, full, instantiate, neg_tangent};
use crate::batching;
use crate::elementwise::{complex_part, make_complex};
use crate::util::{arity, no_params, same};

/// `real` (`imag == false`) or `imag`: a part of complex numbers.
#[derive(Debug)]
pub(crate) struct Part {
    imag: bool,
}

impl Primitive for Part {
    fn name(&self) -> &'static str {
        if self.imag { "imag" } else { "real" }
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        let x = &inputs[0];
        if !x.dtype.is_complex() {
            return Err(Error::type_error(
                self.name(),
                format!("expected complex numbers, got {x}"),
            ));
        }
        Ok(vec![AVal::new(x.shape.clone(), x.dtype.real_dtype())])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let x = &inputs[0];
        let imag = self.imag;
        let b = with_buffer!(x.buffer(), |v| Buffer::from_vec(
            v.iter()
                .map(|&a| if imag { a.im() } else { a.re() })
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
        _: &Params,
        _: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![complex_part(cx, &inputs[0], self.imag)])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let ans = bind1(cx, Prim::new(self), primals, params.clone())?;
        let t = tangents[0]
            .as_ref()
            .map(|t| bind1(cx, Prim::new(self), std::slice::from_ref(t), Params::None))
            .transpose()?;
        Ok((vec![ans], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        _: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        // As JAX: `complex(t, 0)` for `real`, `complex(0, -t)` for `imag`.
        let Some(ct) = &cotangents[0] else {
            return Ok(vec![None]);
        };
        let zero = full(cx, &ct.aval(), Value::Int(0))?;
        let (re, im) = if self.imag {
            (
                zero,
                neg_tangent(cx, &Some(ct.clone()))?.expect("a cotangent"),
            )
        } else {
            (ct.clone(), zero)
        };
        Ok(vec![Some(bind1(cx, COMPLEX, &[re, im], Params::None)?)])
    }
}

/// `complex(re, im)`: complex numbers from their parts (`f32` or `f64`).
#[derive(Debug)]
pub(crate) struct MakeComplex;

impl Primitive for MakeComplex {
    fn name(&self) -> &'static str {
        "complex"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 2)?;
        no_params(self.name(), params)?;
        same(self.name(), &inputs[0], &inputs[1])?;
        let x = &inputs[0];
        if !matches!(x.dtype, DType::F32 | DType::F64) {
            return Err(Error::type_error(
                self.name(),
                format!("expected f32 or f64 parts, got {x}"),
            ));
        }
        let dtype = x.dtype.complex_dtype().expect("f32 or f64");
        Ok(vec![AVal::new(x.shape.clone(), dtype)])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let (re, im) = (&inputs[0], &inputs[1]);
        let b = match re.dtype() {
            DType::F32 => Buffer::from_vec(zip_parts::<c64>(re, im)?),
            _ => Buffer::from_vec(zip_parts::<c128>(re, im)?),
        };
        Ok(vec![HostArray::from_buffer(b, re.shape().clone())])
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
        _: &[AVal],
    ) -> Result<Vec<HloValue>> {
        Ok(vec![make_complex(cx, &inputs[0], &inputs[1])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let ans = bind1(cx, COMPLEX, primals, params.clone())?;
        if tangents.iter().all(Option::is_none) {
            return Ok((vec![ans], vec![None]));
        }
        let aval = primals[0].aval();
        let re = instantiate(cx, &tangents[0], &aval)?;
        let im = instantiate(cx, &tangents[1], &aval)?;
        let t = bind1(cx, COMPLEX, &[re, im], Params::None)?;
        Ok((vec![ans], vec![Some(t)]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        // As JAX: `real(t)` and `imag(-t)`.
        let Some(ct) = &cotangents[0] else {
            return Ok(vec![None, None]);
        };
        let re = if inputs[0].is_linear() {
            Some(bind1(cx, REAL, std::slice::from_ref(ct), Params::None)?)
        } else {
            None
        };
        let im = if inputs[1].is_linear() {
            let n = neg_tangent(cx, &Some(ct.clone()))?.expect("a cotangent");
            Some(bind1(cx, IMAG, &[n], Params::None)?)
        } else {
            None
        };
        Ok(vec![re, im])
    }
}

fn zip_parts<C: Element>(re: &HostArray, im: &HostArray) -> Result<Vec<C>> {
    let (a, b) = (re.as_slice::<C::Real>()?, im.as_slice::<C::Real>()?);
    Ok(a.iter()
        .zip(b)
        .map(|(&r, &i)| C::from_parts(r, i))
        .collect())
}

/// `conj`: the complex conjugate. A real operand (`f32` or `f64`) becomes a
/// complex number with a zero imaginary part, as in JAX.
#[derive(Debug)]
pub(crate) struct Conj;

impl Primitive for Conj {
    fn name(&self) -> &'static str {
        "conj"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        no_params(self.name(), params)?;
        let x = &inputs[0];
        let Some(dtype) = x.dtype.complex_dtype() else {
            return Err(Error::type_error(
                self.name(),
                format!("expected f32, f64, or complex numbers, got {x}"),
            ));
        };
        Ok(vec![AVal::new(x.shape.clone(), dtype)])
    }

    fn eval(&self, _: &dyn EvalCx, inputs: &[HostArray], _: &Params) -> Result<Vec<HostArray>> {
        let x = &inputs[0];
        let b = match x.buffer() {
            Buffer::C64(v) => Buffer::from_vec(v.iter().map(|a| a.conj()).collect()),
            Buffer::C128(v) => Buffer::from_vec(v.iter().map(|a| a.conj()).collect()),
            Buffer::F32(v) => Buffer::from_vec(v.iter().map(|&a| c64::new(a, 0.0)).collect()),
            Buffer::F64(v) => Buffer::from_vec(v.iter().map(|&a| c128::new(a, 0.0)).collect()),
            b => {
                return Err(Error::type_error(
                    self.name(),
                    format!("unexpected {} operand", b.dtype()),
                ));
            }
        };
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
        _: &[AVal],
    ) -> Result<Vec<HloValue>> {
        // As JAX's `_conj_impl`: `complex(real(x), -imag(x))`, or
        // `complex(x, 0)` for real operands.
        let x = &inputs[0];
        if x.aval.dtype.is_complex() {
            let re = complex_part(cx, x, false);
            let im = complex_part(cx, x, true);
            let im = cx.op1("stablehlo.negate", &[im], "", &re.aval);
            Ok(vec![make_complex(cx, &re, &im)])
        } else {
            let zero = cx.splat(Value::Int(0), &x.aval);
            Ok(vec![make_complex(cx, x, &zero)])
        }
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        _: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        let ans = bind1(cx, CONJ, primals, Params::None)?;
        let t = tangents[0]
            .as_ref()
            .map(|t| bind1(cx, CONJ, std::slice::from_ref(t), Params::None))
            .transpose()?;
        Ok((vec![ans], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        inputs: &[TransposeInput],
        _: &Params,
    ) -> Result<Vec<Tangent>> {
        // As JAX's `_conj_transpose_rule`: `conj(t)` for complex operands,
        // `real(t)` for real ones.
        let Some(ct) = &cotangents[0] else {
            return Ok(vec![None]);
        };
        let prim = if inputs[0].aval().dtype.is_complex() {
            CONJ
        } else {
            REAL
        };
        Ok(vec![Some(bind1(
            cx,
            prim,
            std::slice::from_ref(ct),
            Params::None,
        )?)])
    }
}

/// The real part of complex numbers.
pub static REAL: Prim = Prim::new(&Part { imag: false });
/// The imaginary part of complex numbers.
pub static IMAG: Prim = Prim::new(&Part { imag: true });
/// Complex numbers from their real and imaginary parts.
pub static COMPLEX: Prim = Prim::new(&MakeComplex);
/// The complex conjugate.
pub static CONJ: Prim = Prim::new(&Conj);
