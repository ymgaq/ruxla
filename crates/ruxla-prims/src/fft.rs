//! `fft` (`lax.fft_p`): Fourier transforms of the trailing axes.

use ruxla_ir::ad::{AdCx, Tangent, TransposeInput};
use ruxla_ir::batching::{BatchCx, Batched};
use ruxla_ir::lowering::{HloValue, LowerCx, i64_array};
use ruxla_ir::{
    AVal, Atom, Error, EvalCx, FftType, HostArray, Params, Prim, Primitive, Result, Shape, Value,
};

use crate::ad::{bind1, full};
use crate::batching::{self, batched_operand};
use crate::complex::CONJ;
use crate::elementwise::{DIV, MUL};
use crate::structural::BROADCAST_IN_DIM;
use crate::util::{arity, wrong_params};

/// `fft`.
#[derive(Debug)]
pub(crate) struct Fft;

fn fft_params(params: &Params) -> Result<(FftType, &[usize])> {
    match params {
        Params::Fft {
            fft_type,
            fft_lengths,
        } => Ok((*fft_type, fft_lengths)),
        _ => Err(wrong_params("fft")),
    }
}

fn bind_fft(cx: &mut dyn AdCx, x: &Atom, fft_type: FftType, lengths: &[usize]) -> Result<Atom> {
    bind1(
        cx,
        FFT,
        std::slice::from_ref(x),
        Params::Fft {
            fft_type,
            fft_lengths: lengths.to_vec(),
        },
    )
}

/// The weights `[1, 2, ..., 2, (1 for even n)]` of the `n / 2 + 1`
/// coefficients of a real transform of length `n` along the last axis of
/// `aval`, as JAX's `_rfft_transpose` and `_irfft_transpose` build them.
fn half_spectrum_mask(cx: &mut dyn AdCx, n: usize, aval: &AVal) -> Result<Atom> {
    let m = n / 2 + 1;
    let mut w = vec![2.0; m];
    w[0] = 1.0;
    if n.is_multiple_of(2) {
        w[m - 1] = 1.0;
    }
    let mask = HostArray::from_vec(w, [m]).convert(aval.dtype);
    let mask = cx.constant(mask);
    let rank = aval.shape.rank();
    bind1(
        cx,
        BROADCAST_IN_DIM,
        &[mask],
        Params::BroadcastInDim {
            shape: aval.shape.clone(),
            broadcast_dimensions: vec![rank - 1],
        },
    )
}

impl Primitive for Fft {
    fn name(&self) -> &'static str {
        "fft"
    }

    fn abstract_eval(&self, inputs: &[AVal], params: &Params) -> Result<Vec<AVal>> {
        arity(self.name(), inputs, 1)?;
        let (fft_type, lengths) = fft_params(params)?;
        let x = &inputs[0];
        let err = |m: String| Err(Error::type_error("fft", m));
        let k = lengths.len();
        if !(1..=3).contains(&k) || lengths.contains(&0) {
            return err(format!(
                "expected one to three positive lengths, got {lengths:?}"
            ));
        }
        if k > x.shape.rank() {
            return err(format!("{x} has fewer dimensions than {lengths:?}"));
        }
        let Some(dtype) = fft_type.result_dtype(x.dtype) else {
            return err(format!("{} does not accept {x}", fft_type.name()));
        };
        let dims = x.shape.dims();
        let trailing = &dims[dims.len() - k..];
        let ok = match fft_type {
            FftType::Fft | FftType::Ifft | FftType::Rfft => trailing == lengths,
            // As StableHLO requires, the last axis has `n / 2 + 1` elements.
            FftType::Irfft => {
                trailing[..k - 1] == lengths[..k - 1] && trailing[k - 1] == lengths[k - 1] / 2 + 1
            }
        };
        if !ok {
            return err(format!(
                "the minor dimensions of {x} do not match the {} lengths {lengths:?}",
                fft_type.name()
            ));
        }
        let shape = Shape::from(fft_type.result_shape(dims, lengths));
        Ok(vec![AVal::new(shape, dtype)])
    }

    fn eval(
        &self,
        _: &dyn EvalCx,
        inputs: &[HostArray],
        params: &Params,
    ) -> Result<Vec<HostArray>> {
        let (fft_type, lengths) = fft_params(params)?;
        let x = &inputs[0];
        let shape = fft_type.result_shape(x.shape().dims(), lengths);
        let out = ruxla_kernels::fft::fft(x.buffer(), x.shape().dims(), fft_type, lengths);
        Ok(vec![HostArray::from_buffer(out, shape)])
    }

    fn batch(
        &'static self,
        cx: &mut dyn BatchCx,
        inputs: &[Batched],
        params: &Params,
    ) -> Result<Vec<Batched>> {
        // As JAX: the batch dimension moves to the front, away from the
        // transformed axes.
        let x = &inputs[0];
        batched_operand(self.name(), x)?;
        let atom = batching::bdim_at_front(cx, x)?;
        let out = batching::bind1(cx, FFT, &[atom], params.clone())?;
        Ok(vec![Batched::mapped(out, 0)])
    }

    fn lower(
        &self,
        cx: &mut dyn LowerCx,
        inputs: &[HloValue],
        params: &Params,
        outputs: &[AVal],
    ) -> Result<Vec<HloValue>> {
        let (fft_type, lengths) = fft_params(params)?;
        let attrs = format!(
            "fft_length = {}, fft_type = #stablehlo<fft_type {}>",
            i64_array(lengths),
            fft_type.name()
        );
        Ok(vec![cx.op1("stablehlo.fft", inputs, &attrs, &outputs[0])])
    }

    fn jvp(
        &'static self,
        cx: &mut dyn AdCx,
        primals: &[Atom],
        tangents: &[Tangent],
        params: &Params,
    ) -> Result<(Vec<Atom>, Vec<Tangent>)> {
        // The transform is linear.
        let ans = bind1(cx, FFT, primals, params.clone())?;
        let t = tangents[0]
            .as_ref()
            .map(|t| bind1(cx, FFT, std::slice::from_ref(t), params.clone()))
            .transpose()?;
        Ok((vec![ans], vec![t]))
    }

    fn transpose(
        &'static self,
        cx: &mut dyn AdCx,
        cotangents: &[Tangent],
        _: &[TransposeInput],
        params: &Params,
    ) -> Result<Vec<Tangent>> {
        let (fft_type, lengths) = fft_params(params)?;
        let Some(t) = &cotangents[0] else {
            return Ok(vec![None]);
        };
        let n = *lengths.last().expect("checked lengths");
        let size: usize = lengths.iter().product();
        let out = match fft_type {
            // The matrix of the transform is symmetric.
            FftType::Fft | FftType::Ifft => bind_fft(cx, t, fft_type, lengths)?,
            // As JAX's `_rfft_transpose`: N irfft(conj(t) / mask).
            FftType::Rfft => {
                let aval = t.aval();
                let mask = half_spectrum_mask(cx, n, &aval)?;
                let c = bind1(cx, CONJ, std::slice::from_ref(t), Params::None)?;
                let c = bind1(cx, DIV, &[c, mask], Params::None)?;
                let x = bind_fft(cx, &c, FftType::Irfft, lengths)?;
                let scale = full(cx, &x.aval(), Value::Float(size as f64))?;
                bind1(cx, MUL, &[scale, x], Params::None)?
            }
            // As JAX's `_irfft_transpose`: conj(mask rfft(t) / N).
            FftType::Irfft => {
                let x = bind_fft(cx, t, FftType::Rfft, lengths)?;
                let aval = x.aval();
                let mask = half_spectrum_mask(cx, n, &aval)?;
                let scale = full(cx, &aval, Value::Float(1.0 / size as f64))?;
                let s = bind1(cx, MUL, &[scale, mask], Params::None)?;
                let s = bind1(cx, MUL, &[s, x], Params::None)?;
                bind1(cx, CONJ, &[s], Params::None)?
            }
        };
        Ok(vec![Some(out)])
    }
}

/// Fourier transforms of the trailing axes ([`Params::Fft`]).
pub static FFT: Prim = Prim::new(&Fft);
